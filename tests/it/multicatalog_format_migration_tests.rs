//! The PostgreSQL multicatalog layout has one shape, DuckLake 1.1's, and
//! `migrate_multicatalog_schema` brings a store an earlier release created to
//! it.
//!
//! What "a store an earlier release created" is here. No release-0.9.0 dump of
//! a multicatalog store with rows exists, and this release's writers refuse
//! to write the earlier shape, so [`downgrade`] takes a store this release
//! wrote back to it:
//!
//! - **Faithful:** the shape. Every catalog table of the downgraded store has
//!   the columns and types the DDL of release 0.9.0 gives it
//!   (`fixtures/release_0_9_0/multicatalog_schema.sql`, that release's
//!   statements verbatim), which
//!   [`the_downgraded_shape_is_the_shape_release_0_9_0_created`] checks, and
//!   the inlined data tables have the DuckLake 1.0 system column names that
//!   release hard-coded. A store built from that DDL alone migrates to the
//!   shape of a new store
//!   ([`a_release_0_9_0_schema_migrates_to_the_shape_of_a_new_store`]).
//! - **Not faithful:** the rows. This release wrote them, so statistics,
//!   `changes_made` and the like are as this release records them, not as
//!   release 0.9.0 did.
//!
//! The readers of this release refuse a store below its layout version, so
//! "reads the same as before the migration" compares with what the store read
//! before it was downgraded.

#![cfg(feature = "write-postgres")]
#![cfg(feature = "write-sqlite")]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use datafusion::prelude::SessionContext;
use datafusion_ducklake::{
    DuckLakeError, MetadataProvider, MulticatalogManager, MulticatalogProvider,
    PostgresMetadataWriter, PostgresSingleCatalogMetadataWriter, initialize_multicatalog_schema,
    migrate_multicatalog_schema,
};
use sqlx::postgres::PgPoolOptions;
use sqlx::{AssertSqlSafe, Executor, PgPool};

use crate::inlining_abstraction_tests::{Lake, batch, create, lines, multicatalog};

type Container = testcontainers::ContainerAsync<testcontainers_modules::postgres::Postgres>;

const BARE: [&str; 3] = ["row_id", "begin_snapshot", "end_snapshot"];
const PREFIXED: [&str; 3] =
    ["_ducklake_row_id", "_ducklake_begin_snapshot", "_ducklake_end_snapshot"];

/// The columns DuckLake 1.1 adds to a 1.0 catalog.
const FORMAT_1_1_COLUMNS: [(&str, &str); 7] = [
    ("ducklake_data_file", "row_group_count"),
    ("ducklake_delete_file", "row_group_count"),
    ("ducklake_file_column_stats", "min_is_exact"),
    ("ducklake_file_column_stats", "max_is_exact"),
    ("ducklake_table_column_stats", "min_is_exact"),
    ("ducklake_table_column_stats", "max_is_exact"),
    ("ducklake_schema", "parent_schema_id"),
];

async fn start() -> (Container, u16) {
    use testcontainers::runners::AsyncRunner;
    let container = testcontainers_modules::postgres::Postgres::default()
        .start()
        .await
        .unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    (container, port)
}

fn url(port: u16, database: &str) -> String {
    format!("postgresql://postgres:postgres@127.0.0.1:{port}/{database}")
}

/// A pool on a new database `name` of the server at `port`.
async fn database(port: u16, name: &str) -> PgPool {
    let admin = PgPool::connect(&url(port, "postgres")).await.unwrap();
    sqlx::query(AssertSqlSafe(format!("CREATE DATABASE {name}")))
        .execute(&admin)
        .await
        .unwrap();
    admin.close().await;
    PgPool::connect(&url(port, name)).await.unwrap()
}

/// A pool whose statements give up on a lock after one second.
async fn impatient_pool(url: &str) -> PgPool {
    PgPoolOptions::new()
        .max_connections(5)
        .after_connect(|connection, _| {
            Box::pin(async move {
                connection.execute("SET lock_timeout = '1s'").await?;
                Ok(())
            })
        })
        .connect(url)
        .await
        .unwrap()
}

/// A catalog's own tables, each with its columns and their types: every
/// `ducklake_*` table but the inlined data and inlined deletion tables, which
/// hold a user table's rows.
type Shape = BTreeMap<String, BTreeMap<String, String>>;

async fn shape(pool: &PgPool) -> Shape {
    let columns: Vec<(String, String, String)> = sqlx::query_as(
        "SELECT table_name::TEXT, column_name::TEXT, data_type::TEXT
         FROM information_schema.columns
         WHERE table_schema = current_schema() AND table_name LIKE 'ducklake\\_%'
           AND table_name !~ '^ducklake_inlined_(data_[0-9]|delete_)'",
    )
    .fetch_all(pool)
    .await
    .unwrap();
    let mut shape = Shape::new();
    for (table, column, data_type) in columns {
        shape.entry(table).or_default().insert(column, data_type);
    }
    shape
}

/// The registered inlined data tables, each with its first three columns.
async fn inlined_system_columns(pool: &PgPool) -> BTreeMap<String, Vec<String>> {
    let tables: Vec<(String, Vec<String>)> = sqlx::query_as(
        "SELECT idt.table_name::TEXT,
                ARRAY(SELECT a.attname::TEXT FROM pg_attribute a
                      WHERE a.attrelid = to_regclass(quote_ident(idt.table_name))
                        AND a.attnum BETWEEN 1 AND 3 ORDER BY a.attnum)
         FROM ducklake_inlined_data_tables idt
         WHERE to_regclass(quote_ident(idt.table_name)) IS NOT NULL",
    )
    .fetch_all(pool)
    .await
    .unwrap();
    tables.into_iter().collect()
}

/// The `ducklake_metadata` rows a store records its format and layout in.
async fn version_rows(pool: &PgPool) -> BTreeMap<String, String> {
    sqlx::query_as::<_, (String, String)>(
        "SELECT key, value FROM ducklake_metadata
         WHERE key IN ('version', 'datafusion_ducklake_multicatalog_version',
                       'datafusion_ducklake_multicatalog_min_version')",
    )
    .fetch_all(pool)
    .await
    .unwrap()
    .into_iter()
    .collect()
}

/// Take a store this release created back to the shape the release before it
/// wrote, layout version 2, keeping its rows: the inlined data tables' system
/// columns under their DuckLake 1.0 names, no DuckLake 1.1 column or table,
/// no file id watermark, `snapshot_time` a `TIMESTAMP` holding UTC, the unique
/// constraint of `ducklake_schema_versions`, and no recorded format. See the
/// module documentation for what this is faithful to.
async fn downgrade(pool: &PgPool) {
    let tables: Vec<String> = sqlx::query_scalar(
        "SELECT table_name::TEXT FROM ducklake_inlined_data_tables
         WHERE to_regclass(quote_ident(table_name)) IS NOT NULL ORDER BY table_name",
    )
    .fetch_all(pool)
    .await
    .unwrap();
    // A few tables to a transaction: each `ALTER TABLE` holds a lock to its end.
    for tables in tables.chunks(100) {
        let mut statements = String::new();
        for table in tables {
            for (bare, prefixed) in BARE.iter().zip(PREFIXED) {
                statements.push_str(&format!(
                    "ALTER TABLE \"{table}\" RENAME COLUMN {prefixed} TO {bare};\n"
                ));
            }
        }
        let mut tx = pool.begin().await.unwrap();
        sqlx::raw_sql(AssertSqlSafe(statements))
            .execute(&mut *tx)
            .await
            .unwrap();
        tx.commit().await.unwrap();
    }
    let mut statements = String::new();
    for (table, column) in FORMAT_1_1_COLUMNS {
        statements.push_str(&format!("ALTER TABLE {table} DROP COLUMN {column};\n"));
    }
    statements.push_str(
        "DROP TABLE ducklake_catalog_view_column_tag;
         DROP TABLE ducklake_catalog_expired_snapshot;
         ALTER TABLE ducklake_snapshot DROP COLUMN next_file_id;
         ALTER TABLE ducklake_snapshot
             ALTER COLUMN snapshot_time DROP DEFAULT,
             ALTER COLUMN snapshot_time TYPE TIMESTAMP USING snapshot_time AT TIME ZONE 'UTC',
             ALTER COLUMN snapshot_time SET DEFAULT CURRENT_TIMESTAMP;
         ALTER TABLE ducklake_schema_versions ADD UNIQUE (table_id, begin_snapshot);
         DELETE FROM ducklake_metadata WHERE key = 'version';
         UPDATE ducklake_metadata SET value = '2'
             WHERE key = 'datafusion_ducklake_multicatalog_version';
         UPDATE ducklake_metadata SET value = '1'
             WHERE key = 'datafusion_ducklake_multicatalog_min_version';",
    );
    sqlx::raw_sql(AssertSqlSafe(statements))
        .execute(pool)
        .await
        .unwrap();
}

fn migration_required<T: std::fmt::Debug>(result: &datafusion_ducklake::Result<T>) -> bool {
    matches!(result, Err(DuckLakeError::MigrationRequired(_)))
}

/// Every way this release opens a store refuses the one behind `pool`, which
/// needs migrating, with `MigrationRequired`: a writer, a manager that
/// changes it, a read provider's first read, and initialization.
async fn assert_refused_until_migrated(pool: &PgPool, catalog_id: i64) {
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id).await;
    assert!(migration_required(&writer), "writer: {writer:?}");
    let managed = MulticatalogManager::new(pool.clone())
        .create_catalog("refused")
        .await;
    assert!(migration_required(&managed), "manager: {managed:?}");
    let read = MulticatalogProvider::with_pool_and_id(pool.clone(), catalog_id)
        .await
        .and_then(|provider| provider.get_current_snapshot());
    assert!(migration_required(&read), "reader: {read:?}");
    let listed = MulticatalogProvider::with_pool_and_id(pool.clone(), catalog_id)
        .await
        .and_then(|provider| provider.list_snapshots());
    assert!(migration_required(&listed), "reader: {listed:?}");
    let initialized = initialize_multicatalog_schema(pool).await;
    assert!(migration_required(&initialized), "{initialized:?}");
}

/// A store this release creates is in the DuckLake 1.1 shape: its spec tables
/// have the columns of a single-catalog PostgreSQL 1.1 catalog's, table by
/// table, but for the differences listed here.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_new_store_has_the_ducklake_1_1_shape() {
    let (_container, port) = start().await;
    let multi = database(port, "multi").await;
    initialize_multicatalog_schema(&multi).await.unwrap();
    let single_pool = database(port, "single").await;
    PostgresSingleCatalogMetadataWriter::new_with_init(&url(port, "single"))
        .await
        .unwrap();
    let (multi_shape, single) = (shape(&multi).await, shape(&single_pool).await);

    // The store records the format where the shared writer code reads it,
    // and its layout.
    assert_eq!(
        version_rows(&multi).await,
        BTreeMap::from([
            ("version".to_string(), "1.1".to_string()),
            (
                "datafusion_ducklake_multicatalog_version".to_string(),
                "3".to_string()
            ),
            (
                "datafusion_ducklake_multicatalog_min_version".to_string(),
                "3".to_string()
            ),
        ])
    );
    for (table, column) in FORMAT_1_1_COLUMNS {
        assert_eq!(
            multi_shape[table].get(column),
            single[table].get(column),
            "{table}.{column}"
        );
        assert!(multi_shape[table].contains_key(column), "{table}.{column}");
    }

    // What makes the layout multicatalog: the catalog list and its two maps,
    // the catalog of each expired snapshot, file ownership across catalogs,
    // dropped data paths, and the tag tables in a form scoped by `catalog_id`.
    let only_multicatalog = BTreeSet::from([
        "ducklake_catalog",
        "ducklake_catalog_snapshot_map",
        "ducklake_catalog_expired_snapshot",
        "ducklake_catalog_schema_map",
        "ducklake_catalog_data_file_reference",
        "ducklake_catalog_delete_file_reference",
        "ducklake_dropped_data_path",
        "ducklake_catalog_tag",
        "ducklake_catalog_column_tag",
        "ducklake_catalog_view_column_tag",
    ]);
    // The single-catalog tables those scoped tag tables stand for, and the
    // spec tables the multicatalog layout has never had. DuckLake 1.1 added
    // none of the latter.
    let scoped = [
        ("ducklake_tag", "ducklake_catalog_tag"),
        ("ducklake_column_tag", "ducklake_catalog_column_tag"),
        (
            "ducklake_view_column_tag",
            "ducklake_catalog_view_column_tag",
        ),
    ];
    let never_in_multicatalog = BTreeSet::from([
        "ducklake_column_mapping",
        "ducklake_name_mapping",
        "ducklake_macro",
        "ducklake_macro_impl",
        "ducklake_macro_parameters",
        "ducklake_file_variant_stats",
    ]);
    let names = |shape: &Shape| shape.keys().cloned().collect::<BTreeSet<_>>();
    let (multi_tables, single_tables) = (names(&multi_shape), names(&single));
    assert_eq!(
        multi_tables
            .difference(&single_tables)
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        only_multicatalog
    );
    let only_single: BTreeSet<&str> = single_tables
        .difference(&multi_tables)
        .map(String::as_str)
        .collect();
    let expected_only_single: BTreeSet<&str> = scoped
        .iter()
        .map(|(single, _)| *single)
        .chain(never_in_multicatalog.iter().copied())
        .collect();
    assert_eq!(only_single, expected_only_single);
    for (single_table, scoped_table) in scoped {
        let mut expected = single[single_table].clone();
        expected.insert("catalog_id".to_string(), "bigint".to_string());
        if scoped_table == "ducklake_catalog_tag" {
            // The layout's object tags have named their object's kind since
            // before this release.
            expected.insert("object_type".to_string(), "character varying".to_string());
        }
        assert_eq!(multi_shape[scoped_table], expected, "{scoped_table}");
    }

    // Column differences in the tables both have, as `(table, column)`.
    // Scoping: files scheduled for deletion name their catalog.
    // Watermarks: the layout takes catalog ids from sequences, so a snapshot
    // records `next_file_id` and no `next_catalog_id`.
    // The rest are spec columns the layout has never had; none is 1.1's.
    let only_multi_columns = BTreeSet::from([
        ("ducklake_files_scheduled_for_deletion", "catalog_id"),
        (
            "ducklake_files_scheduled_for_deletion",
            "scheduled_by_owner",
        ),
    ]);
    let only_single_columns = BTreeSet::from([
        ("ducklake_snapshot", "next_catalog_id"),
        ("ducklake_schema", "schema_uuid"),
        ("ducklake_table", "table_uuid"),
        ("ducklake_data_file", "file_order"),
        ("ducklake_data_file", "file_format"),
        ("ducklake_delete_file", "format"),
    ]);
    let mut found_multi = BTreeSet::new();
    let mut found_single = BTreeSet::new();
    for table in multi_tables.intersection(&single_tables) {
        let (multi_columns, single_columns) = (&multi_shape[table], &single[table]);
        for (column, data_type) in multi_columns {
            match single_columns.get(column) {
                None => {
                    found_multi.insert((table.clone(), column.clone()));
                },
                Some(single_type) => assert_eq!(data_type, single_type, "{table}.{column}"),
            }
        }
        for column in single_columns.keys() {
            if !multi_columns.contains_key(column) {
                found_single.insert((table.clone(), column.clone()));
            }
        }
    }
    let owned = |set: &BTreeSet<(&str, &str)>| {
        set.iter()
            .map(|(table, column)| (table.to_string(), column.to_string()))
            .collect::<BTreeSet<_>>()
    };
    assert_eq!(found_multi, owned(&only_multi_columns));
    assert_eq!(found_single, owned(&only_single_columns));
}

/// Create the catalog tables of release 0.9.0 in the database behind `pool`.
async fn create_release_0_9_0_schema(pool: &PgPool) {
    sqlx::raw_sql(include_str!(
        "fixtures/release_0_9_0/multicatalog_schema.sql"
    ))
    .execute(pool)
    .await
    .unwrap();
}

/// [`downgrade`] gives a store's catalog tables the columns and types release
/// 0.9.0 created them with, but for what the releases between added.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn the_downgraded_shape_is_the_shape_release_0_9_0_created() {
    let (_container, port) = start().await;
    let released = database(port, "released").await;
    create_release_0_9_0_schema(&released).await;
    let downgraded = database(port, "downgraded").await;
    initialize_multicatalog_schema(&downgraded).await.unwrap();
    downgrade(&downgraded).await;

    assert_eq!(shape(&downgraded).await, shape(&released).await);
    let unique = |pool: PgPool| async move {
        sqlx::query_scalar::<_, i64>(
            "SELECT count(*) FROM pg_constraint
             WHERE conrelid = 'ducklake_schema_versions'::regclass AND contype = 'u'",
        )
        .fetch_one(&pool)
        .await
        .unwrap()
    };
    assert_eq!(unique(downgraded).await, unique(released).await);
}

/// A store with the catalog tables release 0.9.0 created, a catalog, and an
/// inlined data table as that release created one, migrates to the shape a
/// new store has, and records the format and the layout.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_release_0_9_0_schema_migrates_to_the_shape_of_a_new_store() {
    let (_container, port) = start().await;
    let created = database(port, "created").await;
    initialize_multicatalog_schema(&created).await.unwrap();
    let released = database(port, "released").await;
    create_release_0_9_0_schema(&released).await;
    sqlx::raw_sql(
        "INSERT INTO ducklake_catalog (catalog_name) VALUES ('lake');
         INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
             VALUES (TIMESTAMP '2026-03-04 05:06:07.891', 1);
         INSERT INTO ducklake_catalog_snapshot_map VALUES (1, 1);
         CREATE TABLE ducklake_inlined_data_7_1 (
             row_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, id BIGINT);
         INSERT INTO ducklake_inlined_data_7_1 VALUES (0, 1, NULL, 42);
         INSERT INTO ducklake_inlined_data_tables VALUES (7, 'ducklake_inlined_data_7_1', 1)",
    )
    .execute(&released)
    .await
    .unwrap();
    assert_refused_until_migrated(&released, 1).await;

    // In a session east of UTC, where a conversion by the session's time zone
    // would move the stored instants.
    let eastern = PgPoolOptions::new()
        .after_connect(|connection, _| {
            Box::pin(async move {
                connection.execute("SET TIME ZONE 'Asia/Kolkata'").await?;
                Ok(())
            })
        })
        .connect(&url(port, "released"))
        .await
        .unwrap();
    migrate_multicatalog_schema(&eastern).await.unwrap();

    assert_eq!(shape(&released).await, shape(&created).await);
    assert_eq!(version_rows(&released).await, version_rows(&created).await);
    assert_eq!(
        inlined_system_columns(&released).await,
        BTreeMap::from([(
            "ducklake_inlined_data_7_1".to_string(),
            PREFIXED.map(str::to_string).to_vec()
        )])
    );
    let kept: (i64, i64) = sqlx::query_as(
        "SELECT _ducklake_row_id, id FROM ducklake_inlined_data_7_1
         WHERE _ducklake_begin_snapshot = 1 AND _ducklake_end_snapshot IS NULL",
    )
    .fetch_one(&released)
    .await
    .unwrap();
    assert_eq!(kept, (0, 42));
    let instant: String = sqlx::query_scalar(
        "SELECT (snapshot_time AT TIME ZONE 'UTC')::TEXT FROM ducklake_snapshot",
    )
    .fetch_one(&released)
    .await
    .unwrap();
    assert_eq!(instant, "2026-03-04 05:06:07.891");
    let watermark: Option<i64> =
        sqlx::query_scalar("SELECT next_file_id FROM ducklake_snapshot WHERE snapshot_id = 1")
            .fetch_one(&released)
            .await
            .unwrap();
    assert_eq!(
        watermark,
        Some(1),
        "the catalog's head, in a store without files"
    );
    let unique: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM pg_constraint
         WHERE conrelid = 'ducklake_schema_versions'::regclass AND contype = 'u'",
    )
    .fetch_one(&released)
    .await
    .unwrap();
    assert_eq!(unique, 0);
    // Migrating again changes nothing.
    migrate_multicatalog_schema(&released).await.unwrap();
    assert_eq!(shape(&released).await, shape(&created).await);
    PostgresMetadataWriter::with_pool(released.clone(), 1)
        .await
        .unwrap();
}

/// What a catalog reads: per table, its rows with their row ids at every
/// snapshot of the catalog, and its change feeds over all of them; and the
/// catalog's snapshots with their times.
async fn observe(lake: &Lake, tables: &[&str]) -> BTreeMap<String, Vec<String>> {
    let mut seen = BTreeMap::new();
    let snapshots = lake.provider.list_snapshots().unwrap();
    seen.insert(
        "snapshots".to_string(),
        snapshots
            .iter()
            .map(|snapshot| {
                format!(
                    "{}@{}",
                    snapshot.snapshot_id,
                    snapshot.timestamp.clone().unwrap_or_default()
                )
            })
            .collect(),
    );
    let (first, head) = (
        snapshots.first().unwrap().snapshot_id,
        snapshots.last().unwrap().snapshot_id,
    );
    for table in tables {
        let created = lake
            .provider
            .table_first_snapshot(lake.table_id(table))
            .unwrap()
            .unwrap_or(first);
        for snapshot in snapshots
            .iter()
            .map(|snapshot| snapshot.snapshot_id)
            .filter(|snapshot| *snapshot >= created)
        {
            seen.insert(
                format!("{table}@{snapshot}"),
                lake.rows_at(table, Some(snapshot)).await,
            );
        }
        for function in
            ["ducklake_table_changes", "ducklake_table_insertions", "ducklake_table_deletions"]
        {
            let ctx = SessionContext::new();
            datafusion_ducklake::register_ducklake_functions(&ctx, Arc::clone(&lake.provider));
            let batches = ctx
                .sql(&format!(
                    "SELECT * FROM {function}('main.{table}', {created}, {head})"
                ))
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            let mut rows = lines(&batches, false);
            rows.sort();
            seen.insert(format!("{function}({table})"), rows);
        }
    }
    seen
}

/// Open `lake`'s catalog again, with a new provider and writer, as a process
/// started after the migration does.
async fn reopen(pool: &PgPool, lake: &mut Lake, name: &str, limit: Option<usize>) {
    let catalog_id = MulticatalogManager::new(pool.clone())
        .find_catalog_id(name)
        .await
        .unwrap()
        .unwrap();
    let mut writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();
    if let Some(limit) = limit {
        writer = writer.with_data_inlining_row_limit(limit);
    }
    lake.writer = Arc::new(writer);
    lake.provider = Arc::new(
        MulticatalogProvider::with_pool(pool.clone(), name)
            .await
            .unwrap(),
    );
}

async fn fork_t(manager: &MulticatalogManager, source: &Lake, destination: &Lake) {
    let (ctx, table) = source.table("t").await;
    manager
        .fork_table(
            &ctx.state(),
            &table,
            Arc::clone(&destination.writer),
            "main",
            "t",
        )
        .await
        .unwrap();
}

/// The ids of `rows`, which [`Lake::rows`] returned: `rowid,id,v`.
fn ids(rows: &[String]) -> BTreeSet<i64> {
    rows.iter()
        .map(|row| row.split(',').nth(1).unwrap().parse().unwrap())
        .collect()
}

/// A store in the earlier shape, holding several catalogs with every kind of
/// storage, is migrated: every table reads the rows, row ids and change feeds
/// it read before, at every snapshot, and the snapshots keep their times;
/// then writes, deletes, updates, a flush, a merge, expiry and a fork work on
/// it.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_store_from_an_earlier_release_migrates_and_reads_the_same() {
    let (_container, port) = start().await;
    let pool = database(port, "store").await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    let manager = MulticatalogManager::new(pool.clone());
    let make = multicatalog(pool.clone());

    // `lake0`: `t` has two Parquet files, one with a delete file and inlined
    // deletions on top of it, and inlined rows; `versions` has inlined rows in
    // two inlined data tables, of two schema versions; `parts` is partitioned;
    // `plain` has two Parquet files.
    let mut first = make(Some(5)).await;
    create(&first, "t").await;
    first.append_parquet("t", &batch(1..=20, "a")).await;
    first.append_parquet("t", &batch(30..=40, "b")).await;
    first
        .sql("DELETE FROM lake.main.t WHERE id <= 8")
        .await
        .unwrap();
    first
        .sql("DELETE FROM lake.main.t WHERE id IN (15, 16)")
        .await
        .unwrap();
    first.append("t", &batch(100..=102, "i")).await;
    first
        .sql("DELETE FROM lake.main.t WHERE id = 101")
        .await
        .unwrap();
    assert_eq!(first.delete_files("t"), 1);
    assert_eq!(first.inlined_deletes("t"), 2);
    create(&first, "versions").await;
    first.append("versions", &batch(1..=3, "v")).await;
    first
        .sql("ALTER TABLE lake.main.versions SET PARTITIONED BY (v)")
        .await
        .unwrap();
    first.append("versions", &batch(4..=6, "w")).await;
    let versions: i64 =
        sqlx::query_scalar("SELECT count(*) FROM ducklake_inlined_data_tables WHERE table_id = $1")
            .bind(first.table_id("versions"))
            .fetch_one(&pool)
            .await
            .unwrap();
    assert!(versions >= 2, "{versions} inlined data tables");
    create(&first, "parts").await;
    first
        .sql("ALTER TABLE lake.main.parts SET PARTITIONED BY (v)")
        .await
        .unwrap();
    first.append_parquet("parts", &batch(1..=4, "p")).await;
    first.append_parquet("parts", &batch(5..=8, "q")).await;
    create(&first, "plain").await;
    first.append_parquet("plain", &batch(1..=4, "p")).await;
    first.append_parquet("plain", &batch(5..=8, "p")).await;
    // `lake1`: another catalog, whose commits interleave with the first's.
    let mut second = make(Some(5)).await;
    create(&second, "t").await;
    second.append("t", &batch(1..=4, "s")).await;
    first.append("versions", &batch(7..=7, "w")).await;
    second.append_parquet("t", &batch(10..=19, "s")).await;
    second
        .sql("DELETE FROM lake.main.t WHERE id IN (2, 11)")
        .await
        .unwrap();
    // `lake2`: a fork of the first catalog's `t`.
    let mut forked = make(Some(5)).await;
    fork_t(&manager, &first, &forked).await;
    forked.append("t", &batch(500..=501, "f")).await;

    let first_tables = ["t", "versions", "parts", "plain"];
    let before = (
        observe(&first, &first_tables).await,
        observe(&second, &["t"]).await,
        observe(&forked, &["t"]).await,
    );
    let created_shape = shape(&pool).await;
    let files_before: i64 = sqlx::query_scalar("SELECT count(*) FROM ducklake_data_file")
        .fetch_one(&pool)
        .await
        .unwrap();

    downgrade(&pool).await;
    for columns in inlined_system_columns(&pool).await.values() {
        assert_eq!(columns, &BARE.map(str::to_string).to_vec());
    }
    assert_refused_until_migrated(&pool, 1).await;

    migrate_multicatalog_schema(&pool).await.unwrap();

    assert_eq!(shape(&pool).await, created_shape);
    assert_eq!(version_rows(&pool).await["version"], "1.1");
    let inlined = inlined_system_columns(&pool).await;
    assert!(inlined.len() >= 5, "{inlined:?}");
    for (table, columns) in &inlined {
        assert_eq!(columns, &PREFIXED.map(str::to_string).to_vec(), "{table}");
    }
    reopen(&pool, &mut first, "lake0", Some(5)).await;
    reopen(&pool, &mut second, "lake1", Some(5)).await;
    reopen(&pool, &mut forked, "lake2", Some(5)).await;
    let after = (
        observe(&first, &first_tables).await,
        observe(&second, &["t"]).await,
        observe(&forked, &["t"]).await,
    );
    assert_eq!(after.0, before.0);
    assert_eq!(after.1, before.1);
    assert_eq!(after.2, before.2);
    assert_eq!(
        sqlx::query_scalar::<_, i64>("SELECT count(*) FROM ducklake_data_file")
            .fetch_one(&pool)
            .await
            .unwrap(),
        files_before
    );

    // The migrated store is written as a new one is. Inlined and Parquet
    // appends, to the table with several inlined data tables too.
    first.append("t", &batch(200..=201, "n")).await;
    first.append("versions", &batch(8..=9, "n")).await;
    first.append_parquet("parts", &batch(9..=12, "p")).await;
    second.append("t", &batch(5..=6, "n")).await;
    assert!(ids(&first.rows("t").await).is_superset(&BTreeSet::from([200, 201])));
    assert_eq!(ids(&first.rows("versions").await), (1..=9).collect());
    assert_eq!(ids(&first.rows("parts").await), (1..=12).collect());
    // Deletes of an inlined row and of rows in both Parquet files, and updates
    // of an inlined row and of a Parquet row.
    first
        .sql("DELETE FROM lake.main.t WHERE id IN (100, 12, 31)")
        .await
        .unwrap();
    first
        .sql("UPDATE lake.main.t SET v = 'u' WHERE id IN (102, 33)")
        .await
        .unwrap();
    first
        .sql("UPDATE lake.main.versions SET v = 'w' WHERE id = 1")
        .await
        .unwrap();
    let rows = first.rows("t").await;
    let expected_ids: BTreeSet<i64> = (9..=20)
        .chain(30..=40)
        .chain([102, 200, 201])
        .filter(|id| ![12, 15, 16, 31].contains(id))
        .collect();
    assert_eq!(ids(&rows), expected_ids);
    for id in [102, 33] {
        assert!(
            rows.iter().any(|row| row.ends_with(&format!(",{id},u"))),
            "{rows:?}"
        );
    }
    assert!(
        first
            .rows("versions")
            .await
            .iter()
            .any(|row| row.ends_with(",1,w"))
    );
    for (table, columns) in inlined_system_columns(&pool).await {
        assert_eq!(columns, PREFIXED.map(str::to_string).to_vec(), "{table}");
    }
    // A flush, then a merge, leave the rows and their row ids.
    let ctx = SessionContext::new();
    first
        .catalog()
        .flush_inlined_data(&ctx.state(), None, None)
        .await
        .unwrap();
    assert_eq!(first.inlined_rows("t"), 0);
    assert_eq!(first.rows("t").await, rows);
    let parts = first.rows("parts").await;
    let plain = first.rows("plain").await;
    let (ctx, table) = first.table("plain").await;
    let merged = table
        .merge_adjacent_files(&ctx.state(), datafusion_ducklake::MergeOptions::default())
        .await
        .unwrap();
    assert_eq!(merged.files_created, 1, "{merged:?}");
    assert_eq!(first.data_files("plain"), 1);
    assert_eq!(first.rows("plain").await, plain);
    // Expiry by time, which compares `snapshot_time`: everything but the head.
    let head = first.head();
    let expired = manager
        .expire_snapshots_in_catalog(
            "lake0",
            datafusion_ducklake::maintenance::ExpireCriteria::OlderThan(
                chrono::Utc::now() + chrono::TimeDelta::seconds(5),
            ),
        )
        .await
        .unwrap();
    assert!(expired.len() > 10, "{expired:?}");
    assert!(expired.iter().all(|snapshot| snapshot.snapshot_id != head));
    assert_eq!(first.rows("t").await, rows);
    assert_eq!(first.rows("parts").await, parts);
    assert_eq!(first.rows("plain").await, plain);
    // The other catalogs are as they were, but for the second's append.
    assert_eq!(observe(&forked, &["t"]).await, before.2);
    assert_eq!(ids(&second.rows("t").await).len(), 14);
    // A fork of the migrated table, and a write to it.
    first.append("t", &batch(300..=301, "n")).await;
    let again = make(Some(5)).await;
    fork_t(&manager, &first, &again).await;
    assert_eq!(again.rows("t").await, first.rows("t").await);
    again.append("t", &batch(600..=600, "f")).await;
    assert!(ids(&again.rows("t").await).contains(&600));
    assert!(!ids(&first.rows("t").await).contains(&600));
}

/// Register `count` inlined data tables of tables `first_table_id` on, in the
/// DuckLake 1.0 layout, each holding one row.
async fn register_bare_inlined_tables(pool: &PgPool, first_table_id: i64, count: i64) {
    let mut next = first_table_id;
    while next < first_table_id + count {
        let end = (next + 200).min(first_table_id + count);
        let mut statements = String::new();
        for table_id in next..end {
            statements.push_str(&format!(
                "CREATE TABLE ducklake_inlined_data_{table_id}_1 (
                     row_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, id BIGINT);
                 INSERT INTO ducklake_inlined_data_{table_id}_1 VALUES (0, 1, NULL, {table_id});
                 INSERT INTO ducklake_inlined_data_tables
                     VALUES ({table_id}, 'ducklake_inlined_data_{table_id}_1', 1);\n"
            ));
        }
        let mut tx = pool.begin().await.unwrap();
        sqlx::raw_sql(AssertSqlSafe(statements))
            .execute(&mut *tx)
            .await
            .unwrap();
        tx.commit().await.unwrap();
        next = end;
    }
}

/// How many registered inlined data tables have each layout: `(bare, prefixed)`.
async fn layouts(pool: &PgPool) -> (usize, usize) {
    let tables = inlined_system_columns(pool).await;
    let bare = tables
        .values()
        .filter(|columns| columns[..] == BARE.map(str::to_string))
        .count();
    let prefixed = tables
        .values()
        .filter(|columns| columns[..] == PREFIXED.map(str::to_string))
        .count();
    assert_eq!(bare + prefixed, tables.len(), "{tables:?}");
    (bare, prefixed)
}

/// A migration that stops between two batches of renames leaves a store that
/// every opener of this release refuses, with some inlined data tables
/// renamed and no format or layout version recorded; running the migration
/// again, here from two processes at once, completes it.
///
/// The migration is stopped by a lock: another session holds one inlined data
/// table, which is in the third batch, and the migration's pool gives up on a
/// lock after a second.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_interrupted_migration_is_completed_by_the_next() {
    let (_container, port) = start().await;
    let pool = database(port, "store").await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    let make = multicatalog(pool.clone());
    let mut lake = make(Some(5)).await;
    create(&lake, "t").await;
    lake.append("t", &batch(1..=3, "i")).await;
    lake.sql("DELETE FROM lake.main.t WHERE id = 2")
        .await
        .unwrap();
    let before = observe(&lake, &["t"]).await;
    downgrade(&pool).await;
    // Table names sort as text, and these sort after the catalog's own table.
    register_bare_inlined_tables(&pool, 900_000, 260).await;
    let total = inlined_system_columns(&pool).await.len();
    assert!(total > 260);
    let created = version_rows(&pool).await;

    let mut held = pool.begin().await.unwrap();
    sqlx::query("LOCK TABLE ducklake_inlined_data_900230_1 IN ACCESS SHARE MODE")
        .execute(&mut *held)
        .await
        .unwrap();
    let interrupted = migrate_multicatalog_schema(&impatient_pool(&url(port, "store")).await).await;
    assert!(
        matches!(&interrupted, Err(DuckLakeError::Sqlx(error)) if error.to_string().contains("lock timeout")),
        "{interrupted:?}"
    );

    // Two batches of 100 tables are renamed and the rest are not; the catalog
    // tables have the new columns; nothing records the format or the layout.
    let (bare, prefixed) = layouts(&pool).await;
    assert_eq!((bare, prefixed), (total - 200, 200));
    assert_eq!(version_rows(&pool).await, created);
    assert_eq!(created.get("version"), None);
    assert_eq!(created["datafusion_ducklake_multicatalog_version"], "2");
    assert_refused_until_migrated(&pool, 1).await;
    held.rollback().await.unwrap();

    let other = PgPool::connect(&url(port, "store")).await.unwrap();
    let (one, two) = tokio::join!(
        migrate_multicatalog_schema(&pool),
        migrate_multicatalog_schema(&other)
    );
    one.unwrap();
    two.unwrap();

    assert_eq!(layouts(&pool).await, (0, total));
    let recorded = version_rows(&pool).await;
    assert_eq!(recorded["version"], "1.1");
    assert_eq!(recorded["datafusion_ducklake_multicatalog_version"], "3");
    assert_eq!(
        recorded["datafusion_ducklake_multicatalog_min_version"],
        "3"
    );
    let duplicates: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM (SELECT key FROM ducklake_metadata WHERE scope IS NULL
                               GROUP BY key HAVING count(*) > 1) AS repeated",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(duplicates, 0);
    reopen(&pool, &mut lake, "lake0", Some(5)).await;
    assert_eq!(observe(&lake, &["t"]).await, before);
    lake.append("t", &batch(4..=4, "i")).await;
    assert_eq!(ids(&lake.rows("t").await), BTreeSet::from([1, 3, 4]));
}

/// A user column named like a DuckLake 1.1 system column, which a DuckLake
/// 1.0 inlined data table may have, stops the migration before it changes
/// anything, as official's migration refuses the table.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_colliding_column_name_stops_the_migration_before_any_change() {
    let (_container, port) = start().await;
    let pool = database(port, "store").await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    downgrade(&pool).await;
    register_bare_inlined_tables(&pool, 900_000, 3).await;
    sqlx::raw_sql(
        "ALTER TABLE ducklake_inlined_data_900002_1 ADD COLUMN \"_ducklake_row_id\" BIGINT",
    )
    .execute(&pool)
    .await
    .unwrap();
    let before = (shape(&pool).await, layouts(&pool).await);

    let refused = migrate_multicatalog_schema(&pool).await;

    assert!(
        matches!(&refused, Err(DuckLakeError::InvalidConfig(message))
            if message.contains("colliding with the renamed metadata column")),
        "{refused:?}"
    );
    assert_eq!((shape(&pool).await, layouts(&pool).await), before);
}

/// The migration of a store with thousands of inlined data tables
/// (`MULTICATALOG_MIGRATION_TABLES`, default 8000), on a PostgreSQL server
/// with its default settings: it renames every table without exhausting the
/// lock table, which renaming them all in one transaction does. Prints the
/// wall time. Run with `--run-ignored`.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn a_store_with_thousands_of_inlined_tables_migrates() {
    let tables: i64 = std::env::var("MULTICATALOG_MIGRATION_TABLES")
        .ok()
        .and_then(|tables| tables.parse().ok())
        .unwrap_or(8000);
    let (_container, port) = start().await;
    let pool = database(port, "store").await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    downgrade(&pool).await;
    let created = std::time::Instant::now();
    register_bare_inlined_tables(&pool, 900_000, tables).await;
    println!(
        "created {tables} inlined data tables in {:?}",
        created.elapsed()
    );
    let settings: (String, String) = sqlx::query_as(
        "SELECT current_setting('max_locks_per_transaction'), current_setting('max_connections')",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    println!(
        "max_locks_per_transaction = {}, max_connections = {}",
        settings.0, settings.1
    );

    let mut statements = String::new();
    for table_id in 900_000..900_000 + tables {
        statements.push_str(&format!(
            "ALTER TABLE ducklake_inlined_data_{table_id}_1 RENAME COLUMN row_id TO _ducklake_row_id;\n"
        ));
    }
    let mut tx = pool.begin().await.unwrap();
    let one_transaction = sqlx::raw_sql(AssertSqlSafe(statements))
        .execute(&mut *tx)
        .await;
    tx.rollback().await.unwrap();
    println!(
        "renaming all of them in one transaction: {}",
        match &one_transaction {
            Ok(_) => "succeeded".to_string(),
            Err(error) => format!("failed: {error}"),
        }
    );

    let started = std::time::Instant::now();
    migrate_multicatalog_schema(&pool).await.unwrap();
    println!(
        "migrate_multicatalog_schema over {tables} inlined data tables took {:?}",
        started.elapsed()
    );
    assert_eq!(layouts(&pool).await, (0, tables as usize));
    assert_eq!(version_rows(&pool).await["version"], "1.1");
}
