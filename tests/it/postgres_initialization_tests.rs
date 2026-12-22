#![cfg(feature = "write-postgres")]
//! Opening, initializing and migrating both PostgreSQL layouts: a current
//! store costs one statement and waits behind no writer, migrating a store
//! missing what this release creates brings it back, and initializations
//! racing on a new store leave every relation in place.

use datafusion_ducklake::metadata_writer::MetadataWriter;
use datafusion_ducklake::{
    DuckLakeError, PostgresSingleCatalogMetadataWriter, initialize_multicatalog_schema,
    migrate_multicatalog_schema,
};
use sqlx::postgres::{PgPool, PgPoolOptions};
use sqlx::{AssertSqlSafe, Executor, Postgres, Transaction};
use testcontainers::runners::AsyncRunner;
use testcontainers::{ContainerAsync, ImageExt};
use testcontainers_modules::postgres::Postgres as PostgresImage;

async fn start() -> (ContainerAsync<PostgresImage>, String) {
    let container = PostgresImage::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
    (container, url)
}

/// A container whose `pg_stat_statements` counts every statement sent to it.
async fn start_counting() -> (ContainerAsync<PostgresImage>, String) {
    let container = PostgresImage::default()
        .with_cmd(["-c", "fsync=off", "-c", "shared_preload_libraries=pg_stat_statements"])
        .start()
        .await
        .unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
    let pool = PgPool::connect(&url).await.unwrap();
    sqlx::query("CREATE EXTENSION pg_stat_statements")
        .execute(&pool)
        .await
        .unwrap();
    (container, url)
}

/// Run `operation` and count the statements sent meanwhile, other than this
/// count's own.
async fn statements_sent<F: std::future::Future<Output = ()>>(pool: &PgPool, operation: F) -> i64 {
    sqlx::query("SELECT pg_stat_statements_reset()")
        .execute(pool)
        .await
        .unwrap();
    operation.await;
    sqlx::query_scalar(
        "SELECT COALESCE(SUM(calls), 0)::BIGINT FROM pg_stat_statements
         WHERE query NOT LIKE '%pg_stat_statements%'",
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

async fn pool(url: &str) -> PgPool {
    PgPoolOptions::new()
        .max_connections(20)
        .connect(url)
        .await
        .unwrap()
}

/// A pool whose statements fail after waiting a second for a lock.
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

/// Every catalog table, and every index that backs no constraint.
async fn relations(pool: &PgPool) -> Vec<(String, bool)> {
    sqlx::query_as(
        "SELECT c.relname::text, c.relkind = 'i'
         FROM pg_class c
         LEFT JOIN pg_index i ON i.indexrelid = c.oid
         LEFT JOIN pg_class t ON t.oid = coalesce(i.indrelid, c.oid)
         WHERE c.relnamespace = 'public'::regnamespace
           AND t.relname LIKE 'ducklake\\_%'
           AND (c.relkind = 'r'
                OR (c.relkind = 'i'
                    AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conindid = c.oid)))
         ORDER BY 1",
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

/// Hold the lock a writer holds on every catalog table but `except`, which
/// conflicts with every lock DDL takes, until the transaction ends.
async fn hold_writer_locks_except(pool: &PgPool, except: &str) -> Transaction<'static, Postgres> {
    let tables = relations(pool)
        .await
        .into_iter()
        .filter(|(name, index)| !index && name != except)
        .map(|(name, _)| name)
        .collect::<Vec<_>>();
    let mut tx = pool.begin().await.unwrap();
    sqlx::query(AssertSqlSafe(format!(
        "LOCK TABLE {} IN ROW EXCLUSIVE MODE",
        tables.join(", ")
    )))
    .execute(&mut *tx)
    .await
    .unwrap();
    tx
}

/// How many of `columns` exist, as `(table, column)`.
async fn columns_present(pool: &PgPool, columns: &[(&str, &str)]) -> i64 {
    let (tables, names): (Vec<_>, Vec<_>) = columns
        .iter()
        .map(|(table, column)| (table.to_string(), column.to_string()))
        .unzip();
    sqlx::query_scalar(
        "SELECT count(*) FROM unnest($1::text[], $2::text[]) AS c(tbl, col)
         JOIN pg_attribute a ON a.attrelid = to_regclass(c.tbl) AND a.attname = c.col
         WHERE NOT a.attisdropped",
    )
    .bind(tables)
    .bind(names)
    .fetch_one(pool)
    .await
    .unwrap()
}

async fn reset(pool: &PgPool) {
    sqlx::raw_sql("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
        .execute(pool)
        .await
        .unwrap();
}

/// Forget the layout version under `key`, as an earlier release left none. The
/// test may have dropped `ducklake_metadata` itself.
async fn forget_layout_version(pool: &PgPool, key: &str) {
    let _ = sqlx::query("DELETE FROM ducklake_metadata WHERE key = $1 OR ($1 = 'datafusion_ducklake_version' AND key = 'version')")
        .bind(key)
        .execute(pool)
        .await;
}

/// Migrate the multicatalog store as one an earlier release left, creating it
/// when a test dropped `ducklake_metadata`.
async fn migrate_multicatalog(pool: &PgPool) {
    forget_layout_version(pool, "datafusion_ducklake_multicatalog_version").await;
    match migrate_multicatalog_schema(pool).await {
        Err(DuckLakeError::InvalidConfig(_)) => initialize_multicatalog_schema(pool).await.unwrap(),
        result => result.unwrap(),
    }
}

/// Migrate the single catalog as one an earlier release left, creating it
/// when a test dropped `ducklake_metadata`.
async fn migrate_single(pool: &PgPool) {
    forget_layout_version(pool, "datafusion_ducklake_version").await;
    match PostgresSingleCatalogMetadataWriter::migrate_pool(pool).await {
        Err(DuckLakeError::InvalidConfig(_)) => initialize_single(pool).await.unwrap(),
        result => result.unwrap(),
    }
}

async fn initialize_single(pool: &PgPool) -> datafusion_ducklake::Result<()> {
    PostgresSingleCatalogMetadataWriter::from_pool(pool.clone())
        .await?
        .initialize_schema()
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn initializing_a_current_multicatalog_store_waits_behind_no_writer() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    let held = hold_writer_locks_except(&pool, "").await;

    let result = initialize_multicatalog_schema(&impatient_pool(&url).await).await;
    held.rollback().await.unwrap();

    result.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn initializing_a_current_single_catalog_waits_behind_no_writer() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_single(&pool).await.unwrap();
    let held = hold_writer_locks_except(&pool, "").await;

    let result = initialize_single(&impatient_pool(&url).await).await;
    held.rollback().await.unwrap();

    result.unwrap();
}

/// Migrating a store that lacks one index locks only that index's table, so it
/// proceeds while writers hold every other table.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn upgrading_a_multicatalog_store_locks_only_what_it_changes() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    sqlx::query("DROP INDEX idx_catalog_schema_map_schema")
        .execute(&pool)
        .await
        .unwrap();
    forget_layout_version(&pool, "datafusion_ducklake_multicatalog_version").await;
    let held = hold_writer_locks_except(&pool, "ducklake_catalog_schema_map").await;

    let result = migrate_multicatalog_schema(&impatient_pool(&url).await).await;
    held.rollback().await.unwrap();
    let restored: bool =
        sqlx::query_scalar("SELECT to_regclass('idx_catalog_schema_map_schema') IS NOT NULL")
            .fetch_one(&pool)
            .await
            .unwrap();

    result.unwrap();
    assert!(restored);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn initializing_a_current_multicatalog_store_sends_one_statement() {
    let (_container, url) = start_counting().await;
    let counter = pool(&url).await;
    let initializer = pool(&url).await;
    initialize_multicatalog_schema(&initializer).await.unwrap();

    let sent = statements_sent(&counter, async {
        initialize_multicatalog_schema(&initializer).await.unwrap();
    })
    .await;

    assert_eq!(sent, 1);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn initializing_a_current_single_catalog_sends_one_statement() {
    let (_container, url) = start_counting().await;
    let counter = pool(&url).await;
    let initializer = pool(&url).await;
    initialize_single(&initializer).await.unwrap();

    let opened = statements_sent(&counter, async {
        PostgresSingleCatalogMetadataWriter::from_pool(initializer.clone())
            .await
            .unwrap();
    })
    .await;
    let writer = PostgresSingleCatalogMetadataWriter::from_pool(initializer.clone())
        .await
        .unwrap();
    let initialized = statements_sent(&counter, async {
        writer.initialize_schema().unwrap();
    })
    .await;

    assert_eq!((opened, initialized), (1, 1));
}

/// Each table and index a new multicatalog store has, but `ducklake_catalog`,
/// comes back when it is dropped and the store migrated.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_migration_restores_every_relation() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    let created = relations(&pool).await;

    let mut missing = Vec::new();
    // `ducklake_catalog` is how a store with no layout version is told to be a
    // multicatalog one, so a store without either is refused, not migrated.
    for (name, index) in created
        .iter()
        .filter(|(name, _)| name != "ducklake_catalog")
    {
        let kind = if *index {
            "INDEX"
        } else {
            "TABLE"
        };
        sqlx::query(AssertSqlSafe(format!("DROP {kind} {name} CASCADE")))
            .execute(&pool)
            .await
            .unwrap();
        migrate_multicatalog(&pool).await;
        if !relations(&pool).await.contains(&(name.clone(), *index)) {
            missing.push(name.clone());
        }
    }

    assert!(created.len() > 25, "{created:?}");
    assert_eq!(missing, Vec::<String>::new());
    assert_eq!(relations(&pool).await, created);
}

/// Each table and index a new single catalog has comes back when it is
/// dropped and the catalog migrated.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn single_catalog_migration_restores_every_relation() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_single(&pool).await.unwrap();
    let created = relations(&pool).await;

    // Migration brings a catalog an earlier release created to this layout
    // and keeps its DuckLake format, so it creates no table only 1.1 has.
    const FORMAT_1_1_ONLY: &str = "ducklake_view_column_tag";
    assert!(created.contains(&(FORMAT_1_1_ONLY.to_string(), false)));

    let mut missing = Vec::new();
    for (name, index) in created.iter().filter(|(name, _)| name != FORMAT_1_1_ONLY) {
        let kind = if *index {
            "INDEX"
        } else {
            "TABLE"
        };
        sqlx::query(AssertSqlSafe(format!("DROP {kind} {name} CASCADE")))
            .execute(&pool)
            .await
            .unwrap();
        migrate_single(&pool).await;
        if !relations(&pool).await.contains(&(name.clone(), *index)) {
            missing.push(name.clone());
        }
    }

    assert!(created.len() > 25, "{created:?}");
    assert_eq!(missing, Vec::<String>::new());
    assert_eq!(relations(&pool).await, created);
}

/// A store an earlier release left with a single-column `ducklake_column` key,
/// a `NOT NULL` `changes_made`, an absolute-path index and invalid indexes,
/// as an interrupted `CREATE INDEX CONCURRENTLY` leaves, is brought to the
/// current shape.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_migration_restores_the_current_shape() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    sqlx::raw_sql(
        "ALTER TABLE ducklake_column DROP CONSTRAINT ducklake_column_pkey;
         ALTER TABLE ducklake_column ADD PRIMARY KEY (column_id);
         ALTER TABLE ducklake_snapshot_changes ALTER COLUMN changes_made SET NOT NULL;
         CREATE INDEX idx_data_file_absolute_path ON ducklake_data_file (path);
         UPDATE pg_index SET indisvalid = false
         WHERE indexrelid IN ('idx_file_column_stats_table_file_column'::regclass,
                              'idx_ducklake_column_live'::regclass);",
    )
    .execute(&pool)
    .await
    .unwrap();

    migrate_multicatalog(&pool).await;
    let (key_columns, changes_not_null, absolute, valid): (i32, bool, bool, bool) = sqlx::query_as(
        "SELECT (SELECT array_length(conkey, 1) FROM pg_constraint
                     WHERE conrelid = 'ducklake_column'::regclass AND contype = 'p'),
                    (SELECT attnotnull FROM pg_attribute
                     WHERE attrelid = 'ducklake_snapshot_changes'::regclass
                       AND attname = 'changes_made'),
                    to_regclass('idx_data_file_absolute_path') IS NOT NULL,
                    (SELECT bool_and(indisvalid) FROM pg_index
                     WHERE indexrelid IN ('idx_file_column_stats_table_file_column'::regclass,
                                          'idx_ducklake_column_live'::regclass))",
    )
    .fetch_one(&pool)
    .await
    .unwrap();

    assert_eq!(key_columns, 3);
    assert!(!changes_not_null);
    assert!(!absolute);
    assert!(valid);
}

/// A single catalog missing a counter, with an unslashed `data_path`, a case
/// variant of `true`, a `NOT NULL` `changes_made` and an invalid index is
/// brought up to date by `migrate`.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn single_catalog_migration_fixes_earlier_data() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_single(&pool).await.unwrap();
    sqlx::raw_sql(
        "DELETE FROM ducklake_metadata WHERE key = 'next_snapshot_id';
         INSERT INTO ducklake_metadata (key, value) VALUES
             ('data_path', '/lake'), ('sort_on_insert', 'TRUE');
         ALTER TABLE ducklake_snapshot_changes ALTER COLUMN changes_made SET NOT NULL;
         UPDATE pg_index SET indisvalid = false
         WHERE indexrelid = 'idx_file_partition_value_table_key'::regclass;",
    )
    .execute(&pool)
    .await
    .unwrap();

    migrate_single(&pool).await;
    let (counter, data_path, sort_on_insert, changes_not_null, valid): (
        bool,
        String,
        String,
        bool,
        bool,
    ) = sqlx::query_as(
        "SELECT EXISTS (SELECT 1 FROM ducklake_metadata WHERE key = 'next_snapshot_id'),
                (SELECT value FROM ducklake_metadata WHERE key = 'data_path'),
                (SELECT value FROM ducklake_metadata WHERE key = 'sort_on_insert'),
                (SELECT attnotnull FROM pg_attribute
                 WHERE attrelid = 'ducklake_snapshot_changes'::regclass
                   AND attname = 'changes_made'),
                (SELECT indisvalid FROM pg_index
                 WHERE indexrelid = 'idx_file_partition_value_table_key'::regclass)",
    )
    .fetch_one(&pool)
    .await
    .unwrap();

    assert!(counter);
    assert_eq!(data_path, "/lake/");
    assert_eq!(sort_on_insert, "true");
    assert!(!changes_not_null);
    assert!(valid);
}

/// Columns an earlier release lacked, dropped from a store, come back when it
/// is migrated.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_migration_restores_added_columns() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    let added = [
        ("ducklake_metadata", "scope_id"),
        ("ducklake_column", "default_value_dialect"),
        ("ducklake_data_file", "partition_id"),
        (
            "ducklake_files_scheduled_for_deletion",
            "scheduled_by_owner",
        ),
    ];
    for (table, column) in added {
        sqlx::query(AssertSqlSafe(format!(
            "ALTER TABLE {table} DROP COLUMN {column}"
        )))
        .execute(&pool)
        .await
        .unwrap();
    }

    migrate_multicatalog(&pool).await;

    assert_eq!(columns_present(&pool, &added).await, added.len() as i64);
}

/// Columns an earlier release lacked, dropped from a catalog, come back when
/// it is migrated.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn single_catalog_migration_restores_added_columns() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_single(&pool).await.unwrap();
    let added = [
        ("ducklake_snapshot", "next_file_id"),
        ("ducklake_column", "default_value_dialect"),
        ("ducklake_metadata", "scope_id"),
    ];
    for (table, column) in added {
        sqlx::query(AssertSqlSafe(format!(
            "ALTER TABLE {table} DROP COLUMN {column}"
        )))
        .execute(&pool)
        .await
        .unwrap();
    }

    migrate_single(&pool).await;

    assert_eq!(columns_present(&pool, &added).await, added.len() as i64);
}

/// A store an earlier release left, with no layout version, is refused by
/// every writer of either layout until it is migrated, once. A multicatalog
/// store is refused by its read provider too: its migration is several
/// transactions, and a store without the layout version may be partly
/// converted.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_earlier_release_store_is_refused_until_migrated() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_single(&pool).await.unwrap();
    // An earlier release's catalog has written a snapshot.
    {
        use datafusion_ducklake::metadata_writer::MetadataWriter;
        PostgresSingleCatalogMetadataWriter::from_pool(pool.clone())
            .await
            .unwrap()
            .create_snapshot()
            .unwrap();
    }
    forget_layout_version(&pool, "datafusion_ducklake_version").await;
    let single = PostgresSingleCatalogMetadataWriter::from_pool(pool.clone()).await;
    PostgresSingleCatalogMetadataWriter::migrate_pool(&pool)
        .await
        .unwrap();
    let single_after = PostgresSingleCatalogMetadataWriter::from_pool(pool.clone()).await;
    reset(&pool).await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    let catalog = datafusion_ducklake::MulticatalogManager::new(pool.clone())
        .create_catalog("c")
        .await
        .unwrap();
    {
        use datafusion_ducklake::metadata_writer::MetadataWriter;
        datafusion_ducklake::PostgresMetadataWriter::with_pool(pool.clone(), catalog)
            .await
            .unwrap()
            .create_snapshot()
            .unwrap();
    }
    forget_layout_version(&pool, "datafusion_ducklake_multicatalog_version").await;
    let multi = datafusion_ducklake::PostgresMetadataWriter::with_pool(pool.clone(), catalog).await;
    let managed = datafusion_ducklake::MulticatalogManager::new(pool.clone())
        .create_catalog("d")
        .await;
    let read = {
        use datafusion_ducklake::MetadataProvider;
        datafusion_ducklake::MulticatalogProvider::with_pool_and_id(pool.clone(), catalog)
            .await
            .unwrap()
            .get_current_snapshot()
    };
    let initialized = initialize_multicatalog_schema(&pool).await;
    migrate_multicatalog_schema(&pool).await.unwrap();
    let multi_after =
        datafusion_ducklake::PostgresMetadataWriter::with_pool(pool.clone(), catalog).await;

    assert!(
        matches!(single, Err(DuckLakeError::MigrationRequired(_))),
        "{single:?}"
    );
    assert!(single_after.is_ok(), "{single_after:?}");
    assert!(
        matches!(multi, Err(DuckLakeError::MigrationRequired(_))),
        "{multi:?}"
    );
    assert!(
        matches!(managed, Err(DuckLakeError::MigrationRequired(_))),
        "{managed:?}"
    );
    assert!(
        matches!(read, Err(DuckLakeError::MigrationRequired(_))),
        "{read:?}"
    );
    assert!(
        matches!(initialized, Err(DuckLakeError::MigrationRequired(_))),
        "{initialized:?}"
    );
    assert!(multi_after.is_ok(), "{multi_after:?}");
}

/// Record `version` under `key` and `min_version` under `min_key`, as a newer
/// release's migration would.
async fn stamp(pool: &PgPool, (key, version): (&str, u64), (min_key, min_version): (&str, u64)) {
    for (key, value) in [(key, version), (min_key, min_version)] {
        forget_layout_version(pool, key).await;
        sqlx::query("INSERT INTO ducklake_metadata (key, value) VALUES ($1, $2)")
            .bind(key)
            .bind(value.to_string())
            .execute(pool)
            .await
            .unwrap();
    }
}

async fn stamped(pool: &PgPool, key: &str) -> Vec<String> {
    sqlx::query_scalar("SELECT value FROM ducklake_metadata WHERE key = $1")
        .bind(key)
        .fetch_all(pool)
        .await
        .unwrap()
}

/// A multicatalog store a newer release migrated with an addition this
/// release can ignore keeps accepting this release's writers, readers and
/// manager, so a rolling deploy or a rollback across the newer release keeps
/// working; migrating it leaves its version alone. A store whose minimum
/// version is above this release's is refused by all three (#405).
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_newer_multicatalog_store_this_release_may_write_is_written() {
    use datafusion_ducklake::catalog_version::{
        MULTICATALOG_LAYOUT_VERSION as V, MULTICATALOG_LAYOUT_VERSION_KEY as KEY,
        MULTICATALOG_MIN_VERSION as MIN, MULTICATALOG_MIN_VERSION_KEY as MIN_KEY,
    };
    use datafusion_ducklake::{
        MetadataProvider, MulticatalogManager, MulticatalogProvider, PostgresMetadataWriter,
    };
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    let created = (stamped(&pool, KEY).await, stamped(&pool, MIN_KEY).await);
    let catalog = MulticatalogManager::new(pool.clone())
        .create_catalog("c")
        .await
        .unwrap();
    stamp(&pool, (KEY, V + 1), (MIN_KEY, V)).await;

    let written = async {
        PostgresMetadataWriter::with_pool(pool.clone(), catalog)
            .await?
            .create_snapshot()
    }
    .await;
    let connected = MulticatalogManager::connect(&url, 2).await.map(drop);
    let initialized = initialize_multicatalog_schema(&pool).await;
    let migrated = migrate_multicatalog_schema(&pool).await;
    let managed = MulticatalogManager::new(pool.clone())
        .create_catalog("d")
        .await
        .map(drop);
    let provider = async || {
        MulticatalogProvider::with_pool_and_id(pool.clone(), catalog)
            .await
            .unwrap()
    };
    let read = provider().await.get_current_snapshot();
    let versions = (stamped(&pool, KEY).await, stamped(&pool, MIN_KEY).await);
    stamp(&pool, (KEY, V + 1), (MIN_KEY, V + 1)).await;
    let refused = PostgresMetadataWriter::with_pool(pool.clone(), catalog).await;
    let refused_managed = MulticatalogManager::new(pool.clone())
        .create_catalog("e")
        .await;
    let refused_reads = [
        provider().await.get_current_snapshot().map(drop),
        provider().await.begin_consistent_read().map(drop),
        provider().await.begin_read_session().await.map(drop),
        MulticatalogProvider::with_pool(pool.clone(), "c")
            .await
            .unwrap()
            .get_current_snapshot()
            .map(drop),
    ];

    assert_eq!(created, (vec![V.to_string()], vec![MIN.to_string()]));
    assert!(written.is_ok(), "{written:?}");
    assert!(connected.is_ok(), "{connected:?}");
    assert!(initialized.is_ok(), "{initialized:?}");
    assert!(migrated.is_ok(), "{migrated:?}");
    assert!(managed.is_ok(), "{managed:?}");
    assert!(read.is_ok(), "{read:?}");
    assert_eq!(versions, (vec![(V + 1).to_string()], vec![V.to_string()]));
    assert!(
        matches!(refused, Err(DuckLakeError::Unsupported(_))),
        "{refused:?}"
    );
    assert!(
        matches!(refused_managed, Err(DuckLakeError::Unsupported(_))),
        "{refused_managed:?}"
    );
    for read in refused_reads {
        assert!(
            matches!(&read, Err(DuckLakeError::Unsupported(message))
                if message.contains("newer than this release reads")),
            "{read:?}"
        );
    }
}

/// The single-catalog layout, as
/// [`a_newer_multicatalog_store_this_release_may_write_is_written`].
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_newer_single_catalog_this_release_may_write_is_written() {
    use datafusion_ducklake::catalog_version::{
        LAYOUT_VERSION as V, LAYOUT_VERSION_KEY as KEY, MIN_VERSION as MIN,
        MIN_VERSION_KEY as MIN_KEY,
    };
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_single(&pool).await.unwrap();
    let created = (stamped(&pool, KEY).await, stamped(&pool, MIN_KEY).await);
    stamp(&pool, (KEY, V + 1), (MIN_KEY, V)).await;

    let written = async {
        PostgresSingleCatalogMetadataWriter::from_pool(pool.clone())
            .await?
            .create_snapshot()
    }
    .await;
    let initialized = initialize_single(&pool).await;
    let migrated = PostgresSingleCatalogMetadataWriter::migrate_pool(&pool).await;
    let read = || {
        use datafusion_ducklake::MetadataProvider;
        datafusion_ducklake::PostgresMetadataProvider::from_pool(pool.clone())
            .get_current_snapshot()
    };
    let compatible_read = read();
    let versions = (stamped(&pool, KEY).await, stamped(&pool, MIN_KEY).await);
    stamp(&pool, (KEY, V + 1), (MIN_KEY, V + 1)).await;
    let refused = PostgresSingleCatalogMetadataWriter::from_pool(pool.clone()).await;
    let refused_read = read();

    assert_eq!(created, (vec![V.to_string()], vec![MIN.to_string()]));
    assert!(written.is_ok(), "{written:?}");
    assert!(initialized.is_ok(), "{initialized:?}");
    assert!(migrated.is_ok(), "{migrated:?}");
    assert!(compatible_read.is_ok(), "{compatible_read:?}");
    assert_eq!(versions, (vec![(V + 1).to_string()], vec![V.to_string()]));
    assert!(
        matches!(refused, Err(DuckLakeError::Unsupported(_))),
        "{refused:?}"
    );
    assert!(
        matches!(&refused_read, Err(DuckLakeError::Unsupported(message))
            if message.contains("newer than this release reads")),
        "{refused_read:?}"
    );
}

/// A store an earlier release created, with no layout version, is refused by
/// the other layout's writers and migration alike: an unversioned store is
/// told apart by whether it has `ducklake_catalog`.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_unversioned_store_of_one_layout_is_refused_by_the_other() {
    use datafusion_ducklake::metadata_writer::MetadataWriter;
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_single(&pool).await.unwrap();
    PostgresSingleCatalogMetadataWriter::from_pool(pool.clone())
        .await
        .unwrap()
        .create_snapshot()
        .unwrap();
    forget_layout_version(&pool, "datafusion_ducklake_version").await;
    let multi_on_single = (
        initialize_multicatalog_schema(&pool).await,
        migrate_multicatalog_schema(&pool).await,
    );
    reset(&pool).await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    forget_layout_version(&pool, "datafusion_ducklake_multicatalog_version").await;
    let single_on_multi = (
        PostgresSingleCatalogMetadataWriter::from_pool(pool.clone())
            .await
            .map(drop),
        PostgresSingleCatalogMetadataWriter::migrate_pool(&pool).await,
    );

    for (what, result) in [
        ("multicatalog init on single", multi_on_single.0),
        ("multicatalog migrate on single", multi_on_single.1),
        ("single open on multicatalog", single_on_multi.0),
        ("single migrate on multicatalog", single_on_multi.1),
    ] {
        assert!(
            matches!(result, Err(DuckLakeError::Unsupported(_))),
            "{what}: {result:?}"
        );
    }
}

/// The multicatalog layout does not adopt a catalog official DuckDB created.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn the_multicatalog_layout_does_not_adopt_an_official_catalog() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    sqlx::raw_sql(
        "CREATE TABLE ducklake_metadata (key VARCHAR NOT NULL, value VARCHAR NOT NULL,
                                         scope VARCHAR, scope_id BIGINT);
         INSERT INTO ducklake_metadata (key, value) VALUES ('version', '1.0');",
    )
    .execute(&pool)
    .await
    .unwrap();

    let migrated = migrate_multicatalog_schema(&pool).await;

    assert!(
        matches!(migrated, Err(DuckLakeError::Unsupported(_))),
        "{migrated:?}"
    );
}

/// A role that reads and writes the catalog tables of a current store, without
/// owning them or `CREATE` on the schema, initializes it in either layout.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_role_without_ddl_privileges_initializes_a_current_store() {
    for multicatalog in [true, false] {
        let (_container, url) = start().await;
        let owner = pool(&url).await;
        if multicatalog {
            initialize_multicatalog_schema(&owner).await.unwrap();
        } else {
            initialize_single(&owner).await.unwrap();
        }
        sqlx::raw_sql(
            "CREATE ROLE writer LOGIN PASSWORD 'writer';
             REVOKE CREATE ON SCHEMA public FROM PUBLIC;
             GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO writer;
             GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO writer",
        )
        .execute(&owner)
        .await
        .unwrap();
        let writer = pool(&url.replace("postgres:postgres@", "writer:writer@")).await;

        let result = if multicatalog {
            initialize_multicatalog_schema(&writer).await
        } else {
            initialize_single(&writer).await
        };

        result.unwrap_or_else(|e| panic!("multicatalog {multicatalog}: {e}"));
    }
}

/// Initializations racing to create a new multicatalog store may fail some of
/// them, as in official DuckLake, but at least one succeeds, the store ends
/// with every relation a clean one has, and one more initialization succeeds.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn concurrent_initializations_of_a_new_multicatalog_store_leave_it_whole() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_multicatalog_schema(&pool).await.unwrap();
    let complete = relations(&pool).await;
    for round in 0..5 {
        reset(&pool).await;
        let results =
            futures::future::join_all((0..12).map(|_| initialize_multicatalog_schema(&pool))).await;
        let failed = results.iter().filter(|result| result.is_err()).count();
        let raced = relations(&pool).await;

        assert!(
            failed < results.len(),
            "round {round}: every initialization failed"
        );
        assert_eq!(raced, complete, "round {round}: {failed} failed");
        initialize_multicatalog_schema(&pool)
            .await
            .unwrap_or_else(|e| panic!("round {round}: {e}"));
    }
}

/// Initializations racing to create a new single catalog may fail some of
/// them, as in official DuckLake, but at least one succeeds, the catalog ends
/// with every relation a clean one has, and one more initialization succeeds.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn concurrent_initializations_of_a_new_single_catalog_leave_it_whole() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    initialize_single(&pool).await.unwrap();
    let complete = relations(&pool).await;
    for round in 0..5 {
        reset(&pool).await;
        let tasks = (0..12).map(|_| {
            let pool = pool.clone();
            tokio::spawn(async move { initialize_single(&pool).await })
        });
        let results = futures::future::join_all(tasks).await;
        let failed = results
            .into_iter()
            .map(|result| result.unwrap())
            .filter(|result| result.is_err())
            .count();
        let raced = relations(&pool).await;

        assert!(failed < 12, "round {round}: every initialization failed");
        assert_eq!(raced, complete, "round {round}: {failed} failed");
        initialize_single(&pool)
            .await
            .unwrap_or_else(|e| panic!("round {round}: {e}"));
    }
}

/// A store that layout version 1 left lacks the statistics indexes of version 2
/// (#403): `(table_id, column_id)` on both layouts, and `(table_id, data_file_id,
/// column_id)` on the single-catalog one. Both layouts refuse it until it is
/// migrated. Migrating creates the indexes and records version 2 with a minimum
/// version of 1, so a release at version 1 still reads and writes the store.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_layout_version_1_store_is_migrated_to_the_stats_column_index() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    for (layout, key) in [
        ("multicatalog", "datafusion_ducklake_multicatalog_version"),
        ("single", "datafusion_ducklake_version"),
    ] {
        reset(&pool).await;
        match layout {
            "multicatalog" => initialize_multicatalog_schema(&pool).await.unwrap(),
            _ => initialize_single(&pool).await.unwrap(),
        }
        let added = match layout {
            "multicatalog" => "idx_file_column_stats_table_column",
            _ => "idx_file_column_stats_table_column, idx_file_column_stats_table_file_column",
        };
        sqlx::query(AssertSqlSafe(format!("DROP INDEX {added}")))
            .execute(&pool)
            .await
            .unwrap_or_else(|e| panic!("{layout}: {e}"));
        sqlx::query("UPDATE ducklake_metadata SET value = '1' WHERE key = $1")
            .bind(key)
            .execute(&pool)
            .await
            .unwrap();

        let opened = match layout {
            "multicatalog" => initialize_multicatalog_schema(&pool).await,
            _ => initialize_single(&pool).await,
        };
        assert!(
            matches!(opened, Err(DuckLakeError::MigrationRequired(_))),
            "{layout}: {opened:?}"
        );
        match layout {
            "multicatalog" => migrate_multicatalog_schema(&pool).await.unwrap(),
            _ => PostgresSingleCatalogMetadataWriter::migrate_pool(&pool)
                .await
                .unwrap(),
        }
        let indexed: bool = sqlx::query_scalar(
            "SELECT to_regclass('idx_file_column_stats_table_column') IS NOT NULL
                AND to_regclass('idx_file_column_stats_table_file_column') IS NOT NULL",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        let min_key = key.replace("_version", "_min_version");
        let versions: Vec<(String, String)> = sqlx::query_as(
            "SELECT key, value FROM ducklake_metadata WHERE key IN ($1, $2) ORDER BY key",
        )
        .bind(key)
        .bind(&min_key)
        .fetch_all(&pool)
        .await
        .unwrap();

        assert!(indexed, "{layout}");
        use datafusion_ducklake::catalog_version::{
            LAYOUT_VERSION, MIN_VERSION, MULTICATALOG_LAYOUT_VERSION, MULTICATALOG_MIN_VERSION,
        };
        let (min, current) = match layout {
            "multicatalog" => (MULTICATALOG_MIN_VERSION, MULTICATALOG_LAYOUT_VERSION),
            _ => (MIN_VERSION, LAYOUT_VERSION),
        };
        assert_eq!(
            versions,
            [(min_key, min.to_string()), (key.to_string(), current.to_string())],
            "{layout}"
        );
    }
}

/// Fill the statistics table with `tables` tables of `files` files and
/// `columns` columns each.
async fn fill_stats(pool: &PgPool, tables: i64, files: i64, columns: i64) {
    sqlx::query(
        "INSERT INTO ducklake_file_column_stats
             (data_file_id, table_id, column_id, column_size_bytes, value_count,
              null_count, min_value, max_value)
         SELECT f, t, c, 100, 10, 0, '0', '9'
         FROM generate_series(1, $1::bigint) AS t,
              generate_series(1, $2::bigint) AS f,
              generate_series(1, $3::bigint) AS c",
    )
    .bind(tables)
    .bind(files)
    .bind(columns)
    .execute(pool)
    .await
    .unwrap();
    sqlx::query("ANALYZE ducklake_file_column_stats")
        .execute(pool)
        .await
        .unwrap();
}

/// The plan of `query`, run.
async fn plan(pool: &PgPool, query: &str) -> String {
    let lines: Vec<String> = sqlx::query_scalar(AssertSqlSafe(format!(
        "EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF) {query}"
    )))
    .fetch_all(pool)
    .await
    .unwrap();
    lines.join("\n")
}

/// A filtered listing reads one column's statistics per filtered column, then
/// every statistic of the files on each page. Both layouts index the first by
/// `(table_id, column_id)` and the second by `(table_id, data_file_id,
/// column_id)`, so each read touches only the rows it returns rather than every
/// statistic of the table (#403). The plans name the index, since another index
/// on `table_id` can also return just those rows when the planner picks it.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_stats_filter_reads_only_its_columns_statistics() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    for layout in ["multicatalog", "single"] {
        reset(&pool).await;
        match layout {
            "multicatalog" => initialize_multicatalog_schema(&pool).await.unwrap(),
            _ => initialize_single(&pool).await.unwrap(),
        }
        fill_stats(&pool, 2, 1_000, 20).await;
        // One statistics CTE body, as `stats_filter_sql` emits it.
        let column = plan(
            &pool,
            "SELECT data_file_id, min_value, max_value, value_count
             FROM ducklake_file_column_stats
             WHERE column_id = 3 AND table_id = 1",
        )
        .await;
        // The statistics of one page's files: 200 files of 20 columns.
        let page = plan(
            &pool,
            "SELECT data_file_id, column_id, min_value, max_value
             FROM ducklake_file_column_stats
             WHERE table_id = 1 AND data_file_id > 200 AND data_file_id <= 400
             ORDER BY data_file_id, column_id",
        )
        .await;

        for (plan, index, rows) in [
            (&column, "idx_file_column_stats_table_column", "rows=1000 "),
            (
                &page,
                "idx_file_column_stats_table_file_column",
                "rows=4000 ",
            ),
        ] {
            assert!(plan.contains(&format!(" on {index} ")), "{layout}:\n{plan}");
            assert!(plan.contains(rows), "{layout}:\n{plan}");
            assert!(!plan.contains("Rows Removed"), "{layout}:\n{plan}");
        }
    }
}

/// The index on `ducklake_delete_file (data_file_id)` reaches a layout version
/// 3 store by `migrate`, on both layouts. The minimum version stays 3, so a
/// release at version 3 still reads and writes the store.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_layout_version_3_store_is_migrated_to_the_delete_file_index() {
    let (_container, url) = start().await;
    let pool = pool(&url).await;
    for (multicatalog, key, min_key) in [
        (
            true,
            "datafusion_ducklake_multicatalog_version",
            "datafusion_ducklake_multicatalog_min_version",
        ),
        (
            false,
            "datafusion_ducklake_version",
            "datafusion_ducklake_min_version",
        ),
    ] {
        reset(&pool).await;
        let open = async || match multicatalog {
            true => initialize_multicatalog_schema(&pool).await,
            false => initialize_single(&pool).await,
        };
        let indexed = async || -> bool {
            sqlx::query_scalar(
                "SELECT COALESCE((SELECT indisvalid FROM pg_index
                     WHERE indexrelid = to_regclass('idx_ducklake_delete_file_data_file')), FALSE)",
            )
            .fetch_one(&pool)
            .await
            .unwrap()
        };
        open().await.unwrap();
        assert!(indexed().await, "{key}: a new store has the index");
        sqlx::query("DROP INDEX idx_ducklake_delete_file_data_file")
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query("UPDATE ducklake_metadata SET value = '3' WHERE key = $1")
            .bind(key)
            .execute(&pool)
            .await
            .unwrap();

        let opened = open().await;
        match multicatalog {
            true => migrate_multicatalog_schema(&pool).await.unwrap(),
            false => PostgresSingleCatalogMetadataWriter::migrate_pool(&pool)
                .await
                .unwrap(),
        }

        assert!(
            matches!(opened, Err(DuckLakeError::MigrationRequired(_))),
            "{key}: {opened:?}"
        );
        assert!(indexed().await, "{key}: migrate creates the index");
        assert_eq!(stamped(&pool, key).await, ["4"], "{key}");
        assert_eq!(stamped(&pool, min_key).await, ["3"], "{key}");
    }
}
