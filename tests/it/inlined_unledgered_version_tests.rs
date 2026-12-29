//! Inlined data tables registered under a schema version that
//! `ducklake_schema_versions` does not record.
//!
//! Before DuckLake 1.1 support, the first inlined write of a table registered
//! its inlined data table under a schema version the commit took, without a
//! ledger row. Once another schema change moved the catalog's version on and
//! the snapshots of that version expired, only the table's ledger still told
//! which columns the inlined table holds, and `migrate` records the version
//! from it. This release's writers do not leave that state, so [`unledgered`]
//! makes it from a catalog they wrote.

#![cfg(feature = "write-sqlite")]

use std::sync::Arc;

use arrow::array::{Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_ducklake::{DuckLakeError, DuckLakeWriteOptions};
use sqlx::AssertSqlSafe;

use crate::inlining_abstraction_tests::{Lake, MakeLake, batch, create};

/// One row `(id, v, w)`.
fn wide(id: i64) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("v", DataType::Utf8, true),
            Field::new("w", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![id])),
            Arc::new(StringArray::from(vec![format!("v{id}")])),
            Arc::new(StringArray::from(vec![format!("w{id}")])),
        ],
    )
    .unwrap()
}

/// `id,v,w` of every row, by id.
async fn rows(lake: &Lake) -> Vec<String> {
    let mut rows: Vec<String> = lake
        .rows("t")
        .await
        .iter()
        .map(|row| row.split_once(',').unwrap().1.to_string())
        .collect();
    rows.sort();
    rows
}

/// The statements that register the inlined data table `latest` of table `id`,
/// written at `inlined_at`, under the unrecorded `version`, as `name`.
fn unregister(id: i64, latest: &str, name: &str, version: i64, inlined_at: i64) -> [String; 4] {
    [
        format!("ALTER TABLE {latest} RENAME TO {name}"),
        format!("DELETE FROM ducklake_inlined_data_tables WHERE table_id = {id}"),
        format!("INSERT INTO ducklake_inlined_data_tables VALUES ({id}, '{name}', {version})"),
        format!(
            "UPDATE ducklake_snapshot SET schema_version = {version}
             WHERE snapshot_id = {inlined_at}"
        ),
    ]
}

/// The statements that expire the snapshot `inlined_at` and give the catalog
/// the layout version before the one that records the inlined versions.
fn expire(inlined_at: i64) -> [String; 2] {
    [
        format!("DELETE FROM ducklake_snapshot WHERE snapshot_id = {inlined_at}"),
        "UPDATE ducklake_metadata SET value = '3' WHERE value = '4'
         AND scope IS NULL"
            .to_string(),
    ]
}

/// A table `t` widened by `w`, with the row 2 inlined in a table registered
/// under a version that neither the ledger nor a live snapshot has, in a
/// catalog to migrate. Returns the inlined table's name.
macro_rules! unledgered {
    ($make:expr, $pool:expr) => {{
        let make: MakeLake = $make;
        let lake = make(Some(10)).await;
        let pool = $pool(&lake).await;
        create(&lake, "t").await;
        lake.table_writer()
            .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(0))
            .write_table("main", "t", &[wide(1)])
            .await
            .unwrap();
        assert_eq!(lake.append("t", &wide(2)).await, 0, "the append inlines");
        let (id, inlined_at) = (lake.table_id("t"), lake.head());

        let latest: String = sqlx::query_scalar(AssertSqlSafe(format!(
            "SELECT table_name FROM ducklake_inlined_data_tables
             WHERE table_id = {id} ORDER BY schema_version DESC LIMIT 1"
        )))
        .fetch_one(&pool)
        .await
        .unwrap();
        let version: i64 = sqlx::query_scalar(AssertSqlSafe(format!(
            "SELECT schema_version + 1 FROM ducklake_snapshot WHERE snapshot_id = {inlined_at}"
        )))
        .fetch_one(&pool)
        .await
        .unwrap();
        let name = format!("ducklake_inlined_data_{id}_{version}");
        for statement in unregister(id, &latest, &name, version, inlined_at) {
            sqlx::query(AssertSqlSafe(statement))
                .execute(&pool)
                .await
                .unwrap();
        }
        assert_eq!(rows(&lake).await, ["1,v1,w1", "2,v2,w2"]);

        create(&lake, "other").await;
        for statement in expire(inlined_at) {
            sqlx::query(AssertSqlSafe(statement))
                .execute(&pool)
                .await
                .unwrap();
        }
        assert_eq!(rows(&lake).await, ["1,v1,w1", "2,v2,NULL"]);
        (lake, pool, name)
    }};
}

/// The versions the ledger records for table `$id`, oldest first.
macro_rules! ledger {
    ($pool:expr, $id:expr) => {{
        let versions: Vec<(i64, i64)> = sqlx::query_as(AssertSqlSafe(format!(
            "SELECT begin_snapshot, schema_version FROM ducklake_schema_versions
             WHERE table_id = {} ORDER BY schema_version",
            $id
        )))
        .fetch_all(&$pool)
        .await
        .unwrap();
        versions
    }};
}

/// `migrate` records the inlined version with the columns the table had at its
/// last ledger row, so the inlined rows read, take appends and flush whole.
/// Guards against NULL in the columns added after `CREATE`.
macro_rules! migrates {
    ($make:expr, $pool:expr, $migrate:expr) => {{
        let (lake, pool, name) = unledgered!($make, $pool);
        let id = lake.table_id("t");
        let before = ledger!(pool, id);
        $migrate(&lake).await;
        let version: i64 = name.rsplit_once('_').unwrap().1.parse().unwrap();
        let mut expected = before.clone();
        expected.push((before.last().unwrap().0, version));
        assert_eq!(ledger!(pool, id), expected);

        assert_eq!(rows(&lake).await, ["1,v1,w1", "2,v2,w2"]);
        assert_eq!(lake.append("t", &wide(3)).await, 0, "the append inlines");
        let expected = ["1,v1,w1", "2,v2,w2", "3,v3,w3"];
        assert_eq!(rows(&lake).await, expected);
        let flushed = lake
            .table_writer()
            .flush_table_inlined_data(Arc::clone(&lake.provider), "main", "t", lake.head())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(flushed.records_written, 2);
        assert_eq!(rows(&lake).await, expected);
    }};
}

/// An inlined table whose columns are not those of the table's last ledger
/// row: `migrate` records nothing, the flush refuses and the inlined rows
/// stay. With its columns put right, adding the version's ledger row lets the flush keep every value.
macro_rules! refuses_unknown_columns {
    ($make:expr, $pool:expr, $migrate:expr) => {{
        let (lake, pool, name) = unledgered!($make, $pool);
        let id = lake.table_id("t");
        // A column the inlined table holds and the catalog does not know.
        sqlx::query(AssertSqlSafe(format!(
            "ALTER TABLE {name} RENAME COLUMN w TO x"
        )))
        .execute(&pool)
        .await
        .unwrap();
        let before = ledger!(pool, id);
        $migrate(&lake).await;
        assert_eq!(ledger!(pool, id), before);

        let (head, files) = (lake.head(), lake.data_files("t"));
        let error = lake
            .table_writer()
            .flush_table_inlined_data(Arc::clone(&lake.provider), "main", "t", head)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, DuckLakeError::Unsupported(message)
                if message.contains(&format!("cannot flush {name}"))
                    && message.contains("for its x,")),
            "{error}"
        );
        assert_eq!((lake.head(), lake.data_files("t")), (head, files));

        sqlx::query(AssertSqlSafe(format!(
            "ALTER TABLE {name} RENAME COLUMN x TO w"
        )))
        .execute(&pool)
        .await
        .unwrap();
        let version = name.rsplit_once('_').unwrap().1;
        sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO ducklake_schema_versions (begin_snapshot, schema_version, table_id)
             SELECT MAX(begin_snapshot), {version}, {id} FROM ducklake_column
             WHERE table_id = {id}"
        )))
        .execute(&pool)
        .await
        .unwrap();
        lake.table_writer()
            .flush_table_inlined_data(Arc::clone(&lake.provider), "main", "t", lake.head())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(rows(&lake).await, ["1,v1,w1", "2,v2,w2"]);
    }};
}

async fn sqlite_pool(lake: &Lake) -> sqlx::SqlitePool {
    let path = lake._dir.path().join("lake.db");
    sqlx::SqlitePool::connect(&format!("sqlite:{}", path.display()))
        .await
        .unwrap()
}

async fn sqlite_migrate(lake: &Lake) {
    let url = format!("sqlite:{}", lake._dir.path().join("lake.db").display());
    datafusion_ducklake::SqliteMetadataWriter::migrate(&url)
        .await
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn migrate_records_inlined_versions_sqlite() {
    let make = crate::inlining_abstraction_tests::sqlite();
    migrates!(make, sqlite_pool, sqlite_migrate);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_flush_refuses_unknown_columns_sqlite() {
    let make = crate::inlining_abstraction_tests::sqlite();
    refuses_unknown_columns!(make, sqlite_pool, sqlite_migrate);
}

/// A column dropped since the inlined write does not stop the flush: the
/// inlined table's own version still has it.
#[tokio::test(flavor = "multi_thread")]
async fn a_flush_accepts_a_column_dropped_since() {
    let lake = crate::inlining_abstraction_tests::sqlite()(Some(10)).await;
    lake.table_writer()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(0))
        .write_table("main", "t", &[wide(1)])
        .await
        .unwrap();
    lake.append("t", &wide(2)).await;
    lake.table_writer()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(0))
        .write_table("main", "t", &[batch([9], "v")])
        .await
        .unwrap();
    lake.table_writer()
        .flush_table_inlined_data(Arc::clone(&lake.provider), "main", "t", lake.head())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(rows(&lake).await, ["9,v9"]);
}

#[cfg(feature = "write-postgres")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn unledgered_versions_multicatalog() {
    use testcontainers::runners::AsyncRunner;
    let container = testcontainers_modules::postgres::Postgres::default()
        .start()
        .await
        .unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let pool = sqlx::PgPool::connect(&format!(
        "postgresql://postgres:postgres@127.0.0.1:{port}/postgres"
    ))
    .await
    .unwrap();
    datafusion_ducklake::initialize_multicatalog_schema(&pool)
        .await
        .unwrap();
    let make = crate::inlining_abstraction_tests::multicatalog(pool.clone());
    let same = |_: &Lake| std::future::ready(pool.clone());
    let migrate = |_: &Lake| {
        let pool = pool.clone();
        async move {
            datafusion_ducklake::migrate_multicatalog_schema(&pool)
                .await
                .unwrap()
        }
    };
    migrates!(Arc::clone(&make), same, migrate);
    refuses_unknown_columns!(make, same, migrate);
}

#[cfg(feature = "write-mysql")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn unledgered_versions_mysql() {
    use testcontainers::runners::AsyncRunner;
    let container = testcontainers_modules::mysql::Mysql::default()
        .start()
        .await
        .unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let make = crate::inlining_abstraction_tests::mysql(port);
    // `make` names its databases `lake0`, `lake1`, in call order.
    let database = |name: &'static str| {
        move |_: &Lake| async move {
            sqlx::MySqlPool::connect(&format!("mysql://root@127.0.0.1:{port}/{name}"))
                .await
                .unwrap()
        }
    };
    let migrate = |name: &'static str| {
        move |_: &Lake| async move {
            let url = format!("mysql://root@127.0.0.1:{port}/{name}");
            datafusion_ducklake::MySqlMetadataWriter::migrate(&url)
                .await
                .unwrap()
        }
    };
    migrates!(Arc::clone(&make), database("lake0"), migrate("lake0"));
    refuses_unknown_columns!(make, database("lake1"), migrate("lake1"));
}

/// Official DuckLake loses the added column of the damaged catalog, and reads
/// it from the migrated one, before and after this crate's flush.
#[cfg(feature = "write-duckdb")]
#[tokio::test(flavor = "multi_thread")]
async fn official_reads_a_migrated_catalog() {
    use datafusion_ducklake::DuckdbMetadataWriter;
    let lake = crate::inlining_abstraction_tests::duckdb()(Some(10)).await;
    create(&lake, "t").await;
    lake.table_writer()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(0))
        .write_table("main", "t", &[wide(1)])
        .await
        .unwrap();
    assert_eq!(lake.append("t", &wide(2)).await, 0, "the append inlines");
    let (id, inlined_at) = (lake.table_id("t"), lake.head());
    create(&lake, "other").await;
    // One process opens a DuckDB file once at a time.
    let Lake {
        writer,
        provider,
        data,
        _dir,
        ..
    } = lake;
    drop((writer, provider));
    let path = _dir.path().join("lake.ducklake");
    let path = path.to_str().unwrap();
    {
        let connection = duckdb::Connection::open(path).unwrap();
        let (latest, version): (String, i64) = connection
            .query_row(
                &format!(
                    "SELECT table_name, (SELECT MAX(schema_version) + 1 FROM ducklake_snapshot)
                     FROM ducklake_inlined_data_tables WHERE table_id = {id}
                     ORDER BY schema_version DESC LIMIT 1"
                ),
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        let name = format!("ducklake_inlined_data_{id}_{version}");
        for statement in unregister(id, &latest, &name, version, inlined_at)
            .into_iter()
            .chain(expire(inlined_at))
        {
            connection.execute_batch(&statement).unwrap();
        }
    }
    let official = || -> Vec<(i64, String, Option<String>)> {
        crate::common::ensure_ducklake_installed();
        let connection = duckdb::Connection::open_in_memory().unwrap();
        connection
            .execute_batch(&format!(
                "LOAD ducklake; ATTACH 'ducklake:{path}' AS lake (DATA_PATH '{}/', READ_ONLY)",
                data.display()
            ))
            .unwrap();
        connection
            .prepare("SELECT id, v, w FROM lake.t ORDER BY id")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    let row = |id: i64, w: Option<&str>| (id, format!("v{id}"), w.map(str::to_string));
    let whole = [row(1, Some("w1")), row(2, Some("w2"))];
    assert_eq!(official(), [row(1, Some("w1")), row(2, None)]);

    DuckdbMetadataWriter::migrate(path).unwrap();
    assert_eq!(official(), whole);

    let writer = DuckdbMetadataWriter::new(path).unwrap();
    let lake = Lake {
        provider: Arc::new(writer.metadata_provider()),
        writer: Arc::new(writer),
        data: data.clone(),
        inlines: true,
        _dir,
    };
    assert_eq!(rows(&lake).await, ["1,v1,w1", "2,v2,w2"]);
    let flushed = lake
        .table_writer()
        .flush_table_inlined_data(Arc::clone(&lake.provider), "main", "t", lake.head())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(flushed.records_written, 1);
    assert_eq!(rows(&lake).await, ["1,v1,w1", "2,v2,w2"]);
    let Lake {
        writer,
        provider,
        _dir,
        ..
    } = lake;
    drop((writer, provider));
    assert_eq!(official(), whole);
}
