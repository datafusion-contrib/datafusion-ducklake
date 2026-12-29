//! Inlined data tables registered under a schema version that
//! `ducklake_schema_versions` does not record.
//!
//! Before DuckLake 1.1 support, the first inlined write of a table registered
//! its inlined data table under a schema version the commit took, without a
//! ledger row. Once another schema change moved the catalog's version on and
//! the snapshots of that version expired, only the table's ledger still told
//! which columns the inlined table holds. This release's writers do not leave
//! that state, so [`unledgered`] makes it from a catalog they wrote.

#![cfg(feature = "write-sqlite")]

use std::sync::Arc;

use arrow::array::{Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion_ducklake::DuckLakeWriteOptions;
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

/// A table `t` widened by `w`, with the row 2 inlined in a table registered
/// under a version that neither the ledger nor a live snapshot has. Returns
/// the inlined table's name.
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
        for statement in [
            format!("ALTER TABLE {latest} RENAME TO {name}"),
            format!("DELETE FROM ducklake_inlined_data_tables WHERE table_id = {id}"),
            format!("INSERT INTO ducklake_inlined_data_tables VALUES ({id}, '{name}', {version})"),
            format!(
                "UPDATE ducklake_snapshot SET schema_version = {version}
                 WHERE snapshot_id = {inlined_at}"
            ),
        ] {
            sqlx::query(AssertSqlSafe(statement))
                .execute(&pool)
                .await
                .unwrap();
        }
        assert_eq!(rows(&lake).await, ["1,v1,w1", "2,v2,w2"]);

        create(&lake, "other").await;
        // The snapshot's expiry.
        sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM ducklake_snapshot WHERE snapshot_id = {inlined_at}"
        )))
        .execute(&pool)
        .await
        .unwrap();
        (lake, pool, name)
    }};
}

/// The inlined rows read, and flush, with the columns the table had at its
/// last ledger row. Guards against NULL in the columns added after `CREATE`.
macro_rules! reads_and_flushes {
    ($make:expr, $pool:expr) => {{
        let (lake, _pool, _name) = unledgered!($make, $pool);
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

/// With no ledger row for the widening either, the version's columns are
/// unknown: the flush refuses and the inlined rows stay. Adding the version's
/// ledger row lets the flush keep every value.
macro_rules! refuses_unknown_columns {
    ($make:expr, $pool:expr) => {{
        let (lake, pool, name) = unledgered!($make, $pool);
        let id = lake.table_id("t");
        sqlx::query(AssertSqlSafe(format!(
            "DELETE FROM ducklake_schema_versions WHERE table_id = {id}"
        )))
        .execute(&pool)
        .await
        .unwrap();
        let (head, files) = (lake.head(), lake.data_files("t"));
        let error = lake
            .table_writer()
            .flush_table_inlined_data(Arc::clone(&lake.provider), "main", "t", head)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(&format!("cannot flush {name}")) && error.contains("for its w,"),
            "{error}"
        );
        assert_eq!((lake.head(), lake.data_files("t")), (head, files));
        let kept: i64 = sqlx::query_scalar(AssertSqlSafe(format!(
            "SELECT COUNT(*) FROM {name} WHERE w IS NOT NULL"
        )))
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(kept, 1);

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

#[tokio::test(flavor = "multi_thread")]
async fn unledgered_rows_keep_added_columns_sqlite() {
    reads_and_flushes!(crate::inlining_abstraction_tests::sqlite(), sqlite_pool);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_flush_refuses_unknown_columns_sqlite() {
    refuses_unknown_columns!(crate::inlining_abstraction_tests::sqlite(), sqlite_pool);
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
    reads_and_flushes!(Arc::clone(&make), same);
    refuses_unknown_columns!(make, same);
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
    reads_and_flushes!(Arc::clone(&make), database("lake0"));
    refuses_unknown_columns!(make, database("lake1"));
}
