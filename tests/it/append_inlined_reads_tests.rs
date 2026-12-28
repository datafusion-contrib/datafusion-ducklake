//! Appends through `register_inlined_data`, `register_data_file` and `commit_multi_table`, with
//! no expected base snapshot, commit without reading their table's stored inlined rows. On the
//! writers that inline, a `Replace` through those calls records the removal of inlined rows.
//!
//! To observe a read on every backend, a test registers one more inlined data table for its
//! table: a view whose columns fail when read, so that a commit which reads it fails.

#![cfg(feature = "write")]
#![cfg(any(feature = "write-sqlite", feature = "write-duckdb"))]

use arrow::datatypes::DataType;
use datafusion_ducklake::metadata_writer::ColumnDef;
use datafusion_ducklake::{
    DataFileInfo, DuckLakeWriteOptions, Result, SnapshotCommitMetadata, WriteMode,
};

use crate::inlining_abstraction_tests::{Lake, batch, create};

#[cfg(feature = "write-sqlite")]
#[tokio::test(flavor = "multi_thread")]
async fn sqlite_append_reads_no_stored_inlined_rows() {
    let lake = crate::inlining_abstraction_tests::sqlite()(Some(5)).await;
    create(&lake, "t").await;
    replaces_record_inlined_removal(&lake).await;

    let url = format!("sqlite:{}", lake._dir.path().join("lake.db").display());
    let pool = sqlx::SqlitePool::connect(&url).await.unwrap();
    for statement in register_unreadable(lake.table_id("t"), "-9223372036854775808", "abs(x)") {
        sqlx::query(sqlx::AssertSqlSafe(statement))
            .execute(&pool)
            .await
            .unwrap();
    }
    sqlx::query(READ_UNREADABLE)
        .fetch_all(&pool)
        .await
        .unwrap_err();

    appends_commit(&lake).await;
}

#[cfg(feature = "write-duckdb")]
#[tokio::test(flavor = "multi_thread")]
async fn duckdb_append_reads_no_stored_inlined_rows() {
    let lake = crate::inlining_abstraction_tests::duckdb()(Some(5)).await;
    create(&lake, "t").await;
    replaces_record_inlined_removal(&lake).await;
    let table_id = lake.table_id("t");

    // One process opens a DuckDB file once at a time.
    let Lake {
        writer,
        provider,
        data,
        inlines,
        _dir,
    } = lake;
    drop((writer, provider));
    let path = _dir.path().join("lake.ducklake");
    let connection = duckdb::Connection::open(&path).unwrap();
    // DuckDB answers `x + 1 IS NULL` without adding, so its view raises an error instead.
    let column = "CAST(error('inlined rows read') AS BIGINT)";
    for statement in register_unreadable(table_id, "1", column) {
        connection.execute_batch(&statement).unwrap();
    }
    connection
        .query_row(READ_UNREADABLE, [], |row| row.get::<_, bool>(0))
        .unwrap_err();
    drop(connection);
    let writer = datafusion_ducklake::DuckdbMetadataWriter::new(path.to_str().unwrap())
        .unwrap()
        .with_data_inlining_row_limit(5);
    let lake = Lake {
        provider: std::sync::Arc::new(writer.metadata_provider()),
        writer: std::sync::Arc::new(writer),
        data,
        inlines,
        _dir,
    };

    appends_commit(&lake).await;
}

#[cfg(feature = "write-mysql")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn mysql_append_reads_no_stored_inlined_rows() {
    use testcontainers::runners::AsyncRunner;
    let container = testcontainers_modules::mysql::Mysql::default()
        .start()
        .await
        .unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let lake = crate::inlining_abstraction_tests::mysql(port)(Some(5)).await;
    create(&lake, "t").await;
    replaces_record_inlined_removal(&lake).await;

    let pool = sqlx::MySqlPool::connect(&format!("mysql://root@127.0.0.1:{port}/lake0"))
        .await
        .unwrap();
    for statement in register_unreadable(lake.table_id("t"), "9223372036854775807", "x + 1") {
        sqlx::query(sqlx::AssertSqlSafe(statement))
            .execute(&pool)
            .await
            .unwrap();
    }
    sqlx::query(READ_UNREADABLE)
        .fetch_all(&pool)
        .await
        .unwrap_err();

    appends_commit(&lake).await;
}

#[cfg(feature = "write-postgres")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn multicatalog_append_reads_no_stored_inlined_rows() {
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
    let lake = crate::inlining_abstraction_tests::multicatalog(pool.clone())(Some(5)).await;
    create(&lake, "t").await;
    replaces_record_inlined_removal(&lake).await;

    for statement in register_unreadable(lake.table_id("t"), "9223372036854775807", "x + 1") {
        sqlx::query(sqlx::AssertSqlSafe(statement))
            .execute(&pool)
            .await
            .unwrap();
    }
    sqlx::query(READ_UNREADABLE)
        .fetch_all(&pool)
        .await
        .unwrap_err();

    appends_commit(&lake).await;
}

/// The single-catalog writer inlines nothing, but its multi-table commit meets the inlined
/// rows another writer left.
#[cfg(feature = "write-postgres")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn postgres_single_catalog_append_reads_no_stored_inlined_rows() {
    use testcontainers::runners::AsyncRunner;
    let container = testcontainers_modules::postgres::Postgres::default()
        .start()
        .await
        .unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let lake = crate::inlining_abstraction_tests::postgres_single(port)(None).await;
    create(&lake, "t").await;
    let table_id = lake.table_id("t");
    let files = format!("inserted_into_table:{table_id}");
    assert_eq!(
        commit_staged(&lake, WriteMode::Append, 0).await.unwrap(),
        files
    );
    let pool = sqlx::PgPool::connect(&format!(
        "postgresql://postgres:postgres@127.0.0.1:{port}/lake0"
    ))
    .await
    .unwrap();
    let inlined: String = sqlx::query_scalar(
        "SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id = $1",
    )
    .bind(table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {inlined} (_ducklake_row_id, _ducklake_begin_snapshot, id)
         VALUES (100, 1, 1)"
    )))
    .execute(&pool)
    .await
    .unwrap();
    assert_eq!(
        commit_staged(&lake, WriteMode::Replace, 0).await.unwrap(),
        format!("{files},deleted_from_table:{table_id},inlined_delete:{table_id}")
    );

    for statement in register_unreadable(table_id, "9223372036854775807", "x + 1") {
        sqlx::query(sqlx::AssertSqlSafe(statement))
            .execute(&pool)
            .await
            .unwrap();
    }
    sqlx::query(READ_UNREADABLE)
        .fetch_all(&pool)
        .await
        .unwrap_err();

    let changes =
        [commit_staged(&lake, WriteMode::Append, 0).await, commit_file(&lake, WriteMode::Append)]
            .map(|changes| changes.map_err(|e| e.to_string()));
    assert_eq!(changes, [Ok(files.clone()), Ok(files)]);
}

/// A `Replace` through `register_inlined_data`, `register_data_file` and `commit_multi_table`
/// records the removal of inlined rows. Leaves `t` with inlined rows stored and none live.
async fn replaces_record_inlined_removal(lake: &Lake) {
    let t = lake.table_id("t");
    commit_inlined(lake, WriteMode::Append).unwrap();
    assert_eq!(
        commit_inlined(lake, WriteMode::Replace).unwrap(),
        format!("inlined_insert:{t},inlined_delete:{t}")
    );
    assert_eq!(
        commit_file(lake, WriteMode::Replace).unwrap(),
        format!("inserted_into_table:{t},inlined_delete:{t}")
    );
    commit_inlined(lake, WriteMode::Append).unwrap();
    assert_eq!(
        commit_staged(lake, WriteMode::Replace, 5).await.unwrap(),
        format!("deleted_from_table:{t},inlined_insert:{t},inlined_delete:{t}")
    );
    assert_eq!(
        commit_staged(lake, WriteMode::Replace, 0).await.unwrap(),
        format!("inserted_into_table:{t},inlined_delete:{t}")
    );
}

/// Appends through `commit_multi_table`, `register_inlined_data` and `register_data_file`
/// commit, so none of them reads the unreadable inlined table.
async fn appends_commit(lake: &Lake) {
    let t = lake.table_id("t");
    let inlined = Ok(format!("inlined_insert:{t}"));
    let files = Ok(format!("inserted_into_table:{t}"));
    // DuckDB and MySQL stop at the first inlined table with a live row, so the staged appends
    // come while the writer's own table has none.
    let changes = [
        commit_staged(lake, WriteMode::Append, 0).await,
        commit_staged(lake, WriteMode::Append, 5).await,
        commit_inlined(lake, WriteMode::Append),
        commit_file(lake, WriteMode::Append),
    ]
    .map(|changes| changes.map_err(|e| e.to_string()));
    assert_eq!(changes, [files.clone(), inlined.clone(), inlined, files]);
}

/// The writers' own test for a live row, which must fail on `unreadable`.
const READ_UNREADABLE: &str =
    "SELECT EXISTS(SELECT 1 FROM unreadable WHERE _ducklake_end_snapshot IS NULL)";

/// The statements that register `unreadable` as an inlined data table of `table_id`, older
/// than the one the writer inserts into. Reading `column` of a row holding `value` must fail.
fn register_unreadable(table_id: i64, value: &str, column: &str) -> [String; 4] {
    [
        "CREATE TABLE unreadable_row (x BIGINT)".to_string(),
        format!("INSERT INTO unreadable_row VALUES ({value})"),
        format!(
            "CREATE VIEW unreadable AS SELECT {column} AS _ducklake_row_id,
                 {column} AS _ducklake_begin_snapshot, {column} AS _ducklake_end_snapshot
             FROM unreadable_row"
        ),
        format!(
            "INSERT INTO ducklake_inlined_data_tables (table_id, table_name, schema_version)
             VALUES ({table_id}, 'unreadable', 0)"
        ),
    ]
}

fn columns() -> [ColumnDef; 2] {
    [
        ColumnDef::from_arrow("id", &DataType::Int64, true).unwrap(),
        ColumnDef::from_arrow("v", &DataType::Utf8, true).unwrap(),
    ]
}

/// Commit two rows through `register_inlined_data` and return the snapshot's `changes_made`.
fn commit_inlined(lake: &Lake, mode: WriteMode) -> Result<String> {
    let columns = columns();
    let setup = lake
        .writer
        .begin_write_transaction("main", "t", &columns, mode)?;
    let committed = lake.writer.register_inlined_data(
        setup.table_id,
        "main",
        "t",
        setup.snapshot_id,
        &[batch(1..=2, "i")],
        mode,
        setup.base_snapshot_id,
        &columns,
        &setup.column_ids,
        &SnapshotCommitMetadata::default(),
        None,
    )?;
    Ok(changes_made(lake, committed.snapshot_id))
}

/// Commit one data file through `register_data_file` and return the snapshot's `changes_made`.
fn commit_file(lake: &Lake, mode: WriteMode) -> Result<String> {
    let columns = columns();
    let setup = lake
        .writer
        .begin_write_transaction("main", "t", &columns, mode)?;
    let file = DataFileInfo::new(format!("{}.parquet", setup.snapshot_id), 100, 2);
    let committed = lake.writer.register_data_file(
        setup.table_id,
        "main",
        "t",
        setup.snapshot_id,
        &file,
        mode,
        setup.base_snapshot_id,
        &columns,
        &setup.column_ids,
    )?;
    Ok(changes_made(lake, committed.snapshot_id))
}

/// Commit two rows through `commit_multi_table`, inlined unless `limit` is below two, and
/// return the snapshot's `changes_made`.
async fn commit_staged(lake: &Lake, mode: WriteMode, limit: usize) -> Result<String> {
    let writer = lake
        .table_writer()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(limit));
    let rows = batch(3..=4, "s");
    let mut transaction = writer.transaction();
    transaction
        .stage_write(
            "main",
            "t",
            &rows.schema(),
            mode,
            std::slice::from_ref(&rows),
        )
        .await?;
    transaction.commit().await?;
    Ok(changes_made(lake, lake.head()))
}

fn changes_made(lake: &Lake, snapshot_id: i64) -> String {
    lake.provider
        .list_snapshot_changes()
        .unwrap()
        .into_iter()
        .find(|change| change.snapshot_id == snapshot_id)
        .and_then(|change| change.changes_made)
        .unwrap()
}
