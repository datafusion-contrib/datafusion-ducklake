#![cfg(feature = "write-mysql")]
//! MySQL metadata WRITER round-trip tests.
//!
//! Writes a catalog with [`MySqlMetadataWriter`] and reads it back with
//! [`MySqlMetadataProvider`], asserting the write path produced exactly the
//! snapshot / schema / table / column / data-file rows the provider resolves.
//!
//! Uses testcontainers to spin up a throwaway MySQL, so it is gated the same way
//! as `tests/it/mysql_metadata_provider_test.rs`: it is ignored under
//! `skip-tests-with-docker` on macOS (Docker unavailable there).

use arrow::array::types::IntervalMonthDayNano;
use arrow::array::{
    Array, ArrayRef, BinaryViewArray, Int32Array, Int64Array, IntervalMonthDayNanoArray, ListArray,
    MapArray, StringViewArray, StructArray,
};
use arrow::buffer::{OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{DataType, Field, Fields, IntervalUnit, Schema};
use arrow::record_batch::RecordBatch;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, lit};
use datafusion::prelude::SessionContext;
use datafusion_ducklake::maintenance::ExpireCriteria;
use datafusion_ducklake::metadata_writer::{ColumnStat, InlinedRowRef};
use datafusion_ducklake::stats_filter::lower_predicate;
use datafusion_ducklake::{
    ColumnDef, CommitIds, CompactionOutputFile, CompactionSourceFile, DataFileInfo,
    DeleteFileEntry, DeleteFileInfo, DuckLakeCatalog, DuckLakeTableWriter, DuckLakeWriteOptions,
    MetadataProvider, MetadataWriter, MySqlMetadataProvider, MySqlMetadataWriter,
    SnapshotCommitMetadata, SourceRetirement, WriteMode, WriteSetupResult,
};
use object_store::local::LocalFileSystem;
use sqlx::{AssertSqlSafe, MySqlPool, Row};
use std::sync::Arc;
use tempfile::TempDir;
use testcontainers::ContainerAsync;
use testcontainers::runners::AsyncRunner;
use testcontainers_modules::mysql::Mysql;

/// Start a throwaway MySQL and open an initialized writer against it. The
/// container is returned so it stays alive for the test's duration.
async fn start_writer() -> (ContainerAsync<Mysql>, MySqlMetadataWriter, sqlx::MySqlPool) {
    let container = Mysql::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let conn_str = format!("mysql://root@127.0.0.1:{port}/test");
    let writer = MySqlMetadataWriter::new_with_init(&conn_str).await.unwrap();
    writer.set_data_path("file:///tmp/ducklake_data/").unwrap();
    let pool = sqlx::MySqlPool::connect(&conn_str).await.unwrap();
    (container, writer, pool)
}

fn int_column() -> Vec<ColumnDef> {
    vec![ColumnDef::new("id", "int32", false).unwrap()]
}

fn nested_batch() -> RecordBatch {
    let payload_fields = Fields::from(vec![
        Field::new("raw", DataType::BinaryView, true),
        Field::new(
            "interval",
            DataType::Interval(IntervalUnit::MonthDayNano),
            true,
        ),
        Field::new("label", DataType::Utf8View, true),
    ]);
    let payload = StructArray::new(
        payload_fields.clone(),
        vec![
            Arc::new(BinaryViewArray::from(vec![
                Some(b"\x00\xff".as_ref()),
                Some(b"\x10\x80".as_ref()),
            ])) as ArrayRef,
            Arc::new(IntervalMonthDayNanoArray::from(vec![
                IntervalMonthDayNano::new(1, 2, 3_001),
                IntervalMonthDayNano::new(-1, 4, 5_007),
            ])) as ArrayRef,
            Arc::new(StringViewArray::from(vec!["東京😀", "café🦀"])) as ArrayRef,
        ],
        None,
    );
    let item_field = Arc::new(Field::new("item", DataType::Int32, true));
    let values = ListArray::new(
        item_field,
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2, 3])),
        Arc::new(Int32Array::from(vec![10, 20, 30])),
        None,
    );
    let map_fields = Fields::from(vec![
        Field::new("key", DataType::Utf8View, false),
        Field::new("value", DataType::Int32, true),
    ]);
    let map_entries = StructArray::new(
        map_fields.clone(),
        vec![
            Arc::new(StringViewArray::from(vec!["a", "β", "emoji😀"])) as ArrayRef,
            Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
        ],
        None,
    );
    let map_field = Arc::new(Field::new("entries", DataType::Struct(map_fields), false));
    let attributes = MapArray::new(
        map_field,
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2, 3])),
        map_entries,
        None,
        false,
    );
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("payload", DataType::Struct(payload_fields), false),
            Field::new("values", values.data_type().clone(), false),
            Field::new("attributes", attributes.data_type().clone(), false),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(payload),
            Arc::new(values),
            Arc::new(attributes),
        ],
    )
    .unwrap()
}

fn flushable_nested_batch() -> RecordBatch {
    nested_batch().project(&[0, 2, 3]).unwrap()
}

fn append(writer: &MySqlMetadataWriter, path: &str, rows: i64) -> (WriteSetupResult, CommitIds) {
    let columns = int_column();
    let setup = writer
        .begin_write_transaction("main", "t", &columns, WriteMode::Append)
        .unwrap();
    let commit = writer
        .register_data_file(
            setup.table_id,
            "main",
            "t",
            setup.snapshot_id,
            &DataFileInfo::new(path, rows * 10, rows),
            WriteMode::Append,
            setup.base_snapshot_id,
            &columns,
            &setup.column_ids,
        )
        .unwrap();
    (setup, commit)
}

fn append_inlined(writer: &MySqlMetadataWriter, values: &[i32]) -> (WriteSetupResult, CommitIds) {
    let columns = int_column();
    let setup = writer
        .begin_write_transaction("main", "t", &columns, WriteMode::Append)
        .unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch =
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(values.to_vec()))]).unwrap();
    let commit = writer
        .register_inlined_data(
            setup.table_id,
            "main",
            "t",
            setup.snapshot_id,
            &[batch],
            WriteMode::Append,
            setup.base_snapshot_id,
            &columns,
            &setup.column_ids,
            &SnapshotCommitMetadata::default(),
            None,
        )
        .unwrap();
    (setup, commit)
}

async fn file_id(pool: &sqlx::MySqlPool, path: &str) -> i64 {
    sqlx::query_scalar("SELECT data_file_id FROM ducklake_data_file WHERE path = ?")
        .bind(path)
        .fetch_one(pool)
        .await
        .unwrap()
}

async fn inlined_table(pool: &sqlx::MySqlPool, table_id: i64) -> String {
    sqlx::query_scalar("SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id = ?")
        .bind(table_id)
        .fetch_one(pool)
        .await
        .unwrap()
}

async fn changes_made(pool: &sqlx::MySqlPool, snapshot_id: i64) -> Option<String> {
    sqlx::query_scalar("SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = ?")
        .bind(snapshot_id)
        .fetch_one(pool)
        .await
        .unwrap()
}

async fn mysql_table_batches(pool: sqlx::MySqlPool, table_name: &str) -> Vec<RecordBatch> {
    let catalog = DuckLakeCatalog::new(MySqlMetadataProvider::from_pool(pool)).unwrap();
    let context = SessionContext::new();
    context.register_catalog("ducklake", Arc::new(catalog));
    context
        .sql(&format!(
            "SELECT * FROM ducklake.main.`{}` ORDER BY id",
            table_name.replace('`', "``")
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap()
}

async fn mysql_table_count(pool: sqlx::MySqlPool, table_name: &str) -> i64 {
    let catalog = DuckLakeCatalog::new(MySqlMetadataProvider::from_pool(pool)).unwrap();
    let context = SessionContext::new();
    context.register_catalog("ducklake", Arc::new(catalog));
    let batches = context
        .sql(&format!(
            "SELECT COUNT(*) FROM ducklake.main.`{}`",
            table_name.replace('`', "``")
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0)
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_nested_inlined_rows_round_trip_flush_and_skip_text_indexes() {
    let container = Mysql::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let conn_str = format!("mysql://root@127.0.0.1:{port}/test");
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let writer = Arc::new(MySqlMetadataWriter::new_with_init(&conn_str).await.unwrap());
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let pool = sqlx::MySqlPool::connect(&conn_str).await.unwrap();
    let expected = nested_batch();
    let written = DuckLakeTableWriter::new(writer.clone(), Arc::new(LocalFileSystem::new()))
        .unwrap()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(2))
        .write_table("main", "nested_values", std::slice::from_ref(&expected))
        .await
        .unwrap();
    assert_eq!(written.files_written, 0);
    assert_eq!(written.records_written, 2);

    writer
        .set_inlined_index_columns(written.table_id, &["payload".to_string(), "id".to_string()])
        .unwrap();
    writer.ensure_inlined_indexes(written.table_id).unwrap();
    writer.ensure_inlined_indexes(written.table_id).unwrap();
    let physical = inlined_table(&pool, written.table_id).await;
    let payload_type: String = sqlx::query_scalar(
        "SELECT column_type FROM information_schema.columns
         WHERE table_schema = DATABASE() AND table_name = ? AND column_name = 'payload'",
    )
    .bind(&physical)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(payload_type, "longtext");
    let index_names = sqlx::query_scalar::<_, String>(
        "SELECT DISTINCT index_name FROM information_schema.statistics
         WHERE table_schema = DATABASE() AND table_name = ? AND index_name <> 'PRIMARY'
         ORDER BY index_name",
    )
    .bind(&physical)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(index_names, vec![format!("{physical}_id_idx")]);

    let provider = MySqlMetadataProvider::from_pool(pool.clone());
    let columns = provider
        .get_table_structure(written.table_id, written.snapshot_id)
        .unwrap();
    assert_eq!(
        provider
            .get_inlined_data(written.table_id, written.snapshot_id, &columns)
            .unwrap(),
        vec![expected.clone()]
    );
    let inlined = provider
        .get_inlined_data_with_row_ids(written.table_id, written.snapshot_id, &columns)
        .unwrap();
    assert_eq!(inlined.len(), 1);
    assert_eq!(inlined[0].row_ids, vec![0, 1]);
    assert_eq!(inlined[0].batch, expected);
    assert_eq!(mysql_table_count(pool.clone(), "nested_values").await, 2);
    assert_eq!(
        mysql_table_batches(pool.clone(), "nested_values").await,
        vec![expected.clone()]
    );

    let flush_expected = flushable_nested_batch();
    let flush_write = DuckLakeTableWriter::new(writer.clone(), Arc::new(LocalFileSystem::new()))
        .unwrap()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(2))
        .write_table(
            "main",
            "nested_flush",
            std::slice::from_ref(&flush_expected),
        )
        .await
        .unwrap();
    assert_eq!(flush_write.files_written, 0);
    let provider = MySqlMetadataProvider::from_pool(pool.clone());
    let flush_columns = provider
        .get_table_structure(flush_write.table_id, flush_write.snapshot_id)
        .unwrap();
    let flush_inlined = provider
        .get_inlined_data_with_row_ids(
            flush_write.table_id,
            flush_write.snapshot_id,
            &flush_columns,
        )
        .unwrap();
    assert_eq!(flush_inlined.len(), 1);
    assert_eq!(flush_inlined[0].batch, flush_expected);

    let flushed = DuckLakeTableWriter::new(writer, Arc::new(LocalFileSystem::new()))
        .unwrap()
        .flush_table_inlined_data(
            Arc::new(MySqlMetadataProvider::from_pool(pool.clone())),
            "main",
            "nested_flush",
            flush_write.snapshot_id,
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(flushed.records_written, 2);
    assert_eq!(flushed.files_written, 1);
    let provider = MySqlMetadataProvider::from_pool(pool.clone());
    assert!(
        provider
            .get_inlined_data_with_row_ids(
                flush_write.table_id,
                flushed.snapshot_id,
                &flush_columns,
            )
            .unwrap()
            .is_empty()
    );
    // The flush deleted the rows it moved, as official's does.
    assert!(
        provider
            .get_inlined_data(
                flush_write.table_id,
                flush_write.snapshot_id,
                &flush_columns,
            )
            .unwrap()
            .is_empty()
    );
    assert_eq!(mysql_table_count(pool.clone(), "nested_flush").await, 2);
    assert_eq!(
        mysql_table_batches(pool, "nested_flush").await,
        vec![flush_expected]
    );
}

/// Full write -> read round-trip through both a data-file commit
/// (`register_data_file`) and a fileless CREATE-TABLE commit
/// (`publish_snapshot`).
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_writer_roundtrip_write_then_read() {
    let container = Mysql::default().start().await.unwrap();
    let host = "127.0.0.1";
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let conn_str = format!("mysql://root@{}:{}/test", host, port);

    // --- Write side --------------------------------------------------------
    let writer = MySqlMetadataWriter::new_with_init(&conn_str).await.unwrap();
    writer.set_data_path("file:///tmp/ducklake_data/").unwrap();

    let columns = vec![
        ColumnDef::new("id", "int64", false).unwrap(),
        ColumnDef::new("name", "varchar", true).unwrap(),
    ];
    let bare_snapshot = writer.create_snapshot().unwrap();
    assert_eq!(bare_snapshot, 1, "bare snapshot is snapshot 1");

    // Real write path: begin (reserve ids, get-or-create schema/table) then
    // commit by registering a data file.
    let setup = writer
        .begin_write_transaction("main", "users", &columns, WriteMode::Replace)
        .unwrap();
    let file = DataFileInfo::new("data_001.parquet", 1024, 4).with_footer_size(128);
    let committed = writer
        .register_data_file_with_commit_metadata(
            setup.table_id,
            "main",
            "users",
            setup.snapshot_id,
            &file,
            WriteMode::Replace,
            setup.base_snapshot_id,
            &columns,
            &setup.column_ids,
            &SnapshotCommitMetadata::new()
                .with_author("Jane Doe")
                .with_message("Initial import")
                .with_extra_info("opaque-import-id"),
            None,
        )
        .unwrap();
    assert_eq!(committed.snapshot_id, 2, "first write commits snapshot 2");

    // A fileless CREATE TABLE exercises the publish_snapshot override.
    let cols2 = vec![ColumnDef::new("c1", "int32", true).unwrap()];
    let setup2 = writer
        .begin_write_transaction("main", "empty_t", &cols2, WriteMode::Replace)
        .unwrap();
    let committed2 = writer
        .publish_snapshot(
            setup2.table_id,
            "main",
            "empty_t",
            setup2.snapshot_id,
            WriteMode::Replace,
            setup2.base_snapshot_id,
            &cols2,
            &setup2.column_ids,
        )
        .unwrap();
    assert!(
        committed2.snapshot_id > committed.snapshot_id,
        "second commit advances the head"
    );

    let pool = sqlx::MySqlPool::connect(&conn_str).await.unwrap();
    let rows = sqlx::query(
        "SELECT snapshot_id, changes_made, author, commit_message, commit_extra_info
         FROM ducklake_snapshot_changes
         ORDER BY snapshot_id",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    let changes = rows
        .iter()
        .map(|row| {
            (
                row.try_get::<i64, _>("snapshot_id").unwrap(),
                row.try_get::<Option<String>, _>("changes_made").unwrap(),
                row.try_get::<Option<String>, _>("author").unwrap(),
                row.try_get::<Option<String>, _>("commit_message").unwrap(),
                row.try_get::<Option<String>, _>("commit_extra_info")
                    .unwrap(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        changes,
        vec![
            (bare_snapshot, None, None, None, None),
            (
                committed.snapshot_id,
                Some(format!(
                    "created_schema:\"main\",created_table:\"main\".\"users\",\
                     inserted_into_table:{}",
                    setup.table_id
                )),
                Some("Jane Doe".to_string()),
                Some("Initial import".to_string()),
                Some("opaque-import-id".to_string()),
            ),
            (
                committed2.snapshot_id,
                Some(format!(
                    "created_table:\"main\".\"empty_t\",inserted_into_table:{}",
                    setup2.table_id
                )),
                None,
                None,
                None,
            ),
        ],
    );

    // --- Read side ---------------------------------------------------------
    let provider = MySqlMetadataProvider::new(&conn_str).await.unwrap();

    let snap = provider.get_current_snapshot().unwrap();
    assert_eq!(snap, committed2.snapshot_id, "head is the latest commit");
    assert_eq!(
        provider.get_data_path().unwrap(),
        "file:///tmp/ducklake_data/"
    );

    // The schema written by the first commit is visible at the head.
    let schemas = provider.list_schemas(snap).unwrap();
    assert_eq!(schemas.len(), 1, "one schema");
    assert_eq!(schemas[0].schema_name, "main");

    // Both tables live under it.
    let tables = provider.list_tables(committed.schema_id, snap).unwrap();
    let names: Vec<_> = tables.iter().map(|t| t.table_name.as_str()).collect();
    assert!(names.contains(&"users"), "users table present");
    assert!(names.contains(&"empty_t"), "empty_t table present");

    // Column generation of `users` reads back in order with the written types.
    let structure = provider
        .get_table_structure(committed.table_id, snap)
        .unwrap();
    assert_eq!(structure.len(), 2, "users has two columns");
    assert_eq!(structure[0].column_name, "id");
    assert_eq!(structure[0].column_type, "int64");
    assert!(!structure[0].is_nullable);
    assert_eq!(structure[1].column_name, "name");
    assert_eq!(structure[1].column_type, "varchar");
    assert!(structure[1].is_nullable);

    // The registered data file reads back with its metadata; no delete file.
    let files = provider
        .get_table_files_for_select(committed.table_id, snap)
        .unwrap();
    assert_eq!(files.len(), 1, "one data file");
    assert_eq!(files[0].file.path, "data_001.parquet");
    assert_eq!(files[0].file.file_size_bytes, 1024);
    assert_eq!(files[0].file.footer_size, Some(128));
    assert!(files[0].delete_file.is_none(), "no delete file");

    // The fileless CREATE TABLE published a table with columns but no files.
    let empty_id = tables
        .iter()
        .find(|t| t.table_name == "empty_t")
        .unwrap()
        .table_id;
    let empty_structure = provider.get_table_structure(empty_id, snap).unwrap();
    assert_eq!(empty_structure.len(), 1, "empty_t has one column");
    assert_eq!(empty_structure[0].column_name, "c1");
    let empty_files = provider.get_table_files_for_select(empty_id, snap).unwrap();
    assert!(empty_files.is_empty(), "empty_t has no data files");

    let levels = DataType::List(Arc::new(Field::new(
        "item",
        DataType::Struct(
            vec![
                Arc::new(Field::new("price", DataType::Decimal128(38, 16), false)),
                Arc::new(Field::new("count", DataType::UInt32, false)),
            ]
            .into(),
        ),
        false,
    )));
    let nested_columns = vec![ColumnDef::from_arrow("bids", &levels, false).unwrap()];
    let nested_setup = writer
        .begin_write_transaction("main", "depths", &nested_columns, WriteMode::Replace)
        .unwrap();
    assert_eq!(nested_setup.column_ids, vec![nested_setup.field_ids[0]]);
    assert_eq!(nested_setup.field_ids.len(), 4);
    let nested_commit = writer
        .register_data_file(
            nested_setup.table_id,
            "main",
            "depths",
            nested_setup.snapshot_id,
            &DataFileInfo::new("depths.parquet", 1, 1),
            WriteMode::Replace,
            nested_setup.base_snapshot_id,
            &nested_columns,
            &nested_setup.field_ids,
        )
        .unwrap();
    let nested_structure = provider
        .get_table_structure(nested_setup.table_id, nested_commit.snapshot_id)
        .unwrap();
    assert_eq!(nested_structure.len(), 1);
    assert_eq!(nested_structure[0].column_name, "bids");
    assert_eq!(
        nested_structure[0].column_type,
        "list<struct<price:decimal(38, 16),count:uint32>>"
    );

    let nested_rows = sqlx::query(
        "SELECT column_id, column_name, column_type, parent_column
         FROM ducklake_column
         WHERE table_id = ? AND end_snapshot IS NULL
         ORDER BY column_order",
    )
    .bind(nested_setup.table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    let nested_actual = nested_rows
        .iter()
        .map(|row| {
            (
                row.try_get::<i64, _>("column_id").unwrap(),
                row.try_get::<String, _>("column_name").unwrap(),
                row.try_get::<String, _>("column_type").unwrap(),
                row.try_get::<Option<i64>, _>("parent_column").unwrap(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        nested_actual,
        vec![
            (
                nested_setup.field_ids[0],
                "bids".into(),
                "list".into(),
                None
            ),
            (
                nested_setup.field_ids[1],
                "element".into(),
                "struct".into(),
                Some(nested_setup.field_ids[0]),
            ),
            (
                nested_setup.field_ids[2],
                "price".into(),
                "decimal(38, 16)".into(),
                Some(nested_setup.field_ids[1]),
            ),
            (
                nested_setup.field_ids[3],
                "count".into(),
                "uint32".into(),
                Some(nested_setup.field_ids[1]),
            ),
        ]
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_writer_completion_matches_sqlite_contracts() {
    let container = Mysql::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let conn_str = format!("mysql://root@127.0.0.1:{port}/test");
    let writer = MySqlMetadataWriter::new_with_init(&conn_str).await.unwrap();
    writer.set_data_path("file:///tmp/ducklake_data/").unwrap();
    let pool = sqlx::MySqlPool::connect(&conn_str).await.unwrap();
    let columns = vec![ColumnDef::new("id", "int32", false).unwrap()];

    let first = writer
        .begin_write_transaction("main", "t", &columns, WriteMode::Append)
        .unwrap();
    let first_commit = writer
        .register_data_file(
            first.table_id,
            "main",
            "t",
            first.snapshot_id,
            &DataFileInfo::new("source.parquet", 40, 4),
            WriteMode::Append,
            first.base_snapshot_id,
            &columns,
            &first.column_ids,
        )
        .unwrap();
    let source_id: i64 =
        sqlx::query_scalar("SELECT data_file_id FROM ducklake_data_file WHERE path = ?")
            .bind("source.parquet")
            .fetch_one(&pool)
            .await
            .unwrap();
    let delete_commit = writer
        .set_delete_file(
            first.table_id,
            "main",
            "t",
            first_commit.snapshot_id + 1,
            source_id,
            None,
            first_commit.snapshot_id,
            &DeleteFileInfo::new("delete-1.parquet", 10, 1),
        )
        .unwrap();
    let first_delete_id: i64 = sqlx::query_scalar(
        "SELECT delete_file_id FROM ducklake_delete_file
         WHERE data_file_id = ? AND end_snapshot IS NULL",
    )
    .bind(source_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    let update = writer
        .begin_write_transaction("main", "t", &columns, WriteMode::Append)
        .unwrap();
    let update_commit = writer
        .register_data_file_with_deletes(
            update.table_id,
            "main",
            "t",
            update.snapshot_id,
            &DataFileInfo::new("updated.parquet", 10, 1),
            &[DeleteFileEntry {
                data_file_id: source_id,
                expected_prev_delete_file: Some(first_delete_id),
                delete: DeleteFileInfo::new("delete-2.parquet", 20, 2),
            }],
            WriteMode::Append,
            update.base_snapshot_id,
            &columns,
            &update.column_ids,
        )
        .unwrap();
    assert!(writer.supports_update());
    assert_eq!(update_commit.snapshot_id, delete_commit.snapshot_id + 1);
    let update_state: (i64, Option<i64>, i64) = sqlx::query_as(
        "SELECT
            (SELECT begin_snapshot FROM ducklake_data_file WHERE path = 'updated.parquet'),
            (SELECT end_snapshot FROM ducklake_delete_file WHERE delete_file_id = ?),
            (SELECT begin_snapshot FROM ducklake_delete_file WHERE path = 'delete-2.parquet')",
    )
    .bind(first_delete_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        update_state,
        (
            update_commit.snapshot_id,
            Some(update_commit.snapshot_id),
            update_commit.snapshot_id,
        )
    );
    assert_eq!(
        writer
            .commit_truncate(first.table_id, "main", "t", update_commit.snapshot_id,)
            .unwrap(),
        3
    );

    let compact_first = writer
        .begin_write_transaction("main", "compact", &columns, WriteMode::Append)
        .unwrap();
    let compact_first_commit = writer
        .register_data_file(
            compact_first.table_id,
            "main",
            "compact",
            compact_first.snapshot_id,
            &DataFileInfo::new("compact-a.parquet", 20, 2),
            WriteMode::Append,
            compact_first.base_snapshot_id,
            &columns,
            &compact_first.column_ids,
        )
        .unwrap();
    let compact_second = writer
        .begin_write_transaction("main", "compact", &columns, WriteMode::Append)
        .unwrap();
    let compact_second_commit = writer
        .register_data_file(
            compact_second.table_id,
            "main",
            "compact",
            compact_second.snapshot_id,
            &DataFileInfo::new("compact-b.parquet", 30, 3),
            WriteMode::Append,
            compact_second.base_snapshot_id,
            &columns,
            &compact_second.column_ids,
        )
        .unwrap();
    let compact_ids: Vec<i64> = sqlx::query_scalar(
        "SELECT data_file_id FROM ducklake_data_file
         WHERE table_id = ? AND end_snapshot IS NULL ORDER BY data_file_id",
    )
    .bind(compact_first.table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    let compact_commit = writer
        .commit_compaction(
            compact_first.table_id,
            compact_second_commit.snapshot_id,
            &compact_ids
                .iter()
                .map(|data_file_id| CompactionSourceFile {
                    data_file_id: *data_file_id,
                    delete_file_id: None,
                })
                .collect::<Vec<_>>(),
            &[CompactionOutputFile {
                file: DataFileInfo::new("merged.parquet", 45, 5),
                begin_snapshot: Some(compact_first_commit.snapshot_id),
                partial_max: Some(compact_second_commit.snapshot_id),
            }],
            SourceRetirement::Remove,
        )
        .unwrap();
    let compact_state: (i64, i64, Option<i64>, String) = sqlx::query_as(
        "SELECT
            (SELECT COUNT(*) FROM ducklake_data_file WHERE table_id = ?),
            (SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion),
            (SELECT partial_max FROM ducklake_data_file WHERE path = 'merged.parquet'),
            (SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = ?)",
    )
    .bind(compact_first.table_id)
    .bind(compact_commit.snapshot_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        compact_state,
        (
            1,
            2,
            Some(compact_second_commit.snapshot_id),
            format!("merge_adjacent:{}", compact_first.table_id),
        )
    );

    let restore_base = writer
        .begin_write_transaction("main", "restore", &columns, WriteMode::Append)
        .unwrap();
    let restore_base_commit = writer
        .register_data_file(
            restore_base.table_id,
            "main",
            "restore",
            restore_base.snapshot_id,
            &DataFileInfo::new("restore-base.parquet", 20, 2),
            WriteMode::Append,
            restore_base.base_snapshot_id,
            &columns,
            &restore_base.column_ids,
        )
        .unwrap();
    let restore_append = writer
        .begin_write_transaction("main", "restore", &columns, WriteMode::Append)
        .unwrap();
    writer
        .register_data_file(
            restore_append.table_id,
            "main",
            "restore",
            restore_append.snapshot_id,
            &DataFileInfo::new("restore-append.parquet", 30, 3),
            WriteMode::Append,
            restore_append.base_snapshot_id,
            &columns,
            &restore_append.column_ids,
        )
        .unwrap();
    let restore_snapshot = writer
        .retire_appends_since(restore_base.table_id, restore_base_commit.snapshot_id)
        .unwrap()
        .unwrap();
    let restore_state: (Option<i64>, i64, i64) = sqlx::query_as(
        "SELECT
            (SELECT end_snapshot FROM ducklake_data_file WHERE path = 'restore-append.parquet'),
            (SELECT record_count FROM ducklake_table_stats WHERE table_id = ?),
            (SELECT next_row_id FROM ducklake_table_stats WHERE table_id = ?)",
    )
    .bind(restore_base.table_id)
    .bind(restore_base.table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    // The retired file's three rows leave the count; row ids are kept.
    assert_eq!(restore_state, (Some(restore_snapshot), 2, 5));

    let promote = writer
        .begin_write_transaction("main", "promote", &columns, WriteMode::Append)
        .unwrap();
    writer
        .register_data_file(
            promote.table_id,
            "main",
            "promote",
            promote.snapshot_id,
            &DataFileInfo::new("promote.parquet", 10, 1),
            WriteMode::Append,
            promote.base_snapshot_id,
            &columns,
            &promote.column_ids,
        )
        .unwrap();
    let old_column_id: i64 = sqlx::query_scalar(
        "SELECT column_id FROM ducklake_column
         WHERE table_id = ? AND end_snapshot IS NULL",
    )
    .bind(promote.table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    let promote_snapshot = writer
        .promote_column_type(promote.table_id, "id", "int64")
        .unwrap();
    let promoted: (i64, String, i64) = sqlx::query_as(
        "SELECT column_id, column_type, begin_snapshot FROM ducklake_column
         WHERE table_id = ? AND end_snapshot IS NULL",
    )
    .bind(promote.table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        promoted,
        (old_column_id, "int64".to_string(), promote_snapshot)
    );

    let expiry = writer
        .begin_write_transaction("main", "expiry", &columns, WriteMode::Append)
        .unwrap();
    let expiry_commit = writer
        .register_data_file(
            expiry.table_id,
            "main",
            "expiry",
            expiry.snapshot_id,
            &DataFileInfo::new("expiry.parquet", 10, 1),
            WriteMode::Append,
            expiry.base_snapshot_id,
            &columns,
            &expiry.column_ids,
        )
        .unwrap();
    writer
        .commit_truncate(expiry.table_id, "main", "expiry", expiry_commit.snapshot_id)
        .unwrap();
    let expired = writer
        .expire_snapshots(ExpireCriteria::Versions(vec![expiry_commit.snapshot_id]))
        .unwrap();
    assert_eq!(expired.len(), 1);
    assert_eq!(expired[0].snapshot_id, expiry_commit.snapshot_id);
    let expiry_state: (i64, i64) = sqlx::query_as(
        "SELECT
            (SELECT COUNT(*) FROM ducklake_data_file WHERE path = 'expiry.parquet'),
            (SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion
             WHERE path LIKE '%expiry.parquet')",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(expiry_state, (0, 1));
}

/// TRUNCATE of a table whose only live data is inlined rows must end those rows
/// (not no-op on the "no live parquet files" guard) and count them.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_truncate_ends_inline_only_table() {
    let (_container, writer, pool) = start_writer().await;
    let (setup, commit) = append_inlined(&writer, &[1, 2]);
    let removed = writer
        .commit_truncate(setup.table_id, "main", "t", commit.snapshot_id)
        .unwrap();
    assert_eq!(removed, 2, "the two inline rows are the whole live table");
    let truncate_snapshot = commit.snapshot_id + 1;
    let physical = inlined_table(&pool, setup.table_id).await;
    let state: (i64, i64, i64, i64) = sqlx::query_as(AssertSqlSafe(format!(
        "SELECT
            (SELECT MAX(snapshot_id) FROM ducklake_snapshot),
            (SELECT COUNT(*) FROM `{physical}` WHERE _ducklake_end_snapshot IS NULL),
            (SELECT COUNT(*) FROM `{physical}` WHERE _ducklake_end_snapshot = {truncate_snapshot}),
            (SELECT record_count FROM ducklake_table_stats WHERE table_id = {})",
        setup.table_id
    )))
    .fetch_one(&pool)
    .await
    .unwrap();
    // Ended inlined rows stay in the count: no file was dropped.
    assert_eq!(state, (truncate_snapshot, 0, 2, 2));
    // Official records the inlined rows it ended, and no Parquet deletion.
    assert_eq!(
        changes_made(&pool, truncate_snapshot).await,
        Some(format!("inlined_delete:{}", setup.table_id))
    );
    // Nothing left to truncate: idempotent no-op with no new snapshot.
    assert_eq!(
        writer
            .commit_truncate(setup.table_id, "main", "t", truncate_snapshot)
            .unwrap(),
        0
    );
}

/// Snapshot expiry runs on a writer whose pool holds one connection: every
/// read of its transaction, the inlined data registry's existence included,
/// is on the transaction's own connection. It deletes the inlined rows no
/// surviving snapshot reads.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_expire_snapshots_runs_on_a_one_connection_pool() {
    let container = Mysql::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let conn_str = format!("mysql://root@127.0.0.1:{port}/test");
    MySqlMetadataWriter::new_with_init(&conn_str)
        .await
        .unwrap()
        .set_data_path("file:///tmp/ducklake_data/")
        .unwrap();
    let writer = MySqlMetadataWriter::with_max_connections(&conn_str, 1)
        .await
        .unwrap();
    let (setup, commit) = append_inlined(&writer, &[1, 2]);
    let removed = writer
        .commit_truncate(setup.table_id, "main", "t", commit.snapshot_id)
        .unwrap();
    assert_eq!(removed, 2);

    let expired = tokio::time::timeout(
        std::time::Duration::from_secs(20),
        tokio::task::spawn_blocking(move || {
            let expired =
                writer.expire_snapshots(ExpireCriteria::Versions(vec![commit.snapshot_id]));
            (writer, expired)
        }),
    )
    .await
    .expect("expiry waited for a second pool connection")
    .unwrap();
    let (_writer, expired) = expired;
    let expired = expired.unwrap();
    assert_eq!(
        expired
            .iter()
            .map(|snapshot| snapshot.snapshot_id)
            .collect::<Vec<_>>(),
        vec![commit.snapshot_id]
    );

    let pool = sqlx::MySqlPool::connect(&conn_str).await.unwrap();
    let physical = inlined_table(&pool, setup.table_id).await;
    // The rows lived in `[commit, truncate)`, which holds no snapshot now.
    let rows: i64 = sqlx::query_scalar(AssertSqlSafe(format!("SELECT COUNT(*) FROM `{physical}`")))
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(rows, 0);
}

/// TRUNCATE of a mixed table retires the parquet files AND ends the inlined
/// rows, counting both.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_truncate_retires_files_and_ends_inline_rows() {
    let (_container, writer, pool) = start_writer().await;
    let (setup, _) = append(&writer, "base.parquet", 3);
    let (_, inline_commit) = append_inlined(&writer, &[10, 11]);
    let removed = writer
        .commit_truncate(setup.table_id, "main", "t", inline_commit.snapshot_id)
        .unwrap();
    assert_eq!(removed, 5, "3 parquet rows + 2 inline rows");
    let truncate_snapshot = inline_commit.snapshot_id + 1;
    let physical = inlined_table(&pool, setup.table_id).await;
    let state: (Option<i64>, i64, i64, i64) = sqlx::query_as(AssertSqlSafe(format!(
        "SELECT
            (SELECT end_snapshot FROM ducklake_data_file WHERE path = 'base.parquet'),
            (SELECT COUNT(*) FROM `{physical}` WHERE _ducklake_end_snapshot IS NULL),
            (SELECT COUNT(*) FROM `{physical}` WHERE _ducklake_end_snapshot = {truncate_snapshot}),
            (SELECT record_count FROM ducklake_table_stats WHERE table_id = {})",
        setup.table_id
    )))
    .fetch_one(&pool)
    .await
    .unwrap();
    // The dropped file's three rows leave the count; the two ended inlined
    // rows stay in it.
    assert_eq!(state, (Some(truncate_snapshot), 0, 2, 2));
    assert_eq!(
        changes_made(&pool, truncate_snapshot).await,
        Some(format!(
            "deleted_from_table:{0},inlined_delete:{0}",
            setup.table_id
        ))
    );
}

/// A DELETE spanning parquet rows (positional delete file) and inlined rows
/// commits in ONE snapshot via the commit_deletes override.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_commit_deletes_mixes_positional_and_inlined_in_one_snapshot() {
    let (_container, writer, pool) = start_writer().await;
    let (setup, _) = append(&writer, "base.parquet", 3);
    let (_, inline_commit) = append_inlined(&writer, &[10, 11]);
    let source_id = file_id(&pool, "base.parquet").await;
    let physical = inlined_table(&pool, setup.table_id).await;
    // Inline rows follow the parquet file's 3 rows: row_ids 3 and 4.
    let commit = writer
        .commit_deletes(
            setup.table_id,
            "main",
            "t",
            inline_commit.snapshot_id,
            &[DeleteFileEntry {
                data_file_id: source_id,
                expected_prev_delete_file: None,
                delete: DeleteFileInfo::new("delete-1.parquet", 10, 1),
            }],
            &[InlinedRowRef {
                table_name: physical.clone(),
                row_id: 3,
            }],
        )
        .unwrap();
    assert_eq!(commit.snapshot_id, inline_commit.snapshot_id + 1);
    let state: (i64, Option<i64>, Option<i64>, i64) = sqlx::query_as(AssertSqlSafe(format!(
        "SELECT
            (SELECT begin_snapshot FROM ducklake_delete_file WHERE path = 'delete-1.parquet'),
            (SELECT _ducklake_end_snapshot FROM `{physical}` WHERE _ducklake_row_id = 3),
            (SELECT _ducklake_end_snapshot FROM `{physical}` WHERE _ducklake_row_id = 4),
            (SELECT record_count FROM ducklake_table_stats WHERE table_id = {})",
        setup.table_id
    )))
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        state,
        (commit.snapshot_id, Some(commit.snapshot_id), None, 5),
        "delete file begins at the commit, inline row 3 ends there, row 4 stays \
         live, and the count is left as it was: no file was dropped"
    );
    assert_eq!(
        changes_made(&pool, commit.snapshot_id).await,
        Some(format!(
            "deleted_from_table:{0},inlined_delete:{0}",
            setup.table_id
        ))
    );
}

/// A pure positional-delete snapshot records `deleted_from_table` rather than
/// leaving `changes_made` NULL.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_positional_delete_snapshot_records_changes_made() {
    let (_container, writer, pool) = start_writer().await;
    let (setup, base) = append(&writer, "a.parquet", 2);
    let commit = writer
        .commit_positional_deletes(
            setup.table_id,
            "main",
            "t",
            base.snapshot_id,
            &[DeleteFileEntry {
                data_file_id: file_id(&pool, "a.parquet").await,
                expected_prev_delete_file: None,
                delete: DeleteFileInfo::new("d.parquet", 10, 1),
            }],
        )
        .unwrap();
    assert_eq!(
        changes_made(&pool, commit.snapshot_id).await,
        Some(format!("deleted_from_table:{}", setup.table_id))
    );
}

/// Staging a table (begin_write_transaction) and abandoning the write leaves no
/// table row; the next write creates the table and its columns at its commit
/// instead of failing with a retryable-looking Conflict.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_first_write_commits_after_abandoned_staging() {
    let (_container, writer, pool) = start_writer().await;
    let columns = int_column();
    // Stage the table but never write: only its id was reserved.
    let staged = writer
        .begin_write_transaction("main", "t", &columns, WriteMode::Append)
        .unwrap();
    // The next write's commit creates the columns rather than conflicting.
    let (setup, commit) = append(&writer, "a.parquet", 2);
    assert_ne!(setup.table_id, staged.table_id);
    assert_eq!(commit.snapshot_id, 1, "abandoned staging left no snapshot");
    let live_columns: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_column
         WHERE table_id = ? AND end_snapshot IS NULL",
    )
    .bind(setup.table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(live_columns, 1);
}

/// Every data/delete-file insert path draws from the one `next_file_id` counter, so a
/// sequence mixing appends (formerly AUTO_INCREMENT) with UPDATE-style and
/// compaction registrations (always explicit) allocates distinct ids. Under the
/// old split allocators the UPDATE's explicit id would have collided with the
/// first append's auto-increment id on the primary key.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_unified_file_id_allocation_survives_mixed_paths() {
    let (_container, writer, pool) = start_writer().await;
    let columns = int_column();
    let (setup, _) = append(&writer, "a.parquet", 2);
    append(&writer, "b.parquet", 2);
    let a_id = file_id(&pool, "a.parquet").await;
    let b_id = file_id(&pool, "b.parquet").await;
    // File ids start at 0, as official numbers them.
    assert_eq!((a_id, b_id), (0, 1), "appends allocate from the counter");

    // UPDATE-style commit: register the rewritten file and swap a's delete file
    // in one snapshot. Its explicit ids must not collide with the appends.
    let update = writer
        .begin_write_transaction("main", "t", &columns, WriteMode::Append)
        .unwrap();
    let update_commit = writer
        .register_data_file_with_deletes(
            update.table_id,
            "main",
            "t",
            update.snapshot_id,
            &DataFileInfo::new("c.parquet", 20, 2),
            &[DeleteFileEntry {
                data_file_id: a_id,
                expected_prev_delete_file: None,
                delete: DeleteFileInfo::new("delete-a.parquet", 10, 2),
            }],
            WriteMode::Append,
            update.base_snapshot_id,
            &columns,
            &update.column_ids,
        )
        .unwrap();
    let c_id = file_id(&pool, "c.parquet").await;
    let delete_id: i64 =
        sqlx::query_scalar("SELECT delete_file_id FROM ducklake_delete_file WHERE path = ?")
            .bind("delete-a.parquet")
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(
        (c_id, delete_id),
        (2, 3),
        "the UPDATE's data file and delete file continue the space data and delete \
         files share, as official's `next_file_id`"
    );
    assert_eq!(
        changes_made(&pool, update_commit.snapshot_id).await,
        Some(format!(
            "inserted_into_table:{0},deleted_from_table:{0}",
            setup.table_id
        ))
    );

    // Compaction outputs draw from the same counter as the appends they retire.
    let compact_commit = writer
        .commit_compaction(
            setup.table_id,
            update_commit.snapshot_id,
            &[
                CompactionSourceFile {
                    data_file_id: a_id,
                    delete_file_id: Some(delete_id),
                },
                CompactionSourceFile {
                    data_file_id: b_id,
                    delete_file_id: None,
                },
                CompactionSourceFile {
                    data_file_id: c_id,
                    delete_file_id: None,
                },
            ],
            &[CompactionOutputFile {
                file: DataFileInfo::new("merged.parquet", 40, 4),
                begin_snapshot: None,
                partial_max: None,
            }],
            SourceRetirement::Retire,
        )
        .unwrap();
    let merged_id = file_id(&pool, "merged.parquet").await;
    assert_eq!(merged_id, 4, "compaction output continues the shared space");
    let (rows, distinct_rows, live): (i64, i64, i64) = sqlx::query_as(
        "SELECT COUNT(*), COUNT(DISTINCT data_file_id),
                COUNT(CASE WHEN end_snapshot IS NULL THEN 1 END)
         FROM ducklake_data_file",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        (rows, distinct_rows, live),
        (4, 4, 1),
        "four distinct file ids; only the compaction output is live"
    );
    assert_eq!(
        changes_made(&pool, compact_commit.snapshot_id).await,
        Some(format!("rewrite_delete:{}", setup.table_id))
    );
}

#[rstest::rstest]
#[case::existing_tables(true)]
#[case::new_tables(false)]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_multi_table_write_commits_two_tables(#[case] existing: bool) {
    let container = Mysql::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let conn_str = format!("mysql://root@127.0.0.1:{port}/test");
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let writer = Arc::new(
        MySqlMetadataWriter::new_with_init(&conn_str)
            .await
            .unwrap()
            .with_data_inlining_row_limit(0),
    );
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let pool = sqlx::MySqlPool::connect(&conn_str).await.unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let columns = vec![ColumnDef::from_arrow("id", &DataType::Int32, false).unwrap()];
    if existing {
        for table_name in ["data", "coverage"] {
            let setup = writer
                .begin_write_transaction("main", table_name, &columns, WriteMode::Append)
                .unwrap();
            writer
                .publish_snapshot(
                    setup.table_id,
                    "main",
                    table_name,
                    setup.snapshot_id,
                    WriteMode::Append,
                    setup.base_snapshot_id,
                    &columns,
                    &setup.column_ids,
                )
                .unwrap();
        }
    }
    let table_writer = DuckLakeTableWriter::new(writer, Arc::new(LocalFileSystem::new())).unwrap();
    let mut transaction = table_writer.transaction();
    transaction
        .stage_write(
            "main",
            "data",
            schema.as_ref(),
            WriteMode::Append,
            &[RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
            )
            .unwrap()],
        )
        .await
        .unwrap();
    transaction
        .stage_write(
            "main",
            "coverage",
            schema.as_ref(),
            WriteMode::Append,
            &[RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1]))])
                .unwrap()],
        )
        .await
        .unwrap();

    let committed = transaction.commit().await.unwrap();

    assert_eq!(committed.len(), 2);
    assert_eq!(committed[0].snapshot_id, committed[1].snapshot_id);
    assert_eq!(committed[0].files_written, 1);
    assert_eq!(committed[1].files_written, 1);
    let file_snapshot: i64 =
        sqlx::query_scalar("SELECT begin_snapshot FROM ducklake_data_file WHERE table_id = ?")
            .bind(committed[0].table_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    let second_snapshot: i64 =
        sqlx::query_scalar("SELECT begin_snapshot FROM ducklake_data_file WHERE table_id = ?")
            .bind(committed[1].table_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    let changes: String = sqlx::query_scalar(
        "SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = ?",
    )
    .bind(committed[0].snapshot_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(file_snapshot, committed[0].snapshot_id);
    assert_eq!(second_snapshot, committed[0].snapshot_id);
    let expected = if existing {
        format!(
            "inserted_into_table:{},inserted_into_table:{}",
            committed[0].table_id, committed[1].table_id
        )
    } else {
        format!(
            "created_schema:\"main\",created_table:\"main\".\"data\",inserted_into_table:{},created_table:\"main\".\"coverage\",inserted_into_table:{}",
            committed[0].table_id, committed[1].table_id
        )
    };
    assert_eq!(changes, expected);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_multi_table_write_commits_nested_inlined_rows_atomically() {
    let container = Mysql::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let conn_str = format!("mysql://root@127.0.0.1:{port}/test");
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let writer = Arc::new(MySqlMetadataWriter::new_with_init(&conn_str).await.unwrap());
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let pool = sqlx::MySqlPool::connect(&conn_str).await.unwrap();
    let expected = nested_batch();
    let columns = expected
        .schema()
        .fields()
        .iter()
        .map(|field| {
            ColumnDef::from_arrow(field.name(), field.data_type(), field.is_nullable()).unwrap()
        })
        .collect::<Vec<_>>();
    for table_name in ["nested_a", "nested_b"] {
        let setup = writer
            .begin_write_transaction("main", table_name, &columns, WriteMode::Append)
            .unwrap();
        writer
            .publish_snapshot(
                setup.table_id,
                "main",
                table_name,
                setup.snapshot_id,
                WriteMode::Append,
                setup.base_snapshot_id,
                &columns,
                &setup.field_ids,
            )
            .unwrap();
    }

    let table_writer = DuckLakeTableWriter::new(writer, Arc::new(LocalFileSystem::new())).unwrap();
    let mut transaction = table_writer.transaction();
    for table_name in ["nested_a", "nested_b"] {
        transaction
            .stage_write_with_options(
                "main",
                table_name,
                expected.schema().as_ref(),
                WriteMode::Append,
                std::slice::from_ref(&expected),
                &DuckLakeWriteOptions::default().with_data_inlining_row_limit(2),
            )
            .await
            .unwrap();
    }
    let committed = transaction.commit().await.unwrap();
    assert_eq!(committed.len(), 2);
    assert_eq!(committed[0].snapshot_id, committed[1].snapshot_id);
    assert!(committed.iter().all(|result| result.files_written == 0));

    let provider = MySqlMetadataProvider::from_pool(pool);
    for result in &committed {
        let table_columns = provider
            .get_table_structure(result.table_id, result.snapshot_id)
            .unwrap();
        assert_eq!(
            provider
                .get_inlined_data(result.table_id, result.snapshot_id, &table_columns)
                .unwrap(),
            vec![expected.clone()]
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_migrate_fixes_directory_paths_once() {
    let container = Mysql::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let conn_str = format!("mysql://root@127.0.0.1:{port}/test");
    let writer = MySqlMetadataWriter::new_with_init(&conn_str).await.unwrap();
    writer.set_data_path("/tmp/ducklake-data").unwrap();
    let snapshot_id = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer
        .get_or_create_schema("main", None, snapshot_id)
        .unwrap();
    writer
        .get_or_create_table(schema_id, "users", None, snapshot_id)
        .unwrap();
    assert_eq!(writer.get_data_path().unwrap(), "/tmp/ducklake-data/");

    let pool = MySqlPool::connect(&conn_str).await.unwrap();
    sqlx::query(
        "UPDATE ducklake_metadata SET `value` = '/tmp/ducklake-data' WHERE `key` = 'data_path'",
    )
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query("UPDATE ducklake_schema SET path = 'main'")
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query("UPDATE ducklake_table SET path = 'users'")
        .execute(&pool)
        .await
        .unwrap();
    // An earlier release recorded no layout version.
    sqlx::query(
        "DELETE FROM ducklake_metadata WHERE `key` IN ('datafusion_ducklake_version', 'version')",
    )
    .execute(&pool)
    .await
    .unwrap();

    for _ in 0..2 {
        MySqlMetadataWriter::migrate(&conn_str).await.unwrap();
        let data_path: String = sqlx::query_scalar(
            "SELECT `value` FROM ducklake_metadata WHERE `key` = 'data_path' AND scope IS NULL",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        let schema_path: String = sqlx::query_scalar("SELECT path FROM ducklake_schema")
            .fetch_one(&pool)
            .await
            .unwrap();
        let table_path: String = sqlx::query_scalar("SELECT path FROM ducklake_table")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(data_path, "/tmp/ducklake-data/");
        assert_eq!(schema_path, "main/");
        assert_eq!(table_path, "users/");
    }
}

/// A catalog an earlier release created, with no layout version, is refused
/// until migrated, once. A newer one is read and written when its minimum
/// version admits this release, and refused otherwise.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_refuses_a_catalog_until_migrated() {
    use datafusion_ducklake::catalog_version::{
        LAYOUT_VERSION, LAYOUT_VERSION_KEY, MIN_VERSION, MIN_VERSION_KEY,
    };
    let container = Mysql::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let conn_str = format!("mysql://root@127.0.0.1:{port}/test");
    let writer = MySqlMetadataWriter::new_with_init(&conn_str).await.unwrap();
    writer.create_snapshot().unwrap();
    drop(writer);
    let pool = MySqlPool::connect(&conn_str).await.unwrap();
    let created = (
        mysql_stamped(&pool, LAYOUT_VERSION_KEY).await,
        mysql_stamped(&pool, MIN_VERSION_KEY).await,
    );
    sqlx::query(
        "DELETE FROM ducklake_metadata WHERE `key` IN ('datafusion_ducklake_version', 'version')",
    )
    .execute(&pool)
    .await
    .unwrap();
    // An earlier release created no index on the file statistics.
    sqlx::query("DROP INDEX idx_file_column_stats_table_file_column ON ducklake_file_column_stats")
        .execute(&pool)
        .await
        .unwrap();

    let refused = MySqlMetadataWriter::new(&conn_str).await;
    MySqlMetadataWriter::migrate(&conn_str).await.unwrap();
    let migrated_indexes = mysql_statistics_indexes(&pool).await;
    let reopened = MySqlMetadataWriter::new(&conn_str).await;
    mysql_stamp(&pool, LAYOUT_VERSION + 1, LAYOUT_VERSION).await;
    let compatible_initialized = MySqlMetadataWriter::new_with_init(&conn_str)
        .await
        .map(drop);
    let compatible_migrated = MySqlMetadataWriter::migrate(&conn_str).await;
    let compatible = async { MySqlMetadataWriter::new(&conn_str).await?.create_snapshot() }.await;
    let version = mysql_stamped(&pool, LAYOUT_VERSION_KEY).await;
    let read = async || {
        use datafusion_ducklake::MetadataProvider;
        MySqlMetadataProvider::new(&conn_str)
            .await?
            .get_current_snapshot()
    };
    let compatible_read = read().await;
    mysql_stamp(&pool, LAYOUT_VERSION + 1, LAYOUT_VERSION + 1).await;
    let newer = MySqlMetadataWriter::new(&conn_str).await;
    let newer_read = read().await;

    assert_eq!(
        created,
        (
            vec![LAYOUT_VERSION.to_string()],
            vec![MIN_VERSION.to_string()]
        )
    );
    assert!(compatible_initialized.is_ok(), "{compatible_initialized:?}");
    assert!(
        matches!(
            refused,
            Err(datafusion_ducklake::DuckLakeError::MigrationRequired(_))
        ),
        "{refused:?}"
    );
    assert!(reopened.is_ok(), "{reopened:?}");
    assert_eq!(
        migrated_indexes,
        [(
            "idx_file_column_stats_table_file_column".to_string(),
            "table_id,data_file_id,column_id".to_string()
        )]
    );
    assert!(compatible_migrated.is_ok(), "{compatible_migrated:?}");
    assert!(compatible.is_ok(), "{compatible:?}");
    assert!(compatible_read.is_ok(), "{compatible_read:?}");
    assert_eq!(version, vec![(LAYOUT_VERSION + 1).to_string()]);
    assert!(
        matches!(
            newer,
            Err(datafusion_ducklake::DuckLakeError::Unsupported(_))
        ),
        "{newer:?}"
    );
    assert!(
        matches!(&newer_read, Err(datafusion_ducklake::DuckLakeError::Unsupported(message))
            if message.contains("newer than this release reads")),
        "{newer_read:?}"
    );
}

/// Record `version` as the catalog's layout version and `min_version` as its
/// minimum version, as a newer release's migration would.
async fn mysql_stamp(pool: &MySqlPool, version: u64, min_version: u64) {
    use datafusion_ducklake::catalog_version::{LAYOUT_VERSION_KEY, MIN_VERSION_KEY};
    for (key, value) in [(LAYOUT_VERSION_KEY, version), (MIN_VERSION_KEY, min_version)] {
        sqlx::query("DELETE FROM ducklake_metadata WHERE `key` IN (?, 'version')")
            .bind(key)
            .execute(pool)
            .await
            .unwrap();
        sqlx::query("INSERT INTO ducklake_metadata (`key`, `value`) VALUES (?, ?)")
            .bind(key)
            .bind(value.to_string())
            .execute(pool)
            .await
            .unwrap();
    }
}

async fn mysql_stamped(pool: &MySqlPool, key: &str) -> Vec<String> {
    sqlx::query_scalar("SELECT `value` FROM ducklake_metadata WHERE `key` = ?")
        .bind(key)
        .fetch_all(pool)
        .await
        .unwrap()
}

/// `commit_compaction` stores a `Preserved` output's `row_id_start` (a merge
/// of rowid-adjacent files keeps the first source's range) and NULL for any
/// other output, without moving `next_row_id`: the same contract the SQLite,
/// DuckDB and PostgreSQL writers are held to.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_compaction_stores_a_preserved_row_id_start() {
    let (_container, writer, pool) = start_writer().await;
    let columns = int_column();
    let mut last_snapshot = 0;
    let mut table_id = 0;
    for (path, rows) in [("a.parquet", 2), ("b.parquet", 3), ("c.parquet", 4)] {
        let setup = writer
            .begin_write_transaction("main", "t", &columns, WriteMode::Append)
            .unwrap();
        last_snapshot = writer
            .register_data_file(
                setup.table_id,
                "main",
                "t",
                setup.snapshot_id,
                &DataFileInfo::new(path, 10 * rows, rows),
                WriteMode::Append,
                setup.base_snapshot_id,
                &columns,
                &setup.column_ids,
            )
            .unwrap()
            .snapshot_id;
        table_id = setup.table_id;
    }
    let next_row_id = || async {
        sqlx::query_scalar::<_, i64>(
            "SELECT next_row_id FROM ducklake_table_stats WHERE table_id = ?",
        )
        .bind(table_id)
        .fetch_one(&pool)
        .await
        .unwrap()
    };
    assert_eq!(next_row_id().await, 9);

    // a (rowids 0..2) + b (2..5) merge into one file that keeps start 0.
    let (a_id, b_id, c_id) = (
        file_id(&pool, "a.parquet").await,
        file_id(&pool, "b.parquet").await,
        file_id(&pool, "c.parquet").await,
    );
    let adjacent = writer
        .commit_compaction(
            table_id,
            last_snapshot,
            &[
                CompactionSourceFile {
                    data_file_id: a_id,
                    delete_file_id: None,
                },
                CompactionSourceFile {
                    data_file_id: b_id,
                    delete_file_id: None,
                },
            ],
            &[CompactionOutputFile {
                file: DataFileInfo::new("ab.parquet", 50, 5).with_source_row_id_start(Some(0)),
                begin_snapshot: None,
                partial_max: None,
            }],
            SourceRetirement::Remove,
        )
        .unwrap();
    // c alone, rewritten with embedded rowids, records no range.
    writer
        .commit_compaction(
            table_id,
            adjacent.snapshot_id,
            &[CompactionSourceFile {
                data_file_id: c_id,
                delete_file_id: None,
            }],
            &[CompactionOutputFile {
                file: DataFileInfo::new("c2.parquet", 40, 4),
                begin_snapshot: None,
                partial_max: None,
            }],
            SourceRetirement::Remove,
        )
        .unwrap();

    let stored: Vec<(String, Option<i64>)> = sqlx::query_as(
        "SELECT path, row_id_start FROM ducklake_data_file
         WHERE end_snapshot IS NULL ORDER BY path",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        stored,
        vec![("ab.parquet".to_string(), Some(0)), ("c2.parquet".to_string(), None),]
    );
    assert_eq!(next_row_id().await, 9, "a compaction mints no rowids");
}

/// MySQL creates an inlined data table outside the commit's transaction, so a
/// commit that fails afterwards leaves it behind, unregistered. Readers never
/// see it, and the next commit to take its schema version replaces it with a
/// table of that commit's columns instead of inserting into the stale one.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_orphan_inlined_table_is_ignored_and_replaced() {
    let (_container, writer, pool) = start_writer().await;
    let (setup, commit) = append_inlined(&writer, &[1, 2]);
    let schema_version: i64 =
        sqlx::query_scalar("SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = ?")
            .bind(commit.snapshot_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    // What a rolled-back `ADD COLUMN other` leaves: the next version's table,
    // with that commit's columns and no registry row.
    let orphan = format!(
        "ducklake_inlined_data_{}_{}",
        setup.table_id,
        schema_version + 1
    );
    sqlx::query(AssertSqlSafe(format!(
        "CREATE TABLE `{orphan}` (row_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, \
         id INT, other VARCHAR(10)) ENGINE = InnoDB"
    )))
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(AssertSqlSafe(format!(
        "INSERT INTO `{orphan}` VALUES (99, 0, NULL, 99, 'stale')"
    )))
    .execute(&pool)
    .await
    .unwrap();
    assert_eq!(mysql_table_count(pool.clone(), "t").await, 2);

    let columns = vec![
        ColumnDef::new("id", "int32", false).unwrap(),
        ColumnDef::new("name", "varchar", true).unwrap(),
    ];
    let setup = writer
        .begin_write_transaction("main", "t", &columns, WriteMode::Append)
        .unwrap();
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8View, true),
        ])),
        vec![Arc::new(Int32Array::from(vec![3])), Arc::new(StringViewArray::from(vec!["c"]))],
    )
    .unwrap();
    writer
        .register_inlined_data(
            setup.table_id,
            "main",
            "t",
            setup.snapshot_id,
            &[batch],
            WriteMode::Append,
            setup.base_snapshot_id,
            &columns,
            &setup.column_ids,
            &SnapshotCommitMetadata::default(),
            None,
        )
        .unwrap();
    let registered: Vec<String> = sqlx::query_scalar(
        "SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id = ? \
         ORDER BY schema_version",
    )
    .bind(setup.table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(registered.last(), Some(&orphan));
    let physical: Vec<String> = sqlx::query_scalar(
        "SELECT column_name FROM information_schema.columns
         WHERE table_schema = DATABASE() AND table_name = ? ORDER BY ordinal_position",
    )
    .bind(&orphan)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(physical[3..], ["id".to_string(), "name".to_string()]);
    let batches = mysql_table_batches(pool.clone(), "t").await;
    let text = arrow::util::pretty::pretty_format_batches(&batches)
        .unwrap()
        .to_string();
    assert!(
        text.contains("| 3  | c    |") && !text.contains("stale"),
        "{text}"
    );
    assert_eq!(mysql_table_count(pool, "t").await, 3);
}

/// A create inserts its table row at the commit: a write that fails after
/// setup leaves no row, so later commits expose no column-less table and a
/// retry creates it, and of two writes creating one table the second to commit
/// conflicts, as official DuckLake refuses it.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_create_inserts_the_table_row_at_its_commit() {
    let (_container, writer, pool) = start_writer().await;
    let columns = int_column();
    let publish = |name: &str, setup: &WriteSetupResult| {
        writer.publish_snapshot(
            setup.table_id,
            "main",
            name,
            setup.snapshot_id,
            WriteMode::Replace,
            setup.base_snapshot_id,
            &columns,
            &setup.field_ids,
        )
    };
    let table_rows = |name: &'static str| {
        let pool = pool.clone();
        async move {
            sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM ducklake_table WHERE table_name = ?")
                .bind(name)
                .fetch_one(&pool)
                .await
                .unwrap()
        }
    };

    // A setup its write never commits, as after a failed upload.
    writer
        .begin_write_transaction("main", "failed", &columns, WriteMode::Replace)
        .unwrap();
    let after_failure = table_rows("failed").await;
    append(&writer, "later.parquet", 3);
    let after_later_commit = table_rows("failed").await;
    let retried = writer
        .begin_write_transaction("main", "failed", &columns, WriteMode::Replace)
        .unwrap();
    let created = publish("failed", &retried).unwrap();

    let first = writer
        .begin_write_transaction("main", "twice", &columns, WriteMode::Replace)
        .unwrap();
    let second = writer
        .begin_write_transaction("main", "twice", &columns, WriteMode::Replace)
        .unwrap();
    publish("twice", &first).unwrap();
    let error = publish("twice", &second).unwrap_err();

    assert_eq!(after_failure, 0);
    assert_eq!(after_later_commit, 0);
    assert_eq!(created.table_id, retried.table_id);
    assert_eq!(table_rows("failed").await, 1);
    assert_eq!(
        changes_made(&pool, created.snapshot_id).await,
        Some(format!(
            "created_table:\"main\".\"failed\",inserted_into_table:{}",
            retried.table_id
        ))
    );
    assert_ne!(first.table_id, second.table_id);
    assert!(
        matches!(&error, datafusion_ducklake::DuckLakeError::Conflict(message)
            if message == "table \"main\".\"twice\" was created by another transaction; retry the write"),
        "{error}"
    );
    assert_eq!(table_rows("twice").await, 1);
}

/// Inline commits must not freeze an InnoDB read view before waiting for the
/// preceding commit's snapshot counter lock.
#[rstest::rstest]
#[case::append("append")]
#[case::replace("replace")]
#[case::expected_base("expected_base")]
#[case::partition("partition")]
#[case::delete("delete")]
#[case::schema_version("schema_version")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_inline_commit_reads_after_snapshot_lock(#[case] concurrent: &str) {
    use sqlx::ConnectOptions;
    use std::time::Duration;

    let (_container, writer, pool) = start_writer().await;
    let isolation: String = sqlx::query_scalar("SELECT @@transaction_isolation")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(isolation, "REPEATABLE-READ");
    let (initial, _) = append_inlined(&writer, &[0]);
    let physical = inlined_table(&pool, initial.table_id).await;
    let connection_string = pool.connect_options().to_url_lossy().to_string();
    let waiting_writer = MySqlMetadataWriter::new(&connection_string).await.unwrap();
    let columns = int_column();
    let first_mode = if concurrent == "expected_base" {
        WriteMode::Replace
    } else {
        WriteMode::Append
    };
    let waiting_mode = if concurrent == "replace" {
        WriteMode::Replace
    } else {
        WriteMode::Append
    };
    let first_table = if concurrent == "schema_version" {
        "other"
    } else {
        "t"
    };
    let first = writer
        .begin_write_transaction("main", first_table, &columns, first_mode)
        .unwrap();
    let waiting = waiting_writer
        .begin_write_transaction("main", "t", &columns, waiting_mode)
        .unwrap();
    let expected = (concurrent == "expected_base").then_some(waiting.base_snapshot_id);
    let concurrent = concurrent.to_string();
    let mut gate = pool.acquire().await.unwrap();
    sqlx::query("SELECT GET_LOCK('inline_commit_gate', 30)")
        .execute(&mut *gate)
        .await
        .unwrap();
    // The first writer holds the snapshot counter while this trigger waits.
    // On an unpatched writer the second can read the partition fence first,
    // freezing its view before the first writer commits.
    sqlx::raw_sql("CREATE TRIGGER inline_commit_gate BEFORE INSERT ON ducklake_snapshot FOR EACH ROW BEGIN SET @gate = GET_LOCK('inline_commit_gate', 30); SET @gate = RELEASE_LOCK('inline_commit_gate'); END")
        .execute(&pool).await.unwrap();
    let insert =
        |writer: MySqlMetadataWriter, setup: WriteSetupResult, value: i32, mode, expected| {
            tokio::task::spawn_blocking(move || {
                let columns = int_column();
                let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
                let batch =
                    RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![value]))])
                        .unwrap();
                writer.register_inlined_data(
                    setup.table_id,
                    "main",
                    "t",
                    setup.snapshot_id,
                    &[batch],
                    mode,
                    setup.base_snapshot_id,
                    &columns,
                    &setup.column_ids,
                    &SnapshotCommitMetadata::default(),
                    expected,
                )
            })
        };
    let action = concurrent.clone();
    let first = tokio::task::spawn_blocking(move || match action.as_str() {
        "partition" => writer
            .set_partition_spec(
                first.table_id,
                &[(
                    "id".into(),
                    datafusion_ducklake::PartitionTransform::Identity,
                )],
            )
            .map(|_| ()),
        "delete" => writer
            .commit_inlined_deletes(
                first.table_id,
                "main",
                "t",
                first.base_snapshot_id,
                &[InlinedRowRef {
                    table_name: physical,
                    row_id: 0,
                }],
            )
            .map(|_| ()),
        "schema_version" => writer
            .register_data_file(
                first.table_id,
                "main",
                "other",
                first.snapshot_id,
                &DataFileInfo::new("other.parquet", 10, 1),
                first_mode,
                first.base_snapshot_id,
                &int_column(),
                &first.column_ids,
            )
            .map(|_| ()),
        _ => {
            let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let batch =
                RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![-10]))]).unwrap();
            writer
                .register_inlined_data(
                    first.table_id,
                    "main",
                    "t",
                    first.snapshot_id,
                    &[batch],
                    first_mode,
                    first.base_snapshot_id,
                    &int_column(),
                    &first.column_ids,
                    &SnapshotCommitMetadata::default(),
                    None,
                )
                .map(|_| ())
        },
    });
    let wait_for = async |sql: &'static str| {
        tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                let waiting: i64 = sqlx::query_scalar(sql).fetch_one(&pool).await.unwrap();
                if waiting > 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    };
    wait_for("SELECT COUNT(*) FROM information_schema.processlist WHERE DB = DATABASE() AND STATE = 'User lock'").await;
    let second = insert(waiting_writer, waiting, 20, waiting_mode, expected);
    wait_for("SELECT COUNT(*) FROM performance_schema.data_lock_waits w JOIN performance_schema.data_locks l ON l.ENGINE_LOCK_ID = w.REQUESTING_ENGINE_LOCK_ID WHERE l.OBJECT_SCHEMA = DATABASE() AND l.OBJECT_NAME = 'ducklake_metadata'").await;
    sqlx::query("SELECT RELEASE_LOCK('inline_commit_gate')")
        .execute(&mut *gate)
        .await
        .unwrap();
    first.await.unwrap().unwrap();
    let second = second.await.unwrap();
    sqlx::raw_sql("DROP TRIGGER inline_commit_gate")
        .execute(&pool)
        .await
        .unwrap();
    if matches!(
        concurrent.as_str(),
        "replace" | "expected_base" | "partition" | "delete"
    ) {
        assert!(
            matches!(second, Err(datafusion_ducklake::DuckLakeError::Conflict(_))),
            "waiting inline commit must reject the concurrent change: {second:?}"
        );
        return;
    }
    let second = second.unwrap();
    let catalog = DuckLakeCatalog::new(MySqlMetadataProvider::from_pool(pool.clone()))
        .unwrap()
        .with_row_lineage(true);
    let context = SessionContext::new();
    context.register_catalog("ducklake", Arc::new(catalog));
    let batches = context
        .sql("SELECT rowid, id FROM ducklake.main.t ORDER BY rowid, id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut rows = Vec::new();
    for batch in batches {
        let rowids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let values = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        rows.extend((0..batch.num_rows()).map(|i| (rowids.value(i), values.value(i))));
    }
    eprintln!("{concurrent}: visible rows = {rows:?}");
    if concurrent == "append" {
        assert_eq!(
            rows,
            vec![(0, 0), (1, -10), (2, 20)],
            "waiting inline commit must see the preceding row-id allocation"
        );
        let bounds: (Option<String>, Option<String>) = sqlx::query_as(
            "SELECT min_value, max_value FROM ducklake_table_column_stats WHERE table_id = ?",
        )
        .bind(initial.table_id)
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(
            bounds,
            (Some("-10".into()), Some("20".into())),
            "waiting inline commit must merge the preceding bounds"
        );
    } else {
        assert_eq!(rows, vec![(0, 0), (1, 20)]);
        let versions: Vec<(i64, Option<i64>, Option<i64>)> = sqlx::query_as("SELECT schema_version, next_catalog_id, next_file_id FROM ducklake_snapshot WHERE snapshot_id BETWEEN ? AND ? ORDER BY snapshot_id")
            .bind(second.snapshot_id - 1).bind(second.snapshot_id).fetch_all(&pool).await.unwrap();
        assert_eq!(versions.len(), 2);
        assert_eq!(
            versions[0].0, versions[1].0,
            "waiting inline commit must carry the preceding schema version"
        );
        assert!(
            versions[1].1 >= versions[0].1 && versions[1].2 >= versions[0].2,
            "waiting inline commit must not regress the preceding watermarks: {versions:?}"
        );
    }
}

/// A new catalog indexes its file statistics. A filtered listing reads them
/// through that index, the unfiltered page does not, and a catalog without the
/// index, as an earlier release created it, still reads.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn mysql_reads_file_statistics_through_the_index_when_filtered() {
    let (_container, writer, pool) = start_writer().await;
    // The second table makes the first one's statistics a small share of them all,
    // so MySQL reads them through the index unless the statement forbids it.
    let table_id = write_files_with_statistics(&writer, "t", 10);
    write_files_with_statistics(&writer, "other", 200);
    let indexes = mysql_statistics_indexes(&pool).await;

    let provider = MySqlMetadataProvider::from_pool(pool.clone());
    let snapshot = provider.get_current_snapshot().unwrap();
    let column = Arc::new(Column::new("id", 0)) as Arc<dyn PhysicalExpr>;
    let predicate =
        Arc::new(BinaryExpr::new(column, Operator::Eq, lit(5i32))) as Arc<dyn PhysicalExpr>;
    let schema = Schema::new(vec![Field::new("id", DataType::Int32, false)]);
    let columns = provider.get_table_structure(table_id, snapshot).unwrap();
    let filter = lower_predicate(&predicate, &schema, &columns).unwrap();
    let pages = || {
        (
            provider
                .get_table_file_metadata_page_filtered(table_id, snapshot, None, 100, Some(&filter))
                .unwrap(),
            provider
                .get_table_file_metadata_page(table_id, snapshot, None, 100)
                .unwrap(),
        )
    };

    for statement in ["SET GLOBAL log_output = 'TABLE'", "SET GLOBAL general_log = 1"] {
        sqlx::raw_sql(statement).execute(&pool).await.unwrap();
    }
    let (filtered, unfiltered) = pages();
    sqlx::raw_sql("SET GLOBAL general_log = 0")
        .execute(&pool)
        .await
        .unwrap();
    // The server logs each statement the provider ran, with its parameters.
    let statements: Vec<String> = sqlx::query_scalar(
        "SELECT CONVERT(argument USING utf8mb4) FROM mysql.general_log
         WHERE command_type = 'Execute'
           AND CONVERT(argument USING utf8mb4) LIKE '%FROM ducklake_file_column_stats%'
         ORDER BY event_time",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    let mut reads = Vec::new();
    for statement in &statements {
        let plan = sqlx::raw_sql(AssertSqlSafe(format!("EXPLAIN {statement}")))
            .fetch_all(&pool)
            .await
            .unwrap();
        reads.extend(plan.iter().filter_map(|row| {
            let table: Option<String> = row.try_get("table").unwrap();
            let key: Option<String> = row.try_get("key").unwrap();
            table
                .filter(|name| name == "ducklake_file_column_stats" || name == "stats")
                .map(|name| (name, key))
        }));
    }

    assert_eq!(
        indexes,
        [(
            "idx_file_column_stats_table_file_column".to_string(),
            "table_id,data_file_id,column_id".to_string()
        )]
    );
    let index = Some("idx_file_column_stats_table_file_column".to_string());
    assert_eq!(
        reads,
        [
            ("ducklake_file_column_stats".to_string(), index.clone()),
            ("stats".to_string(), index),
            ("stats".to_string(), None),
        ]
    );
    assert_eq!((filtered.len(), unfiltered.len()), (1, 10));
    assert_eq!(filtered[0].column_statistics.len(), 1);
    assert!(
        unfiltered
            .iter()
            .all(|file| file.column_statistics.len() == 1)
    );

    sqlx::query("DROP INDEX idx_file_column_stats_table_file_column ON ducklake_file_column_stats")
        .execute(&pool)
        .await
        .unwrap();
    let (filtered_without, unfiltered_without) = pages();

    assert_eq!(format!("{filtered_without:?}"), format!("{filtered:?}"));
    assert_eq!(format!("{unfiltered_without:?}"), format!("{unfiltered:?}"));
}

/// Register `count` files in a new table `name`, the `n`th holding only `n`, and
/// return the table's id.
fn write_files_with_statistics(writer: &MySqlMetadataWriter, name: &str, count: i64) -> i64 {
    let columns = int_column();
    let setup = writer
        .begin_write_transaction("main", name, &columns, WriteMode::Append)
        .unwrap();
    let files: Vec<_> = (1..=count)
        .map(|n| {
            DataFileInfo::new(format!("{name}-{n}.parquet"), 100, 1).with_column_stats(vec![
                ColumnStat {
                    column_id: setup.column_ids[0],
                    min_value: Some(n.to_string()),
                    max_value: Some(n.to_string()),
                    null_count: Some(0),
                    value_count: Some(1),
                    contains_nan: None,
                    column_size_bytes: Some(4),
                },
            ])
        })
        .collect();
    writer
        .register_data_files(
            setup.table_id,
            "main",
            name,
            setup.snapshot_id,
            &files,
            WriteMode::Append,
            setup.base_snapshot_id,
            &columns,
            &setup.column_ids,
        )
        .unwrap();
    setup.table_id
}

/// The indexes on `ducklake_file_column_stats`, each with its columns.
async fn mysql_statistics_indexes(pool: &MySqlPool) -> Vec<(String, String)> {
    sqlx::query_as(
        "SELECT CAST(index_name AS CHAR),
                CAST(GROUP_CONCAT(column_name ORDER BY seq_in_index) AS CHAR)
         FROM information_schema.statistics
         WHERE table_schema = DATABASE() AND table_name = 'ducklake_file_column_stats'
         GROUP BY index_name
         ORDER BY index_name",
    )
    .fetch_all(pool)
    .await
    .unwrap()
}
