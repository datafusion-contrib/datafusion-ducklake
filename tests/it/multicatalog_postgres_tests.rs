#![cfg(feature = "write-postgres")]
//! Integration tests for the multicatalog Postgres writer.
//!
//! Covers:
//! - DDL bootstrap idempotency
//! - `MulticatalogManager::create_catalog` semantics
//! - Single-catalog write flow on Postgres
//! - Cross-catalog isolation (writes in catalog A invisible to catalog B)
//! - Per-catalog dense `schema_version` allocation
//! - No orphan mapping rows after writes

use std::sync::Arc;

use arrow::datatypes::{DataType, Field};
use datafusion_ducklake::metadata_writer::{
    ColumnDef, ColumnStat, DataFileInfo, MetadataWriter, SnapshotCommitMetadata, WriteMode,
};
use datafusion_ducklake::{
    DuckLakeError, DuckLakeTableWriter, MetadataProvider, MulticatalogManager,
    MulticatalogProvider, NullOrder, PartitionTransform, PostgresMetadataWriter, SortDirection,
    SortField, TableWriteOptions, TagObjectType, TagTarget, TypeChangeOperation,
    TypeChangeWriteMode, initialize_multicatalog_schema,
};
use sqlx::AssertSqlSafe;
use sqlx::Row;
use sqlx::postgres::{PgPool, PgPoolOptions};
use testcontainers::ContainerAsync;
use testcontainers::runners::AsyncRunner;
use testcontainers_modules::postgres::Postgres;

async fn spin_up_postgres() -> anyhow::Result<(PgPool, ContainerAsync<Postgres>)> {
    let container = Postgres::default().start().await?;
    let port = container.get_host_port_ipv4(5432).await?;
    let conn_str = format!("postgresql://postgres:postgres@127.0.0.1:{}/postgres", port);
    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&conn_str)
        .await?;
    initialize_multicatalog_schema(&pool).await?;
    Ok((pool, container))
}

/// Migrate the store as one an earlier release left, which recorded no layout
/// version.
async fn migrate_as_an_earlier_release(pool: &PgPool) {
    sqlx::query(
        "DELETE FROM ducklake_metadata WHERE key = 'datafusion_ducklake_multicatalog_version'",
    )
    .execute(pool)
    .await
    .unwrap();
    datafusion_ducklake::migrate_multicatalog_schema(pool)
        .await
        .unwrap();
}
/// A commit queued behind another transaction's hold on `ducklake_snapshot`
/// is stamped with the time it inserts its snapshot, as official stamps it
/// (`clock_timestamp()`), not when its transaction began (`NOW()`): its time
/// is at least the moment the hold is released, and snapshot times never
/// decrease with snapshot ids, which `with_snapshot_at` and expiry by age rely
/// on.
pub(crate) async fn assert_queued_commit_is_stamped_at_commit(
    writer: Arc<dyn MetadataWriter>,
    pool: &PgPool,
) {
    let mut hold = pool.begin().await.unwrap();
    sqlx::query("LOCK TABLE ducklake_snapshot IN EXCLUSIVE MODE")
        .execute(&mut *hold)
        .await
        .unwrap();
    let commit = tokio::task::spawn_blocking(move || writer.create_snapshot());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let waiting: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock'",
        )
        .fetch_one(pool)
        .await
        .unwrap();
        if waiting > 0 {
            break;
        }
        assert!(
            !commit.is_finished(),
            "the commit did not wait for the hold"
        );
        assert!(
            std::time::Instant::now() < deadline,
            "the commit never waited for the hold"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    // Long enough that a stamp taken when the commit began is told apart.
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    let released: chrono::DateTime<chrono::Utc> = sqlx::query_scalar("SELECT clock_timestamp()")
        .fetch_one(&mut *hold)
        .await
        .unwrap();
    hold.commit().await.unwrap();
    let snapshot_id = commit.await.unwrap().unwrap();
    let stamped: chrono::DateTime<chrono::Utc> =
        sqlx::query_scalar("SELECT snapshot_time FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(snapshot_id)
            .fetch_one(pool)
            .await
            .unwrap();
    assert!(
        stamped >= released,
        "snapshot {snapshot_id} stamped {stamped}, before it could commit at {released}"
    );
    let times: Vec<(i64, chrono::DateTime<chrono::Utc>)> =
        sqlx::query_as("SELECT snapshot_id, snapshot_time FROM ducklake_snapshot ORDER BY 1")
            .fetch_all(pool)
            .await
            .unwrap();
    for pair in times.windows(2) {
        assert!(
            pair[0].1 <= pair[1].1,
            "snapshot times run backwards: {pair:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_queued_commit_is_stamped_when_it_commits() {
    let (pool, _container) = spin_up_postgres().await.unwrap();
    let manager = MulticatalogManager::new(pool.clone());
    // Another catalog's snapshots share the table and the id sequence.
    manager.create_catalog("other").await.unwrap();
    let catalog_id = manager.create_catalog("lake").await.unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();
    let temp = tempfile::TempDir::new().unwrap();
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    assert_queued_commit_is_stamped_at_commit(Arc::new(writer), &pool).await;
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_provider_reads_inlined_rows() {
    use std::sync::Arc;

    use arrow::array::{Array, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use datafusion_ducklake::metadata_provider::MetadataProvider;
    use datafusion_ducklake::{MulticatalogProvider, SnapshotCommitMetadata};
    use tempfile::TempDir;

    let (pool, _container) = spin_up_postgres().await.unwrap();
    let manager = MulticatalogManager::new(pool.clone());
    let catalog_id = manager.create_catalog("inline_read").await.unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "value",
        DataType::Int64,
        false,
    )]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from(vec![7]))],
    )
    .unwrap();
    let columns = vec![ColumnDef::new("value", "BIGINT", false).unwrap()];
    let setup = writer
        .begin_write_transaction("main", "values", &columns, WriteMode::Append)
        .unwrap();
    let result = writer
        .register_inlined_data(
            setup.table_id,
            "main",
            "values",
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
    let provider = MulticatalogProvider::with_pool_and_id(pool, catalog_id)
        .await
        .unwrap();
    let columns = provider
        .get_table_structure(result.table_id, result.snapshot_id)
        .unwrap();
    let batches = provider
        .get_inlined_data(result.table_id, result.snapshot_id, &columns)
        .unwrap();
    let values = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();

    assert_eq!(batches.len(), 1);
    assert_eq!(values.values(), &[7]);
}

fn cols() -> Vec<ColumnDef> {
    vec![
        ColumnDef::new("id", "int64", false).unwrap(),
        ColumnDef::new("name", "varchar", true).unwrap(),
    ]
}

fn assert_unsupported_type_change<T>(
    res: datafusion_ducklake::Result<T>,
    expected_operation: TypeChangeOperation,
    expected_column: &str,
    expected_from: &str,
    expected_to: &str,
    context: &str,
) {
    match res {
        Err(DuckLakeError::UnsupportedTypeChange {
            operation,
            column,
            from,
            to,
        }) => {
            assert_eq!(operation, expected_operation, "{context}: operation");
            assert_eq!(column, expected_column, "{context}: column");
            assert_eq!(from, expected_from, "{context}: from");
            assert_eq!(to, expected_to, "{context}: to");
        },
        Err(other) => panic!("{context}: expected UnsupportedTypeChange, got {other:?}"),
        Ok(_) => panic!("{context}: expected UnsupportedTypeChange, got Ok"),
    }
}

fn assert_invalid_config<T>(res: datafusion_ducklake::Result<T>, context: &str) {
    match res {
        Err(DuckLakeError::InvalidConfig(_)) => {},
        Err(DuckLakeError::UnsupportedTypeChange {
            ..
        }) => {
            panic!("{context}: expected InvalidConfig, got UnsupportedTypeChange")
        },
        Err(other) => panic!("{context}: expected InvalidConfig, got {other:?}"),
        Ok(_) => panic!("{context}: expected InvalidConfig, got Ok"),
    }
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn comments_and_tags_are_catalog_scoped_and_tombstoned_on_drop() {
    let (pool, _container) = spin_up_postgres().await.unwrap();
    let manager = MulticatalogManager::new(pool.clone());
    let catalog_id = manager.create_catalog("tags").await.unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();
    let setup = writer
        .begin_write_transaction("main", "events", &cols(), WriteMode::Replace)
        .unwrap();
    writer
        .publish_snapshot(
            setup.table_id,
            "main",
            "events",
            setup.snapshot_id,
            WriteMode::Replace,
            setup.base_snapshot_id,
            &cols(),
            &setup.column_ids,
        )
        .unwrap();
    let version_before_tags = sqlx::query_scalar::<_, i64>(
        "SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $1",
    )
    .bind(current_head(&pool, catalog_id).await)
    .fetch_one(&pool)
    .await
    .unwrap();
    let table_comment_snapshot = writer
        .set_tag(
            TagTarget::Object {
                object_type: TagObjectType::Table,
                object_id: setup.table_id,
            },
            "comment",
            Some("events table"),
        )
        .unwrap();
    let column_tag_snapshot = writer
        .set_tag(
            TagTarget::Column {
                table_id: setup.table_id,
                column_id: setup.column_ids[0],
            },
            "comment",
            Some("internal"),
        )
        .unwrap();
    let tag_schema_versions: Vec<i64> = sqlx::query_scalar(
        "SELECT schema_version FROM ducklake_snapshot
         WHERE snapshot_id IN ($1, $2) ORDER BY snapshot_id",
    )
    .bind(table_comment_snapshot)
    .bind(column_tag_snapshot)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        tag_schema_versions,
        vec![version_before_tags + 1, version_before_tags + 2]
    );
    let ledger_rows: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_schema_versions WHERE begin_snapshot IN ($1, $2)",
    )
    .bind(table_comment_snapshot)
    .bind(column_tag_snapshot)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(ledger_rows, 0);
    let altered = Some(format!("altered_table:{}", setup.table_id));
    assert_eq!(
        snapshot_changes(&pool, table_comment_snapshot).await,
        altered
    );
    assert_eq!(snapshot_changes(&pool, column_tag_snapshot).await, altered);
    let head_before_refusals = current_head(&pool, catalog_id).await;
    let schema_target = TagTarget::Object {
        object_type: TagObjectType::Schema,
        object_id: 1,
    };
    let column_target = TagTarget::Column {
        table_id: setup.table_id,
        column_id: setup.column_ids[0],
    };
    assert!(writer.set_tag(schema_target, "comment", Some("x")).is_err());
    assert!(
        writer
            .set_tag(column_target, "classification", Some("x"))
            .is_err()
    );
    assert_eq!(current_head(&pool, catalog_id).await, head_before_refusals);

    let provider = MulticatalogProvider::with_pool_and_id(pool.clone(), catalog_id)
        .await
        .unwrap();
    assert_eq!(
        provider.get_current_snapshot().unwrap(),
        column_tag_snapshot
    );
    assert_eq!(
        provider
            .get_tags(
                TagTarget::Object {
                    object_type: TagObjectType::Table,
                    object_id: setup.table_id,
                },
                column_tag_snapshot,
            )
            .unwrap()[0]
            .value
            .as_deref(),
        Some("events table")
    );
    assert_eq!(
        provider
            .list_all_column_tags(column_tag_snapshot)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        provider.list_all_object_tags(column_tag_snapshot).unwrap()[0].object_type,
        Some(TagObjectType::Table)
    );
    assert!(
        manager
            .drop_table_in_catalog("tags", "main", "events")
            .await
            .unwrap()
    );
    let drop_snapshot = provider.get_current_snapshot().unwrap();
    assert!(drop_snapshot > column_tag_snapshot);
    for target in [
        TagTarget::Object {
            object_type: TagObjectType::Table,
            object_id: setup.table_id,
        },
        column_target,
    ] {
        assert!(writer.set_tag(target, "comment", Some("late")).is_err());
    }
    assert_eq!(provider.get_current_snapshot().unwrap(), drop_snapshot);
    assert!(
        provider
            .list_all_object_tags(drop_snapshot)
            .unwrap()
            .is_empty()
    );
    assert!(
        provider
            .list_all_column_tags(drop_snapshot)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        provider
            .list_all_object_tags(table_comment_snapshot)
            .unwrap()
            .len(),
        1
    );

    // Object tags go once no surviving snapshot covers them; column tags go with their dead
    // table, so expire every snapshot the dropped table lived in.
    let table_lifetime: Vec<i64> = sqlx::query_scalar(
        "SELECT m.snapshot_id FROM ducklake_catalog_snapshot_map m
         WHERE m.catalog_id = $1 AND m.snapshot_id < $2 ORDER BY m.snapshot_id",
    )
    .bind(catalog_id)
    .bind(drop_snapshot)
    .fetch_all(&pool)
    .await
    .unwrap();
    manager
        .expire_snapshots_in_catalog(
            "tags",
            datafusion_ducklake::maintenance::ExpireCriteria::Versions(table_lifetime),
        )
        .await
        .unwrap();
    let remaining: i64 = sqlx::query_scalar(
        "SELECT (SELECT COUNT(*) FROM ducklake_catalog_tag WHERE catalog_id = $1)
              + (SELECT COUNT(*) FROM ducklake_catalog_column_tag WHERE catalog_id = $1)",
    )
    .bind(catalog_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(remaining, 0);
}

/// Current catalog head = MAX(snapshot_id) over the catalog's mapping rows
/// (mirrors `MulticatalogProvider::get_current_snapshot`).
async fn current_head(pool: &PgPool, catalog_id: i64) -> i64 {
    sqlx::query(
        "SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_catalog_snapshot_map
         WHERE catalog_id = $1",
    )
    .bind(catalog_id)
    .fetch_one(pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap()
}

async fn snapshot_changes(pool: &PgPool, snapshot_id: i64) -> Option<String> {
    sqlx::query_scalar("SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = $1")
        .bind(snapshot_id)
        .fetch_one(pool)
        .await
        .unwrap()
}

/// Total record_count of the files visible to a reader at the current head —
/// the same window predicate the read path applies.
async fn visible_records_at_head(pool: &PgPool, catalog_id: i64, table_id: i64) -> i64 {
    let head = current_head(pool, catalog_id).await;
    sqlx::query(
        "SELECT COALESCE(SUM(record_count), 0)::bigint FROM ducklake_data_file
         WHERE table_id = $1
           AND $2 >= begin_snapshot
           AND ($2 < end_snapshot OR end_snapshot IS NULL)",
    )
    .bind(table_id)
    .bind(head)
    .fetch_one(pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn postgres_writer_persists_recursive_columns() {
    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("nested_columns")
        .await
        .unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();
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
    let columns = vec![ColumnDef::from_arrow("bids", &levels, false).unwrap()];

    let setup = writer
        .begin_write_transaction("public", "depths", &columns, WriteMode::Replace)
        .unwrap();
    assert_eq!(setup.column_ids, vec![setup.field_ids[0]]);
    assert_eq!(setup.field_ids.len(), 4);
    writer
        .register_data_file(
            setup.table_id,
            "public",
            "depths",
            setup.snapshot_id,
            &DataFileInfo::new("depths.parquet", 1, 1),
            WriteMode::Replace,
            setup.base_snapshot_id,
            &columns,
            &setup.field_ids,
        )
        .unwrap();

    let rows = sqlx::query(
        "SELECT column_id, column_name, column_type, parent_column
         FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL
         ORDER BY column_order",
    )
    .bind(setup.table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    let actual = rows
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
        actual,
        vec![
            (setup.field_ids[0], "bids".into(), "list".into(), None),
            (
                setup.field_ids[1],
                "element".into(),
                "struct".into(),
                Some(setup.field_ids[0]),
            ),
            (
                setup.field_ids[2],
                "price".into(),
                "decimal(38, 16)".into(),
                Some(setup.field_ids[1]),
            ),
            (
                setup.field_ids[3],
                "count".into(),
                "uint32".into(),
                Some(setup.field_ids[1]),
            ),
        ]
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn postgres_writes_record_snapshot_changes_and_commit_metadata() {
    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("snapshot_changes")
        .await
        .unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();

    let first = writer
        .begin_write_transaction("public", "events", &cols(), WriteMode::Replace)
        .unwrap();
    let first_commit = writer
        .register_data_file(
            first.table_id,
            "public",
            "events",
            first.snapshot_id,
            &DataFileInfo::new("first.parquet", 1_024, 11),
            WriteMode::Replace,
            first.base_snapshot_id,
            &cols(),
            &first.column_ids,
        )
        .unwrap();

    let second = writer
        .begin_write_transaction("public", "events", &cols(), WriteMode::Append)
        .unwrap();
    let commit_metadata = SnapshotCommitMetadata::new()
        .with_author("Jane Doe")
        .with_message("Append imported events")
        .with_extra_info("opaque-import-id");
    let second_commit = writer
        .register_data_file_with_commit_metadata(
            second.table_id,
            "public",
            "events",
            second.snapshot_id,
            &DataFileInfo::new("second.parquet", 2_048, 17),
            WriteMode::Append,
            second.base_snapshot_id,
            &cols(),
            &second.column_ids,
            &commit_metadata,
            None,
        )
        .unwrap();

    let rows = sqlx::query(
        "SELECT c.snapshot_id, c.changes_made, c.author, c.commit_message,
                c.commit_extra_info
         FROM ducklake_snapshot_changes c
         JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = c.snapshot_id
         WHERE m.catalog_id = $1
         ORDER BY c.snapshot_id",
    )
    .bind(catalog_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    let actual = rows
        .iter()
        .map(|row| {
            (
                row.try_get::<i64, _>("snapshot_id").unwrap(),
                row.try_get::<String, _>("changes_made").unwrap(),
                row.try_get::<Option<String>, _>("author").unwrap(),
                row.try_get::<Option<String>, _>("commit_message").unwrap(),
                row.try_get::<Option<String>, _>("commit_extra_info")
                    .unwrap(),
            )
        })
        .collect::<Vec<_>>();

    assert_eq!(
        actual,
        vec![
            (
                first_commit.snapshot_id,
                format!(
                    "created_schema:\"public\",created_table:\"public\".\"events\",\
                     inserted_into_table:{}",
                    first.table_id
                ),
                None,
                None,
                None,
            ),
            (
                second_commit.snapshot_id,
                format!("inserted_into_table:{}", second.table_id),
                Some("Jane Doe".to_string()),
                Some("Append imported events".to_string()),
                Some("opaque-import-id".to_string()),
            ),
        ],
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn postgres_fileless_and_partition_ddl_record_snapshot_changes() {
    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("snapshot_ddl")
        .await
        .unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();

    let bare_snapshot = writer.create_snapshot().unwrap();
    let setup = writer
        .begin_write_transaction("ma\"in", "ev\"ents", &cols(), WriteMode::Replace)
        .unwrap();
    let published = writer
        .publish_snapshot(
            setup.table_id,
            "ma\"in",
            "ev\"ents",
            setup.snapshot_id,
            WriteMode::Replace,
            setup.base_snapshot_id,
            &cols(),
            &setup.column_ids,
        )
        .unwrap();
    let partition_snapshot = writer
        .set_partition_spec(
            setup.table_id,
            &[("id".to_string(), PartitionTransform::Identity)],
        )
        .unwrap();
    let reset_snapshot = writer.reset_partition_spec(setup.table_id).unwrap();

    let rows = sqlx::query_as::<_, (i64, Option<String>)>(
        "SELECT changes.snapshot_id, changes.changes_made
         FROM ducklake_snapshot_changes changes
         JOIN ducklake_catalog_snapshot_map map
           ON map.snapshot_id = changes.snapshot_id
         WHERE map.catalog_id = $1
         ORDER BY changes.snapshot_id",
    )
    .bind(catalog_id)
    .fetch_all(&pool)
    .await
    .unwrap();

    assert_eq!(
        rows,
        vec![
            (bare_snapshot, None),
            (
                published.snapshot_id,
                Some(format!(
                    "created_schema:\"ma\"\"in\",created_table:\"ma\"\"in\".\"ev\"\"ents\",\
                     inserted_into_table:{}",
                    setup.table_id,
                )),
            ),
            (
                partition_snapshot,
                Some(format!("altered_table:{}", setup.table_id)),
            ),
            (
                reset_snapshot,
                Some(format!("altered_table:{}", setup.table_id)),
            ),
        ],
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn postgres_partitioned_write_honors_expected_snapshot() {
    use std::sync::Arc;

    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("partition_fencing")
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let writer = Arc::new(
        PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
            .await
            .unwrap()
            .with_data_inlining_row_limit(0),
    );
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());
    let metadata: Arc<dyn MetadataWriter> = writer.clone();
    let table_writer = DuckLakeTableWriter::new(metadata, store).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let initial_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from(vec![1]))],
    )
    .unwrap();
    let initial = table_writer
        .write_table("public", "events", &[initial_batch])
        .await
        .unwrap();
    let partition_snapshot = writer
        .set_partition_spec(
            initial.table_id,
            &[("id".to_string(), PartitionTransform::Identity)],
        )
        .unwrap();
    let partition_id: i64 = sqlx::query_scalar(
        "SELECT partition_id FROM ducklake_partition_info
         WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(initial.table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    let options = TableWriteOptions::new().with_expected_base_snapshot_id(partition_snapshot);
    let append_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from(vec![2]))],
    )
    .unwrap();

    let appended = table_writer
        .write_partitioned_with_options(
            "public",
            "events",
            schema.as_ref(),
            WriteMode::Append,
            partition_id,
            &["id".to_string()],
            vec![(vec![Some("2".to_string())], vec![append_batch])],
            &options,
        )
        .await
        .unwrap();

    assert_eq!(appended.snapshot_id, partition_snapshot + 1);
    assert_eq!(appended.table_id, initial.table_id);
    assert_eq!(appended.schema_id, initial.schema_id);
    assert_eq!(appended.files_written, 1);
    assert_eq!(appended.records_written, 1);

    let stale_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from(vec![3]))],
    )
    .unwrap();
    let error = table_writer
        .write_partitioned_with_options(
            "public",
            "events",
            schema.as_ref(),
            WriteMode::Append,
            partition_id,
            &["id".to_string()],
            vec![(vec![Some("3".to_string())], vec![stale_batch])],
            &options,
        )
        .await
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        format!(
            "Write conflict: Replace on table {} conflicts with a concurrent write committed since \
             snapshot {}; aborting (retry the write against the new generation)",
            initial.table_id, partition_snapshot,
        ),
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn conditional_append_rejects_table_change_after_expected_snapshot() {
    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("conditional_append")
        .await
        .unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();

    let initial = writer
        .begin_write_transaction("public", "events", &cols(), WriteMode::Replace)
        .unwrap();
    let initial_commit = writer
        .register_data_file(
            initial.table_id,
            "public",
            "events",
            initial.snapshot_id,
            &DataFileInfo::new("initial.parquet", 1_024, 11),
            WriteMode::Replace,
            initial.base_snapshot_id,
            &cols(),
            &initial.column_ids,
        )
        .unwrap();
    let conditional = writer
        .begin_write_transaction("public", "events", &cols(), WriteMode::Append)
        .unwrap();
    let concurrent = writer
        .begin_write_transaction("public", "events", &cols(), WriteMode::Append)
        .unwrap();
    let concurrent_commit = writer
        .register_data_file(
            concurrent.table_id,
            "public",
            "events",
            concurrent.snapshot_id,
            &DataFileInfo::new("concurrent.parquet", 2_048, 17),
            WriteMode::Append,
            concurrent.base_snapshot_id,
            &cols(),
            &concurrent.column_ids,
        )
        .unwrap();

    let error = writer
        .register_data_file_with_commit_metadata(
            conditional.table_id,
            "public",
            "events",
            conditional.snapshot_id,
            &DataFileInfo::new("conditional.parquet", 4_096, 23),
            WriteMode::Append,
            initial_commit.snapshot_id,
            &cols(),
            &conditional.column_ids,
            &SnapshotCommitMetadata::default(),
            Some(initial_commit.snapshot_id),
        )
        .unwrap_err();

    assert!(matches!(error, DuckLakeError::Conflict(_)));
    assert_eq!(
        current_head(&pool, catalog_id).await,
        concurrent_commit.snapshot_id
    );
    assert_eq!(
        visible_records_at_head(&pool, catalog_id, initial.table_id).await,
        28,
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn conditional_append_with_new_column_does_not_conflict_with_itself() {
    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("conditional_column_append")
        .await
        .unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();

    let initial = writer
        .begin_write_transaction("public", "events", &cols(), WriteMode::Replace)
        .unwrap();
    let initial_commit = writer
        .register_data_file(
            initial.table_id,
            "public",
            "events",
            initial.snapshot_id,
            &DataFileInfo::new("initial.parquet", 1_024, 11),
            WriteMode::Replace,
            initial.base_snapshot_id,
            &cols(),
            &initial.column_ids,
        )
        .unwrap();
    let mut extended_columns = cols();
    extended_columns.push(ColumnDef::new("note", "varchar", true).unwrap());
    let conditional = writer
        .begin_write_transaction("public", "events", &extended_columns, WriteMode::Append)
        .unwrap();

    let committed = writer
        .register_data_file_with_commit_metadata(
            conditional.table_id,
            "public",
            "events",
            conditional.snapshot_id,
            &DataFileInfo::new("extended.parquet", 2_048, 17),
            WriteMode::Append,
            conditional.base_snapshot_id,
            &extended_columns,
            &conditional.column_ids,
            &SnapshotCommitMetadata::default(),
            Some(initial_commit.snapshot_id),
        )
        .unwrap();

    assert_eq!(committed.table_id, initial.table_id);
    assert_eq!(
        snapshot_changes(&pool, committed.snapshot_id).await,
        Some(format!(
            "altered_table:{},inserted_into_table:{}",
            initial.table_id, initial.table_id,
        )),
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn postgres_sort_ddl_records_snapshot_changes() {
    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("sort_order")
        .await
        .unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();
    let setup = writer
        .begin_write_transaction("public", "events", &cols(), WriteMode::Replace)
        .unwrap();
    writer
        .register_data_file(
            setup.table_id,
            "public",
            "events",
            setup.snapshot_id,
            &DataFileInfo::new("events.parquet", 1_024, 11),
            WriteMode::Replace,
            setup.base_snapshot_id,
            &cols(),
            &setup.column_ids,
        )
        .unwrap();

    let field = SortField::column(0, "name", SortDirection::Desc, NullOrder::NullsFirst);
    let set_snapshot = writer.set_sort_spec(setup.table_id, &[field]).unwrap();

    let row = sqlx::query(
        "SELECT e.expression, e.dialect, e.sort_direction, e.null_order, c.changes_made
         FROM ducklake_sort_info i
         JOIN ducklake_sort_expression e
           ON e.sort_id = i.sort_id AND e.table_id = i.table_id
         JOIN ducklake_snapshot_changes c ON c.snapshot_id = i.begin_snapshot
         WHERE i.table_id = $1 AND i.end_snapshot IS NULL",
    )
    .bind(setup.table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    // A keyword is quoted, as DuckDB writes the column reference.
    assert_eq!(row.try_get::<String, _>("expression").unwrap(), "\"name\"");
    assert_eq!(row.try_get::<String, _>("dialect").unwrap(), "duckdb");
    assert_eq!(row.try_get::<String, _>("sort_direction").unwrap(), "DESC");
    assert_eq!(
        row.try_get::<String, _>("null_order").unwrap(),
        "NULLS_FIRST"
    );
    assert_eq!(
        row.try_get::<String, _>("changes_made").unwrap(),
        format!("altered_table:{}", setup.table_id),
    );

    let reset_snapshot = writer.reset_sort_spec(setup.table_id).unwrap();
    assert!(reset_snapshot > set_snapshot);
    let end_snapshot: i64 =
        sqlx::query("SELECT end_snapshot FROM ducklake_sort_info WHERE table_id = $1")
            .bind(setup.table_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(end_snapshot, reset_snapshot);
}

/// The postgres `set_delete_file` write — fenced, cumulative,
/// ≤1-live-delete-file-per-data-file. Asserts the metadata effects directly (the
/// read-side application via `LazyDeleteFilterExec` is backend-agnostic and covered
/// by the sqlite round-trip in `positional_delete_tests`).
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn set_delete_file_postgres_cumulative_and_fenced() {
    use datafusion_ducklake::DeleteFileInfo;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_delete").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // A committed data file with 4 rows.
    let s1 = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s1.table_id,
        "public",
        "t",
        s1.snapshot_id,
        &DataFileInfo::new("g1.parquet", 1024, 4),
        WriteMode::Replace,
        s1.base_snapshot_id,
        &cols(),
        &s1.column_ids,
    )
    .unwrap();
    let table_id = s1.table_id;
    let data_file_id: i64 = sqlx::query(
        "SELECT data_file_id FROM ducklake_data_file WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(table_id)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();

    // First delete: no prior. Records 2 positions.
    let base1 = current_head(&pool, cat).await;
    let ids1 = w
        .set_delete_file(
            table_id,
            "public",
            "t",
            base1,
            data_file_id,
            None,
            base1,
            &DeleteFileInfo::new("d1.parquet", 100, 2),
        )
        .unwrap();
    assert!(ids1.snapshot_id > base1, "head advances");
    assert_eq!(current_head(&pool, cat).await, ids1.snapshot_id);
    assert_eq!(
        snapshot_changes(&pool, ids1.snapshot_id).await,
        Some(format!("deleted_from_table:{table_id}")),
    );
    let (live_count, live_id, dcount, begin): (i64, i64, i64, i64) = {
        let row = sqlx::query(
            "SELECT COUNT(*), MIN(delete_file_id), MIN(delete_count), MIN(begin_snapshot)
             FROM ducklake_delete_file WHERE data_file_id = $1 AND end_snapshot IS NULL",
        )
        .bind(data_file_id)
        .fetch_one(&pool)
        .await
        .unwrap();
        (
            row.try_get(0).unwrap(),
            row.try_get(1).unwrap(),
            row.try_get(2).unwrap(),
            row.try_get(3).unwrap(),
        )
    };
    assert_eq!(live_count, 1, "one live delete file");
    assert_eq!(dcount, 2);
    assert_eq!(
        begin, ids1.snapshot_id,
        "delete file begins at the new snapshot"
    );

    // A stale CAS (still thinks there's no prior) is rejected.
    let base_stale = current_head(&pool, cat).await;
    let err = w
        .set_delete_file(
            table_id,
            "public",
            "t",
            base_stale,
            data_file_id,
            None,
            base_stale,
            &DeleteFileInfo::new("d_bad.parquet", 100, 1),
        )
        .expect_err("stale expected_prev_delete_file must be rejected");
    assert!(
        matches!(err, DuckLakeError::Conflict(_)),
        "expected Conflict, got {err:?}"
    );

    // Cumulative second delete: supersede the first (prior retired, one live).
    let base2 = current_head(&pool, cat).await;
    let ids2 = w
        .set_delete_file(
            table_id,
            "public",
            "t",
            base2,
            data_file_id,
            Some(live_id),
            base2,
            &DeleteFileInfo::new("d2.parquet", 150, 3),
        )
        .unwrap();
    let live_after: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_delete_file WHERE data_file_id = $1 AND end_snapshot IS NULL",
    )
    .bind(data_file_id)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(live_after, 1, "still exactly one live delete file");
    let prior_end: Option<i64> =
        sqlx::query("SELECT end_snapshot FROM ducklake_delete_file WHERE delete_file_id = $1")
            .bind(live_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(
        prior_end,
        Some(ids2.snapshot_id),
        "prior delete file retired at the new snapshot"
    );
    assert_eq!(
        snapshot_changes(&pool, ids2.snapshot_id).await,
        Some(format!("deleted_from_table:{table_id}")),
    );
}

/// Regression for the transient empty-read bug: a managed-load Replace must
/// never expose a committed state where the head advanced but the table has
/// zero live files. The head advance + prior-generation retirement happen only
/// at the commit point (register_data_file), so a reader interleaved between
/// begin_write_transaction and register_data_file — i.e. during the data upload
/// — still sees the fully-complete OLD generation.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn replace_is_atomic_no_empty_read_window() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_atomic").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // Generation 1: a committed, non-empty table.
    let s1 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    // register_data_file returns the committed snapshot id (assigned AT commit).
    let g1_snap = w
        .register_data_file(
            s1.table_id,
            "public",
            "users",
            s1.snapshot_id,
            &DataFileInfo::new("g1.parquet", 1024, 10),
            WriteMode::Replace,
            s1.base_snapshot_id,
            &cols(),
            &s1.column_ids,
        )
        .unwrap()
        .snapshot_id;
    assert_eq!(current_head(&pool, cat).await, g1_snap);
    assert_eq!(visible_records_at_head(&pool, cat, s1.table_id).await, 10);

    // Begin generation 2 (Replace). The data upload would run here, between
    // setup and the commit. Under the commit-time model begin writes NOTHING, so
    // the head is unchanged and the old file is NOT yet retired.
    let s2 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();

    // A reader interleaved during the upload sees the OLD generation intact:
    // head unchanged, old data fully visible. (Pre-fix the head had already
    // advanced to s2 and the old file was already retired ⇒ count == 0.)
    assert_eq!(
        current_head(&pool, cat).await,
        g1_snap,
        "head must NOT advance before the new data file is registered"
    );
    assert_eq!(
        visible_records_at_head(&pool, cat, s1.table_id).await,
        10,
        "old generation must stay fully visible during the upload window"
    );

    // Commit generation 2: head advances and generation 1 retires atomically.
    let g2_snap = w
        .register_data_file(
            s2.table_id,
            "public",
            "users",
            s2.snapshot_id,
            &DataFileInfo::new("g2.parquet", 2048, 7),
            WriteMode::Replace,
            s2.base_snapshot_id,
            &cols(),
            &s2.column_ids,
        )
        .unwrap()
        .snapshot_id;
    assert_eq!(current_head(&pool, cat).await, g2_snap);
    assert_eq!(
        visible_records_at_head(&pool, cat, s2.table_id).await,
        7,
        "new generation visible, old generation retired"
    );
}

/// Two concurrent same-table Replace writers based on the same generation,
/// committing out of reservation order: the FIRST to commit wins and the second
/// — whose base generation is now stale — aborts with a
/// [`datafusion_ducklake::DuckLakeError::Conflict`] (DuckLake-style optimistic
/// concurrency) instead of silently UNIONing both generations at the head.
///
/// This is the multicatalog-Postgres analog of the SQLite
/// `replace_out_of_order_commit_conflicts` regression. Pre-fix, the upload runs
/// outside the catalog lock and there was no commit-time conflict check, so a
/// later-committing writer registered its file alongside the winner's ⇒ both
/// visible ⇒ doubled rows.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn concurrent_replace_conflicts_no_union() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_conflict").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // Generation 0: a committed, non-empty table.
    let s0 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    let gen0_snap = w
        .register_data_file(
            s0.table_id,
            "public",
            "users",
            s0.snapshot_id,
            &DataFileInfo::new("gen0.parquet", 1024, 5),
            WriteMode::Replace,
            s0.base_snapshot_id,
            &cols(),
            &s0.column_ids,
        )
        .unwrap()
        .snapshot_id;
    let tid = s0.table_id;

    // Two Replace writers open their windows on the SAME base generation; their
    // parquet uploads would run concurrently here.
    let w1 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    let w2 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    assert_eq!(w1.base_snapshot_id, gen0_snap);
    assert_eq!(w2.base_snapshot_id, gen0_snap);

    // Commit in the OPPOSITE order: w2 (reserved later) commits first and wins;
    // w1's base is now stale.
    let w2_snap = w
        .register_data_file(
            w2.table_id,
            "public",
            "users",
            w2.snapshot_id,
            &DataFileInfo::new("gen_w2.parquet", 2048, 7),
            WriteMode::Replace,
            w2.base_snapshot_id,
            &cols(),
            &w2.column_ids,
        )
        .unwrap()
        .snapshot_id;
    let w1_result = w.register_data_file(
        w1.table_id,
        "public",
        "users",
        w1.snapshot_id,
        &DataFileInfo::new("gen_w1.parquet", 4096, 3),
        WriteMode::Replace,
        w1.base_snapshot_id,
        &cols(),
        &w1.column_ids,
    );
    assert!(
        matches!(
            w1_result,
            Err(datafusion_ducklake::DuckLakeError::Conflict(_))
        ),
        "the out-of-order (stale-base) Replace must abort with a conflict, got {w1_result:?}"
    );

    // Exactly w2's generation is live — NOT the union of w1 + w2.
    assert_eq!(current_head(&pool, cat).await, w2_snap);
    assert_eq!(
        visible_records_at_head(&pool, cat, tid).await,
        7,
        "only the winning (w2) generation is visible; no union with w1"
    );
    let live_files: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_data_file WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(tid)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(
        live_files, 1,
        "exactly one live file after the conflict (no union)"
    );
}

/// A fileless SAME-SCHEMA Replace (`publish_snapshot` — no data file, no column
/// change) leaves no per-table footprint, so a concurrent data Replace does not
/// conflict with it: they resolve LAST-WRITER-WINS, with no union and no
/// corruption. This matches the SQLite writer (whose conflict check is likewise
/// data-file/column based). A schema-changing or data-bearing Replace *does*
/// leave a footprint and is conflict-checked — see the other `concurrent_replace`
/// tests. (The narrow fileless-same-schema case being last-writer-wins rather
/// than abort is documented in COMPATIBILITY.md.)
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn fileless_same_schema_replace_vs_data_write_resolves_last_writer_wins() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_fileless").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // Generation 0: an EMPTY table (fileless — no data file), via publish_snapshot.
    let c0 = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    w.publish_snapshot(
        c0.table_id,
        "public",
        "t",
        c0.snapshot_id,
        WriteMode::Replace,
        c0.base_snapshot_id,
        &cols(),
        &c0.column_ids,
    )
    .unwrap();
    let tid = c0.table_id;
    let base_head = current_head(&pool, cat).await;

    // A data writer D opens its window on gen0.
    let d = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    assert_eq!(d.base_snapshot_id, base_head);

    // A concurrent fileless SAME-SCHEMA Replace C commits first (no file, no
    // column change → no per-table footprint), advancing the head.
    let c = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    w.publish_snapshot(
        c.table_id,
        "public",
        "t",
        c.snapshot_id,
        WriteMode::Replace,
        c.base_snapshot_id,
        &cols(),
        &c.column_ids,
    )
    .unwrap();
    assert!(
        current_head(&pool, cat).await > base_head,
        "the fileless replace advanced the head"
    );

    // D commits its data Replace. C left no per-table footprint, so D does NOT
    // conflict — it is the last writer and wins cleanly (no union, no corruption).
    let d_snap = w
        .register_data_file(
            d.table_id,
            "public",
            "t",
            d.snapshot_id,
            &DataFileInfo::new("d.parquet", 1024, 9),
            WriteMode::Replace,
            d.base_snapshot_id,
            &cols(),
            &d.column_ids,
        )
        .unwrap()
        .snapshot_id;
    assert!(d_snap > 0);

    // Exactly D's generation is live: 9 rows, one file (no union with the empty gen).
    assert_eq!(
        visible_records_at_head(&pool, cat, tid).await,
        9,
        "last writer (D) wins cleanly"
    );
    let live_files: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_data_file WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(tid)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(live_files, 1, "exactly D's one file is live (no union)");
}

/// Regression: a same-schema Replace must NOT re-mint column ids — the kept
/// columns keep their stable `column_id` (== parquet field_id), and no new
/// `ducklake_column` rows are written. (Re-minting every Replace was a bug: it
/// corrupted an in-flight Append's field-ids to all-NULL and bloated
/// ducklake_column. Postgres now matches SQLite's surgical, stable-id model.)
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn same_schema_replace_keeps_stable_column_ids() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_stableids").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // Generation 0 with data.
    let g0 = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        g0.table_id,
        "public",
        "t",
        g0.snapshot_id,
        &DataFileInfo::new("g0.parquet", 1024, 5),
        WriteMode::Replace,
        g0.base_snapshot_id,
        &cols(),
        &g0.column_ids,
    )
    .unwrap();
    let tid = g0.table_id;

    // Capture the committed live column ids after gen0.
    let ids_before: Vec<i64> = sqlx::query(
        "SELECT column_id FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL ORDER BY column_order",
    )
    .bind(tid)
    .fetch_all(&pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| r.try_get::<i64, _>(0).unwrap())
    .collect();
    assert_eq!(ids_before.len(), cols().len());

    // A second same-schema Replace.
    let g1 = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    assert_eq!(
        g1.column_ids, ids_before,
        "begin must hand back the SAME column ids for a same-schema write"
    );
    w.register_data_file(
        g1.table_id,
        "public",
        "t",
        g1.snapshot_id,
        &DataFileInfo::new("g1.parquet", 1024, 7),
        WriteMode::Replace,
        g1.base_snapshot_id,
        &cols(),
        &g1.column_ids,
    )
    .unwrap();

    // Live column ids are unchanged, and the TOTAL column-row count did not grow
    // (no re-mint): exactly one row per column, still live, same ids.
    let ids_after: Vec<i64> = sqlx::query(
        "SELECT column_id FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL ORDER BY column_order",
    )
    .bind(tid)
    .fetch_all(&pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| r.try_get::<i64, _>(0).unwrap())
    .collect();
    assert_eq!(
        ids_after, ids_before,
        "same-schema Replace must keep stable column ids"
    );
    let total_col_rows: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_column WHERE table_id = $1")
            .bind(tid)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(
        total_col_rows,
        cols().len() as i64,
        "no new column rows written across same-schema replaces (no re-mint churn)"
    );
}

/// External-review P1: an `Append` whose table did not exist at begin reserves
/// FRESH column ids and bakes them into its parquet field-ids. If another writer
/// creates the table first (with different ids), the append's file would resolve
/// those columns to all-NULL. The field-id-drift check must abort the append with
/// `Conflict` (the caller retries against the committed schema) — two concurrent
/// first-writes must not silently corrupt.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn append_racing_table_creation_aborts_on_field_id_drift() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_drift").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // Writer A opens an Append on a table that does NOT exist yet → it reserves
    // fresh column ids and stages a parquet with those field-ids.
    let a = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Append)
        .unwrap();

    // Writer B creates the table first, with its own (different) column ids.
    let b = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        b.table_id,
        "public",
        "t",
        b.snapshot_id,
        &DataFileInfo::new("b.parquet", 1024, 3),
        WriteMode::Replace,
        b.base_snapshot_id,
        &cols(),
        &b.column_ids,
    )
    .unwrap();
    assert_ne!(
        a.column_ids, b.column_ids,
        "A and B reserved distinct fresh column ids for the new table"
    );

    // A commits its Append on B's now-committed table. Its staged field-ids no
    // longer match the committed columns → must abort rather than NULL-corrupt.
    let a_result = w.register_data_file(
        a.table_id,
        "public",
        "t",
        a.snapshot_id,
        &DataFileInfo::new("a.parquet", 1024, 4),
        WriteMode::Append,
        a.base_snapshot_id,
        &cols(),
        &a.column_ids,
    );
    assert!(
        matches!(
            a_result,
            Err(datafusion_ducklake::DuckLakeError::Conflict(_))
        ),
        "append with stale field-ids must abort with Conflict, got {a_result:?}"
    );
}

/// P1 regression (final-review finding): Postgres allocates the global IDENTITY
/// `snapshot_id` at begin but maps the head only at commit, so a commit to a
/// DIFFERENT table in the same catalog can push a later same-table writer's base
/// past an earlier in-flight writer's (lower) id. A scalar `begin_snapshot > head`
/// check would then miss that earlier writer and silently clobber it. The
/// per-table committed-generation compare-and-swap must still abort the loser.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn concurrent_replace_conflicts_despite_intervening_other_table_commit() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_genmarker").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // T1 with a committed generation.
    let t1 = w
        .begin_write_transaction("public", "t1", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        t1.table_id,
        "public",
        "t1",
        t1.snapshot_id,
        &DataFileInfo::new("t1_g0.parquet", 1024, 5),
        WriteMode::Replace,
        t1.base_snapshot_id,
        &cols(),
        &t1.column_ids,
    )
    .unwrap();
    let tid1 = t1.table_id;

    // W_a opens a Replace window on T1 (base = T1's committed generation).
    let wa = w
        .begin_write_transaction("public", "t1", &cols(), WriteMode::Replace)
        .unwrap();

    // An UNRELATED writer commits a Replace on a DIFFERENT table T2 in the same
    // catalog, advancing the catalog head past W_a's still-dormant snapshot id.
    let wb = w
        .begin_write_transaction("public", "t2", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        wb.table_id,
        "public",
        "t2",
        wb.snapshot_id,
        &DataFileInfo::new("t2.parquet", 1024, 3),
        WriteMode::Replace,
        wb.base_snapshot_id,
        &cols(),
        &wb.column_ids,
    )
    .unwrap();

    // W_c opens a Replace window on T1 AFTER the head jumped (its catalog-head
    // base is now above W_a's id — the exact trap a scalar check falls into).
    let wc = w
        .begin_write_transaction("public", "t1", &cols(), WriteMode::Replace)
        .unwrap();

    // W_a commits its Replace on T1 first and wins.
    w.register_data_file(
        wa.table_id,
        "public",
        "t1",
        wa.snapshot_id,
        &DataFileInfo::new("t1_ga.parquet", 1024, 7),
        WriteMode::Replace,
        wa.base_snapshot_id,
        &cols(),
        &wa.column_ids,
    )
    .unwrap();

    // W_c commits on a stale base: W_a changed T1's generation. It MUST abort,
    // even though W_a's snapshot id is below W_c's catalog-head base.
    let wc_result = w.register_data_file(
        wc.table_id,
        "public",
        "t1",
        wc.snapshot_id,
        &DataFileInfo::new("t1_gc.parquet", 1024, 9),
        WriteMode::Replace,
        wc.base_snapshot_id,
        &cols(),
        &wc.column_ids,
    );
    assert!(
        matches!(
            wc_result,
            Err(datafusion_ducklake::DuckLakeError::Conflict(_))
        ),
        "W_c must abort against W_a's committed Replace despite the intervening T2 commit, got {wc_result:?}"
    );

    // T1 shows W_a's generation (7 rows) — W_c did not clobber it.
    assert_eq!(
        visible_records_at_head(&pool, cat, tid1).await,
        7,
        "W_a's generation wins; W_c did not silently clobber it"
    );
}

/// Contract: a `Replace` conflicts with a concurrent same-table `Append` that
/// committed since the Replace began (matching DuckLake's overwrite-vs-insert
/// semantics). `Append` itself is never conflict-checked (it commutes), but it
/// raises the table's generation marker, so a Replace built on the pre-Append
/// generation aborts rather than clobbering the appended rows.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn replace_conflicts_with_concurrent_committed_append() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_replace_vs_append").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // Generation 0.
    let g0 = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        g0.table_id,
        "public",
        "t",
        g0.snapshot_id,
        &DataFileInfo::new("g0.parquet", 1024, 5),
        WriteMode::Replace,
        g0.base_snapshot_id,
        &cols(),
        &g0.column_ids,
    )
    .unwrap();
    let tid = g0.table_id;

    // A Replace opens its window on gen0.
    let r = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();

    // A concurrent Append on the same table commits first (Append is not
    // conflict-checked) and raises the table's generation marker.
    let a = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Append)
        .unwrap();
    w.register_data_file(
        a.table_id,
        "public",
        "t",
        a.snapshot_id,
        &DataFileInfo::new("appended.parquet", 1024, 4),
        WriteMode::Append,
        a.base_snapshot_id,
        &cols(),
        &a.column_ids,
    )
    .unwrap();

    // The Replace now commits on a base that predates the Append → conflict.
    let r_result = w.register_data_file(
        r.table_id,
        "public",
        "t",
        r.snapshot_id,
        &DataFileInfo::new("replaced.parquet", 1024, 9),
        WriteMode::Replace,
        r.base_snapshot_id,
        &cols(),
        &r.column_ids,
    );
    assert!(
        matches!(
            r_result,
            Err(datafusion_ducklake::DuckLakeError::Conflict(_))
        ),
        "Replace must abort against a concurrently-committed Append, got {r_result:?}"
    );

    // The appended generation survives (gen0 5 rows + appended 4 = 9); the
    // Replace did not clobber it.
    assert_eq!(
        visible_records_at_head(&pool, cat, tid).await,
        9,
        "the committed Append survives; the Replace did not clobber it"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn initialize_multicatalog_schema_is_idempotent() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    // Calling again must not error.
    initialize_multicatalog_schema(&pool).await.unwrap();
    initialize_multicatalog_schema(&pool).await.unwrap();

    // schema_version column exists on ducklake_snapshot.
    let row = sqlx::query(
        "SELECT column_name FROM information_schema.columns
         WHERE table_name = 'ducklake_snapshot' AND column_name = 'schema_version'",
    )
    .fetch_optional(&pool)
    .await
    .unwrap();
    assert!(row.is_some(), "schema_version column should exist");

    // All catalog tables exist.
    for table in [
        "ducklake_catalog",
        "ducklake_catalog_snapshot_map",
        "ducklake_catalog_schema_map",
        "ducklake_schema_versions",
    ] {
        let row =
            sqlx::query("SELECT table_name FROM information_schema.tables WHERE table_name = $1")
                .bind(table)
                .fetch_optional(&pool)
                .await
                .unwrap();
        assert!(row.is_some(), "table {} should exist", table);
    }
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn create_catalog_is_idempotent_by_name() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool);

    let id_a = mgr.create_catalog("pg_prod").await.unwrap();
    let id_b = mgr.create_catalog("pg_prod").await.unwrap();
    assert_eq!(id_a, id_b, "same name should yield same id");

    let id_other = mgr.create_catalog("mysql_prod").await.unwrap();
    assert_ne!(id_a, id_other, "different names get different ids");

    let listed = mgr.list_catalogs().await.unwrap();
    assert_eq!(listed.len(), 2);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn create_catalog_rejects_empty_name() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool);
    assert!(mgr.create_catalog("").await.is_err());
    assert!(mgr.create_catalog("   ").await.is_err());
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn single_catalog_ddl_then_dml_assigns_versions() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let catalog_id = mgr.create_catalog("pg_prod").await.unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();
    writer.set_data_path("/data").unwrap();

    // First commit: DDL (table doesn't exist). publish_snapshot maps the
    // snapshot as the head — the next commit's schema_version is computed over
    // mapped predecessors, so without publishing the bump wouldn't advance. The
    // committed snapshot id is assigned AT the commit, so read it back as the
    // catalog head right after publish (begin's snapshot_id is vestigial now).
    let setup1 = writer
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    writer
        .publish_snapshot(
            setup1.table_id,
            "public",
            "users",
            setup1.snapshot_id,
            WriteMode::Replace,
            setup1.base_snapshot_id,
            &cols(),
            &setup1.column_ids,
        )
        .unwrap();
    let snap1 = current_head(&pool, catalog_id).await;

    // Second commit: same columns -> DML, carry forward schema_version.
    let setup2 = writer
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    writer
        .publish_snapshot(
            setup2.table_id,
            "public",
            "users",
            setup2.snapshot_id,
            WriteMode::Replace,
            setup2.base_snapshot_id,
            &cols(),
            &setup2.column_ids,
        )
        .unwrap();
    let snap2 = current_head(&pool, catalog_id).await;

    let v1: i64 =
        sqlx::query("SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(snap1)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    let v2: i64 =
        sqlx::query("SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(snap2)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(v1, 1, "first DDL ⇒ v1");
    assert_eq!(v2, 1, "DML carries forward ⇒ still v1");

    // ducklake_schema_versions has exactly one row for the DDL commit.
    let count: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_schema_versions WHERE table_id = $1")
            .bind(setup1.table_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(
        count, 1,
        "only the DDL commit records a schema_versions row"
    );

    // Third commit: column added → DDL bump.
    let mut cols_v2 = cols();
    cols_v2.push(ColumnDef::new("age", "int32", true).unwrap());
    let setup3 = writer
        .begin_write_transaction("public", "users", &cols_v2, WriteMode::Replace)
        .unwrap();
    writer
        .publish_snapshot(
            setup3.table_id,
            "public",
            "users",
            setup3.snapshot_id,
            WriteMode::Replace,
            setup3.base_snapshot_id,
            &cols_v2,
            &setup3.column_ids,
        )
        .unwrap();
    let snap3 = current_head(&pool, catalog_id).await;
    let v3: i64 =
        sqlx::query("SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(snap3)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(v3, 2, "column added ⇒ DDL ⇒ v2");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn cross_catalog_isolation_same_schema_name() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());

    let cat_a = mgr.create_catalog("pg_prod").await.unwrap();
    let cat_b = mgr.create_catalog("mysql_prod").await.unwrap();

    let writer_a = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let writer_b = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    writer_a.set_data_path("/data").unwrap();

    let setup_a = writer_a
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    writer_a
        .publish_snapshot(
            setup_a.table_id,
            "public",
            "users",
            setup_a.snapshot_id,
            WriteMode::Replace,
            setup_a.base_snapshot_id,
            &cols(),
            &setup_a.column_ids,
        )
        .unwrap();
    let setup_b = writer_b
        .begin_write_transaction("public", "orders", &cols(), WriteMode::Replace)
        .unwrap();
    writer_b
        .publish_snapshot(
            setup_b.table_id,
            "public",
            "orders",
            setup_b.snapshot_id,
            WriteMode::Replace,
            setup_b.base_snapshot_id,
            &cols(),
            &setup_b.column_ids,
        )
        .unwrap();

    // The committed schema ids are assigned at the commit (begin's setup.schema_id
    // is vestigial for a brand-new schema), so read each catalog's mapped schema
    // id directly. Two "public" rows, one per catalog, with different schema_ids.
    let schema_ids_a: Vec<i64> =
        sqlx::query("SELECT schema_id FROM ducklake_catalog_schema_map WHERE catalog_id = $1")
            .bind(cat_a)
            .fetch_all(&pool)
            .await
            .unwrap()
            .into_iter()
            .map(|r| r.try_get(0).unwrap())
            .collect();
    let schema_ids_b: Vec<i64> =
        sqlx::query("SELECT schema_id FROM ducklake_catalog_schema_map WHERE catalog_id = $1")
            .bind(cat_b)
            .fetch_all(&pool)
            .await
            .unwrap()
            .into_iter()
            .map(|r| r.try_get(0).unwrap())
            .collect();
    // Each catalog maps to exactly one schema, and they are distinct.
    assert_eq!(schema_ids_a.len(), 1);
    assert_eq!(schema_ids_b.len(), 1);
    assert_ne!(schema_ids_a[0], schema_ids_b[0]);

    // Each catalog has exactly one snapshot mapping after one write.
    for cat in [cat_a, cat_b] {
        let n: i64 =
            sqlx::query("SELECT COUNT(*) FROM ducklake_catalog_snapshot_map WHERE catalog_id = $1")
                .bind(cat)
                .fetch_one(&pool)
                .await
                .unwrap()
                .try_get(0)
                .unwrap();
        assert_eq!(n, 1, "catalog {} should have 1 snapshot mapping", cat);
    }
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn schema_version_is_per_catalog_dense_under_interleaving() {
    // Reproduces the spec's working-example scenario:
    //   cat_a: DDL(v1), DML(v1), DDL(v2)
    //   cat_b interleaved: DDL(v1), DML(v1)
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("pg_prod").await.unwrap();
    let cat_b = mgr.create_catalog("mysql_prod").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    wa.set_data_path("/data").unwrap();

    // Each write publishes its snapshot as the head; schema_version is computed
    // over mapped predecessors, so publishing is what lets later DDL bumps see
    // the prior versions (per-catalog dense).
    // Committed snapshot ids are assigned AT each publish, so read each catalog's
    // head right after its own publish (begin's snapshot_id is vestigial now).
    // cat_a DDL (creates users)
    let a1 = wa
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    wa.publish_snapshot(
        a1.table_id,
        "public",
        "users",
        a1.snapshot_id,
        WriteMode::Replace,
        a1.base_snapshot_id,
        &cols(),
        &a1.column_ids,
    )
    .unwrap();
    let a1_snap = current_head(&pool, cat_a).await;
    // cat_a DML (Replace, same schema)
    let a2 = wa
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    wa.publish_snapshot(
        a2.table_id,
        "public",
        "users",
        a2.snapshot_id,
        WriteMode::Replace,
        a2.base_snapshot_id,
        &cols(),
        &a2.column_ids,
    )
    .unwrap();
    let a2_snap = current_head(&pool, cat_a).await;
    // cat_b DDL (creates orders) — happens in between cat_a's DDLs
    let b1 = wb
        .begin_write_transaction("public", "orders", &cols(), WriteMode::Replace)
        .unwrap();
    wb.publish_snapshot(
        b1.table_id,
        "public",
        "orders",
        b1.snapshot_id,
        WriteMode::Replace,
        b1.base_snapshot_id,
        &cols(),
        &b1.column_ids,
    )
    .unwrap();
    let b1_snap = current_head(&pool, cat_b).await;
    // cat_a DDL: adds age column
    let mut cols_v2 = cols();
    cols_v2.push(ColumnDef::new("age", "int32", true).unwrap());
    let a3 = wa
        .begin_write_transaction("public", "users", &cols_v2, WriteMode::Replace)
        .unwrap();
    wa.publish_snapshot(
        a3.table_id,
        "public",
        "users",
        a3.snapshot_id,
        WriteMode::Replace,
        a3.base_snapshot_id,
        &cols_v2,
        &a3.column_ids,
    )
    .unwrap();
    let a3_snap = current_head(&pool, cat_a).await;
    // cat_b DML
    let b2 = wb
        .begin_write_transaction("public", "orders", &cols(), WriteMode::Replace)
        .unwrap();
    wb.publish_snapshot(
        b2.table_id,
        "public",
        "orders",
        b2.snapshot_id,
        WriteMode::Replace,
        b2.base_snapshot_id,
        &cols(),
        &b2.column_ids,
    )
    .unwrap();
    let b2_snap = current_head(&pool, cat_b).await;

    let get_v = |snap_id: i64| {
        let pool = pool.clone();
        async move {
            sqlx::query("SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $1")
                .bind(snap_id)
                .fetch_one(&pool)
                .await
                .unwrap()
                .try_get::<i64, _>(0)
                .unwrap()
        }
    };

    assert_eq!(get_v(a1_snap).await, 1, "cat_a first DDL");
    assert_eq!(get_v(a2_snap).await, 1, "cat_a DML carries v1");
    assert_eq!(get_v(b1_snap).await, 1, "cat_b first DDL");
    assert_eq!(get_v(a3_snap).await, 2, "cat_a column-add DDL");
    assert_eq!(get_v(b2_snap).await, 1, "cat_b DML carries v1");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn no_orphan_mapping_rows() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    // Publish each write: a committed write maps its snapshot. (An uncommitted
    // write deliberately leaves an unmapped snapshot — the head only advances at
    // the commit point — so the "every snapshot is mapped" check below holds
    // only once published.)
    let s1 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    w.publish_snapshot(
        s1.table_id,
        "public",
        "users",
        s1.snapshot_id,
        WriteMode::Replace,
        s1.base_snapshot_id,
        &cols(),
        &s1.column_ids,
    )
    .unwrap();
    let s2 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    w.publish_snapshot(
        s2.table_id,
        "public",
        "users",
        s2.snapshot_id,
        WriteMode::Replace,
        s2.base_snapshot_id,
        &cols(),
        &s2.column_ids,
    )
    .unwrap();

    // Every entry in the maps must point at a real row.
    let orphan_snaps: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_catalog_snapshot_map m
         LEFT JOIN ducklake_snapshot s ON s.snapshot_id = m.snapshot_id
         WHERE s.snapshot_id IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(orphan_snaps, 0);

    let orphan_schemas: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_catalog_schema_map m
         LEFT JOIN ducklake_schema s ON s.schema_id = m.schema_id
         WHERE s.schema_id IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(orphan_schemas, 0);

    // Every snapshot created via a writer must have a mapping.
    let unmapped_snaps: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_snapshot s
         LEFT JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
         WHERE m.catalog_id IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(unmapped_snaps, 0);
}

/// Regression for the "dormant rows" leak: a writer that has only begun (reserved
/// ids, uploaded nothing, NOT committed) must leave NO metadata visible at the
/// catalog head. Under the commit-time model `begin_write_transaction` inserts no
/// snapshot/schema/table/column rows at all, so a concurrent committed write on a
/// DIFFERENT table can advance the head without exposing the in-flight table.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn dormant_rows_invisible_until_publish() {
    use datafusion_ducklake::MulticatalogProvider;
    use datafusion_ducklake::metadata_provider::MetadataProvider;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_dormant").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // Writer A begins on T1 but never registers/publishes (in-flight upload).
    let a = w
        .begin_write_transaction("public", "t1", &cols(), WriteMode::Replace)
        .unwrap();

    // Writer B does a full begin + register on a DIFFERENT table T2, committing
    // and advancing the catalog head.
    let b = w
        .begin_write_transaction("public", "t2", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        b.table_id,
        "public",
        "t2",
        b.snapshot_id,
        &DataFileInfo::new("t2.parquet", 1024, 5),
        WriteMode::Replace,
        b.base_snapshot_id,
        &cols(),
        &b.column_ids,
    )
    .unwrap();

    // At the new head, T1 is NOT visible — A's reserved ids inserted no rows.
    let provider = MulticatalogProvider::with_pool_and_id(pool.clone(), cat)
        .await
        .unwrap();
    let head = provider.get_current_snapshot().unwrap();
    let schema = provider
        .get_schema_by_name("public", head)
        .unwrap()
        .unwrap();
    let names: Vec<String> = provider
        .list_tables(schema.schema_id, head)
        .unwrap()
        .into_iter()
        .map(|t| t.table_name)
        .collect();
    assert_eq!(names, vec!["t2"], "only the committed table T2 is visible");
    assert!(
        provider
            .get_table_by_name(schema.schema_id, "t1", head)
            .unwrap()
            .is_none(),
        "in-flight table T1 must be invisible at the head"
    );

    // Dropping A (it never commits) must leave no orphan visible. The reserved
    // table id (a.table_id) inserted no row, so there is nothing to clean up.
    drop(a);
    let live_t1: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_table WHERE schema_id = $1 AND table_name = 't1'",
    )
    .bind(schema.schema_id)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(live_t1, 0, "abandoned begin left no table row");
    let head_after = provider.get_current_snapshot().unwrap();
    assert_eq!(head_after, head, "abandoning A did not advance the head");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_data_file_records_against_table() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let setup = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();

    let file = DataFileInfo::new("abc.parquet", 4096, 100).with_footer_size(256);
    let file_id = w
        .register_data_file(
            setup.table_id,
            "public",
            "users",
            setup.snapshot_id,
            &file,
            WriteMode::Replace,
            setup.base_snapshot_id,
            &cols(),
            &setup.column_ids,
        )
        .unwrap()
        .snapshot_id;
    assert!(file_id > 0);

    let row = sqlx::query(
        "SELECT path, file_size_bytes, record_count, begin_snapshot
         FROM ducklake_data_file WHERE begin_snapshot = $1",
    )
    .bind(file_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    let path: String = row.try_get(0).unwrap();
    let size: i64 = row.try_get(1).unwrap();
    let count: i64 = row.try_get(2).unwrap();
    let begin: i64 = row.try_get(3).unwrap();
    assert_eq!(path, "abc.parquet");
    assert_eq!(size, 4096);
    assert_eq!(count, 100);
    assert_eq!(begin, file_id);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_catalog_returns_false_for_unknown_name() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool);
    let dropped = mgr.drop_catalog("does_not_exist").await.unwrap();
    assert!(!dropped, "dropping unknown catalog should report false");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_catalog_rejects_empty_name() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool);
    assert!(mgr.drop_catalog("").await.is_err());
    assert!(mgr.drop_catalog("   ").await.is_err());
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_catalog_removes_empty_catalog() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let _ = mgr.create_catalog("pg_prod").await.unwrap();

    let dropped = mgr.drop_catalog("pg_prod").await.unwrap();
    assert!(dropped, "first drop should report true");

    // No catalog row left.
    assert!(mgr.find_catalog_id("pg_prod").await.unwrap().is_none());

    // Second drop is a no-op.
    let again = mgr.drop_catalog("pg_prod").await.unwrap();
    assert!(!again, "second drop should report false");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_catalog_removes_populated_catalog() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // Two tables across one schema, with a data file each + a DDL bump
    // to populate ducklake_schema_versions.
    let s1 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s1.table_id,
        "public",
        "users",
        s1.snapshot_id,
        &DataFileInfo::new("u.parquet", 1024, 10),
        WriteMode::Replace,
        s1.base_snapshot_id,
        &cols(),
        &s1.column_ids,
    )
    .unwrap();

    let mut cols_v2 = cols();
    cols_v2.push(ColumnDef::new("age", "int32", true).unwrap());
    let s_ddl = w
        .begin_write_transaction("public", "users", &cols_v2, WriteMode::Replace)
        .unwrap();
    w.publish_snapshot(
        s_ddl.table_id,
        "public",
        "users",
        s_ddl.snapshot_id,
        WriteMode::Replace,
        s_ddl.base_snapshot_id,
        &cols_v2,
        &s_ddl.column_ids,
    )
    .unwrap();

    let s_orders = w
        .begin_write_transaction("public", "orders", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s_orders.table_id,
        "public",
        "orders",
        s_orders.snapshot_id,
        &DataFileInfo::new("o.parquet", 2048, 20),
        WriteMode::Replace,
        s_orders.base_snapshot_id,
        &cols(),
        &s_orders.column_ids,
    )
    .unwrap();

    // Drop and verify every catalog-scoped table has no rows for this
    // catalog. Iterate so a future column addition can't quietly skip a
    // table.
    let dropped = mgr.drop_catalog("pg_prod").await.unwrap();
    assert!(dropped);

    // Catalog and mapping rows.
    for query in [
        "SELECT COUNT(*) FROM ducklake_catalog",
        "SELECT COUNT(*) FROM ducklake_catalog_schema_map",
        "SELECT COUNT(*) FROM ducklake_catalog_snapshot_map",
    ] {
        let n: i64 = sqlx::query(query)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
        assert_eq!(n, 0, "{} should be empty after drop", query);
    }

    // Entities owned by the catalog. With only one catalog, "owned by
    // this catalog" is the same as "any row at all" — global zero is
    // the right post-condition.
    for table in [
        "ducklake_schema",
        "ducklake_table",
        "ducklake_column",
        "ducklake_snapshot",
        "ducklake_data_file",
        "ducklake_delete_file",
        "ducklake_schema_versions",
    ] {
        let n: i64 = sqlx::query(AssertSqlSafe(format!("SELECT COUNT(*) FROM {}", table)))
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
        assert_eq!(n, 0, "{} should be empty after drop", table);
    }
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_catalog_isolates_other_catalogs() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("pg_prod").await.unwrap();
    let cat_b = mgr.create_catalog("mysql_prod").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    wa.set_data_path("/data").unwrap();

    // Populate both catalogs.
    let sa = wa
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        sa.table_id,
        "public",
        "users",
        sa.snapshot_id,
        &DataFileInfo::new("a.parquet", 1024, 10),
        WriteMode::Replace,
        sa.base_snapshot_id,
        &cols(),
        &sa.column_ids,
    )
    .unwrap();

    let sb = wb
        .begin_write_transaction("public", "orders", &cols(), WriteMode::Replace)
        .unwrap();
    wb.register_data_file(
        sb.table_id,
        "public",
        "orders",
        sb.snapshot_id,
        &DataFileInfo::new("b.parquet", 2048, 20),
        WriteMode::Replace,
        sb.base_snapshot_id,
        &cols(),
        &sb.column_ids,
    )
    .unwrap();

    // Drop catalog A. Catalog B's entities must survive.
    let dropped = mgr.drop_catalog("pg_prod").await.unwrap();
    assert!(dropped);

    // Mapping rows: A gone, B intact.
    for (cat_id, expected, label) in
        [(cat_a, 0i64, "cat_a schema_map gone"), (cat_b, 1i64, "cat_b schema_map intact")]
    {
        let n: i64 =
            sqlx::query("SELECT COUNT(*) FROM ducklake_catalog_schema_map WHERE catalog_id = $1")
                .bind(cat_id)
                .fetch_one(&pool)
                .await
                .unwrap()
                .try_get(0)
                .unwrap();
        assert_eq!(n, expected, "{}", label);
    }

    // Catalog B's entities reachable through its mapping rows must still exist.
    let b_schema_count: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_schema s
         JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
         WHERE m.catalog_id = $1",
    )
    .bind(cat_b)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(b_schema_count, 1, "cat_b schema should survive");

    let b_table_count: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_table t
         JOIN ducklake_catalog_schema_map m ON m.schema_id = t.schema_id
         WHERE m.catalog_id = $1",
    )
    .bind(cat_b)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(b_table_count, 1, "cat_b table should survive");

    let b_file_count: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_data_file f
         JOIN ducklake_table t ON t.table_id = f.table_id
         JOIN ducklake_catalog_schema_map m ON m.schema_id = t.schema_id
         WHERE m.catalog_id = $1",
    )
    .bind(cat_b)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(b_file_count, 1, "cat_b data_file should survive");

    // And the catalog row.
    assert!(mgr.find_catalog_id("pg_prod").await.unwrap().is_none());
    assert_eq!(
        mgr.find_catalog_id("mysql_prod").await.unwrap(),
        Some(cat_b)
    );
}

// -- drop_table_in_catalog --------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_table_in_catalog_rejects_empty_names() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool);
    assert!(
        mgr.drop_table_in_catalog("", "public", "users")
            .await
            .is_err()
    );
    assert!(
        mgr.drop_table_in_catalog("   ", "public", "users")
            .await
            .is_err()
    );
    assert!(
        mgr.drop_table_in_catalog("pg_prod", "", "users")
            .await
            .is_err()
    );
    assert!(
        mgr.drop_table_in_catalog("pg_prod", "   ", "users")
            .await
            .is_err()
    );
    assert!(
        mgr.drop_table_in_catalog("pg_prod", "public", "")
            .await
            .is_err()
    );
    assert!(
        mgr.drop_table_in_catalog("pg_prod", "public", "   ")
            .await
            .is_err()
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_table_in_catalog_returns_false_for_unknown_catalog() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool);
    let dropped = mgr
        .drop_table_in_catalog("does_not_exist", "public", "users")
        .await
        .unwrap();
    assert!(
        !dropped,
        "dropping a table in an unknown catalog should report false"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_table_in_catalog_returns_false_for_unknown_table() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool);
    let _ = mgr.create_catalog("pg_prod").await.unwrap();

    let dropped = mgr
        .drop_table_in_catalog("pg_prod", "public", "ghost")
        .await
        .unwrap();
    assert!(!dropped, "unknown table should report false");

    // Schema-only mismatch is also "not found".
    let dropped = mgr
        .drop_table_in_catalog("pg_prod", "ghost_schema", "users")
        .await
        .unwrap();
    assert!(!dropped, "unknown schema should report false");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_table_in_catalog_tombstones_table_and_children() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let s = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s.table_id,
        "public",
        "users",
        s.snapshot_id,
        &DataFileInfo::new("u.parquet", 1024, 10),
        WriteMode::Replace,
        s.base_snapshot_id,
        &cols(),
        &s.column_ids,
    )
    .unwrap();

    let snap_pre_drop: i64 = sqlx::query("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();

    let dropped = mgr
        .drop_table_in_catalog("pg_prod", "public", "users")
        .await
        .unwrap();
    assert!(dropped, "live table should be dropped");

    // A new snapshot was allocated for the drop.
    let snap_after_drop: i64 = sqlx::query("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
    assert_eq!(
        snap_after_drop,
        snap_pre_drop + 1,
        "drop should allocate exactly one new snapshot"
    );

    // Drop snapshot is registered under this catalog.
    let in_map: bool = sqlx::query(
        "SELECT EXISTS(
            SELECT 1 FROM ducklake_catalog_snapshot_map
            WHERE catalog_id = $1 AND snapshot_id = $2
         )",
    )
    .bind(cat)
    .bind(snap_after_drop)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert!(in_map, "drop snapshot should be in catalog_snapshot_map");

    // ducklake_table row carries end_snapshot = drop snapshot.
    let end_snap: Option<i64> =
        sqlx::query("SELECT end_snapshot FROM ducklake_table WHERE table_id = $1")
            .bind(s.table_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(end_snap, Some(snap_after_drop));

    // All currently-live child rows for this table now carry the drop snapshot.
    for child_table in ["ducklake_column", "ducklake_data_file"] {
        let live: i64 = sqlx::query(AssertSqlSafe(format!(
            "SELECT COUNT(*) FROM {} WHERE table_id = $1 AND end_snapshot IS NULL",
            child_table
        )))
        .bind(s.table_id)
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
        assert_eq!(live, 0, "no live rows left in {} after drop", child_table);

        let tombstoned: i64 = sqlx::query(AssertSqlSafe(format!(
            "SELECT COUNT(*) FROM {} WHERE table_id = $1 AND end_snapshot = $2",
            child_table
        )))
        .bind(s.table_id)
        .bind(snap_after_drop)
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
        assert!(
            tombstoned > 0,
            "{} should have rows tombstoned at the drop snapshot",
            child_table
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_table_in_catalog_hides_table_from_read_path_and_preserves_time_travel() {
    use datafusion_ducklake::MulticatalogProvider;
    use datafusion_ducklake::metadata_provider::MetadataProvider;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let s = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s.table_id,
        "public",
        "users",
        s.snapshot_id,
        &DataFileInfo::new("u.parquet", 1024, 10),
        WriteMode::Replace,
        s.base_snapshot_id,
        &cols(),
        &s.column_ids,
    )
    .unwrap();

    // Snapshot of the table-creation commit; we'll time-travel to it post-drop.
    let provider = MulticatalogProvider::with_pool(pool.clone(), "pg_prod")
        .await
        .unwrap();
    let snap_pre_drop = provider.get_current_snapshot().unwrap();

    let dropped = mgr
        .drop_table_in_catalog("pg_prod", "public", "users")
        .await
        .unwrap();
    assert!(dropped);

    let snap_post_drop = provider.get_current_snapshot().unwrap();
    assert!(
        snap_post_drop > snap_pre_drop,
        "current snapshot should advance past the drop"
    );

    // At the current snapshot the table is gone — schema lookup still
    // resolves (schemas are dropped explicitly), but the table is not visible.
    let schema_post = provider
        .get_schema_by_name("public", snap_post_drop)
        .unwrap()
        .unwrap();
    assert!(
        provider
            .get_table_by_name(schema_post.schema_id, "users", snap_post_drop)
            .unwrap()
            .is_none(),
        "dropped table should not be visible at the drop snapshot"
    );
    assert!(
        !provider
            .table_exists(schema_post.schema_id, "users", snap_post_drop)
            .unwrap(),
        "table_exists should report false post-drop"
    );

    // Time travel: at the pre-drop snapshot the table is still resolvable.
    let schema_pre = provider
        .get_schema_by_name("public", snap_pre_drop)
        .unwrap()
        .unwrap();
    let pre_drop_table = provider
        .get_table_by_name(schema_pre.schema_id, "users", snap_pre_drop)
        .unwrap();
    assert!(
        pre_drop_table.is_some(),
        "pre-drop snapshot should still see the table (time travel)"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_table_in_catalog_is_idempotent_on_second_call() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let s = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s.table_id,
        "public",
        "users",
        s.snapshot_id,
        &DataFileInfo::new("u.parquet", 1024, 10),
        WriteMode::Replace,
        s.base_snapshot_id,
        &cols(),
        &s.column_ids,
    )
    .unwrap();

    let first = mgr
        .drop_table_in_catalog("pg_prod", "public", "users")
        .await
        .unwrap();
    assert!(first, "first drop tombstones the table");

    let snap_after_first: i64 = sqlx::query("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();

    let second = mgr
        .drop_table_in_catalog("pg_prod", "public", "users")
        .await
        .unwrap();
    assert!(!second, "second drop should be a no-op");

    // No additional snapshot allocated on the no-op.
    let snap_after_second: i64 = sqlx::query("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
    assert_eq!(
        snap_after_first, snap_after_second,
        "idempotent no-op must not allocate a new snapshot"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_table_in_catalog_does_not_touch_siblings() {
    use datafusion_ducklake::MulticatalogProvider;
    use datafusion_ducklake::metadata_provider::MetadataProvider;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // Two tables in the same schema.
    let s_users = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s_users.table_id,
        "public",
        "users",
        s_users.snapshot_id,
        &DataFileInfo::new("u.parquet", 1024, 10),
        WriteMode::Replace,
        s_users.base_snapshot_id,
        &cols(),
        &s_users.column_ids,
    )
    .unwrap();

    let s_orders = w
        .begin_write_transaction("public", "orders", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s_orders.table_id,
        "public",
        "orders",
        s_orders.snapshot_id,
        &DataFileInfo::new("o.parquet", 2048, 20),
        WriteMode::Replace,
        s_orders.base_snapshot_id,
        &cols(),
        &s_orders.column_ids,
    )
    .unwrap();

    // Same-named table in a different schema; must also survive.
    let s_other_users = w
        .begin_write_transaction("analytics", "users", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s_other_users.table_id,
        "analytics",
        "users",
        s_other_users.snapshot_id,
        &DataFileInfo::new("au.parquet", 512, 5),
        WriteMode::Replace,
        s_other_users.base_snapshot_id,
        &cols(),
        &s_other_users.column_ids,
    )
    .unwrap();

    let dropped = mgr
        .drop_table_in_catalog("pg_prod", "public", "users")
        .await
        .unwrap();
    assert!(dropped);

    // The other table in the same schema must still be live.
    let orders_end_snap: Option<i64> =
        sqlx::query("SELECT end_snapshot FROM ducklake_table WHERE table_id = $1")
            .bind(s_orders.table_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert!(
        orders_end_snap.is_none(),
        "sibling table in the same schema must not be tombstoned"
    );

    // Same-named table in a different schema must still be live.
    let other_end_snap: Option<i64> =
        sqlx::query("SELECT end_snapshot FROM ducklake_table WHERE table_id = $1")
            .bind(s_other_users.table_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert!(
        other_end_snap.is_none(),
        "same-named table in a different schema must not be tombstoned"
    );

    // And readability via the provider matches.
    let provider = MulticatalogProvider::with_pool(pool.clone(), "pg_prod")
        .await
        .unwrap();
    let snap = provider.get_current_snapshot().unwrap();

    let public_schema = provider
        .get_schema_by_name("public", snap)
        .unwrap()
        .unwrap();
    assert!(
        provider
            .get_table_by_name(public_schema.schema_id, "orders", snap)
            .unwrap()
            .is_some(),
        "public.orders should still be readable"
    );
    assert!(
        provider
            .get_table_by_name(public_schema.schema_id, "users", snap)
            .unwrap()
            .is_none(),
        "public.users should be hidden after drop"
    );

    let analytics_schema = provider
        .get_schema_by_name("analytics", snap)
        .unwrap()
        .unwrap();
    assert!(
        provider
            .get_table_by_name(analytics_schema.schema_id, "users", snap)
            .unwrap()
            .is_some(),
        "analytics.users should still be readable"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_table_in_catalog_allows_recreate_with_fresh_identity() {
    use datafusion_ducklake::MulticatalogProvider;
    use datafusion_ducklake::metadata_provider::MetadataProvider;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let s1 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s1.table_id,
        "public",
        "users",
        s1.snapshot_id,
        &DataFileInfo::new("v1.parquet", 1024, 10),
        WriteMode::Replace,
        s1.base_snapshot_id,
        &cols(),
        &s1.column_ids,
    )
    .unwrap();

    let dropped = mgr
        .drop_table_in_catalog("pg_prod", "public", "users")
        .await
        .unwrap();
    assert!(dropped);

    // Re-create the same `(schema, table)` after the drop. The writer
    // should pick a fresh `table_id` (the tombstoned row is filtered
    // out by `end_snapshot IS NULL` in the lookup) and the new table
    // must be independently queryable with its own data.
    let s2 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    assert_ne!(
        s2.table_id, s1.table_id,
        "recreated table must get a fresh table_id"
    );
    w.register_data_file(
        s2.table_id,
        "public",
        "users",
        s2.snapshot_id,
        &DataFileInfo::new("v2.parquet", 2048, 20),
        WriteMode::Replace,
        s2.base_snapshot_id,
        &cols(),
        &s2.column_ids,
    )
    .unwrap();

    let provider = MulticatalogProvider::with_pool(pool.clone(), "pg_prod")
        .await
        .unwrap();
    let snap = provider.get_current_snapshot().unwrap();
    let schema = provider
        .get_schema_by_name("public", snap)
        .unwrap()
        .unwrap();
    let table = provider
        .get_table_by_name(schema.schema_id, "users", snap)
        .unwrap()
        .unwrap();
    assert_eq!(
        table.table_id, s2.table_id,
        "current snapshot must resolve to the recreated table_id"
    );

    // The recreated table's data file is visible at the current snapshot;
    // the dropped table's data file is not (filtered by end_snapshot).
    let visible_files = provider
        .get_table_files_for_select(table.table_id, snap)
        .unwrap();
    assert_eq!(visible_files.len(), 1);
    assert!(visible_files[0].file.path.ends_with("v2.parquet"));
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_table_in_catalog_bumps_schema_version_as_ddl() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // First DDL ⇒ schema_version 1.
    let s = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    let create_snap = w
        .register_data_file(
            s.table_id,
            "public",
            "users",
            s.snapshot_id,
            &DataFileInfo::new("u.parquet", 1024, 10),
            WriteMode::Replace,
            s.base_snapshot_id,
            &cols(),
            &s.column_ids,
        )
        .unwrap()
        .snapshot_id;

    let v_create: i64 =
        sqlx::query("SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(create_snap)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(v_create, 1);

    // Drop ⇒ DDL bump ⇒ schema_version 2 (per-catalog dense).
    let dropped = mgr
        .drop_table_in_catalog("pg_prod", "public", "users")
        .await
        .unwrap();
    assert!(dropped);

    let drop_snap: i64 = sqlx::query("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
    let v_drop: i64 =
        sqlx::query("SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(drop_snap)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(
        v_drop, 2,
        "drop snapshot must bump schema_version (DDL change)"
    );
    let drop_change: String = sqlx::query_scalar(
        "SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = $1",
    )
    .bind(drop_snap)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(drop_change, format!("dropped_table:{}", s.table_id));
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_table_in_catalog_isolates_other_catalogs() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());

    let cat_a = mgr.create_catalog("pg_prod").await.unwrap();
    let cat_b = mgr.create_catalog("mysql_prod").await.unwrap();

    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    wa.set_data_path("/data").unwrap();

    // Same `(schema, table)` identity in both catalogs.
    let sa = wa
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        sa.table_id,
        "public",
        "users",
        sa.snapshot_id,
        &DataFileInfo::new("a.parquet", 1024, 10),
        WriteMode::Replace,
        sa.base_snapshot_id,
        &cols(),
        &sa.column_ids,
    )
    .unwrap();

    let sb = wb
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    wb.register_data_file(
        sb.table_id,
        "public",
        "users",
        sb.snapshot_id,
        &DataFileInfo::new("b.parquet", 2048, 20),
        WriteMode::Replace,
        sb.base_snapshot_id,
        &cols(),
        &sb.column_ids,
    )
    .unwrap();

    // Drop only in catalog A.
    let dropped = mgr
        .drop_table_in_catalog("pg_prod", "public", "users")
        .await
        .unwrap();
    assert!(dropped);

    // Catalog A's table_id is tombstoned, catalog B's is not.
    let a_end_snap: Option<i64> =
        sqlx::query("SELECT end_snapshot FROM ducklake_table WHERE table_id = $1")
            .bind(sa.table_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert!(a_end_snap.is_some(), "catalog A's table must be tombstoned");

    let b_end_snap: Option<i64> =
        sqlx::query("SELECT end_snapshot FROM ducklake_table WHERE table_id = $1")
            .bind(sb.table_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert!(
        b_end_snap.is_none(),
        "catalog B's same-named table must NOT be tombstoned"
    );

    // The drop snapshot is registered only under catalog A.
    let drop_snap = a_end_snap.unwrap();
    let owners: Vec<i64> =
        sqlx::query("SELECT catalog_id FROM ducklake_catalog_snapshot_map WHERE snapshot_id = $1")
            .bind(drop_snap)
            .fetch_all(&pool)
            .await
            .unwrap()
            .into_iter()
            .map(|r| r.try_get::<i64, _>(0).unwrap())
            .collect();
    assert_eq!(
        owners,
        vec![cat_a],
        "drop snapshot must be registered only under the dropping catalog"
    );
}

// ---------------------------------------------------------------------------
// Row lineage / row_id_start coverage for the postgres writer. The read path
// (RowLineageExec) errors on data files whose row_id_start is NULL and have
// no embedded `_ducklake_internal_row_id` column, so the writer must populate
// the column on every file it produces. These tests pin that contract.
// ---------------------------------------------------------------------------

async fn read_row_id_start(pool: &PgPool, path: &str) -> Option<i64> {
    sqlx::query("SELECT row_id_start FROM ducklake_data_file WHERE path = $1")
        .bind(path)
        .fetch_one(pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap()
}

async fn read_table_stats(pool: &PgPool, table_id: i64) -> (i64, i64, i64) {
    let row = sqlx::query(
        "SELECT record_count, next_row_id, file_size_bytes
         FROM ducklake_table_stats WHERE table_id = $1",
    )
    .bind(table_id)
    .fetch_one(pool)
    .await
    .unwrap();
    (
        row.try_get(0).unwrap(),
        row.try_get(1).unwrap(),
        row.try_get(2).unwrap(),
    )
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_data_file_assigns_non_overlapping_row_id_start() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_rowid").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let setup = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();

    // Three files of 100, 50, 200 rows -> row_id_start = 0, 100, 150;
    // next_row_id = 350 after all three.
    w.register_data_file(
        setup.table_id,
        "public",
        "users",
        setup.snapshot_id,
        &DataFileInfo::new("f1.parquet", 4096, 100),
        WriteMode::Replace,
        setup.base_snapshot_id,
        &cols(),
        &setup.column_ids,
    )
    .unwrap();
    w.register_data_file(
        setup.table_id,
        "public",
        "users",
        setup.snapshot_id,
        &DataFileInfo::new("f2.parquet", 2048, 50),
        WriteMode::Append,
        setup.base_snapshot_id,
        &cols(),
        &setup.column_ids,
    )
    .unwrap();
    w.register_data_file(
        setup.table_id,
        "public",
        "users",
        setup.snapshot_id,
        &DataFileInfo::new("f3.parquet", 8192, 200),
        WriteMode::Append,
        setup.base_snapshot_id,
        &cols(),
        &setup.column_ids,
    )
    .unwrap();

    assert_eq!(read_row_id_start(&pool, "f1.parquet").await, Some(0));
    assert_eq!(read_row_id_start(&pool, "f2.parquet").await, Some(100));
    assert_eq!(read_row_id_start(&pool, "f3.parquet").await, Some(150));

    let (records, next, bytes) = read_table_stats(&pool, setup.table_id).await;
    assert_eq!(records, 350);
    assert_eq!(next, 350);
    assert_eq!(bytes, 4096 + 2048 + 8192);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn replace_preserves_next_row_id_monotonic() {
    // rowids must never be reused, even across WriteMode::Replace cycles.
    // The Replace commit (register_data_file / publish_snapshot) end-snapshots
    // the prior generation's files and clears record_count / file_size_bytes,
    // but next_row_id stays put — so the first file of the new generation
    // continues where the old generation left off.
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_replace").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let s1 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();

    w.register_data_file(
        s1.table_id,
        "public",
        "users",
        s1.snapshot_id,
        &DataFileInfo::new("g1.parquet", 1024, 5),
        WriteMode::Replace,
        s1.base_snapshot_id,
        &cols(),
        &s1.column_ids,
    )
    .unwrap();
    let (rc1, next1, _) = read_table_stats(&pool, s1.table_id).await;
    assert_eq!(rc1, 5);
    assert_eq!(next1, 5);

    // Second Replace: publish_snapshot retires the first generation's files,
    // lowering ducklake_table_stats as official's dropped files do, and
    // preserving next_row_id.
    let s2 = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();
    let published = w
        .publish_snapshot(
            s2.table_id,
            "public",
            "users",
            s2.snapshot_id,
            WriteMode::Replace,
            s2.base_snapshot_id,
            &cols(),
            &s2.column_ids,
        )
        .unwrap();
    let (rc2, next2, bytes2) = read_table_stats(&pool, s2.table_id).await;
    assert_eq!(
        rc2, 0,
        "the retired files' rows leave record_count on Replace"
    );
    assert_eq!(next2, 5, "next_row_id must NOT reset on Replace");
    assert_eq!(bytes2, 0, "a table without rows has no size");

    // The first file of the new generation picks up at 5. The generation was
    // already published above, so this registration is additive (Append), on
    // top of the published Replace.
    w.register_data_file(
        s2.table_id,
        "public",
        "users",
        s2.snapshot_id,
        &DataFileInfo::new("g2.parquet", 2048, 2),
        WriteMode::Append,
        published.snapshot_id,
        &cols(),
        &s2.column_ids,
    )
    .unwrap();
    assert_eq!(
        read_row_id_start(&pool, "g2.parquet").await,
        Some(5),
        "post-replace files must start at the preserved counter, not 0",
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_data_file_self_initialises_stats_for_legacy_tables() {
    // Defensive path: a table that existed before this writer maintained
    // ducklake_table_stats. The first register_data_file must self-initialise
    // the stats row at 0 rather than fail with "no row".
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_legacy").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let setup = w
        .begin_write_transaction("public", "users", &cols(), WriteMode::Replace)
        .unwrap();

    w.register_data_file(
        setup.table_id,
        "public",
        "users",
        setup.snapshot_id,
        &DataFileInfo::new("a.parquet", 50, 4),
        WriteMode::Replace,
        setup.base_snapshot_id,
        &cols(),
        &setup.column_ids,
    )
    .unwrap();
    assert_eq!(read_row_id_start(&pool, "a.parquet").await, Some(0));
    let (records, next, _) = read_table_stats(&pool, setup.table_id).await;
    assert_eq!(records, 4);
    assert_eq!(next, 4);
}

// ---------------------------------------------------------------------------
// expire_snapshots_in_catalog / cleanup_old_files_in_catalog
// ---------------------------------------------------------------------------

/// Write three Replace generations of one table for `writer`, returning the table id and
/// the three snapshot ids. The first two data files end up superseded (end-snapshotted).
fn three_generations(
    writer: &PostgresMetadataWriter,
    schema: &str,
    table: &str,
) -> (i64, i64, i64, i64) {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    // register_data_file returns the committed snapshot id (assigned at commit).
    let s1 = writer
        .begin_write_transaction(schema, table, &cols(), WriteMode::Replace)
        .unwrap();
    let snap1 = writer
        .register_data_file(
            s1.table_id,
            schema,
            table,
            s1.snapshot_id,
            &DataFileInfo::new("f1.parquet", 100, 5),
            WriteMode::Replace,
            s1.base_snapshot_id,
            &cols(),
            &s1.column_ids,
        )
        .unwrap()
        .snapshot_id;
    let s2 = writer
        .begin_write_transaction(schema, table, &cols(), WriteMode::Replace)
        .unwrap();
    let snap2 = writer
        .register_data_file(
            s2.table_id,
            schema,
            table,
            s2.snapshot_id,
            &DataFileInfo::new("f2.parquet", 100, 5),
            WriteMode::Replace,
            s2.base_snapshot_id,
            &cols(),
            &s2.column_ids,
        )
        .unwrap()
        .snapshot_id;
    let s3 = writer
        .begin_write_transaction(schema, table, &cols(), WriteMode::Replace)
        .unwrap();
    let snap3 = writer
        .register_data_file(
            s3.table_id,
            schema,
            table,
            s3.snapshot_id,
            &DataFileInfo::new("f3.parquet", 100, 5),
            WriteMode::Replace,
            s3.base_snapshot_id,
            &cols(),
            &s3.column_ids,
        )
        .unwrap()
        .snapshot_id;
    (s1.table_id, snap1, snap2, snap3)
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn expire_in_catalog_empty_for_most_recent_and_unknown() {
    use datafusion_ducklake::maintenance::ExpireCriteria;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let s = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s.table_id,
        "public",
        "t",
        s.snapshot_id,
        &DataFileInfo::new("f1.parquet", 100, 5),
        WriteMode::Replace,
        s.base_snapshot_id,
        &cols(),
        &s.column_ids,
    )
    .unwrap();

    // The only snapshot is the most recent — never expirable.
    let expired = mgr
        .expire_snapshots_in_catalog("pg_prod", ExpireCriteria::Versions(vec![s.snapshot_id]))
        .await
        .unwrap();
    assert!(expired.is_empty());

    // Unknown catalog is a no-op.
    let none = mgr
        .expire_snapshots_in_catalog("ghost", ExpireCriteria::Versions(vec![1]))
        .await
        .unwrap();
    assert!(none.is_empty());
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "pre-cat_{id} fixture layout + orphan-cleanup id collision; fixed with the maintenance rework"]
async fn expire_in_catalog_by_version_schedules_orphaned_file() {
    use datafusion_ducklake::maintenance::ExpireCriteria;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let (_tid, s1, _s2, _s3) = three_generations(&w, "public", "t");

    let expired = mgr
        .expire_snapshots_in_catalog("pg_prod", ExpireCriteria::Versions(vec![s1]))
        .await
        .unwrap();
    assert_eq!(expired.len(), 1);
    assert_eq!(expired[0].snapshot_id, s1);

    // Snapshot row and its catalog map row are both gone.
    let snap_rows: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(s1)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(snap_rows, 0);
    let map_rows: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_catalog_snapshot_map WHERE snapshot_id = $1")
            .bind(s1)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(map_rows, 0, "no orphan snapshot-map row");

    // f1 was scheduled, tagged with this catalog and the data_path-relative path.
    let scheduled: Vec<(i64, String, bool)> = sqlx::query(
        "SELECT catalog_id, path, path_is_relative FROM ducklake_files_scheduled_for_deletion",
    )
    .fetch_all(&pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| {
        (
            r.try_get::<i64, _>(0).unwrap(),
            r.try_get::<String, _>(1).unwrap(),
            r.try_get::<bool, _>(2).unwrap(),
        )
    })
    .collect();
    assert_eq!(scheduled.len(), 1);
    assert_eq!(scheduled[0].0, cat);
    assert_eq!(scheduled[0].1, "public/t/f1.parquet");
    assert!(scheduled[0].2);

    // f1's catalog row is gone; f2/f3 remain.
    let live_files: i64 = sqlx::query("SELECT COUNT(*) FROM ducklake_data_file")
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
    assert_eq!(live_files, 2);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn expire_in_catalog_full_after_drop_removes_table_metadata() {
    use datafusion_ducklake::maintenance::ExpireCriteria;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let s = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    let create_snap = w
        .register_data_file(
            s.table_id,
            "public",
            "t",
            s.snapshot_id,
            &DataFileInfo::new("f1.parquet", 100, 5),
            WriteMode::Replace,
            s.base_snapshot_id,
            &cols(),
            &s.column_ids,
        )
        .unwrap()
        .snapshot_id;

    // Drop allocates a second snapshot; expire the first (the drop snapshot is kept).
    assert!(
        mgr.drop_table_in_catalog("pg_prod", "public", "t")
            .await
            .unwrap()
    );
    let expired = mgr
        .expire_snapshots_in_catalog("pg_prod", ExpireCriteria::Versions(vec![create_snap]))
        .await
        .unwrap();
    assert_eq!(expired.len(), 1);

    for tbl in
        ["ducklake_table", "ducklake_column", "ducklake_data_file", "ducklake_schema_versions"]
    {
        let cnt: i64 = sqlx::query(AssertSqlSafe(format!(
            "SELECT COUNT(*) FROM {tbl} WHERE table_id = $1"
        )))
        .bind(s.table_id)
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
        assert_eq!(cnt, 0, "{tbl} fully reclaimed after expire");
    }
    let scheduled: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion WHERE catalog_id = $1",
    )
    .bind(cat)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(
        scheduled, 1,
        "the table's data file was scheduled for deletion"
    );
}

/// The critical scoping regression: a data file in catalog A whose `[begin, end)` global
/// snapshot range *contains* a snapshot belonging to catalog B must still be GC'd when A
/// expires — a globally-scoped reachability check would wrongly keep it alive.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn expire_in_catalog_is_scoped_to_catalog() {
    use datafusion_ducklake::maintenance::ExpireCriteria;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    wa.set_data_path("/data").unwrap();

    // Interleave so B's snapshot sits between A's two snapshots:
    //   a1 (A) < b1 (B) < a2 (A)  → A/f1 lives in [a1, a2), which contains b1.
    let a1 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    let a1_snap = wa
        .register_data_file(
            a1.table_id,
            "public",
            "t",
            a1.snapshot_id,
            &DataFileInfo::new("f1.parquet", 100, 5),
            WriteMode::Replace,
            a1.base_snapshot_id,
            &cols(),
            &a1.column_ids,
        )
        .unwrap()
        .snapshot_id;
    let b1 = wb
        .begin_write_transaction("public", "u", &cols(), WriteMode::Replace)
        .unwrap();
    let b1_snap = wb
        .register_data_file(
            b1.table_id,
            "public",
            "u",
            b1.snapshot_id,
            &DataFileInfo::new("g1.parquet", 100, 5),
            WriteMode::Replace,
            b1.base_snapshot_id,
            &cols(),
            &b1.column_ids,
        )
        .unwrap()
        .snapshot_id;
    let a2 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    let a2_snap = wa
        .register_data_file(
            a2.table_id,
            "public",
            "t",
            a2.snapshot_id,
            &DataFileInfo::new("f2.parquet", 100, 5),
            WriteMode::Replace,
            a2.base_snapshot_id,
            &cols(),
            &a2.column_ids,
        )
        .unwrap()
        .snapshot_id;
    assert!(
        b1_snap > a1_snap && b1_snap < a2_snap,
        "test setup: B's snapshot must fall inside A/f1's lifetime range"
    );

    let expired = mgr
        .expire_snapshots_in_catalog("cat_a", ExpireCriteria::Versions(vec![a1_snap]))
        .await
        .unwrap();
    assert_eq!(expired.len(), 1);

    // A/f1 was scheduled despite B's snapshot being in its global range (proves scoping).
    let a_scheduled: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion WHERE catalog_id = $1",
    )
    .bind(cat_a)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(
        a_scheduled, 1,
        "A/f1 must be GC'd — catalog-scoped reachability"
    );

    // Catalog B is entirely untouched.
    let b_snap: i64 = sqlx::query("SELECT COUNT(*) FROM ducklake_snapshot WHERE snapshot_id = $1")
        .bind(b1_snap)
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
    assert_eq!(b_snap, 1, "B's snapshot survives");
    let b_files: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_data_file WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(b1.table_id)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(b_files, 1, "B's data file untouched");
    let b_scheduled: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion WHERE catalog_id = $1",
    )
    .bind(cat_b)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(b_scheduled, 0, "nothing scheduled for B");
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "pre-cat_{id} fixture layout + orphan-cleanup id collision; fixed with the maintenance rework"]
async fn cleanup_old_files_in_catalog_is_scoped_to_catalog() {
    use datafusion_ducklake::maintenance::{
        CleanupCriteria, ExpireCriteria, cleanup_old_files_in_catalog,
    };
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();

    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    wa.set_data_path(data_path.to_str().unwrap()).unwrap();

    // A: two generations of public.t (f1 superseded by f2). B: two of public.u.
    let a1 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        a1.table_id,
        "public",
        "t",
        a1.snapshot_id,
        &DataFileInfo::new("f1.parquet", 100, 5),
        WriteMode::Replace,
        a1.base_snapshot_id,
        &cols(),
        &a1.column_ids,
    )
    .unwrap();
    let a2 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        a2.table_id,
        "public",
        "t",
        a2.snapshot_id,
        &DataFileInfo::new("f2.parquet", 100, 5),
        WriteMode::Replace,
        a2.base_snapshot_id,
        &cols(),
        &a2.column_ids,
    )
    .unwrap();
    let b1 = wb
        .begin_write_transaction("public", "u", &cols(), WriteMode::Replace)
        .unwrap();
    wb.register_data_file(
        b1.table_id,
        "public",
        "u",
        b1.snapshot_id,
        &DataFileInfo::new("g1.parquet", 100, 5),
        WriteMode::Replace,
        b1.base_snapshot_id,
        &cols(),
        &b1.column_ids,
    )
    .unwrap();
    let b2 = wb
        .begin_write_transaction("public", "u", &cols(), WriteMode::Replace)
        .unwrap();
    wb.register_data_file(
        b2.table_id,
        "public",
        "u",
        b2.snapshot_id,
        &DataFileInfo::new("g2.parquet", 100, 5),
        WriteMode::Replace,
        b2.base_snapshot_id,
        &cols(),
        &b2.column_ids,
    )
    .unwrap();

    // Materialize the physical files.
    for (sch, tbl, name) in [
        ("public", "t", "f1.parquet"),
        ("public", "t", "f2.parquet"),
        ("public", "u", "g1.parquet"),
        ("public", "u", "g2.parquet"),
    ] {
        let dir = data_path.join(sch).join(tbl);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(name), b"parquet-bytes").unwrap();
    }

    // Expire the first snapshot of each catalog so each has one scheduled file.
    mgr.expire_snapshots_in_catalog("cat_a", ExpireCriteria::Versions(vec![a1.snapshot_id]))
        .await
        .unwrap();
    mgr.expire_snapshots_in_catalog("cat_b", ExpireCriteria::Versions(vec![b1.snapshot_id]))
        .await
        .unwrap();

    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());
    let a_f1 = data_path.join("public").join("t").join("f1.parquet");
    let b_g1 = data_path.join("public").join("u").join("g1.parquet");

    // Dry run for A reports its one file without deleting.
    let dry =
        cleanup_old_files_in_catalog(&mgr, "cat_a", store.clone(), CleanupCriteria::All, true)
            .await
            .unwrap();
    assert_eq!(dry.len(), 1);
    assert!(a_f1.exists());

    // Real cleanup for A removes only A's file + bookkeeping row.
    let done = cleanup_old_files_in_catalog(&mgr, "cat_a", store, CleanupCriteria::All, false)
        .await
        .unwrap();
    assert_eq!(done.len(), 1);
    assert!(!a_f1.exists(), "A/f1 deleted");
    assert!(b_g1.exists(), "B/g1 untouched by A's cleanup");

    let a_left: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion WHERE catalog_id = $1",
    )
    .bind(cat_a)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(a_left, 0, "A's scheduled row cleared");
    let b_left: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion WHERE catalog_id = $1",
    )
    .bind(cat_b)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(b_left, 1, "B's scheduled row remains");
}

// ---------------------------------------------------------------------------
// delete_orphaned_files_multicatalog
// ---------------------------------------------------------------------------

/// The flagship use case: `drop_catalog` hard-deletes all of A's metadata,
/// leaving A's data files unreferenced on disk. The orphan sweep finds them
/// (they have no catalog row pointing at them anywhere) and removes them.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn delete_orphaned_files_reclaims_dropped_catalog_files() {
    use datafusion_ducklake::maintenance::{CleanupCriteria, delete_orphaned_files_multicatalog};
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();

    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    wa.set_data_path(data_path.to_str().unwrap()).unwrap();

    // Register one data file and put the real bytes on disk.
    let s = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        s.table_id,
        "public",
        "t",
        s.snapshot_id,
        &DataFileInfo::new("f1.parquet", 100, 5),
        WriteMode::Replace,
        s.base_snapshot_id,
        &cols(),
        &s.column_ids,
    )
    .unwrap();
    let dir = data_path.join("public").join("t");
    std::fs::create_dir_all(&dir).unwrap();
    let f1 = dir.join("f1.parquet");
    std::fs::write(&f1, b"parquet-bytes").unwrap();

    // Drop catalog — metadata is hard-deleted, but the file is still on disk.
    assert!(mgr.drop_catalog("cat_a").await.unwrap());
    assert!(f1.exists(), "drop_catalog must not touch storage");

    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());

    // Orphan sweep finds f1 (no metadata row references it anywhere) and removes it.
    let deleted = delete_orphaned_files_multicatalog(&mgr, store, CleanupCriteria::All, false)
        .await
        .unwrap();
    assert_eq!(deleted.len(), 1, "should find exactly the one orphan");
    assert!(!f1.exists(), "drop_catalog orphan must be reclaimed");
}

/// Global sweep must NOT delete files referenced by ANY catalog. With two
/// catalogs sharing `data_path` plus a stray, only the stray gets removed.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn delete_orphaned_files_spares_files_referenced_by_any_catalog() {
    use datafusion_ducklake::maintenance::{CleanupCriteria, delete_orphaned_files_multicatalog};
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();

    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    wa.set_data_path(data_path.to_str().unwrap()).unwrap();
    wb.set_data_path(data_path.to_str().unwrap()).unwrap();

    // A and B each have one referenced data file.
    let sa = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        sa.table_id,
        "public",
        "t",
        sa.snapshot_id,
        &DataFileInfo::new("a.parquet", 100, 5),
        WriteMode::Replace,
        sa.base_snapshot_id,
        &cols(),
        &sa.column_ids,
    )
    .unwrap();
    let sb = wb
        .begin_write_transaction("public", "u", &cols(), WriteMode::Replace)
        .unwrap();
    wb.register_data_file(
        sb.table_id,
        "public",
        "u",
        sb.snapshot_id,
        &DataFileInfo::new("b.parquet", 100, 5),
        WriteMode::Replace,
        sb.base_snapshot_id,
        &cols(),
        &sb.column_ids,
    )
    .unwrap();

    // Materialise the three files: A's referenced, B's referenced, one stray.
    let a_file = data_path
        .join(format!("cat_{cat_a}"))
        .join("public/t/a.parquet");
    let b_file = data_path
        .join(format!("cat_{cat_b}"))
        .join("public/u/b.parquet");
    let stray = data_path.join("stray.parquet");
    std::fs::create_dir_all(a_file.parent().unwrap()).unwrap();
    std::fs::create_dir_all(b_file.parent().unwrap()).unwrap();
    std::fs::write(&a_file, b"a").unwrap();
    std::fs::write(&b_file, b"b").unwrap();
    std::fs::write(&stray, b"stray").unwrap();

    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());
    let deleted = delete_orphaned_files_multicatalog(&mgr, store, CleanupCriteria::All, false)
        .await
        .unwrap();

    assert_eq!(deleted, vec![stray.to_string_lossy().into_owned()]);
    assert!(!stray.exists());
    assert!(a_file.exists(), "A's referenced file survives");
    assert!(b_file.exists(), "B's referenced file survives");
}

/// `OlderThan` cutoff applied to `last_modified` skips files newer than the
/// cutoff. Mirrors the upstream `last_modified < older_than` guard so in-flight
/// writes from concurrent transactions aren't reaped.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn delete_orphaned_files_older_than_skips_recent_files() {
    use datafusion_ducklake::maintenance::{CleanupCriteria, delete_orphaned_files_multicatalog};
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("cat").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    w.set_data_path(data_path.to_str().unwrap()).unwrap();

    // Stray file written just now — newer than the cutoff below.
    let stray = data_path.join("fresh.parquet");
    std::fs::write(&stray, b"fresh").unwrap();

    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());

    // Cutoff is 1h in the past — the file's last_modified is way newer, so it
    // must NOT be deleted.
    let cutoff = chrono::Utc::now() - chrono::Duration::hours(1);
    let deleted = delete_orphaned_files_multicatalog(
        &mgr,
        store.clone(),
        CleanupCriteria::OlderThan(cutoff),
        false,
    )
    .await
    .unwrap();
    assert!(
        deleted.is_empty(),
        "files newer than cutoff must be skipped (got {deleted:?})"
    );
    assert!(stray.exists(), "fresh stray survives older_than filter");

    // Sanity: with `All`, the same file IS deleted.
    let deleted = delete_orphaned_files_multicatalog(&mgr, store, CleanupCriteria::All, false)
        .await
        .unwrap();
    assert_eq!(deleted.len(), 1);
    assert!(!stray.exists());
}

/// dry_run and real-run must return identical path sets. They take separate
/// code paths inside `run_orphan_cleanup` (dry_run formats from the pre-delete
/// `orphans` Vec; real-run formats per-orphan after each `object_store.delete`
/// succeeds), so a future refactor could diverge them.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "pre-cat_{id} fixture layout + orphan-cleanup id collision; fixed with the maintenance rework"]
async fn delete_orphaned_files_dry_run_matches_real_run() {
    use datafusion_ducklake::maintenance::{CleanupCriteria, delete_orphaned_files_multicatalog};
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::collections::HashSet;
    use std::sync::Arc;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("cat").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    w.set_data_path(data_path.to_str().unwrap()).unwrap();

    // One referenced file + three orphans alongside it.
    let s = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s.table_id,
        "public",
        "t",
        s.snapshot_id,
        &DataFileInfo::new("ref.parquet", 100, 5),
        WriteMode::Replace,
        s.base_snapshot_id,
        &cols(),
        &s.column_ids,
    )
    .unwrap();
    let dir = data_path.join("public").join("t");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ref.parquet"), b"referenced").unwrap();
    for name in ["o1.parquet", "o2.parquet", "o3.parquet"] {
        std::fs::write(dir.join(name), b"orphan").unwrap();
    }

    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());

    // Dry run reports the orphans without touching disk.
    let dry: HashSet<String> =
        delete_orphaned_files_multicatalog(&mgr, store.clone(), CleanupCriteria::All, true)
            .await
            .unwrap()
            .into_iter()
            .collect();
    assert_eq!(dry.len(), 3, "dry_run finds all three orphans");
    for name in ["o1.parquet", "o2.parquet", "o3.parquet"] {
        assert!(dir.join(name).exists(), "dry_run must not touch disk");
    }

    // Real run returns the same set (order-independent).
    let real: HashSet<String> =
        delete_orphaned_files_multicatalog(&mgr, store, CleanupCriteria::All, false)
            .await
            .unwrap()
            .into_iter()
            .collect();
    assert_eq!(
        dry, real,
        "dry_run and real_run must return identical path sets"
    );
    assert!(dir.join("ref.parquet").exists(), "referenced file survives");
    for name in ["o1.parquet", "o2.parquet", "o3.parquet"] {
        assert!(!dir.join(name).exists(), "orphan deleted: {name}");
    }
}

// ---------------------------------------------------------------------------
// Per-catalog data-path segregation. Two catalogs sharing one physical
// data_path must NOT commingle files under `{data_path}/{schema}/{table}/…`.
// The writer encodes the catalog id into `ducklake_schema.path` (as
// `cat_{catalog_id}/{schema_name}`), so the read-side resolution chain
// `data_path + schema.path + table.path + file.path` naturally produces a
// per-catalog subtree.
//
// The strongest assertion is end-to-end: rebuild the resolution chain from
// the three stored columns and assert the resulting absolute path is a real
// file on disk. If the writer's upload prefix and the catalog-stored
// schema.path ever drift apart, this assertion fails immediately.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn writes_segregate_data_files_by_catalog_directory() {
    use std::sync::Arc;

    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("pg_a").await.unwrap();
    let cat_b = mgr.create_catalog("pg_b").await.unwrap();
    assert_ne!(cat_a, cat_b);

    // Both catalogs share one physical root.
    let root = TempDir::new().unwrap();
    let data_path = root.path().to_str().unwrap().to_string();
    let object_store: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());

    let arrow_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![Arc::new(Int64Array::from(vec![1])), Arc::new(StringArray::from(vec![Some("x")]))],
    )
    .unwrap();

    // Write one row through each catalog into the same `public.users`.
    for cid in [cat_a, cat_b] {
        let writer = PostgresMetadataWriter::with_pool(pool.clone(), cid)
            .await
            .unwrap()
            .with_data_inlining_row_limit(0);
        writer.set_data_path(&data_path).unwrap();
        let table_writer =
            DuckLakeTableWriter::new(Arc::new(writer), Arc::clone(&object_store)).unwrap();
        table_writer
            .write_table("public", "users", std::slice::from_ref(&batch))
            .await
            .unwrap();
    }

    // Pull every (catalog_id, schema.path, table.path, file.path) tuple. The
    // multicatalog reader walks exactly these columns plus data_path; if our
    // writer's upload prefix doesn't match this chain, the file isn't where
    // the reader will look.
    let rows = sqlx::query(
        "SELECT m.catalog_id,
                s.schema_name, s.path AS schema_path,
                t.table_name,  t.path AS table_path,
                d.path         AS file_path
         FROM ducklake_data_file d
         JOIN ducklake_table t              ON t.table_id  = d.table_id
         JOIN ducklake_schema s             ON s.schema_id = t.schema_id
         JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(rows.len(), 2, "one file per catalog");

    let mut top_segments = std::collections::HashSet::new();
    for row in &rows {
        let cid: i64 = row.try_get("catalog_id").unwrap();
        let schema_name: String = row.try_get("schema_name").unwrap();
        let schema_path: String = row.try_get("schema_path").unwrap();
        let table_name: String = row.try_get("table_name").unwrap();
        let table_path: String = row.try_get("table_path").unwrap();
        let file_path: String = row.try_get("file_path").unwrap();

        // schema_name is what the user asked for; schema.path is where files
        // physically land. The id-prefixed path is what gives each catalog
        // its own subtree without renaming the user-visible schema.
        assert_eq!(schema_name, "public");
        assert_eq!(
            schema_path,
            format!("cat_{cid}/public"),
            "catalog {cid} schema.path must carry the cat_<id> prefix",
        );
        assert_eq!(table_path, table_name); // unchanged
        assert!(
            file_path.ends_with(".parquet") && !file_path.contains('/'),
            "data_file.path should still be just the bare filename, got {file_path:?}",
        );

        // End-to-end: rebuild the reader's resolution chain manually and
        // assert it points at a real file. This is the assertion that would
        // have caught the bug where the writer's upload prefix didn't match
        // schema.path.
        let resolved = root
            .path()
            .join(&schema_path)
            .join(&table_path)
            .join(&file_path);
        assert!(
            resolved.is_file(),
            "resolved path missing on disk: {resolved:?}",
        );

        top_segments.insert(schema_path.split('/').next().unwrap_or("").to_string());
    }
    assert_eq!(
        top_segments.len(),
        2,
        "two catalogs must land under distinct cat_<id> top segments: {top_segments:?}",
    );
}

/// End-to-end VALUE round-trip on the multicatalog write path.
///
/// Every other test in this file asserts on catalog rows / `record_count` sums.
/// None of them read the actual data back, so a field-id drift or NULL-fill
/// corruption (the exact failure modes the commit-time rework guards against)
/// could pass them all. This test writes real parquet via `DuckLakeTableWriter`
/// and reads the VALUES back through `DuckLakeCatalog` + DataFusion SQL across
/// three generations:
///   1. initial Replace  -> values round-trip (not NULL)
///   2. second  Replace  -> only the NEW generation is visible (no union/NULL)
///   3. Append           -> rows add to the current generation (values intact)
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_write_read_value_roundtrip() {
    use arrow::array::{Array, Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use datafusion::prelude::SessionContext;
    use datafusion_ducklake::{DuckLakeCatalog, MulticatalogProvider};
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("rt").await.unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();

    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());
    let tw = DuckLakeTableWriter::new(Arc::new(writer), store).unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let mk = |ids: Vec<i64>, names: Vec<&'static str>| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids)) as Arc<dyn arrow::array::Array>,
                Arc::new(StringArray::from(
                    names.into_iter().map(Some).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap()
    };

    // Read every row back through the real read path (fresh catalog bound to the
    // current head each call) and materialise (id, name) tuples.
    let read_rows = |pool: PgPool| async move {
        let provider = MulticatalogProvider::with_pool(pool, "rt").await.unwrap();
        let catalog = DuckLakeCatalog::new(provider).unwrap();
        let ctx = SessionContext::new();
        ctx.register_catalog("rt", Arc::new(catalog));
        let batches = ctx
            .sql("SELECT id, name FROM rt.public.t ORDER BY id")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let mut out: Vec<(i64, Option<String>)> = Vec::new();
        for b in &batches {
            let ids = b
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id column is Int64");
            // DuckLake string columns scan as Utf8View; cast to Utf8 to read via StringArray.
            let names_col = datafusion::arrow::compute::cast(
                b.column(1),
                &datafusion::arrow::datatypes::DataType::Utf8,
            )
            .expect("cast name column to Utf8");
            let names = names_col
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("name column is Utf8");
            for i in 0..b.num_rows() {
                let name = if names.is_null(i) {
                    None
                } else {
                    Some(names.value(i).to_string())
                };
                out.push((ids.value(i), name));
            }
        }
        out
    };

    // 1. Initial write (Replace). Values must come back intact, not NULL.
    tw.write_table("public", "t", &[mk(vec![1, 2, 3], vec!["a", "b", "c"])])
        .await
        .unwrap();
    assert_eq!(
        read_rows(pool.clone()).await,
        vec![(1, Some("a".into())), (2, Some("b".into())), (3, Some("c".into())),],
        "initial generation values must round-trip (not NULL / not empty)",
    );

    // 2. Replace with a new generation. ONLY the new rows are visible — the old
    //    files are retired, not unioned, and the new values are intact.
    tw.write_table("public", "t", &[mk(vec![10, 20], vec!["x", "y"])])
        .await
        .unwrap();
    assert_eq!(
        read_rows(pool.clone()).await,
        vec![(10, Some("x".into())), (20, Some("y".into()))],
        "Replace must expose only the new generation (no union, no NULL fill)",
    );

    // 3. Append to the current generation. Rows add; existing values stay intact.
    tw.append_table("public", "t", &[mk(vec![30], vec!["z"])])
        .await
        .unwrap();
    assert_eq!(
        read_rows(pool.clone()).await,
        vec![(10, Some("x".into())), (20, Some("y".into())), (30, Some("z".into())),],
        "Append must add to the current generation with values intact",
    );
}

/// Postgres-multicatalog counterpart of the SQLite bug-C proof: promote a column
/// int32 -> int64, append a value BEYOND the int32 range under the widened type,
/// and read back across the old int32 file + the new int64 file — old values
/// up-cast and the beyond-range value survives. Exercises the composite-PK base
/// model, promote_column_type, and cast-on-read on the priority backend.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_promote_widens_column_and_old_values_read_back() {
    use arrow::array::{Array, Int32Array, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use datafusion::prelude::SessionContext;
    use datafusion_ducklake::{DuckLakeCatalog, MetadataWriter, MulticatalogProvider};
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("promote").await.unwrap();
    // One writer, reused across write/promote/append via Arc clones.
    let writer: Arc<dyn MetadataWriter> = Arc::new(
        PostgresMetadataWriter::with_pool(pool.clone(), cat)
            .await
            .unwrap(),
    );
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());

    // t(id int32) = [1, 2, 3] — physically int32 Parquet.
    let i32_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let b32 =
        RecordBatch::try_new(i32_schema, vec![Arc::new(Int32Array::from(vec![1, 2, 3]))]).unwrap();
    let res = DuckLakeTableWriter::new(Arc::clone(&writer), Arc::clone(&store))
        .unwrap()
        .write_table("public", "t", &[b32])
        .await
        .unwrap();

    assert_invalid_config(
        writer.promote_column_type(res.table_id, "id", "integer"),
        "no-op (same canonical type) promote must be rejected without UnsupportedTypeChange",
    );
    assert_invalid_config(
        writer.promote_column_type(res.table_id, "missing", "int64"),
        "missing-column promote must be rejected without UnsupportedTypeChange",
    );

    // Promote id int32 -> int64 (schema evolution; no data rewritten).
    writer
        .promote_column_type(res.table_id, "id", "int64")
        .unwrap();

    // Append a value BEYOND the int32 range under the widened type (bug C's value).
    let beyond_i32 = 5_000_000_000_i64;
    let i64_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let b64 = RecordBatch::try_new(
        i64_schema,
        vec![Arc::new(Int64Array::from(vec![beyond_i32]))],
    )
    .unwrap();
    DuckLakeTableWriter::new(Arc::clone(&writer), Arc::clone(&store))
        .unwrap()
        .append_table("public", "t", &[b64])
        .await
        .unwrap();

    // Read back through the multicatalog provider: column is Int64, old file
    // up-casts, beyond-range value intact.
    let provider = MulticatalogProvider::with_pool(pool.clone(), "promote")
        .await
        .unwrap();
    let catalog = DuckLakeCatalog::new(provider).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("promote", Arc::new(catalog));
    let batches = ctx
        .sql("SELECT id FROM promote.public.t ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(
        batches[0].schema().field(0).data_type(),
        &DataType::Int64,
        "promoted column must read as Int64"
    );
    let mut got: Vec<i64> = Vec::new();
    for b in &batches {
        let ids = b
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("id column should be Int64 after promote");
        got.extend(ids.values().iter().copied());
    }
    got.sort();
    assert_eq!(
        got,
        vec![1, 2, 3, beyond_i32],
        "old int32 file up-casts AND the beyond-i32 value survives across the promote"
    );
}

/// Safe-to-migrate (Postgres): a multicatalog store whose `ducklake_column` is in
/// the LEGACY single-row `column_id` PK shape (as a pre-change version wrote it),
/// holding real data, must convert to the composite PK on the next bootstrap and
/// keep its data — then support a promote. Guards the bug where the migration was
/// wired only into `initialize_schema`, not the multicatalog bootstrap that
/// runtimedb actually calls.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_migrates_legacy_single_pk_to_composite_with_data() {
    use arrow::array::{Array, Int32Array, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use datafusion::prelude::SessionContext;
    use datafusion_ducklake::{DuckLakeCatalog, MulticatalogProvider};
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("legacy").await.unwrap(); // catalog_id is i64 (Copy) — reusable

    // Write real data t(id int32) = [1,2,3] (fresh DDL → composite PK).
    {
        let writer = PostgresMetadataWriter::with_pool(pool.clone(), cat)
            .await
            .unwrap();
        let temp = TempDir::new().unwrap();
        let data_path = temp.path().join("data");
        std::fs::create_dir_all(&data_path).unwrap();
        writer.set_data_path(data_path.to_str().unwrap()).unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());
        let s32 = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let b32 =
            RecordBatch::try_new(s32, vec![Arc::new(Int32Array::from(vec![1, 2, 3]))]).unwrap();
        // Keep the temp dir alive for the whole test by leaking it (data files must
        // outlive the read below).
        std::mem::forget(temp);
        DuckLakeTableWriter::new(Arc::new(writer), store)
            .unwrap()
            .write_table("public", "t", &[b32])
            .await
            .unwrap();
    }

    // DOWNGRADE ducklake_column to the legacy single-row column_id PK (simulating
    // a catalog written by a pre-change datafusion-ducklake version).
    sqlx::query("DROP INDEX IF EXISTS idx_ducklake_column_live")
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query("ALTER TABLE ducklake_column DROP CONSTRAINT ducklake_column_pkey")
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query("ALTER TABLE ducklake_column ADD PRIMARY KEY (column_id)")
        .execute(&pool)
        .await
        .unwrap();
    let pk_len: i32 = sqlx::query_scalar(
        "SELECT array_length(conkey, 1) FROM pg_constraint
         WHERE conrelid = 'ducklake_column'::regclass AND contype = 'p'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(pk_len, 1, "downgrade produced the legacy single-column PK");

    sqlx::query(
        "ALTER TABLE ducklake_column
         DROP COLUMN initial_default,
         DROP COLUMN default_value,
         DROP COLUMN default_value_type,
         DROP COLUMN default_value_dialect",
    )
    .execute(&pool)
    .await
    .unwrap();

    // Migrate the store: the migrations convert the PK and add
    // the nullable default metadata without changing existing rows.
    migrate_as_an_earlier_release(&pool).await;
    let pk_len_after: i32 = sqlx::query_scalar(
        "SELECT array_length(conkey, 1) FROM pg_constraint
         WHERE conrelid = 'ducklake_column'::regclass AND contype = 'p'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        pk_len_after, 3,
        "bootstrap migrated the legacy PK to the composite PK"
    );
    let default_columns: Vec<String> = sqlx::query_scalar(
        "SELECT column_name
         FROM information_schema.columns
         WHERE table_name = 'ducklake_column'
           AND column_name IN (
               'initial_default', 'default_value',
               'default_value_type', 'default_value_dialect'
           )
         ORDER BY column_name",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        default_columns,
        vec!["default_value", "default_value_dialect", "default_value_type", "initial_default",],
        "bootstrap restored all DuckLake default metadata columns"
    );

    // Data preserved — reads through the provider return the original values.
    let read = |pool: PgPool| async move {
        let provider = MulticatalogProvider::with_pool(pool, "legacy")
            .await
            .unwrap();
        let catalog = DuckLakeCatalog::new(provider).unwrap();
        let ctx = SessionContext::new();
        ctx.register_catalog("legacy", Arc::new(catalog));
        ctx.sql("SELECT id FROM legacy.public.t ORDER BY id")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap()
    };
    let batches = read(pool.clone()).await;
    let ids = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(
        ids.values(),
        &[1, 2, 3],
        "data survived the Postgres migration"
    );

    // The migrated catalog now supports promote (two versioned rows, same id).
    let table_id: i64 =
        sqlx::query_scalar("SELECT table_id FROM ducklake_table WHERE table_name = 't'")
            .fetch_one(&pool)
            .await
            .unwrap();
    let writer2 = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    writer2
        .promote_column_type(table_id, "id", "int64")
        .unwrap();
    let n_versions: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM ducklake_column WHERE table_id = $1 AND column_name = 'id'",
    )
    .bind(table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        n_versions, 2,
        "promote on the migrated catalog leaves two versioned rows"
    );

    let batches2 = read(pool.clone()).await;
    assert_eq!(batches2[0].schema().field(0).data_type(), &DataType::Int64);
    let ids2 = batches2[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(
        ids2.values(),
        &[1, 2, 3],
        "post-migration promote widens + reads intact"
    );
}

/// §5 on Postgres: both Replace and Append must REJECT a column type change
/// (schema evolution must go through promote_column_type, not a data write).
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_replace_and_append_reject_type_change() {
    use arrow::array::{Int32Array, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("reject").await.unwrap();
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());

    let s32 = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let s64 = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let b32 = RecordBatch::try_new(s32, vec![Arc::new(Int32Array::from(vec![1, 2, 3]))]).unwrap();

    // Build a fresh table writer (the writer Arc is consumed per call).
    let tw = |store: Arc<dyn ObjectStore>, dp: String| {
        let pool = pool.clone();
        async move {
            let w = PostgresMetadataWriter::with_pool(pool, cat).await.unwrap();
            w.set_data_path(&dp).unwrap();
            DuckLakeTableWriter::new(Arc::new(w), store).unwrap()
        }
    };
    let dp = data_path.to_str().unwrap().to_string();

    // Create t(id int32).
    tw(Arc::clone(&store), dp.clone())
        .await
        .write_table("public", "t", &[b32])
        .await
        .unwrap();

    // Replace with id int64 → rejected.
    let b64a = RecordBatch::try_new(
        s64.clone(),
        vec![Arc::new(Int64Array::from(vec![9_999_999_999]))],
    )
    .unwrap();
    let replace_res = tw(Arc::clone(&store), dp.clone())
        .await
        .write_table("public", "t", &[b64a])
        .await;
    assert_unsupported_type_change(
        replace_res,
        TypeChangeOperation::DataWrite {
            mode: TypeChangeWriteMode::Replace,
        },
        "id",
        "int32",
        "int64",
        "Replace with a type change must be rejected on Postgres",
    );

    // Append with id int64 → rejected.
    let b64b = RecordBatch::try_new(s64, vec![Arc::new(Int64Array::from(vec![4, 5]))]).unwrap();
    let append_res = tw(Arc::clone(&store), dp.clone())
        .await
        .append_table("public", "t", &[b64b])
        .await;
    assert_unsupported_type_change(
        append_res,
        TypeChangeOperation::DataWrite {
            mode: TypeChangeWriteMode::Append,
        },
        "id",
        "int32",
        "int64",
        "Append with a type change must be rejected on Postgres",
    );
}

/// Phase C on Postgres: a promote leaves the multicatalog `ducklake_column` in the
/// upstream versioned shape — two rows sharing the same `column_id`, old retired +
/// new live with the widened type.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_promote_leaves_two_versioned_rows() {
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("tworows").await.unwrap();
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());

    let writer = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let s32 = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let b32 = RecordBatch::try_new(s32, vec![Arc::new(Int32Array::from(vec![1, 2, 3]))]).unwrap();
    let res = DuckLakeTableWriter::new(Arc::new(writer), Arc::clone(&store))
        .unwrap()
        .write_table("public", "t", &[b32])
        .await
        .unwrap();

    let promoter = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    promoter
        .promote_column_type(res.table_id, "id", "int64")
        .unwrap();

    let rows = sqlx::query(
        "SELECT column_id, column_type, end_snapshot FROM ducklake_column
         WHERE table_id = $1 AND column_name = 'id' ORDER BY begin_snapshot",
    )
    .bind(res.table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(rows.len(), 2, "promote must leave two versioned rows");
    let cid0: i64 = rows[0].try_get("column_id").unwrap();
    let cid1: i64 = rows[1].try_get("column_id").unwrap();
    let t0: String = rows[0].try_get("column_type").unwrap();
    let t1: String = rows[1].try_get("column_type").unwrap();
    let e0: Option<i64> = rows[0].try_get("end_snapshot").unwrap();
    let e1: Option<i64> = rows[1].try_get("end_snapshot").unwrap();
    assert_eq!(cid0, cid1, "both versions share the same column_id");
    assert_eq!(t0, "int32");
    assert!(e0.is_some(), "old version retired");
    assert_eq!(t1, "int64");
    assert!(e1.is_none(), "new version live");
}

/// Concurrency: two promotes fired at the SAME column at once must not corrupt —
/// exactly one wins, the catalog ends with exactly two versioned rows and exactly
/// one live version (no double-promote, no two-live-rows). Exercises lock_catalog
/// + the partial unique index under real multi-connection contention.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_concurrent_promotes_one_wins_no_corruption() {
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("race").await.unwrap();
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());

    let writer = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let s32 = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let b32 = RecordBatch::try_new(s32, vec![Arc::new(Int32Array::from(vec![1, 2, 3]))]).unwrap();
    let res = DuckLakeTableWriter::new(Arc::new(writer), Arc::clone(&store))
        .unwrap()
        .write_table("public", "t", &[b32])
        .await
        .unwrap();
    let tid = res.table_id;

    // Two independent writers (separate connections) promote the same column at once.
    let w1 = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    let w2 = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    let h1 = tokio::task::spawn_blocking(move || w1.promote_column_type(tid, "id", "int64"));
    let h2 = tokio::task::spawn_blocking(move || w2.promote_column_type(tid, "id", "int64"));
    let (r1, r2) = tokio::join!(h1, h2);
    let r1 = r1.unwrap();
    let r2 = r2.unwrap();

    assert!(
        r1.is_ok() ^ r2.is_ok(),
        "exactly one concurrent promote must succeed; got r1={r1:?} r2={r2:?}"
    );

    let total: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM ducklake_column WHERE table_id = $1 AND column_name = 'id'",
    )
    .bind(tid)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        total, 2,
        "no double-promote: exactly two versioned rows, got {total}"
    );

    let live: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM ducklake_column
         WHERE table_id = $1 AND column_name = 'id' AND end_snapshot IS NULL",
    )
    .bind(tid)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        live, 1,
        "exactly one live version after concurrent promotes, got {live}"
    );
}

/// §14 E2: `schema_version` advances on a schema change (promote) but NOT on a
/// data write (Append) — the spec-native "schema changed" signal consumers rely on.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_schema_version_advances_on_promote_not_data_write() {
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    async fn head_sv(pool: &PgPool, cat: i64) -> i64 {
        sqlx::query_scalar(
            "SELECT s.schema_version FROM ducklake_snapshot s
             JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
             WHERE m.catalog_id = $1 ORDER BY s.snapshot_id DESC LIMIT 1",
        )
        .bind(cat)
        .fetch_one(pool)
        .await
        .unwrap()
    }

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("schemaver").await.unwrap();
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());
    let dp = data_path.to_str().unwrap().to_string();
    let s32 = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let mk = |v: Vec<i32>| {
        RecordBatch::try_new(s32.clone(), vec![Arc::new(Int32Array::from(v))]).unwrap()
    };

    // Create table (DDL).
    let w0 = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w0.set_data_path(&dp).unwrap();
    let res = DuckLakeTableWriter::new(Arc::new(w0), Arc::clone(&store))
        .unwrap()
        .write_table("public", "t", &[mk(vec![1, 2, 3])])
        .await
        .unwrap();
    let sv_create = head_sv(&pool, cat).await;

    // Append (data write, same schema) — must NOT bump schema_version.
    let w1 = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w1.set_data_path(&dp).unwrap();
    DuckLakeTableWriter::new(Arc::new(w1), Arc::clone(&store))
        .unwrap()
        .append_table("public", "t", &[mk(vec![4, 5])])
        .await
        .unwrap();
    let sv_append = head_sv(&pool, cat).await;
    assert_eq!(
        sv_append, sv_create,
        "a data write (Append) must not bump schema_version"
    );

    // Promote (schema change) — MUST bump schema_version.
    let w2 = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w2.promote_column_type(res.table_id, "id", "int64").unwrap();
    let sv_promote = head_sv(&pool, cat).await;
    assert!(
        sv_promote > sv_append,
        "a promote must bump schema_version ({sv_append} -> {sv_promote})"
    );
}

/// MAJOR-1 regression: an Append that BEGINS pre-promote (staged int32) and
/// COMMITS after a promote (column now int64) refuses, as official refuses an
/// insert into a table altered since; it must not bump schema_version or write
/// a ducklake_schema_versions row on the way. The rows still read.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn multicatalog_append_racing_promote_does_not_bump_schema_version() {
    use arrow::array::{Array, Int32Array, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use datafusion::prelude::SessionContext;
    use datafusion_ducklake::{DuckLakeCatalog, MulticatalogProvider};
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    async fn head_sv(pool: &PgPool, cat: i64) -> i64 {
        sqlx::query_scalar(
            "SELECT s.schema_version FROM ducklake_snapshot s
             JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
             WHERE m.catalog_id = $1 ORDER BY s.snapshot_id DESC LIMIT 1",
        )
        .bind(cat)
        .fetch_one(pool)
        .await
        .unwrap()
    }

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("racebump").await.unwrap();
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());
    let dp = data_path.to_str().unwrap().to_string();
    let s32 = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));

    // t(id int32) = [1,2,3]
    let w0 = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w0.set_data_path(&dp).unwrap();
    let res = DuckLakeTableWriter::new(Arc::new(w0), Arc::clone(&store))
        .unwrap()
        .write_table(
            "public",
            "t",
            &[RecordBatch::try_new(s32.clone(), vec![Arc::new(Int32Array::from(vec![1, 2, 3]))])
                .unwrap()],
        )
        .await
        .unwrap();

    // Begin an Append session under the (current) int32 schema and stage a batch.
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    wa.set_data_path(&dp).unwrap();
    let tw = DuckLakeTableWriter::new(Arc::new(wa), Arc::clone(&store)).unwrap();
    let mut session = tw
        .begin_write("public", "t", s32.as_ref(), WriteMode::Append)
        .unwrap();
    session
        .write_batch(
            &RecordBatch::try_new(s32.clone(), vec![Arc::new(Int32Array::from(vec![4, 5]))])
                .unwrap(),
        )
        .unwrap();

    // A promote commits in between (int32 -> int64): bumps schema_version.
    let wp = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    wp.promote_column_type(res.table_id, "id", "int64").unwrap();
    let sv_after_promote = head_sv(&pool, cat).await;
    let ledger_after_promote: i64 =
        sqlx::query_scalar("SELECT count(*) FROM ducklake_schema_versions WHERE table_id = $1")
            .bind(res.table_id)
            .fetch_one(&pool)
            .await
            .unwrap();

    // Finish the Append AFTER the promote: an insert refuses a concurrent
    // alter, as official's conflict check does, and bumps nothing.
    let finished = session.finish().await;
    assert!(
        matches!(&finished, Err(datafusion_ducklake::DuckLakeError::Conflict(message))
            if message.contains("another transaction has altered it")),
        "{finished:?}"
    );
    let sv_after_append = head_sv(&pool, cat).await;
    assert_eq!(
        sv_after_append, sv_after_promote,
        "an Append racing a promote must NOT bump schema_version ({sv_after_promote} -> {sv_after_append})"
    );

    // The racing Append must NOT add a ducklake_schema_versions ledger row (it's a
    // data write, not DDL — only table-create + the promote are legitimate rows).
    let ledger_after_append: i64 =
        sqlx::query_scalar("SELECT count(*) FROM ducklake_schema_versions WHERE table_id = $1")
            .bind(res.table_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(
        ledger_after_append, ledger_after_promote,
        "the racing Append must not add a schema_versions ledger row"
    );

    // Values round-trip (old + appended, all int64).
    let provider = MulticatalogProvider::with_pool(pool.clone(), "racebump")
        .await
        .unwrap();
    let catalog = DuckLakeCatalog::new(provider).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("racebump", Arc::new(catalog));
    let batches = ctx
        .sql("SELECT id FROM racebump.public.t ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut got: Vec<i64> = Vec::new();
    for b in &batches {
        let ids = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        got.extend(ids.values().iter().copied());
    }
    got.sort();
    assert_eq!(
        got,
        vec![1, 2, 3],
        "the refused Append added nothing; the rows read under the widened type"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn retire_appends_since_records_snapshot_changes() {
    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("retire_append_changes")
        .await
        .unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();

    let initial = writer
        .begin_write_transaction("public", "events", &cols(), WriteMode::Replace)
        .unwrap();
    let initial_commit = writer
        .register_data_file(
            initial.table_id,
            "public",
            "events",
            initial.snapshot_id,
            &DataFileInfo::new("initial.parquet", 1_024, 11),
            WriteMode::Replace,
            initial.base_snapshot_id,
            &cols(),
            &initial.column_ids,
        )
        .unwrap();
    let appended = writer
        .begin_write_transaction("public", "events", &cols(), WriteMode::Append)
        .unwrap();
    writer
        .register_data_file(
            appended.table_id,
            "public",
            "events",
            appended.snapshot_id,
            &DataFileInfo::new("appended.parquet", 2_048, 17),
            WriteMode::Append,
            appended.base_snapshot_id,
            &cols(),
            &appended.column_ids,
        )
        .unwrap();

    let retired_snapshot = writer
        .retire_appends_since(initial.table_id, initial_commit.snapshot_id)
        .unwrap()
        .unwrap();

    assert_eq!(current_head(&pool, catalog_id).await, retired_snapshot);
    assert_eq!(
        snapshot_changes(&pool, retired_snapshot).await,
        Some(format!("deleted_from_table:{}", initial.table_id)),
    );
    assert_eq!(
        visible_records_at_head(&pool, catalog_id, initial.table_id).await,
        11,
    );
}

/// `register_existing_data_file` adopts the caller's `column_ids` (so a copied
/// parquet's embedded field-ids resolve), creates the table/file/snapshot, and
/// advances the catalog head — replace then append, without re-minting ids.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_file_adopts_column_ids() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_adopt").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // Adopt non-sequential ids: a real IDENTITY-assigned pair would be (1, 2),
    // so (100, 200) proves the ids come from the caller, not the sequence.
    let ids = vec![100_i64, 200_i64];
    let out = w
        .register_existing_data_file(
            "public",
            "orders",
            &cols(),
            &ids,
            &DataFileInfo::new("f1.parquet", 1024, 3),
            WriteMode::Replace,
        )
        .unwrap();
    assert_eq!(
        current_head(&pool, cat).await,
        out.snapshot_id,
        "head advances to the committed snapshot"
    );
    assert_eq!(
        snapshot_changes(&pool, out.snapshot_id).await,
        Some(format!(
            "created_schema:\"public\",created_table:\"public\".\"orders\",\
             inserted_into_table:{}",
            out.table_id,
        )),
    );

    let cols_got: Vec<(String, i64)> = sqlx::query(
        "SELECT column_name, column_id FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL ORDER BY column_order",
    )
    .bind(out.table_id)
    .fetch_all(&pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| {
        (
            r.try_get::<String, _>(0).unwrap(),
            r.try_get::<i64, _>(1).unwrap(),
        )
    })
    .collect();
    assert_eq!(
        cols_got,
        vec![("id".to_string(), 100), ("name".to_string(), 200)],
        "columns adopt the caller's ids (== the parquet field-ids)"
    );

    // Append a second file with the SAME ids — no drift, both files live.
    let out2 = w
        .register_existing_data_file(
            "public",
            "orders",
            &cols(),
            &ids,
            &DataFileInfo::new("f2.parquet", 512, 2),
            WriteMode::Append,
        )
        .unwrap();
    assert_eq!(out2.table_id, out.table_id, "same table");
    assert_eq!(current_head(&pool, cat).await, out2.snapshot_id);
    assert_eq!(
        snapshot_changes(&pool, out2.snapshot_id).await,
        Some(format!("inserted_into_table:{}", out.table_id)),
    );

    let live_files: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_data_file WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(out.table_id)
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(live_files, 2, "replace + append -> two live data files");

    let ids_after: Vec<i64> = sqlx::query(
        "SELECT column_id FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL ORDER BY column_order",
    )
    .bind(out.table_id)
    .fetch_all(&pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| r.try_get::<i64, _>(0).unwrap())
    .collect();
    assert_eq!(
        ids_after,
        vec![100, 200],
        "append does not re-mint column ids"
    );
}

/// Reads back `(row_id_start, record_count)` for every live data file of
/// `table_id`, in `data_file_id` order, plus the table's `next_row_id` allocator.
async fn row_id_layout(pool: &sqlx::PgPool, table_id: i64) -> (Vec<(Option<i64>, i64)>, i64) {
    let files: Vec<(Option<i64>, i64)> = sqlx::query(
        "SELECT row_id_start, record_count FROM ducklake_data_file
         WHERE table_id = $1 AND end_snapshot IS NULL ORDER BY data_file_id",
    )
    .bind(table_id)
    .fetch_all(pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| {
        (
            r.try_get::<Option<i64>, _>(0).unwrap(),
            r.try_get::<i64, _>(1).unwrap(),
        )
    })
    .collect();
    let next_row_id: i64 =
        sqlx::query_scalar("SELECT next_row_id FROM ducklake_table_stats WHERE table_id = $1")
            .bind(table_id)
            .fetch_one(pool)
            .await
            .unwrap();
    (files, next_row_id)
}

/// A file whose source recorded `row_id_start IS NULL` records NULL here too,
/// and `with_row_id_floor` lifts the destination's allocator past its inline ids.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_file_carries_an_embedded_rowid_file_as_null() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_rowid_null").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let ids = vec![100_i64, 200_i64];

    // Source file: NULL range, inline ids below the source's `next_row_id` of 900.
    let promoted = DataFileInfo::new("compacted.parquet", 4096, 12)
        .with_source_row_id_start(None)
        .with_row_id_floor(900);
    let out = w
        .register_existing_data_file(
            "public",
            "orders",
            &cols(),
            &ids,
            &promoted,
            WriteMode::Replace,
        )
        .unwrap();

    let (files, next_row_id) = row_id_layout(&pool, out.table_id).await;
    assert_eq!(
        files,
        vec![(None, 12)],
        "a file that carries its own rowids records no range here either"
    );
    assert_eq!(
        next_row_id, 900,
        "the floor lifts the allocator past the ids the file already occupies"
    );

    // The destination's own next write draws from above the floor.
    w.register_existing_data_file(
        "public",
        "orders",
        &cols(),
        &ids,
        &DataFileInfo::new("own.parquet", 512, 2),
        WriteMode::Append,
    )
    .unwrap();
    let (files, next_row_id) = row_id_layout(&pool, out.table_id).await;
    assert_eq!(files, vec![(None, 12), (Some(900), 2)]);
    assert_eq!(next_row_id, 902);
}

/// A source file with a range keeps it verbatim, and the allocator is pushed
/// past its end.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_file_preserves_the_source_row_id_range() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_rowid_carry").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let ids = vec![100_i64, 200_i64];

    let promoted = DataFileInfo::new("f1.parquet", 1024, 3).with_source_row_id_start(Some(40));
    let out = w
        .register_existing_data_file(
            "public",
            "orders",
            &cols(),
            &ids,
            &promoted,
            WriteMode::Replace,
        )
        .unwrap();

    let (files, next_row_id) = row_id_layout(&pool, out.table_id).await;
    assert_eq!(files, vec![(Some(40), 3)], "the source's range is kept");
    assert_eq!(next_row_id, 43, "the allocator clears the adopted range");

    // A stale carried range (one the allocator is already past) never rewinds it.
    w.register_existing_data_file(
        "public",
        "orders",
        &cols(),
        &ids,
        &DataFileInfo::new("f2.parquet", 512, 2).with_source_row_id_start(Some(5)),
        WriteMode::Append,
    )
    .unwrap();
    let (files, next_row_id) = row_id_layout(&pool, out.table_id).await;
    assert_eq!(files, vec![(Some(40), 3), (Some(5), 2)]);
    assert_eq!(next_row_id, 43, "next_row_id is monotonic");
}

/// The default is unchanged: a fresh range off the destination's counter.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_file_assigns_a_fresh_range_by_default() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_rowid_default").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let ids = vec![100_i64, 200_i64];

    let out = w
        .register_existing_data_file(
            "public",
            "orders",
            &cols(),
            &ids,
            &DataFileInfo::new("f1.parquet", 1024, 3),
            WriteMode::Replace,
        )
        .unwrap();
    w.register_existing_data_file(
        "public",
        "orders",
        &cols(),
        &ids,
        &DataFileInfo::new("f2.parquet", 512, 2),
        WriteMode::Append,
    )
    .unwrap();

    let (files, next_row_id) = row_id_layout(&pool, out.table_id).await;
    assert_eq!(files, vec![(Some(0), 3), (Some(3), 2)]);
    assert_eq!(next_row_id, 5);
}

/// Promoting a byte-copied parquet into a PARTITIONED table persists the caller's
/// partition assignment, so the file is prunable exactly like one this crate wrote.
/// Nothing is rewritten, so the values can only be carried, never derived.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_file_persists_partition_assignment() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use datafusion_ducklake::partition::PartitionTransform;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_promote_part").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let ids = vec![100_i64, 200_i64];
    // Create the table first (unpartitioned), then partition it by `name`.
    let out = w
        .register_existing_data_file(
            "public",
            "orders",
            &cols(),
            &ids,
            &DataFileInfo::new("f1.parquet", 1024, 3),
            WriteMode::Replace,
        )
        .unwrap();
    w.set_partition_spec(
        out.table_id,
        &[("name".to_string(), PartitionTransform::Identity)],
    )
    .unwrap();
    let spec = w.live_partition_spec(out.table_id).unwrap().unwrap();

    // Promote a single-partition file, declaring the partition it holds.
    let promoted = DataFileInfo::new("name=us/f2.parquet", 512, 2)
        .with_partition(spec.partition_id, vec![(0, Some("us".to_string()))]);
    w.register_existing_data_file(
        "public",
        "orders",
        &cols(),
        &ids,
        &promoted,
        WriteMode::Append,
    )
    .unwrap();

    let (file_partition_id, value): (Option<i64>, Option<String>) = sqlx::query(
        "SELECT df.partition_id, fpv.partition_value
         FROM ducklake_data_file AS df
         LEFT JOIN ducklake_file_partition_value AS fpv
           ON fpv.data_file_id = df.data_file_id
         WHERE df.table_id = $1 AND df.path = 'name=us/f2.parquet'",
    )
    .bind(out.table_id)
    .fetch_one(&pool)
    .await
    .map(|r| {
        (
            r.try_get::<Option<i64>, _>(0).unwrap(),
            r.try_get::<Option<String>, _>(1).unwrap(),
        )
    })
    .unwrap();
    assert_eq!(
        file_partition_id,
        Some(spec.partition_id),
        "a promoted file must carry the live partition generation"
    );
    assert_eq!(
        value,
        Some("us".to_string()),
        "a promoted file must carry its partition value so it stays prunable"
    );

    // An unpartitioned promote into a partitioned table is refused: such a file
    // cannot satisfy the spec, and silently accepting it would make the table's
    // partition layout a lie. The error must name the actual fix — nothing raced
    // here, so the fence's "concurrent SET PARTITIONED BY / retry" wording would send
    // the caller chasing a problem that does not exist.
    let unpartitioned = DataFileInfo::new("f3.parquet", 256, 1);
    let err = w
        .register_existing_data_file(
            "public",
            "orders",
            &cols(),
            &ids,
            &unpartitioned,
            WriteMode::Append,
        )
        .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("with_partition"),
        "the error must tell the caller to declare the file's partition, got: {msg}"
    );
    assert!(
        !msg.contains("concurrent"),
        "must not blame a concurrent DDL change that did not happen, got: {msg}"
    );

    // A 0-row promote is refused too. The shared fence exempts empty files for the
    // sake of the empty-Replace truncate marker, but promote has no such marker, and
    // official's AddFileToTable applies its key-count check with no row-count
    // exception — so exempting it here would accept a file official rejects.
    let empty = DataFileInfo::new("f5.parquet", 0, 0);
    assert!(
        w.register_existing_data_file("public", "orders", &cols(), &ids, &empty, WriteMode::Append)
            .is_err(),
        "a 0-row promote with no partition must be refused on a partitioned table"
    );

    // A value count that disagrees with the live spec is refused too.
    let wrong_arity = DataFileInfo::new("f4.parquet", 256, 1).with_partition(
        spec.partition_id,
        vec![(0, Some("us".to_string())), (1, Some("2024".to_string()))],
    );
    assert!(
        w.register_existing_data_file(
            "public",
            "orders",
            &cols(),
            &ids,
            &wrong_arity,
            WriteMode::Append,
        )
        .is_err(),
        "two values for a one-key spec must be rejected"
    );
}

/// `column_ids` must be 1:1 with `columns`; a mismatch is rejected before any
/// write (otherwise `finalize_snapshot`'s zip would silently drop columns).
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_file_rejects_mismatched_column_ids() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_adopt_bad").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let res = w.register_existing_data_file(
        "public",
        "orders",
        &cols(), // 2 columns
        &[100],  // 1 id
        &DataFileInfo::new("f.parquet", 10, 1),
        WriteMode::Replace,
    );
    assert!(
        matches!(res, Err(DuckLakeError::InvalidConfig(_))),
        "mismatched column_ids must be rejected"
    );
    assert_eq!(
        current_head(&pool, cat).await,
        0,
        "nothing is committed on a validation failure"
    );
}

/// A whole table's files are adopted in ONE snapshot, not one per file.
///
/// This is the fork shape: every file of a source generation registered by
/// reference, copying no objects. One commit means the destination is never
/// visible holding a prefix of the batch, so the caller's rollback stops being
/// load-bearing — and vacuum has one snapshot to keep rather than N.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_files_promotes_a_whole_table_in_one_snapshot() {
    use datafusion_ducklake::metadata_writer::{DataFileInfo, DeleteFileInfo, PromotedFile};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let source = mgr.create_catalog("fork_source").await.unwrap();
    let dest = mgr.create_catalog("fork_dest").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), dest)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let ids = vec![100_i64, 200_i64];
    let before = current_head(&pool, dest).await;
    let batch = vec![
        PromotedFile::new(
            DataFileInfo::new("/src/f1.parquet", 1024, 3)
                .with_absolute_path()
                .with_owner_catalog(source),
        ),
        PromotedFile::new(
            DataFileInfo::new("/src/f2.parquet", 2048, 5)
                .with_absolute_path()
                .with_owner_catalog(source),
        )
        .with_delete(
            DeleteFileInfo::new("/src/d2.parquet", 64, 2)
                .with_absolute_path()
                .with_owner_catalog(source),
        ),
        PromotedFile::new(
            DataFileInfo::new("/src/f3.parquet", 512, 2)
                .with_absolute_path()
                .with_owner_catalog(source),
        ),
    ];
    let out = w
        .register_existing_data_files(
            "public",
            "orders",
            &cols(),
            &ids,
            &batch,
            None,
            WriteMode::Replace,
        )
        .unwrap();

    let head = current_head(&pool, dest).await;
    assert_eq!(
        head, out.snapshot_id,
        "the batch's snapshot must be the catalog head"
    );
    let snapshots: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_catalog_snapshot_map
         WHERE catalog_id = $1 AND snapshot_id > $2",
    )
    .bind(dest)
    .bind(before)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        snapshots, 1,
        "three files must land in exactly one snapshot"
    );
    // One snapshot, so one changes_made line covering the table's creation and the
    // insert — three files do not make three entries.
    assert_eq!(
        snapshot_changes(&pool, out.snapshot_id).await.as_deref(),
        Some(
            format!(
                "created_schema:\"public\",created_table:\"public\".\"orders\",\
                 inserted_into_table:{}",
                out.table_id
            )
            .as_str()
        ),
    );

    // Every file is live at that one snapshot, each naming the source as owner.
    let rows = sqlx::query(
        "SELECT df.path, df.begin_snapshot, df.row_id_start, r.owner_catalog_id
         FROM ducklake_data_file df
         LEFT JOIN ducklake_catalog_data_file_reference r ON r.data_file_id = df.data_file_id
         WHERE df.table_id = $1 AND df.end_snapshot IS NULL ORDER BY df.path",
    )
    .bind(out.table_id)
    .fetch_all(&pool)
    .await
    .unwrap()
    .iter()
    .map(|r| {
        (
            r.try_get::<String, _>(0).unwrap(),
            r.try_get::<i64, _>(1).unwrap(),
            r.try_get::<Option<i64>, _>(2).unwrap(),
            r.try_get::<Option<i64>, _>(3).unwrap(),
        )
    })
    .collect::<Vec<_>>();
    assert_eq!(rows.len(), 3, "every file of the batch must be live");
    for (path, begin, _, owner) in &rows {
        assert_eq!(
            *begin, out.snapshot_id,
            "{path} must begin at the batch's snapshot"
        );
        assert_eq!(
            *owner,
            Some(source),
            "{path} must reference the source catalog"
        );
    }

    // The row-id allocator moves file by file inside the batch, so the adopted
    // files get disjoint ranges — the same as N separate commits would give.
    assert_eq!(
        rows.iter().map(|r| r.2).collect::<Vec<_>>(),
        vec![Some(0), Some(3), Some(8)],
        "each file must draw its own range: 3 rows, then 5, then 2"
    );

    let (records, bytes, next_row_id): (i64, i64, i64) = sqlx::query(
        "SELECT record_count, file_size_bytes, next_row_id FROM ducklake_table_stats
         WHERE table_id = $1",
    )
    .bind(out.table_id)
    .fetch_one(&pool)
    .await
    .map(|r| {
        (
            r.try_get(0).unwrap(),
            r.try_get(1).unwrap(),
            r.try_get(2).unwrap(),
        )
    })
    .unwrap();
    assert_eq!((records, bytes, next_row_id), (10, 3584, 10));

    // The delete file travels with its data file: same snapshot, hanging off the
    // id assigned to f2, and referencing the source's object.
    let (delete_path, delete_owner, delete_begin, delete_of): (String, Option<i64>, i64, String) =
        sqlx::query(
            "SELECT del.path, r.owner_catalog_id, del.begin_snapshot, df.path
             FROM ducklake_delete_file AS del
             JOIN ducklake_data_file AS df ON df.data_file_id = del.data_file_id
             LEFT JOIN ducklake_catalog_delete_file_reference r
               ON r.delete_file_id = del.delete_file_id
             WHERE del.table_id = $1",
        )
        .bind(out.table_id)
        .fetch_one(&pool)
        .await
        .map(|r| {
            (
                r.try_get(0).unwrap(),
                r.try_get(1).unwrap(),
                r.try_get(2).unwrap(),
                r.try_get(3).unwrap(),
            )
        })
        .unwrap();
    assert_eq!(delete_path, "/src/d2.parquet");
    assert_eq!(delete_owner, Some(source));
    assert_eq!(delete_begin, out.snapshot_id);
    assert_eq!(
        delete_of, "/src/f2.parquet",
        "the delete must hang off the data file it was paired with"
    );
}

/// A partitioned fork is one commit: the columns are created under the source's
/// ids, the spec is set against them, and the files are fenced — all on the same
/// snapshot.
///
/// Before this, the layout DDL could not be part of the promote at all: the spec
/// names its keys by column NAME, and the only call that creates the destination's
/// columns with the SOURCE's `column_ids` is the promote itself. Callers had to
/// register a throwaway file to mint the columns, SET the spec, then register the
/// real batch — N+2 snapshots, one retired duplicate row, and a delete file
/// stranded on the retired bootstrap file.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_files_establishes_the_layout_in_the_same_commit() {
    use datafusion_ducklake::metadata_writer::{DataFileInfo, PromoteLayout, PromotedFile};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("fork_partitioned").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let ids = vec![100_i64, 200_i64];
    let layout = PromoteLayout {
        partition_by: vec![("name".to_string(), PartitionTransform::Identity)],
        sorted_by: vec![SortField {
            sort_key_index: 0,
            expression: "id".to_string(),
            dialect: "duckdb".to_string(),
            direction: SortDirection::Asc,
            null_order: NullOrder::NullsFirst,
        }],
    };
    // The generation does not exist yet, so each file carries VALUES only.
    let batch = vec![
        PromotedFile::new(
            DataFileInfo::new("name=us/f1.parquet", 1024, 3)
                .with_partition_values(vec![(0, Some("us".to_string()))]),
        ),
        PromotedFile::new(
            DataFileInfo::new("name=de/f2.parquet", 512, 2)
                .with_partition_values(vec![(0, Some("de".to_string()))]),
        ),
    ];
    let out = w
        .register_existing_data_files(
            "public",
            "orders",
            &cols(),
            &ids,
            &batch,
            Some(&layout),
            WriteMode::Replace,
        )
        .unwrap();

    let snapshots: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_catalog_snapshot_map WHERE catalog_id = $1",
    )
    .bind(cat)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        snapshots, 1,
        "table, columns, partition spec, sort spec and both files are ONE commit"
    );

    // The spec is live, keyed on the column created under the ADOPTED id — which
    // is what the promoted parquet's embedded field-ids resolve against. Getting
    // this wrong (spec first, from freshly minted ids) makes every file read back
    // all-NULL, so the id is the assertion that matters.
    let spec = w.live_partition_spec(out.table_id).unwrap().unwrap();
    let (key_column_id, transform): (i64, String) = sqlx::query(
        "SELECT column_id, transform FROM ducklake_partition_column
         WHERE table_id = $1 AND partition_id = $2 AND partition_key_index = 0",
    )
    .bind(out.table_id)
    .bind(spec.partition_id)
    .fetch_one(&pool)
    .await
    .map(|r| (r.try_get(0).unwrap(), r.try_get(1).unwrap()))
    .unwrap();
    assert_eq!(
        key_column_id, 200,
        "the key must resolve to the adopted column id"
    );
    assert_eq!(transform, "identity");
    assert_eq!(
        w.live_sort_spec(out.table_id)
            .unwrap()
            .map(|s| s.fields.len()),
        Some(1),
        "the sort spec must be live off the same commit"
    );

    // Both files are stamped with the generation this commit minted, and carry
    // their values, so each is prunable. No bootstrap registration means no
    // retired row.
    let rows = sqlx::query(
        "SELECT df.path, df.partition_id, fpv.partition_value, df.end_snapshot
         FROM ducklake_data_file AS df
         LEFT JOIN ducklake_file_partition_value AS fpv
           ON fpv.data_file_id = df.data_file_id
         WHERE df.table_id = $1 ORDER BY df.path",
    )
    .bind(out.table_id)
    .fetch_all(&pool)
    .await
    .unwrap()
    .iter()
    .map(|r| {
        (
            r.try_get::<String, _>(0).unwrap(),
            r.try_get::<Option<i64>, _>(1).unwrap(),
            r.try_get::<Option<String>, _>(2).unwrap(),
            r.try_get::<Option<i64>, _>(3).unwrap(),
        )
    })
    .collect::<Vec<_>>();
    assert_eq!(
        rows,
        vec![
            (
                "name=de/f2.parquet".to_string(),
                Some(spec.partition_id),
                Some("de".to_string()),
                None
            ),
            (
                "name=us/f1.parquet".to_string(),
                Some(spec.partition_id),
                Some("us".to_string()),
                None
            ),
        ],
        "every file is stamped with the minted generation and nothing is retired"
    );

    // Creating the table and setting its spec on one snapshot is ONE DDL, so the
    // schema-version ledger must carry one row, not two.
    let ddl_rows: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_schema_versions WHERE table_id = $1")
            .bind(out.table_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(ddl_rows, 1, "one snapshot must bump schema_version once");
    // Upstream builds its schema-change set from altered tables plus newly created
    // ones, and does not also report a table created in the same transaction as
    // altered. A table created and partitioned here is therefore `created_table`
    // alone — reporting both would make one DDL read as two in DuckDB's
    // `ducklake_snapshots()`.
    assert_eq!(
        snapshot_changes(&pool, out.snapshot_id).await.as_deref(),
        Some(
            format!(
                "created_schema:\"public\",created_table:\"public\".\"orders\",\
                 inserted_into_table:{}",
                out.table_id
            )
            .as_str()
        ),
        "a table created and given its layout on one snapshot is created, not altered"
    );
}

/// Establishing a spec on an existing, otherwise-unchanged table still counts as
/// DDL — the promote must bump `schema_version` the way `set_partition_spec`
/// does, or a reader caching by version keeps pruning against the old layout.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_files_bumps_schema_version_for_a_late_layout() {
    use datafusion_ducklake::metadata_writer::{DataFileInfo, PromoteLayout, PromotedFile};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("late_layout").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let ids = vec![100_i64, 200_i64];
    let created = w
        .register_existing_data_file(
            "public",
            "orders",
            &cols(),
            &ids,
            &DataFileInfo::new("f0.parquet", 128, 1),
            WriteMode::Replace,
        )
        .unwrap();
    let version_before: i64 =
        sqlx::query_scalar("SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(created.snapshot_id)
            .fetch_one(&pool)
            .await
            .unwrap();

    let layout = PromoteLayout {
        partition_by: vec![("name".to_string(), PartitionTransform::Identity)],
        ..Default::default()
    };
    let out = w
        .register_existing_data_files(
            "public",
            "orders",
            &cols(),
            &ids,
            &[PromotedFile::new(
                DataFileInfo::new("name=us/f1.parquet", 256, 1)
                    .with_partition_values(vec![(0, Some("us".to_string()))]),
            )],
            Some(&layout),
            WriteMode::Replace,
        )
        .unwrap();

    let version_after: i64 =
        sqlx::query_scalar("SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(out.snapshot_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(
        version_after,
        version_before + 1,
        "setting a partition spec is DDL and must bump schema_version"
    );
    let ledger: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_schema_versions
         WHERE table_id = $1 AND begin_snapshot = $2",
    )
    .bind(out.table_id)
    .bind(out.snapshot_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(ledger, 1, "exactly one ledger row per DDL snapshot");

    // Replace retires the prior generation once for the whole batch, so the
    // bootstrap file is gone and only the promoted one is live.
    let live: Vec<String> = sqlx::query_scalar(
        "SELECT path FROM ducklake_data_file WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(out.table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(live, vec!["name=us/f1.parquet".to_string()]);
    // The table already existed, so the spec is a genuine alteration and must be
    // reported as one — the mirror of the created-table case above — and the
    // Replace records the rows it retired, as every Replace does.
    assert_eq!(
        snapshot_changes(&pool, out.snapshot_id).await.as_deref(),
        Some(
            format!(
                "altered_table:{0},inserted_into_table:{0},deleted_from_table:{0}",
                out.table_id
            )
            .as_str()
        ),
    );
}

/// A `partition_id` supplied alongside a layout that mints one can only name a
/// generation this very commit retires, so it is refused rather than silently
/// overwritten — the caller is working from a stale spec and should know.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_files_rejects_a_stale_partition_id_under_a_new_layout() {
    use datafusion_ducklake::metadata_writer::{DataFileInfo, PromoteLayout, PromotedFile};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("stale_pid").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let layout = PromoteLayout {
        partition_by: vec![("name".to_string(), PartitionTransform::Identity)],
        ..Default::default()
    };
    let err = w
        .register_existing_data_files(
            "public",
            "orders",
            &cols(),
            &[100, 200],
            &[PromotedFile::new(
                DataFileInfo::new("name=us/f1.parquet", 256, 1)
                    .with_partition(77, vec![(0, Some("us".to_string()))]),
            )],
            Some(&layout),
            WriteMode::Replace,
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("with_partition_values"),
        "the error must name the fix, got: {err}"
    );
    assert_eq!(
        current_head(&pool, cat).await,
        0,
        "nothing is committed on a validation failure"
    );
}

/// The batch is atomic: one bad file rolls the whole commit back, so the
/// destination is never left holding a prefix of the fork.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_files_commits_all_or_nothing() {
    use datafusion_ducklake::metadata_writer::{DataFileInfo, PromoteLayout, PromotedFile};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("atomic_promote").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let layout = PromoteLayout {
        partition_by: vec![("name".to_string(), PartitionTransform::Identity)],
        ..Default::default()
    };
    // The second file's value count disagrees with the one-key spec. The failure
    // surfaces mid-loop, after the first file's row is already inserted.
    let batch = vec![
        PromotedFile::new(
            DataFileInfo::new("name=us/f1.parquet", 256, 1)
                .with_partition_values(vec![(0, Some("us".to_string()))]),
        ),
        PromotedFile::new(
            DataFileInfo::new("name=de/f2.parquet", 256, 1).with_partition_values(vec![
                (0, Some("de".to_string())),
                (1, Some("2024".to_string())),
            ]),
        ),
    ];
    assert!(
        w.register_existing_data_files(
            "public",
            "orders",
            &cols(),
            &[100, 200],
            &batch,
            Some(&layout),
            WriteMode::Replace,
        )
        .is_err(),
        "a file whose values do not fit the spec must abort the batch"
    );

    assert_eq!(
        current_head(&pool, cat).await,
        0,
        "no snapshot may become visible when part of the batch fails"
    );
    let files: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_data_file")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(
        files, 0,
        "the first file's row must roll back with the rest"
    );
    let specs: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_partition_info")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(specs, 0, "the layout must roll back too");
}

/// A path may appear once per batch.
///
/// Official's plural entry point deduplicates instead (`ducklake_add_data_files`
/// skips a path it has already processed, so overlapping globs yield one row per
/// distinct file). That is right for bare paths, which are interchangeable. An
/// entry here carries the caller's own counts, row-id policy, ownership and delete
/// file, so keeping the first silently drops the rest — including, in the case
/// below, a delete file that only the second entry carries. The destination would
/// then read rows the source had deleted.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_files_refuses_a_repeated_path() {
    use datafusion_ducklake::metadata_writer::{DataFileInfo, DeleteFileInfo, PromotedFile};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("repeat_path").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let batch = vec![
        PromotedFile::new(DataFileInfo::new("f1.parquet", 1024, 3)),
        // Same path, and the metadata disagrees: this one carries a delete file.
        PromotedFile::new(DataFileInfo::new("f1.parquet", 1024, 3))
            .with_delete(DeleteFileInfo::new("d1.parquet", 64, 2)),
    ];
    let err = w
        .register_existing_data_files(
            "public",
            "orders",
            &cols(),
            &[100, 200],
            &batch,
            None,
            WriteMode::Replace,
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("more than once"),
        "the error must name the repeat, got: {err}"
    );
    assert_eq!(
        current_head(&pool, cat).await,
        0,
        "nothing is committed on a validation failure"
    );
    let files: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_data_file")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(files, 0, "one object must never get two live rows");
}

/// Partition values with no generation to hang them off are refused.
///
/// The mirror of the stale-`partition_id` rejection, and the one nothing
/// downstream catches: the fence passes when the file's id and the live id are
/// both NULL, and value validation is gated on the file's id — so the values would
/// reach `ducklake_file_partition_value` under a NULL `partition_id` in a table
/// with no live spec, a shape no reader can use.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_files_refuses_partition_values_with_no_spec() {
    use datafusion_ducklake::metadata_writer::{DataFileInfo, PromotedFile};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("orphan_values").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // No layout, and the table this creates is unpartitioned.
    let err = w
        .register_existing_data_files(
            "public",
            "orders",
            &cols(),
            &[100, 200],
            &[PromotedFile::new(
                DataFileInfo::new("f1.parquet", 256, 1)
                    .with_partition_values(vec![(0, Some("2024".to_string()))]),
            )],
            None,
            WriteMode::Replace,
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("no live spec") || err.contains("names no partition generation"),
        "the error must say the values have nothing to belong to, got: {err}"
    );
    assert_eq!(current_head(&pool, cat).await, 0);
    let values: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_file_partition_value")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(
        values, 0,
        "no partition value may be stored without a generation"
    );
}

/// A promoted file keeps its statistics, and the table roll-up is rebuilt from
/// them in the same commit.
///
/// This is the fork shape again: no object is written, so there is no footer to
/// harvest — and a footer would not carry `contains_nan` anyway, without which a
/// float `max_value` is never trusted. The caller copies the source catalog's
/// rows for the same bytes, and they must land verbatim under the assigned
/// `data_file_id`. The roll-up must then resolve each column's TYPE through the
/// adopted ids: `id` is numeric, so its bounds widen to `12`, not to the
/// lexically larger `3`. A later Replace recomputes from the live generation
/// only, so the retired files' bounds drop out.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_files_persists_column_stats_and_the_rollup() {
    use datafusion_ducklake::metadata_writer::PromotedFile;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let source = mgr.create_catalog("stats_source").await.unwrap();
    let dest = mgr.create_catalog("stats_dest").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), dest)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let columns = vec![
        ColumnDef::new("id", "int64", false).unwrap(),
        ColumnDef::new("name", "varchar", true).unwrap(),
        ColumnDef::new("score", "double", true).unwrap(),
    ];
    let ids = vec![100_i64, 200_i64, 300_i64];
    let stat = |column_id: i64,
                min: Option<&str>,
                max: Option<&str>,
                null_count: i64,
                value_count: i64,
                contains_nan: Option<bool>,
                size: i64| ColumnStat {
        column_id,
        min_value: min.map(str::to_string),
        max_value: max.map(str::to_string),
        null_count: Some(null_count),
        value_count: Some(value_count),
        contains_nan,
        column_size_bytes: Some(size),
    };
    let f1_stats = vec![
        stat(100, Some("1"), Some("3"), 0, 3, None, 111),
        stat(200, Some("ann"), Some("cat"), 1, 2, None, 222),
        stat(300, Some("0.5"), Some("2.5"), 0, 3, Some(false), 333),
    ];
    // f2's score column holds a NaN: bounds omitted, flag set, as DuckLake records it.
    let f2_stats = vec![
        stat(100, Some("10"), Some("12"), 0, 3, None, 444),
        stat(200, Some("bob"), Some("zed"), 0, 3, None, 555),
        stat(300, None, None, 0, 3, Some(true), 666),
    ];
    let batch = vec![
        PromotedFile::new(
            DataFileInfo::new("/src/f1.parquet", 1024, 3)
                .with_absolute_path()
                .with_owner_catalog(source)
                .with_column_stats(f1_stats.clone()),
        ),
        PromotedFile::new(
            DataFileInfo::new("/src/f2.parquet", 2048, 3)
                .with_absolute_path()
                .with_owner_catalog(source)
                .with_column_stats(f2_stats.clone()),
        ),
    ];
    let out = w
        .register_existing_data_files(
            "public",
            "orders",
            &columns,
            &ids,
            &batch,
            None,
            WriteMode::Replace,
        )
        .unwrap();

    // Per-file rows, verbatim, under the id each file was assigned.
    let rows = file_column_stats(&pool, out.table_id).await;
    let want: Vec<(String, ColumnStat)> = f1_stats
        .iter()
        .map(|s| ("/src/f1.parquet".to_string(), s.clone()))
        .chain(
            f2_stats
                .iter()
                .map(|s| ("/src/f2.parquet".to_string(), s.clone())),
        )
        .collect();
    assert_eq!(
        rows, want,
        "every stat handed in must be stored as given under its file"
    );

    // The roll-up, merged from those rows on the same commit. `id` widens
    // numerically (12 > 3); `name` widens lexically and one file had a NULL;
    // `score` has neither bound: f2 recorded none for its NaN, so the merged
    // bounds are unknown, as official stores them.
    let rollup = table_column_stats(&pool, out.table_id).await;
    assert_eq!(
        rollup,
        vec![
            (100, Some("1".into()), Some("12".into()), Some(false), None),
            (
                200,
                Some("ann".into()),
                Some("zed".into()),
                Some(true),
                None
            ),
            (300, None, None, Some(false), Some(true)),
        ],
        "the roll-up must be computed from the promoted rows, with the column \
         types resolved through the adopted ids"
    );

    // A Replace through the singular entry point — the degenerate batch —
    // retires f1 and f2, which leaves the table without a row: the roll-up is
    // reset, as official resets it once a commit dropped the last files, and
    // takes f3's bounds with unknown NULL and NaN flags. The columns f3
    // recorded nothing for stay reset: nothing is known of them.
    let f3 = DataFileInfo::new("/src/f3.parquet", 512, 2)
        .with_absolute_path()
        .with_owner_catalog(source)
        .with_column_stats(vec![stat(100, Some("50"), Some("60"), 0, 2, None, 777)]);
    w.register_existing_data_file("public", "orders", &columns, &ids, &f3, WriteMode::Replace)
        .unwrap();
    assert_eq!(
        table_column_stats(&pool, out.table_id).await,
        vec![
            (100, Some("50".into()), Some("60".into()), None, None),
            (200, None, None, None, None),
            (300, None, None, None, None),
        ],
        "a Replace resets the roll-up to the live generation"
    );
}

/// A stat naming a column the promote does not create is refused, as is one
/// naming a column twice for one file — and nothing is committed.
///
/// The rows are stored verbatim and the roll-up groups by `column_id`, so an
/// unknown id would put a table-wide bound on a column the table does not have,
/// and a repeat would let one file count as two against the roll-up's coverage
/// rule. Both mean the caller built the batch from the wrong column set.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_files_refuses_stats_for_columns_it_does_not_adopt() {
    use datafusion_ducklake::metadata_writer::PromotedFile;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("stats_refused").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let stat = |column_id: i64| ColumnStat {
        column_id,
        min_value: Some("1".into()),
        max_value: Some("2".into()),
        null_count: Some(0),
        value_count: Some(3),
        contains_nan: None,
        column_size_bytes: Some(10),
    };
    let attempts = [
        (
            vec![stat(100), stat(999)],
            "not among the adopted column_ids",
        ),
        (vec![stat(100), stat(100)], "more than once"),
    ];
    for (stats, expected) in attempts {
        let batch = vec![PromotedFile::new(
            DataFileInfo::new("f1.parquet", 1024, 3).with_column_stats(stats),
        )];
        let err = w
            .register_existing_data_files(
                "public",
                "orders",
                &cols(),
                &[100, 200],
                &batch,
                None,
                WriteMode::Replace,
            )
            .unwrap_err();
        assert!(
            matches!(err, DuckLakeError::InvalidConfig(_)),
            "a bad stat is the caller's error, got: {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains(expected) && msg.contains("f1.parquet"),
            "the error must name the file and the fault ({expected}), got: {msg}"
        );
    }
    assert_eq!(
        current_head(&pool, cat).await,
        0,
        "nothing is committed on a validation failure"
    );
    let files: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_data_file")
        .fetch_one(&pool)
        .await
        .unwrap();
    let stats: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_file_column_stats")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(
        (files, stats),
        (0, 0),
        "a refused batch must leave no file row and no stats row behind"
    );
}

/// Every live file's `ducklake_file_column_stats` rows for `table_id`, as
/// `(path, stat)`, ordered by path then column.
async fn file_column_stats(pool: &PgPool, table_id: i64) -> Vec<(String, ColumnStat)> {
    sqlx::query(
        "SELECT d.path, s.column_id, s.min_value, s.max_value, s.null_count, s.value_count,
                s.contains_nan, s.column_size_bytes
         FROM ducklake_file_column_stats s
         JOIN ducklake_data_file d ON d.data_file_id = s.data_file_id
         WHERE s.table_id = $1 AND d.end_snapshot IS NULL
         ORDER BY d.path, s.column_id",
    )
    .bind(table_id)
    .fetch_all(pool)
    .await
    .unwrap()
    .iter()
    .map(|r| {
        (
            r.get::<String, _>(0),
            ColumnStat {
                column_id: r.get(1),
                min_value: r.get(2),
                max_value: r.get(3),
                null_count: r.get(4),
                value_count: r.get(5),
                contains_nan: r.get(6),
                column_size_bytes: r.get(7),
            },
        )
    })
    .collect()
}

/// The `ducklake_table_column_stats` roll-up for `table_id`, as
/// `(column_id, min, max, contains_null, contains_nan)`, ordered by column.
async fn table_column_stats(
    pool: &PgPool,
    table_id: i64,
) -> Vec<(
    i64,
    Option<String>,
    Option<String>,
    Option<bool>,
    Option<bool>,
)> {
    sqlx::query_as(
        "SELECT column_id, min_value, max_value, contains_null, contains_nan
         FROM ducklake_table_column_stats WHERE table_id = $1 ORDER BY column_id",
    )
    .bind(table_id)
    .fetch_all(pool)
    .await
    .unwrap()
}

/// An empty batch creates the table and its layout with no data — the documented
/// degenerate case, and the one where the `files.is_empty()` branches run.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_files_accepts_an_empty_batch() {
    use datafusion_ducklake::metadata_writer::PromoteLayout;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("empty_batch").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let layout = PromoteLayout {
        partition_by: vec![("name".to_string(), PartitionTransform::Identity)],
        ..Default::default()
    };
    let out = w
        .register_existing_data_files(
            "public",
            "orders",
            &cols(),
            &[100, 200],
            &[],
            Some(&layout),
            WriteMode::Replace,
        )
        .unwrap();

    assert_eq!(current_head(&pool, cat).await, out.snapshot_id);
    let files: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_data_file")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(files, 0);
    let spec = w.live_partition_spec(out.table_id).unwrap();
    assert!(
        spec.is_some(),
        "the layout must be established even with no files"
    );
    // No file landed, so the snapshot reports the table's creation and nothing else.
    assert_eq!(
        snapshot_changes(&pool, out.snapshot_id).await.as_deref(),
        Some("created_schema:\"public\",created_table:\"public\".\"orders\""),
        "an empty batch must not claim an insert"
    );
}

/// A sort-only layout writes the sort generation and does NOT bump
/// `schema_version` — upstream treats `SET_SORT_KEY` as an altered table without a
/// schema-version change, unlike `SET_PARTITION_KEY`. The combined test exercises
/// both specs together, so this is the branch where `partition_by` is empty.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_files_sort_only_layout_does_not_bump_schema_version() {
    use datafusion_ducklake::metadata_writer::{DataFileInfo, PromoteLayout, PromotedFile};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("sort_only").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let ids = vec![100_i64, 200_i64];
    let created = w
        .register_existing_data_file(
            "public",
            "orders",
            &cols(),
            &ids,
            &DataFileInfo::new("f0.parquet", 128, 1),
            WriteMode::Replace,
        )
        .unwrap();
    let version_before: i64 =
        sqlx::query_scalar("SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(created.snapshot_id)
            .fetch_one(&pool)
            .await
            .unwrap();

    let layout = PromoteLayout {
        sorted_by: vec![SortField {
            sort_key_index: 0,
            expression: "id".to_string(),
            dialect: "duckdb".to_string(),
            direction: SortDirection::Asc,
            null_order: NullOrder::NullsFirst,
        }],
        ..Default::default()
    };
    let out = w
        .register_existing_data_files(
            "public",
            "orders",
            &cols(),
            &ids,
            &[PromotedFile::new(DataFileInfo::new("f1.parquet", 256, 1))],
            Some(&layout),
            WriteMode::Append,
        )
        .unwrap();

    assert_eq!(
        w.live_sort_spec(out.table_id)
            .unwrap()
            .map(|s| s.fields.len()),
        Some(1),
        "the sort spec must be live off the promote's snapshot"
    );
    let version_after: i64 =
        sqlx::query_scalar("SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(out.snapshot_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(
        version_after, version_before,
        "a sort order change is not DDL and must carry schema_version forward"
    );
    let ledger: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_schema_versions WHERE begin_snapshot = $1",
    )
    .bind(out.snapshot_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(ledger, 0, "no schema-version row for a sort-only change");
    // The table already existed and its columns did not change, so the only DDL
    // this snapshot reports is the sort change.
    assert_eq!(
        snapshot_changes(&pool, out.snapshot_id).await.as_deref(),
        Some(format!("altered_table:{0},inserted_into_table:{0}", out.table_id).as_str()),
        "a sort-only layout reports altered_table alongside the insert"
    );
}

/// Per-column stats round-trip through the multicatalog writer with the right
/// value on the right column.
///
/// Both stats tables are written one row per column from parallel arrays, so
/// the failure this guards against is misalignment — every row present and the
/// counts right, but a column carrying its neighbour's bounds. Each column here
/// gets a deliberately distinct signature, and `sparse` carries NULL bounds
/// with a non-NULL size, so a NULL landing in the wrong array shifts a value
/// onto the wrong column instead of quietly disappearing.
#[tokio::test(flavor = "multi_thread")]
async fn postgres_file_and_table_column_stats_round_trip_per_column() {
    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("column_stats_roundtrip")
        .await
        .unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap();

    let columns = vec![
        ColumnDef::new("id", "int64", false).unwrap(),
        ColumnDef::new("label", "varchar", true).unwrap(),
        ColumnDef::new("sparse", "varchar", true).unwrap(),
    ];

    let begin = writer
        .begin_write_transaction("public", "stats", &columns, WriteMode::Replace)
        .unwrap();

    let stats = vec![
        ColumnStat {
            column_id: begin.column_ids[0],
            min_value: Some("1".to_string()),
            max_value: Some("900".to_string()),
            null_count: Some(0),
            value_count: Some(300),
            contains_nan: None,
            column_size_bytes: Some(1_111),
        },
        ColumnStat {
            column_id: begin.column_ids[1],
            min_value: Some("alpha".to_string()),
            max_value: Some("omega".to_string()),
            null_count: Some(7),
            value_count: Some(293),
            contains_nan: None,
            column_size_bytes: Some(2_222),
        },
        // All-NULL column: bounds absent, size still present.
        ColumnStat {
            column_id: begin.column_ids[2],
            min_value: None,
            max_value: None,
            null_count: Some(300),
            value_count: Some(0),
            contains_nan: None,
            column_size_bytes: Some(3_333),
        },
    ];

    writer
        .register_data_file(
            begin.table_id,
            "public",
            "stats",
            begin.snapshot_id,
            &DataFileInfo::new("stats.parquet", 4_096, 300).with_column_stats(stats),
            WriteMode::Replace,
            begin.base_snapshot_id,
            &columns,
            &begin.column_ids,
        )
        .unwrap();

    let rows = sqlx::query(
        "SELECT column_id, min_value, max_value, null_count, value_count, column_size_bytes
         FROM ducklake_file_column_stats WHERE table_id = $1 ORDER BY column_id",
    )
    .bind(begin.table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(rows.len(), 3, "one per-file stats row per column");

    struct ExpectedFileStat {
        min: Option<&'static str>,
        max: Option<&'static str>,
        nulls: i64,
        values: i64,
        size: i64,
    }
    let expected = [
        ExpectedFileStat {
            min: Some("1"),
            max: Some("900"),
            nulls: 0,
            values: 300,
            size: 1_111,
        },
        ExpectedFileStat {
            min: Some("alpha"),
            max: Some("omega"),
            nulls: 7,
            values: 293,
            size: 2_222,
        },
        ExpectedFileStat {
            min: None,
            max: None,
            nulls: 300,
            values: 0,
            size: 3_333,
        },
    ];
    for (i, (row, want)) in rows.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            row.get::<i64, _>("column_id"),
            begin.column_ids[i],
            "column {i}: stats row is for the wrong column"
        );
        assert_eq!(
            row.get::<Option<String>, _>("min_value").as_deref(),
            want.min,
            "column {i}: min_value"
        );
        assert_eq!(
            row.get::<Option<String>, _>("max_value").as_deref(),
            want.max,
            "column {i}: max_value"
        );
        assert_eq!(
            row.get::<Option<i64>, _>("null_count"),
            Some(want.nulls),
            "column {i}: null_count"
        );
        assert_eq!(
            row.get::<Option<i64>, _>("value_count"),
            Some(want.values),
            "column {i}: value_count"
        );
        assert_eq!(
            row.get::<Option<i64>, _>("column_size_bytes"),
            Some(want.size),
            "column {i}: column_size_bytes"
        );
    }

    // The table-wide roll-up is rebuilt from those per-file rows on every
    // commit, so it must land on the right columns too.
    let rollup = sqlx::query(
        "SELECT column_id, min_value, max_value, contains_null
         FROM ducklake_table_column_stats WHERE table_id = $1 ORDER BY column_id",
    )
    .bind(begin.table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(rollup.len(), 3, "one roll-up row per column");

    struct ExpectedRollup {
        min: Option<&'static str>,
        max: Option<&'static str>,
        contains_null: bool,
    }
    let want_rollup = [
        ExpectedRollup {
            min: Some("1"),
            max: Some("900"),
            contains_null: false,
        },
        ExpectedRollup {
            min: Some("alpha"),
            max: Some("omega"),
            contains_null: true,
        },
        ExpectedRollup {
            min: None,
            max: None,
            contains_null: true,
        },
    ];
    for (i, (row, want)) in rollup.iter().zip(want_rollup.iter()).enumerate() {
        assert_eq!(
            row.get::<i64, _>("column_id"),
            begin.column_ids[i],
            "column {i}: roll-up row is for the wrong column"
        );
        assert_eq!(
            row.get::<Option<String>, _>("min_value").as_deref(),
            want.min,
            "column {i}: roll-up min_value"
        );
        assert_eq!(
            row.get::<Option<String>, _>("max_value").as_deref(),
            want.max,
            "column {i}: roll-up max_value"
        );
        assert_eq!(
            row.get::<Option<bool>, _>("contains_null"),
            Some(want.contains_null),
            "column {i}: roll-up contains_null"
        );
    }
}

/// The `ducklake_file_column_stats` index is not in the DuckLake spec, so nothing
/// upstream pins its shape. Assert the key columns *in order* plus the included
/// column: an index that merely exists under the right name is worthless if the
/// columns are reordered, because the leading-equality/trailing-range shape is the
/// entire reason it serves the planning reads.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn file_column_stats_index_has_the_documented_shape() {
    let (pool, _c) = spin_up_postgres().await.unwrap();

    let rows = sqlx::query(
        "SELECT a.attname AS col, (k.ord <= i.indnkeyatts) AS is_key
         FROM pg_index i
         JOIN pg_class c ON c.oid = i.indexrelid
         CROSS JOIN LATERAL unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord)
         JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum
         WHERE c.relname = 'idx_file_column_stats_table_file_column'
         ORDER BY k.ord",
    )
    .fetch_all(&pool)
    .await
    .unwrap();

    let shape: Vec<(String, bool)> = rows
        .iter()
        .map(|r| (r.get::<String, _>("col"), r.get::<bool, _>("is_key")))
        .collect();

    assert_eq!(
        shape,
        vec![
            ("table_id".to_string(), true),
            ("data_file_id".to_string(), true),
            ("column_id".to_string(), true),
            ("column_size_bytes".to_string(), false),
        ],
        "the stats index must key on (table_id, data_file_id, column_id) in that \
         order and include column_size_bytes; got {shape:?}"
    );
}

/// An interrupted `CREATE INDEX CONCURRENTLY` leaves an invalid index, and a plain
/// `CREATE INDEX IF NOT EXISTS` would then skip it forever — every write paying to
/// maintain an index no read can use. Initialization must drop the invalid one and
/// rebuild it. Marking `indisvalid = false` by hand is the only way to reach that
/// state deterministically; it is what an interrupted concurrent build leaves behind.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_invalid_file_column_stats_index_is_rebuilt_on_migrate() {
    let (pool, _c) = spin_up_postgres().await.unwrap();

    sqlx::query(
        "UPDATE pg_index SET indisvalid = false
         WHERE indexrelid = 'idx_file_column_stats_table_file_column'::regclass",
    )
    .execute(&pool)
    .await
    .unwrap();

    // Pre-assert: if this fails the test proved nothing, so fail here rather than
    // sail on to a green assertion below.
    let invalid_now: bool = sqlx::query_scalar(
        "SELECT NOT indisvalid FROM pg_index
         WHERE indexrelid = 'idx_file_column_stats_table_file_column'::regclass",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(invalid_now, "setup failed to mark the index invalid");

    migrate_as_an_earlier_release(&pool).await;

    let valid: Vec<bool> = sqlx::query_scalar(
        "SELECT i.indisvalid FROM pg_index i
         JOIN pg_class c ON c.oid = i.indexrelid
         WHERE c.relname = 'idx_file_column_stats_table_file_column'",
    )
    .fetch_all(&pool)
    .await
    .unwrap();

    assert_eq!(
        valid,
        vec![true],
        "migration must leave exactly one valid stats index; an invalid one \
         left in place is skipped by CREATE INDEX IF NOT EXISTS forever"
    );
}

/// Per-column stats for every column, so a test that asserts on
/// `ducklake_file_column_stats` is asserting on rows that actually exist.
fn file_stats(column_ids: &[i64]) -> Vec<datafusion_ducklake::metadata_writer::ColumnStat> {
    column_ids
        .iter()
        .map(
            |&column_id| datafusion_ducklake::metadata_writer::ColumnStat {
                column_id,
                min_value: Some("1".to_string()),
                max_value: Some("9".to_string()),
                null_count: Some(0),
                value_count: Some(5),
                contains_nan: None,
                column_size_bytes: Some(64),
            },
        )
        .collect()
}

/// Expire must take a retired file's per-file metadata with it.
///
/// The live table is created FIRST on purpose. Created second, its snapshots land
/// inside the dead file's `[begin, end)` range and keep it reachable, so expire
/// retires nothing and the whole test passes against unfixed code — which is what
/// the first draft of this test did.
///
/// The precondition assert below is what makes that impossible to reintroduce: if
/// the dead file's row is still present, the setup orphaned nothing and the test
/// fails there rather than sailing on to a green anti-join.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn expire_reclaims_per_file_metadata_and_spares_live_files() {
    use datafusion_ducklake::maintenance::ExpireCriteria;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    // The survivor, first, so its snapshots precede the dead file's range.
    let live = w
        .begin_write_transaction("public", "t_live", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        live.table_id,
        "public",
        "t_live",
        live.snapshot_id,
        &DataFileInfo::new("live.parquet", 100, 5).with_column_stats(file_stats(&live.column_ids)),
        WriteMode::Replace,
        live.base_snapshot_id,
        &cols(),
        &live.column_ids,
    )
    .unwrap();

    let dead = w
        .begin_write_transaction("public", "t_dead", &cols(), WriteMode::Replace)
        .unwrap();
    let dead_snap = w
        .register_data_file(
            dead.table_id,
            "public",
            "t_dead",
            dead.snapshot_id,
            &DataFileInfo::new("dead.parquet", 100, 5)
                .with_column_stats(file_stats(&dead.column_ids)),
            WriteMode::Replace,
            dead.base_snapshot_id,
            &cols(),
            &dead.column_ids,
        )
        .unwrap()
        .snapshot_id;

    let dead_file_id: i64 =
        sqlx::query("SELECT data_file_id FROM ducklake_data_file WHERE table_id = $1")
            .bind(dead.table_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    let dead_stats_before: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_file_column_stats WHERE data_file_id = $1")
            .bind(dead_file_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert!(
        dead_stats_before > 0,
        "setup wrote no stats for the file under test"
    );
    let live_before: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_file_column_stats WHERE table_id = $1")
            .bind(live.table_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert!(live_before > 0, "setup wrote no stats for the live table");

    assert!(
        mgr.drop_table_in_catalog("pg_prod", "public", "t_dead")
            .await
            .unwrap()
    );
    mgr.expire_snapshots_in_catalog("pg_prod", ExpireCriteria::Versions(vec![dead_snap]))
        .await
        .unwrap();

    // Precondition, not a result: if the file survived, nothing was orphaned and
    // the assertions below would pass on unfixed code.
    let dead_file_rows: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_data_file WHERE data_file_id = $1")
            .bind(dead_file_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(
        dead_file_rows, 0,
        "setup did not retire the data file, so this test proves nothing"
    );

    let dead_stats_after: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_file_column_stats WHERE data_file_id = $1")
            .bind(dead_file_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(
        dead_stats_after, 0,
        "expire deleted the data file but left its {dead_stats_before} stats rows"
    );

    let live_after: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_file_column_stats WHERE table_id = $1")
            .bind(live.table_id)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(
        live_after, live_before,
        "expire removed stats belonging to a live file"
    );

    // Official's per-dead-table list from DeleteSnapshots, less the three tables
    // this schema does not have. Counted before and after: `covered` records how
    // many of them the setup actually populated, so this cannot silently become a
    // set of assertions against empty tables.
    const PER_TABLE: &[&str] = &[
        "ducklake_table",
        "ducklake_table_stats",
        "ducklake_table_column_stats",
        "ducklake_partition_info",
        "ducklake_partition_column",
        "ducklake_column",
        "ducklake_sort_info",
        "ducklake_sort_expression",
        "ducklake_schema_versions",
    ];
    let mut covered = 0;
    for t in PER_TABLE {
        let live_rows: i64 = sqlx::query(AssertSqlSafe(format!(
            "SELECT COUNT(*) FROM {t} WHERE table_id = $1"
        )))
        .bind(live.table_id)
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
        if live_rows > 0 {
            covered += 1;
        }
        let dead_rows: i64 = sqlx::query(AssertSqlSafe(format!(
            "SELECT COUNT(*) FROM {t} WHERE table_id = $1"
        )))
        .bind(dead.table_id)
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
        assert_eq!(dead_rows, 0, "{t} not reclaimed for the expired table");
        assert!(
            live_rows > 0 || t != &"ducklake_table",
            "the live table vanished from {t}"
        );
    }
    assert!(
        covered >= 4,
        "only {covered} of the per-table list was populated by this setup, so the \
         reclaim assertions are mostly vacuous"
    );
}

/// Expiry keeps the expired snapshot's `ducklake_snapshot_changes` row, as
/// official does: a transaction that started before the snapshot still has
/// to conflict with what it changed.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn expire_keeps_snapshot_changes() {
    use datafusion_ducklake::maintenance::ExpireCriteria;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let s = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    let snap = w
        .register_data_file(
            s.table_id,
            "public",
            "t",
            s.snapshot_id,
            &DataFileInfo::new("f1.parquet", 100, 5),
            WriteMode::Replace,
            s.base_snapshot_id,
            &cols(),
            &s.column_ids,
        )
        .unwrap()
        .snapshot_id;

    let before: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_snapshot_changes WHERE snapshot_id = $1")
            .bind(snap)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(before, 1, "setup did not record a change row");

    assert!(
        mgr.drop_table_in_catalog("pg_prod", "public", "t")
            .await
            .unwrap()
    );
    mgr.expire_snapshots_in_catalog("pg_prod", ExpireCriteria::Versions(vec![snap]))
        .await
        .unwrap();

    let after: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_snapshot_changes WHERE snapshot_id = $1")
            .bind(snap)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(after, 1, "the expired snapshot lost its change record");
    let snapshots: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(snap)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(snapshots, 0, "the snapshot was not expired");
}

/// The repair. Catalogs written before expire reclaimed per-file rows carry
/// orphans no query can reach and no future expire will collect, so a sweep
/// collects them. Seeded by hand because reproducing the historical
/// bug would require running the old code.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn purge_removes_orphans_and_leaves_live_rows_alone() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let s = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s.table_id,
        "public",
        "t",
        s.snapshot_id,
        &DataFileInfo::new("f1.parquet", 100, 5).with_column_stats(file_stats(&s.column_ids)),
        WriteMode::Replace,
        s.base_snapshot_id,
        &cols(),
        &s.column_ids,
    )
    .unwrap();

    let live_before: i64 = sqlx::query("SELECT COUNT(*) FROM ducklake_file_column_stats")
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
    assert!(live_before > 0, "setup produced no live stats rows");

    // Orphans: no ducklake_data_file row has id 987654. No snapshot has id
    // 987654 either, which leaves its change row as expiry leaves one.
    sqlx::query(
        "INSERT INTO ducklake_file_column_stats
             (data_file_id, table_id, column_id, column_size_bytes, value_count, null_count)
         VALUES (987654, $1, 1, 10, 1, 0), (987654, $1, 2, 10, 1, 0)",
    )
    .bind(s.table_id)
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO ducklake_snapshot_changes (snapshot_id, changes_made) VALUES (987654, '')",
    )
    .execute(&pool)
    .await
    .unwrap();

    let removed = datafusion_ducklake::maintenance::purge_orphaned_metadata_postgres(&pool)
        .await
        .unwrap();
    assert_eq!(removed, 2, "the purge reports the rows it deleted");

    let orphans: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_file_column_stats s
         WHERE NOT EXISTS (
             SELECT 1 FROM ducklake_data_file d WHERE d.data_file_id = s.data_file_id
         )",
    )
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(orphans, 0, "the purge left orphaned stats rows behind");

    // A change row without its snapshot is what expiry leaves, as official
    // does; the conflict check still reads it, so the purge keeps it.
    let kept: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_snapshot_changes WHERE snapshot_id = 987654")
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(
        kept, 1,
        "the purge deleted the change record of a snapshot that no longer exists"
    );

    let live_after: i64 = sqlx::query("SELECT COUNT(*) FROM ducklake_file_column_stats")
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get(0)
        .unwrap();
    assert_eq!(
        live_after, live_before,
        "the purge deleted stats belonging to a live file — only unreachable rows may go"
    );

    let again = datafusion_ducklake::maintenance::purge_orphaned_metadata_postgres(&pool)
        .await
        .unwrap();
    assert_eq!(again, 0, "a purge that finds nothing reports 0");

    let _ = cat;
}

/// The count is the sum over all four tables, and a backlog larger than one
/// call's cap drains over later calls (#296). The limits are small here: the
/// production cap is 200,000 rows for each table.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn purge_counts_every_table_and_drains_a_backlog_over_calls() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use datafusion_ducklake::metadata_writer_postgres::purge_orphaned_metadata_with_limits;
    use std::num::{NonZeroU32, NonZeroUsize};

    /// Rows in each of the four tables the purge deletes from.
    async fn rows(pool: &PgPool) -> [i64; 4] {
        let mut counts = [0; 4];
        for (count, table) in counts.iter_mut().zip([
            "ducklake_file_column_stats",
            "ducklake_file_partition_value",
            "ducklake_catalog_data_file_reference",
            "ducklake_catalog_delete_file_reference",
        ]) {
            *count = sqlx::query_scalar(AssertSqlSafe(format!("SELECT COUNT(*) FROM {table}")))
                .fetch_one(pool)
                .await
                .unwrap();
        }
        counts
    }

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let s = w
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    w.register_data_file(
        s.table_id,
        "public",
        "t",
        s.snapshot_id,
        &DataFileInfo::new("f1.parquet", 100, 5).with_column_stats(file_stats(&s.column_ids)),
        WriteMode::Replace,
        s.base_snapshot_id,
        &cols(),
        &s.column_ids,
    )
    .unwrap();

    // Live rows in every table: each belongs to a data or delete file that
    // exists, so the purge must keep it.
    let data_file_id: i64 = sqlx::query_scalar(
        "SELECT data_file_id FROM ducklake_data_file WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(s.table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    let delete_file_id: i64 = sqlx::query_scalar(
        "INSERT INTO ducklake_delete_file
             (data_file_id, table_id, path, file_size_bytes, begin_snapshot)
         VALUES ($1, $2, 'd1.parquet', 10, $3)
         RETURNING delete_file_id",
    )
    .bind(data_file_id)
    .bind(s.table_id)
    .bind(s.snapshot_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO ducklake_file_partition_value
             (data_file_id, table_id, partition_key_index, partition_value)
         VALUES ($1, $2, 0, 'x')",
    )
    .bind(data_file_id)
    .bind(s.table_id)
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO ducklake_catalog_data_file_reference (data_file_id, owner_catalog_id)
         VALUES ($1, $2) ON CONFLICT DO NOTHING",
    )
    .bind(data_file_id)
    .bind(cat)
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO ducklake_catalog_delete_file_reference (delete_file_id, owner_catalog_id)
         VALUES ($1, $2)",
    )
    .bind(delete_file_id)
    .bind(cat)
    .execute(&pool)
    .await
    .unwrap();
    let live = rows(&pool).await;
    assert!(live.iter().all(|n| *n > 0), "no live rows in {live:?}");

    // Orphans: no data or delete file has an id from 900000 up. 7, 3, 2 and 1
    // rows, so with 2 batches of 2 the first table is over the cap of 4.
    sqlx::query(
        "INSERT INTO ducklake_file_column_stats (data_file_id, table_id, column_id)
         SELECT 900000 + n, 1, 1 FROM generate_series(1, 7) AS n",
    )
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO ducklake_file_partition_value
             (data_file_id, table_id, partition_key_index, partition_value)
         SELECT 900000 + n, 1, 0, 'x' FROM generate_series(1, 3) AS n",
    )
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO ducklake_catalog_data_file_reference (data_file_id, owner_catalog_id)
         SELECT 900000 + n, $1 FROM generate_series(1, 2) AS n",
    )
    .bind(cat)
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO ducklake_catalog_delete_file_reference (delete_file_id, owner_catalog_id)
         VALUES (900001, $1)",
    )
    .bind(cat)
    .execute(&pool)
    .await
    .unwrap();

    let two = NonZeroU32::new(2).unwrap();
    let twice = NonZeroUsize::new(2).unwrap();

    // 4 of the 7, then all of the 3, the 2 and the 1.
    let first = purge_orphaned_metadata_with_limits(&pool, two, twice)
        .await
        .unwrap();
    assert_eq!(first, 4 + 3 + 2 + 1, "the sum over all four tables");
    assert_eq!(
        rows(&pool).await,
        [live[0] + 3, live[1], live[2], live[3]],
        "3 orphans of the first table are left for the next call",
    );
    // The rest of the first table's backlog.
    let second = purge_orphaned_metadata_with_limits(&pool, two, twice)
        .await
        .unwrap();
    assert_eq!(second, 3, "a later call continues a backlog over the cap");
    let third = purge_orphaned_metadata_with_limits(&pool, two, twice)
        .await
        .unwrap();
    assert_eq!(third, 0, "a drained store reports 0");

    assert_eq!(rows(&pool).await, live, "only orphaned rows may go");
}

/// A sweep of expire then purge keeps the expired snapshots' change rows, so
/// a commit whose base predates them still conflicts with what they changed,
/// as official's would.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn expire_then_purge_keeps_the_changes_a_stale_commit_conflicts_with() {
    use datafusion_ducklake::DeleteFileInfo;
    use datafusion_ducklake::maintenance::ExpireCriteria;
    use datafusion_ducklake::metadata_writer::{DataFileInfo, DeleteFileEntry};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_prod").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let write = |table: &str, file: &str, mode: WriteMode| {
        let s = w
            .begin_write_transaction("public", table, &cols(), mode)
            .unwrap();
        let snapshot = w
            .register_data_file(
                s.table_id,
                "public",
                table,
                s.snapshot_id,
                &DataFileInfo::new(file, 100, 5),
                mode,
                s.base_snapshot_id,
                &cols(),
                &s.column_ids,
            )
            .unwrap()
            .snapshot_id;
        (s.table_id, snapshot)
    };

    let (table_id, base) = write("t", "f1.parquet", WriteMode::Replace);
    let data_file_id: i64 = sqlx::query_scalar(
        "SELECT data_file_id FROM ducklake_data_file WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    // A delete based on `base` is staged, and an insert into the same table
    // commits after it.
    let (_, inserted) = write("t", "f2.parquet", WriteMode::Append);
    assert_eq!(
        snapshot_changes(&pool, inserted).await,
        Some(format!("inserted_into_table:{table_id}")),
    );
    // Another table's commit, so the insert's snapshot is not the head.
    write("u", "u1.parquet", WriteMode::Replace);

    mgr.expire_snapshots_in_catalog("pg_prod", ExpireCriteria::Versions(vec![inserted]))
        .await
        .unwrap();
    datafusion_ducklake::maintenance::purge_orphaned_metadata_postgres(&pool)
        .await
        .unwrap();

    let snapshots: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_snapshot WHERE snapshot_id = $1")
            .bind(inserted)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(snapshots, 0, "the insert's snapshot was not expired");
    assert_eq!(
        snapshot_changes(&pool, inserted).await,
        Some(format!("inserted_into_table:{table_id}")),
        "expire and purge lost the expired snapshot's change record",
    );

    let stale = w.commit_positional_deletes(
        table_id,
        "public",
        "t",
        base,
        &[DeleteFileEntry {
            data_file_id,
            expected_prev_delete_file: None,
            delete: DeleteFileInfo::new("d1.parquet", 100, 1),
        }],
    );
    match stale {
        Err(datafusion_ducklake::DuckLakeError::Conflict(message)) => assert!(
            message.contains("inserted into it"),
            "unexpected conflict: {message}"
        ),
        other => {
            panic!("a delete based before an expired insert must conflict with it, got {other:?}")
        },
    }
}

/// #248 site 2. Dropping a catalog deletes its data files and snapshots; without
/// their children that strands exactly what expire used to strand. Asserts both
/// halves: the dropped catalog leaves nothing behind, and a second catalog sharing
/// the metadata database is untouched — the delete is scoped transitively through
/// the schema map, so an over-broad predicate here would reach another tenant.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_catalog_reclaims_children_and_spares_other_catalogs() {
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());

    let write_one = |name: &'static str| {
        let cat = futures::executor::block_on(mgr.create_catalog(name)).unwrap();
        let w = futures::executor::block_on(PostgresMetadataWriter::with_pool(pool.clone(), cat))
            .unwrap();
        w.set_data_path("/data").unwrap();
        let s = w
            .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
            .unwrap();
        w.register_data_file(
            s.table_id,
            "public",
            "t",
            s.snapshot_id,
            &DataFileInfo::new("f.parquet", 100, 5).with_column_stats(file_stats(&s.column_ids)),
            WriteMode::Replace,
            s.base_snapshot_id,
            &cols(),
            &s.column_ids,
        )
        .unwrap();
        s.table_id
    };

    let doomed_table = write_one("pg_doomed");
    let keeper_table = write_one("pg_keeper");

    let doomed_before: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_file_column_stats WHERE table_id = $1")
            .bind(doomed_table)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    let keeper_before: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_file_column_stats WHERE table_id = $1")
            .bind(keeper_table)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert!(
        doomed_before > 0 && keeper_before > 0,
        "setup wrote no stats, so this test could not detect anything"
    );

    mgr.drop_catalog("pg_doomed").await.unwrap();

    let orphans: i64 = sqlx::query(
        "SELECT COUNT(*) FROM ducklake_file_column_stats s
         WHERE NOT EXISTS (
             SELECT 1 FROM ducklake_data_file d WHERE d.data_file_id = s.data_file_id
         )",
    )
    .fetch_one(&pool)
    .await
    .unwrap()
    .try_get(0)
    .unwrap();
    assert_eq!(orphans, 0, "drop_catalog stranded per-file metadata");

    let keeper_after: i64 =
        sqlx::query("SELECT COUNT(*) FROM ducklake_file_column_stats WHERE table_id = $1")
            .bind(keeper_table)
            .fetch_one(&pool)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(
        keeper_after, keeper_before,
        "drop_catalog reached into another catalog sharing this metadata database"
    );
}

/// Expiry keeps an expired snapshot's change row, as official does. Dropping
/// its catalog deletes it, and another catalog's change rows, expired or live,
/// stay.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn drop_catalog_deletes_its_expired_snapshots_change_rows() {
    use datafusion_ducklake::maintenance::ExpireCriteria;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let mut snapshots = Vec::new();
    for name in ["pg_doomed", "pg_keeper"] {
        let cat = mgr.create_catalog(name).await.unwrap();
        let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
            .await
            .unwrap();
        w.set_data_path("/data").unwrap();
        let (_tid, s1, s2, s3) = three_generations(&w, "public", "t");
        let expired = mgr
            .expire_snapshots_in_catalog(name, ExpireCriteria::Versions(vec![s1, s2]))
            .await
            .unwrap();
        assert_eq!(expired.len(), 2, "{name}");
        snapshots.push([s1, s2, s3]);
    }
    let changes = |ids: [i64; 3]| {
        let pool = pool.clone();
        async move {
            sqlx::query_scalar::<_, i64>(
                "SELECT count(*) FROM ducklake_snapshot_changes WHERE snapshot_id = ANY($1)",
            )
            .bind(ids.to_vec())
            .fetch_one(&pool)
            .await
            .unwrap()
        }
    };
    assert_eq!(
        changes(snapshots[0]).await,
        3,
        "expiry kept the change rows"
    );
    assert_eq!(changes(snapshots[1]).await, 3);

    assert!(mgr.drop_catalog("pg_doomed").await.unwrap());

    assert_eq!(
        changes(snapshots[0]).await,
        0,
        "drop_catalog left change rows of its expired snapshots"
    );
    assert_eq!(
        changes(snapshots[1]).await,
        3,
        "drop_catalog deleted another catalog's change rows"
    );
    let recorded: Vec<i64> = sqlx::query_scalar(
        "SELECT snapshot_id FROM ducklake_catalog_expired_snapshot ORDER BY snapshot_id",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(recorded, snapshots[1][..2].to_vec());
}

// ---------------------------------------------------------------------------
// File ownership: relative rows own, absolute rows reference.
//
// A database fork registers its source's files under its own catalog with the
// source's fully resolved paths marked absolute. These tests pin the rule that
// keeps that safe: a catalog never schedules an object it only references, and
// an owner's cleanup waits while any catalog still references the object.
// ---------------------------------------------------------------------------

/// Expiring a snapshot that retires an absolute-path (reference) row deletes
/// the row but schedules nothing: the referencing catalog does not own the
/// object, so it must not reclaim it.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn expire_in_catalog_drops_absolute_reference_rows_without_scheduling() {
    use datafusion_ducklake::maintenance::ExpireCriteria;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    wa.set_data_path("/data").unwrap();
    wb.set_data_path("/data").unwrap();

    // A owns f1.
    let a1 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        a1.table_id,
        "public",
        "t",
        a1.snapshot_id,
        &DataFileInfo::new("f1.parquet", 100, 5),
        WriteMode::Replace,
        a1.base_snapshot_id,
        &cols(),
        &a1.column_ids,
    )
    .unwrap();

    // B references f1, then replaces that reference with another (retiring it).
    let f1_abs = format!("/data/cat_{cat_a}/public/t/f1.parquet");
    let f2_abs = format!("/data/cat_{cat_a}/public/t/f2.parquet");
    let r1 = wb
        .register_existing_data_file(
            "public",
            "t",
            &cols(),
            &a1.column_ids,
            &DataFileInfo::new(f1_abs.clone(), 100, 5)
                .with_absolute_path()
                .with_owner_catalog(cat_a),
            WriteMode::Replace,
        )
        .unwrap();
    let r2 = wb
        .register_existing_data_file(
            "public",
            "t",
            &cols(),
            &a1.column_ids,
            &DataFileInfo::new(f2_abs.clone(), 100, 5)
                .with_absolute_path()
                .with_owner_catalog(cat_a),
            WriteMode::Replace,
        )
        .unwrap();

    let expired = mgr
        .expire_snapshots_in_catalog("cat_b", ExpireCriteria::Versions(vec![r1.snapshot_id]))
        .await
        .unwrap();
    assert_eq!(expired.len(), 1, "B's first snapshot expired");

    // The dead reference row is gone: only the live reference remains in B.
    let b_paths: Vec<String> = sqlx::query_scalar(
        "SELECT path FROM ducklake_data_file WHERE table_id = $1 ORDER BY data_file_id",
    )
    .bind(r2.table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        b_paths,
        vec![f2_abs],
        "the retired reference row was deleted"
    );

    // But nothing was scheduled: B does not own A's object.
    let b_scheduled: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion WHERE catalog_id = $1",
    )
    .bind(cat_b)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        b_scheduled, 0,
        "a reference is never scheduled for deletion"
    );

    // A's own row is untouched.
    let a_rows: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_data_file WHERE table_id = $1")
            .bind(a1.table_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(a_rows, 1);
}

/// An owner's cleanup skips a scheduled object while an absolute data-file row
/// in another catalog still names it, and reclaims it once that row is gone.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn cleanup_in_catalog_keeps_a_file_an_absolute_reference_still_names() {
    use datafusion_ducklake::maintenance::{
        CleanupCriteria, ExpireCriteria, cleanup_old_files_in_catalog,
    };
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use datafusion_ducklake::path_resolver::{join_paths, parse_object_store_url};
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    let data_str = data.to_str().unwrap().to_string();
    wa.set_data_path(&data_str).unwrap();
    wb.set_data_path(&data_str).unwrap();

    // A: f1 then f2 (f1 superseded). Both objects exist under A's layout.
    let table_dir = data.join(format!("cat_{cat_a}")).join("public").join("t");
    std::fs::create_dir_all(&table_dir).unwrap();
    std::fs::write(table_dir.join("f1.parquet"), b"f1").unwrap();
    std::fs::write(table_dir.join("f2.parquet"), b"f2").unwrap();
    let a1 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    let snap1 = wa
        .register_data_file(
            a1.table_id,
            "public",
            "t",
            a1.snapshot_id,
            &DataFileInfo::new("f1.parquet", 2, 5),
            WriteMode::Replace,
            a1.base_snapshot_id,
            &cols(),
            &a1.column_ids,
        )
        .unwrap()
        .snapshot_id;
    let a2 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        a2.table_id,
        "public",
        "t",
        a2.snapshot_id,
        &DataFileInfo::new("f2.parquet", 2, 5),
        WriteMode::Replace,
        a2.base_snapshot_id,
        &cols(),
        &a2.column_ids,
    )
    .unwrap();

    // B references f1 by the string A's reader resolves it to.
    let (_, base) = parse_object_store_url(&data_str).unwrap();
    let f1_abs = join_paths(&base, &format!("cat_{cat_a}/public/t/f1.parquet")).unwrap();
    wb.register_existing_data_file(
        "public",
        "t",
        &cols(),
        &a1.column_ids,
        &DataFileInfo::new(f1_abs.clone(), 2, 5)
            .with_absolute_path()
            .with_owner_catalog(cat_a),
        WriteMode::Replace,
    )
    .unwrap();

    // A expires its first snapshot: f1 is dead in A and scheduled (A owns it).
    let expired = mgr
        .expire_snapshots_in_catalog("cat_a", ExpireCriteria::Versions(vec![snap1]))
        .await
        .unwrap();
    assert_eq!(expired.len(), 1);
    let scheduled = |cat: i64| {
        let pool = pool.clone();
        async move {
            sqlx::query_scalar::<_, i64>(
                "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion WHERE catalog_id = $1",
            )
            .bind(cat)
            .fetch_one(&pool)
            .await
            .unwrap()
        }
    };
    let schedule_start = |cat: i64| {
        let pool = pool.clone();
        async move {
            sqlx::query_scalar::<_, chrono::DateTime<chrono::Utc>>(
                "SELECT schedule_start FROM ducklake_files_scheduled_for_deletion WHERE catalog_id = $1",
            )
            .bind(cat)
            .fetch_one(&pool)
            .await
            .unwrap()
        }
    };
    assert_eq!(scheduled(cat_a).await, 1, "A scheduled f1");
    let before = schedule_start(cat_a).await;

    let os: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
    // Dry run and real run alike leave f1 alone while B's reference stands.
    let would = cleanup_old_files_in_catalog(&mgr, "cat_a", os.clone(), CleanupCriteria::All, true)
        .await
        .unwrap();
    assert!(
        would.is_empty(),
        "dry run must not list a referenced file: {would:?}"
    );
    let deleted =
        cleanup_old_files_in_catalog(&mgr, "cat_a", os.clone(), CleanupCriteria::All, false)
            .await
            .unwrap();
    assert!(
        deleted.is_empty(),
        "referenced file not deleted: {deleted:?}"
    );
    assert!(
        table_dir.join("f1.parquet").exists(),
        "f1 survives while B references it"
    );
    assert_eq!(scheduled(cat_a).await, 1, "f1 stays scheduled for later");
    assert!(
        schedule_start(cat_a).await >= before,
        "a deferred row's schedule_start moves forward, not back"
    );

    // B lets go: the next cleanup reclaims f1 and only f1.
    mgr.drop_catalog("cat_b").await.unwrap();
    let deleted = cleanup_old_files_in_catalog(&mgr, "cat_a", os, CleanupCriteria::All, false)
        .await
        .unwrap();
    assert_eq!(deleted, vec![f1_abs]);
    assert!(!table_dir.join("f1.parquet").exists(), "f1 reclaimed");
    assert!(table_dir.join("f2.parquet").exists(), "live f2 untouched");
    assert_eq!(scheduled(cat_a).await, 0);
}

/// A store that v0.8.0 bootstrapped keeps its references through the upgrade, and
/// stays safe to roll back to v0.8.0.
///
/// v0.8.0 recorded a reference as an `owner_catalog_id` column on the file
/// tables. While a store still has that column, a reference that exists only there
/// (one a v0.8.0 process registered) must still defer the owner's cleanup, the
/// bootstrap must copy it into the reference table, and a new reference must be
/// written to the column too, so a rolled-back v0.8.0 sees it.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_v0_8_store_keeps_its_references_and_its_ownership_column() {
    use datafusion_ducklake::maintenance::{
        CleanupCriteria, ExpireCriteria, cleanup_old_files_in_catalog,
    };
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use datafusion_ducklake::path_resolver::{join_paths, parse_object_store_url};
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    // The v0.8.0 shape of the file tables.
    for stmt in [
        "ALTER TABLE ducklake_data_file ADD COLUMN owner_catalog_id BIGINT",
        "ALTER TABLE ducklake_delete_file ADD COLUMN owner_catalog_id BIGINT",
        "CREATE INDEX idx_data_file_owner_catalog
         ON ducklake_data_file(path) WHERE owner_catalog_id IS NOT NULL",
        "CREATE INDEX idx_delete_file_owner_catalog
         ON ducklake_delete_file(path) WHERE owner_catalog_id IS NOT NULL",
    ] {
        sqlx::query(AssertSqlSafe(stmt))
            .execute(&pool)
            .await
            .unwrap();
    }
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    let data_str = data.to_str().unwrap().to_string();
    wa.set_data_path(&data_str).unwrap();
    wb.set_data_path(&data_str).unwrap();

    // A: f1 then f2, so expiring the first snapshot schedules f1.
    let table_dir = data.join(format!("cat_{cat_a}")).join("public").join("t");
    std::fs::create_dir_all(&table_dir).unwrap();
    std::fs::write(table_dir.join("f1.parquet"), b"f1").unwrap();
    std::fs::write(table_dir.join("f2.parquet"), b"f2").unwrap();
    let a1 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    let snap1 = wa
        .register_data_file(
            a1.table_id,
            "public",
            "t",
            a1.snapshot_id,
            &DataFileInfo::new("f1.parquet", 2, 5),
            WriteMode::Replace,
            a1.base_snapshot_id,
            &cols(),
            &a1.column_ids,
        )
        .unwrap()
        .snapshot_id;
    let a2 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        a2.table_id,
        "public",
        "t",
        a2.snapshot_id,
        &DataFileInfo::new("f2.parquet", 2, 5),
        WriteMode::Replace,
        a2.base_snapshot_id,
        &cols(),
        &a2.column_ids,
    )
    .unwrap();

    // B references f1. Registration writes both records while the column exists.
    let (_, base) = parse_object_store_url(&data_str).unwrap();
    let f1_abs = join_paths(&base, &format!("cat_{cat_a}/public/t/f1.parquet")).unwrap();
    let b1 = wb
        .register_existing_data_file(
            "public",
            "t",
            &cols(),
            &a1.column_ids,
            &DataFileInfo::new(f1_abs.clone(), 2, 5)
                .with_absolute_path()
                .with_owner_catalog(cat_a),
            WriteMode::Replace,
        )
        .unwrap();
    let column_owner: Option<i64> =
        sqlx::query_scalar("SELECT owner_catalog_id FROM ducklake_data_file WHERE table_id = $1")
            .bind(b1.table_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(
        column_owner,
        Some(cat_a),
        "a rolled-back v0.8.0 reads only the column, so it must be written too"
    );

    // Make it a reference only v0.8.0 knows about: column set, no reference row.
    sqlx::query("DELETE FROM ducklake_catalog_data_file_reference")
        .execute(&pool)
        .await
        .unwrap();
    assert!(
        mgr.has_live_references().await.unwrap(),
        "a reference held only in the v0.8.0 column is still a reference"
    );
    assert_eq!(
        mgr.table_file_owners(cat_b, b1.table_id)
            .await
            .unwrap()
            .data_files
            .into_values()
            .collect::<Vec<_>>(),
        vec![cat_a]
    );

    mgr.expire_snapshots_in_catalog("cat_a", ExpireCriteria::Versions(vec![snap1]))
        .await
        .unwrap();
    let os: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
    let deleted =
        cleanup_old_files_in_catalog(&mgr, "cat_a", os.clone(), CleanupCriteria::All, false)
            .await
            .unwrap();
    assert!(
        deleted.is_empty() && table_dir.join("f1.parquet").exists(),
        "a reference held only in the v0.8.0 column must still defer the owner: {deleted:?}"
    );

    // Migrating copies it into the reference table and leaves the column.
    migrate_as_an_earlier_release(&pool).await;
    let copied: Option<i64> = sqlx::query_scalar(
        "SELECT r.owner_catalog_id FROM ducklake_catalog_data_file_reference r
         JOIN ducklake_data_file df ON df.data_file_id = r.data_file_id
         WHERE df.table_id = $1",
    )
    .bind(b1.table_id)
    .fetch_optional(&pool)
    .await
    .unwrap();
    assert_eq!(
        copied,
        Some(cat_a),
        "the bootstrap copies the v0.8.0 reference"
    );
    let column_kept: bool = sqlx::query_scalar(
        "SELECT EXISTS (SELECT 1 FROM information_schema.columns
                        WHERE table_schema = current_schema()
                          AND table_name = 'ducklake_data_file'
                          AND column_name = 'owner_catalog_id')",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(
        column_kept,
        "the column stays until a later release drops it"
    );

    // B lets go: the owner reclaims f1.
    mgr.drop_catalog("cat_b").await.unwrap();
    let deleted = cleanup_old_files_in_catalog(&mgr, "cat_a", os, CleanupCriteria::All, false)
        .await
        .unwrap();
    assert_eq!(deleted, vec![f1_abs]);
    let dangling: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_catalog_data_file_reference")
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(
        dangling, 0,
        "drop_catalog removes the dropped catalog's references"
    );
}

/// `table_file_owners` reports the owning catalog of every file row, and
/// `has_live_references` sees a live reference, on a store without the v0.8.0
/// ownership column.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn table_file_owners_reports_owned_and_referenced_files() {
    use datafusion_ducklake::metadata_writer::{DataFileInfo, DeleteFileInfo};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let source = mgr.create_catalog("source").await.unwrap();
    let fork = mgr.create_catalog("fork").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), fork)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let ids = vec![1_i64, 2_i64];
    assert!(!mgr.has_live_references().await.unwrap(), "empty store");

    let own = w
        .register_existing_data_file(
            "public",
            "t",
            &cols(),
            &ids,
            &DataFileInfo::new("own.parquet", 8, 1),
            WriteMode::Append,
        )
        .unwrap();
    assert!(
        !mgr.has_live_references().await.unwrap(),
        "an owned file is not a reference"
    );
    w.register_existing_data_file_with_delete(
        "public",
        "t",
        &cols(),
        &ids,
        &DataFileInfo::new("/src/f.parquet", 8, 1)
            .with_absolute_path()
            .with_owner_catalog(source),
        Some(
            &DeleteFileInfo::new("/src/d.parquet", 4, 1)
                .with_absolute_path()
                .with_owner_catalog(source),
        ),
        WriteMode::Append,
    )
    .unwrap();
    assert!(mgr.has_live_references().await.unwrap());

    let owners = mgr.table_file_owners(fork, own.table_id).await.unwrap();
    let mut data: Vec<i64> = owners.data_files.values().copied().collect();
    data.sort();
    let mut expected = vec![fork, source];
    expected.sort();
    assert_eq!(
        data, expected,
        "one owned file, one reference to the source"
    );
    assert_eq!(
        owners.delete_files.values().copied().collect::<Vec<_>>(),
        vec![source]
    );
    assert!(
        mgr.table_file_owners(source, own.table_id)
            .await
            .unwrap()
            .data_files
            .is_empty(),
        "scoped to the catalog that holds the rows"
    );
}

/// The same guard honours an absolute-path *delete-file* row: a referenced
/// positional delete file is kept while any catalog still points at it.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn cleanup_in_catalog_honours_absolute_delete_file_references() {
    use datafusion_ducklake::maintenance::{
        CleanupCriteria, ExpireCriteria, cleanup_old_files_in_catalog,
    };
    use datafusion_ducklake::metadata_writer::{DataFileInfo, DeleteFileInfo};
    use datafusion_ducklake::path_resolver::{join_paths, parse_object_store_url};
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    let data_str = data.to_str().unwrap().to_string();
    wa.set_data_path(&data_str).unwrap();
    wb.set_data_path(&data_str).unwrap();

    // A: f1 then f2. f1 will be retired and scheduled; B will name it as the
    // delete file of its own reference to f2 (the shape of the guard, not of a
    // real fork — the guard only compares paths).
    let table_dir = data.join(format!("cat_{cat_a}")).join("public").join("t");
    std::fs::create_dir_all(&table_dir).unwrap();
    std::fs::write(table_dir.join("f1.parquet"), b"f1").unwrap();
    std::fs::write(table_dir.join("f2.parquet"), b"f2").unwrap();
    let a1 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    let snap1 = wa
        .register_data_file(
            a1.table_id,
            "public",
            "t",
            a1.snapshot_id,
            &DataFileInfo::new("f1.parquet", 2, 5),
            WriteMode::Replace,
            a1.base_snapshot_id,
            &cols(),
            &a1.column_ids,
        )
        .unwrap()
        .snapshot_id;
    let a2 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        a2.table_id,
        "public",
        "t",
        a2.snapshot_id,
        &DataFileInfo::new("f2.parquet", 2, 5),
        WriteMode::Replace,
        a2.base_snapshot_id,
        &cols(),
        &a2.column_ids,
    )
    .unwrap();

    let (_, base) = parse_object_store_url(&data_str).unwrap();
    let f1_abs = join_paths(&base, &format!("cat_{cat_a}/public/t/f1.parquet")).unwrap();
    let f2_abs = join_paths(&base, &format!("cat_{cat_a}/public/t/f2.parquet")).unwrap();
    wb.register_existing_data_file_with_delete(
        "public",
        "t",
        &cols(),
        &a1.column_ids,
        &DataFileInfo::new(f2_abs, 2, 5)
            .with_absolute_path()
            .with_owner_catalog(cat_a),
        Some(
            &DeleteFileInfo::new(f1_abs.clone(), 2, 1)
                .with_absolute_path()
                .with_owner_catalog(cat_a),
        ),
        WriteMode::Replace,
    )
    .unwrap();

    mgr.expire_snapshots_in_catalog("cat_a", ExpireCriteria::Versions(vec![snap1]))
        .await
        .unwrap();
    let os: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
    let deleted =
        cleanup_old_files_in_catalog(&mgr, "cat_a", os.clone(), CleanupCriteria::All, false)
            .await
            .unwrap();
    assert!(
        deleted.is_empty(),
        "a delete-file reference protects the object too: {deleted:?}"
    );
    assert!(table_dir.join("f1.parquet").exists());

    mgr.drop_catalog("cat_b").await.unwrap();
    let deleted = cleanup_old_files_in_catalog(&mgr, "cat_a", os, CleanupCriteria::All, false)
        .await
        .unwrap();
    assert_eq!(deleted, vec![f1_abs]);
    assert!(!table_dir.join("f1.parquet").exists());
}

/// `register_existing_data_file_with_delete` inserts the delete row in the same
/// commit, hanging off the freshly assigned data file, with the caller's path
/// stored as given (absolute here) and its count.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_file_with_delete_attaches_an_absolute_reference_delete_row() {
    use datafusion_ducklake::metadata_writer::{DataFileInfo, DeleteFileInfo};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("pg_ref_delete").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();

    let ids = vec![100_i64, 200_i64];
    let out = w
        .register_existing_data_file_with_delete(
            "public",
            "orders",
            &cols(),
            &ids,
            &DataFileInfo::new("/data/cat_9/public/orders/f1.parquet", 1024, 3)
                .with_absolute_path()
                .with_owner_catalog(9)
                .with_footer_size(77),
            Some(
                &DeleteFileInfo::new("/data/cat_9/public/orders/d1.parquet", 64, 1)
                    .with_absolute_path()
                    .with_owner_catalog(9)
                    .with_footer_size(33),
            ),
            WriteMode::Replace,
        )
        .unwrap();

    let (data_file_id, data_path, data_rel, footer): (i64, String, bool, Option<i64>) =
        sqlx::query_as(
            "SELECT data_file_id, path, path_is_relative, footer_size
             FROM ducklake_data_file WHERE table_id = $1",
        )
        .bind(out.table_id)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(data_path, "/data/cat_9/public/orders/f1.parquet");
    assert!(!data_rel, "data file stored as a reference");
    assert_eq!(footer, Some(77));

    let (del_data_file_id, del_path, del_rel, del_footer, del_count, del_begin): (
        i64,
        String,
        bool,
        Option<i64>,
        i64,
        i64,
    ) = sqlx::query_as(
        "SELECT data_file_id, path, path_is_relative, footer_size, delete_count, begin_snapshot
         FROM ducklake_delete_file WHERE table_id = $1",
    )
    .bind(out.table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        del_data_file_id, data_file_id,
        "hangs off the new data file"
    );
    assert_eq!(del_path, "/data/cat_9/public/orders/d1.parquet");
    assert!(!del_rel, "delete file stored as a reference");
    assert_eq!(del_footer, Some(33));
    assert_eq!(del_count, 1);
    assert_eq!(del_begin, out.snapshot_id, "same commit, same snapshot");

    // The no-delete shorthand still works and attaches nothing.
    let out2 = w
        .register_existing_data_file(
            "public",
            "orders",
            &cols(),
            &ids,
            &DataFileInfo::new("/data/cat_9/public/orders/f2.parquet", 512, 2)
                .with_absolute_path()
                .with_owner_catalog(9),
            WriteMode::Append,
        )
        .unwrap();
    assert_eq!(out2.table_id, out.table_id);
    let delete_rows: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_delete_file WHERE table_id = $1")
            .bind(out.table_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(delete_rows, 1);
}

/// File ownership stays out of the file tables. A fresh bootstrap gives
/// `ducklake_data_file` and `ducklake_delete_file` only their DuckLake columns, and
/// records references in this layout's own tables instead.
///
/// The allow-lists are the DuckLake column sets for these tables. The multicatalog
/// layout may omit one of them but must not add a column of its own.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn initialize_multicatalog_schema_keeps_ownership_off_the_file_tables() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let ducklake_columns: [(&str, &[&str]); 2] = [
        (
            "ducklake_data_file",
            &[
                "data_file_id",
                "table_id",
                "begin_snapshot",
                "end_snapshot",
                "file_order",
                "path",
                "path_is_relative",
                "file_format",
                "record_count",
                "file_size_bytes",
                "footer_size",
                "row_id_start",
                "partition_id",
                "encryption_key",
                "mapping_id",
                "partial_max",
                "row_group_count",
            ],
        ),
        (
            "ducklake_delete_file",
            &[
                "delete_file_id",
                "table_id",
                "begin_snapshot",
                "end_snapshot",
                "data_file_id",
                "path",
                "path_is_relative",
                "format",
                "delete_count",
                "file_size_bytes",
                "footer_size",
                "encryption_key",
                "partial_max",
                "row_group_count",
            ],
        ),
    ];
    let columns = |table: &'static str| {
        let pool = pool.clone();
        async move {
            sqlx::query_scalar::<_, String>(
                "SELECT column_name::text FROM information_schema.columns
                 WHERE table_schema = current_schema() AND table_name = $1",
            )
            .bind(table)
            .fetch_all(&pool)
            .await
            .unwrap()
        }
    };
    for (table, allowed) in ducklake_columns {
        let extra: Vec<String> = columns(table)
            .await
            .into_iter()
            .filter(|c| !allowed.contains(&c.as_str()))
            .collect();
        assert!(
            extra.is_empty(),
            "{table} carries columns DuckLake does not define: {extra:?}"
        );
    }
    for table in ["ducklake_catalog_data_file_reference", "ducklake_catalog_delete_file_reference"]
    {
        assert!(
            !columns(table).await.is_empty(),
            "{table} must be created by the bootstrap"
        );
    }
    let stale_indexes: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM pg_indexes WHERE indexname = ANY($1)")
            .bind(
                &[
                    "idx_data_file_absolute_path",
                    "idx_delete_file_absolute_path",
                    "idx_data_file_owner_catalog",
                    "idx_delete_file_owner_catalog",
                ][..],
            )
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(
        stale_indexes, 0,
        "a fresh store has no ownership index on the file tables"
    );
    // Idempotent: a second bootstrap is a no-op.
    initialize_multicatalog_schema(&pool).await.unwrap();
}

/// The fail-closed ownership guard: a scheduled ABSOLUTE row naming an object outside
/// the cleaning catalog's own `cat_{id}/` layout is never deleted, however unreferenced
/// it looks.
///
/// Such a row has no `scheduled_by_owner`, which is what marks it as predating the
/// ownership rule and so unverifiable.
///
/// This is the mixed-version case. A build without the ownership rule scheduled every
/// dead row including references, so a fork's catalog can hold a scheduled row naming
/// the source's live object. The reference row that would have protected it is already
/// gone (the same expire deleted it), and the source's own row is relative, so the
/// reference check alone finds nothing and would delete another catalog's live file.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn cleanup_refuses_a_scheduled_path_outside_the_catalogs_own_layout() {
    use datafusion_ducklake::maintenance::{CleanupCriteria, cleanup_old_files_in_catalog};
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    let data_str = data.to_str().unwrap().to_string();
    for (cat, name) in [(cat_a, "cat_a"), (cat_b, "cat_b")] {
        let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
            .await
            .unwrap();
        w.set_data_path(&data_str).unwrap();
        let _ = name;
    }

    // A owns a live object. Nothing references it; A's own row is relative.
    let a_dir = data.join(format!("cat_{cat_a}")).join("public").join("t");
    std::fs::create_dir_all(&a_dir).unwrap();
    std::fs::write(a_dir.join("live.parquet"), b"live").unwrap();

    // B holds a poison scheduled row: absolute, naming A's object. Inserted directly,
    // because the current code never writes one — only an older build did.
    let poison = format!("{}/cat_{}/public/t/live.parquet", data.display(), cat_a);
    sqlx::query(
        "INSERT INTO ducklake_files_scheduled_for_deletion
             (catalog_id, data_file_id, path, path_is_relative, schedule_start)
         VALUES ($1, 1, $2, FALSE, NOW())",
    )
    .bind(cat_b)
    .bind(&poison)
    .execute(&pool)
    .await
    .unwrap();

    let os: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
    let deleted = cleanup_old_files_in_catalog(&mgr, "cat_b", os, CleanupCriteria::All, false)
        .await
        .unwrap();

    assert!(
        deleted.is_empty(),
        "B must not reclaim an object outside its own layout: {deleted:?}"
    );
    assert!(
        a_dir.join("live.parquet").exists(),
        "A's live object survives B's cleanup"
    );
    let still_scheduled: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion WHERE catalog_id = $1",
    )
    .bind(cat_b)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        still_scheduled, 1,
        "the refused row is left in place rather than silently dropped"
    );
}

/// Reclaiming one file must not erase a deferred row that merely shares its id.
///
/// `data_file_id` and `delete_file_id` are independent identity sequences whose values
/// both land in the scheduled table's `data_file_id` column, so a collision is routine.
/// Deferral splits one sweep's rows into kept and deferred, so removing bookkeeping by
/// id would let the reclaimed row take the deferred one with it — losing the owner's
/// only record that the shared object is still meant to be reclaimed.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn reclaiming_a_file_keeps_a_deferred_row_that_shares_its_id() {
    use datafusion_ducklake::maintenance::{CleanupCriteria, cleanup_old_files_in_catalog};
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    let data_str = data.to_str().unwrap().to_string();
    wa.set_data_path(&data_str).unwrap();
    wb.set_data_path(&data_str).unwrap();

    let a_dir = data.join(format!("cat_{cat_a}")).join("public").join("t");
    std::fs::create_dir_all(&a_dir).unwrap();
    std::fs::write(a_dir.join("shared.parquet"), b"shared").unwrap();
    std::fs::write(a_dir.join("solo.parquet"), b"solo").unwrap();

    let shared_abs = format!("{}/cat_{}/public/t/shared.parquet", data.display(), cat_a);
    let solo_rel = "cat_".to_string() + &cat_a.to_string() + "/public/t/solo.parquet";

    // B references the shared object, so A's scheduled row for it must be deferred.
    let ids = vec![1_i64, 2_i64];
    wb.register_existing_data_file(
        "public",
        "t",
        &cols(),
        &ids,
        &DataFileInfo::new(shared_abs.clone(), 6, 1)
            .with_absolute_path()
            .with_owner_catalog(cat_a),
        WriteMode::Replace,
    )
    .unwrap();

    // Two scheduled rows in A colliding on id 7: the shared one (deferred) and a solo
    // one (reclaimed). Inserted directly so the collision is exact and deliberate.
    for (path, rel) in [(shared_abs.as_str(), false), (solo_rel.as_str(), true)] {
        sqlx::query(
            "INSERT INTO ducklake_files_scheduled_for_deletion
                 (catalog_id, data_file_id, path, path_is_relative, schedule_start,
                  scheduled_by_owner)
             VALUES ($1, 7, $2, $3, NOW(), TRUE)",
        )
        .bind(cat_a)
        .bind(path)
        .bind(rel)
        .execute(&pool)
        .await
        .unwrap();
    }

    let os: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
    let deleted = cleanup_old_files_in_catalog(&mgr, "cat_a", os, CleanupCriteria::All, false)
        .await
        .unwrap();

    assert_eq!(
        deleted.len(),
        1,
        "only the unreferenced file is reclaimed: {deleted:?}"
    );
    assert!(deleted[0].ends_with("solo.parquet"), "{deleted:?}");
    assert!(!a_dir.join("solo.parquet").exists(), "solo reclaimed");
    assert!(
        a_dir.join("shared.parquet").exists(),
        "the referenced object survives"
    );

    let remaining: Vec<String> = sqlx::query_scalar(
        "SELECT path FROM ducklake_files_scheduled_for_deletion WHERE catalog_id = $1",
    )
    .bind(cat_a)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        remaining,
        vec![shared_abs],
        "the deferred row survives its id-twin's reclamation"
    );
}

/// A reference spelled differently from the scheduled row still protects its object.
///
/// The two sides of "does any catalog reference this" are written by different code and
/// need not agree on spelling: a doubled separator names the same object key and reads
/// identically. Selecting reference rows by string equality against a probe built from
/// the scheduled side would return only the spellings that side guessed, and a reference
/// that does not come back is indistinguishable from one that does not exist.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn cleanup_honours_a_reference_spelled_differently_from_the_scheduled_row() {
    use datafusion_ducklake::maintenance::{
        CleanupCriteria, ExpireCriteria, cleanup_old_files_in_catalog,
    };
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    let data_str = data.to_str().unwrap().to_string();
    wa.set_data_path(&data_str).unwrap();
    wb.set_data_path(&data_str).unwrap();

    let a_dir = data.join(format!("cat_{cat_a}")).join("public").join("t");
    std::fs::create_dir_all(&a_dir).unwrap();
    std::fs::write(a_dir.join("f1.parquet"), b"f1").unwrap();
    std::fs::write(a_dir.join("f2.parquet"), b"f2").unwrap();

    // A owns f1 then supersedes it with f2, so f1 is retired and scheduled.
    let a1 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    let snap1 = wa
        .register_data_file(
            a1.table_id,
            "public",
            "t",
            a1.snapshot_id,
            &DataFileInfo::new("f1.parquet", 2, 5),
            WriteMode::Replace,
            a1.base_snapshot_id,
            &cols(),
            &a1.column_ids,
        )
        .unwrap()
        .snapshot_id;
    let a2 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        a2.table_id,
        "public",
        "t",
        a2.snapshot_id,
        &DataFileInfo::new("f2.parquet", 2, 5),
        WriteMode::Replace,
        a2.base_snapshot_id,
        &cols(),
        &a2.column_ids,
    )
    .unwrap();

    // B references f1 with a DOUBLED separator. Same object, different spelling.
    let odd = format!("{}/cat_{}/public//t/f1.parquet", data.display(), cat_a);
    let plain = format!("{}/cat_{}/public/t/f1.parquet", data.display(), cat_a);
    assert_eq!(
        object_store::path::Path::from(odd.trim_start_matches('/')),
        object_store::path::Path::from(plain.trim_start_matches('/')),
        "the two spellings must name one object, or this test proves nothing"
    );
    wb.register_existing_data_file(
        "public",
        "t",
        &cols(),
        &a1.column_ids,
        &DataFileInfo::new(odd, 2, 5)
            .with_absolute_path()
            .with_owner_catalog(cat_a),
        WriteMode::Replace,
    )
    .unwrap();

    mgr.expire_snapshots_in_catalog("cat_a", ExpireCriteria::Versions(vec![snap1]))
        .await
        .unwrap();
    let os: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
    let deleted = cleanup_old_files_in_catalog(&mgr, "cat_a", os, CleanupCriteria::All, false)
        .await
        .unwrap();

    assert!(
        deleted.is_empty(),
        "a differently spelled reference still protects f1: {deleted:?}"
    );
    assert!(
        a_dir.join("f1.parquet").exists(),
        "f1 is referenced by cat_b and must survive cat_a's cleanup"
    );
    assert!(
        a_dir.join("f2.parquet").exists(),
        "the live file is untouched"
    );
}

/// The orphan sweep protects a reference held by a catalog on a different `data_path`.
///
/// A referrer is not constrained to share its owner's root. Scoping the sweep's
/// reference set to the swept group alone would make such a row invisible and reclaim a
/// file that catalog is reading.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn orphan_sweep_honours_a_reference_from_a_catalog_on_a_sibling_data_path() {
    use datafusion_ducklake::maintenance::{CleanupCriteria, delete_orphaned_files_in_data_path};
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();

    // Two SIBLING roots, neither nested in the other.
    let temp = TempDir::new().unwrap();
    let root_a = temp.path().join("root_a");
    let root_b = temp.path().join("root_b");
    std::fs::create_dir_all(&root_a).unwrap();
    std::fs::create_dir_all(&root_b).unwrap();
    wa.set_data_path(root_a.to_str().unwrap()).unwrap();
    wb.set_data_path(root_b.to_str().unwrap()).unwrap();

    // An object under A's root, referenced by B, whose catalog rows no longer exist in
    // A (as after a drop) — exactly what the orphan sweep is there to reclaim, except
    // that B still reads it.
    let a_dir = root_a.join(format!("cat_{cat_a}")).join("public").join("t");
    std::fs::create_dir_all(&a_dir).unwrap();
    std::fs::write(a_dir.join("shared.parquet"), b"shared").unwrap();
    std::fs::write(a_dir.join("stray.parquet"), b"stray").unwrap();

    let shared = format!("{}/cat_{}/public/t/shared.parquet", root_a.display(), cat_a);
    wb.register_existing_data_file(
        "public",
        "t",
        &cols(),
        &[1_i64, 2_i64],
        &DataFileInfo::new(shared, 6, 1)
            .with_absolute_path()
            .with_owner_catalog(cat_a),
        WriteMode::Replace,
    )
    .unwrap();

    let os: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
    let deleted = delete_orphaned_files_in_data_path(
        &mgr,
        root_a.to_str().unwrap(),
        os,
        CleanupCriteria::All,
        false,
    )
    .await
    .unwrap();

    assert_eq!(
        deleted.len(),
        1,
        "only the genuine orphan is reclaimed: {deleted:?}"
    );
    assert!(deleted[0].ends_with("stray.parquet"), "{deleted:?}");
    assert!(
        a_dir.join("shared.parquet").exists(),
        "a reference from a sibling root still protects the object"
    );
    assert!(!a_dir.join("stray.parquet").exists(), "the orphan is gone");
}

/// A catalog's OWN file written outside `data_path` — what `begin_write_to_path`
/// produces — is reclaimed by expire + cleanup.
///
/// Such a row is spelled absolutely, which is the same flag a cross-catalog
/// reference carries, so an ownership rule that reads relativity classifies the
/// file as someone else's: expire drops the row without scheduling the object,
/// cleanup therefore never sees it, and the orphan sweep cannot reach it either
/// because it lists only under `data_path`. The object leaks with nothing left in
/// the catalog naming it.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn cleanup_reclaims_an_owned_absolute_file_written_outside_data_path() {
    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::Schema;
    use arrow::record_batch::RecordBatch;
    use datafusion_ducklake::maintenance::{
        CleanupCriteria, ExpireCriteria, cleanup_old_files_in_catalog,
        delete_orphaned_files_multicatalog,
    };
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();

    // `outside` is a sibling of `data`, so nothing under it is ever listed by a
    // sweep of the catalog's data path.
    let root = TempDir::new().unwrap();
    let data = root.path().join("data");
    let outside = root.path().join("outside");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    let data_str = data.to_str().unwrap().to_string();
    writer.set_data_path(&data_str).unwrap();

    let object_store: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
    let arrow_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![Arc::new(Int64Array::from(vec![1])), Arc::new(StringArray::from(vec![Some("x")]))],
    )
    .unwrap();

    let table_writer =
        DuckLakeTableWriter::new(Arc::new(writer), Arc::clone(&object_store)).unwrap();

    // Generation 1 lands outside data_path, under a caller-chosen name.
    let mut session = table_writer
        .begin_write_to_path(
            "public",
            "t",
            &arrow_schema,
            outside.to_str().unwrap(),
            "own.parquet".to_string(),
            WriteMode::Replace,
        )
        .unwrap();
    session.write_batch(&batch).unwrap();
    let first = session.finish().await.unwrap();
    let own_file = outside.join("own.parquet");
    assert!(
        own_file.exists(),
        "generation 1 was written outside data_path"
    );

    // The row is this catalog's own, spelled absolutely.
    let (path, is_relative): (String, bool) = sqlx::query_as(
        "SELECT path, path_is_relative FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(
        !is_relative,
        "begin_write_to_path registers an absolute path"
    );
    assert_eq!(path, own_file.to_str().unwrap());

    // Generation 2 supersedes it, back under the catalog's own layout.
    table_writer
        .write_table("public", "t", std::slice::from_ref(&batch))
        .await
        .unwrap();

    // Expire generation 1: the row goes, and the object it named must be queued.
    let expired = mgr
        .expire_snapshots_in_catalog("cat_a", ExpireCriteria::Versions(vec![first.snapshot_id]))
        .await
        .unwrap();
    assert_eq!(expired.len(), 1);
    let scheduled: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion WHERE catalog_id = $1",
    )
    .bind(cat_a)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        scheduled, 1,
        "expire must schedule a file this catalog owns, however its path is spelled"
    );

    // Cleanup reclaims it.
    let deleted = cleanup_old_files_in_catalog(
        &mgr,
        "cat_a",
        Arc::clone(&object_store),
        CleanupCriteria::All,
        false,
    )
    .await
    .unwrap();
    assert_eq!(deleted, vec![own_file.to_str().unwrap().to_string()]);

    // Nothing else can reach it: the orphan sweep lists only under data_path.
    delete_orphaned_files_multicatalog(&mgr, object_store, CleanupCriteria::All, false)
        .await
        .unwrap();
    assert!(
        !own_file.exists(),
        "a file this catalog owns leaked: nothing in the catalog names it and no \
         reclaim path reaches it"
    );
}

/// Bootstrapping a store written before file ownership was recorded leaves every
/// existing file row owned, adds `scheduled_by_owner`, and drops the old indexes.
///
/// The upgrade has to read the old rows correctly, not merely survive them. Before
/// ownership was recorded, an absolute path meant one thing — "my file, spelled
/// absolutely" — so no reference record, which is what every existing row gets, is
/// exactly that meaning carried forward. A row that came back as a *reference*
/// instead would lose its reclaim path, which is the defect the record fixes.
///
/// The fixture here can only produce owned rows, so this asserts one direction only.
/// The other direction — a row written while #309 was on `main`, where absolute DID
/// mean reference, and which this migration therefore also reads as owned — is
/// covered by
/// `cleanup_refuses_an_object_in_another_catalogs_layout_however_it_was_scheduled`.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn bootstrapping_a_pre_ownership_store_leaves_every_file_owned() {
    use datafusion_ducklake::maintenance::{
        CleanupCriteria, ExpireCriteria, cleanup_old_files_in_catalog,
    };
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let outside = temp.path().join("outside");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    wa.set_data_path(data.to_str().unwrap()).unwrap();

    // One generation outside data_path (absolute, owned), superseded by one inside.
    let own_file = outside.join("own.parquet");
    std::fs::write(&own_file, b"own").unwrap();
    let table_dir = data.join(format!("cat_{cat_a}")).join("public").join("t");
    std::fs::create_dir_all(&table_dir).unwrap();
    std::fs::write(table_dir.join("f2.parquet"), b"f2").unwrap();
    let g1 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    let snap1 = wa
        .register_data_file(
            g1.table_id,
            "public",
            "t",
            g1.snapshot_id,
            &DataFileInfo::new(own_file.to_str().unwrap(), 3, 5).with_absolute_path(),
            WriteMode::Replace,
            g1.base_snapshot_id,
            &cols(),
            &g1.column_ids,
        )
        .unwrap()
        .snapshot_id;
    let g2 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        g2.table_id,
        "public",
        "t",
        g2.snapshot_id,
        &DataFileInfo::new("f2.parquet", 2, 5),
        WriteMode::Replace,
        g2.base_snapshot_id,
        &cols(),
        &g2.column_ids,
    )
    .unwrap();

    // Rewind the store to the pre-ownership shape: no reference records, no
    // `scheduled_by_owner`, and the relativity-keyed indexes the reference lookup
    // used to be served by.
    for stmt in [
        "DROP TABLE ducklake_catalog_data_file_reference",
        "DROP TABLE ducklake_catalog_delete_file_reference",
        "ALTER TABLE ducklake_files_scheduled_for_deletion DROP COLUMN scheduled_by_owner",
        "CREATE INDEX idx_data_file_absolute_path
         ON ducklake_data_file(path) WHERE NOT path_is_relative",
        "CREATE INDEX idx_delete_file_absolute_path
         ON ducklake_delete_file(path) WHERE NOT path_is_relative",
    ] {
        sqlx::query(AssertSqlSafe(stmt))
            .execute(&pool)
            .await
            .unwrap();
    }

    // The migration, twice: it has to be idempotent.
    migrate_as_an_earlier_release(&pool).await;
    migrate_as_an_earlier_release(&pool).await;

    let unowned: i64 = sqlx::query_scalar(
        "SELECT (SELECT COUNT(*) FROM ducklake_catalog_data_file_reference)
              + (SELECT COUNT(*) FROM ducklake_catalog_delete_file_reference)",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        unowned, 0,
        "a row that predates the record is this catalog's own, not a reference"
    );
    let index_names: Vec<String> = sqlx::query_scalar(
        "SELECT indexname::text FROM pg_indexes
         WHERE indexname LIKE 'idx_%_file_%' ORDER BY indexname",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert!(
        !index_names.contains(&"idx_data_file_absolute_path".to_string())
            && !index_names.contains(&"idx_delete_file_absolute_path".to_string()),
        "the relativity-keyed indexes are dropped on upgrade: {index_names:?}"
    );

    // And the upgraded row keeps its reclaim path: scheduled, then deleted.
    mgr.expire_snapshots_in_catalog("cat_a", ExpireCriteria::Versions(vec![snap1]))
        .await
        .unwrap();
    let os: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
    let deleted = cleanup_old_files_in_catalog(&mgr, "cat_a", os, CleanupCriteria::All, false)
        .await
        .unwrap();
    assert_eq!(deleted, vec![own_file.to_str().unwrap().to_string()]);
    assert!(!own_file.exists(), "the upgraded row's object is reclaimed");
}

/// Both ways of getting ownership wrong are refused at registration.
///
/// Naming the registering catalog reads as "a reference to my own file", which nothing
/// reclaims: no catalog schedules a reference, and the cleanup that would have
/// reclaimed it is this very catalog, deferring against its own row.
///
/// A reference with a relative path is the worse one, because it deletes rather than
/// leaks: the owner's cleanup compares the stored path against its own resolved key,
/// a relative spelling never matches, and the owner reclaims the object while this row
/// still names it. Both are caught where the caller can still fix them.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn register_existing_data_file_rejects_malformed_ownership() {
    use datafusion_ducklake::metadata_writer::{DataFileInfo, DeleteFileInfo};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("self_owner").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let ids = vec![1_i64, 2_i64];

    let other = cat + 1000;
    for (case, file, delete, expected) in [
        (
            "data file naming its own catalog",
            DataFileInfo::new("/elsewhere/f1.parquet", 8, 1)
                .with_absolute_path()
                .with_owner_catalog(cat),
            None,
            "is this catalog",
        ),
        (
            "delete file naming its own catalog",
            DataFileInfo::new("/elsewhere/f2.parquet", 8, 1).with_absolute_path(),
            Some(
                DeleteFileInfo::new("/elsewhere/d2.parquet", 4, 1)
                    .with_absolute_path()
                    .with_owner_catalog(cat),
            ),
            "is this catalog",
        ),
        (
            "data file referencing another catalog with a relative path",
            DataFileInfo::new("f3.parquet", 8, 1).with_owner_catalog(other),
            None,
            "path is relative",
        ),
        (
            "delete file referencing another catalog with a relative path",
            DataFileInfo::new("/elsewhere/f4.parquet", 8, 1)
                .with_absolute_path()
                .with_owner_catalog(other),
            Some(DeleteFileInfo::new("d4.parquet", 4, 1).with_owner_catalog(other)),
            "path is relative",
        ),
    ] {
        let err = w
            .register_existing_data_file_with_delete(
                "public",
                "t",
                &cols(),
                &ids,
                &file,
                delete.as_ref(),
                WriteMode::Append,
            )
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(expected),
            "{case}: expected {expected:?}, got: {err}"
        );
    }

    // Nothing was committed by any attempt.
    let files: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_data_file")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(files, 0);
}

/// A reference row written before the ownership column existed must not let the
/// referring catalog reclaim the owner's live file.
///
/// The migration gives every pre-existing row no reference record, i.e. owned.
/// That is the right reading for a row written before #309, when an absolute path
/// meant only "spelled absolutely" — and the WRONG one for a row written while #309
/// was on `main`, where absolute genuinely meant reference. Such a row now reads as
/// the referring catalog's own, so its expire schedules the owner's object and
/// stamps the scheduled row as its own to reclaim.
///
/// The stamp is what makes this unrecoverable if the guard trusts it: the fail-closed
/// layout check that would refuse an object outside the cleaning catalog's `cat_{id}/`
/// is skipped precisely because the new code scheduled the row. So the guard must
/// refuse an object sitting in ANOTHER catalog's layout however the row was scheduled.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn cleanup_refuses_an_object_in_another_catalogs_layout_however_it_was_scheduled() {
    use datafusion_ducklake::maintenance::{
        CleanupCriteria, ExpireCriteria, cleanup_old_files_in_catalog,
    };
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use datafusion_ducklake::path_resolver::{join_paths, parse_object_store_url};
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let cat_b = mgr.create_catalog("cat_b").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let wb = PostgresMetadataWriter::with_pool(pool.clone(), cat_b)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    let data_str = data.to_str().unwrap().to_string();
    wa.set_data_path(&data_str).unwrap();
    wb.set_data_path(&data_str).unwrap();

    // A owns f1 and never retires it: it stays live for A's readers throughout.
    let a_dir = data.join(format!("cat_{cat_a}")).join("public").join("t");
    std::fs::create_dir_all(&a_dir).unwrap();
    std::fs::write(a_dir.join("f1.parquet"), b"f1").unwrap();
    let a1 = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        a1.table_id,
        "public",
        "t",
        a1.snapshot_id,
        &DataFileInfo::new("f1.parquet", 2, 5),
        WriteMode::Replace,
        a1.base_snapshot_id,
        &cols(),
        &a1.column_ids,
    )
    .unwrap();

    // B holds a #309-era reference to it. After the migration such a row is exactly
    // this: absolute path, no owner recorded. `with_absolute_path` alone reproduces
    // that shape without needing to rewind the schema.
    let (_, base) = parse_object_store_url(&data_str).unwrap();
    let f1_abs = join_paths(&base, &format!("cat_{cat_a}/public/t/f1.parquet")).unwrap();
    let b1 = wb
        .register_existing_data_file(
            "public",
            "t",
            &cols(),
            &a1.column_ids,
            &DataFileInfo::new(f1_abs.clone(), 2, 5).with_absolute_path(),
            WriteMode::Replace,
        )
        .unwrap();
    let owner: Option<i64> = sqlx::query_scalar(
        "SELECT r.owner_catalog_id FROM ducklake_data_file df
         LEFT JOIN ducklake_catalog_data_file_reference r ON r.data_file_id = df.data_file_id
         WHERE df.table_id = $1",
    )
    .bind(b1.table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        owner, None,
        "the fixture must be the post-migration shape, or this test proves nothing"
    );

    // B moves on to a file of its own, so the reference row dies in B and its expire
    // retires it.
    let b_dir = data.join(format!("cat_{cat_b}")).join("public").join("t");
    std::fs::create_dir_all(&b_dir).unwrap();
    std::fs::write(b_dir.join("b_own.parquet"), b"bb").unwrap();
    wb.register_existing_data_file(
        "public",
        "t",
        &cols(),
        &a1.column_ids,
        &DataFileInfo::new("b_own.parquet", 2, 5),
        WriteMode::Replace,
    )
    .unwrap();
    mgr.expire_snapshots_in_catalog("cat_b", ExpireCriteria::Versions(vec![b1.snapshot_id]))
        .await
        .unwrap();

    // Whatever B scheduled, cleanup must not delete an object under cat_a's layout.
    let os: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
    let deleted = cleanup_old_files_in_catalog(&mgr, "cat_b", os, CleanupCriteria::All, false)
        .await
        .unwrap();
    assert!(
        !deleted.contains(&f1_abs),
        "B reclaimed a file in cat_a's layout: {deleted:?}"
    );
    assert!(
        a_dir.join("f1.parquet").exists(),
        "A's live file was destroyed by B's cleanup"
    );
}

/// A catalog's own absolute-path file survives a sweep of its own root.
///
/// The cross-catalog arm of the sweep collects reference rows only, not every
/// absolutely-spelled row, so this is the claim that makes that narrowing sound: a
/// catalog's OWN absolute file is already reached by the scoped arms whenever its
/// catalog is in the swept group, because `PG_RESOLVED_PATH` short-circuits to the
/// stored path. Without that, narrowing the wider arm would hand the sweep a live
/// file to delete.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn orphan_sweep_keeps_a_catalogs_own_absolute_file_under_its_own_root() {
    use datafusion_ducklake::maintenance::{CleanupCriteria, delete_orphaned_files_in_data_path};
    use datafusion_ducklake::metadata_writer::DataFileInfo;
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat_a = mgr.create_catalog("cat_a").await.unwrap();
    let wa = PostgresMetadataWriter::with_pool(pool.clone(), cat_a)
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let root = temp.path().join("root");
    std::fs::create_dir_all(&root).unwrap();
    wa.set_data_path(root.to_str().unwrap()).unwrap();

    // One live file of A's own, registered with an ABSOLUTE path under A's own root,
    // and one genuine orphan beside it.
    let dir = root.join(format!("cat_{cat_a}")).join("public").join("t");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("mine.parquet"), b"mine").unwrap();
    std::fs::write(dir.join("stray.parquet"), b"stray").unwrap();
    let abs = dir.join("mine.parquet").to_str().unwrap().to_string();
    let setup = wa
        .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
        .unwrap();
    wa.register_data_file(
        setup.table_id,
        "public",
        "t",
        setup.snapshot_id,
        &DataFileInfo::new(abs, 4, 5).with_absolute_path(),
        WriteMode::Replace,
        setup.base_snapshot_id,
        &cols(),
        &setup.column_ids,
    )
    .unwrap();
    let owner: Option<i64> = sqlx::query_scalar(
        "SELECT r.owner_catalog_id FROM ducklake_data_file df
         LEFT JOIN ducklake_catalog_data_file_reference r ON r.data_file_id = df.data_file_id",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(owner, None, "A's own file, absolute but owned");

    let os: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
    let deleted = delete_orphaned_files_in_data_path(
        &mgr,
        root.to_str().unwrap(),
        os,
        CleanupCriteria::All,
        false,
    )
    .await
    .unwrap();

    assert!(
        dir.join("mine.parquet").exists(),
        "the sweep deleted a live file this catalog owns: {deleted:?}"
    );
    assert!(!dir.join("stray.parquet").exists(), "the orphan is gone");
}

// ---------------------------------------------------------------------------
// Read sessions
// ---------------------------------------------------------------------------

/// A catalog `session` holding table `public.t`, written as two Parquet files
/// with ids 1 to 5, and a second pool on the same database: `connections`
/// connections, giving up on a wait after two seconds. Returns the catalog id,
/// the second pool and the directory the files are in.
async fn session_fixture(pool: &PgPool, connections: u32) -> (i64, PgPool, tempfile::TempDir) {
    use arrow::array::Int64Array;
    use arrow::datatypes::Schema;
    use arrow::record_batch::RecordBatch;
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;

    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("session")
        .await
        .unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
        .await
        .unwrap()
        .with_data_inlining_row_limit(0);
    let temp = tempfile::TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());
    let table_writer = DuckLakeTableWriter::new(Arc::new(writer), store).unwrap();
    let schema = Arc::new(arrow::datatypes::Schema::new(vec![Field::new(
        "id",
        DataType::Int64,
        false,
    )]));
    let batch = |ids: Vec<i64>| {
        RecordBatch::try_new(
            Arc::clone(&schema) as Arc<Schema>,
            vec![Arc::new(Int64Array::from(ids))],
        )
        .unwrap()
    };
    table_writer
        .write_table("public", "t", &[batch(vec![1, 2, 3])])
        .await
        .unwrap();
    table_writer
        .append_table("public", "t", &[batch(vec![4, 5])])
        .await
        .unwrap();

    let small = PgPoolOptions::new()
        .max_connections(connections)
        .acquire_timeout(std::time::Duration::from_secs(2))
        .connect_with((*pool.connect_options()).clone())
        .await
        .unwrap();
    (catalog_id, small, temp)
}

/// One query's scans read the catalog on its read session alone. The test holds
/// the only other connection of a two-connection pool while the query plans and
/// runs, so a catalog read that went to the pool would wait out the pool's
/// two-second timeout and fail the query.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_query_reads_the_catalog_on_its_read_session_alone() {
    use arrow::array::Int64Array;
    use datafusion::catalog::CatalogProvider;
    use datafusion::prelude::SessionContext;
    use datafusion_ducklake::{DuckLakeCatalog, DuckLakeTable};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let (catalog_id, small, _data) = session_fixture(&pool, 2).await;
    let provider = MulticatalogProvider::with_pool_and_id(small.clone(), catalog_id)
        .await
        .unwrap();
    let head = provider.get_current_snapshot().unwrap();
    let catalog = DuckLakeCatalog::with_snapshot(Arc::new(provider.clone()), head).unwrap();
    let table = catalog
        .schema("public")
        .unwrap()
        .table("t")
        .await
        .unwrap()
        .unwrap();
    let table = table
        .downcast_ref::<DuckLakeTable>()
        .expect("a DuckLake table");

    let session = provider.begin_read_session().await.unwrap();
    let per_query =
        table.with_metadata_provider(Arc::new(provider.with_read_session(&session).unwrap()));
    let held = small.acquire().await.unwrap();

    let ctx = SessionContext::new();
    ctx.register_table("t", Arc::new(per_query)).unwrap();
    let batches = ctx
        .sql("SELECT id FROM t ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let ids: Vec<i64> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id is Int64")
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(ids, vec![1, 2, 3, 4, 5]);

    drop(held);
    session.end().await.unwrap();
    // Both connections are back in the pool.
    let _first = small.acquire().await.unwrap();
    let _second = small.acquire().await.unwrap();
}

/// A catalog `name` holding table `main.t`: ids 0 to 29 in three Parquet
/// files, ids 30 to 32 inlined, and inlined deletions of ids 0 to 7, all in
/// the first file. Returns the catalog id, its writer and the directory the
/// files are in.
async fn bound_compaction_fixture(
    pool: &PgPool,
    name: &str,
) -> (i64, Arc<PostgresMetadataWriter>, tempfile::TempDir) {
    use arrow::array::Int64Array;
    use arrow::datatypes::Schema;
    use arrow::record_batch::RecordBatch;
    use datafusion::prelude::SessionContext;
    use datafusion_ducklake::{DuckLakeCatalog, DuckLakeWriteOptions};
    use object_store::local::LocalFileSystem;

    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog(name)
        .await
        .unwrap();
    let writer = Arc::new(
        PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
            .await
            .unwrap()
            .with_data_inlining_row_limit(10),
    );
    let temp = tempfile::TempDir::new().unwrap();
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let rows = |ids: std::ops::Range<i64>| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter_values(ids))],
        )
        .unwrap()
    };
    let to_files = DuckLakeTableWriter::new(writer.clone(), Arc::new(LocalFileSystem::new()))
        .unwrap()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(0));
    to_files
        .write_table("main", "t", &[rows(0..10)])
        .await
        .unwrap();
    for ids in [10..20, 20..30] {
        to_files
            .append_table("main", "t", &[rows(ids)])
            .await
            .unwrap();
    }
    DuckLakeTableWriter::new(writer.clone(), Arc::new(LocalFileSystem::new()))
        .unwrap()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(10))
        .append_table("main", "t", &[rows(30..33)])
        .await
        .unwrap();

    let provider = MulticatalogProvider::with_pool_and_id(pool.clone(), catalog_id)
        .await
        .unwrap();
    let ctx = SessionContext::new();
    DuckLakeCatalog::register(
        &ctx,
        "lake",
        DuckLakeCatalog::with_writer(Arc::new(provider.clone()), writer.clone()).unwrap(),
    );
    ctx.sql("DELETE FROM lake.main.t WHERE id < 8")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let head = provider.get_current_snapshot().unwrap();
    let table = provider
        .get_table_by_name(
            provider
                .get_schema_by_name("main", head)
                .unwrap()
                .unwrap()
                .schema_id,
            "t",
            head,
        )
        .unwrap()
        .unwrap();
    assert!(
        !provider
            .get_inlined_deletes(table.table_id, head)
            .unwrap()
            .is_empty(),
        "the fixture's deletions are inlined"
    );
    (catalog_id, writer, temp)
}

/// A merge or rewrite of `main.t` of the catalog `catalog_id`, under
/// [`InlinedFlushPolicy::always`], through a table whose catalog reads run on
/// a read session (`bound`) that has already read the head, else through the
/// pool. Returns the result, then the live data files, the rows and their sum
/// as a provider of its own reads them afterwards.
async fn compact_bound_or_not(
    pool: &PgPool,
    catalog_id: i64,
    writer: Arc<PostgresMetadataWriter>,
    bound: bool,
    merge: bool,
) -> (datafusion_ducklake::CompactionResult, usize, i64, i64) {
    use arrow::array::Int64Array;
    use datafusion::catalog::CatalogProvider;
    use datafusion::prelude::SessionContext;
    use datafusion_ducklake::{
        DuckLakeCatalog, DuckLakeTable, DuckLakeWriteOptions, InlinedFlushPolicy, MergeOptions,
        RewriteOptions,
    };

    let provider = MulticatalogProvider::with_pool_and_id(pool.clone(), catalog_id)
        .await
        .unwrap();
    let session = provider.begin_read_session().await.unwrap();
    let reads: Arc<dyn MetadataProvider> = if bound {
        let bound = provider.with_read_session(&session).unwrap();
        bound.get_current_snapshot().unwrap();
        Arc::new(bound)
    } else {
        Arc::new(provider.clone())
    };
    let catalog = DuckLakeCatalog::with_writer(reads, writer)
        .unwrap()
        .with_write_options(
            DuckLakeWriteOptions::default().with_inlined_flush_policy(InlinedFlushPolicy::always()),
        );
    let table = catalog
        .schema("main")
        .unwrap()
        .table("t")
        .await
        .unwrap()
        .unwrap();
    let table = table
        .downcast_ref::<DuckLakeTable>()
        .expect("a DuckLake table");
    let state = SessionContext::new().state();
    let result = if merge {
        table
            .merge_adjacent_files(&state, MergeOptions::default())
            .await
    } else {
        table
            .rewrite_data_files(
                &state,
                RewriteOptions {
                    delete_threshold: 0.5,
                    data_file_ids: None,
                    sort: None,
                },
            )
            .await
    }
    .unwrap();
    session.end().await.unwrap();

    let fresh = MulticatalogProvider::with_pool_and_id(pool.clone(), catalog_id)
        .await
        .unwrap();
    let head = fresh.get_current_snapshot().unwrap();
    let schema_id = fresh
        .get_schema_by_name("main", head)
        .unwrap()
        .unwrap()
        .schema_id;
    let table_id = fresh
        .get_table_by_name(schema_id, "t", head)
        .unwrap()
        .unwrap()
        .table_id;
    let files = fresh
        .get_table_files_for_select(table_id, head)
        .unwrap()
        .len();
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(DuckLakeCatalog::new(fresh).unwrap()));
    let batches = ctx
        .sql("SELECT count(*), sum(id) FROM lake.main.t")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let value = |column: usize| {
        batches[0]
            .column(column)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("an Int64 aggregate")
            .value(0)
    };
    (result, files, value(0), value(1))
}

/// A writable table whose catalog reads run on a read session sees the
/// commits of its own writer: a merge or rewrite that flushes the table's
/// inlined data first then plans over the flushed files, as one through the
/// pool does. The writer commits on connections of its own, so a session that
/// read the head before the flush and kept reading that state would merge less
/// and see the rewrite's own flush as a conflict.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_session_bound_compaction_sees_its_own_flush() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    for merge in [true, false] {
        let mut outcomes = Vec::new();
        for bound in [false, true] {
            let name = format!("compaction_{merge}_{bound}");
            let (catalog_id, writer, _data) = bound_compaction_fixture(&pool, &name).await;
            outcomes.push(compact_bound_or_not(&pool, catalog_id, writer, bound, merge).await);
        }
        let (control, bound) = (&outcomes[0], &outcomes[1]);
        assert!(control.0.inlined_flush_snapshot.is_some(), "{control:?}");
        assert!(control.0.files_processed > 0, "{control:?}");
        assert_eq!(
            (control.2, control.3),
            (25, (8..33).sum::<i64>()),
            "{control:?}"
        );
        assert_eq!(
            (
                bound.0.files_processed,
                bound.0.files_created,
                bound.0.rows_written,
                bound.0.inlined_flush_snapshot.is_some(),
            ),
            (
                control.0.files_processed,
                control.0.files_created,
                control.0.rows_written,
                true,
            ),
            "merge: {merge}"
        );
        assert_eq!(
            (bound.1, bound.2, bound.3),
            (control.1, control.2, control.3),
            "merge: {merge}"
        );
    }
}

/// Every catalog read of a bound provider runs on the session's connection: on
/// a one-connection pool whose only connection the session holds, every one of
/// them still answers. A read that went to the pool would wait out the pool's
/// two-second timeout and fail. Once the session ends, the same provider reads
/// through the pool.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn every_catalog_read_runs_on_the_read_session() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let (catalog_id, small, _data) = session_fixture(&pool, 1).await;
    let provider = MulticatalogProvider::with_pool_and_id(small.clone(), catalog_id)
        .await
        .unwrap();
    let head = provider.get_current_snapshot().unwrap();
    let first = provider.list_snapshots().unwrap()[0].snapshot_id;

    let session = provider.begin_read_session().await.unwrap();
    let bound = provider.with_read_session(&session).unwrap();
    assert_eq!(bound.get_current_snapshot().unwrap(), head);
    bound.get_data_path().unwrap();
    bound.get_metadata_settings(None, None).unwrap();
    assert!(!bound.list_snapshots().unwrap().is_empty());
    bound.list_snapshot_changes().unwrap();
    bound.find_snapshot_by_commit_extra_info("none").unwrap();
    assert_eq!(bound.list_schemas(head).unwrap().len(), 1);
    let schema = bound.get_schema_by_name("public", head).unwrap().unwrap();
    assert_eq!(bound.list_tables(schema.schema_id, head).unwrap().len(), 1);
    bound.list_views(schema.schema_id, head).unwrap();
    let table = bound
        .get_table_by_name(schema.schema_id, "t", head)
        .unwrap()
        .unwrap();
    assert!(bound.table_exists(schema.schema_id, "t", head).unwrap());
    bound.get_view_by_name(schema.schema_id, "v", head).unwrap();
    bound
        .get_view_id_by_name(schema.schema_id, "v", head)
        .unwrap();
    let columns = bound.get_table_structure(table.table_id, head).unwrap();
    bound.get_table_fields(table.table_id, head).unwrap();
    assert_eq!(
        bound
            .get_table_files_for_select(table.table_id, head)
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        bound
            .get_table_file_metadata_page(table.table_id, head, None, 4096)
            .unwrap()
            .len(),
        2
    );
    bound.get_partition_spec(table.table_id, head).unwrap();
    bound.get_sort_spec(table.table_id, head).unwrap();
    bound.get_table_statistics(table.table_id, head).unwrap();
    bound
        .get_table_summary_statistics(table.table_id, head)
        .unwrap();
    assert!(
        bound
            .get_inlined_data(table.table_id, head, &columns)
            .unwrap()
            .is_empty()
    );
    assert!(
        bound
            .scan_inlined_data(table.table_id, head, &columns, None)
            .unwrap()
            .batches
            .is_empty()
    );
    assert!(
        bound
            .get_inlined_data_with_row_ids(table.table_id, head, &columns)
            .unwrap()
            .is_empty()
    );
    assert!(
        bound
            .get_inlined_deletes(table.table_id, head)
            .unwrap()
            .is_empty()
    );
    bound
        .get_tags(
            TagTarget::Object {
                object_type: TagObjectType::Table,
                object_id: table.table_id,
            },
            head,
        )
        .unwrap();
    assert_eq!(bound.list_all_tables(head).unwrap().len(), 1);
    bound.list_all_views(head).unwrap();
    assert_eq!(bound.list_all_columns(head).unwrap().len(), 1);
    bound.list_all_object_tags(head).unwrap();
    bound.list_all_column_tags(head).unwrap();
    assert_eq!(bound.list_all_files(head).unwrap().len(), 2);
    bound
        .get_data_files_added_between_snapshots(table.table_id, first, head)
        .unwrap();
    bound
        .get_delete_files_added_between_snapshots(table.table_id, first, head)
        .unwrap();
    // Not a pool timeout: the lookup ran, on the session, and found nothing.
    let missing = bound.get_name_mapping(i64::MAX).unwrap_err().to_string();
    assert!(missing.contains("does not exist"), "{missing}");

    session.end().await.unwrap();
    assert_eq!(bound.get_current_snapshot().unwrap(), head);
}

/// A whole query over a catalog built on a bound provider, from finding the
/// table to reading its files, reads the catalog on the session alone.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_query_over_a_bound_catalog_reads_on_the_session_alone() {
    use arrow::array::Int64Array;
    use datafusion::prelude::SessionContext;
    use datafusion_ducklake::DuckLakeCatalog;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let (catalog_id, small, _data) = session_fixture(&pool, 1).await;
    let provider = MulticatalogProvider::with_pool_and_id(small.clone(), catalog_id)
        .await
        .unwrap();
    let head = provider.get_current_snapshot().unwrap();

    let session = provider.begin_read_session().await.unwrap();
    let bound = provider.with_read_session(&session).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog(
        "lake",
        Arc::new(DuckLakeCatalog::with_snapshot(Arc::new(bound), head).unwrap()),
    );
    let batches = ctx
        .sql("SELECT count(*) FROM lake.public.t")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let count = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("count(*) is Int64")
        .value(0);
    assert_eq!(count, 5);
    session.end().await.unwrap();
}

/// A session serves the provider of any catalog in its database, and no
/// provider of another database.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_read_session_serves_the_catalogs_of_its_database_only() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let (catalog_id, small, _data) = session_fixture(&pool, 1).await;
    let provider = MulticatalogProvider::with_pool_and_id(small.clone(), catalog_id)
        .await
        .unwrap();
    let session = provider.begin_read_session().await.unwrap();

    let other_id = MulticatalogManager::new(pool.clone())
        .create_catalog("other")
        .await
        .unwrap();
    let other = MulticatalogProvider::with_pool_and_id(pool.clone(), other_id)
        .await
        .unwrap()
        .with_read_session(&session)
        .unwrap();
    assert_eq!(other.get_current_snapshot().unwrap(), 0);

    // Never connects: the check reads the pool's options alone.
    let elsewhere = PgPoolOptions::new().connect_lazy_with(
        pool.connect_options()
            .as_ref()
            .clone()
            .database("elsewhere"),
    );
    let elsewhere = MulticatalogProvider::with_pool_and_id(elsewhere, catalog_id)
        .await
        .unwrap();
    assert!(matches!(
        elsewhere.with_read_session(&session),
        Err(DuckLakeError::InvalidConfig(_))
    ));
    session.end().await.unwrap();
}

/// Dropping the last handle to a session that was never ended gives its
/// connection back to the pool.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn dropping_an_open_read_session_returns_its_connection() {
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let (catalog_id, small, _data) = session_fixture(&pool, 1).await;
    let provider = MulticatalogProvider::with_pool_and_id(small.clone(), catalog_id)
        .await
        .unwrap();
    let session = provider.begin_read_session().await.unwrap();
    let bound = provider.with_read_session(&session).unwrap();
    drop(session);
    drop(bound);
    small
        .acquire()
        .await
        .expect("the dropped session gives its connection back");
}

/// A rolling session whose commit a stale base snapshot rejects removes every file
/// it uploaded while the write ran, and leaves the committed files alone.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn rejected_rolling_session_removes_its_uploaded_files() {
    use arrow::array::Int64Array;
    use arrow::datatypes::Schema;
    use arrow::record_batch::RecordBatch;
    use object_store::ObjectStore;
    use object_store::local::LocalFileSystem;
    use tempfile::TempDir;

    fn parquet_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                out.extend(parquet_files(&path));
            } else if path.extension().is_some_and(|e| e == "parquet") {
                out.push(path);
            }
        }
        out.sort();
        out
    }

    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("rejected_rolling")
        .await
        .unwrap();
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let writer = Arc::new(
        PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
            .await
            .unwrap(),
    );
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());
    let metadata: Arc<dyn MetadataWriter> = writer.clone();
    let mut options = datafusion_ducklake::DuckLakeWriteOptions::default();
    options.max_row_group_rows = Some(64);
    options.parquet_version = Some(parquet::file::properties::WriterVersion::PARQUET_1_0);
    let table_writer = DuckLakeTableWriter::new(metadata, store)
        .unwrap()
        .with_target_file_size(4 * 1024)
        .with_options(&options)
        .with_upload_concurrency(3);
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = |start: i64| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter_values(start..start + 300))],
        )
        .unwrap()
    };
    let initial = table_writer
        .write_table("public", "events", &[batch(0)])
        .await
        .unwrap();
    table_writer
        .append_table("public", "events", &[batch(300)])
        .await
        .unwrap();
    let committed = parquet_files(&data_path);
    assert_eq!(committed.len(), 2);

    let mut session = table_writer
        .begin_write("public", "events", schema.as_ref(), WriteMode::Replace)
        .unwrap()
        .with_options(
            &TableWriteOptions::new().with_expected_base_snapshot_id(initial.snapshot_id),
        );
    for b in 0..60 {
        session
            .write_batch_async(&batch(1000 + b * 300))
            .await
            .unwrap();
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while parquet_files(&data_path).len() <= committed.len() + 5 {
        assert!(
            std::time::Instant::now() < deadline,
            "the write must upload files before it commits"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let err = session
        .finish()
        .await
        .expect_err("a stale base must conflict");
    assert!(matches!(err, DuckLakeError::Conflict(_)), "got: {err}");
    assert_eq!(
        parquet_files(&data_path),
        committed,
        "the rejected write's files must be removed, and only those"
    );
}

/// A table that saw no inlined-data table keeps that answer for its own
/// snapshot only. Its later scans skip the registry and still read every row.
/// Rows a later commit inlines stay invisible to it, as they must at its
/// snapshot, and a lookup at the later snapshot reads them.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_cached_absence_of_inlined_data_covers_only_its_snapshot() {
    use arrow::array::Int64Array;
    use arrow::datatypes::Schema;
    use arrow::record_batch::RecordBatch;
    use datafusion::catalog::{CatalogProvider, TableProvider};
    use datafusion::physical_plan::collect;
    use datafusion::prelude::SessionContext;
    use datafusion_ducklake::{DuckLakeCatalog, DuckLakeWriteOptions};
    use object_store::local::LocalFileSystem;

    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("inline_absence")
        .await
        .unwrap();
    let writer = Arc::new(
        PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
            .await
            .unwrap(),
    );
    let temp = tempfile::TempDir::new().unwrap();
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let rows = |ids: Vec<i64>| {
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ids))]).unwrap()
    };
    let table_writer = |inline_limit: usize| {
        DuckLakeTableWriter::new(writer.clone(), Arc::new(LocalFileSystem::new()))
            .unwrap()
            .with_options(
                &DuckLakeWriteOptions::default().with_data_inlining_row_limit(inline_limit),
            )
    };
    async fn row_count(table: &Arc<dyn TableProvider>) -> usize {
        let ctx = SessionContext::new();
        let plan = table.scan(&ctx.state(), None, &[], None).await.unwrap();
        collect(plan, ctx.task_ctx())
            .await
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .sum()
    }
    let lookup = || async {
        let provider = MulticatalogProvider::with_pool_and_id(pool.clone(), catalog_id)
            .await
            .unwrap();
        DuckLakeCatalog::new(provider)
            .unwrap()
            .schema("main")
            .unwrap()
            .table("t")
            .await
            .unwrap()
            .unwrap()
    };

    // Three rows in a Parquet file, nothing inlined.
    table_writer(0)
        .write_table("main", "t", &[rows(vec![1, 2, 3])])
        .await
        .unwrap();
    let before = lookup().await;
    assert_eq!(row_count(&before).await, 3);
    assert_eq!(
        row_count(&before).await,
        3,
        "a scan that skips the registry still reads every row"
    );

    // Two more rows, inlined by a later commit.
    table_writer(10)
        .append_table("main", "t", &[rows(vec![4, 5])])
        .await
        .unwrap();
    let registered: i64 = sqlx::query_scalar("SELECT count(*) FROM ducklake_inlined_data_tables")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(registered, 1, "the append is inlined");

    assert_eq!(
        row_count(&before).await,
        3,
        "the table's own snapshot cannot see rows committed after it"
    );
    assert_eq!(
        row_count(&lookup().await).await,
        5,
        "a lookup at the new snapshot reads the inlined rows"
    );
}

/// A table pinned above the catalog's head (`DuckLakeCatalog::with_snapshot`
/// accepts that) keeps no answer for its own snapshot. Later commits can inline
/// rows at or below it, and a rescan of the same table must read them, as a
/// fresh lookup at that snapshot does.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_cached_absence_of_inlined_data_stops_at_the_head() {
    use arrow::array::Int64Array;
    use arrow::datatypes::Schema;
    use arrow::record_batch::RecordBatch;
    use datafusion::catalog::{CatalogProvider, TableProvider};
    use datafusion::physical_plan::collect;
    use datafusion::prelude::SessionContext;
    use datafusion_ducklake::{DuckLakeCatalog, DuckLakeWriteOptions};
    use object_store::local::LocalFileSystem;

    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("inline_absence_pinned")
        .await
        .unwrap();
    let writer = Arc::new(
        PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
            .await
            .unwrap(),
    );
    let temp = tempfile::TempDir::new().unwrap();
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let rows = |ids: Vec<i64>| {
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ids))]).unwrap()
    };
    let table_writer = |inline_limit: usize| {
        DuckLakeTableWriter::new(writer.clone(), Arc::new(LocalFileSystem::new()))
            .unwrap()
            .with_options(
                &DuckLakeWriteOptions::default().with_data_inlining_row_limit(inline_limit),
            )
    };
    async fn row_count(table: &Arc<dyn TableProvider>) -> usize {
        let ctx = SessionContext::new();
        let plan = table.scan(&ctx.state(), None, &[], None).await.unwrap();
        collect(plan, ctx.task_ctx())
            .await
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .sum()
    }
    let head = || async {
        sqlx::query_scalar::<_, i64>(
            "SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_catalog_snapshot_map
             WHERE catalog_id = $1",
        )
        .bind(catalog_id)
        .fetch_one(&pool)
        .await
        .unwrap()
    };

    // Three rows in a Parquet file, nothing inlined.
    table_writer(0)
        .write_table("main", "t", &[rows(vec![1, 2, 3])])
        .await
        .unwrap();
    let pin = head().await + 100;
    let lookup_at_pin = || async {
        let provider = MulticatalogProvider::with_pool_and_id(pool.clone(), catalog_id)
            .await
            .unwrap();
        DuckLakeCatalog::with_snapshot(Arc::new(provider), pin)
            .unwrap()
            .schema("main")
            .unwrap()
            .table("t")
            .await
            .unwrap()
            .unwrap()
    };
    let pinned = lookup_at_pin().await;
    assert_eq!(row_count(&pinned).await, 3);

    // Two rows in a Parquet file, then two inlined, both at or below the pin.
    table_writer(0)
        .append_table("main", "t", &[rows(vec![4, 5])])
        .await
        .unwrap();
    table_writer(10)
        .append_table("main", "t", &[rows(vec![6, 7])])
        .await
        .unwrap();
    assert!(head().await <= pin, "both commits land at or below the pin");

    assert_eq!(
        row_count(&pinned).await,
        7,
        "the pinned table reads the rows inlined at or below its snapshot"
    );
    assert_eq!(row_count(&lookup_at_pin().await).await, 7);
}

/// `CREATE TABLE` registers an inlined-data table before it holds a row. A
/// registered table that holds no row begun at or below the read's snapshot
/// answers like an empty registry, and stops answering once rows are inlined
/// at that snapshot.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_empty_registered_inlined_table_answers_like_an_empty_registry() {
    use arrow::array::Int64Array;
    use arrow::datatypes::Schema;
    use arrow::record_batch::RecordBatch;
    use datafusion_ducklake::DuckLakeWriteOptions;
    use object_store::local::LocalFileSystem;

    let (pool, _container) = spin_up_postgres().await.unwrap();
    let catalog_id = MulticatalogManager::new(pool.clone())
        .create_catalog("inline_absence_registered")
        .await
        .unwrap();
    let writer = Arc::new(
        PostgresMetadataWriter::with_pool(pool.clone(), catalog_id)
            .await
            .unwrap(),
    );
    let temp = tempfile::TempDir::new().unwrap();
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let rows = |ids: Vec<i64>| {
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ids))]).unwrap()
    };
    let table_writer = DuckLakeTableWriter::new(writer.clone(), Arc::new(LocalFileSystem::new()))
        .unwrap()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(10));

    // Twenty rows exceed the limit and go to Parquet; the table still gets
    // its inlined-data table.
    let created = table_writer
        .write_table("main", "t", &[rows((0..20).collect())])
        .await
        .unwrap();
    let registered: i64 =
        sqlx::query_scalar("SELECT count(*) FROM ducklake_inlined_data_tables WHERE table_id = $1")
            .bind(created.table_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(
        registered, 1,
        "CREATE TABLE registers an inlined-data table"
    );

    let provider = MulticatalogProvider::with_pool_and_id(pool.clone(), catalog_id)
        .await
        .unwrap();
    let absent_through = |snapshot_id: i64| {
        let columns = provider
            .get_table_structure(created.table_id, snapshot_id)
            .unwrap();
        provider
            .scan_inlined_data_noting_absence(created.table_id, snapshot_id, &columns, None)
            .unwrap()
            .absent_through
    };
    assert_eq!(
        absent_through(created.snapshot_id),
        Some(created.snapshot_id)
    );

    // Two rows inlined by a later commit: the earlier snapshot still holds
    // none, the later one does.
    let appended = table_writer
        .append_table("main", "t", &[rows(vec![20, 21])])
        .await
        .unwrap();
    assert!(appended.snapshot_id > created.snapshot_id);
    assert_eq!(
        absent_through(created.snapshot_id),
        Some(created.snapshot_id)
    );
    assert_eq!(absent_through(appended.snapshot_id), None);
}

/// Enabling inlining catalog-wide over a table with a column named like an
/// inlined table's system column fails, as at table scope and on the other
/// backends; another catalog's tables do not count.
///
/// A store has the DuckLake 1.1 shape, which refuses a new column with the
/// `_ducklake_` prefix at any inlining limit, so only a table an earlier
/// release created can have one. The column is given its name in
/// `ducklake_column`, as such a table has it. The DuckLake 1.0 rule, which
/// reserves `row_id`, is covered on a single-catalog PostgreSQL 1.0 catalog by
/// `inlining_reserved_names_tests::postgres_single_catalog_refuses_reserved_columns`.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn enabling_inlining_catalog_wide_refuses_reserved_column_names() {
    let (pool, _container) = spin_up_postgres().await.unwrap();
    let manager = MulticatalogManager::new(pool.clone());
    let reserved = manager.create_catalog("reserved").await.unwrap();
    let other = manager.create_catalog("other").await.unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), reserved)
        .await
        .unwrap();
    let temp = tempfile::TempDir::new().unwrap();
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    writer
        .set_global_setting("data_inlining_row_limit", "0")
        .unwrap();
    let writer = std::sync::Arc::new(writer);
    let batch = arrow::record_batch::RecordBatch::try_new(
        std::sync::Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("id", arrow::datatypes::DataType::Int32, true),
            arrow::datatypes::Field::new("legacy", arrow::datatypes::DataType::Int32, true),
        ])),
        vec![
            std::sync::Arc::new(arrow::array::Int32Array::from(vec![1])),
            std::sync::Arc::new(arrow::array::Int32Array::from(vec![2])),
        ],
    )
    .unwrap();
    datafusion_ducklake::DuckLakeTableWriter::new(
        writer.clone(),
        std::sync::Arc::new(object_store::local::LocalFileSystem::new()),
    )
    .unwrap()
    .with_options(
        &datafusion_ducklake::DuckLakeWriteOptions::default().with_data_inlining_row_limit(0),
    )
    .append_table("main", "t", &[batch])
    .await
    .unwrap();
    let renamed = sqlx::query(
        "UPDATE ducklake_column SET column_name = '_ducklake_row_id' WHERE column_name = 'legacy'",
    )
    .execute(&pool)
    .await
    .unwrap()
    .rows_affected();
    assert_eq!(renamed, 1);
    let error = writer
        .set_global_setting("data_inlining_row_limit", "10")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Cannot enable data inlining for table \"t\""),
        "{error}"
    );
    let other = PostgresMetadataWriter::with_pool(pool.clone(), other)
        .await
        .unwrap();
    other
        .set_global_setting("data_inlining_row_limit", "10")
        .unwrap();
}

/// An append whose table a concurrent commit dropped is refused with a
/// conflict, as official refuses the insert, and the file it uploaded is
/// removed.
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn append_racing_a_drop_conflicts_and_leaves_no_file() {
    use arrow::array::Int64Array;
    use arrow::datatypes::Schema;
    use arrow::record_batch::RecordBatch;
    use datafusion_ducklake::{DuckLakeError, DuckLakeTableWriter, DuckLakeWriteOptions};

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let temp = tempfile::TempDir::new().unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("lake").await.unwrap();
    let writer = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    let schema = Schema::new(vec![Field::new("a", DataType::Int64, true)]);
    let batch = RecordBatch::try_new(
        Arc::new(schema.clone()),
        vec![Arc::new(Int64Array::from(vec![1, 2]))],
    )
    .unwrap();
    let table_writer = DuckLakeTableWriter::new(
        Arc::new(writer),
        Arc::new(object_store::local::LocalFileSystem::new()),
    )
    .unwrap()
    .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(0));
    table_writer
        .append_table("main", "t", std::slice::from_ref(&batch))
        .await
        .unwrap();
    let count_files = || {
        let mut count = 0;
        let mut pending = vec![temp.path().to_path_buf()];
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.extension().is_some_and(|ext| ext == "parquet") {
                    count += 1;
                }
            }
        }
        count
    };
    let mut session = table_writer
        .begin_write("main", "t", &schema, WriteMode::Append)
        .unwrap();
    session.write_batch(&batch).unwrap();
    assert!(
        mgr.drop_table_in_catalog("lake", "main", "t")
            .await
            .unwrap()
    );
    let before = count_files();
    match session.finish().await {
        Err(DuckLakeError::Conflict(message)) => assert!(
            message.contains("attempting to insert into table")
                && message.contains("has dropped it"),
            "{message}"
        ),
        other => panic!("expected a conflict, got {other:?}"),
    }
    assert_eq!(count_files(), before, "the refused append removed its file");
}

/// Expire and drop run in one transaction on one pooled connection: on a pool
/// of one connection they complete rather than wait for a second.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn expire_and_drop_catalog_complete_on_a_single_connection_pool() {
    use datafusion_ducklake::maintenance::ExpireCriteria;
    use std::time::Duration;

    let container = Postgres::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
    let pool = PgPoolOptions::new()
        .max_connections(1)
        .acquire_timeout(Duration::from_secs(10))
        .connect(&url)
        .await
        .unwrap();
    initialize_multicatalog_schema(&pool).await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("one").await.unwrap();
    {
        let writer = PostgresMetadataWriter::with_pool(pool.clone(), cat)
            .await
            .unwrap();
        writer.set_data_path("/data").unwrap();
        three_generations(&writer, "public", "t");
        three_generations(&writer, "public", "u");
    }
    // A dropped table whose snapshots all expire is dead: expire reclaims it and
    // its inlined storage.
    assert!(
        mgr.drop_table_in_catalog("one", "public", "t")
            .await
            .unwrap()
    );
    let expired = tokio::time::timeout(
        Duration::from_secs(5),
        mgr.expire_snapshots_in_catalog(
            "one",
            ExpireCriteria::OlderThan(chrono::Utc::now() + chrono::Duration::hours(1)),
        ),
    )
    .await
    .expect("expire waited for a second connection")
    .unwrap();
    assert!(!expired.is_empty());
    let dead: i64 =
        sqlx::query_scalar("SELECT count(*) FROM ducklake_table WHERE table_name = 't'")
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(dead, 0, "the dropped table was reclaimed");
    let dropped = tokio::time::timeout(Duration::from_secs(5), mgr.drop_catalog("one"))
        .await
        .expect("drop_catalog waited for a second connection")
        .unwrap();
    assert!(dropped);
}

/// A change feed on a multi-catalog store accepts a version inside the
/// store's id sequence that is another catalog's snapshot, and refuses a
/// negative one or one past the store's newest snapshot with official's
/// messages.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn change_feeds_refuse_versions_outside_the_store_sequence() {
    use datafusion::prelude::SessionContext;

    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let commit = |catalog: i64, file: &'static str| {
        let pool = pool.clone();
        async move {
            let w = PostgresMetadataWriter::with_pool(pool, catalog)
                .await
                .unwrap();
            w.set_data_path("/data").unwrap();
            let s = w
                .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
                .unwrap();
            w.register_data_file(
                s.table_id,
                "public",
                "t",
                s.snapshot_id,
                &DataFileInfo::new(file, 100, 5),
                WriteMode::Replace,
                s.base_snapshot_id,
                &cols(),
                &s.column_ids,
            )
            .unwrap()
            .snapshot_id
        }
    };
    let a = mgr.create_catalog("a").await.unwrap();
    let b = mgr.create_catalog("b").await.unwrap();
    let created = commit(a, "a1.parquet").await;
    let head = commit(a, "a2.parquet").await;
    // `b`'s snapshot is newer than `a`'s head, and the newest of the store.
    let newest = commit(b, "b1.parquet").await;
    assert!(newest > head);

    let provider: Arc<dyn MetadataProvider> = Arc::new(
        MulticatalogProvider::with_pool(pool.clone(), "a")
            .await
            .unwrap(),
    );
    let ctx = SessionContext::new();
    datafusion_ducklake::register_ducklake_functions(&ctx, provider);
    let plan = |start: i64, end: i64, feed: &str| {
        let sql = format!("SELECT * FROM {feed}('public.t', {start}, {end})");
        let ctx = ctx.clone();
        async move { ctx.sql(&sql).await.map(|_| ()).map_err(|e| e.to_string()) }
    };
    let negative = "Failed to cast value: Type INT64 with value -1 can't be cast because the \
                    value is out of range for the destination type UINT64";
    let past = format!("No snapshot found at version {}", newest + 1);
    for feed in ["ducklake_table_changes", "ducklake_table_insertions", "ducklake_table_deletions"]
    {
        plan(created, head, feed).await.unwrap();
        // Another catalog's snapshot inside the store's sequence bounds a window.
        plan(created, newest, feed).await.unwrap();
        let error = plan(-1, head, feed).await.unwrap_err();
        assert!(error.contains(negative), "{feed}: {error}");
        let error = plan(created, -1, feed).await.unwrap_err();
        assert!(error.contains(negative), "{feed}: {error}");
        let error = plan(created, newest + 1, feed).await.unwrap_err();
        assert!(error.contains(&past), "{feed}: {error}");
        let error = plan(newest + 1, newest + 1, feed).await.unwrap_err();
        assert!(error.contains(&past), "{feed}: {error}");
    }
}

/// `list_snapshots`, `list_snapshot_changes` and the snapshots expiry returns
/// give a snapshot time as its UTC time `YYYY-MM-DD HH:MM:SS.ffffff`, as the
/// single-catalog backends do, a zero fraction included.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn snapshot_times_are_listed_and_expired_as_utc_text() {
    use datafusion_ducklake::maintenance::ExpireCriteria;

    const OLDER: &str = "2026-01-02 03:04:05.000000";
    const HEAD: &str = "2026-01-02 03:04:06.500000";
    let (pool, _c) = spin_up_postgres().await.unwrap();
    let mgr = MulticatalogManager::new(pool.clone());
    let cat = mgr.create_catalog("lake").await.unwrap();
    let w = PostgresMetadataWriter::with_pool(pool.clone(), cat)
        .await
        .unwrap();
    w.set_data_path("/data").unwrap();
    let mut head = 0;
    for file in ["f1.parquet", "f2.parquet", "f3.parquet"] {
        let s = w
            .begin_write_transaction("public", "t", &cols(), WriteMode::Replace)
            .unwrap();
        head = w
            .register_data_file(
                s.table_id,
                "public",
                "t",
                s.snapshot_id,
                &DataFileInfo::new(file, 100, 5),
                WriteMode::Replace,
                s.base_snapshot_id,
                &cols(),
                &s.column_ids,
            )
            .unwrap()
            .snapshot_id;
    }
    sqlx::query("UPDATE ducklake_snapshot SET snapshot_time = '2026-01-02 08:34:05+05:30'")
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query(
        "UPDATE ducklake_snapshot SET snapshot_time = '2026-01-02 08:34:06.5+05:30'
         WHERE snapshot_id = $1",
    )
    .bind(head)
    .execute(&pool)
    .await
    .unwrap();
    let expected = |snapshot: i64| {
        if snapshot == head {
            HEAD
        } else {
            OLDER
        }
    };

    let provider = MulticatalogProvider::with_pool(pool.clone(), "lake")
        .await
        .unwrap();
    let listed = provider.list_snapshots().unwrap();
    assert!(listed.len() >= 3, "{listed:?}");
    for snapshot in &listed {
        assert_eq!(
            snapshot.timestamp.as_deref(),
            Some(expected(snapshot.snapshot_id)),
            "list_snapshots"
        );
    }
    let changes = provider.list_snapshot_changes().unwrap();
    assert_eq!(changes.len(), listed.len());
    for change in &changes {
        assert_eq!(
            change.timestamp.as_deref(),
            Some(expected(change.snapshot_id)),
            "list_snapshot_changes"
        );
    }

    let expired = mgr
        .expire_snapshots_in_catalog(
            "lake",
            ExpireCriteria::OlderThan("2026-01-02T03:04:06Z".parse().unwrap()),
        )
        .await
        .unwrap();
    assert!(expired.len() >= 2, "{expired:?}");
    for snapshot in &expired {
        assert_ne!(snapshot.snapshot_id, head);
        assert_eq!(snapshot.snapshot_time, OLDER, "expire_snapshots_in_catalog");
    }
}
