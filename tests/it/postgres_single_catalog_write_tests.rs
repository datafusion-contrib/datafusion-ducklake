#![cfg(feature = "write-postgres")]
//! Integration tests for the single-catalog (standard DuckLake) Postgres writer.
//!
//! Beyond the usual write/read coverage these assert the catalog *shape* — no
//! `ducklake_catalog*` tables, no `catalog_id` column, unscoped relative paths —
//! since that is what makes the catalog readable by other DuckLake tools.

use std::sync::Arc;

use arrow::array::{Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use datafusion::prelude::*;
use object_store::local::LocalFileSystem;
use sqlx::postgres::{PgPool, PgPoolOptions};
use tempfile::TempDir;
use testcontainers::ContainerAsync;
use testcontainers::runners::AsyncRunner;
use testcontainers_modules::postgres::Postgres;

use datafusion_ducklake::MetadataProvider;
use datafusion_ducklake::metadata_writer::{ColumnDef, DataFileInfo, MetadataWriter, WriteMode};
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeTableWriter, NullOrder, PartitionTransform, PostgresMetadataProvider,
    PostgresSingleCatalogMetadataWriter, SortDirection, SortField, TagObjectType, TagTarget,
    execute_ducklake_sql,
};

/// Returns everything the caller must keep alive — dropping the container tears
/// the database down.
async fn setup() -> anyhow::Result<(
    PostgresSingleCatalogMetadataWriter,
    PgPool,
    String,
    TempDir,
    ContainerAsync<Postgres>,
)> {
    let container = Postgres::default().start().await?;
    let port = container.get_host_port_ipv4(5432).await?;
    let conn_str = format!("postgresql://postgres:postgres@127.0.0.1:{}/postgres", port);

    let writer = PostgresSingleCatalogMetadataWriter::new_with_init(&conn_str).await?;

    let temp_dir = TempDir::new()?;
    let data_path = temp_dir.path().join("data");
    std::fs::create_dir_all(&data_path)?;
    writer.set_data_path(data_path.to_str().unwrap())?;

    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&conn_str)
        .await?;

    Ok((writer, pool, conn_str, temp_dir, container))
}

fn object_store() -> Arc<dyn object_store::ObjectStore> {
    Arc::new(LocalFileSystem::new())
}

fn batch(ids: Vec<i64>, names: Vec<Option<&str>>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![Arc::new(Int64Array::from(ids)), Arc::new(StringArray::from(names))],
    )
    .unwrap()
}

fn cols() -> Vec<ColumnDef> {
    vec![
        ColumnDef::new("id", "int64", false).unwrap(),
        ColumnDef::new("name", "varchar", true).unwrap(),
    ]
}

async fn read_context(conn_str: &str) -> SessionContext {
    let provider = PostgresMetadataProvider::new(conn_str).await.unwrap();
    let catalog = DuckLakeCatalog::new(provider).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(catalog));
    ctx
}

async fn table_exists(pool: &PgPool, name: &str) -> bool {
    let count: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM information_schema.tables
         WHERE table_schema = 'public' AND table_name = $1",
    )
    .bind(name)
    .fetch_one(pool)
    .await
    .unwrap();
    count > 0
}

// ---------------------------------------------------------------------------
// Catalog shape: the actual point of #165
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn creates_no_multicatalog_tables() {
    let (_writer, pool, _conn, _tmp, _container) = setup().await.unwrap();

    for t in ["ducklake_catalog", "ducklake_catalog_snapshot_map", "ducklake_catalog_schema_map"] {
        assert!(
            !table_exists(&pool, t).await,
            "single-catalog writer must not create the multicatalog table `{t}`"
        );
    }

    // ...and the standard tables must be there.
    for t in [
        "ducklake_metadata",
        "ducklake_snapshot",
        "ducklake_snapshot_changes",
        "ducklake_schema",
        "ducklake_table",
        "ducklake_column",
        "ducklake_data_file",
        "ducklake_delete_file",
        "ducklake_table_stats",
        "ducklake_file_column_stats",
        "ducklake_table_column_stats",
        "ducklake_schema_versions",
        "ducklake_partition_info",
        "ducklake_partition_column",
        "ducklake_file_partition_value",
        "ducklake_sort_info",
        "ducklake_sort_expression",
        "ducklake_files_scheduled_for_deletion",
    ] {
        assert!(table_exists(&pool, t).await, "missing standard table `{t}`");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn no_table_carries_a_catalog_id_column() {
    let (_writer, pool, _conn, _tmp, _container) = setup().await.unwrap();

    let offenders: Vec<String> = sqlx::query_scalar(
        "SELECT table_name FROM information_schema.columns
         WHERE table_schema = 'public'
           AND table_name LIKE 'ducklake\\_%'
           AND column_name = 'catalog_id'
         ORDER BY table_name",
    )
    .fetch_all(&pool)
    .await
    .unwrap();

    assert!(
        offenders.is_empty(),
        "catalog_id must not appear on any DuckLake table; found on {offenders:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn catalog_id_is_none() {
    let (writer, _pool, _conn, _tmp, _container) = setup().await.unwrap();
    assert_eq!(writer.catalog_id(), None);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn paths_are_unscoped_and_relative() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();

    DuckLakeTableWriter::new(Arc::new(writer), object_store())
        .unwrap()
        .write_table("main", "users", &[batch(vec![1, 2], vec![Some("a"), None])])
        .await
        .unwrap();

    let (schema_path, schema_rel): (String, bool) = sqlx::query_as(
        "SELECT path, path_is_relative FROM ducklake_schema WHERE schema_name = 'main'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(schema_path, "main/", "schema path must not be cat_-scoped");
    assert!(schema_rel);

    let (table_path, table_rel): (String, bool) = sqlx::query_as(
        "SELECT path, path_is_relative FROM ducklake_table WHERE table_name = 'users'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(table_path, "users/");
    assert!(table_rel);

    // The data file lands relative to the resolved table path.
    let file_rel: bool = sqlx::query_scalar("SELECT path_is_relative FROM ducklake_data_file")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert!(file_rel);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn ducklake_column_has_no_primary_key() {
    let (_writer, pool, _conn, _tmp, _container) = setup().await.unwrap();

    let pk_count: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM information_schema.table_constraints
         WHERE table_schema = 'public'
           AND table_name = 'ducklake_column'
           AND constraint_type = 'PRIMARY KEY'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(pk_count, 0, "ducklake_column must be a bare table");
}

// ---------------------------------------------------------------------------
// Write / read round-trips
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn write_and_read_back() {
    let (writer, _pool, conn_str, _tmp, _container) = setup().await.unwrap();

    let result = DuckLakeTableWriter::new(Arc::new(writer), object_store())
        .unwrap()
        .write_table(
            "main",
            "users",
            &[batch(vec![1, 2, 3], vec![Some("a"), Some("b"), None])],
        )
        .await
        .unwrap();
    assert_eq!(result.records_written, 3);
    assert_eq!(result.files_written, 1);
    assert!(result.snapshot_id > 0);

    let ctx = read_context(&conn_str).await;
    let batches = ctx
        .sql("SELECT id, name FROM lake.main.users ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

    let total: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total, 3);
    let ids = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(ids.values(), &[1, 2, 3]);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn append_accumulates_rows_and_snapshots() {
    let (writer, pool, conn_str, _tmp, _container) = setup().await.unwrap();
    let tw = DuckLakeTableWriter::new(Arc::new(writer), object_store()).unwrap();

    tw.write_table("main", "t", &[batch(vec![1], vec![Some("a")])])
        .await
        .unwrap();
    tw.append_table("main", "t", &[batch(vec![2], vec![Some("b")])])
        .await
        .unwrap();

    let snapshots: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(snapshots, 2, "each write publishes exactly one snapshot");

    // An unchanged column keeps its column_id across writes (it is the parquet
    // field_id; churning it would make already-written files read back NULL).
    let live_ids: Vec<i64> = sqlx::query_scalar(
        "SELECT column_id FROM ducklake_column WHERE end_snapshot IS NULL ORDER BY column_order",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(live_ids.len(), 2);

    let ctx = read_context(&conn_str).await;
    let batches = ctx
        .sql("SELECT count(*) AS n FROM lake.main.t")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let n = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    assert_eq!(n, 2);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn replace_retires_the_prior_generation() {
    let (writer, pool, conn_str, _tmp, _container) = setup().await.unwrap();
    let tw = DuckLakeTableWriter::new(Arc::new(writer), object_store()).unwrap();

    tw.write_table(
        "main",
        "t",
        &[batch(vec![1, 2], vec![Some("a"), Some("b")])],
    )
    .await
    .unwrap();
    tw.write_table("main", "t", &[batch(vec![9], vec![Some("z")])])
        .await
        .unwrap();

    let live: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL")
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(live, 1, "Replace leaves exactly the new file live");

    let retired: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NOT NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(retired, 1);

    let ctx = read_context(&conn_str).await;
    let batches = ctx
        .sql("SELECT id FROM lake.main.t")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let ids = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(ids.values(), &[9]);
}

// ---------------------------------------------------------------------------
// SQL surface — CTAS is the capability the multicatalog path cannot offer
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn sql_create_then_insert_then_select() {
    let (writer, _pool, conn_str, _tmp, _container) = setup().await.unwrap();

    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();
    let provider = PostgresMetadataProvider::new(&conn_str).await.unwrap();
    let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer)).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(catalog));

    ctx.sql("CREATE TABLE lake.main.nums (id BIGINT, name VARCHAR)")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

    let provider = PostgresMetadataProvider::new(&conn_str).await.unwrap();
    let writer2 = PostgresSingleCatalogMetadataWriter::new(&conn_str)
        .await
        .unwrap();
    let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer2)).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(catalog));

    ctx.sql("INSERT INTO lake.main.nums VALUES (1, 'one'), (2, 'two')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

    let ctx = read_context(&conn_str).await;
    let batches = ctx
        .sql("SELECT count(*) AS n FROM lake.main.nums")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let n = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    assert_eq!(n, 2);
}

/// A MERGE that only inserts is a plain append, which this writer commits;
/// one with an UPDATE or DELETE action is refused before anything is written.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn merge_inserts_and_refuses_row_mutations() {
    let (writer, pool, conn_str, _tmp, _container) = setup().await.unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();
    let provider = PostgresMetadataProvider::new(&conn_str).await.unwrap();
    let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer)).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(catalog));
    ctx.sql("CREATE TABLE lake.main.nums (id BIGINT, name VARCHAR)")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let provider = PostgresMetadataProvider::new(&conn_str).await.unwrap();
    let writer = PostgresSingleCatalogMetadataWriter::new(&conn_str)
        .await
        .unwrap();
    let catalog =
        Arc::new(DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer)).unwrap());
    let ctx = SessionContext::new();
    ctx.register_catalog(
        "lake",
        Arc::clone(&catalog) as Arc<dyn datafusion::catalog::CatalogProvider>,
    );
    let merge = |action: &str| {
        format!(
            "MERGE INTO lake.main.nums AS t
             USING (VALUES (1, 'one'), (2, 'two')) AS s(id, name)
             ON t.id = s.id {action}"
        )
    };

    let inserted = execute_ducklake_sql(&ctx, &catalog, &merge("WHEN NOT MATCHED THEN INSERT"))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let snapshots_after_insert: i64 =
        sqlx::query_scalar("SELECT max(snapshot_id) FROM ducklake_snapshot")
            .fetch_one(&pool)
            .await
            .unwrap();
    let refused = execute_ducklake_sql(&ctx, &catalog, &merge("WHEN MATCHED THEN DELETE"))
        .await
        .unwrap_err();
    let snapshots_after_refusal: i64 =
        sqlx::query_scalar("SELECT max(snapshot_id) FROM ducklake_snapshot")
            .fetch_one(&pool)
            .await
            .unwrap();
    let rows = read_context(&conn_str)
        .await
        .sql("SELECT id, name FROM lake.main.nums ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

    assert_eq!(
        inserted[0]
            .column(0)
            .as_any()
            .downcast_ref::<arrow::array::UInt64Array>()
            .unwrap()
            .value(0),
        2
    );
    assert_eq!(
        refused.to_string(),
        "This feature is not implemented: MERGE INTO with an UPDATE or DELETE action needs a \
         writer that stages row mutations (SQLite, DuckDB, MySQL or multi-catalog PostgreSQL)"
    );
    assert_eq!(snapshots_after_refusal, snapshots_after_insert);
    let ids = rows[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let names: Vec<String> = (0..rows[0].num_rows())
        .map(|row| arrow::util::display::array_value_to_string(rows[0].column(1), row).unwrap())
        .collect();
    assert_eq!(ids.values().to_vec(), vec![1, 2]);
    assert_eq!(names, vec!["one", "two"]);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn comment_on_versions_tags_and_bumps_schema_version() {
    let (writer, pool, conn_str, _tmp, _container) = setup().await.unwrap();
    let writer = Arc::new(writer);
    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();
    let provider = Arc::new(PostgresMetadataProvider::new(&conn_str).await.unwrap());
    let catalog = Arc::new(DuckLakeCatalog::with_writer(provider, writer.clone()).unwrap());
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", catalog.clone());
    ctx.sql("CREATE TABLE lake.main.nums (id BIGINT, name VARCHAR)")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let table_id: i64 =
        sqlx::query_scalar("SELECT table_id FROM ducklake_table WHERE table_name = 'nums'")
            .fetch_one(&pool)
            .await
            .unwrap();
    let column_id: i64 = sqlx::query_scalar(
        "SELECT column_id FROM ducklake_column WHERE table_id = $1 AND column_name = 'name'",
    )
    .bind(table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    let version_before: i64 =
        sqlx::query_scalar("SELECT MAX(schema_version) FROM ducklake_snapshot")
            .fetch_one(&pool)
            .await
            .unwrap();
    let head_before: i64 = sqlx::query_scalar("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();

    for sql in [
        "COMMENT ON TABLE lake.main.nums IS 'first'",
        "COMMENT ON TABLE lake.main.nums IS 'second'",
        "COMMENT ON COLUMN lake.main.nums.name IS 'the name'",
    ] {
        execute_ducklake_sql(&ctx, catalog.as_ref(), sql)
            .await
            .unwrap();
    }

    let snapshots: Vec<(i64, i64, Option<String>)> = sqlx::query_as(
        "SELECT s.snapshot_id, s.schema_version, c.changes_made FROM ducklake_snapshot s
         JOIN ducklake_snapshot_changes c ON c.snapshot_id = s.snapshot_id
         WHERE s.snapshot_id > $1 ORDER BY s.snapshot_id",
    )
    .bind(head_before)
    .fetch_all(&pool)
    .await
    .unwrap();
    let altered = Some(format!("altered_table:{table_id}"));
    assert_eq!(
        snapshots,
        vec![
            (head_before + 1, version_before + 1, altered.clone()),
            (head_before + 2, version_before + 2, altered.clone()),
            (head_before + 3, version_before + 3, altered),
        ]
    );
    let ledger_rows: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_schema_versions WHERE begin_snapshot > $1",
    )
    .bind(head_before)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(ledger_rows, 0);
    let object_tags: Vec<(i64, Option<i64>, Option<String>)> = sqlx::query_as(
        "SELECT begin_snapshot, end_snapshot, value FROM ducklake_tag
         WHERE object_id = $1 AND key = 'comment' ORDER BY begin_snapshot",
    )
    .bind(table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        object_tags,
        vec![
            (
                head_before + 1,
                Some(head_before + 2),
                Some("first".to_string())
            ),
            (head_before + 2, None, Some("second".to_string())),
        ]
    );

    let comments = read_context(&conn_str)
        .await
        .sql(
            "SELECT
                 (SELECT comment FROM lake.information_schema.tables
                  WHERE table_name = 'nums') AS table_comment,
                 (SELECT comment FROM lake.information_schema.columns
                  WHERE table_name = 'nums' AND column_name = 'name') AS column_comment",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let text = |index: usize| {
        comments[0]
            .column(index)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .value(0)
            .to_string()
    };
    assert_eq!(
        (text(0), text(1)),
        ("second".to_string(), "the name".to_string())
    );

    let head_after: i64 = sqlx::query_scalar("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();
    execute_ducklake_sql(&ctx, catalog.as_ref(), "COMMENT ON SCHEMA lake.main IS 'x'")
        .await
        .unwrap_err();
    writer
        .set_tag(
            TagTarget::Object {
                object_type: TagObjectType::Schema,
                object_id: 1,
            },
            "comment",
            Some("x"),
        )
        .unwrap_err();
    writer
        .set_tag(
            TagTarget::Column {
                table_id,
                column_id,
            },
            "classification",
            Some("x"),
        )
        .unwrap_err();
    writer
        .set_tag(
            TagTarget::Object {
                object_type: TagObjectType::Table,
                object_id: table_id + 1000,
            },
            "comment",
            Some("x"),
        )
        .unwrap_err();
    let head_final: i64 = sqlx::query_scalar("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(head_final, head_after);
}

// ---------------------------------------------------------------------------
// Metadata bookkeeping
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn initialize_schema_is_idempotent() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();

    // Re-running must neither error nor re-seed the counters.
    writer.initialize_schema().unwrap();
    writer.initialize_schema().unwrap();

    let counters: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_metadata
         WHERE key IN ('next_column_id','next_snapshot_id','next_catalog_id')
           AND scope IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(counters, 3, "each id counter must be seeded exactly once");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn schema_version_bumps_on_ddl_and_carries_on_data_write() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let tw = DuckLakeTableWriter::new(Arc::new(writer), object_store()).unwrap();

    // Creating write == DDL.
    tw.write_table("main", "t", &[batch(vec![1], vec![Some("a")])])
        .await
        .unwrap();
    let v1: i64 = sqlx::query_scalar("SELECT MAX(schema_version) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(v1, 1);

    // Same-schema append == pure data write.
    tw.append_table("main", "t", &[batch(vec![2], vec![Some("b")])])
        .await
        .unwrap();
    let v2: i64 = sqlx::query_scalar("SELECT MAX(schema_version) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(v2, 1, "a pure data write must not bump schema_version");

    let ledger: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_schema_versions")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(ledger, 1, "only the DDL commit writes a ledger row");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn snapshot_ids_are_dense_and_commit_ordered() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let tw = DuckLakeTableWriter::new(Arc::new(writer), object_store()).unwrap();

    for i in 1..=3 {
        tw.append_table("main", "t", &[batch(vec![i], vec![Some("x")])])
            .await
            .unwrap();
    }

    let ids: Vec<i64> =
        sqlx::query_scalar("SELECT snapshot_id FROM ducklake_snapshot ORDER BY snapshot_id")
            .fetch_all(&pool)
            .await
            .unwrap();
    assert_eq!(ids, vec![1, 2, 3]);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn row_id_start_advances_monotonically() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let tw = DuckLakeTableWriter::new(Arc::new(writer), object_store()).unwrap();

    tw.write_table("main", "t", &[batch(vec![1, 2], vec![None, None])])
        .await
        .unwrap();
    tw.append_table("main", "t", &[batch(vec![3], vec![None])])
        .await
        .unwrap();

    let starts: Vec<i64> =
        sqlx::query_scalar("SELECT row_id_start FROM ducklake_data_file ORDER BY data_file_id")
            .fetch_all(&pool)
            .await
            .unwrap();
    assert_eq!(starts, vec![0, 2]);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn column_stats_are_persisted() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();

    DuckLakeTableWriter::new(Arc::new(writer), object_store())
        .unwrap()
        .write_table(
            "main",
            "t",
            &[batch(vec![5, 1, 9], vec![Some("a"), Some("b"), None])],
        )
        .await
        .unwrap();

    let (min_v, max_v): (Option<String>, Option<String>) = sqlx::query_as(
        "SELECT s.min_value, s.max_value
         FROM ducklake_file_column_stats s
         JOIN ducklake_column c
           ON c.column_id = s.column_id AND c.end_snapshot IS NULL
         WHERE c.column_name = 'id'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(min_v.as_deref(), Some("1"));
    assert_eq!(max_v.as_deref(), Some("9"));

    let rollup: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_table_column_stats")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(rollup, 2, "one roll-up row per live column");
}

// ---------------------------------------------------------------------------
// Partition / sort specs
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn partition_spec_set_then_reset() {
    use datafusion_ducklake::PartitionTransform;

    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer.get_or_create_schema("main", None, snapshot).unwrap();
    let (table_id, _) = writer
        .get_or_create_table(schema_id, "t", None, snapshot)
        .unwrap();
    writer.set_columns(table_id, &cols(), snapshot).unwrap();

    writer
        .set_partition_spec(
            table_id,
            &[("name".to_string(), PartitionTransform::Identity)],
        )
        .unwrap();

    let spec = writer.live_partition_spec(table_id).unwrap();
    assert!(spec.is_some(), "spec must be live after SET");

    let live_specs: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_partition_info WHERE end_snapshot IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(live_specs, 1);

    writer.reset_partition_spec(table_id).unwrap();
    assert!(writer.live_partition_spec(table_id).unwrap().is_none());
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn reset_partition_spec_on_unpartitioned_table_is_a_noop() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer.get_or_create_schema("main", None, snapshot).unwrap();
    let (table_id, _) = writer
        .get_or_create_table(schema_id, "t", None, snapshot)
        .unwrap();

    let before: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();
    let head = writer.reset_partition_spec(table_id).unwrap();
    let after: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();

    assert_eq!(before, after, "no-op reset must not publish a snapshot");
    assert_eq!(head, snapshot);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn sort_spec_set_then_reset() {
    use datafusion_ducklake::{NullOrder, SortDirection, SortField};

    let (writer, _pool, _conn, _tmp, _container) = setup().await.unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer.get_or_create_schema("main", None, snapshot).unwrap();
    let (table_id, _) = writer
        .get_or_create_table(schema_id, "t", None, snapshot)
        .unwrap();
    writer.set_columns(table_id, &cols(), snapshot).unwrap();

    let field = SortField {
        sort_key_index: 0,
        expression: "id".to_string(),
        dialect: "duckdb".to_string(),
        direction: SortDirection::Asc,
        null_order: NullOrder::NullsLast,
    };
    writer.set_sort_spec(table_id, &[field]).unwrap();
    assert!(writer.live_sort_spec(table_id).unwrap().is_some());

    writer.reset_sort_spec(table_id).unwrap();
    assert!(writer.live_sort_spec(table_id).unwrap().is_none());
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn partition_and_sort_specs_ignore_nested_name_collision() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer.get_or_create_schema("main", None, snapshot).unwrap();
    let (table_id, _) = writer
        .get_or_create_table(schema_id, "t", None, snapshot)
        .unwrap();
    let columns = vec![
        ColumnDef::new("id", "int64", false).unwrap(),
        ColumnDef::from_arrow(
            "payload",
            &DataType::Struct(vec![Field::new("id", DataType::Int32, true)].into()),
            true,
        )
        .unwrap(),
    ];
    writer.set_columns(table_id, &columns, snapshot).unwrap();
    let top_level_id: i64 = sqlx::query_scalar(
        "SELECT column_id FROM ducklake_column
         WHERE table_id = $1 AND column_name = 'id' AND parent_column IS NULL",
    )
    .bind(table_id)
    .fetch_one(&pool)
    .await
    .unwrap();

    writer
        .set_partition_spec(
            table_id,
            &[("id".to_string(), PartitionTransform::Identity)],
        )
        .unwrap();
    writer
        .set_sort_spec(
            table_id,
            &[SortField::column(0, "id", SortDirection::Asc, NullOrder::NullsLast)],
        )
        .unwrap();

    let partition_id: i64 = sqlx::query_scalar(
        "SELECT column_id FROM ducklake_partition_column
         WHERE table_id = $1 ORDER BY partition_id DESC LIMIT 1",
    )
    .bind(table_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(partition_id, top_level_id);
    assert!(writer.live_sort_spec(table_id).unwrap().is_some());
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn set_partition_spec_rejects_unknown_column() {
    use datafusion_ducklake::PartitionTransform;

    let (writer, _pool, _conn, _tmp, _container) = setup().await.unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer.get_or_create_schema("main", None, snapshot).unwrap();
    let (table_id, _) = writer
        .get_or_create_table(schema_id, "t", None, snapshot)
        .unwrap();
    writer.set_columns(table_id, &cols(), snapshot).unwrap();

    let err = writer
        .set_partition_spec(
            table_id,
            &[("nope".to_string(), PartitionTransform::Identity)],
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("no live column 'nope'"),
        "unexpected error: {err}"
    );
}

// ---------------------------------------------------------------------------
// Error paths
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn append_rejects_a_column_type_change() {
    let (writer, _pool, _conn, _tmp, _container) = setup().await.unwrap();

    writer
        .begin_write_transaction("main", "t", &cols(), WriteMode::Replace)
        .unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer.get_or_create_schema("main", None, snapshot).unwrap();
    let (table_id, _) = writer
        .get_or_create_table(schema_id, "t", None, snapshot)
        .unwrap();
    writer.set_columns(table_id, &cols(), snapshot).unwrap();

    let widened = vec![
        ColumnDef::new("id", "varchar", false).unwrap(),
        ColumnDef::new("name", "varchar", true).unwrap(),
    ];
    let err = writer
        .begin_write_transaction("main", "t", &widened, WriteMode::Append)
        .unwrap_err();
    assert!(
        matches!(
            err,
            datafusion_ducklake::DuckLakeError::UnsupportedTypeChange { .. }
        ),
        "unexpected error: {err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn append_migrates_legacy_list_catalog_rows() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer.get_or_create_schema("main", None, snapshot).unwrap();
    let (table_id, _) = writer
        .get_or_create_table(schema_id, "t", None, snapshot)
        .unwrap();
    let columns = vec![ColumnDef::new("values", "list<float32>", true).unwrap()];
    let ids = writer.set_columns(table_id, &columns, snapshot).unwrap();
    let list_id = ids[0];
    let old_element_id: i64 = sqlx::query_scalar(
        "SELECT column_id FROM ducklake_column
         WHERE table_id = $1 AND parent_column = $2 AND end_snapshot IS NULL",
    )
    .bind(table_id)
    .bind(list_id)
    .fetch_one(&pool)
    .await
    .unwrap();
    sqlx::query("DELETE FROM ducklake_column WHERE column_id = $1")
        .bind(old_element_id)
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query("UPDATE ducklake_column SET column_type = 'list<float32>' WHERE column_id = $1")
        .bind(list_id)
        .execute(&pool)
        .await
        .unwrap();

    let write = writer
        .begin_write_transaction("main", "t", &columns, WriteMode::Append)
        .unwrap();
    writer
        .register_data_file(
            write.table_id,
            "main",
            "t",
            write.snapshot_id,
            &DataFileInfo::new("data.parquet", 1, 1),
            WriteMode::Append,
            write.base_snapshot_id,
            &columns,
            &write.field_ids,
        )
        .unwrap();

    let versions = sqlx::query_as::<_, (String, i64, Option<i64>)>(
        "SELECT column_type, begin_snapshot, end_snapshot
         FROM ducklake_column
         WHERE table_id = $1 AND column_id = $2
         ORDER BY begin_snapshot",
    )
    .bind(table_id)
    .bind(list_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        versions,
        vec![
            ("list<float32>".into(), snapshot, Some(write.snapshot_id)),
            ("list".into(), write.snapshot_id, None),
        ]
    );

    let rows = sqlx::query_as::<_, (i64, String, String, Option<i64>)>(
        "SELECT column_id, column_name, column_type, parent_column
         FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL
         ORDER BY column_order",
    )
    .bind(table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], (list_id, "values".into(), "list".into(), None));
    assert_eq!(rows[1].1, "element");
    assert_eq!(rows[1].2, "float32");
    assert_eq!(rows[1].3, Some(list_id));
    assert_ne!(rows[1].0, old_element_id);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn append_rejects_a_new_non_nullable_column() {
    let (writer, _pool, _conn, _tmp, _container) = setup().await.unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer.get_or_create_schema("main", None, snapshot).unwrap();
    let (table_id, _) = writer
        .get_or_create_table(schema_id, "t", None, snapshot)
        .unwrap();
    writer.set_columns(table_id, &cols(), snapshot).unwrap();

    let mut extended = cols();
    extended.push(ColumnDef::new("extra", "int64", false).unwrap());
    let err = writer
        .begin_write_transaction("main", "t", &extended, WriteMode::Append)
        .unwrap_err();
    assert!(
        err.to_string().contains("must be nullable"),
        "unexpected error: {err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn set_columns_rejects_an_empty_schema() {
    let (writer, _pool, _conn, _tmp, _container) = setup().await.unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer.get_or_create_schema("main", None, snapshot).unwrap();
    let (table_id, _) = writer
        .get_or_create_table(schema_id, "t", None, snapshot)
        .unwrap();

    let err = writer.set_columns(table_id, &[], snapshot).unwrap_err();
    assert!(
        err.to_string().contains("at least one column"),
        "unexpected error: {err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn get_data_path_errors_when_unset() {
    let container = Postgres::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let conn_str = format!("postgresql://postgres:postgres@127.0.0.1:{}/postgres", port);
    let writer = PostgresSingleCatalogMetadataWriter::new_with_init(&conn_str)
        .await
        .unwrap();

    let err = writer.get_data_path().unwrap_err();
    assert!(
        err.to_string().contains("data_path"),
        "unexpected error: {err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn set_data_path_replaces_rather_than_duplicates() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();

    writer.set_data_path("/tmp/one").unwrap();
    writer.set_data_path("/tmp/two").unwrap();

    let rows: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_metadata WHERE key = 'data_path' AND scope IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(rows, 1);
    assert_eq!(writer.get_data_path().unwrap(), "/tmp/two/");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn unsupported_operations_error() {
    let (writer, _pool, _conn, _tmp, _container) = setup().await.unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer.get_or_create_schema("main", None, snapshot).unwrap();
    let (table_id, _) = writer
        .get_or_create_table(schema_id, "t", None, snapshot)
        .unwrap();
    writer.set_columns(table_id, &cols(), snapshot).unwrap();

    assert!(
        writer
            .promote_column_type(table_id, "id", "varchar")
            .is_err(),
        "type promotion must be rejected"
    );
    assert!(!writer.supports_update(), "UPDATE is not supported");
}

// ---------------------------------------------------------------------------
// Commit atomicity
// ---------------------------------------------------------------------------

/// A write that dies between begin and commit must leave nothing behind. Schema
/// and table visibility is `snapshot >= begin_snapshot` with no check that the
/// snapshot exists, so a row written at begin against a guessed id would surface
/// as soon as any other writer reached that id.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_abandoned_write_leaves_no_phantom_schema_or_table() {
    let (writer, pool, conn_str, _tmp, _container) = setup().await.unwrap();

    // Begin a write against a brand-new schema and table, then abandon it.
    let abandoned = writer
        .begin_write_transaction("ghost_schema", "ghost_table", &cols(), WriteMode::Replace)
        .unwrap();

    // A different writer advances the head past the id the abandoned write saw.
    DuckLakeTableWriter::new(Arc::new(writer), object_store())
        .unwrap()
        .write_table("main", "real", &[batch(vec![1], vec![Some("a")])])
        .await
        .unwrap();

    let head: i64 = sqlx::query_scalar("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert!(
        head >= abandoned.snapshot_id,
        "the head must reach the abandoned write's speculative id for this to be a real test"
    );

    let ghost_schemas: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_schema WHERE schema_name = $1")
            .bind("ghost_schema")
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(ghost_schemas, 0, "abandoned write left a phantom schema");

    let ghost_tables: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_table WHERE table_name = $1")
            .bind("ghost_table")
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(ghost_tables, 0, "abandoned write left a phantom table");

    // And nothing leaks through the read path either.
    let ctx = read_context(&conn_str).await;
    assert!(
        ctx.sql("SELECT * FROM lake.ghost_schema.ghost_table")
            .await
            .is_err(),
        "phantom table is queryable"
    );
}

/// Every committed schema/table row must belong to a snapshot that exists.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn committed_rows_reference_a_real_snapshot() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let tw = DuckLakeTableWriter::new(Arc::new(writer), object_store()).unwrap();
    tw.write_table("main", "t", &[batch(vec![1], vec![None])])
        .await
        .unwrap();
    tw.append_table("main", "t", &[batch(vec![2], vec![None])])
        .await
        .unwrap();

    for table in ["ducklake_schema", "ducklake_table", "ducklake_column"] {
        // `table` is one of the three literals above, not caller input.
        let dangling: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT COUNT(*) FROM {table} x
             LEFT JOIN ducklake_snapshot s ON s.snapshot_id = x.begin_snapshot
             WHERE s.snapshot_id IS NULL"
        )))
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(dangling, 0, "{table} has rows with no backing snapshot");
    }
}

/// Two writers both beginning against an absent table reserve different column
/// ids, and each stamps its own into its staged Parquet as the field_id. Whoever
/// commits second must not silently adopt the winner's ids — the read path
/// null-fills a column whose field_id is missing from the file, so the loser's
/// rows would be catalog-visible but read as NULL.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn concurrent_create_of_the_same_table_conflicts_instead_of_writing_null_columns() {
    use datafusion_ducklake::SnapshotCommitMetadata;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (writer, pool, conn_str, _tmp, _container) = setup().await.unwrap();

    // Both writers observe `main.t` as absent and reserve disjoint column ids.
    let a = writer
        .begin_write_transaction("main", "t", &cols(), WriteMode::Append)
        .unwrap();
    let b = writer
        .begin_write_transaction("main", "t", &cols(), WriteMode::Append)
        .unwrap();
    assert_ne!(
        a.column_ids, b.column_ids,
        "two begins against an absent table must not hand out the same ids"
    );

    // A wins and its column ids become the committed generation.
    writer
        .register_data_file_with_commit_metadata(
            a.table_id,
            "main",
            "t",
            a.snapshot_id,
            &DataFileInfo::new("t/a.parquet", 1024, 1),
            WriteMode::Append,
            a.base_snapshot_id,
            &cols(),
            &a.column_ids,
            &SnapshotCommitMetadata::default(),
            None,
        )
        .unwrap();

    // B's file is already stamped with b.column_ids, so committing it here would
    // register unreadable data.
    let err = writer
        .register_data_file_with_commit_metadata(
            b.table_id,
            "main",
            "t",
            b.snapshot_id,
            &DataFileInfo::new("t/b.parquet", 1024, 1),
            WriteMode::Append,
            b.base_snapshot_id,
            &cols(),
            &b.column_ids,
            &SnapshotCommitMetadata::default(),
            None,
        )
        .unwrap_err();
    assert!(
        matches!(err, datafusion_ducklake::DuckLakeError::Conflict(_)),
        "expected Conflict, got: {err}"
    );

    // Only A's file is registered, and the committed ids are A's.
    let files: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_data_file")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(files, 1, "the conflicting write must not have committed");

    let committed: Vec<i64> = sqlx::query_scalar(
        "SELECT column_id FROM ducklake_column
         WHERE end_snapshot IS NULL ORDER BY column_order",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(committed, a.column_ids);

    // Retrying from a fresh begin picks up the committed ids and succeeds.
    let retry = writer
        .begin_write_transaction("main", "t", &cols(), WriteMode::Append)
        .unwrap();
    assert_eq!(retry.column_ids, a.column_ids);
    writer
        .register_data_file_with_commit_metadata(
            retry.table_id,
            "main",
            "t",
            retry.snapshot_id,
            &DataFileInfo::new("t/b.parquet", 1024, 1),
            WriteMode::Append,
            retry.base_snapshot_id,
            &cols(),
            &retry.column_ids,
            &SnapshotCommitMetadata::default(),
            None,
        )
        .unwrap();

    let provider = PostgresMetadataProvider::new(&conn_str).await.unwrap();
    let snapshot = provider.get_current_snapshot().unwrap();
    assert_eq!(
        provider
            .get_table_row_count(retry.table_id, snapshot)
            .unwrap(),
        2
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn conditional_write_accepts_a_current_base_and_rejects_a_stale_one() {
    use datafusion_ducklake::SnapshotCommitMetadata;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    DuckLakeTableWriter::new(Arc::new(writer.clone()), object_store())
        .unwrap()
        .write_table("main", "t", &[batch(vec![1], vec![None])])
        .await
        .unwrap();

    let base: i64 = sqlx::query_scalar("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();

    let append = |path: &'static str, expected: i64| {
        let w = writer.clone();
        move || {
            let s = w
                .begin_write_transaction("main", "t", &cols(), WriteMode::Append)
                .unwrap();
            w.register_data_file_with_commit_metadata(
                s.table_id,
                "main",
                "t",
                s.snapshot_id,
                &DataFileInfo::new(path, 1024, 1),
                WriteMode::Append,
                s.base_snapshot_id,
                &cols(),
                &s.column_ids,
                &SnapshotCommitMetadata::default(),
                Some(expected),
            )
        }
    };

    // The table's generation has not moved past `base`, so this is accepted.
    append("t/a.parquet", base)().expect("conditional write on a current base");

    // It has now, so replaying the same expectation must conflict rather than commit.
    let err = append("t/b.parquet", base)().unwrap_err();
    assert!(
        matches!(err, datafusion_ducklake::DuckLakeError::Conflict(_)),
        "expected Conflict, got: {err}"
    );
}

// ---------------------------------------------------------------------------
// Snapshot change records + commit metadata (#209 surface)
// ---------------------------------------------------------------------------

async fn changes_for(pool: &PgPool, snapshot_id: i64) -> Option<String> {
    sqlx::query_scalar("SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = $1")
        .bind(snapshot_id)
        .fetch_one(pool)
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn snapshot_changes_record_create_and_insert() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();

    let result = DuckLakeTableWriter::new(Arc::new(writer), object_store())
        .unwrap()
        .write_table("main", "t", &[batch(vec![1], vec![Some("a")])])
        .await
        .unwrap();

    let changes = changes_for(&pool, result.snapshot_id).await.unwrap();
    assert!(
        changes.contains(r#"created_schema:"main""#),
        "missing created_schema in {changes:?}"
    );
    assert!(
        changes.contains(r#"created_table:"main"."t""#),
        "missing created_table in {changes:?}"
    );
    assert!(
        changes.contains(&format!("inserted_into_table:{}", result.table_id)),
        "missing inserted_into_table in {changes:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn replace_records_delete_and_insert() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let tw = DuckLakeTableWriter::new(Arc::new(writer), object_store()).unwrap();

    tw.write_table("main", "t", &[batch(vec![1], vec![Some("a")])])
        .await
        .unwrap();
    let second = tw
        .write_table("main", "t", &[batch(vec![2], vec![Some("b")])])
        .await
        .unwrap();

    let changes = changes_for(&pool, second.snapshot_id).await.unwrap();
    assert!(
        changes.contains(&format!("deleted_from_table:{}", second.table_id)),
        "missing deleted_from_table in {changes:?}"
    );
    assert!(
        changes.contains(&format!("inserted_into_table:{}", second.table_id)),
        "missing inserted_into_table in {changes:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn every_snapshot_has_exactly_one_change_row() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let tw = DuckLakeTableWriter::new(Arc::new(writer), object_store()).unwrap();

    tw.write_table("main", "t", &[batch(vec![1], vec![None])])
        .await
        .unwrap();
    tw.append_table("main", "t", &[batch(vec![2], vec![None])])
        .await
        .unwrap();

    let orphans: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ducklake_snapshot s
         LEFT JOIN ducklake_snapshot_changes c ON c.snapshot_id = s.snapshot_id
         WHERE c.snapshot_id IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(orphans, 0, "every snapshot needs a change row");

    let snapshots: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();
    let change_rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_snapshot_changes")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(snapshots, change_rows);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn commit_metadata_is_persisted() {
    use datafusion_ducklake::SnapshotCommitMetadata;
    use datafusion_ducklake::metadata_writer::DataFileInfo;

    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let setup_result = writer
        .begin_write_transaction("main", "t", &cols(), WriteMode::Append)
        .unwrap();

    let meta = SnapshotCommitMetadata::new()
        .with_author("alice")
        .with_message("nightly load")
        .with_extra_info("job=42");

    let ids = writer
        .register_data_file_with_commit_metadata(
            setup_result.table_id,
            "main",
            "t",
            setup_result.snapshot_id,
            &DataFileInfo::new("t/data.parquet", 1024, 1),
            WriteMode::Append,
            setup_result.base_snapshot_id,
            &cols(),
            &setup_result.column_ids,
            &meta,
            None,
        )
        .unwrap();

    let (author, message, extra): (Option<String>, Option<String>, Option<String>) =
        sqlx::query_as(
            "SELECT author, commit_message, commit_extra_info
             FROM ducklake_snapshot_changes WHERE snapshot_id = $1",
        )
        .bind(ids.snapshot_id)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(author.as_deref(), Some("alice"));
    assert_eq!(message.as_deref(), Some("nightly load"));
    assert_eq!(extra.as_deref(), Some("job=42"));
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn partition_ddl_records_altered_table() {
    use datafusion_ducklake::PartitionTransform;

    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    let (schema_id, _) = writer.get_or_create_schema("main", None, snapshot).unwrap();
    let (table_id, _) = writer
        .get_or_create_table(schema_id, "t", None, snapshot)
        .unwrap();
    writer.set_columns(table_id, &cols(), snapshot).unwrap();

    let ddl_snapshot = writer
        .set_partition_spec(
            table_id,
            &[("name".to_string(), PartitionTransform::Identity)],
        )
        .unwrap();

    let changes = changes_for(&pool, ddl_snapshot).await.unwrap();
    assert_eq!(changes, format!("altered_table:{table_id}"));
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn from_pool_shares_an_existing_connection_pool() {
    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    DuckLakeTableWriter::new(Arc::new(writer), object_store())
        .unwrap()
        .write_table("main", "t", &[batch(vec![1], vec![Some("a")])])
        .await
        .unwrap();

    let adopted = PostgresSingleCatalogMetadataWriter::from_pool(pool.clone())
        .await
        .unwrap();
    assert_eq!(adopted.catalog_id(), None);
    let head: i64 = sqlx::query_scalar("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(head, 1);
}

/// `finish_with_deletes(&[])` must be a plain append here too.
///
/// This writer supports ordinary multi-file (partitioned) writes but not
/// positional-delete commits, so routing an empty-delete finish through the
/// delete-carrying commit failed as unsupported — after uploading, leaving orphaned
/// objects — even though the identical append commits fine. The DuckDB backend covers
/// the same class without Docker; this pins it for the second such backend.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn empty_delete_finish_commits_a_partitioned_append() {
    use datafusion_ducklake::PartitionTransform;

    let (writer, pool, conn_str, _tmp, _container) = setup().await.unwrap();
    let writer = Arc::new(writer);

    // Seed through the ordinary write path so the table is fully published, then
    // adopt a partition spec on `name`.
    let seeded = DuckLakeTableWriter::new(
        Arc::clone(&writer) as Arc<dyn MetadataWriter>,
        object_store(),
    )
    .unwrap()
    .write_table("main", "t", &[batch(vec![0], vec![Some("seed")])])
    .await
    .unwrap();
    writer
        .set_partition_spec(
            seeded.table_id,
            &[("name".to_string(), PartitionTransform::Identity)],
        )
        .unwrap();

    let arrow_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let tw = DuckLakeTableWriter::new(
        Arc::clone(&writer) as Arc<dyn MetadataWriter>,
        object_store(),
    )
    .unwrap();
    let mut session = tw
        .begin_write("main", "t", arrow_schema.as_ref(), WriteMode::Append)
        .unwrap();
    // Two distinct names -> two partition files -> the multi-file commit.
    session
        .write_batch(&batch(vec![1, 2, 3], vec![Some("a"), Some("b"), Some("a")]))
        .unwrap();
    let committed = session
        .finish_with_deletes(&[])
        .await
        .expect("an empty-delete finish is a plain append and must commit here");
    assert_eq!(committed.files_written, 2, "one file per name");
    assert_eq!(committed.records_written, 3);

    // Both appended files registered against the ONE committed snapshot, each with
    // its own partition value.
    let files: Vec<(i64, Option<String>)> = sqlx::query_as(
        "SELECT df.begin_snapshot, fpv.partition_value
         FROM ducklake_data_file AS df
         LEFT JOIN ducklake_file_partition_value AS fpv
           ON fpv.data_file_id = df.data_file_id
         WHERE df.table_id = $1 AND df.begin_snapshot = $2
         ORDER BY fpv.partition_value",
    )
    .bind(seeded.table_id)
    .bind(committed.snapshot_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(files.len(), 2, "both partition files registered: {files:?}");
    assert_eq!(
        files.iter().map(|(_, v)| v.clone()).collect::<Vec<_>>(),
        vec![Some("a".to_string()), Some("b".to_string())],
    );

    // And every row reads back: the seed plus the three appended.
    let ctx = read_context(&conn_str).await;
    let rows = ctx
        .sql("SELECT count(*) FROM lake.main.t")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(
        rows[0]
            .column(0)
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap()
            .value(0),
        4
    );
}

/// An empty inlined-data registry answers for the snapshots up to the
/// catalog's head, never above it. `DuckLakeCatalog::with_snapshot` accepts a
/// snapshot the catalog has not reached, and a later commit can inline rows
/// that a read at that snapshot sees.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_empty_inlined_registry_answers_up_to_the_head() {
    let (writer, _pool, conn_str, _tmp, _container) = setup().await.unwrap();
    let written = DuckLakeTableWriter::new(Arc::new(writer), object_store())
        .unwrap()
        .write_table("main", "t", &[batch(vec![1, 2, 3], vec![None, None, None])])
        .await
        .unwrap();
    let (table_id, head) = (written.table_id, written.snapshot_id);
    let provider = PostgresMetadataProvider::new(&conn_str).await.unwrap();
    let absent_through = |snapshot_id: i64| {
        provider
            .scan_inlined_data_noting_absence(table_id, snapshot_id, &[], None)
            .unwrap()
            .absent_through
    };

    assert_eq!(absent_through(head - 1), Some(head - 1));
    assert_eq!(absent_through(head), Some(head));
    assert_eq!(
        absent_through(head + 100),
        Some(head),
        "never above the head"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn sql_create_table_as_select_commits_rows_in_one_snapshot() {
    let (writer, _pool, conn_str, _tmp, _container) = setup().await.unwrap();

    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();
    let provider = PostgresMetadataProvider::new(&conn_str).await.unwrap();
    let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer)).unwrap();
    let head = catalog.provider().get_current_snapshot().unwrap();
    let catalog = Arc::new(catalog);
    let ctx = SessionContext::new();
    ctx.register_catalog(
        "lake",
        Arc::clone(&catalog) as Arc<dyn datafusion::catalog::CatalogProvider>,
    );
    ctx.register_batch(
        "source",
        batch(vec![1, 2, 3], vec![Some("one"), None, Some("three")]),
    )
    .unwrap();

    execute_ducklake_sql(
        &ctx,
        &catalog,
        "CREATE TABLE lake.main.picked AS SELECT id, name FROM source WHERE id <> 2 ORDER BY id",
    )
    .await
    .unwrap();

    let provider = PostgresMetadataProvider::new(&conn_str).await.unwrap();
    assert_eq!(provider.get_current_snapshot().unwrap(), head + 1);
    let ctx = read_context(&conn_str).await;
    let batches = ctx
        .sql("SELECT id, name FROM lake.main.picked ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let ids = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let names = arrow::compute::cast(batches[0].column(1), &DataType::Utf8).unwrap();
    let names = names.as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!(ids.values(), &[1, 3]);
    assert_eq!(
        names.iter().collect::<Vec<_>>(),
        vec![Some("one"), Some("three")]
    );
}

/// Building a table reads no file's column statistics: a roll-up of
/// `ducklake_file_column_stats` grows with every file the table holds (#404).
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn building_a_table_reads_no_file_column_stats() {
    use datafusion::catalog::CatalogProvider;
    use datafusion::common::stats::Precision;
    use testcontainers::ImageExt;

    let container = Postgres::default()
        .with_cmd(["-c", "fsync=off", "-c", "shared_preload_libraries=pg_stat_statements"])
        .start()
        .await
        .unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let conn_str = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
    let pool = PgPool::connect(&conn_str).await.unwrap();
    sqlx::query("CREATE EXTENSION pg_stat_statements")
        .execute(&pool)
        .await
        .unwrap();

    let writer = PostgresSingleCatalogMetadataWriter::new_with_init(&conn_str)
        .await
        .unwrap()
        .with_data_inlining_row_limit(0);
    let tmp = TempDir::new().unwrap();
    let data_path = tmp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let tw = DuckLakeTableWriter::new(Arc::new(writer), object_store()).unwrap();
    tw.write_table("main", "t", &[batch(vec![1, 2], vec![Some("a"), None])])
        .await
        .unwrap();
    for id in 3..6 {
        tw.append_table("main", "t", &[batch(vec![id], vec![Some("b")])])
            .await
            .unwrap();
    }

    let provider = PostgresMetadataProvider::new(&conn_str).await.unwrap();
    let catalog = DuckLakeCatalog::new(provider).unwrap();
    let schema = catalog.schema("main").unwrap();
    sqlx::query("SELECT pg_stat_statements_reset()")
        .execute(&pool)
        .await
        .unwrap();
    let table = schema.table("t").await.unwrap().unwrap();
    let file_column_stats_reads: i64 = sqlx::query_scalar(
        "SELECT COALESCE(SUM(calls), 0)::BIGINT FROM pg_stat_statements
         WHERE query LIKE '%ducklake_file_column_stats%'
           AND query NOT LIKE '%pg_stat_statements%'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        file_column_stats_reads, 0,
        "building a table must not read ducklake_file_column_stats"
    );

    // The table's size comes from `ducklake_table_stats`; no per-column size
    // is summed over its files.
    let statistics = table.statistics().expect("table statistics");
    assert!(matches!(
        statistics.total_byte_size,
        Precision::Inexact(bytes) if bytes > 0
    ));
    assert!(
        statistics
            .column_statistics
            .iter()
            .all(|column| column.byte_size == Precision::Absent)
    );
}

/// Trailing scalar chunks must keep every field of the preceding array chunks,
/// and duplicate detection must cover the whole file, not just each chunk.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn column_stats_cross_batch_boundary() {
    use datafusion_ducklake::metadata_writer::ColumnStat;
    use sqlx::Row;

    let (writer, pool, _conn, _tmp, _container) = setup().await.unwrap();
    // A statement trigger sees each completed insertion, including the scalar
    // fallback, without relying on a server extension or writer internals.
    sqlx::raw_sql(
        "CREATE TABLE stat_batch_sizes (row_count BIGINT);
         CREATE FUNCTION record_stat_batch() RETURNS TRIGGER LANGUAGE plpgsql AS $$
         BEGIN
             INSERT INTO stat_batch_sizes SELECT COUNT(*) FROM inserted_stats;
             RETURN NULL;
         END $$;
         CREATE TRIGGER record_stat_batch AFTER INSERT ON ducklake_file_column_stats
         REFERENCING NEW TABLE AS inserted_stats
         FOR EACH STATEMENT EXECUTE FUNCTION record_stat_batch()",
    )
    .execute(&pool)
    .await
    .unwrap();
    let columns: Vec<_> = (0..1026)
        .map(|i| {
            let data_type = if i == 1025 {
                "varchar"
            } else {
                "double"
            };
            ColumnDef::new(format!("v{i}"), data_type, true).unwrap()
        })
        .collect();
    let begin = writer
        .begin_write_transaction("main", "stats", &columns, WriteMode::Append)
        .unwrap();
    let mut stats: Vec<_> = begin
        .column_ids
        .iter()
        .enumerate()
        .map(|(i, &column_id)| ColumnStat {
            column_id,
            min_value: match i % 3 {
                0 => None,
                1 => Some("bad\0bound".into()),
                _ => Some(i.to_string()),
            },
            max_value: Some((i + 10000).to_string()),
            null_count: (i % 4 != 0).then_some(i as i64),
            value_count: (i % 5 != 0).then_some((2000 - i) as i64),
            contains_nan: match i % 3 {
                0 => None,
                1 => Some(false),
                _ => Some(true),
            },
            column_size_bytes: (i % 7 != 0).then_some((i * 3) as i64),
        })
        .collect();
    // The last value exceeds the array byte cap, after a full count-bounded
    // chunk and a short scalar chunk. It must still make progress unchanged.
    stats[1025].min_value = Some("x".repeat(65537));
    stats[1025].max_value = Some("z".repeat(65537));
    stats[1025].contains_nan = None;
    let mut file = DataFileInfo::new("stats.parquet", 4096, 2000).with_column_stats(stats.clone());
    writer
        .register_data_file(
            begin.table_id,
            "main",
            "stats",
            begin.snapshot_id,
            &file,
            WriteMode::Append,
            begin.base_snapshot_id,
            &columns,
            &begin.column_ids,
        )
        .unwrap();
    let rows = sqlx::query(
        "SELECT column_id, min_value, max_value, null_count, value_count,
                contains_nan, column_size_bytes, extra_stats
         FROM ducklake_file_column_stats WHERE table_id = $1 ORDER BY column_id",
    )
    .bind(begin.table_id)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(rows.len(), stats.len());
    for (row, mut expected) in rows.iter().zip(stats) {
        expected.min_value = expected.min_value.filter(|text| !text.contains('\0'));
        assert_eq!(
            ColumnStat {
                column_id: row.get("column_id"),
                min_value: row.get("min_value"),
                max_value: row.get("max_value"),
                null_count: row.get("null_count"),
                value_count: row.get("value_count"),
                contains_nan: row.get("contains_nan"),
                column_size_bytes: row.get("column_size_bytes"),
            },
            expected
        );
        assert_eq!(row.get::<Option<String>, _>("extra_stats"), None);
    }

    let batches: Vec<i64> =
        sqlx::query_scalar("SELECT row_count FROM stat_batch_sizes ORDER BY row_count DESC")
            .fetch_all(&pool)
            .await
            .unwrap();
    // The count cap splits the first 1,025 stats; the byte cap keeps the final
    // oversized bound scalar instead of combining it with the preceding stat.
    assert_eq!(batches, vec![1024, 1, 1]);

    file.column_stats[1024].column_id = file.column_stats[0].column_id;
    let begin = writer
        .begin_write_transaction("main", "stats", &columns, WriteMode::Append)
        .unwrap();
    let err = writer
        .register_data_file(
            begin.table_id,
            "main",
            "stats",
            begin.snapshot_id,
            &file,
            WriteMode::Append,
            begin.base_snapshot_id,
            &columns,
            &begin.column_ids,
        )
        .unwrap_err();
    assert!(err.to_string().contains("more than once"));
    let files: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_data_file")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(files, 1, "a rejected file must not be published");
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "measurement; run with --ignored --nocapture"]
async fn measure_column_stats_writes() {
    let (writer, _pool, _conn, _tmp, _container) = setup().await.unwrap();
    let tw = DuckLakeTableWriter::new(Arc::new(writer), object_store()).unwrap();
    let input = batch((0..4096).collect(), vec![Some("value"); 4096]);
    let started = std::time::Instant::now();
    tw.write_table("main", "stats", std::slice::from_ref(&input))
        .await
        .unwrap();
    for _ in 1..256 {
        tw.append_table("main", "stats", std::slice::from_ref(&input))
            .await
            .unwrap();
    }
    eprintln!("256 writes of 4096 rows: {:?}", started.elapsed());
}
