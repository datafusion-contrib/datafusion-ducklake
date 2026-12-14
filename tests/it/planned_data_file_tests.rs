//! A scan attaches to each data file it plans what the catalog records of the
//! file ([`PlannedDataFile`]), so a caller can take those facts from the plan
//! instead of listing the files a second time.
//!
//! Each test plans a scan through one of the scan's read paths, and checks two
//! things: every data file of the plan carries the facts, and the facts are the
//! catalog's own. The expected values are the rows of `ducklake_data_file`,
//! read with SQL, for the files that [`DuckLakeTable::files_matching`] lists
//! at the scan's snapshot. A wrong `row_id_start` would place a file's rows at
//! the wrong rowids, so the values matter as much as their presence.

#![cfg(all(feature = "write-sqlite", feature = "metadata-sqlite"))]

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{Int32Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use datafusion::catalog::TableProvider;
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Literal;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::*;
use object_store::local::LocalFileSystem;
use sqlx::Row;
use sqlx::sqlite::SqlitePool;
use tempfile::TempDir;

use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeTable, DuckLakeTableWriter, MergeOptions, MetadataWriter,
    PlannedDataFile, SqliteMetadataProvider, SqliteMetadataWriter,
};

fn table_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
    ]))
}

fn object_store() -> Arc<dyn object_store::ObjectStore> {
    Arc::new(LocalFileSystem::new())
}

fn batch(ids: Vec<i32>, vals: Vec<i32>) -> RecordBatch {
    RecordBatch::try_new(
        table_schema(),
        vec![Arc::new(Int32Array::from(ids)), Arc::new(Int32Array::from(vals))],
    )
    .unwrap()
}

fn db_url(temp: &TempDir) -> String {
    format!("sqlite:{}?mode=rwc", temp.path().join("test.db").display())
}

/// A writer that writes every row, and every deletion, to Parquet.
async fn writer(temp: &TempDir, init: bool) -> SqliteMetadataWriter {
    let writer = match init {
        true => SqliteMetadataWriter::new_with_init(&db_url(temp)).await,
        false => SqliteMetadataWriter::new(&db_url(temp)).await,
    }
    .unwrap()
    .with_data_inlining_row_limit(0);
    writer
        .set_global_setting("data_inlining_row_limit", "0")
        .unwrap();
    writer
}

/// `main.t` with one data file of `ids`.
async fn seed(temp: &TempDir, ids: Vec<i32>) {
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let writer = writer(temp, true).await;
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let vals = ids.iter().map(|id| id * 10).collect();
    DuckLakeTableWriter::new(Arc::new(writer), object_store())
        .unwrap()
        .write_table("main", "t", &[batch(ids, vals)])
        .await
        .unwrap();
}

/// One more data file of `ids` in `main.t`.
async fn append(temp: &TempDir, ids: Vec<i32>) {
    let vals = ids.iter().map(|id| id * 10).collect();
    DuckLakeTableWriter::new(Arc::new(writer(temp, false).await), object_store())
        .unwrap()
        .append_table("main", "t", &[batch(ids, vals)])
        .await
        .unwrap();
}

/// A writable catalog over the database.
async fn writable_catalog(temp: &TempDir) -> DuckLakeCatalog {
    let provider = SqliteMetadataProvider::new(&db_url(temp)).await.unwrap();
    DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer(temp, false).await)).unwrap()
}

/// Run `sql`, a DML statement, and return the rows it reports.
async fn run_dml(temp: &TempDir, sql: &str) -> u64 {
    let ctx = SessionContext::new();
    ctx.register_catalog("ducklake", Arc::new(writable_catalog(temp).await));
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .expect("DML yields a UInt64 count")
        .value(0)
}

/// Merge `main.t`'s small files into one partial file.
async fn merge(temp: &TempDir) {
    let ctx = SessionContext::new();
    ctx.register_catalog("ducklake", Arc::new(writable_catalog(temp).await));
    let table = table_of(&ctx).await;
    let result = as_ducklake(&table)
        .merge_adjacent_files(&ctx.state(), MergeOptions::default())
        .await
        .unwrap();
    assert_eq!(result.files_created, 1, "the merge wrote one file");
}

/// The catalog's newest snapshot.
async fn head(temp: &TempDir) -> i64 {
    let pool = SqlitePool::connect(&db_url(temp)).await.unwrap();
    sqlx::query("SELECT MAX(snapshot_id) FROM ducklake_snapshot")
        .fetch_one(&pool)
        .await
        .unwrap()
        .try_get::<i64, _>(0)
        .unwrap()
}

/// A session that reads `catalog` as `ducklake`, splitting every file into
/// byte ranges across four partitions, as a large scan is split.
fn session(catalog: DuckLakeCatalog) -> SessionContext {
    let config = SessionConfig::new()
        .with_target_partitions(4)
        .set_usize("datafusion.optimizer.repartition_file_min_size", 1);
    let ctx = SessionContext::new_with_config(config);
    ctx.register_catalog("ducklake", Arc::new(catalog));
    ctx
}

async fn table_of(ctx: &SessionContext) -> Arc<dyn TableProvider> {
    ctx.catalog("ducklake")
        .unwrap()
        .schema("main")
        .unwrap()
        .table("t")
        .await
        .unwrap()
        .unwrap()
}

fn as_ducklake(table: &Arc<dyn TableProvider>) -> &DuckLakeTable {
    (table.as_ref() as &dyn std::any::Any)
        .downcast_ref::<DuckLakeTable>()
        .expect("provider is a DuckLakeTable")
}

/// `row_id_start`, `record_count`, `begin_snapshot` and `partial_max` of one
/// data file.
type Facts = (Option<i64>, Option<i64>, Option<i64>, Option<i64>);

fn facts_of(file: &PlannedDataFile) -> Facts {
    (
        file.row_id_start,
        file.record_count,
        file.begin_snapshot,
        file.partial_max,
    )
}

/// The facts the catalog records of every data file `table` reads at its
/// snapshot, by data file id. `files_matching` gives the files; the values are
/// the columns of their `ducklake_data_file` rows, read here with SQL, so they
/// do not pass through the conversion that the scan uses.
async fn catalog_facts(temp: &TempDir, table: &DuckLakeTable) -> BTreeMap<i64, Facts> {
    let everything: Arc<dyn PhysicalExpr> =
        Arc::new(Literal::new(ScalarValue::Boolean(Some(true))));
    let listed = table.files_matching(&everything).unwrap();
    let pool = SqlitePool::connect(&db_url(temp)).await.unwrap();
    let mut facts = BTreeMap::new();
    for file in listed.iter() {
        let row = sqlx::query(
            "SELECT row_id_start, record_count, begin_snapshot, partial_max \
             FROM ducklake_data_file WHERE data_file_id = ?",
        )
        .bind(file.data_file_id)
        .fetch_one(&pool)
        .await
        .unwrap();
        facts.insert(
            file.data_file_id,
            (
                row.try_get(0).unwrap(),
                row.try_get(1).unwrap(),
                row.try_get(2).unwrap(),
                row.try_get(3).unwrap(),
            ),
        );
    }
    facts
}

/// Each Parquet file range `plan` reads: its path, and the facts it carries.
fn planned(plan: &Arc<dyn ExecutionPlan>) -> Vec<(String, Option<PlannedDataFile>)> {
    let mut out = Vec::new();
    plan.apply(|node| {
        if let Some(config) = node
            .downcast_ref::<DataSourceExec>()
            .and_then(|exec| exec.data_source().downcast_ref::<FileScanConfig>())
        {
            for file in config.file_groups.iter().flat_map(|group| group.iter()) {
                out.push((
                    file.object_meta.location.to_string(),
                    file.extensions.get::<PlannedDataFile>().cloned(),
                ));
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    out
}

/// Every file range of `plan` carries facts, and they are the catalog's facts
/// of `table`'s files: each data file it lists is in the plan, with the same
/// values in each of its ranges. Returns the ranges the plan reads.
async fn assert_planned_facts(
    temp: &TempDir,
    plan: &Arc<dyn ExecutionPlan>,
    table: &DuckLakeTable,
) -> usize {
    let catalog = catalog_facts(temp, table).await;
    let ranges = planned(plan);
    let mut seen = BTreeMap::new();
    for (path, facts) in &ranges {
        let facts = facts
            .as_ref()
            .unwrap_or_else(|| panic!("{path} carries no catalog facts"));
        let listed = catalog
            .get(&facts.data_file_id)
            .unwrap_or_else(|| panic!("{path}: the catalog lists no file {facts:?}"));
        assert_eq!(
            &facts_of(facts),
            listed,
            "{path}: the facts are the catalog's"
        );
        seen.insert(facts.data_file_id, facts_of(facts));
    }
    assert_eq!(seen, catalog, "the plan reads every file the catalog lists");
    ranges.len()
}

/// Files without deletes, and a file with a delete file, read through the
/// session's planner, which splits the files into byte ranges.
#[tokio::test(flavor = "multi_thread")]
async fn every_file_of_a_scan_carries_the_catalogs_facts() {
    let temp = TempDir::new().unwrap();
    seed(&temp, (0..100).collect()).await;
    append(&temp, (100..200).collect()).await;
    append(&temp, (200..300).collect()).await;
    assert_eq!(
        run_dml(&temp, "DELETE FROM ducklake.main.t WHERE id = 150").await,
        1
    );

    let provider = SqliteMetadataProvider::new(&db_url(&temp)).await.unwrap();
    let ctx = session(DuckLakeCatalog::new(provider).unwrap());
    let plan = ctx
        .sql("SELECT id, val FROM ducklake.main.t WHERE val >= 0")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let table = table_of(&ctx).await;
    let table = as_ducklake(&table);
    let facts = catalog_facts(&temp, table).await;
    assert_eq!(facts.len(), 3, "three data files");
    let ranges = assert_planned_facts(&temp, &plan, table).await;
    assert!(ranges > 3, "the planner split the files: {ranges} ranges");
    let starts: Vec<Option<i64>> = facts.values().map(|f| f.0).collect();
    assert_eq!(starts, vec![Some(0), Some(100), Some(200)]);
    let counts: Vec<Option<i64>> = facts.values().map(|f| f.1).collect();
    assert_eq!(counts, vec![Some(100); 3], "counts are before deletes");
    let added: Vec<i64> = facts.values().map(|f| f.2.unwrap()).collect();
    assert!(
        added.windows(2).all(|pair| pair[0] < pair[1]),
        "each file has the snapshot of its own write: {added:?}"
    );
}

/// A scan that projects `rowid` reads each file with its `row_id_start`.
#[tokio::test(flavor = "multi_thread")]
async fn a_rowid_scan_carries_the_catalogs_facts() {
    let temp = TempDir::new().unwrap();
    seed(&temp, (0..10).collect()).await;
    append(&temp, (10..20).collect()).await;
    assert_eq!(
        run_dml(&temp, "DELETE FROM ducklake.main.t WHERE id = 3").await,
        1
    );

    let provider = SqliteMetadataProvider::new(&db_url(&temp)).await.unwrap();
    let ctx = session(
        DuckLakeCatalog::new(provider)
            .unwrap()
            .with_row_lineage(true),
    );
    let table = table_of(&ctx).await;
    let rowid = table.schema().index_of("rowid").unwrap();
    let plan = table
        .scan(&ctx.state(), Some(&[0, rowid]), &[], None)
        .await
        .unwrap();
    assert_planned_facts(&temp, &plan, as_ducklake(&table)).await;
}

/// `main.t` with three files merged into one partial file. Returns the
/// snapshot before the last of the three, at which a read sees four rows.
async fn merged_partial_file(temp: &TempDir) -> i64 {
    seed(temp, vec![1, 2]).await;
    append(temp, vec![3, 4]).await;
    let past = head(temp).await;
    append(temp, vec![5, 6]).await;
    merge(temp).await;
    past
}

/// Read `main.t` at `past`, below the merged file's `partial_max`, and check
/// the facts of the plan and the rows of the read.
async fn assert_partial_file_read(temp: &TempDir, past: i64) {
    let provider = Arc::new(SqliteMetadataProvider::new(&db_url(temp)).await.unwrap());
    let ctx = session(DuckLakeCatalog::with_snapshot(provider, past).unwrap());
    let table = table_of(&ctx).await;
    let facts = catalog_facts(temp, as_ducklake(&table)).await;
    assert_eq!(facts.len(), 1, "one merged file: {facts:?}");
    let (_, _, begin_snapshot, partial_max) = *facts.values().next().unwrap();
    assert!(
        partial_max.is_some_and(|max| max > past),
        "the merged file holds rows newer than the read: {facts:?}"
    );
    assert_ne!(begin_snapshot, partial_max, "two distinct facts: {facts:?}");
    let plan = table.scan(&ctx.state(), None, &[], None).await.unwrap();
    assert_planned_facts(temp, &plan, as_ducklake(&table)).await;

    let rows = datafusion::physical_plan::collect(plan, ctx.task_ctx())
        .await
        .unwrap()
        .iter()
        .map(RecordBatch::num_rows)
        .sum::<usize>();
    assert_eq!(rows, 4, "the read sees the rows of its snapshot");
}

/// A merged partial file read at a snapshot below its `partial_max` goes
/// through the snapshot-filtered read path, and carries the facts the catalog
/// records at that snapshot.
#[tokio::test(flavor = "multi_thread")]
async fn a_partial_file_read_in_the_past_carries_the_catalogs_facts() {
    let temp = TempDir::new().unwrap();
    let past = merged_partial_file(&temp).await;
    assert_partial_file_read(&temp, past).await;
}

/// The same read of a partial file that has a name mapping. The scan plans
/// such a file on its own, through a different builder.
#[tokio::test(flavor = "multi_thread")]
async fn a_name_mapped_partial_file_carries_the_catalogs_facts() {
    let temp = TempDir::new().unwrap();
    let past = merged_partial_file(&temp).await;

    let pool = SqlitePool::connect(&db_url(&temp)).await.unwrap();
    sqlx::query(
        "INSERT INTO ducklake_column_mapping(mapping_id, table_id, type) \
         SELECT 7, table_id, 'map_by_name' FROM ducklake_data_file \
         WHERE end_snapshot IS NULL",
    )
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO ducklake_name_mapping(\
            mapping_id, column_id, source_name, target_field_id, parent_column, is_partition) \
         SELECT 7, column_id, column_name, column_id, NULL, 0 FROM ducklake_column \
         WHERE end_snapshot IS NULL",
    )
    .execute(&pool)
    .await
    .unwrap();
    let mapped =
        sqlx::query("UPDATE ducklake_data_file SET mapping_id = 7 WHERE end_snapshot IS NULL")
            .execute(&pool)
            .await
            .unwrap()
            .rows_affected();
    assert_eq!(mapped, 1, "the merged file has the mapping");
    pool.close().await;

    assert_partial_file_read(&temp, past).await;
}
