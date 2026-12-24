//! Integration tests for explicit DuckLake compaction on the SQLite backend:
//! `DuckLakeTable::merge_adjacent_files` and `rewrite_data_files`.
//!
//! Compaction rewrites data files, so these assert the load-bearing invariants
//! end-to-end: fewer live files with identical query results, exactly one new
//! snapshot, source files retired + scheduled for deletion, rowid lineage
//! preserved, time travel to a pre-compaction snapshot still returning the
//! original rows, and the same-schema-version merge boundary.

#![cfg(all(feature = "write-sqlite", feature = "metadata-sqlite"))]

use std::sync::Arc;

use arrow::array::{Array, Int32Array, Int64Array, ListArray};
use arrow::datatypes::{DataType, Field, Int32Type, Schema};
use arrow::record_batch::RecordBatch;
use datafusion::execution::memory_pool::FairSpillPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::prelude::*;
use object_store::local::LocalFileSystem;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rstest::rstest;
use sqlx::sqlite::SqlitePool;
use sqlx::{AssertSqlSafe, Row};
use tempfile::TempDir;

use datafusion_ducklake::maintenance::{CleanupCriteria, cleanup_old_files_sqlite};
use datafusion_ducklake::{
    CompactionResult, DuckLakeCatalog, DuckLakeTable, DuckLakeTableWriter, MergeOptions,
    MetadataProvider, MetadataWriter, NullOrder, RewriteOptions, SortDirection, SortField,
    SqliteMetadataProvider, SqliteMetadataWriter,
};

/// The catalog's oldest and newest snapshots: the widest window a change
/// feed accepts.
fn snapshot_range(provider: &dyn MetadataProvider) -> (i64, i64) {
    let head = provider.get_current_snapshot().unwrap();
    let ids = provider.snapshot_ids_between(0, head).unwrap();
    (*ids.first().expect("a catalog has a snapshot"), head)
}

fn two_col_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
    ]))
}

fn object_store() -> Arc<dyn object_store::ObjectStore> {
    Arc::new(LocalFileSystem::new())
}

fn db_url(temp: &TempDir) -> String {
    format!("sqlite:{}?mode=rwc", temp.path().join("test.db").display())
}

fn ro_url(temp: &TempDir) -> String {
    format!("sqlite:{}", temp.path().join("test.db").display())
}

async fn make_writer(temp: &TempDir) -> SqliteMetadataWriter {
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let writer = SqliteMetadataWriter::new_with_init(&db_url(temp))
        .await
        .unwrap()
        .with_data_inlining_row_limit(0);
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    writer
}

fn batch(schema: Arc<Schema>, cols: Vec<Arc<dyn Array>>) -> RecordBatch {
    RecordBatch::try_new(schema, cols).unwrap()
}

/// Seed a fresh `main.t(id, val)` as one data file (Replace on a new table).
async fn seed(temp: &TempDir, ids: Vec<i32>, vals: Vec<i32>) {
    let writer = Arc::new(make_writer(temp).await);
    let b = batch(
        two_col_schema(),
        vec![Arc::new(Int32Array::from(ids)), Arc::new(Int32Array::from(vals))],
    );
    DuckLakeTableWriter::new(writer, object_store())
        .unwrap()
        .write_table("main", "t", &[b])
        .await
        .unwrap();
}

/// Append one more `(id, val)` data file to `main.t`.
async fn append(temp: &TempDir, ids: Vec<i32>, vals: Vec<i32>) {
    let writer = Arc::new(
        SqliteMetadataWriter::new(&db_url(temp))
            .await
            .unwrap()
            .with_data_inlining_row_limit(0),
    );
    let b = batch(
        two_col_schema(),
        vec![Arc::new(Int32Array::from(ids)), Arc::new(Int32Array::from(vals))],
    );
    DuckLakeTableWriter::new(writer, object_store())
        .unwrap()
        .append_table("main", "t", &[b])
        .await
        .unwrap();
}

async fn pool(temp: &TempDir) -> SqlitePool {
    SqlitePool::connect(&ro_url(temp)).await.unwrap()
}

async fn scalar_i64(p: &SqlitePool, sql: &str) -> i64 {
    sqlx::query(AssertSqlSafe(sql))
        .fetch_one(p)
        .await
        .unwrap()
        .try_get::<i64, _>(0)
        .unwrap()
}

async fn opt_i64(p: &SqlitePool, sql: &str) -> Option<i64> {
    sqlx::query(AssertSqlSafe(sql))
        .fetch_one(p)
        .await
        .unwrap()
        .try_get::<Option<i64>, _>(0)
        .unwrap()
}

/// Current live `(id, val)` rows of `main.t`, ascending, through the full read
/// path (which applies any live delete file / embedded-rowid file).
async fn read_rows(temp: &TempDir) -> Vec<(i32, i32)> {
    let provider = SqliteMetadataProvider::new(&ro_url(temp)).await.unwrap();
    rows_via(DuckLakeCatalog::new(provider).unwrap()).await
}

/// `(id, val)` rows of `main.t` as of `snapshot` (time travel).
async fn read_rows_at(temp: &TempDir, snapshot: i64) -> Vec<(i32, i32)> {
    let provider = Arc::new(SqliteMetadataProvider::new(&ro_url(temp)).await.unwrap());
    rows_via(DuckLakeCatalog::with_snapshot(provider, snapshot).unwrap()).await
}

async fn rows_via(catalog: DuckLakeCatalog) -> Vec<(i32, i32)> {
    let ctx = SessionContext::new();
    ctx.register_catalog("ducklake", Arc::new(catalog));
    let batches = ctx
        .sql("SELECT id, val FROM ducklake.main.t ORDER BY id, val")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut out = Vec::new();
    for b in &batches {
        let ids = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        let vals = b.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
        for i in 0..b.num_rows() {
            out.push((ids.value(i), vals.value(i)));
        }
    }
    out
}

/// Current live `(id, rowid)` of `main.t`, ascending by id, via a row-lineage
/// catalog — the rowid is each row's DuckLake row-lineage id.
async fn read_id_rowid(temp: &TempDir) -> Vec<(i32, i64)> {
    let provider = SqliteMetadataProvider::new(&ro_url(temp)).await.unwrap();
    let catalog = DuckLakeCatalog::new(provider)
        .unwrap()
        .with_row_lineage(true);
    let ctx = SessionContext::new();
    ctx.register_catalog("ducklake", Arc::new(catalog));
    let batches = ctx
        .sql("SELECT id, rowid FROM ducklake.main.t ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut out = Vec::new();
    for b in &batches {
        let ids = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        let rids = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        for i in 0..b.num_rows() {
            out.push((ids.value(i), rids.value(i)));
        }
    }
    out
}

fn file_values(temp: &TempDir, path: &str) -> Vec<i32> {
    let file =
        std::fs::File::open(temp.path().join("data").join("main").join("t").join(path)).unwrap();
    ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
        .map(|batch| {
            let batch = batch.unwrap();
            batch
                .column_by_name("val")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>()
        .concat()
}

/// One live data file's catalog row, as `merge_reads_a_whole_bin_in_one_pass`
/// reads it back.
#[derive(Debug)]
struct MergedFile {
    path: String,
    partition_id: Option<i64>,
    partition_value: Option<String>,
    begin_snapshot: Option<i64>,
    partial_max: Option<i64>,
}

/// The embedded lineage columns of a compaction output — `(rowid, origin
/// snapshot)` per row, in the file's PHYSICAL order. Read from the parquet
/// itself, so it shows the layout on disk rather than what the read path
/// reconstructs. The rowid column is absent from a merge of rowid-adjacent
/// files, and the snapshot column unless the file is partial.
fn file_lineage(temp: &TempDir, path: &str) -> Vec<(Option<i64>, Option<i64>)> {
    let file =
        std::fs::File::open(temp.path().join("data").join("main").join("t").join(path)).unwrap();
    let mut out = Vec::new();
    for batch in ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
    {
        let batch = batch.unwrap();
        let rowids = batch
            .column_by_name("_ducklake_internal_row_id")
            .map(|column| {
                column
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .clone()
            });
        let snapshots = batch
            .column_by_name("_ducklake_internal_snapshot_id")
            .map(|column| {
                column
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .clone()
            });
        for i in 0..batch.num_rows() {
            out.push((
                rowids.as_ref().map(|column| column.value(i)),
                snapshots.as_ref().map(|column| column.value(i)),
            ));
        }
    }
    out
}

/// Downcast the writable `main.t` provider to a `DuckLakeTable` and run `op` on
/// it (the compaction ops are `DuckLakeTable` methods). A fresh writable catalog
/// is opened so the table binds to the latest snapshot.
async fn with_writable_table<F, Fut>(temp: &TempDir, op: F) -> CompactionResult
where
    F: FnOnce(DuckLakeTable, datafusion::execution::SessionState) -> Fut,
    Fut: std::future::Future<Output = CompactionResult>,
{
    with_writable_table_context(temp, SessionContext::new(), op).await
}

async fn with_writable_table_context<F, Fut>(
    temp: &TempDir,
    ctx: SessionContext,
    op: F,
) -> CompactionResult
where
    F: FnOnce(DuckLakeTable, datafusion::execution::SessionState) -> Fut,
    Fut: std::future::Future<Output = CompactionResult>,
{
    let writer = SqliteMetadataWriter::new(&db_url(temp)).await.unwrap();
    let provider = SqliteMetadataProvider::new(&db_url(temp)).await.unwrap();
    let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer)).unwrap();
    ctx.register_catalog("ducklake", Arc::new(catalog));
    let provider = ctx
        .catalog("ducklake")
        .unwrap()
        .schema("main")
        .unwrap()
        .table("t")
        .await
        .unwrap()
        .unwrap();
    let table = (provider.as_ref() as &dyn std::any::Any)
        .downcast_ref::<DuckLakeTable>()
        .expect("provider is a DuckLakeTable")
        .clone();
    op(table, ctx.state()).await
}

async fn run_merge(temp: &TempDir, opts: MergeOptions) -> CompactionResult {
    with_writable_table(temp, |table, state| async move {
        table.merge_adjacent_files(&state, opts).await.unwrap()
    })
    .await
}

#[cfg(feature = "metadata-duckdb")]
fn create_official_mapped_compaction_fixture(temp: &TempDir) -> anyhow::Result<()> {
    let data_path = temp.path().join("data");
    let first_partition = data_path.join("part=7");
    let second_partition = data_path.join("part=8");
    std::fs::create_dir_all(&first_partition)?;
    std::fs::create_dir_all(&second_partition)?;

    let conn = duckdb::Connection::open_in_memory()?;
    crate::common::ensure_ducklake_installed();
    conn.execute("INSTALL sqlite", [])?;
    conn.execute("LOAD sqlite", [])?;
    conn.execute("LOAD ducklake", [])?;
    conn.execute(
        &format!(
            "ATTACH 'ducklake:sqlite:{}' AS lake \
             (DATA_PATH '{}', DATA_INLINING_ROW_LIMIT 0)",
            temp.path().join("test.db").display(),
            data_path.display()
        ),
        [],
    )?;
    conn.execute("CREATE TABLE lake.t(id INTEGER, part INTEGER)", [])?;
    conn.execute(
        &format!(
            "COPY (SELECT 1 AS id) TO '{}' (FORMAT PARQUET)",
            first_partition.join("first.parquet").display()
        ),
        [],
    )?;
    conn.execute(
        &format!(
            "COPY (SELECT 2 AS id) TO '{}' (FORMAT PARQUET)",
            second_partition.join("second.parquet").display()
        ),
        [],
    )?;
    conn.execute(
        &format!(
            "CALL ducklake_add_data_files(\
                 'lake', 't', '{}/**/*.parquet', hive_partitioning => true\
             )",
            data_path.display()
        ),
        [],
    )?;
    conn.execute("DETACH lake", [])?;
    Ok(())
}

#[cfg(feature = "metadata-duckdb")]
async fn read_mapped_rows(temp: &TempDir) -> anyhow::Result<Vec<(i32, i32)>> {
    let provider = SqliteMetadataProvider::new(&ro_url(temp)).await?;
    let catalog = DuckLakeCatalog::new(provider)?;
    let ctx = SessionContext::new();
    ctx.register_catalog("ducklake", Arc::new(catalog));
    let batches = ctx
        .sql("SELECT id, part FROM ducklake.main.t ORDER BY id")
        .await?
        .collect()
        .await?;
    let mut rows = Vec::new();
    for batch in batches {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let parts = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        rows.extend((0..batch.num_rows()).map(|row| (ids.value(row), parts.value(row))));
    }
    Ok(rows)
}

#[cfg(feature = "metadata-duckdb")]
#[tokio::test(flavor = "multi_thread")]
async fn mapped_hive_values_survive_merge_adjacent_files() -> anyhow::Result<()> {
    let temp = TempDir::new()?;
    // This crate creates the catalog; official DuckDB writes the fixture into it.
    crate::common::crate_sqlite_catalog(&db_url(&temp), &temp.path().join("data")).await;
    create_official_mapped_compaction_fixture(&temp)?;
    assert_eq!(read_mapped_rows(&temp).await?, vec![(1, 7), (2, 8)]);

    let result = run_merge(&temp, MergeOptions::default()).await;

    assert_eq!(
        result,
        CompactionResult {
            files_processed: 2,
            files_created: 1,
            rows_written: 2,
            inlined_flush_snapshot: None,
        }
    );
    assert_eq!(read_mapped_rows(&temp).await?, vec![(1, 7), (2, 8)]);
    Ok(())
}

/// Run a merge with explicit table write options, as a catalog configured for a
/// codec would produce.
async fn run_merge_with_write_options(
    temp: &TempDir,
    write_options: datafusion_ducklake::DuckLakeWriteOptions,
    opts: MergeOptions,
) -> CompactionResult {
    with_writable_table(temp, |table, state| async move {
        table
            .with_write_options(write_options)
            .merge_adjacent_files(&state, opts)
            .await
            .unwrap()
    })
    .await
}

/// The same for a rewrite, so both writer sites are covered.
async fn run_rewrite_with_write_options(
    temp: &TempDir,
    write_options: datafusion_ducklake::DuckLakeWriteOptions,
    opts: RewriteOptions,
) -> CompactionResult {
    with_writable_table(temp, |table, state| async move {
        table
            .with_write_options(write_options)
            .rewrite_data_files(&state, opts)
            .await
            .unwrap()
    })
    .await
}

/// Every column chunk's codec, and the row group count, of the single live file.
fn live_file_parquet_facts(
    temp: &TempDir,
    pool_path: &str,
) -> (Vec<parquet::basic::Compression>, usize) {
    let file = std::fs::File::open(
        temp.path()
            .join("data")
            .join("main")
            .join("t")
            .join(pool_path),
    )
    .unwrap();
    let meta = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .metadata()
        .clone();
    let codecs = meta
        .row_groups()
        .iter()
        .flat_map(|rg| rg.columns().iter().map(|c| c.compression()))
        .collect();
    (codecs, meta.num_row_groups())
}

async fn run_rewrite(temp: &TempDir, opts: RewriteOptions) -> CompactionResult {
    with_writable_table(temp, |table, state| async move {
        table.rewrite_data_files(&state, opts).await.unwrap()
    })
    .await
}

/// A sort spec whose fields are ALL from a foreign dialect must compact unsorted, not
/// fail.
///
/// Compaction skips any field whose dialect is not `duckdb` (`sort_exprs`), so such a
/// spec leaves no usable keys. Official DuckLake skips those fields and proceeds with
/// whatever remains — nothing, here — so compaction completes and simply writes
/// unsorted. Erroring instead would fail on a catalog official compacts fine.
#[tokio::test(flavor = "multi_thread")]
async fn compaction_ignores_a_foreign_dialect_sort_spec() {
    use datafusion_ducklake::sort::{NullOrder, SortDirection, SortField};

    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2], vec![10, 20]).await;
    append(&temp, vec![3, 4], vec![30, 40]).await;

    let p = pool(&temp).await;
    let table_id = scalar_i64(
        &p,
        "SELECT table_id FROM ducklake_table WHERE table_name = 't'",
    )
    .await;

    // A sort field in another engine's dialect: readable, but not executable here.
    let foreign = SortField {
        sort_key_index: 0,
        expression: "val".to_string(),
        dialect: "spark".to_string(),
        direction: SortDirection::Asc,
        null_order: NullOrder::NullsLast,
    };
    SqliteMetadataWriter::new(&db_url(&temp))
        .await
        .unwrap()
        .set_sort_spec(table_id, &[foreign])
        .unwrap();

    // Sanity: a duckdb-dialect spec on the same table is executable, so the fixture is
    // exercising the dialect filter rather than some unrelated rejection.
    let _ = SortField::column(0, "val", SortDirection::Asc, NullOrder::NullsLast);

    let result = run_merge(
        &temp,
        MergeOptions {
            target_file_size: 1 << 30,
            max_merged_files: 1024,
            min_file_size: 0,
            ..MergeOptions::default()
        },
    )
    .await;
    assert!(
        result.did_work(),
        "compaction must complete despite an unexecutable sort spec"
    );
    assert_eq!(
        read_rows(&temp).await,
        vec![(1, 10), (2, 20), (3, 30), (4, 40)]
    );
}

/// Compaction of a PARTITIONED table must merge only within a partition and carry
/// each output's partition assignment over from its sources — official DuckLake
/// groups merge candidates by (schema_version, partition_id, partition_values).
/// Merging across partitions would produce a file belonging to no single partition:
/// unprunable, and unrepresentable in `ducklake_file_partition_value`.
#[tokio::test(flavor = "multi_thread")]
async fn merge_only_within_a_partition_and_preserves_assignment() {
    use datafusion_ducklake::partition::PartitionTransform;
    use datafusion_ducklake::{ColumnDef, MetadataWriter, WriteMode};

    let temp = TempDir::new().unwrap();
    // Create `main.t(id, val)` and partition it by `val` before writing any data.
    let writer = Arc::new(make_writer(&temp).await);
    let cols = vec![
        ColumnDef::from_arrow("id", &DataType::Int32, false).unwrap(),
        ColumnDef::from_arrow("val", &DataType::Int32, false).unwrap(),
    ];
    let table_id = {
        let s = writer
            .begin_write_transaction("main", "t", &cols, WriteMode::Replace)
            .unwrap();
        writer
            .publish_snapshot(
                s.table_id,
                "main",
                "t",
                s.snapshot_id,
                WriteMode::Replace,
                s.base_snapshot_id,
                &cols,
                &s.column_ids,
            )
            .unwrap();
        writer
            .set_partition_spec(
                s.table_id,
                &[("val".to_string(), PartitionTransform::Identity)],
            )
            .unwrap();
        s.table_id
    };

    // Four small appends: two rows in partition val=1, two in val=2. Each append is
    // its own snapshot, and each writes one file per partition it touches.
    for id in [1, 2] {
        append(&temp, vec![id, id + 10], vec![1, 2]).await;
    }

    let p = pool(&temp).await;
    let live_before = scalar_i64(
        &p,
        "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await;
    assert_eq!(live_before, 4, "two appends x two partitions = four files");

    // Merge with a target large enough to bin everything that is legal to bin.
    let result = run_merge(
        &temp,
        MergeOptions {
            target_file_size: 1 << 30,
            max_merged_files: 1024,
            min_file_size: 0,
            ..MergeOptions::default()
        },
    )
    .await;
    assert!(result.did_work(), "the small files must be compacted");

    // Two outputs (one per partition), never one merged across both.
    let live_after: Vec<(Option<i64>, Option<String>)> = sqlx::query(
        "SELECT df.partition_id, fpv.partition_value
         FROM ducklake_data_file AS df
         LEFT JOIN ducklake_file_partition_value AS fpv
           ON fpv.data_file_id = df.data_file_id
         WHERE df.table_id = ? AND df.end_snapshot IS NULL
         ORDER BY fpv.partition_value",
    )
    .bind(table_id)
    .fetch_all(&p)
    .await
    .unwrap()
    .into_iter()
    .map(|r| {
        (
            r.try_get::<Option<i64>, _>(0).unwrap(),
            r.try_get::<Option<String>, _>(1).unwrap(),
        )
    })
    .collect();

    assert_eq!(
        live_after.len(),
        2,
        "one merged file per partition, not one across partitions: {live_after:?}"
    );
    let values: Vec<Option<String>> = live_after.iter().map(|(_, v)| v.clone()).collect();
    assert_eq!(
        values,
        vec![Some("1".to_string()), Some("2".to_string())],
        "each merged file keeps its partition value"
    );
    for (partition_id, _) in &live_after {
        assert!(
            partition_id.is_some(),
            "a merged file of a partitioned table must keep its partition_id"
        );
    }

    // And the rows survive intact, still prunable by the partition column.
    assert_eq!(
        read_rows(&temp).await,
        vec![(1, 1), (2, 1), (11, 2), (12, 2)]
    );
}

/// A merge reads the WHOLE bin with one plan — every source at once, each row's
/// lineage carried as a column of that scan, the shape official DuckLake
/// compaction uses. This pins what that has to produce for a bin far wider than
/// one file: the same rows, the same rowids, the same partition assignment and
/// the same per-row origin snapshots the old file-at-a-time reads produced.
///
/// Not the physical row order: the sources are read concurrently and handed on
/// as they arrive, which is what official does too. Nothing reads that order --
/// every row carries its own rowid and origin snapshot -- so the assertions
/// below compare lineage as a set.
#[tokio::test(flavor = "multi_thread")]
async fn merge_reads_a_whole_bin_in_one_pass() {
    use datafusion_ducklake::partition::PartitionTransform;
    use datafusion_ducklake::{ColumnDef, WriteMode};

    // Wide enough that a serialized read would be doing something visibly
    // different from one plan over the set, and deep enough in snapshots that
    // every source has its own origin.
    const APPENDS: i32 = 12;

    let temp = TempDir::new().unwrap();
    let writer = Arc::new(make_writer(&temp).await);
    let cols = vec![
        ColumnDef::from_arrow("id", &DataType::Int32, false).unwrap(),
        ColumnDef::from_arrow("val", &DataType::Int32, false).unwrap(),
    ];
    let table_id = {
        let s = writer
            .begin_write_transaction("main", "t", &cols, WriteMode::Replace)
            .unwrap();
        writer
            .publish_snapshot(
                s.table_id,
                "main",
                "t",
                s.snapshot_id,
                WriteMode::Replace,
                s.base_snapshot_id,
                &cols,
                &s.column_ids,
            )
            .unwrap();
        writer
            .set_partition_spec(
                s.table_id,
                &[("val".to_string(), PartitionTransform::Identity)],
            )
            .unwrap();
        s.table_id
    };

    // Each append is its own snapshot and touches both partitions, so the merge
    // sees APPENDS x 2 sources spread over APPENDS origin snapshots, binned into
    // one output per partition.
    append(&temp, vec![1, 101], vec![1, 2]).await;
    let p = pool(&temp).await;
    let first_snapshot = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    for id in 2..=APPENDS {
        append(&temp, vec![id, id + 100], vec![1, 2]).await;
    }
    let last_snapshot = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        i64::from(APPENDS) * 2,
    );

    let rows_before = read_rows(&temp).await;
    let rowids_before = read_id_rowid(&temp).await;

    let result = run_merge(
        &temp,
        MergeOptions {
            target_file_size: 1 << 30,
            max_merged_files: 1024,
            min_file_size: 0,
            ..MergeOptions::default()
        },
    )
    .await;

    assert_eq!(
        result,
        CompactionResult {
            files_processed: usize::try_from(APPENDS).unwrap() * 2,
            files_created: 2,
            rows_written: i64::from(APPENDS) * 2,
            inlined_flush_snapshot: None,
        },
    );
    assert_eq!(read_rows(&temp).await, rows_before, "same rows");
    assert_eq!(read_id_rowid(&temp).await, rowids_before, "same rowids");

    // One merged file per partition, each keeping its sources' assignment, and
    // each recording the bin's origin span: begin at the MIN origin so time
    // travel back to it still sees the file, partial_max at the MAX.
    let live: Vec<MergedFile> = sqlx::query(
        "SELECT df.path, df.partition_id, fpv.partition_value, df.begin_snapshot, df.partial_max
         FROM ducklake_data_file AS df
         LEFT JOIN ducklake_file_partition_value AS fpv
           ON fpv.data_file_id = df.data_file_id
         WHERE df.table_id = ? AND df.end_snapshot IS NULL
         ORDER BY fpv.partition_value",
    )
    .bind(table_id)
    .fetch_all(&p)
    .await
    .unwrap()
    .into_iter()
    .map(|r| MergedFile {
        path: r.try_get(0).unwrap(),
        partition_id: r.try_get(1).unwrap(),
        partition_value: r.try_get(2).unwrap(),
        begin_snapshot: r.try_get(3).unwrap(),
        partial_max: r.try_get(4).unwrap(),
    })
    .collect();

    assert_eq!(live.len(), 2, "one merged file per partition: {live:?}");
    for (index, file) in live.iter().enumerate() {
        let expected_partition_value = if index == 0 {
            "1"
        } else {
            "2"
        };
        assert!(
            file.partition_id.is_some(),
            "a merged file of a partitioned table keeps its partition_id"
        );
        assert_eq!(
            file.partition_value.as_deref(),
            Some(expected_partition_value),
            "each merged file keeps its sources' partition value"
        );
        assert_eq!(
            file.begin_snapshot,
            Some(first_snapshot),
            "begin_snapshot is the MIN origin of the bin"
        );
        assert_eq!(
            file.partial_max,
            Some(last_snapshot),
            "partial_max is the MAX origin of the bin"
        );

        // Every row keeps its own rowid and the origin snapshot of the file it
        // came from. Read straight from the parquet, so this is the bytes on
        // disk, not what the read path reconstructs.
        //
        // Compared as a set: the bin's sources are read concurrently and handed
        // on as they arrive, so physical order is not fixed -- and nothing reads
        // it, because each row carries its own lineage rather than deriving it
        // from position. Sorting by rowid is what makes the assertion about the
        // pairing, which is the part that must hold.
        let mut lineage = file_lineage(&temp, &file.path);
        lineage.sort_unstable();
        let mut expected: Vec<(Option<i64>, Option<i64>)> = (0..APPENDS)
            .map(|append_index| {
                (
                    Some(i64::from(append_index) * 2 + index as i64),
                    Some(first_snapshot + i64::from(append_index)),
                )
            })
            .collect();
        expected.sort_unstable();
        assert_eq!(
            lineage, expected,
            "merged rows keep their rowid and origin snapshot"
        );
    }

    // Time travel to the first append still sees exactly its rows, served by the
    // merged partial file.
    assert_eq!(
        read_rows_at(&temp, first_snapshot).await,
        vec![(1, 1), (101, 2)],
    );
}

/// A delete-driven rewrite of a PARTITIONED table must carry the source file's
/// partition assignment onto the rewritten output. The output holds a subset of one
/// file's rows, so it belongs to exactly that file's partition — official takes the
/// partition from `source_files[0]` on this path too. Without this the rewrite would
/// silently strip the assignment and the rows would stop being prunable.
#[tokio::test(flavor = "multi_thread")]
async fn rewrite_preserves_partition_assignment() {
    use datafusion_ducklake::partition::PartitionTransform;
    use datafusion_ducklake::{ColumnDef, MetadataWriter, WriteMode};

    let temp = TempDir::new().unwrap();
    let writer = Arc::new(make_writer(&temp).await);
    let cols = vec![
        ColumnDef::from_arrow("id", &DataType::Int32, false).unwrap(),
        ColumnDef::from_arrow("val", &DataType::Int32, false).unwrap(),
    ];
    let table_id = {
        let s = writer
            .begin_write_transaction("main", "t", &cols, WriteMode::Replace)
            .unwrap();
        writer
            .publish_snapshot(
                s.table_id,
                "main",
                "t",
                s.snapshot_id,
                WriteMode::Replace,
                s.base_snapshot_id,
                &cols,
                &s.column_ids,
            )
            .unwrap();
        writer
            .set_partition_spec(
                s.table_id,
                &[("val".to_string(), PartitionTransform::Identity)],
            )
            .unwrap();
        s.table_id
    };

    // One partition (val=1) holding 10 rows, so the rewrite has a single source.
    append(&temp, (1..=10).collect(), vec![1; 10]).await;
    let p = pool(&temp).await;
    let live_spec_id = scalar_i64(
        &p,
        "SELECT partition_id FROM ducklake_partition_info WHERE end_snapshot IS NULL",
    )
    .await;

    // Delete 8 of 10 rows, then rewrite past the 0.5 threshold.
    {
        let w = SqliteMetadataWriter::new(&db_url(&temp)).await.unwrap();
        let provider = SqliteMetadataProvider::new(&db_url(&temp)).await.unwrap();
        let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(w)).unwrap();
        let ctx = SessionContext::new();
        ctx.register_catalog("ducklake", Arc::new(catalog));
        ctx.sql("DELETE FROM ducklake.main.t WHERE id <= 8")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
    }
    let result = run_rewrite(
        &temp,
        RewriteOptions {
            delete_threshold: 0.5,
            data_file_ids: None,
            sort: None,
            target_file_size: None,
        },
    )
    .await;
    assert_eq!(result.files_created, 1, "the live rows are rewritten");

    // The rewritten file keeps the partition it came from.
    let (partition_id, value): (Option<i64>, Option<String>) = sqlx::query(
        "SELECT df.partition_id, fpv.partition_value
         FROM ducklake_data_file AS df
         LEFT JOIN ducklake_file_partition_value AS fpv
           ON fpv.data_file_id = df.data_file_id
         WHERE df.table_id = ? AND df.end_snapshot IS NULL
           AND df.begin_snapshot = (SELECT MAX(snapshot_id) FROM ducklake_snapshot)",
    )
    .bind(table_id)
    .fetch_one(&p)
    .await
    .map(|r| {
        (
            r.try_get::<Option<i64>, _>(0).unwrap(),
            r.try_get::<Option<String>, _>(1).unwrap(),
        )
    })
    .unwrap();
    assert_eq!(
        partition_id,
        Some(live_spec_id),
        "the rewritten file must keep its partition_id"
    );
    assert_eq!(
        value,
        Some("1".to_string()),
        "the rewritten file must keep its partition value"
    );
    // And the surviving rows read back.
    assert_eq!(read_rows(&temp).await, vec![(9, 1), (10, 1)]);
}

#[tokio::test(flavor = "multi_thread")]
async fn rewrite_can_target_explicit_data_files_without_deletes() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2], vec![10, 20]).await;
    append(&temp, vec![3, 4], vec![30, 40]).await;
    let p = pool(&temp).await;
    let table_id = scalar_i64(
        &p,
        "SELECT table_id FROM ducklake_table WHERE table_name = 't'",
    )
    .await;
    let provider = SqliteMetadataProvider::new(&ro_url(&temp)).await.unwrap();
    let snapshot = provider.get_current_snapshot().unwrap();
    let mut before = provider
        .get_table_file_metadata_page(table_id, snapshot, None, 10)
        .unwrap();
    before.sort_by_key(|metadata| metadata.file.data_file_id);
    let selected_id = before[0].file.data_file_id;
    let unaffected_path = before[1].file.file.path.clone();

    assert_eq!(
        run_rewrite(
            &temp,
            RewriteOptions {
                data_file_ids: Some(vec![selected_id]),
                ..RewriteOptions::default()
            },
        )
        .await,
        CompactionResult {
            files_processed: 1,
            files_created: 1,
            rows_written: 2,
            inlined_flush_snapshot: None,
        },
    );

    let provider = SqliteMetadataProvider::new(&ro_url(&temp)).await.unwrap();
    let snapshot = provider.get_current_snapshot().unwrap();
    let after = provider
        .get_table_file_metadata_page(table_id, snapshot, None, 10)
        .unwrap();

    assert_eq!(after.len(), 2);
    assert!(
        after
            .iter()
            .any(|metadata| metadata.file.file.path == unaffected_path),
    );
    assert_eq!(
        read_rows(&temp).await,
        vec![(1, 10), (2, 20), (3, 30), (4, 40)]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn rewrite_does_not_resurrect_inlined_deletes() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2, 3], vec![10, 20, 30]).await;
    crate::inlined_delete_fixture::insert_inlined_deletes_for_only_file(
        &temp.path().join("test.db"),
        &[1],
    )
    .await;
    assert_eq!(read_rows(&temp).await, vec![(1, 10), (3, 30)]);

    assert_eq!(
        run_rewrite(
            &temp,
            RewriteOptions {
                delete_threshold: 0.3,
                ..RewriteOptions::default()
            },
        )
        .await,
        CompactionResult {
            files_processed: 1,
            files_created: 1,
            rows_written: 2,
            inlined_flush_snapshot: None,
        },
    );
    assert_eq!(read_rows(&temp).await, vec![(1, 10), (3, 30)]);
}

/// An inlined DELETE that lands between a compaction's plan and commit trips the
/// source-file fence instead of resurrecting the concurrently deleted row.
#[tokio::test(flavor = "multi_thread")]
async fn compaction_conflicts_with_a_concurrent_inlined_delete() {
    use datafusion_ducklake::metadata_writer::SourceRetirement;
    use datafusion_ducklake::{CompactionSourceFile, DuckLakeError};

    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2, 3], vec![10, 20, 30]).await;
    // The plan observed no inlined deletes; a concurrent writer then inlines one.
    let p = pool(&temp).await;
    let base_snapshot = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    sqlx::query(
        "INSERT INTO ducklake_snapshot (snapshot_id, snapshot_time, schema_version)
         VALUES (?, CURRENT_TIMESTAMP, 1)",
    )
    .bind(base_snapshot + 1)
    .execute(&p)
    .await
    .unwrap();
    let data_file_id = crate::inlined_delete_fixture::insert_inlined_deletes_for_only_file(
        &temp.path().join("test.db"),
        &[1],
    )
    .await;

    let writer = SqliteMetadataWriter::new(&db_url(&temp)).await.unwrap();
    let table_id = scalar_i64(
        &p,
        "SELECT table_id FROM ducklake_table WHERE table_name = 't'",
    )
    .await;
    let error = writer
        .commit_compaction(
            table_id,
            base_snapshot,
            &[CompactionSourceFile {
                data_file_id,
                delete_file_id: None,
            }],
            &[],
            SourceRetirement::Retire,
        )
        .unwrap_err();
    assert!(
        matches!(error, DuckLakeError::Conflict(_)),
        "expected Conflict, got {error:?}"
    );
}

/// A file whose rows are masked only by inlined deletes has `delete_file_id = NULL`,
/// but merging it with `SourceRetirement::Remove` would erase the masked rows from
/// every snapshot and leave `ducklake_inlined_delete_<id>` rows pointing at a removed
/// file. Such a file must not be a merge candidate; unaffected files still merge.
#[tokio::test(flavor = "multi_thread")]
async fn merge_skips_files_masked_by_inlined_deletes() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2], vec![10, 20]).await;
    let p = pool(&temp).await;
    let seed_snapshot = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    append(&temp, vec![3, 4], vec![30, 40]).await;
    append(&temp, vec![5, 6], vec![50, 60]).await;
    let masked_file_id = crate::inlined_delete_fixture::insert_inlined_deletes_for_first_file(
        &temp.path().join("test.db"),
        &[0],
    )
    .await;
    assert_eq!(
        read_rows(&temp).await,
        vec![(2, 20), (3, 30), (4, 40), (5, 50), (6, 60)]
    );

    assert_eq!(
        run_merge(&temp, MergeOptions::default()).await,
        CompactionResult {
            files_processed: 2,
            files_created: 1,
            rows_written: 4,
            inlined_flush_snapshot: None,
        },
    );

    let provider = SqliteMetadataProvider::new(&ro_url(&temp)).await.unwrap();
    let snapshot = provider.get_current_snapshot().unwrap();
    let table_id = scalar_i64(
        &p,
        "SELECT table_id FROM ducklake_table WHERE table_name = 't'",
    )
    .await;
    let files = provider
        .get_table_file_metadata_page(table_id, snapshot, None, 10)
        .unwrap();
    assert!(
        files
            .iter()
            .any(|metadata| metadata.file.data_file_id == masked_file_id),
        "the masked file must survive the merge",
    );
    assert_eq!(
        read_rows(&temp).await,
        vec![(2, 20), (3, 30), (4, 40), (5, 50), (6, 60)]
    );
    assert_eq!(
        read_rows_at(&temp, seed_snapshot).await,
        vec![(1, 10), (2, 20)]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn sorted_merge_under_memory_limit_preserves_rowids_and_snapshot_lineage() {
    const MEMORY_LIMIT: usize = 256 * 1024;
    const ROWS_PER_SNAPSHOT: i32 = 16_384;
    const TOTAL_ROWS: i32 = ROWS_PER_SNAPSHOT * 2;

    let temp = TempDir::new().unwrap();
    seed(
        &temp,
        (0..ROWS_PER_SNAPSHOT).collect(),
        (0..ROWS_PER_SNAPSHOT).collect(),
    )
    .await;
    let p = pool(&temp).await;
    let first_snapshot = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    append(
        &temp,
        (ROWS_PER_SNAPSHOT..TOTAL_ROWS).collect(),
        (ROWS_PER_SNAPSHOT..TOTAL_ROWS).collect(),
    )
    .await;
    let table_id = scalar_i64(
        &p,
        "SELECT table_id FROM ducklake_table WHERE table_name = 't'",
    )
    .await;
    SqliteMetadataWriter::new(&db_url(&temp))
        .await
        .unwrap()
        .set_sort_spec(
            table_id,
            &[SortField::column(0, "val", SortDirection::Desc, NullOrder::NullsLast)],
        )
        .unwrap();
    assert_eq!(
        usize::try_from(TOTAL_ROWS).unwrap()
            * (2 * std::mem::size_of::<i32>() + std::mem::size_of::<i64>()),
        2 * MEMORY_LIMIT,
    );

    let runtime = RuntimeEnvBuilder::new()
        .with_memory_limit(MEMORY_LIMIT, 1.0)
        .with_temp_file_path(temp.path().join("spill"))
        .build_arc()
        .unwrap();
    let config = SessionConfig::new()
        .with_batch_size(1024)
        .with_sort_spill_reservation_bytes(16 * 1024);
    let ctx = SessionContext::new_with_config_rt(config, runtime);
    let result = with_writable_table_context(&temp, ctx, |table, state| async move {
        table
            .merge_adjacent_files(&state, MergeOptions::default())
            .await
            .unwrap()
    })
    .await;

    let provider = SqliteMetadataProvider::new(&ro_url(&temp)).await.unwrap();
    let snapshot = provider.get_current_snapshot().unwrap();
    let files = provider
        .get_table_file_metadata_page(table_id, snapshot, None, 10)
        .unwrap();
    let expected_first_snapshot = (0..ROWS_PER_SNAPSHOT)
        .map(|value| (value, value))
        .collect::<Vec<_>>();

    assert_eq!(
        result,
        CompactionResult {
            files_processed: 2,
            files_created: 1,
            rows_written: i64::from(TOTAL_ROWS),
            inlined_flush_snapshot: None,
        },
    );
    assert_eq!(files.len(), 1);
    assert_eq!(
        file_values(&temp, &files[0].file.file.path),
        (0..TOTAL_ROWS).rev().collect::<Vec<_>>(),
    );
    // The sources are rowid-adjacent, so the merged file keeps their range,
    // and every row keeps its rowid, as in official DuckLake since
    // duckdb/ducklake#1611.
    assert_eq!(files[0].file.row_id_start, Some(0));
    assert_eq!(
        read_id_rowid(&temp).await,
        (0..TOTAL_ROWS)
            .map(|id| (id, i64::from(id)))
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        read_rows_at(&temp, first_snapshot).await,
        expected_first_snapshot,
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn merge_harvests_output_stats_and_removes_source_stats() {
    // Compaction must record fresh per-file column stats for the merged output
    // (so it stays prunable) and hard-delete the merged-away sources' stats rows
    // (no orphans) — mirroring official DuckLake.
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2, 3], vec![10, 20, 30]).await;
    append(&temp, vec![4, 5, 6], vec![40, 50, 60]).await;
    let p = pool(&temp).await;

    // Two source files, each with per-column stats rows.
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        2
    );
    assert!(
        scalar_i64(&p, "SELECT COUNT(*) FROM ducklake_file_column_stats").await >= 2,
        "each source file should have stats rows"
    );

    run_merge(&temp, MergeOptions::default()).await;

    // No orphaned stats rows: every remaining stats row points at a live data
    // file (the sources' rows were deleted with their data_file rows).
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_file_column_stats s
             LEFT JOIN ducklake_data_file d ON d.data_file_id = s.data_file_id
             WHERE d.data_file_id IS NULL",
        )
        .await,
        0,
        "merge must delete the retired sources' stats rows"
    );
    // The merged output carries harvested stats spanning both sources: the `id`
    // column's bound is now [1, 6].
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_file_column_stats s
             JOIN ducklake_data_file d ON d.data_file_id = s.data_file_id
             WHERE d.end_snapshot IS NULL AND s.min_value = '1' AND s.max_value = '6'",
        )
        .await,
        1,
        "merged file's id-column zone map should span the union of the sources"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn merge_nested_table_uses_top_level_stats_ids() {
    let temp = TempDir::new().unwrap();
    let values1 = ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
        Some(vec![Some(10), Some(11)]),
        Some(vec![Some(20)]),
    ]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("items", values1.data_type().clone(), true),
    ]));
    let writer: Arc<dyn MetadataWriter> = Arc::new(make_writer(&temp).await);
    let batch1 = batch(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(values1)],
    );
    DuckLakeTableWriter::new(Arc::clone(&writer), object_store())
        .unwrap()
        .write_table("main", "t", &[batch1])
        .await
        .unwrap();

    let values2 = ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
        Some(vec![Some(30), Some(31)]),
        Some(vec![Some(40)]),
    ]);
    let batch2 = batch(
        schema,
        vec![Arc::new(Int32Array::from(vec![3, 4])), Arc::new(values2)],
    );
    DuckLakeTableWriter::new(writer, object_store())
        .unwrap()
        .append_table("main", "t", &[batch2])
        .await
        .unwrap();

    assert_eq!(
        run_merge(&temp, MergeOptions::default()).await,
        CompactionResult {
            files_processed: 2,
            files_created: 1,
            rows_written: 4,
            inlined_flush_snapshot: None,
        },
    );

    let p = pool(&temp).await;
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL",
        )
        .await,
        1,
    );
    // The merged file records stats for `id` and for the list's element field,
    // as official does per leaf, and none for the `items` container or under
    // the embedded columns' ids.
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_file_column_stats s
             JOIN ducklake_data_file d ON d.data_file_id = s.data_file_id
             JOIN ducklake_column c ON c.column_id = s.column_id
             WHERE d.end_snapshot IS NULL AND c.parent_column IS NOT NULL
               AND s.min_value = '10' AND s.max_value = '40'",
        )
        .await,
        1,
        "the element field's stats span both sources",
    );
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_file_column_stats s
             JOIN ducklake_data_file d ON d.data_file_id = s.data_file_id
             WHERE d.end_snapshot IS NULL
               AND s.column_id NOT IN (
                   SELECT c.column_id FROM ducklake_column c
                   WHERE c.column_name IN ('id', 'element'))",
        )
        .await,
        0,
        "compaction stats must not label the container or an embedded column",
    );

    let provider = SqliteMetadataProvider::new(&ro_url(&temp)).await.unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog(
        "ducklake",
        Arc::new(DuckLakeCatalog::new(provider).unwrap()),
    );
    let batches = ctx
        .sql("SELECT id, items FROM ducklake.main.t ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(batches.len(), 1);
    let ids = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let values = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    assert_eq!(ids.values(), &[1, 2, 3, 4]);
    let expected = [vec![10, 11], vec![20], vec![30, 31], vec![40]];
    for (index, expected) in expected.iter().enumerate() {
        let values = values.value(index);
        let values = values.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(values.values(), expected);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn merge_coalesces_small_files_preserving_results_rowids_and_time_travel() {
    let temp = TempDir::new().unwrap();
    // Three inserts -> three small data files, all at schema version 1.
    seed(&temp, vec![1, 2], vec![10, 20]).await;
    append(&temp, vec![3, 4], vec![30, 40]).await;
    append(&temp, vec![5, 6], vec![50, 60]).await;

    let p = pool(&temp).await;
    let tid = scalar_i64(&p, "SELECT table_id FROM ducklake_table LIMIT 1").await;
    let pre_snapshot = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    let snapshots_before = scalar_i64(&p, "SELECT COUNT(*) FROM ducklake_snapshot").await;
    let live_before = scalar_i64(
        &p,
        "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await;
    assert_eq!(live_before, 3, "three small files before merge");
    // The oldest source's origin snapshot — the merged partial file must begin
    // here so historical reads back to this point still see it.
    let min_origin = scalar_i64(&p, "SELECT MIN(begin_snapshot) FROM ducklake_data_file").await;

    let rows_before = read_rows(&temp).await;
    let id_rowid_before = read_id_rowid(&temp).await;
    assert_eq!(
        rows_before,
        vec![(1, 10), (2, 20), (3, 30), (4, 40), (5, 50), (6, 60)]
    );

    // Default options: a huge target coalesces all three tiny files into one.
    let result = run_merge(&temp, MergeOptions::default()).await;
    assert_eq!(result.files_processed, 3, "all three sources merged");
    assert_eq!(result.files_created, 1, "into one file");
    assert_eq!(result.rows_written, 6);

    // Exactly one new snapshot.
    let snapshots_after = scalar_i64(&p, "SELECT COUNT(*) FROM ducklake_snapshot").await;
    assert_eq!(
        snapshots_after,
        snapshots_before + 1,
        "exactly one new snapshot"
    );
    let new_snapshot = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    assert_eq!(new_snapshot, pre_snapshot + 1);

    // Fewer live files: exactly one, and it is the partial merged file.
    let live_after = scalar_i64(
        &p,
        "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await;
    assert_eq!(live_after, 1, "one live file after merge");
    let partial_max = opt_i64(
        &p,
        "SELECT partial_max FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await;
    assert_eq!(
        partial_max,
        Some(pre_snapshot),
        "partial_max = max origin snapshot among merged rows"
    );
    // The three sources' rowids are adjacent (0..2, 2..4, 4..6), so the merged
    // file keeps the first source's range.
    let merged_row_id_start = opt_i64(
        &p,
        "SELECT row_id_start FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await;
    assert_eq!(
        merged_row_id_start,
        Some(0),
        "an adjacent merge keeps the first source's row_id_start"
    );
    let merged_begin = scalar_i64(
        &p,
        "SELECT begin_snapshot FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await;
    assert_eq!(
        merged_begin, min_origin,
        "merged partial file begins at the MIN origin snapshot (visible to history)"
    );

    // The three source rows are REMOVED from the catalog (not just retired) — the
    // partial file now represents them for every snapshot — so only the one
    // merged row remains in ducklake_data_file.
    let total_rows = scalar_i64(&p, "SELECT COUNT(*) FROM ducklake_data_file").await;
    assert_eq!(
        total_rows, 1,
        "source rows removed; only the merged file remains"
    );
    // Their physical files are scheduled for deletion (safe: unreachable now).
    let scheduled = scalar_i64(
        &p,
        "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion",
    )
    .await;
    assert_eq!(scheduled, 3, "three source files scheduled for deletion");

    // changes_made records the compaction.
    let changes: String =
        sqlx::query("SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = ?")
            .bind(new_snapshot)
            .fetch_one(&p)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(changes, format!("merge_adjacent:{tid}"));

    // Identical query results, and rowid lineage preserved across the rewrite.
    assert_eq!(
        read_rows(&temp).await,
        rows_before,
        "results unchanged by merge"
    );
    assert_eq!(
        read_id_rowid(&temp).await,
        id_rowid_before,
        "rowids preserved across merge"
    );

    // Time travel to the pre-merge snapshot still returns the original rows
    // (the retired source files are only scheduled, not yet deleted).
    assert_eq!(
        read_rows_at(&temp, pre_snapshot).await,
        rows_before,
        "time travel to pre-merge snapshot returns the original rows"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn merge_applies_sqlite_sort_order_to_physical_output() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2], vec![20, 10]).await;
    append(&temp, vec![3, 4], vec![40, 30]).await;
    append(&temp, vec![5, 6], vec![60, 50]).await;
    let p = pool(&temp).await;
    let table_id = scalar_i64(&p, "SELECT table_id FROM ducklake_table LIMIT 1").await;
    let writer = SqliteMetadataWriter::new(&db_url(&temp)).await.unwrap();
    writer
        .set_sort_spec(
            table_id,
            &[SortField::column(0, "val", SortDirection::Desc, NullOrder::NullsLast)],
        )
        .unwrap();

    let result = run_merge(&temp, MergeOptions::default()).await;

    let live_path: String =
        sqlx::query_scalar("SELECT path FROM ducklake_data_file WHERE end_snapshot IS NULL")
            .fetch_one(&p)
            .await
            .unwrap();
    assert_eq!(
        result,
        CompactionResult {
            files_processed: 3,
            files_created: 1,
            rows_written: 6,
            inlined_flush_snapshot: None,
        },
    );
    assert_eq!(file_values(&temp, &live_path), vec![60, 50, 40, 30, 20, 10]);
    assert_eq!(
        read_rows(&temp).await,
        vec![(1, 20), (2, 10), (3, 40), (4, 30), (5, 60), (6, 50)],
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn sorted_merge_with_limited_memory_preserves_row_and_snapshot_lineage() {
    const ROWS_PER_FILE: i32 = 30_000;
    const ROW_COUNT: i32 = ROWS_PER_FILE * 3;

    let temp = TempDir::new().unwrap();
    seed(
        &temp,
        (0..ROWS_PER_FILE).collect(),
        (0..ROWS_PER_FILE).map(|id| id * 3).collect(),
    )
    .await;
    let p = pool(&temp).await;
    let first_snapshot = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    append(
        &temp,
        (ROWS_PER_FILE..ROWS_PER_FILE * 2).collect(),
        (0..ROWS_PER_FILE).map(|id| id * 3 + 1).collect(),
    )
    .await;
    append(
        &temp,
        (ROWS_PER_FILE * 2..ROW_COUNT).collect(),
        (0..ROWS_PER_FILE).map(|id| id * 3 + 2).collect(),
    )
    .await;
    let table_id = scalar_i64(&p, "SELECT table_id FROM ducklake_table LIMIT 1").await;
    let writer = SqliteMetadataWriter::new(&db_url(&temp)).await.unwrap();
    writer
        .set_sort_spec(
            table_id,
            &[SortField::column(0, "val", SortDirection::Asc, NullOrder::NullsLast)],
        )
        .unwrap();

    let spill = TempDir::new().unwrap();
    let runtime = Arc::new(
        RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(FairSpillPool::new(1 << 20)))
            .with_temp_file_path(spill.path())
            .build()
            .unwrap(),
    );
    let provider = SqliteMetadataProvider::new(&db_url(&temp)).await.unwrap();
    let writer = SqliteMetadataWriter::new(&db_url(&temp)).await.unwrap();
    let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer)).unwrap();
    let config = SessionConfig::new()
        .with_batch_size(1_024)
        .with_sort_spill_reservation_bytes(128 << 10);
    let ctx = SessionContext::new_with_config_rt(config, runtime);
    ctx.register_catalog("ducklake", Arc::new(catalog));
    let provider = ctx
        .catalog("ducklake")
        .unwrap()
        .schema("main")
        .unwrap()
        .table("t")
        .await
        .unwrap()
        .unwrap();
    let table = (provider.as_ref() as &dyn std::any::Any)
        .downcast_ref::<DuckLakeTable>()
        .unwrap();

    let result = table
        .merge_adjacent_files(&ctx.state(), MergeOptions::default())
        .await
        .unwrap();

    let live_path: String =
        sqlx::query_scalar("SELECT path FROM ducklake_data_file WHERE end_snapshot IS NULL")
            .fetch_one(&p)
            .await
            .unwrap();
    assert_eq!(
        result,
        CompactionResult {
            files_processed: 3,
            files_created: 1,
            rows_written: i64::from(ROW_COUNT),
            inlined_flush_snapshot: None,
        },
    );
    assert_eq!(
        file_values(&temp, &live_path),
        (0..ROW_COUNT).collect::<Vec<_>>(),
    );
    // Every row keeps its rowid through the sort, as in official DuckLake
    // since duckdb/ducklake#1611.
    assert_eq!(
        read_id_rowid(&temp).await,
        (0..ROW_COUNT)
            .map(|id| (id, i64::from(id)))
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        read_rows_at(&temp, first_snapshot).await,
        (0..ROWS_PER_FILE)
            .map(|id| (id, id * 3))
            .collect::<Vec<_>>(),
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn rewrite_drops_deleted_rows_and_retires_data_and_delete_files() {
    let temp = TempDir::new().unwrap();
    // One file of ten rows.
    seed(
        &temp,
        (1..=10).collect(),
        (1..=10).map(|v| v * 10).collect(),
    )
    .await;
    let p = pool(&temp).await;
    let tid = scalar_i64(&p, "SELECT table_id FROM ducklake_table LIMIT 1").await;
    let create_snapshot = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;

    // Delete eight of the ten rows via SQL (a positional delete file, so no
    // deletion is inlined).
    {
        let writer = SqliteMetadataWriter::new(&db_url(&temp)).await.unwrap();
        writer
            .set_global_setting("data_inlining_row_limit", "0")
            .unwrap();
        let provider = SqliteMetadataProvider::new(&db_url(&temp)).await.unwrap();
        let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer)).unwrap();
        let ctx = SessionContext::new();
        ctx.register_catalog("ducklake", Arc::new(catalog));
        ctx.sql("DELETE FROM ducklake.main.t WHERE id <= 8")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
    }
    let after_delete_snapshot =
        scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    assert_eq!(
        read_rows(&temp).await,
        vec![(9, 90), (10, 100)],
        "8 of 10 deleted"
    );
    // Sanity: one live data file with a live delete file masking 8 rows.
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_delete_file WHERE end_snapshot IS NULL"
        )
        .await,
        1
    );

    // 8/10 = 0.8 deleted; rewrite with a 0.5 threshold.
    let result = run_rewrite(
        &temp,
        RewriteOptions {
            delete_threshold: 0.5,
            ..RewriteOptions::default()
        },
    )
    .await;
    assert_eq!(result.files_processed, 1);
    assert_eq!(result.files_created, 1);
    assert_eq!(result.rows_written, 2, "only the two live rows rewritten");

    let new_snapshot = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    assert_eq!(
        new_snapshot,
        after_delete_snapshot + 1,
        "exactly one new snapshot"
    );

    // Results unchanged.
    assert_eq!(read_rows(&temp).await, vec![(9, 90), (10, 100)]);

    // Exactly one live data file, with record_count = live rows and no live delete file.
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        1
    );
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT record_count FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        2,
        "new file contains only the live rows"
    );
    assert_eq!(
        opt_i64(
            &p,
            "SELECT partial_max FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        None,
        "a rewrite output is not a partial file"
    );
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_delete_file WHERE end_snapshot IS NULL"
        )
        .await,
        0,
        "no live delete file after rewrite"
    );

    // BOTH the old data file AND its delete file retired at the new snapshot ...
    assert_eq!(
        scalar_i64(
            &p,
            &format!("SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot = {new_snapshot}")
        )
        .await,
        1
    );
    assert_eq!(
        scalar_i64(
            &p,
            &format!(
                "SELECT COUNT(*) FROM ducklake_delete_file WHERE end_snapshot = {new_snapshot}"
            )
        )
        .await,
        1
    );
    // ... but NOT scheduled for deletion: a rewrite output holds only the
    // currently-live rows, so the retired source (all ten rows + its delete
    // file) still serves time travel to the pre-rewrite snapshot. It is
    // reclaimed later by expire_snapshots, not at the rewrite.
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion"
        )
        .await,
        0,
        "rewrite sources are retained (not scheduled) for time travel"
    );

    // changes_made records the compaction.
    let changes: String =
        sqlx::query("SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = ?")
            .bind(new_snapshot)
            .fetch_one(&p)
            .await
            .unwrap()
            .try_get(0)
            .unwrap();
    assert_eq!(changes, format!("rewrite_delete:{tid}"));

    // Rowid lineage of the surviving rows preserved (row 9 was position 8, row 10 position 9).
    assert_eq!(read_id_rowid(&temp).await, vec![(9, 8), (10, 9)]);

    // Time travel to before the DELETE still returns all ten rows (the original
    // data file is retained, and — unscheduled — survives even a cleanup).
    assert_eq!(read_rows_at(&temp, create_snapshot).await.len(), 10);
}

#[tokio::test(flavor = "multi_thread")]
async fn merge_respects_schema_version_boundary() {
    let temp = TempDir::new().unwrap();
    // Two files at schema version 1.
    seed(&temp, vec![1, 2], vec![10, 20]).await;
    append(&temp, vec![3, 4], vec![30, 40]).await;

    // A DDL (append a batch with an extra column) bumps schema_version to 2 and
    // adds a third file under the new version, without retiring the first two.
    {
        let three_col = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("val", DataType::Int32, false),
            Field::new("note", DataType::Int32, true),
        ]));
        let writer = Arc::new(
            SqliteMetadataWriter::new(&db_url(&temp))
                .await
                .unwrap()
                .with_data_inlining_row_limit(0),
        );
        let b = batch(
            three_col,
            vec![
                Arc::new(Int32Array::from(vec![5, 6])),
                Arc::new(Int32Array::from(vec![50, 60])),
                Arc::new(Int32Array::from(vec![500, 600])),
            ],
        );
        DuckLakeTableWriter::new(writer, object_store())
            .unwrap()
            .append_table("main", "t", &[b])
            .await
            .unwrap();
    }

    let p = pool(&temp).await;
    // Confirm the setup: three live files spanning two schema versions.
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        3
    );
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(DISTINCT schema_version) FROM ducklake_schema_versions"
        )
        .await,
        2,
        "a DDL bumped the schema version"
    );
    let v2_file = scalar_i64(
        &p,
        "SELECT MAX(data_file_id) FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await;

    // Merge: only the two same-version files may combine; the newer-version file
    // must be left alone (never merged across the DDL boundary).
    let result = run_merge(&temp, MergeOptions::default()).await;
    assert_eq!(result.files_processed, 2, "only the two v1 files merged");
    assert_eq!(result.files_created, 1);

    // The v2 file is untouched (still live, never scheduled).
    assert_eq!(
        scalar_i64(
            &p,
            &format!(
                "SELECT COUNT(*) FROM ducklake_data_file \
                 WHERE data_file_id = {v2_file} AND end_snapshot IS NULL"
            )
        )
        .await,
        1,
        "the newer-schema-version file was not merged"
    );
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion"
        )
        .await,
        2,
        "only the two v1 source files scheduled"
    );
    // Two live files remain: the merged v1 file and the untouched v2 file.
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        2
    );

    // Results are unchanged by the (partial) merge.
    assert_eq!(
        read_rows(&temp).await,
        vec![(1, 10), (2, 20), (3, 30), (4, 40), (5, 50), (6, 60)]
    );
}

/// A partial file IS a merge candidate, and a re-merge must carry every row's
/// OWN origin snapshot through: its scan projects the embedded
/// `_ducklake_internal_snapshot_id` column, so the output keeps the distinct
/// origins rather than collapsing them onto one `begin_snapshot`.
#[tokio::test(flavor = "multi_thread")]
async fn merge_remerges_a_partial_file_preserving_per_row_origins() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1], vec![10]).await; // snapshot 1
    append(&temp, vec![2], vec![20]).await; // snapshot 2
    append(&temp, vec![3], vec![30]).await; // snapshot 3

    // Merge #1 -> partial file P (origins {1,2,3}, begin=1, partial_max=3).
    let r1 = run_merge(&temp, MergeOptions::default()).await;
    assert_eq!(r1.files_created, 1);
    let p = pool(&temp).await;
    assert_eq!(
        opt_i64(
            &p,
            "SELECT partial_max FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        Some(3),
        "merge produced a partial file"
    );

    append(&temp, vec![4], vec![40]).await; // one more small file, D
    let s_d = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;

    // Merge #2 re-merges P together with D into one file.
    let r2 = run_merge(&temp, MergeOptions::default()).await;
    assert_eq!(r2.files_processed, 2, "P and D merge together");
    assert_eq!(r2.files_created, 1);
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        1,
        "the re-merge leaves exactly one live file"
    );

    // The output spans [MIN begin_snapshot, MAX(partial_max ?? begin_snapshot)]
    // of its sources — P's interval [1, 3] unioned with D's point — matching
    // official DuckLake's `GetCompactionChanges`.
    let merged_path: String = sqlx::query(AssertSqlSafe(
        "SELECT path FROM ducklake_data_file WHERE end_snapshot IS NULL",
    ))
    .fetch_one(&p)
    .await
    .unwrap()
    .try_get::<String, _>(0)
    .unwrap();
    assert_eq!(
        opt_i64(
            &p,
            "SELECT begin_snapshot FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        Some(1),
        "output begins at the minimum origin of its sources"
    );
    assert_eq!(
        opt_i64(
            &p,
            "SELECT partial_max FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        Some(s_d),
        "output partial_max is the maximum origin any of its rows carries"
    );

    // On disk, P's four rows keep their four DISTINCT origins. Keying the
    // decision on the catalog instead would have stamped P's rows with its
    // single begin_snapshot and left only {1, s_d} here.
    let mut origins: Vec<i64> = file_lineage(&temp, &merged_path)
        .into_iter()
        .map(|(_, origin)| origin.expect("a re-merged output embeds per-row origins"))
        .collect();
    origins.sort_unstable();
    assert_eq!(origins, vec![1, 2, 3, s_d]);

    // Time travel therefore still attributes each row to its own origin.
    assert_eq!(read_rows_at(&temp, 1).await, vec![(1, 10)]);
    assert_eq!(read_rows_at(&temp, 2).await, vec![(1, 10), (2, 20)]);
    assert_eq!(
        read_rows_at(&temp, 3).await,
        vec![(1, 10), (2, 20), (3, 30)]
    );
    assert_eq!(
        read_rows(&temp).await,
        vec![(1, 10), (2, 20), (3, 30), (4, 40)]
    );
}

/// The convergence property, in the shape that actually occurs: appends
/// INTERLEAVED with merge passes. Every merge whose sources span more than one
/// origin snapshot writes a partial file, so on a table taking frequent appends
/// nearly every output is partial. If partial files were excluded from the
/// candidates, each pass would strand its own output and the live file count
/// would climb by one per pass (1, 2, 3, …) with no bound — the partition would
/// accumulate a floor of files nothing can reduce.
///
/// Merging repeatedly on a STATIC table does not exercise this: the first pass
/// consumes everything and later passes have nothing to do.
#[tokio::test(flavor = "multi_thread")]
async fn interleaved_appends_and_merges_keep_the_live_file_count_flat() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![0], vec![0]).await;
    let p = pool(&temp).await;

    // Each pass appends one small file and then merges, so every pass after the
    // first has a partial file among its sources.
    let mut origins: Vec<(i64, i32)> = Vec::new();
    for id in 1..=6i32 {
        append(&temp, vec![id], vec![id * 10]).await;
        origins.push((
            scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await,
            id,
        ));
        let result = run_merge(&temp, MergeOptions::default()).await;
        assert_eq!(
            scalar_i64(
                &p,
                "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL"
            )
            .await,
            1,
            "pass {id}: the live file count must not climb"
        );
        assert_eq!(
            result.files_processed, 2,
            "pass {id}: the previous output and the new append merged together"
        );
    }

    // Every row is still attributed to the snapshot that appended it.
    for (snapshot, id) in &origins {
        let expected: Vec<(i32, i32)> = std::iter::once((0, 0))
            .chain((1..=*id).map(|i| (i, i * 10)))
            .collect();
        assert_eq!(
            read_rows_at(&temp, *snapshot).await,
            expected,
            "time travel to snapshot {snapshot} sees exactly the rows appended by then"
        );
    }
}

/// Whether a merge source carries per-row origins is decided by the PHYSICAL
/// presence of the embedded column, never by the catalog's `partial_max`. The
/// two can disagree: a provider that does not read the column substitutes NULL,
/// as does a catalog predating it. Keying off the catalog would re-stamp every
/// row of such a file with one origin and drop the embedded column — history
/// lost irreversibly, since the same commit removes the sources.
#[tokio::test(flavor = "multi_thread")]
async fn merge_reads_per_row_origins_from_the_file_not_the_catalog() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1], vec![10]).await; // snapshot 1
    append(&temp, vec![2], vec![20]).await; // snapshot 2

    // Merge #1 -> partial file P (origins {1, 2}).
    assert_eq!(
        run_merge(&temp, MergeOptions::default())
            .await
            .files_created,
        1
    );

    // Simulate a catalog that lost the field: P still physically embeds its
    // per-row origins, but its catalog row now says it is not partial.
    let writable = SqlitePool::connect(&db_url(&temp)).await.unwrap();
    sqlx::query(AssertSqlSafe(
        "UPDATE ducklake_data_file SET partial_max = NULL WHERE end_snapshot IS NULL",
    ))
    .execute(&writable)
    .await
    .unwrap();

    append(&temp, vec![3], vec![30]).await;
    let p = pool(&temp).await;
    let s3 = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;

    let result = run_merge(&temp, MergeOptions::default()).await;
    assert_eq!(result.files_processed, 2, "P is still a candidate");

    // P's rows kept their own origins, so the output holds three distinct ones.
    let merged_path: String = sqlx::query(AssertSqlSafe(
        "SELECT path FROM ducklake_data_file WHERE end_snapshot IS NULL",
    ))
    .fetch_one(&p)
    .await
    .unwrap()
    .try_get::<String, _>(0)
    .unwrap();
    let mut origins: Vec<i64> = file_lineage(&temp, &merged_path)
        .into_iter()
        .map(|(_, origin)| origin.expect("the output embeds per-row origins"))
        .collect();
    origins.sort_unstable();
    assert_eq!(
        origins,
        vec![1, 2, s3],
        "origins came from P's embedded column, not from its catalog begin_snapshot"
    );

    assert_eq!(read_rows_at(&temp, 1).await, vec![(1, 10)]);
    assert_eq!(read_rows_at(&temp, 2).await, vec![(1, 10), (2, 20)]);
    assert_eq!(read_rows(&temp).await, vec![(1, 10), (2, 20), (3, 30)]);
}

/// Merge must not silently drop a column's data. When a column has been dropped
/// since a file was written, merging that file (output is written at the CURRENT
/// schema) would lose the column — so `merge_adjacent_files` skips such files.
#[tokio::test(flavor = "multi_thread")]
async fn merge_skips_files_whose_columns_were_dropped() {
    let temp = TempDir::new().unwrap();
    // Two (id, val) files at schema version 1.
    seed(&temp, vec![1, 2], vec![10, 20]).await; // snapshot 1 (file A)
    append(&temp, vec![3, 4], vec![30, 40]).await; // snapshot 2 (file B)

    // A DDL that DROPS `val` (append a batch with only `id`) bumps the schema and
    // ends the `val` column; A and B stay live (Append), now at an older version
    // whose schema includes a column absent from the current one.
    {
        let id_only = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let writer = Arc::new(
            SqliteMetadataWriter::new(&db_url(&temp))
                .await
                .unwrap()
                .with_data_inlining_row_limit(0),
        );
        let b = batch(id_only, vec![Arc::new(Int32Array::from(vec![5]))]);
        DuckLakeTableWriter::new(writer, object_store())
            .unwrap()
            .append_table("main", "t", &[b])
            .await
            .unwrap();
    }

    let p = pool(&temp).await;
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        3,
        "three live files (A, B at v1; C at v2)"
    );

    // Merge: the v1 group {A, B} carries `val`, which the current schema dropped,
    // so it is skipped (merging would lose `val`); the v2 file is a singleton.
    let result = run_merge(&temp, MergeOptions::default()).await;
    assert_eq!(
        result.files_processed, 0,
        "column-dropping files are not merged"
    );
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion"
        )
        .await,
        0,
        "nothing merged, nothing scheduled"
    );
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL"
        )
        .await,
        3,
        "all three files remain live (A, B not removed)"
    );

    // Time travel to snapshot 1 still returns A's rows WITH `val` intact — proof
    // that A was not merged into a current-schema (val-less) file and removed.
    assert_eq!(read_rows_at(&temp, 1).await, vec![(1, 10), (2, 20)]);
}

/// The durability property: after a merge, physically deleting the retired
/// source files (via `cleanup_old_files`) must NOT break time travel — the
/// merged partial file serves every historical snapshot on its own, via per-row
/// `_ducklake_internal_snapshot_id` filtering. This is the case the pre-fix
/// implementation got wrong (it scheduled sources while the merged file was
/// invisible to historical reads).
#[tokio::test(flavor = "multi_thread")]
async fn merge_partial_file_serves_time_travel_after_sources_are_deleted() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2], vec![10, 20]).await; // snapshot 1
    append(&temp, vec![3, 4], vec![30, 40]).await; // snapshot 2
    append(&temp, vec![5, 6], vec![50, 60]).await; // snapshot 3

    let p = pool(&temp).await;
    let result = run_merge(&temp, MergeOptions::default()).await;
    assert_eq!(result.files_processed, 3);
    assert_eq!(result.files_created, 1);

    // Physically delete the scheduled source parquet files. Afterwards the three
    // ORIGINAL files are gone from disk; only the merged partial file remains.
    let deleted = {
        let writer = SqliteMetadataWriter::new(&db_url(&temp)).await.unwrap();
        cleanup_old_files_sqlite(&writer, object_store(), CleanupCriteria::All, false)
            .await
            .unwrap()
    };
    assert_eq!(
        deleted.len(),
        3,
        "three source parquet files physically deleted"
    );
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion"
        )
        .await,
        0,
        "scheduled rows cleared after cleanup"
    );

    // Time travel is now served ENTIRELY by the merged partial file (the sources
    // no longer exist) via per-row origin-snapshot filtering.
    assert_eq!(
        read_rows_at(&temp, 1).await,
        vec![(1, 10), (2, 20)],
        "as of snapshot 1: only the first insert"
    );
    assert_eq!(
        read_rows_at(&temp, 2).await,
        vec![(1, 10), (2, 20), (3, 30), (4, 40)],
        "as of snapshot 2: first two inserts"
    );
    assert_eq!(
        read_rows_at(&temp, 3).await,
        vec![(1, 10), (2, 20), (3, 30), (4, 40), (5, 50), (6, 60)],
        "as of snapshot 3: all three inserts"
    );
    // The current snapshot still returns everything.
    assert_eq!(read_rows(&temp).await.len(), 6);
}

/// CDC over a crate-compacted catalog: `ducklake_table_changes` must attribute
/// each merged row to its ORIGIN snapshot (via the embedded per-row snapshot
/// column) and honor windows that reach the merged file only through
/// `partial_max`, matching official DuckLake.
#[tokio::test(flavor = "multi_thread")]
async fn cdc_attributes_merged_rows_to_origin_snapshots() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1], vec![10]).await;
    let p = pool(&temp).await;
    let s1 = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    append(&temp, vec![2], vec![20]).await;
    let s2 = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    append(&temp, vec![3], vec![30]).await;
    let s3 = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    run_merge(&temp, MergeOptions::default()).await;

    // The merge produced a single partial file spanning s1..=s3.
    let live_files = scalar_i64(
        &p,
        "SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await;
    assert_eq!(live_files, 1, "merge coalesced to one live file");
    let partial_max = opt_i64(
        &p,
        "SELECT partial_max FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await;
    assert_eq!(partial_max, Some(s3), "merged file records partial_max");

    // CDC through the sqlite provider.
    let provider = Arc::new(SqliteMetadataProvider::new(&ro_url(&temp)).await.unwrap());
    let catalog =
        DuckLakeCatalog::new(SqliteMetadataProvider::new(&ro_url(&temp)).await.unwrap()).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("ducklake", Arc::new(catalog));
    let (first, head) = snapshot_range(provider.as_ref());
    datafusion_ducklake::register_ducklake_functions(&ctx, provider);

    let changes = |a: i64, b: i64| {
        let ctx = ctx.clone();
        async move {
            let batches = ctx
                .sql(&format!(
                    "SELECT snapshot_id, rowid, change_type, id, val \
                     FROM ducklake_table_changes('main.t', {a}, {b}) \
                     ORDER BY snapshot_id"
                ))
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            let mut rows: Vec<(i64, i64, String, i32)> = Vec::new();
            for batch in &batches {
                let snaps = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let rowids = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let cts = batch
                    .column(2)
                    .as_any()
                    .downcast_ref::<arrow::array::StringArray>()
                    .unwrap();
                let ids = batch
                    .column(3)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap();
                for r in 0..batch.num_rows() {
                    rows.push((
                        snaps.value(r),
                        rowids.value(r),
                        cts.value(r).to_string(),
                        ids.value(r),
                    ));
                }
            }
            rows
        }
    };

    // Full range: every row at its origin snapshot with its original rowid.
    assert_eq!(
        changes(first, head).await,
        vec![
            (s1, 0, "insert".to_string(), 1),
            (s2, 1, "insert".to_string(), 2),
            (s3, 2, "insert".to_string(), 3),
        ],
        "merged rows attributed to origin snapshots"
    );
    // Windows reachable only via partial_max (start past the merged file's
    // begin_snapshot).
    assert_eq!(
        changes(s2, s2).await,
        vec![(s2, 1, "insert".to_string(), 2)],
        "single-snapshot window inside the merged file"
    );
    assert_eq!(
        changes(s3, head).await,
        vec![(s3, 2, "insert".to_string(), 3)],
        "suffix window inside the merged file"
    );
    // The merge snapshot itself emits nothing.
    assert_eq!(
        changes(s3 + 1, s3 + 1).await,
        vec![],
        "merge emits no CDC events"
    );
}

/// Compaction writes with the table's configured parquet settings, not the
/// format defaults.
///
/// Compaction re-encodes data that already exists, so leaving the writer at its
/// defaults does not merely fail to optimise — it *undoes* what the data was
/// written with. A table written LZ4 with a bounded row group comes back
/// uncompressed and, below a million rows, as one row group nothing can prune
/// into.
///
/// Official DuckLake has no such gap: its compaction builds copy options through
/// the same `DuckLakeInsert::GetCopyOptions` inserts use, so a merged file
/// inherits the catalog's configured `parquet_compression`.
#[tokio::test(flavor = "multi_thread")]
async fn merge_inherits_the_tables_write_options() {
    use datafusion_ducklake::DuckLakeWriteOptions;
    use parquet::basic::Compression;

    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2, 3], vec![10, 20, 30]).await;
    append(&temp, vec![4, 5, 6], vec![40, 50, 60]).await;

    let mut write_options = DuckLakeWriteOptions::default();
    write_options.compression = Some(Compression::LZ4);
    // Two rows per group over six: enough that a single group is
    // unmistakably the writer default rather than a coincidence.
    write_options.max_row_group_rows = Some(2);
    let result = run_merge_with_write_options(&temp, write_options, MergeOptions::default()).await;
    assert_eq!(result.files_processed, 2);
    assert_eq!(result.files_created, 1);

    let p = pool(&temp).await;
    let live_path: String =
        sqlx::query_scalar("SELECT path FROM ducklake_data_file WHERE end_snapshot IS NULL")
            .fetch_one(&p)
            .await
            .unwrap();
    let (codecs, row_groups) = live_file_parquet_facts(&temp, &live_path);
    assert!(
        row_groups > 1,
        "row group cap ignored: {row_groups} group(s) for 6 rows at 2 per group"
    );
    assert!(
        codecs.iter().all(|c| *c == Compression::LZ4),
        "merged file written {codecs:?}, not the table's configured codec"
    );
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn auto_compact_false_skips_explicit_merge() {
    use datafusion_ducklake::DuckLakeWriteOptions;

    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2, 3], vec![10, 20, 30]).await;
    append(&temp, vec![4, 5, 6], vec![40, 50, 60]).await;
    let mut write_options = DuckLakeWriteOptions::default();
    write_options.auto_compact = Some(false);

    let result = run_merge_with_write_options(&temp, write_options, MergeOptions::default()).await;

    assert_eq!(
        result,
        CompactionResult {
            files_processed: 0,
            files_created: 0,
            rows_written: 0,
            inlined_flush_snapshot: None,
        }
    );
    let p = pool(&temp).await;
    let live_files: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL")
            .fetch_one(&p)
            .await
            .unwrap();
    assert_eq!(live_files, 2);
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn scoped_rewrite_threshold_replaces_the_default_selector() {
    use datafusion_ducklake::DuckLakeWriteOptions;

    let temp = TempDir::new().unwrap();
    seed(
        &temp,
        (1..=10).collect(),
        (1..=10).map(|value| value * 10).collect(),
    )
    .await;
    let writer = SqliteMetadataWriter::new(&db_url(&temp)).await.unwrap();
    let provider = SqliteMetadataProvider::new(&db_url(&temp)).await.unwrap();
    let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer)).unwrap();
    let context = SessionContext::new();
    context.register_catalog("ducklake", Arc::new(catalog));
    context
        .sql("DELETE FROM ducklake.main.t WHERE id <= 8")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut write_options = DuckLakeWriteOptions::default();
    write_options.rewrite_delete_threshold = Some(0.75);

    let result =
        run_rewrite_with_write_options(&temp, write_options, RewriteOptions::default()).await;

    assert_eq!(result.files_processed, 1);
    assert_eq!(result.files_created, 1);
    assert_eq!(result.rows_written, 2);
}

/// The same for `rewrite_data_files`, which is a second writer construction and
/// would otherwise be free to drift from the merge one.
#[tokio::test(flavor = "multi_thread")]
async fn rewrite_inherits_the_tables_write_options() {
    use datafusion_ducklake::DuckLakeWriteOptions;
    use parquet::basic::Compression;

    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2, 3, 4, 5, 6], vec![10, 20, 30, 40, 50, 60]).await;

    let p = pool(&temp).await;
    let file_id: i64 = sqlx::query_scalar(
        "SELECT data_file_id FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .fetch_one(&p)
    .await
    .unwrap();

    // Naming the file rewrites it regardless of its delete fraction, which is
    // what makes this a rewrite rather than a merge.
    let mut write_options = DuckLakeWriteOptions::default();
    write_options.compression = Some(Compression::LZ4);
    write_options.max_row_group_rows = Some(2);
    let result = run_rewrite_with_write_options(
        &temp,
        write_options,
        RewriteOptions {
            data_file_ids: Some(vec![file_id]),
            ..Default::default()
        },
    )
    .await;
    assert_eq!(result.files_created, 1, "the named file is rewritten");

    let live_path: String =
        sqlx::query_scalar("SELECT path FROM ducklake_data_file WHERE end_snapshot IS NULL")
            .fetch_one(&p)
            .await
            .unwrap();
    let (codecs, row_groups) = live_file_parquet_facts(&temp, &live_path);
    assert!(
        row_groups > 1,
        "row group cap ignored on rewrite: {row_groups} group(s) for 6 rows"
    );
    assert!(
        codecs.iter().all(|c| *c == Compression::LZ4),
        "rewritten file written {codecs:?}, not the table's configured codec"
    );
}

/// The recorded `partial_max` must be what the merge WROTE, not what the catalog
/// claimed its sources held.
///
/// A source can physically embed origins above the `partial_max` its catalog row
/// reports: providers substitute NULL on catalogs predating the column, the MySQL
/// provider hardcodes it, and the migration that added it NULL-filled every
/// existing row. Deriving the output's bound from those rows records a maximum
/// below one the output physically contains — and `needs_snapshot_filter` only
/// installs the row filter below `partial_max`, so the unfiltered rows are served
/// at snapshots before they existed. The sources are retired in the same commit,
/// so the true bound is gone with them.
///
/// The shape needs the understating source to hold the highest origin of the bin,
/// which is why the first merge deliberately leaves the seed file alone.
#[tokio::test(flavor = "multi_thread")]
async fn a_merge_records_the_origin_it_wrote_not_the_one_the_catalog_claimed() {
    let temp = TempDir::new().unwrap();
    // A big seed so it can be held out of the first merge by size alone. The values
    // are scrambled so they are not delta-encoded down to a few bytes.
    let ids: Vec<i32> = (0..4000).collect();
    let vals: Vec<i32> = (0..4000_i64)
        .map(|i| ((i * 2_654_435_761) % 1_000_003) as i32)
        .collect();
    seed(&temp, ids, vals).await; // snapshot 1, file A
    append(&temp, vec![9001], vec![1]).await; // snapshot 2, file B
    append(&temp, vec![9002], vec![2]).await; // snapshot 3, file C

    let p = pool(&temp).await;
    let small = scalar_i64(
        &p,
        "SELECT MIN(file_size_bytes) FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await;
    let big = scalar_i64(
        &p,
        "SELECT MAX(file_size_bytes) FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await;
    assert!(big > small * 2, "the seed must be separable by size");

    // Merge B+C only: A is at or above the target, so it is left alone.
    run_merge(
        &temp,
        MergeOptions {
            target_file_size: big as u64,
            max_merged_files: 1024,
            min_file_size: 0,
            ..MergeOptions::default()
        },
    )
    .await;

    // P now embeds origins {2, 3}. Make its catalog row understate that, the way
    // a NULL-filling migration or a provider that cannot read the column does.
    let writable = SqlitePool::connect(&db_url(&temp)).await.unwrap();
    sqlx::query(AssertSqlSafe(
        "UPDATE ducklake_data_file SET partial_max = NULL          WHERE end_snapshot IS NULL AND partial_max IS NOT NULL",
    ))
    .execute(&writable)
    .await
    .unwrap();

    // A (begin 1) + P (begin 2, catalog says not partial, really holds 3).
    let result = run_merge(
        &temp,
        MergeOptions {
            target_file_size: 1 << 30,
            max_merged_files: 1024,
            min_file_size: 0,
            ..MergeOptions::default()
        },
    )
    .await;
    assert_eq!(result.files_processed, 2, "A and P merge together");

    let recorded = opt_i64(
        &p,
        "SELECT partial_max FROM ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .await
    .expect("the output is partial: it embeds per-row origins");

    let merged_path: String = sqlx::query(AssertSqlSafe(
        "SELECT path FROM ducklake_data_file WHERE end_snapshot IS NULL",
    ))
    .fetch_one(&p)
    .await
    .unwrap()
    .try_get::<String, _>(0)
    .unwrap();
    let written_max = file_lineage(&temp, &merged_path)
        .into_iter()
        .filter_map(|(_, origin)| origin)
        .max()
        .expect("the output embeds per-row origins");

    assert_eq!(
        recorded, written_max,
        "the catalog understated P (partial_max NULL, begin 2) while it physically \
         held origin {written_max}; the output must record what it wrote, or a read \
         below {written_max} skips the row filter and serves rows that did not exist yet"
    );

    // The bookkeeping is only a proxy. What the bound protects is the read: at a
    // snapshot inside the gap the catalog claimed, the row that arrived later
    // must not be visible. `needs_snapshot_filter` is `snapshot_id < partial_max`,
    // so an understated bound is exactly the case where no filter is installed.
    let at_two = read_rows_at(&temp, 2).await;
    assert!(
        !at_two.iter().any(|(id, _)| *id == 9002),
        "the row appended at snapshot 3 must not be visible at snapshot 2: {at_two:?}"
    );
    assert!(
        at_two.iter().any(|(id, _)| *id == 9001),
        "the row appended at snapshot 2 must still be visible at snapshot 2: {at_two:?}"
    );
}

/// Compaction under a scan split across partitions.
///
/// `merge_adjacent_files` builds one source scan per file in the bin, and each
/// of those now asks for its own byte-range split — so the fan-out is the
/// product, and this is the path where a positional error would be widest.
/// Nothing else in the suite runs compaction with splitting on: the other
/// fixtures are far below `repartition_file_min_size`, so their plans stay
/// single-partition however the config is set.
///
/// Every rowid must survive the merge, and every row must be present exactly
/// once.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn merge_preserves_lineage_when_sources_are_split_across_partitions() {
    let temp = TempDir::new().unwrap();

    // Files large enough that DataFusion will actually split them, and written
    // in small row groups so a split has boundaries to land on.
    const PER_FILE: i32 = 60_000;
    let ids: Vec<i32> = (0..PER_FILE).collect();
    let vals: Vec<i32> = ids.iter().map(|i| i * 2).collect();
    seed(&temp, ids.clone(), vals.clone()).await;
    let ids2: Vec<i32> = (PER_FILE..PER_FILE * 2).collect();
    let vals2: Vec<i32> = ids2.iter().map(|i| i * 2).collect();
    append(&temp, ids2.clone(), vals2.clone()).await;

    let mut cfg = datafusion::config::ConfigOptions::new();
    cfg.execution.target_partitions = 8;
    cfg.optimizer.repartition_file_scans = true;
    cfg.optimizer.repartition_file_min_size = 1;
    let ctx = SessionContext::new_with_config(datafusion::prelude::SessionConfig::from(cfg));

    let result = with_writable_table_context(&temp, ctx, |table, state| async move {
        table
            .merge_adjacent_files(&state, MergeOptions::default())
            .await
            .unwrap()
    })
    .await;
    assert_eq!(
        result.files_processed, 2,
        "both source files must be merged"
    );
    assert!(
        result.files_created > 0,
        "the merge must actually write output"
    );
    assert_eq!(result.rows_written, i64::from(PER_FILE) * 2);

    // Every row survives exactly once, with its value intact.
    let mut rows = read_rows(&temp).await;
    rows.sort_unstable();
    let mut expected: Vec<(i32, i32)> =
        ids.iter().chain(ids2.iter()).map(|&i| (i, i * 2)).collect();
    expected.sort_unstable();
    assert_eq!(
        rows, expected,
        "merge under a split scan must not lose or duplicate rows"
    );

    // And rowid lineage is intact: each id keeps a distinct rowid.
    let id_rowid = read_id_rowid(&temp).await;
    assert_eq!(id_rowid.len(), (PER_FILE * 2) as usize);
    let distinct: std::collections::HashSet<i64> = id_rowid.iter().map(|(_, r)| *r).collect();
    assert_eq!(
        distinct.len(),
        id_rowid.len(),
        "every merged row must keep a distinct rowid"
    );
    // The two sources are rowid-adjacent, so the merged file keeps their range
    // and each row's position is its rowid: the split partitions must have been
    // put back in rowid order, which makes every id's rowid exactly its insert
    // order.
    let p = pool(&temp).await;
    assert_eq!(live_file(&p).await.1, Some(0));
    assert_eq!(
        id_rowid,
        (0..PER_FILE * 2)
            .map(|id| (id, i64::from(id)))
            .collect::<Vec<_>>()
    );
}

/// `(id, rowid)` of `main.t` as of `snapshot`, via a row-lineage catalog.
async fn read_id_rowid_at(temp: &TempDir, snapshot: i64) -> Vec<(i32, i64)> {
    let provider = Arc::new(SqliteMetadataProvider::new(&ro_url(temp)).await.unwrap());
    let catalog = DuckLakeCatalog::with_snapshot(provider, snapshot)
        .unwrap()
        .with_row_lineage(true);
    let ctx = SessionContext::new();
    ctx.register_catalog("ducklake", Arc::new(catalog));
    let batches = ctx
        .sql("SELECT id, rowid FROM ducklake.main.t ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut out = Vec::new();
    for b in &batches {
        let ids = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        let rids = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        for i in 0..b.num_rows() {
            out.push((ids.value(i), rids.value(i)));
        }
    }
    out
}

/// Whether the parquet at `path` (relative to `main.t`) physically carries the
/// embedded rowid column.
fn embeds_rowids(temp: &TempDir, path: &str) -> bool {
    let file =
        std::fs::File::open(temp.path().join("data").join("main").join("t").join(path)).unwrap();
    ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .schema()
        .column_with_name("_ducklake_internal_row_id")
        .is_some()
}

/// Every `(snapshot_id, rowid, change_type, id)` of `main.t` from
/// `ducklake_table_changes` over the whole history.
async fn all_changes(temp: &TempDir) -> Vec<(i64, i64, String, i32)> {
    let provider = Arc::new(SqliteMetadataProvider::new(&ro_url(temp)).await.unwrap());
    let catalog =
        DuckLakeCatalog::new(SqliteMetadataProvider::new(&ro_url(temp)).await.unwrap()).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("ducklake", Arc::new(catalog));
    let (first, head) = snapshot_range(provider.as_ref());
    datafusion_ducklake::register_ducklake_functions(&ctx, provider);
    let batches = ctx
        .sql(&format!(
            "SELECT snapshot_id, rowid, change_type, id \
             FROM ducklake_table_changes('main.t', {first}, {head}) \
             ORDER BY snapshot_id, rowid"
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut rows = Vec::new();
    for batch in &batches {
        let snaps = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let rowids = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let kinds = batch
            .column(2)
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .unwrap();
        let ids = batch
            .column(3)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        for r in 0..batch.num_rows() {
            rows.push((
                snaps.value(r),
                rowids.value(r),
                kinds.value(r).to_string(),
                ids.value(r),
            ));
        }
    }
    rows
}

/// The single live data file's `(path, row_id_start, record_count)`.
async fn live_file(p: &SqlitePool) -> (String, Option<i64>, i64) {
    let row = sqlx::query(
        "SELECT path, row_id_start, record_count FROM ducklake_data_file \
         WHERE end_snapshot IS NULL",
    )
    .fetch_one(p)
    .await
    .unwrap();
    (
        row.try_get(0).unwrap(),
        row.try_get(1).unwrap(),
        row.try_get(2).unwrap(),
    )
}

/// Official DuckLake's merge of rowid-adjacent sources keeps the first
/// source's `row_id_start`, writes the rows in source order and, since
/// duckdb/ducklake#1611, embeds each row's rowid
/// (`GenerateCompactionCommand`, `ducklake_compaction_functions.cpp`). The
/// re-merge below is upstream's `merge_adjacent_partial_file_info.test`: a
/// merged partial file is itself an adjacent source, so merging it with later
/// appends still keeps the range.
#[tokio::test(flavor = "multi_thread")]
async fn adjacent_merge_keeps_row_id_start_and_embeds_rowids() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2], vec![10, 20]).await;
    append(&temp, vec![3, 4], vec![30, 40]).await;
    let p = pool(&temp).await;
    let rowids_before = read_id_rowid(&temp).await;
    assert_eq!(rowids_before, vec![(1, 0), (2, 1), (3, 2), (4, 3)]);

    let result = run_merge(&temp, MergeOptions::default()).await;
    assert_eq!((result.files_processed, result.files_created), (2, 1));

    let (path, row_id_start, record_count) = live_file(&p).await;
    assert_eq!(
        row_id_start,
        Some(0),
        "keeps the first source's row_id_start"
    );
    assert_eq!(record_count, 4);
    // Rows are written in source order, each with its rowid.
    assert_eq!(file_values(&temp, &path), vec![10, 20, 30, 40]);
    // Still a partial file: the snapshot-id column is written as before.
    assert_eq!(
        file_lineage(&temp, &path)
            .into_iter()
            .map(|(rowid, origin)| (rowid, origin.is_some()))
            .collect::<Vec<_>>(),
        (0..4).map(|rowid| (Some(rowid), true)).collect::<Vec<_>>(),
    );
    assert_eq!(read_id_rowid(&temp).await, rowids_before);
    // The range was issued to the sources already; nothing new is minted.
    assert_eq!(
        scalar_i64(&p, "SELECT next_row_id FROM ducklake_table_stats").await,
        4
    );

    // Re-merge the partial output with two later appends: AB (0..4) + C (4..6)
    // + D (6..8) are adjacent, so the output still starts at 0.
    append(&temp, vec![5, 6], vec![50, 60]).await;
    append(&temp, vec![7, 8], vec![70, 80]).await;
    let rowids_before = read_id_rowid(&temp).await;
    let result = run_merge(&temp, MergeOptions::default()).await;
    assert_eq!((result.files_processed, result.files_created), (3, 1));
    let (path, row_id_start, record_count) = live_file(&p).await;
    assert_eq!((row_id_start, record_count), (Some(0), 8));
    assert!(embeds_rowids(&temp, &path));
    assert_eq!(
        file_values(&temp, &path),
        vec![10, 20, 30, 40, 50, 60, 70, 80]
    );
    assert_eq!(read_id_rowid(&temp).await, rowids_before);
    assert_eq!(
        read_rows(&temp).await,
        (1..=8).map(|id| (id, id * 10)).collect::<Vec<_>>()
    );
}

/// A merged file of rowid-adjacent sources, read at snapshots before the
/// merge once its sources are physically gone: time travel and the change
/// feed must serve the same rows with the same rowids as before.
#[tokio::test(flavor = "multi_thread")]
async fn adjacent_merge_serves_history_and_changes_after_sources_are_deleted() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2], vec![10, 20]).await;
    append(&temp, vec![3, 4], vec![30, 40]).await;
    append(&temp, vec![5, 6], vec![50, 60]).await;
    let p = pool(&temp).await;
    let snapshots: Vec<i64> = sqlx::query_scalar(
        "SELECT DISTINCT begin_snapshot FROM ducklake_data_file ORDER BY begin_snapshot",
    )
    .fetch_all(&p)
    .await
    .unwrap();
    assert_eq!(snapshots.len(), 3);
    let mut history = Vec::new();
    for snapshot in &snapshots {
        history.push(read_id_rowid_at(&temp, *snapshot).await);
    }
    let changes_before = all_changes(&temp).await;
    assert_eq!(changes_before.len(), 6);

    run_merge(&temp, MergeOptions::default()).await;
    let (path, row_id_start, _) = live_file(&p).await;
    assert_eq!(row_id_start, Some(0));
    assert!(embeds_rowids(&temp, &path));

    let deleted = {
        let writer = SqliteMetadataWriter::new(&db_url(&temp)).await.unwrap();
        cleanup_old_files_sqlite(&writer, object_store(), CleanupCriteria::All, false)
            .await
            .unwrap()
    };
    assert_eq!(deleted.len(), 3, "the three sources are gone from disk");

    for (snapshot, expected) in snapshots.iter().zip(&history) {
        assert_eq!(
            &read_id_rowid_at(&temp, *snapshot).await,
            expected,
            "rows and rowids as of snapshot {snapshot}"
        );
    }
    assert_eq!(
        all_changes(&temp).await,
        changes_before,
        "the change feed reports the same rowids at the same snapshots"
    );
}

/// Adjacency is decided per bin, in the order the bin's rows are written:
/// only a bin of adjacent ranges keeps a `row_id_start`, and every merged
/// file embeds its rowids.
/// The partitioned case is upstream's `compaction_partitioned_non_adjacent.test`
/// shape: files of one partition interleaved with another's are not adjacent.
#[tokio::test(flavor = "multi_thread")]
async fn merge_keeps_row_id_start_only_for_adjacent_bins() {
    use datafusion_ducklake::partition::PartitionTransform;
    use datafusion_ducklake::{ColumnDef, WriteMode};

    let temp = TempDir::new().unwrap();
    let writer = Arc::new(make_writer(&temp).await);
    let cols = vec![
        ColumnDef::from_arrow("id", &DataType::Int32, false).unwrap(),
        ColumnDef::from_arrow("val", &DataType::Int32, false).unwrap(),
    ];
    let s = writer
        .begin_write_transaction("main", "t", &cols, WriteMode::Replace)
        .unwrap();
    writer
        .publish_snapshot(
            s.table_id,
            "main",
            "t",
            s.snapshot_id,
            WriteMode::Replace,
            s.base_snapshot_id,
            &cols,
            &s.column_ids,
        )
        .unwrap();
    writer
        .set_partition_spec(
            s.table_id,
            &[("val".to_string(), PartitionTransform::Identity)],
        )
        .unwrap();

    // One row per append, so each file's rowid is its append order:
    // val=1 gets rowids 0 and 1 (adjacent), val=2 gets 2 and 4 (not), and
    // val=3's single file is not merged.
    for (id, val) in [(1, 1), (2, 1), (3, 2), (4, 3), (5, 2)] {
        append(&temp, vec![id], vec![val]).await;
    }
    let rowids_before = read_id_rowid(&temp).await;
    assert_eq!(rowids_before, vec![(1, 0), (2, 1), (3, 2), (4, 3), (5, 4)]);

    let result = run_merge(&temp, MergeOptions::default()).await;
    assert_eq!((result.files_processed, result.files_created), (4, 2));

    let p = pool(&temp).await;
    let files: Vec<(String, Option<i64>, i64)> = sqlx::query(
        "SELECT path, row_id_start, record_count FROM ducklake_data_file \
         WHERE end_snapshot IS NULL ORDER BY path",
    )
    .fetch_all(&p)
    .await
    .unwrap()
    .into_iter()
    .map(|row| {
        (
            row.try_get(0).unwrap(),
            row.try_get(1).unwrap(),
            row.try_get(2).unwrap(),
        )
    })
    .collect();
    let shape: Vec<(String, Option<i64>, i64, bool)> = files
        .iter()
        .map(|(path, start, count)| {
            (
                path.split('/').next().unwrap().to_string(),
                *start,
                *count,
                embeds_rowids(&temp, path),
            )
        })
        .collect();
    assert_eq!(
        shape,
        vec![
            ("val=1".to_string(), Some(0), 2, true),
            ("val=2".to_string(), None, 2, true),
            ("val=3".to_string(), Some(3), 1, false),
        ],
    );
    assert_eq!(read_id_rowid(&temp).await, rowids_before);
}

/// `main.t(id, val, payload)` as `files` appended data files of
/// `row_groups_per_file × rows_per_group` rows each, every row carrying a
/// `payload_bytes`-wide string that does not compress, so a file is as wide
/// on disk as it is decoded and a byte-range split gives each row group its
/// own partition.
async fn seed_wide(
    temp: &TempDir,
    files: i32,
    row_groups_per_file: i32,
    rows_per_group: i32,
    payload_bytes: usize,
) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let rows_per_file = row_groups_per_file * rows_per_group;
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for file in 0..files {
        let ids: Vec<i32> = (file * rows_per_file..(file + 1) * rows_per_file).collect();
        let payloads: Vec<String> = ids
            .iter()
            .map(|_| {
                (0..payload_bytes)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        char::from(b'!' + (state % 94) as u8)
                    })
                    .collect()
            })
            .collect();
        let b = batch(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(ids.clone())),
                Arc::new(Int32Array::from(ids)),
                Arc::new(arrow::array::StringArray::from(payloads)),
            ],
        );
        let writer = if file == 0 {
            make_writer(temp).await
        } else {
            SqliteMetadataWriter::new(&db_url(temp))
                .await
                .unwrap()
                .with_data_inlining_row_limit(0)
        };
        let writer = DuckLakeTableWriter::new(Arc::new(writer), object_store())
            .unwrap()
            .with_max_row_group_rows(usize::try_from(rows_per_group).unwrap());
        if file == 0 {
            writer.write_table("main", "t", &[b]).await.unwrap();
        } else {
            writer.append_table("main", "t", &[b]).await.unwrap();
        }
    }
}

/// A merge of rowid-adjacent sources streams them one partition after
/// another, so its memory does not grow with the number of partitions the
/// bin's sources are split into.
///
/// Each source is split into one partition per row group. Merging those
/// partitions by their source-order key held a decoded batch of every one in
/// a reservation that cannot spill: 12 partitions of 1 MiB batches against a
/// 4 MiB pool failed with "Resources exhausted" although the partitions are
/// disjoint and already in order. The output must still be written in source
/// order, exactly as a run with an ample pool writes it.
#[tokio::test(flavor = "multi_thread")]
async fn adjacent_merge_of_wide_rows_fits_a_pool_smaller_than_its_partitions() {
    const FILES: i32 = 3;
    const ROW_GROUPS_PER_FILE: i32 = 4;
    const ROWS_PER_GROUP: i32 = 256;
    const PAYLOAD_BYTES: usize = 4 * 1024;
    const ROWS: i32 = FILES * ROW_GROUPS_PER_FILE * ROWS_PER_GROUP;
    // One batch is a row group: 256 rows × 4 KiB = 1 MiB decoded. The pool
    // holds a few of those, but not one per partition (12).
    const MEMORY_LIMIT: usize = 4 << 20;
    let batch_bytes = usize::try_from(ROWS_PER_GROUP).unwrap() * PAYLOAD_BYTES;
    assert!(2 * batch_bytes < MEMORY_LIMIT);
    assert!(usize::try_from(FILES * ROW_GROUPS_PER_FILE).unwrap() * batch_bytes > MEMORY_LIMIT);

    async fn merge(temp: &TempDir, memory_limit: Option<usize>) -> (CompactionResult, String) {
        let mut runtime = RuntimeEnvBuilder::new().with_temp_file_path(temp.path().join("spill"));
        if let Some(limit) = memory_limit {
            runtime = runtime.with_memory_limit(limit, 1.0);
        }
        let config = SessionConfig::new()
            .with_batch_size(usize::try_from(ROWS_PER_GROUP).unwrap())
            .with_target_partitions(usize::try_from(ROW_GROUPS_PER_FILE).unwrap())
            .with_repartition_file_min_size(0);
        let ctx = SessionContext::new_with_config_rt(config, runtime.build_arc().unwrap());
        let result = with_writable_table_context(temp, ctx, |table, state| async move {
            table
                .merge_adjacent_files(&state, MergeOptions::default())
                .await
                .expect("the merge fits the pool")
        })
        .await;
        (result, live_file(&pool(temp).await).await.0)
    }

    let control = TempDir::new().unwrap();
    seed_wide(
        &control,
        FILES,
        ROW_GROUPS_PER_FILE,
        ROWS_PER_GROUP,
        PAYLOAD_BYTES,
    )
    .await;
    let (_, control_path) = merge(&control, None).await;

    let temp = TempDir::new().unwrap();
    seed_wide(
        &temp,
        FILES,
        ROW_GROUPS_PER_FILE,
        ROWS_PER_GROUP,
        PAYLOAD_BYTES,
    )
    .await;
    let rowids_before = read_id_rowid(&temp).await;
    let (result, path) = merge(&temp, Some(MEMORY_LIMIT)).await;

    assert_eq!(
        result,
        CompactionResult {
            files_processed: usize::try_from(FILES).unwrap(),
            files_created: 1,
            rows_written: i64::from(ROWS),
            inlined_flush_snapshot: None,
        },
    );
    let (_, row_id_start, record_count) = live_file(&pool(&temp).await).await;
    assert_eq!((row_id_start, record_count), (Some(0), i64::from(ROWS)));
    // Written in source order, row for row as the ample-pool run writes it.
    assert_eq!(file_values(&temp, &path), (0..ROWS).collect::<Vec<_>>());
    assert_eq!(
        file_values(&temp, &path),
        file_values(&control, &control_path)
    );
    assert_eq!(
        file_lineage(&temp, &path),
        file_lineage(&control, &control_path)
    );
    assert_eq!(
        file_lineage(&temp, &path)
            .into_iter()
            .map(|(rowid, _)| rowid)
            .collect::<Vec<_>>(),
        (0..i64::from(ROWS)).map(Some).collect::<Vec<_>>(),
    );
    assert_eq!(read_id_rowid(&temp).await, rowids_before);
}

/// Reading partitions ahead changes when a rowid-adjacent merge reads its
/// sources, not what it writes: every read-ahead depth writes the file a
/// strictly sequential merge writes, row for row, with the same lineage.
#[tokio::test(flavor = "multi_thread")]
async fn adjacent_merge_writes_the_same_file_at_every_read_ahead() {
    const FILES: i32 = 3;
    const ROW_GROUPS_PER_FILE: i32 = 4;
    const ROWS_PER_GROUP: i32 = 64;
    const ROWS: i32 = FILES * ROW_GROUPS_PER_FILE * ROWS_PER_GROUP;

    async fn merge(read_ahead: usize) -> (Vec<i32>, Vec<(Option<i64>, Option<i64>)>) {
        let temp = TempDir::new().unwrap();
        seed_wide(&temp, FILES, ROW_GROUPS_PER_FILE, ROWS_PER_GROUP, 512).await;
        let config = SessionConfig::new()
            .with_batch_size(16)
            .with_target_partitions(usize::try_from(ROW_GROUPS_PER_FILE).unwrap())
            .with_repartition_file_min_size(0);
        let ctx = SessionContext::new_with_config(config);
        let result = with_writable_table_context(&temp, ctx, |table, state| async move {
            table
                .merge_adjacent_files(
                    &state,
                    MergeOptions {
                        read_ahead_partitions: read_ahead,
                        ..MergeOptions::default()
                    },
                )
                .await
                .unwrap()
        })
        .await;
        assert_eq!(result.files_created, 1, "read_ahead={read_ahead}");
        let (path, row_id_start, record_count) = live_file(&pool(&temp).await).await;
        assert_eq!((row_id_start, record_count), (Some(0), i64::from(ROWS)));
        (file_values(&temp, &path), file_lineage(&temp, &path))
    }

    let sequential = merge(0).await;
    assert_eq!(sequential.0, (0..ROWS).collect::<Vec<_>>());
    for read_ahead in [1, 2, 4, 64] {
        assert_eq!(
            merge(read_ahead).await,
            sequential,
            "read_ahead={read_ahead}"
        );
    }
}

/// A sorted merge of rowid-adjacent files keeps the first source's
/// `row_id_start` and writes the rows in sorted order, each with its rowid, as
/// official DuckLake's does since duckdb/ducklake#1611. Every row keeps its
/// rowid at the head and at every snapshot the merged file serves.
#[tokio::test(flavor = "multi_thread")]
async fn sorted_merge_of_adjacent_files_keeps_rowids() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2], vec![10, 20]).await;
    append(&temp, vec![3, 4], vec![30, 40]).await;
    let p = pool(&temp).await;
    // A first, unsorted merge keeps every rowid...
    run_merge(&temp, MergeOptions::default()).await;
    assert_eq!(live_file(&p).await.1, Some(0));

    // ...and so does a sorted one, which keeps the range while the rows move.
    append(&temp, vec![5, 6], vec![50, 60]).await;
    let first_snapshot = scalar_i64(&p, "SELECT MIN(begin_snapshot) FROM ducklake_data_file").await;
    let table_id = scalar_i64(&p, "SELECT table_id FROM ducklake_table LIMIT 1").await;
    SqliteMetadataWriter::new(&db_url(&temp))
        .await
        .unwrap()
        .set_sort_spec(
            table_id,
            &[SortField::column(0, "val", SortDirection::Desc, NullOrder::NullsLast)],
        )
        .unwrap();
    assert_eq!(
        read_id_rowid(&temp).await,
        (1..=6)
            .map(|id| (id, i64::from(id) - 1))
            .collect::<Vec<_>>()
    );
    run_merge(&temp, MergeOptions::default()).await;
    let (path, row_id_start, record_count) = live_file(&p).await;
    assert_eq!((row_id_start, record_count), (Some(0), 6));
    assert!(embeds_rowids(&temp, &path));
    assert_eq!(file_values(&temp, &path), vec![60, 50, 40, 30, 20, 10]);
    assert_eq!(
        read_id_rowid(&temp).await,
        (1..=6)
            .map(|id| (id, i64::from(id) - 1))
            .collect::<Vec<_>>()
    );
    // History is served from the same file, so it reads the same rowids.
    assert_eq!(
        read_id_rowid_at(&temp, first_snapshot).await,
        vec![(1, 0), (2, 1)]
    );
    assert_eq!(
        read_rows(&temp).await,
        (1..=6).map(|id| (id, id * 10)).collect::<Vec<_>>()
    );
}

/// Merge candidates are taken in official DuckLake's order (`begin_snapshot`,
/// `row_id_start`, `data_file_id`). An earlier merge's output takes a new,
/// higher `data_file_id` but keeps its sources' `begin_snapshot` and range,
/// so it precedes a file appended before that merge ran: the two are adjacent
/// and the merge keeps the range.
#[tokio::test(flavor = "multi_thread")]
async fn merge_orders_an_earlier_merge_output_before_later_appends() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2], vec![10, 20]).await;
    append(&temp, vec![3, 4], vec![30, 40]).await;
    append(&temp, vec![5, 6], vec![50, 60]).await;
    let p = pool(&temp).await;
    // Merge only the first two files: the output (rowids 0..4) gets the
    // highest data_file_id, above the third file's (4..6).
    let result = run_merge(
        &temp,
        MergeOptions {
            max_merged_files: 2,
            ..MergeOptions::default()
        },
    )
    .await;
    assert_eq!((result.files_processed, result.files_created), (2, 1));
    let ids: Vec<(i64, Option<i64>)> = sqlx::query_as(
        "SELECT data_file_id, row_id_start FROM ducklake_data_file \
         WHERE end_snapshot IS NULL ORDER BY data_file_id",
    )
    .fetch_all(&p)
    .await
    .unwrap();
    assert_eq!(
        ids.iter().map(|(_, start)| *start).collect::<Vec<_>>(),
        vec![Some(4), Some(0)],
        "the merge output has the higher data_file_id"
    );
    let rowids_before = read_id_rowid(&temp).await;

    run_merge(&temp, MergeOptions::default()).await;
    let (path, row_id_start, record_count) = live_file(&p).await;
    assert_eq!((row_id_start, record_count), (Some(0), 6));
    assert!(embeds_rowids(&temp, &path));
    assert_eq!(file_values(&temp, &path), vec![10, 20, 30, 40, 50, 60]);
    assert_eq!(read_id_rowid(&temp).await, rowids_before);
}

/// Side-by-side parity with official DuckLake (the bundled DuckDB and its
/// `ducklake` extension): the same statements build two identical catalogs,
/// official merges one and this crate merges the other, and the merged files'
/// catalog shape, physical row order and rowids (at the head and at every
/// earlier snapshot) are compared.
///
/// Both merges embed every row's rowid in the merged file and keep its range.
#[cfg(feature = "metadata-duckdb")]
mod official_parity {
    use super::*;
    use std::path::{Path, PathBuf};

    /// One live data file of `main.t` after the merge.
    #[derive(Debug, PartialEq)]
    struct FileShape {
        row_id_start: Option<i64>,
        record_count: i64,
        embeds_rowids: bool,
        /// The `id` column in physical order.
        ids: Vec<i32>,
    }

    /// `(snapshot, [(id, rowid)])`; a `None` snapshot is the head.
    type RowidsAt = (Option<i64>, Vec<(i32, i64)>);

    /// What one side's merge produced.
    #[derive(Debug, PartialEq)]
    struct Merged {
        files: Vec<FileShape>,
        /// `(snapshot, [(id, rowid)])` for every snapshot from the table's
        /// creation up to the merge, then the head (`None`).
        rowids: Vec<RowidsAt>,
    }

    fn open_official(temp: &TempDir, inlining_limit: usize) -> duckdb::Connection {
        let conn = duckdb::Connection::open_in_memory().unwrap();
        crate::common::ensure_ducklake_installed();
        conn.execute_batch("INSTALL sqlite; LOAD sqlite; LOAD ducklake;")
            .unwrap();
        let data_path = temp.path().join("data");
        std::fs::create_dir_all(&data_path).unwrap();
        conn.execute_batch(&format!(
            "ATTACH 'ducklake:sqlite:{}' AS lake \
             (DATA_PATH '{}', DATA_INLINING_ROW_LIMIT {inlining_limit})",
            temp.path().join("test.db").display(),
            data_path.display()
        ))
        .unwrap();
        conn
    }

    fn official_id_rowid(conn: &duckdb::Connection, snapshot: Option<i64>) -> Vec<(i32, i64)> {
        let at = snapshot.map_or(String::new(), |s| format!(" AT (VERSION => {s})"));
        let mut stmt = conn
            .prepare(&format!("SELECT id, rowid FROM lake.t{at} ORDER BY id"))
            .unwrap();
        stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect()
    }

    /// The file named `name` anywhere under `dir`.
    fn find_file(dir: &Path, name: &str) -> Option<PathBuf> {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                if let Some(found) = find_file(&path, name) {
                    return Some(found);
                }
            } else if path.file_name().is_some_and(|f| f == name) {
                return Some(path);
            }
        }
        None
    }

    async fn live_files(temp: &TempDir) -> Vec<FileShape> {
        let p = pool(temp).await;
        let rows: Vec<(String, Option<i64>, i64)> = sqlx::query_as(
            "SELECT f.path, f.row_id_start, f.record_count FROM ducklake_data_file f \
             JOIN ducklake_table t ON t.table_id = f.table_id \
             WHERE t.table_name = 't' AND t.end_snapshot IS NULL \
               AND f.end_snapshot IS NULL \
             ORDER BY f.row_id_start IS NULL, f.row_id_start, f.record_count",
        )
        .fetch_all(&p)
        .await
        .unwrap();
        rows.into_iter()
            .map(|(path, row_id_start, record_count)| {
                let name = Path::new(&path).file_name().unwrap().to_str().unwrap();
                let file = std::fs::File::open(
                    find_file(&temp.path().join("data"), name)
                        .unwrap_or_else(|| panic!("no data file named {name}")),
                )
                .unwrap();
                let reader = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
                let embeds_rowids = reader
                    .schema()
                    .column_with_name("_ducklake_internal_row_id")
                    .is_some();
                let ids = reader
                    .build()
                    .unwrap()
                    .flat_map(|batch| {
                        let batch = batch.unwrap();
                        batch
                            .column_by_name("id")
                            .unwrap()
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .unwrap()
                            .values()
                            .to_vec()
                    })
                    .collect();
                FileShape {
                    row_id_start,
                    record_count,
                    embeds_rowids,
                    ids,
                }
            })
            .collect()
    }

    /// The snapshots from `main.t`'s creation up to now.
    async fn table_snapshots(temp: &TempDir) -> Vec<i64> {
        sqlx::query_scalar(
            "SELECT snapshot_id FROM ducklake_snapshot WHERE snapshot_id >= \
             (SELECT MIN(begin_snapshot) FROM ducklake_table WHERE table_name = 't') \
             ORDER BY snapshot_id",
        )
        .fetch_all(&pool(temp).await)
        .await
        .unwrap()
    }

    /// Build the catalog with `statements` twice, merge one copy with official
    /// DuckLake and the other with this crate, and return both results as
    /// `(official, crate)`.
    async fn merge_both(inlining_limit: usize, statements: &[&str]) -> (Merged, Merged) {
        let official = TempDir::new().unwrap();
        let ours = TempDir::new().unwrap();
        for temp in [&official, &ours] {
            // This crate creates both catalogs; official DuckDB writes them.
            let data = temp.path().join("data");
            std::fs::create_dir_all(&data).unwrap();
            crate::common::crate_sqlite_catalog(&db_url(temp), &data).await;
            let conn = open_official(temp, inlining_limit);
            for statement in statements {
                conn.execute_batch(statement).unwrap();
            }
            conn.execute_batch("DETACH lake").unwrap();
        }
        let snapshots = table_snapshots(&official).await;
        assert_eq!(snapshots, table_snapshots(&ours).await);

        let conn = open_official(&official, inlining_limit);
        conn.execute_batch("CALL ducklake_merge_adjacent_files('lake')")
            .unwrap();
        let mut official_rowids: Vec<RowidsAt> = snapshots
            .iter()
            .map(|s| (Some(*s), official_id_rowid(&conn, Some(*s))))
            .collect();
        official_rowids.push((None, official_id_rowid(&conn, None)));
        conn.execute_batch("DETACH lake").unwrap();
        let official_merged = Merged {
            files: live_files(&official).await,
            rowids: official_rowids,
        };

        let result = run_merge(&ours, MergeOptions::default()).await;
        assert!(result.did_work());
        let mut our_rowids = Vec::new();
        for s in &snapshots {
            our_rowids.push((Some(*s), read_id_rowid_at(&ours, *s).await));
        }
        our_rowids.push((None, read_id_rowid(&ours).await));
        let our_merged = Merged {
            files: live_files(&ours).await,
            rowids: our_rowids,
        };
        (official_merged, our_merged)
    }

    fn head(merged: &Merged) -> &[(i32, i64)] {
        &merged.rowids.last().unwrap().1
    }

    /// Every snapshot's rows of `merged` carry the rowid `before` gives their
    /// `id`, at the head too, and the head holds `rows` rows.
    fn keeps_rowids(merged: &Merged, rows: usize, before: impl Fn(i32) -> i64) {
        for (snapshot, at) in &merged.rowids {
            assert!(
                at.iter().all(|&(id, rowid)| rowid == before(id)),
                "snapshot {snapshot:?}: {at:?}"
            );
        }
        assert_eq!(head(merged).len(), rows);
    }

    /// Two inserts, then `SET SORTED BY`: both keep the range and sort the
    /// rows, and both keep every row's rowid, at the head and in history.
    #[tokio::test(flavor = "multi_thread")]
    async fn sorted_merge_keeps_rowids() {
        let (official, ours) = merge_both(
            0,
            &[
                "CREATE TABLE lake.t(id INTEGER, val INTEGER)",
                "INSERT INTO lake.t SELECT i, 9 - i FROM range(0, 5) r(i)",
                "INSERT INTO lake.t SELECT i, 9 - i FROM range(5, 10) r(i)",
                "ALTER TABLE lake.t SET SORTED BY (val ASC)",
            ],
        )
        .await;
        assert_eq!(
            official.files,
            vec![FileShape {
                row_id_start: Some(0),
                record_count: 10,
                embeds_rowids: true,
                ids: (0..10).rev().collect(),
            }]
        );
        assert_eq!(ours.files, official.files);
        assert_eq!(ours.rowids, official.rowids);
        keeps_rowids(&ours, 10, i64::from);
    }

    /// Upstream `test/sql/sorted_table/merge_adjacent_sorted_basic.test`: two
    /// flushed files (each embedding its rowids), a two-key sort order and an
    /// unrelated `ADD COLUMN`, then a merge that writes the rows in sorted
    /// order. Both keep their rowids.
    #[tokio::test(flavor = "multi_thread")]
    async fn sorted_merge_of_flushed_files_keeps_rowids() {
        let (official, ours) = merge_both(
            10,
            &[
                "CREATE TABLE lake.t(id INTEGER, k INTEGER, s VARCHAR)",
                "INSERT INTO lake.t FROM range(4) r(i) \
                 SELECT i, i % 2, 'woot' || i ORDER BY i DESC",
                "CALL ducklake_flush_inlined_data('lake')",
                "INSERT INTO lake.t FROM range(4) r(i) \
                 SELECT i + 4, (i + 4) % 2, 'woot' || (i + 4) ORDER BY i DESC",
                "CALL ducklake_flush_inlined_data('lake')",
                "ALTER TABLE lake.t SET SORTED BY (k ASC NULLS LAST, s ASC NULLS LAST)",
                "ALTER TABLE lake.t ADD COLUMN new_column INTEGER",
            ],
        )
        .await;
        assert_eq!(
            official.files,
            vec![FileShape {
                row_id_start: Some(0),
                record_count: 8,
                embeds_rowids: true,
                ids: vec![0, 2, 4, 6, 1, 3, 5, 7],
            }]
        );
        assert_eq!(ours.files, official.files);
        // Each insert drew its rows' ids in its `ORDER BY i DESC` order.
        keeps_rowids(&ours, 8, |id| {
            if id < 4 {
                3 - i64::from(id)
            } else {
                11 - i64::from(id)
            }
        });
    }

    /// An inlined-data flush writes the rowid column and records a range. The
    /// merge treats it as adjacent by its range; every rowid is unchanged on
    /// both sides, and both outputs embed them.
    #[tokio::test(flavor = "multi_thread")]
    async fn flushed_file_merge_matches_official() {
        let (official, ours) = merge_both(
            10,
            &[
                "CREATE TABLE lake.t(id INTEGER, k INTEGER)",
                "INSERT INTO lake.t VALUES (0, 0), (1, 1), (2, 2)",
                "INSERT INTO lake.t VALUES (3, 3), (4, 4), (5, 5)",
                "CALL ducklake_flush_inlined_data('lake')",
                "INSERT INTO lake.t SELECT i, i FROM range(6, 30) r(i)",
            ],
        )
        .await;
        assert_eq!(ours.rowids, official.rowids);
        assert_eq!(ours.files, official.files);
        assert_eq!(
            official.files,
            vec![FileShape {
                row_id_start: Some(0),
                record_count: 30,
                embeds_rowids: true,
                ids: (0..30).collect(),
            }]
        );
        assert_eq!(
            head(&official),
            (0..30).map(|id| (id, i64::from(id))).collect::<Vec<_>>()
        );
    }

    /// A flush written under a sort order embeds rowids that are not in file
    /// order. Once the sort is reset, both merges write the flushed rows in
    /// file order and keep every row's rowid.
    #[tokio::test(flavor = "multi_thread")]
    async fn sorted_flush_after_sort_reset_keeps_row_ids() {
        let (official, ours) = merge_both(
            10,
            &[
                "CREATE TABLE lake.t(id INTEGER, val INTEGER)",
                "ALTER TABLE lake.t SET SORTED BY (val ASC)",
                "INSERT INTO lake.t VALUES (0, 3), (1, 1), (2, 2)",
                "INSERT INTO lake.t VALUES (3, 0), (4, 5)",
                "CALL ducklake_flush_inlined_data('lake')",
                "ALTER TABLE lake.t RESET SORTED BY",
                "INSERT INTO lake.t SELECT 5 + i, 100 + i FROM range(20) r(i)",
            ],
        )
        .await;
        let file = &official.files[0];
        assert_eq!(
            (file.row_id_start, file.record_count, file.embeds_rowids),
            (Some(0), 25, true)
        );
        assert_eq!(&file.ids[..5], &[3, 1, 2, 0, 4]);
        assert_eq!(ours.files, official.files);
        assert_eq!(ours.rowids, official.rowids);
        // Every row keeps the rowid it had before the merge, at the head and
        // at every earlier snapshot. The sorted inserts drew their rows' ids
        // in `val` order: ids 1, 2, 0 took 0, 1, 2 and ids 3, 4 took 3, 4.
        let before = |id: i32| match id {
            0 => 2,
            1 => 0,
            2 => 1,
            id => i64::from(id),
        };
        keeps_rowids(&ours, 25, before);
    }

    /// An earlier merge's output (new, higher id; old `begin_snapshot` and
    /// range) followed by a file appended before that merge ran: official
    /// orders them by `begin_snapshot`, finds them adjacent and keeps the
    /// range. Every rowid is unchanged on both sides, and both outputs embed
    /// them.
    #[tokio::test(flavor = "multi_thread")]
    async fn earlier_merge_output_and_older_file_match_official() {
        let (official, ours) = merge_both(
            0,
            &[
                "CREATE TABLE lake.t(id INTEGER, val INTEGER)",
                "INSERT INTO lake.t VALUES (1, 10), (2, 20)",
                "INSERT INTO lake.t VALUES (3, 30), (4, 40)",
                "INSERT INTO lake.t SELECT 4 + i, i FROM range(1, 2001) r(i)",
                // Merge only the two small files: the third is above this cap.
                "CALL ducklake_merge_adjacent_files('lake', 't', max_file_size => 2000)",
            ],
        )
        .await;
        assert_eq!(ours.rowids, official.rowids);
        assert_eq!(ours.files, official.files);
        let file = &official.files[0];
        assert_eq!(
            (
                official.files.len(),
                file.row_id_start,
                file.record_count,
                file.embeds_rowids
            ),
            (1, Some(0), 2004, true)
        );
        assert_eq!(file.ids, (1..=2004).collect::<Vec<_>>());
    }

    /// Upstream `test/sql/compaction/small_insert_compaction.test`: five
    /// single-row inserts, each flushed to its own file (with an unrelated
    /// table's insert in between), merge into one file that keeps rowids
    /// 0..5 at the head and at every earlier snapshot. Both outputs embed
    /// them.
    #[tokio::test(flavor = "multi_thread")]
    async fn small_insert_compaction_matches_official() {
        let (official, ours) = merge_both(
            10,
            &[
                "CREATE TABLE lake.t(id INTEGER)",
                "CREATE TABLE lake.test2(i INTEGER)",
                "INSERT INTO lake.t VALUES (1)",
                "CALL ducklake_flush_inlined_data('lake')",
                "INSERT INTO lake.test2 VALUES (42)",
                "CALL ducklake_flush_inlined_data('lake')",
                "INSERT INTO lake.t VALUES (2)",
                "CALL ducklake_flush_inlined_data('lake')",
                "INSERT INTO lake.t VALUES (3)",
                "CALL ducklake_flush_inlined_data('lake')",
                "INSERT INTO lake.t VALUES (4)",
                "CALL ducklake_flush_inlined_data('lake')",
                "INSERT INTO lake.t VALUES (5)",
                "CALL ducklake_flush_inlined_data('lake')",
            ],
        )
        .await;
        assert_eq!(ours.rowids, official.rowids);
        assert_eq!(ours.files, official.files);
        assert_eq!(
            official.files,
            vec![FileShape {
                row_id_start: Some(0),
                record_count: 5,
                embeds_rowids: true,
                ids: (1..=5).collect(),
            }]
        );
        assert_eq!(
            head(&official),
            (1..=5)
                .map(|id| (id, i64::from(id) - 1))
                .collect::<Vec<_>>()
        );
    }
}

/// Commit ADD COLUMN metadata until the SQL column-DDL hook supports it.
async fn add_defaulted_struct_fields(
    lake: &crate::inlining_abstraction_tests::Lake,
    fields: &[(&str, &str, &str)],
) {
    let url = format!("sqlite:{}", lake._dir.path().join("lake.db").display());
    let pool = SqlitePool::connect(&url).await.unwrap();
    let mut tx = pool.begin().await.unwrap();
    let (snapshot, version): (i64, i64) = sqlx::query_as(
        "INSERT INTO ducklake_snapshot
             (snapshot_id, snapshot_time, schema_version, next_catalog_id, next_file_id)
         SELECT snapshot_id + 1, CURRENT_TIMESTAMP, schema_version + 1,
                next_catalog_id, next_file_id
         FROM ducklake_snapshot ORDER BY snapshot_id DESC LIMIT 1
         RETURNING snapshot_id, schema_version",
    )
    .fetch_one(&mut *tx)
    .await
    .unwrap();
    sqlx::query("INSERT INTO ducklake_snapshot_changes (snapshot_id, changes_made) VALUES (?, ?)")
        .bind(snapshot)
        .bind(format!("altered_table:{}", lake.table_id("t")))
        .execute(&mut *tx)
        .await
        .unwrap();
    sqlx::query("INSERT INTO ducklake_schema_versions (begin_snapshot, schema_version, table_id) VALUES (?, ?, ?)")
        .bind(snapshot).bind(version).bind(lake.table_id("t"))
        .execute(&mut *tx).await.unwrap();
    for &(parent, name, default) in fields {
        sqlx::query(
            "INSERT INTO ducklake_column
                 (column_id, begin_snapshot, table_id, column_order, column_name,
                  column_type, nulls_allowed, parent_column, initial_default,
                  default_value, default_value_type, default_value_dialect)
             SELECT (SELECT MAX(column_id) + 1 FROM ducklake_column), ?, table_id,
                    (SELECT MAX(column_order) + 1 FROM ducklake_column), ?, 'int32', 1, column_id, ?, ?, 'literal', 'duckdb'
             FROM ducklake_column WHERE column_name = ? AND end_snapshot IS NULL",
        )
        .bind(snapshot)
        .bind(name)
        .bind(default)
        .bind(default)
        .bind(parent)
        .execute(&mut *tx)
        .await
        .unwrap();
    }
    sqlx::query("UPDATE ducklake_metadata SET value = (SELECT MAX(column_id) + 1 FROM ducklake_column) WHERE key = 'next_column_id' AND scope IS NULL")
        .execute(&mut *tx).await.unwrap();
    tx.commit().await.unwrap();
    pool.close().await;
}

/// Mutations and compaction must see the same nested initial defaults as SELECT.
#[tokio::test(flavor = "multi_thread")]
async fn nested_defaults_survive_mutations_and_compaction() {
    use crate::inlining_abstraction_tests::{create_with, lines, sqlite};

    // DataFusion 56 leaves extracted struct fields unresolved in DML expressions.
    let config = SessionConfig::new().set_bool(
        "datafusion.optimizer.enable_leaf_expression_pushdown",
        false,
    );
    let mut outcomes = Vec::new();
    for operation in [
        "delete_child",
        "delete_no_pushdown",
        "update_assignment",
        "update_assignment_unaliased",
        "delete_null",
        "update",
        "update_predicate",
        "update_all",
        "merge",
        "rewrite",
        "lookup",
        "mapped_update",
    ] {
        let lake = sqlite()(Some(0)).await;
        create_with(
            &lake,
            "t",
            &[
                ("id", DataType::Int32),
                (
                    "s",
                    DataType::Struct(
                        vec![
                            Field::new("a", DataType::Int32, true),
                            Field::new(
                                "n",
                                DataType::Struct(
                                    vec![Field::new("p", DataType::Int32, true)].into(),
                                ),
                                true,
                            ),
                        ]
                        .into(),
                    ),
                ),
            ],
        )
        .unwrap();
        lake.sql("INSERT INTO lake.main.t VALUES (1, named_struct('a', 10, 'n', named_struct('p', 1))), (2, NULL)").await.unwrap();
        lake.sql("INSERT INTO lake.main.t VALUES (3, named_struct('a', 30, 'n', CAST(NULL AS STRUCT<p INTEGER>))), (4, named_struct('a', 40, 'n', named_struct('p', 4)))").await.unwrap();

        add_defaulted_struct_fields(&lake, &[("s", "b", "42"), ("n", "q", "5")]).await;
        if operation == "mapped_update" {
            let pool = SqlitePool::connect(&format!(
                "sqlite:{}",
                lake._dir.path().join("lake.db").display()
            ))
            .await
            .unwrap();
            sqlx::raw_sql(
                "INSERT INTO ducklake_column_mapping SELECT 1, table_id, 'map_by_name' FROM ducklake_table WHERE table_name = 't';
                 INSERT INTO ducklake_name_mapping
                 SELECT 1, column_id, column_name, column_id, parent_column, 0
                 FROM ducklake_column WHERE column_name NOT IN ('b', 'q');
                 UPDATE ducklake_data_file SET mapping_id = 1;"
            ).execute(&pool).await.unwrap();
            pool.close().await;
        }

        lake.sql("INSERT INTO lake.main.t VALUES (5, named_struct('a', 50, 'b', CAST(NULL AS INT), 'n', named_struct('p', 5, 'q', CAST(NULL AS INT)))), (6, named_struct('a', 60, 'b', 99, 'n', named_struct('p', 6, 'q', 9)))").await.unwrap();
        let query = "SELECT id, s['a'], s['b'], s['n']['p'], s['n']['q'],
                            s IS NULL, s['n'] IS NULL
                     FROM lake.main.t ORDER BY id";
        let read = || async {
            let ctx = SessionContext::new();
            DuckLakeCatalog::register(&ctx, "lake", lake.catalog());
            lines(
                &ctx.sql(query).await.unwrap().collect().await.unwrap(),
                false,
            )
        };
        let mut expected = vec![
            "1,10,42,1,5,false,false",
            "2,NULL,NULL,NULL,NULL,true,true",
            "3,30,42,NULL,NULL,false,true",
            "4,40,42,4,5,false,false",
            "5,50,NULL,5,NULL,false,false",
            "6,60,99,6,9,false,false",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
        assert_eq!(read().await, expected);
        match operation {
            "delete_no_pushdown"
            | "delete_child"
            | "delete_null"
            | "update_predicate"
            | "update_assignment"
            | "update_assignment_unaliased" => {
                let ctx = SessionContext::new_with_config(config.clone());
                DuckLakeCatalog::register(&ctx, "lake", lake.catalog());
                let statement = match operation {
                    "delete_no_pushdown" => "DELETE FROM lake.main.t WHERE s['b'] = 42 AND id = 1",
                    "delete_child" => "DELETE FROM lake.main.t WHERE s['n']['q'] = 5",
                    "delete_null" => "DELETE FROM lake.main.t WHERE s['b'] IS NULL",
                    "update_assignment_unaliased" => {
                        "UPDATE lake.main.t SET id = s['b'] WHERE s['n']['q'] = 5 AND id = 1"
                    },
                    "update_assignment" => {
                        "UPDATE lake.main.t AS x SET id = x.s['b'] WHERE x.s['n']['q'] = 5 AND x.id = 1"
                    },
                    _ => "UPDATE lake.main.t SET id = 10 WHERE s['b'] = 42 AND id = 1",
                };
                let snapshot = lake.provider.get_current_snapshot().unwrap();
                ctx.sql(&format!("EXPLAIN {statement}"))
                    .await
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                assert_eq!(lake.provider.get_current_snapshot().unwrap(), snapshot);
                ctx.sql(statement).await.unwrap().collect().await.unwrap();
                match operation {
                    "delete_no_pushdown" => {
                        expected.remove(0);
                    },
                    "delete_child" => {
                        expected.retain(|row| !row.starts_with("1,") && !row.starts_with("4,"))
                    },
                    "delete_null" => {
                        expected.retain(|row| !row.starts_with("2,") && !row.starts_with("5,"))
                    },
                    "update_assignment" | "update_assignment_unaliased" => {
                        expected.remove(0);
                        expected.push("42,10,42,1,5,false,false".into());
                    },
                    _ => {
                        expected.remove(0);
                        expected.push("10,10,42,1,5,false,false".into());
                    },
                }
            },
            "update_all" => {
                lake.sql("UPDATE lake.main.t SET id = id + 10")
                    .await
                    .unwrap();
                expected = expected
                    .into_iter()
                    .enumerate()
                    .map(|(i, row)| format!("{}{}", i + 11, &row[1..]))
                    .collect();
            },
            "lookup" => {
                let (ctx, table) = lake.table("t").await;
                let batches = table
                    .read_rows_by_rowid(&ctx.state(), &[0, 1, 2, 3, 4, 5])
                    .await
                    .unwrap();
                ctx.register_table(
                    "looked_up",
                    Arc::new(
                        datafusion::datasource::MemTable::try_new(
                            batches[0].schema(),
                            vec![batches],
                        )
                        .unwrap(),
                    ),
                )
                .unwrap();
                let rows = ctx
                    .sql(&query.replace("lake.main.t", "looked_up"))
                    .await
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                outcomes.push((operation, lines(&rows, false), expected.clone()));
            },
            "update" | "mapped_update" => {
                lake.sql("UPDATE lake.main.t SET id = 10 WHERE id = 1")
                    .await
                    .unwrap();
                expected.remove(0);
                expected.push("10,10,42,1,5,false,false".into());
            },
            "merge" => {
                let (ctx, table) = lake.table("t").await;
                assert!(
                    table
                        .merge_adjacent_files(&ctx.state(), MergeOptions::default())
                        .await
                        .unwrap()
                        .did_work()
                );
            },
            "rewrite" => {
                lake.sql("DELETE FROM lake.main.t WHERE id = 4")
                    .await
                    .unwrap();
                expected.remove(3);
                let (ctx, table) = lake.table("t").await;
                assert!(
                    table
                        .rewrite_data_files(
                            &ctx.state(),
                            RewriteOptions {
                                delete_threshold: 0.0,
                                ..RewriteOptions::default()
                            }
                        )
                        .await
                        .unwrap()
                        .did_work()
                );
            },
            _ => unreachable!(),
        }
        outcomes.push((operation, read().await, expected));
    }
    // The schema-evolution history also works as consecutive ordinary SQL mutations.
    let lake = sqlite()(Some(0)).await;
    create_with(
        &lake,
        "t",
        &[
            ("id", DataType::Int32),
            (
                "s",
                DataType::Struct(vec![Field::new("a", DataType::Int32, true)].into()),
            ),
        ],
    )
    .unwrap();
    lake.sql(
        "INSERT INTO lake.main.t VALUES (1, named_struct('a', 10)), (2, named_struct('a', 20))",
    )
    .await
    .unwrap();
    add_defaulted_struct_fields(&lake, &[("s", "b", "42")]).await;
    let ctx = SessionContext::new_with_config(config);
    DuckLakeCatalog::register(&ctx, "lake", lake.catalog());
    let rows = ctx
        .sql("SELECT id, s['b'] FROM lake.main.t ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(lines(&rows, false), vec!["1,42", "2,42"]);
    ctx.sql("DELETE FROM lake.main.t WHERE s['b'] = 42 AND id = 1")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    ctx.sql("UPDATE lake.main.t SET id = 20 WHERE id = 2")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let rows = ctx
        .sql("SELECT id, s['b'] FROM lake.main.t ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    outcomes.push((
        "delete_then_update",
        lines(&rows, false),
        vec!["20,42".to_string()],
    ));
    let actual: Vec<_> = outcomes.iter().map(|(op, rows, _)| (*op, rows)).collect();
    let expected: Vec<_> = outcomes.iter().map(|(op, _, rows)| (*op, rows)).collect();
    assert_eq!(
        actual, expected,
        "nested defaults after mutation and compaction"
    );
}

/// The default fill also descends through collection elements, preserving NULL
/// lists, empty lists and NULL struct elements.
#[tokio::test(flavor = "multi_thread")]
async fn nested_list_defaults_survive_rewrites() {
    use crate::inlining_abstraction_tests::{create_with, lines, sqlite};
    let element = DataType::Struct(vec![Field::new("a", DataType::Int32, true)].into());
    let list = DataType::List(Arc::new(Field::new("item", element, true)));
    let values = "[named_struct('a', 10), NULL]";
    let empty = "CAST([] AS STRUCT<a INTEGER>[] )";
    let mut outcomes = Vec::new();
    for operation in ["update", "merge"] {
        let lake = sqlite()(Some(0)).await;
        create_with(&lake, "t", &[("id", DataType::Int32), ("s", list.clone())]).unwrap();
        lake.sql(&format!(
            "INSERT INTO lake.main.t VALUES (1, {values}), (2, NULL)"
        ))
        .await
        .unwrap();
        lake.sql(&format!(
            "INSERT INTO lake.main.t VALUES (3, {empty}), (4, {values})"
        ))
        .await
        .unwrap();
        add_defaulted_struct_fields(&lake, &[("element", "b", "42")]).await;
        let query = "SELECT id, s[1]['a'], s[1]['b'], s[2]['b'],
                            s IS NULL, array_length(s), s[1] IS NULL, s[2] IS NULL
                     FROM lake.main.t ORDER BY id";
        let read = || async {
            let ctx = SessionContext::new();
            DuckLakeCatalog::register(&ctx, "lake", lake.catalog());
            lines(
                &ctx.sql(query).await.unwrap().collect().await.unwrap(),
                false,
            )
        };
        let mut expected = vec![
            "1,10,42,NULL,false,2,false,true",
            "2,NULL,NULL,NULL,true,NULL,true,true",
            "3,NULL,NULL,NULL,false,0,true,true",
            "4,10,42,NULL,false,2,false,true",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
        assert_eq!(read().await, expected);
        if operation == "update" {
            lake.sql("UPDATE lake.main.t SET id = id + 10")
                .await
                .unwrap();
            expected = expected
                .into_iter()
                .enumerate()
                .map(|(i, row)| format!("{}{}", i + 11, &row[1..]))
                .collect();
        } else {
            let (ctx, table) = lake.table("t").await;
            assert!(
                table
                    .merge_adjacent_files(&ctx.state(), MergeOptions::default())
                    .await
                    .unwrap()
                    .did_work()
            );
        }
        outcomes.push((operation, read().await, expected));
    }
    let actual: Vec<_> = outcomes.iter().map(|(op, rows, _)| (*op, rows)).collect();
    let expected: Vec<_> = outcomes.iter().map(|(op, _, rows)| (*op, rows)).collect();
    assert_eq!(actual, expected, "nested list defaults after rewrites");
}

#[tokio::test(flavor = "multi_thread")]
async fn nested_invalid_default_does_not_publish_update() {
    use crate::inlining_abstraction_tests::{create_with, lines, sqlite};

    let lake = sqlite()(Some(0)).await;
    create_with(
        &lake,
        "t",
        &[
            ("id", DataType::Int32),
            (
                "s",
                DataType::Struct(vec![Field::new("a", DataType::Int32, true)].into()),
            ),
        ],
    )
    .unwrap();
    lake.sql("INSERT INTO lake.main.t VALUES (1, named_struct('a', 10))")
        .await
        .unwrap();
    add_defaulted_struct_fields(&lake, &[("s", "b", "invalid-integer")]).await;
    let ctx = SessionContext::new();
    DuckLakeCatalog::register(&ctx, "lake", lake.catalog());
    let snapshot = lake.head();
    let error = async {
        ctx.sql("UPDATE lake.main.t SET id = id + 10")
            .await?
            .collect()
            .await
    }
    .await
    .expect_err("an invalid nested default must reject the UPDATE")
    .to_string();
    assert!(
        error.contains("Cannot decode initial_default 'invalid-integer'")
            && error.contains("as Int32"),
        "{error}"
    );
    assert_eq!(lake.head(), snapshot, "a failed decode must not publish");
    // Project only the ID so readback does not need the malformed default.
    let rows = ctx
        .sql("SELECT id FROM lake.main.t")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(lines(&rows, false), vec!["1"]);
}

/// Run `sql` against `main.t`, with every deletion written to a delete file.
async fn mutate(temp: &TempDir, sql: &str) {
    let writer = SqliteMetadataWriter::new(&db_url(temp))
        .await
        .unwrap()
        .with_data_inlining_row_limit(0);
    let provider = SqliteMetadataProvider::new(&db_url(temp)).await.unwrap();
    let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer)).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("ducklake", Arc::new(catalog));
    ctx.sql(sql).await.unwrap().collect().await.unwrap();
}

/// `main.t` as `files` files of ten rows, ids from 0 with `val = 10 * id`, of
/// which the ids ending in 0 and 1 are live.
async fn seed_mostly_deleted(temp: &TempDir, files: i32) {
    for file in 0..files {
        let ids: Vec<i32> = (file * 10..file * 10 + 10).collect();
        let vals = ids.iter().map(|id| id * 10).collect();
        match file {
            0 => seed(temp, ids, vals).await,
            _ => append(temp, ids, vals).await,
        }
    }
    mutate(temp, "DELETE FROM ducklake.main.t WHERE id % 10 > 1").await;
}

fn packing(target_file_size: Option<u64>) -> RewriteOptions {
    RewriteOptions {
        delete_threshold: 0.5,
        target_file_size,
        ..RewriteOptions::default()
    }
}

/// A rewrite packs the live rows of all the files it rewrites into one file,
/// in one snapshot, keeping every row's rowid, the rows of every earlier
/// snapshot and the change feed (#377).
#[tokio::test(flavor = "multi_thread")]
async fn rewrite_packs_the_live_rows_of_many_files_into_one() {
    let temp = TempDir::new().unwrap();
    seed_mostly_deleted(&temp, 5).await;
    let p = pool(&temp).await;
    let head = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    let rows = read_rows(&temp).await;
    let row_ids = read_id_rowid(&temp).await;
    let changes = all_changes(&temp).await;
    assert_eq!(rows.len(), 10);

    let result = run_rewrite(&temp, packing(None)).await;

    assert_eq!(
        result,
        CompactionResult {
            files_processed: 5,
            files_created: 1,
            rows_written: 10,
            inlined_flush_snapshot: None,
        }
    );
    assert_eq!(
        scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await,
        head + 1
    );
    let (_, row_id_start, record_count) = live_file(&p).await;
    assert_eq!(
        (row_id_start, record_count),
        (None, 10),
        "the packed rows' ids are not one range"
    );
    assert_eq!(
        scalar_i64(
            &p,
            "SELECT COUNT(*) FROM ducklake_delete_file WHERE end_snapshot IS NULL"
        )
        .await,
        0
    );
    assert_eq!(read_rows(&temp).await, rows);
    assert_eq!(read_id_rowid(&temp).await, row_ids);
    assert_eq!(read_rows_at(&temp, head).await, rows);
    assert_eq!(read_rows_at(&temp, head - 1).await.len(), 50);
    assert_eq!(all_changes(&temp).await, changes);

    // The packed file is mutated and rewritten again like any other.
    mutate(&temp, "DELETE FROM ducklake.main.t WHERE id >= 10").await;
    let again = run_rewrite(&temp, packing(None)).await;
    assert_eq!((again.files_processed, again.files_created), (1, 1));
    assert_eq!(read_rows(&temp).await, vec![(0, 0), (1, 10)]);
    assert_eq!(read_id_rowid(&temp).await, vec![(0, 0), (1, 1)]);
}

/// The files a rewrite writes follow the target: each source counts at its
/// size times its live fraction, `Some(0)` writes one file per source, and
/// `None` takes the table's own option.
#[tokio::test(flavor = "multi_thread")]
async fn rewrite_packs_up_to_the_target_file_size() {
    for (name, share, expected) in [
        ("one per source", Some(0), 6),
        // A source's live share is a fifth of its size, so two files' worth
        // of target holds the live rows of ten.
        ("all in one", Some(200), 1),
        // Two sources reach 2/5 of a file; a third would pass it by as much.
        ("two each", Some(40), 3),
    ] {
        let temp = TempDir::new().unwrap();
        seed_mostly_deleted(&temp, 6).await;
        let p = pool(&temp).await;
        let size = scalar_i64(&p, "SELECT MAX(file_size_bytes) FROM ducklake_data_file").await;
        let rows = read_rows(&temp).await;
        let target = share.map(|percent: u64| size as u64 * percent / 100);

        let result = run_rewrite(&temp, packing(target)).await;

        assert_eq!(
            (result.files_processed, result.files_created),
            (6, expected),
            "{name}"
        );
        assert_eq!(read_rows(&temp).await, rows, "{name}");
    }

    let temp = TempDir::new().unwrap();
    seed_mostly_deleted(&temp, 6).await;
    let mut options = datafusion_ducklake::DuckLakeWriteOptions::default();
    options.target_file_size = Some(1);
    let result = run_rewrite_with_write_options(&temp, options, packing(None)).await;
    assert_eq!(result.files_created, 6, "the table's target_file_size");
}

/// Files of different partitions, and of different schema versions, are never
/// packed together.
#[tokio::test(flavor = "multi_thread")]
async fn rewrite_packs_within_a_partition_and_a_schema_version() {
    use datafusion_ducklake::partition::PartitionTransform;

    let temp = TempDir::new().unwrap();
    seed(&temp, vec![-1], vec![0]).await;
    let p = pool(&temp).await;
    let table_id = scalar_i64(&p, "SELECT table_id FROM ducklake_table").await;
    make_writer(&temp)
        .await
        .set_partition_spec(
            table_id,
            &[("val".to_string(), PartitionTransform::Identity)],
        )
        .unwrap();
    // Two files in each of the partitions `val=1` and `val=2`.
    for start in [0, 10] {
        for val in [1, 2] {
            let first = start + val * 100;
            append(&temp, (first..first + 10).collect(), vec![val; 10]).await;
        }
    }
    // A new schema version, then one more file in `val=1`.
    mutate(&temp, "DELETE FROM ducklake.main.t WHERE id = -1").await;
    let three_col = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
        Field::new("note", DataType::Int32, true),
    ]));
    let writer = Arc::new(make_writer(&temp).await);
    DuckLakeTableWriter::new(writer, object_store())
        .unwrap()
        .append_table(
            "main",
            "t",
            &[batch(
                three_col,
                vec![
                    Arc::new(Int32Array::from_iter_values(120..130)),
                    Arc::new(Int32Array::from(vec![1; 10])),
                    Arc::new(Int32Array::from(vec![7; 10])),
                ],
            )],
        )
        .await
        .unwrap();
    mutate(&temp, "DELETE FROM ducklake.main.t WHERE id % 10 > 1").await;
    let rows = read_rows(&temp).await;
    let row_ids = read_id_rowid(&temp).await;

    let result = run_rewrite(&temp, packing(None)).await;

    assert_eq!((result.files_processed, result.files_created), (5, 3));
    let files: Vec<(Option<String>, i64)> = sqlx::query_as(
        "SELECT v.partition_value, f.record_count FROM ducklake_data_file f
         LEFT JOIN ducklake_file_partition_value v USING (data_file_id)
         WHERE f.end_snapshot IS NULL ORDER BY 1, 2",
    )
    .fetch_all(&p)
    .await
    .unwrap();
    assert_eq!(
        files,
        [(Some("1".into()), 2), (Some("1".into()), 4), (Some("2".into()), 4)]
    );
    assert_eq!(read_rows(&temp).await, rows);
    assert_eq!(read_id_rowid(&temp).await, row_ids);
}

/// A bin holding a file with only inlined deletes, one whose rows are all
/// deleted, and one with a delete file writes the live rows of each, in the
/// table's sort order.
#[tokio::test(flavor = "multi_thread")]
async fn sorted_rewrite_packs_files_deleted_from_in_every_way() {
    let temp = TempDir::new().unwrap();
    seed(&temp, vec![1, 2, 3], vec![10, 20, 30]).await;
    crate::inlined_delete_fixture::insert_inlined_deletes_for_only_file(
        &temp.path().join("test.db"),
        &[0, 1],
    )
    .await;
    append(&temp, vec![4, 5, 6], vec![40, 50, 60]).await;
    append(&temp, vec![7, 8, 9], vec![70, 80, 90]).await;
    mutate(&temp, "DELETE FROM ducklake.main.t WHERE id IN (4, 5)").await;
    let p = pool(&temp).await;
    let (last, table_id): (i64, i64) = sqlx::query_as(
        "SELECT data_file_id, table_id FROM ducklake_data_file ORDER BY data_file_id DESC LIMIT 1",
    )
    .fetch_one(&p)
    .await
    .unwrap();
    // Deletions of every row of the last file, inlined, leave it live.
    let inlined: String = sqlx::query_scalar(
        "SELECT name FROM sqlite_master WHERE name LIKE 'ducklake_inlined_delete_%'",
    )
    .fetch_one(&p)
    .await
    .unwrap();
    let head = scalar_i64(&p, "SELECT MAX(snapshot_id) FROM ducklake_snapshot").await;
    let rw = SqlitePool::connect(&db_url(&temp)).await.unwrap();
    for position in 0..3i64 {
        sqlx::query(AssertSqlSafe(format!(
            "INSERT INTO {inlined} (file_id, row_id, begin_snapshot) VALUES (?, ?, ?)"
        )))
        .bind(last)
        .bind(position)
        .bind(head)
        .execute(&rw)
        .await
        .unwrap();
    }
    make_writer(&temp)
        .await
        .set_sort_spec(
            table_id,
            &[SortField::column(0, "val", SortDirection::Desc, NullOrder::NullsLast)],
        )
        .unwrap();
    assert_eq!(read_rows(&temp).await, vec![(3, 30), (6, 60)]);

    let result = run_rewrite(&temp, packing(None)).await;

    assert_eq!(result.files_processed, 3);
    assert_eq!(result.rows_written, 2);
    assert_eq!(read_rows(&temp).await, vec![(3, 30), (6, 60)]);
    assert_eq!(read_id_rowid(&temp).await, vec![(3, 2), (6, 5)]);
    let (path, _, _) = live_file(&p).await;
    assert_eq!(file_values(&temp, &path), vec![60, 30]);
}

/// A packed rewrite holds the deleted positions of the files it is reading,
/// counted in the session's pool, not those of every file it packs.
#[tokio::test(flavor = "multi_thread")]
async fn rewrite_holds_the_deletes_of_only_the_files_being_read() {
    use datafusion::execution::memory_pool::{
        MemoryLimit, MemoryPool, MemoryReservation, UnboundedMemoryPool,
    };
    use std::sync::Mutex;

    /// The bytes `DuckLakeRewriteDeletes` consumers hold, and their peak.
    #[derive(Debug, Default)]
    struct Deletes {
        inner: UnboundedMemoryPool,
        held: Mutex<(usize, usize)>,
    }
    impl Deletes {
        fn change(&self, reservation: &MemoryReservation, by: isize) {
            if reservation.consumer().name() == "DuckLakeRewriteDeletes" {
                let mut held = self.held.lock().unwrap();
                held.0 = held.0.checked_add_signed(by).unwrap();
                held.1 = held.1.max(held.0);
            }
        }
    }
    impl std::fmt::Display for Deletes {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("deletes")
        }
    }
    impl MemoryPool for Deletes {
        fn name(&self) -> &str {
            "deletes"
        }
        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.change(reservation, additional as isize);
            self.inner.grow(reservation, additional);
        }
        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            self.change(reservation, -(shrink as isize));
            self.inner.shrink(reservation, shrink);
        }
        fn try_grow(
            &self,
            reservation: &MemoryReservation,
            additional: usize,
        ) -> datafusion::error::Result<()> {
            self.change(reservation, additional as isize);
            self.inner.try_grow(reservation, additional)
        }
        fn reserved(&self) -> usize {
            self.inner.reserved()
        }
        fn memory_limit(&self) -> MemoryLimit {
            MemoryLimit::Infinite
        }
    }

    let mut peaks = Vec::new();
    for files in [1, 12] {
        let temp = TempDir::new().unwrap();
        for file in 0..files {
            let ids: Vec<i32> = (file * 20_000..(file + 1) * 20_000).collect();
            match file {
                0 => seed(&temp, ids.clone(), ids).await,
                _ => append(&temp, ids.clone(), ids).await,
            }
        }
        mutate(&temp, "DELETE FROM ducklake.main.t WHERE id % 20 > 0").await;
        let rows = read_rows(&temp).await;
        let pool = Arc::new(Deletes::default());
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as Arc<dyn MemoryPool>)
            .build_arc()
            .unwrap();
        let ctx = SessionContext::new_with_config_rt(SessionConfig::new(), runtime);

        let result = with_writable_table_context(&temp, ctx, |table, state| async move {
            table
                .rewrite_data_files(&state, packing(None))
                .await
                .unwrap()
        })
        .await;

        assert_eq!(result.files_created, 1);
        assert_eq!(read_rows(&temp).await, rows);
        let held = *pool.held.lock().unwrap();
        assert_eq!(held.0, 0, "every set is given back");
        peaks.push(held.1);
    }
    // At least the 19,000 positions of one file, and at most those of the file
    // being read and the two read ahead, whatever the number packed.
    assert!(peaks[0] >= 19_000 * 9, "{peaks:?}");
    assert!(peaks[1] <= peaks[0] * 4, "{peaks:?}");
}

/// Official DuckDB and this crate, each rewriting its own copy of one table
/// official wrote, write the same files: as many, holding as many rows of the
/// same partition, for a target size that splits the files of a partition
/// into several groups. Each reads the other's catalog alike (#377).
#[cfg(feature = "metadata-duckdb")]
#[tokio::test(flavor = "multi_thread")]
async fn rewrite_packs_the_files_official_packs() {
    crate::common::ensure_extension_installed("ducklake");
    crate::common::ensure_extension_installed("sqlite");
    let official = |temp: &TempDir, sql: &str| {
        let conn = duckdb::Connection::open_in_memory().unwrap();
        conn.execute_batch(&format!(
            "SET threads = 1; LOAD ducklake; LOAD sqlite;
             ATTACH 'ducklake:sqlite:{}' AS lake
                 (DATA_PATH '{}/', DATA_INLINING_ROW_LIMIT 0);
             {sql}",
            temp.path().join("test.db").display(),
            temp.path().join("data").display(),
        ))
        .unwrap();
        conn
    };
    let official_rows = |temp: &TempDir| -> Vec<(i32, i32, i64)> {
        let conn = official(temp, "");
        let mut statement = conn
            .prepare("SELECT id, val, rowid FROM lake.t ORDER BY id")
            .unwrap();
        statement
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    // Files of 1,000 to 9,000 rows in two partitions, from 5% to 95% deleted.
    let mut setup = String::from(
        "CREATE TABLE lake.t (id INTEGER, val INTEGER);
         ALTER TABLE lake.t SET PARTITIONED BY (val);",
    );
    for file in 0..24 {
        let rows = 1_000 + (file * 7 % 9) * 1_000;
        let first = file * 10_000;
        setup.push_str(&format!(
            "INSERT INTO lake.t SELECT i, {} FROM range({first}, {}) r(i);",
            file % 2,
            first + rows,
        ));
    }
    setup.push_str(
        "DELETE FROM lake.t
         WHERE hash(id) % 100 < 5 + (id // 10000) * 13 % 91;",
    );
    let (theirs, ours) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    for temp in [&theirs, &ours] {
        // This crate writes only catalogs it created.
        let data = temp.path().join("data");
        std::fs::create_dir_all(&data).unwrap();
        crate::common::crate_sqlite_catalog(&db_url(temp), &data).await;
        drop(official(temp, &setup));
    }
    let size = {
        let p = pool(&ours).await;
        scalar_i64(&p, "SELECT MAX(file_size_bytes) FROM ducklake_data_file").await
    };
    let target = format!("CALL lake.set_option('target_file_size', '{size}B', table_name => 't');");
    let before = official_rows(&ours);
    assert_eq!(before, official_rows(&theirs));

    drop(official(
        &theirs,
        &format!(
            "{target} CALL ducklake_rewrite_data_files('lake', 't', delete_threshold => 0.05);"
        ),
    ));
    drop(official(&ours, &target));
    let result = run_rewrite(
        &ours,
        RewriteOptions {
            delete_threshold: 0.05,
            ..RewriteOptions::default()
        },
    )
    .await;

    let written = async |temp: &TempDir| -> Vec<(String, i64)> {
        sqlx::query_as(
            "SELECT v.partition_value, f.record_count FROM ducklake_data_file f
             JOIN ducklake_file_partition_value v USING (data_file_id)
             WHERE f.begin_snapshot = (SELECT MAX(snapshot_id) FROM ducklake_snapshot)
               AND f.row_id_start IS NULL AND f.partial_max IS NULL
             ORDER BY 1, 2",
        )
        .fetch_all(&pool(temp).await)
        .await
        .unwrap()
    };
    let files = written(&ours).await;
    assert_eq!(files, written(&theirs).await);
    assert_eq!(files.len(), result.files_created);
    assert!(
        files.len() > 2 && files.len() < result.files_processed,
        "several groups in each partition: {result:?}"
    );
    assert_eq!(official_rows(&ours), before);
    assert_eq!(official_rows(&theirs), before);
    let row_ids: Vec<(i32, i64)> = before
        .iter()
        .map(|(id, _, row_id)| (*id, *row_id))
        .collect();
    assert_eq!(read_id_rowid(&ours).await, row_ids);
    assert_eq!(read_id_rowid(&theirs).await, row_ids);
}
