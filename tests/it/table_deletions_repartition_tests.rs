#![cfg(feature = "metadata-duckdb")]
//! Regression tests for issue #178: `ducklake_table_deletions` must return the
//! correct deleted rows regardless of how DataFusion parallelizes the scans.
//!
//! Pre-fix, `DeletedRowsExec` inherited its data scan's partitioning and
//! matched deleted positions by stream arrival order. On a multicore machine
//! the physical optimizer inserts round-robin repartitions above the internal
//! scans (no special settings needed), sending the delete-position set to one
//! partition and the matching data batches to others — deletions were silently
//! missed, and positions matched in the wrong partition emitted the wrong
//! row's content. Tests 1-4 FAIL on the pre-fix code. Test 5 checks that a
//! few deleted rows are read without reading the whole file.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

use arrow::array::{Int32Array, Int64Array, StringArray};
use async_trait::async_trait;
use bytes::Bytes;
use datafusion::config::ConfigOptions;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::prelude::*;
use datafusion_ducklake::{DuckdbMetadataProvider, register_ducklake_functions};
use futures::stream::BoxStream;
use object_store::local::LocalFileSystem;
use object_store::path::Path as ObjectPath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use tempfile::TempDir;

/// Rows-per-file large enough to span many record batches and several Parquet
/// row groups (DuckDB's default row-group size is 122_880).
const BIG: i64 = 600_000;

fn box_err<E: std::error::Error + Send + Sync + 'static>(e: E) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}

/// Build a catalog: one 600k-row insert (row_id_start = 0, so rowid == id),
/// then delete `targets`.
fn build_catalog(path: &Path, targets: &[i64]) -> DataFusionResult<()> {
    let conn = duckdb::Connection::open_in_memory().map_err(box_err)?;
    crate::common::ensure_ducklake_installed();
    conn.execute("LOAD ducklake;", []).map_err(box_err)?;
    crate::common::attach_catalog_without_inlining(&conn, path, "c").map_err(box_err)?;
    conn.execute("CREATE TABLE c.t(id INTEGER);", [])
        .map_err(box_err)?;
    conn.execute(
        &format!("INSERT INTO c.t SELECT i FROM range(0, {BIG}) t(i);"),
        [],
    )
    .map_err(box_err)?;
    let list = targets
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    conn.execute(&format!("DELETE FROM c.t WHERE id IN ({list});"), [])
        .map_err(box_err)?;
    Ok(())
}

/// Query the deletions feed over the full history and return the sorted
/// `(id, rowid, change_type)` rows.
async fn deletions(ctx: &SessionContext, path: &Path) -> DataFusionResult<Vec<(i64, i64, String)>> {
    let provider =
        Arc::new(DuckdbMetadataProvider::new(path.to_str().expect("utf8 path")).map_err(box_err)?);
    register_ducklake_functions(ctx, provider);
    let batches = ctx
        .sql("SELECT id, rowid, change_type FROM ducklake_table_deletions('main.t', 0, 3)")
        .await?
        .collect()
        .await?;
    let mut rows = Vec::new();
    for b in &batches {
        let id = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        let rid = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        let ct = b.column(2).as_any().downcast_ref::<StringArray>().unwrap();
        for r in 0..b.num_rows() {
            rows.push((id.value(r) as i64, rid.value(r), ct.value(r).to_string()));
        }
    }
    rows.sort();
    Ok(rows)
}

fn expected(targets: &[i64]) -> Vec<(i64, i64, String)> {
    let sorted: BTreeSet<i64> = targets.iter().copied().collect();
    sorted
        .into_iter()
        .map(|t| (t, t, "delete".to_string()))
        .collect()
}

/// The configuration from issue #178: aggressively split single files into
/// multiple byte-range scan partitions.
fn split_ctx() -> SessionContext {
    let mut cfg = ConfigOptions::new();
    cfg.execution.target_partitions = 8;
    cfg.optimizer.repartition_file_scans = true;
    cfg.optimizer.repartition_file_min_size = 1;
    SessionContext::new_with_config(SessionConfig::from(cfg))
}

// ---------------------------------------------------------------------------
// 1. DEFAULT context (FAILS pre-fix): the physical optimizer's round-robin
//    repartitioning alone desynchronized positions from rows.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn deletions_correct_under_default_context() -> DataFusionResult<()> {
    let temp = TempDir::new().map_err(box_err)?;
    let path = temp.path().join("default.ducklake");
    let targets = [300_005i64];
    build_catalog(&path, &targets)?;

    let ctx = SessionContext::new();
    assert_eq!(deletions(&ctx, &path).await?, expected(&targets));
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Aggressive byte-range splitting, the issue's original repro (FAILS pre-fix)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn deletions_correct_under_file_scan_splitting() -> DataFusionResult<()> {
    let temp = TempDir::new().map_err(box_err)?;
    let path = temp.path().join("split.ducklake");
    let targets = [300_005i64];
    build_catalog(&path, &targets)?;

    assert_eq!(deletions(&split_ctx(), &path).await?, expected(&targets));
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Deletes scattered across the whole file — first row, batch boundaries,
//    row-group interiors, last row — with both contexts. Also guards against
//    emitting the WRONG row's content for a matched position.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn scattered_deletions_correct_under_both_contexts() -> DataFusionResult<()> {
    let temp = TempDir::new().map_err(box_err)?;
    let path = temp.path().join("scattered.ducklake");
    let targets = [0i64, 8_191, 8_192, 122_880, 245_765, 599_999];
    build_catalog(&path, &targets)?;

    assert_eq!(
        deletions(&SessionContext::new(), &path).await?,
        expected(&targets)
    );
    assert_eq!(deletions(&split_ctx(), &path).await?, expected(&targets));
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. rowid projected away (no rowid synthesis) still matches by true position.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn deletions_without_rowid_projection() -> DataFusionResult<()> {
    let temp = TempDir::new().map_err(box_err)?;
    let path = temp.path().join("norowid.ducklake");
    build_catalog(&path, &[300_005])?;

    let ctx = SessionContext::new();
    let provider =
        Arc::new(DuckdbMetadataProvider::new(path.to_str().expect("utf8 path")).map_err(box_err)?);
    register_ducklake_functions(&ctx, provider);
    let batches = ctx
        .sql("SELECT id FROM ducklake_table_deletions('main.t', 0, 3)")
        .await?
        .collect()
        .await?;
    let mut ids = Vec::new();
    for b in &batches {
        let id = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        for r in 0..b.num_rows() {
            ids.push(id.value(r));
        }
    }
    assert_eq!(ids, vec![300_005]);
    Ok(())
}

// ---------------------------------------------------------------------------
// 5. A few deleted rows read only the row groups that hold them; many deleted
//    rows read the whole file.
// ---------------------------------------------------------------------------

/// Counts the bytes fetched from each object.
#[derive(Debug, Default)]
struct ByteCountingStore {
    inner: LocalFileSystem,
    fetched: Mutex<BTreeMap<ObjectPath, u64>>,
}

impl ByteCountingStore {
    fn count(&self, location: &ObjectPath, bytes: u64) {
        *self
            .fetched
            .lock()
            .unwrap()
            .entry(location.clone())
            .or_default() += bytes;
    }

    /// `(bytes fetched, file size)` of the one data file read (delete files
    /// excluded).
    fn data_file_read(&self) -> (u64, u64) {
        let fetched = self.fetched.lock().unwrap();
        let data: Vec<_> = fetched
            .iter()
            .filter(|(path, _)| !path.as_ref().ends_with("-delete.parquet"))
            .collect();
        assert_eq!(data.len(), 1, "one data file read, got {data:?}");
        let (path, &bytes) = data[0];
        let size = std::fs::metadata(format!("/{path}")).unwrap().len();
        (bytes, size)
    }
}

impl std::fmt::Display for ByteCountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ByteCountingStore({})", self.inner)
    }
}

#[async_trait]
impl ObjectStore for ByteCountingStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let head = options.head;
        let result = self.inner.get_opts(location, options).await?;
        if !head {
            self.count(location, result.range.end - result.range.start);
        }
        Ok(result)
    }

    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.count(location, ranges.iter().map(|r| r.end - r.start).sum());
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<ObjectPath>>,
    ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// One 600k-row file of `(id, payload)`, the payload an md5 so it does not
/// compress, then `DELETE … WHERE {predicate}`. Returns the number deleted.
fn build_payload_catalog(path: &Path, predicate: &str) -> DataFusionResult<i64> {
    let conn = duckdb::Connection::open_in_memory().map_err(box_err)?;
    crate::common::ensure_ducklake_installed();
    conn.execute("LOAD ducklake;", []).map_err(box_err)?;
    crate::common::attach_catalog_without_inlining(&conn, path, "c").map_err(box_err)?;
    conn.execute("CREATE TABLE c.t(id INTEGER, payload VARCHAR);", [])
        .map_err(box_err)?;
    conn.execute(
        &format!("INSERT INTO c.t SELECT i, md5(i::VARCHAR) FROM range(0, {BIG}) t(i);"),
        [],
    )
    .map_err(box_err)?;
    conn.execute(&format!("DELETE FROM c.t WHERE {predicate};"), [])
        .map_err(box_err)
        .map(|deleted| deleted as i64)
}

/// The deletions feed of the catalog at `path`, read through a store that
/// counts bytes: the number of deleted rows, and the store.
async fn counted_deletions(path: &Path) -> DataFusionResult<(usize, Arc<ByteCountingStore>)> {
    let store = Arc::new(ByteCountingStore::default());
    let ctx = SessionContext::new();
    ctx.runtime_env().register_object_store(
        &url::Url::parse("file://").map_err(box_err)?,
        Arc::clone(&store) as Arc<dyn ObjectStore>,
    );
    let provider =
        Arc::new(DuckdbMetadataProvider::new(path.to_str().expect("utf8 path")).map_err(box_err)?);
    register_ducklake_functions(&ctx, provider);
    let batches = ctx
        .sql("SELECT id, payload FROM ducklake_table_deletions('main.t', 0, 3)")
        .await?
        .collect()
        .await?;
    let rows = batches.iter().map(|b| b.num_rows()).sum();
    Ok((rows, store))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn few_deletions_read_only_their_row_groups() -> DataFusionResult<()> {
    let temp = TempDir::new().map_err(box_err)?;

    // One deleted row, in the third of five row groups.
    let sparse = temp.path().join("sparse.ducklake");
    assert_eq!(build_payload_catalog(&sparse, "id = 300005")?, 1);
    let (rows, store) = counted_deletions(&sparse).await?;
    assert_eq!(rows, 1);
    let (fetched, size) = store.data_file_read();
    assert!(
        fetched * 2 < size,
        "one deleted row fetched {fetched} of the data file's {size} bytes"
    );

    // A quarter of the rows deleted, above the 1-in-8 cutoff: the whole file.
    let dense = temp.path().join("dense.ducklake");
    assert_eq!(build_payload_catalog(&dense, "id % 4 = 0")?, BIG / 4);
    let (rows, store) = counted_deletions(&dense).await?;
    assert_eq!(rows as i64, BIG / 4);
    let (fetched, size) = store.data_file_read();
    assert!(
        fetched * 4 > size * 3,
        "a quarter deleted fetched only {fetched} of the data file's {size} bytes"
    );
    Ok(())
}
