//! Explicit, triggered DuckLake compaction for a single table.
//!
//! Two maintenance operations, each invoked programmatically (never
//! automatically on write) and returning a [`CompactionResult`] with metrics:
//!
//! 1. [`DuckLakeTable::merge_adjacent_files`] coalesces small data files of one
//!    table, of the same schema version, into fewer larger ones. Each row keeps
//!    its rowid: when the sources' rowid ranges are adjacent the rows are
//!    written in rowid order under the first source's `row_id_start`, otherwise
//!    each rowid is embedded as a column. A merged file spanning several origin
//!    snapshots is a DuckLake **partial data file**: it embeds a per-row
//!    `_ducklake_internal_snapshot_id` and records `partial_max`, so time
//!    travel and change feeds still attribute each row to its origin. A partial
//!    file can itself be merged again, keeping each row's origin.
//! 2. [`DuckLakeTable::rewrite_data_files`] rewrites the data files whose
//!    deleted fraction (inlined deletions included) reaches a threshold
//!    (DuckDB's default is 0.95): it packs their live rows into new files of up
//!    to a target size, preserving rowids, and retires both the old data files
//!    and their delete files.
//!
//! Both commit in one snapshot via `MetadataWriter::commit_compaction`: outputs
//! are registered, sources (and a rewrite's delete files) are retired and
//! scheduled for deletion, and `changes_made` records
//! `merge_adjacent:<table_id>` or `rewrite_delete:<table_id>`, as official's
//! compaction does. Compaction changes layout, not rows, so it does not
//! conflict with a concurrent append; it aborts only if a source file was
//! retired or its live rows changed since it was read (the `base_snapshot`
//! check), so a deleted row is never resurrected.
//!
//! Retired files are only scheduled for deletion, so time travel to a
//! pre-compaction snapshot still reads them until
//! [`cleanup_old_files_sqlite`](crate::maintenance::cleanup_old_files_sqlite)
//! reclaims them.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};

use arrow::array::{Array, ArrayRef, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::catalog::Session;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::{EquivalenceProperties, LexOrdering};
use datafusion::physical_plan::execution_plan::reset_plan_states;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    sorts::sort::SortExec,
};
use futures::{StreamExt, TryStreamExt};

use crate::column_rename::ColumnRenameExec;
use crate::metadata_provider::DuckLakeTableFile;
use crate::metadata_writer::{
    CompactionOutputFile, CompactionSourceFile, RowIdStart, SourceRetirement,
};
use crate::partition::PartitionSpec;
use crate::row_id::EMBEDDED_SNAPSHOT_ID_COLUMN_NAME;
use crate::sort::SortSpec;
use crate::table::{
    DuckLakeTable, MergeSourceFacts, RewriteDeletes, RewrittenBatch, UpdateSourceScan,
    rewrite_output_schema, rewrite_scanned_batch,
};
use crate::table_writer::DuckLakeTableWriter;
use crate::{DuckLakeError, Result};

/// Options for [`DuckLakeTable::merge_adjacent_files`].
#[derive(Debug, Clone)]
pub struct MergeOptions {
    /// Bin-pack adjacent small files (in `(schema_version, data_file_id)` order)
    /// until a bin reaches this many bytes, then emit it as one merged file.
    /// Files already at or above this size are left alone.
    pub target_file_size: u64,
    /// Cap on the number of source files considered in one call, to bound the
    /// memory and I/O of a single merge (candidates are taken in
    /// `(schema_version, data_file_id)` order).
    pub max_merged_files: usize,
    /// Skip files smaller than this many bytes. `0` makes every below-target file
    /// a candidate.
    pub min_file_size: u64,
    /// How many source partitions a merge reads ahead of the one it is
    /// writing, whether its files are rowid-adjacent or not. A merge emits
    /// its partitions one after another, in source order; reading the next
    /// ones meanwhile overlaps their object-store requests with the writer's
    /// encoding. Each partition read ahead holds at most two decoded batches,
    /// charged to the memory pool; once the pool refuses one the merge reads
    /// sequentially. `0` reads strictly one partition at a time. So a merge
    /// has at most this many partitions and one open at once, however many
    /// files it merges.
    ///
    /// Each source's first read waits for the window, so on a store whose
    /// requests are slow a larger window saves time: merging 1,000 small
    /// files with 30 ms added to each read took about 17% longer than
    /// opening every source at once with the default 2, about 5-7% longer
    /// with 8, and about 50% longer with `0`; on local storage the window cost
    /// nothing measurable. The extra time is about one read's latency for
    /// every `read_ahead_partitions + 1` sources. Each partition read ahead
    /// holds up to two decoded batches and its reader's row group, so memory
    /// grows with the window: merging files of 4 KiB rows in 16 MiB row
    /// groups held about 130 MiB at 2 and 245 MiB at 8.
    ///
    /// A delete rewrite reads its files the same way, always 2 ahead.
    pub read_ahead_partitions: usize,
    /// Where a merge of a sorted table sorts: `None` sorts in the session's
    /// pool, as any DataFusion sort does. See [`SortOptions`].
    pub sort: Option<SortOptions>,
}

/// Memory a compaction's sort of a sorted table runs in, apart from the
/// session's pool, for [`MergeOptions::sort`] and [`RewriteOptions::sort`].
///
/// DataFusion's sort spills only when its pool refuses it more, so in the
/// session's pool it holds as much as that pool gives before it spills,
/// which with nothing else spilling is the whole pool. With these options
/// the sources and their read-ahead still read in the session's pool, and
/// only the sort reserves from `pool`, a pool the caller sizes for it (such
/// as a capped view of the session's pool): it spills once `pool` refuses
/// it.
///
/// The sort sorts in place, sets aside at most a quarter of `pool`'s limit
/// for its merge, and cuts each batch it reads into batches of at most
/// `batch_bytes` of rows, by the batch's average row width (a single wider
/// row is a batch of its own), sizing the batches it builds the same way
/// from its first rows. When every sort key is a column, view columns are
/// sorted in their offset layout and come back as views. The rows written
/// are those of a sort in the session's pool, in the same order.
#[derive(Debug, Clone)]
pub struct SortOptions {
    /// The pool the sort reserves from.
    pub pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
    /// The most bytes of rows one batch the sort buffers or spills holds.
    /// `0` is refused.
    pub batch_bytes: usize,
}

/// Default [`MergeOptions::read_ahead_partitions`], and what a delete
/// rewrite, which has no options, always reads ahead.
const DEFAULT_READ_AHEAD_PARTITIONS: usize = 2;

impl Default for MergeOptions {
    fn default() -> Self {
        Self {
            // 512 MiB, matching official DuckLake's target_file_size default and
            // the write-path rollover default (DEFAULT_TARGET_FILE_SIZE), so merge
            // and insert target the same file size.
            target_file_size: crate::table_writer::DEFAULT_TARGET_FILE_SIZE as u64,
            max_merged_files: 1024,
            min_file_size: 0,
            read_ahead_partitions: DEFAULT_READ_AHEAD_PARTITIONS,
            sort: None,
        }
    }
}

/// Options for [`DuckLakeTable::rewrite_data_files`].
#[derive(Debug, Clone)]
pub struct RewriteOptions {
    /// Rewrite a data file only when the fraction of its rows masked by its live
    /// delete file is not below this value. DuckDB's default is `0.95`. Must be
    /// in `[0.0, 1.0]`; NaN is refused, as official refuses it.
    pub delete_threshold: f64,
    /// When set, rewrite only these currently-live data files, regardless of
    /// their delete fraction. This supports explicit physical maintenance such
    /// as re-applying a table sort order without changing logical rows.
    pub data_file_ids: Option<Vec<i64>>,
    /// Where a rewrite of a sorted table sorts: `None` sorts in the session's
    /// pool. See [`SortOptions`].
    pub sort: Option<SortOptions>,
    /// Pack the live rows of the rewritten files into files of about this many
    /// bytes, as official does; `None` is the table's `target_file_size`
    /// option, or 512 MiB where it sets none. Only files of one schema version
    /// and one partition are packed together, each counted at its size times
    /// its live fraction. `Some(0)` writes one file per rewritten file.
    pub target_file_size: Option<u64>,
}

impl Default for RewriteOptions {
    fn default() -> Self {
        Self {
            delete_threshold: 0.95,
            data_file_ids: None,
            sort: None,
            target_file_size: None,
        }
    }
}

/// Metrics returned by a compaction operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionResult {
    /// Number of source data files retired (merged or rewritten).
    pub files_processed: usize,
    /// Number of new (merged / rewritten) files written and registered.
    pub files_created: usize,
    /// Total rows written into the new files.
    pub rows_written: i64,
    /// The snapshot of the flush of the table's inlined data the operation
    /// ran first under an opt-in
    /// [`InlinedFlushPolicy`](crate::table_writer::InlinedFlushPolicy), or
    /// `None` when it flushed nothing (always, under the default policy).
    pub inlined_flush_snapshot: Option<i64>,
}

impl CompactionResult {
    /// A no-op result: nothing matched the operation's criteria.
    fn empty() -> Self {
        Self {
            files_processed: 0,
            files_created: 0,
            rows_written: 0,
            inlined_flush_snapshot: None,
        }
    }

    /// Whether the operation committed anything: retired a source file, or,
    /// under an opt-in
    /// [`InlinedFlushPolicy`](crate::table_writer::InlinedFlushPolicy),
    /// flushed the table's inlined data first. A `false` result committed no
    /// snapshot.
    pub fn did_work(&self) -> bool {
        self.files_processed > 0 || self.inlined_flush_snapshot.is_some()
    }
}

/// The Arrow field for the `_ducklake_internal_snapshot_id` column a merged
/// partial file embeds. Field-id metadata is deliberately absent: only
/// the column order matters here, and `write_compacted_file_stream` re-imposes
/// the field-id-tagged parquet schema.
fn snapshot_column_field() -> Field {
    Field::new(EMBEDDED_SNAPSHOT_ID_COLUMN_NAME, DataType::Int64, true)
}

/// Where one merge source's per-row origin snapshots come from.
///
/// Decided from the PHYSICAL presence of the embedded column in the source's
/// parquet footer, mirroring `DuckLakeMultiFileReader::GetVirtualColumnExpression`'s
/// rule for `COLUMN_IDENTIFIER_SNAPSHOT_ID` (`ducklake_multi_file_reader.cpp`):
/// a source carrying the column keeps its OWN per-row origins, and any other
/// source contributes its single catalog `begin_snapshot` as a constant.
#[derive(Debug, Clone, Copy)]
enum OriginSource {
    /// Every row of this source originates in one snapshot.
    Constant(i64),
    /// This source physically carries `_ducklake_internal_snapshot_id`: its
    /// rows' origins are read from that column, row by row.
    Embedded,
}

/// Resolve one rewritten batch's per-row origin snapshots into the column a
/// merged partial file embeds.
///
/// For [`OriginSource::Embedded`] the origins come from the source's own
/// embedded column, already filtered alongside its rows by
/// [`rewrite_scanned_batch`]; for [`OriginSource::Constant`] every row of the
/// source shares one origin.
fn resolve_origin_column(
    origin: OriginSource,
    carried: Option<&ArrayRef>,
    rows: usize,
    source_path: &str,
) -> DataFusionResult<ArrayRef> {
    if let OriginSource::Constant(origin) = origin {
        return Ok(Arc::new(Int64Array::from(vec![origin; rows])));
    }
    let carried = carried.ok_or_else(|| {
        DataFusionError::Internal(format!(
            "merge source \"{source_path}\" was planned with per-row origins but its scan did \
             not project the embedded snapshot-id column"
        ))
    })?;
    let origins = carried
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| {
            DataFusionError::Internal(format!(
                "embedded snapshot-id column of \"{source_path}\" is not Int64"
            ))
        })?;
    // A NULL origin leaves the row's visibility undefined — the time-travel and
    // change-feed comparisons on it disagree, so the same row can appear in one
    // and not the other. Refuse rather than write it: this same commit removes
    // the sources, so there would be nothing left to recover the origin from.
    if origins.null_count() > 0 {
        return Err(DataFusionError::Execution(format!(
            "merge source \"{source_path}\" has NULL values in its embedded \
             `_ducklake_internal_snapshot_id` column; refusing to merge rows whose origin \
             snapshot is unknown"
        )));
    }
    Ok(Arc::clone(carried))
}

/// One source file of a compaction, as a leaf of the compaction plan.
///
/// Wraps that file's positional read plan and rewrites each batch it produces
/// into `[physical columns (catalog types)..., rowid]` — the same per-row
/// transformation an `UPDATE` applies, via the shared [`rewrite_scanned_batch`]
/// — appending the `_ducklake_internal_snapshot_id` column when `origin` is set
/// (a merge whose output is a partial file), resolved per row or as a per-file
/// constant according to [`OriginSource`].
///
/// Carrying provenance as columns OF THE SCAN is what lets a whole bin be read
/// by one execution rather than one file at a time: nothing downstream needs to
/// know which source a batch came from. Official DuckLake compaction has the
/// same shape — a single scan over the compaction set that projects the row-id
/// and snapshot-id virtual columns
/// (`InsertVirtualColumns::WRITE_ROW_ID_AND_SNAPSHOT_ID` in
/// `ducklake_compaction_functions.cpp`).
#[derive(Debug)]
struct CompactionSourceExec {
    /// The source file's positional read plan and its lineage metadata. Shared
    /// rather than cloned: every scan partition reads the same metadata, and it
    /// carries the file's already-deleted position set.
    scan: Arc<UpdateSourceScan>,
    /// The table's physical (data) columns in catalog types.
    physical_schema: SchemaRef,
    /// `[physical columns..., rowid]` — what [`rewrite_scanned_batch`] emits.
    rewrite_schema: SchemaRef,
    /// This exec's output schema: [`Self::rewrite_schema`] plus the embedded
    /// snapshot-id column when [`Self::origin`] is set.
    schema: SchemaRef,
    /// Where this file's rows' origin snapshots come from, for a partial merge
    /// output; `None` leaves the batch at `[physical columns..., rowid]`.
    origin: Option<OriginSource>,
    /// The greatest origin this exec has actually emitted, shared across every
    /// leaf of one bin so the bin can record what it wrote.
    ///
    /// The catalog cannot answer this. A source may physically embed origins
    /// above the `partial_max` its catalog row claims — providers substitute
    /// NULL on catalogs predating the column, the MySQL provider hardcodes it,
    /// and the migration that added it NULL-filled every existing row. Deriving
    /// the output's bound from those rows would record a maximum below one the
    /// merge physically wrote, and `needs_snapshot_filter` only filters below
    /// `partial_max` — so rows would be served at snapshots before they
    /// existed, with the sources retired in the same commit.
    observed_max_origin: Arc<AtomicI64>,
    /// The file's deletes, for a rewrite: read when a partition starts and
    /// masked here, so a plan over many files holds only those of the files
    /// being read. `None` when the file has none, as a merge source.
    deletes: Option<Arc<RewriteDeletes>>,
    properties: Arc<PlanProperties>,
}

impl CompactionSourceExec {
    /// Mask the source's rows with `deletes`.
    fn with_deletes(mut self, deletes: Option<Arc<RewriteDeletes>>) -> Self {
        self.deletes = deletes;
        self
    }

    fn new(
        scan: Arc<UpdateSourceScan>,
        physical_schema: SchemaRef,
        origin: Option<OriginSource>,
        observed_max_origin: Arc<AtomicI64>,
    ) -> Self {
        let rewrite_schema = rewrite_output_schema(&physical_schema);
        let schema = if origin.is_some() {
            let mut fields: Vec<Arc<Field>> = rewrite_schema.fields().iter().cloned().collect();
            fields.push(Arc::new(snapshot_column_field()));
            Arc::new(Schema::new(fields))
        } else {
            Arc::clone(&rewrite_schema)
        };
        // Row-for-row: same partitioning as the file's scan, and no reordering.
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            scan.scan.output_partitioning().clone(),
            scan.scan.pipeline_behavior(),
            scan.scan.boundedness(),
        ));
        Self {
            scan,
            physical_schema,
            rewrite_schema,
            schema,
            origin,
            observed_max_origin,
            deletes: None,
            properties,
        }
    }
}

impl DisplayAs for CompactionSourceExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "CompactionSourceExec: file={}, origin={}",
            self.scan.source_path,
            match self.origin {
                None => "none".to_string(),
                Some(OriginSource::Constant(origin)) => origin.to_string(),
                Some(OriginSource::Embedded) => "embedded".to_string(),
            }
        )
    }
}

impl ExecutionPlan for CompactionSourceExec {
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn name(&self) -> &str {
        "CompactionSourceExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.scan.scan]
    }

    /// Order-preserving: every row in, one row out, in order.
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let [child] = <[Arc<dyn ExecutionPlan>; 1]>::try_from(children).map_err(|_| {
            DataFusionError::Internal("CompactionSourceExec expects exactly one child".into())
        })?;
        let mut scan = UpdateSourceScan::clone(&self.scan);
        scan.scan = child;
        Ok(Arc::new(
            CompactionSourceExec::new(
                Arc::new(scan),
                Arc::clone(&self.physical_schema),
                self.origin,
                Arc::clone(&self.observed_max_origin),
            )
            .with_deletes(self.deletes.clone()),
        ))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let input = self.scan.scan.execute(partition, Arc::clone(&context))?;
        let input = match &self.deletes {
            None => input,
            Some(deletes) => live_rows(input, Arc::clone(deletes), self.scan.pos_index, context),
        };
        let scan = Arc::clone(&self.scan);
        let physical_schema = Arc::clone(&self.physical_schema);
        let rewrite_schema = Arc::clone(&self.rewrite_schema);
        let schema = Arc::clone(&self.schema);
        let origin = self.origin;
        let observed_max_origin = Arc::clone(&self.observed_max_origin);
        let stream = input
            .map(move |batch| -> DataFusionResult<Option<RecordBatch>> {
                let batch = batch?;
                // Compaction keeps every live row exactly as it is: no predicate
                // to select with, no assignments to apply.
                let Some(RewrittenBatch {
                    batch,
                    origin_snapshots,
                    ..
                }) = rewrite_scanned_batch(
                    &physical_schema,
                    &rewrite_schema,
                    &scan,
                    &batch,
                    None,
                    &[],
                )?
                else {
                    // An empty batch contributes nothing; drop it rather than
                    // pass it on, so the parquet writer only ever sees rows.
                    return Ok(None);
                };
                let mut columns: Vec<ArrayRef> = batch.columns().to_vec();
                if let Some(origin) = origin {
                    let origins = resolve_origin_column(
                        origin,
                        origin_snapshots.as_ref(),
                        batch.num_rows(),
                        &scan.source_path,
                    )?;
                    // What the output records has to be what it wrote, not
                    // what the catalog said the sources held.
                    let typed = origins
                        .as_any()
                        .downcast_ref::<arrow::array::Int64Array>()
                        .ok_or_else(|| {
                            // Understating the bound is the defect this
                            // whole path exists to prevent, so a type the
                            // max cannot be taken from is an error rather
                            // than a skipped update.
                            DataFusionError::Internal(format!(
                                "compaction origin column for \"{}\" is {:?}, not Int64",
                                scan.source_path,
                                origins.data_type()
                            ))
                        })?;
                    if let Some(batch_max) = arrow::compute::max(typed) {
                        observed_max_origin.fetch_max(batch_max, Ordering::Relaxed);
                    }
                    columns.push(origins);
                }
                Ok(Some(RecordBatch::try_new(Arc::clone(&schema), columns)?))
            })
            .try_filter_map(|batch| std::future::ready(Ok(batch)));
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream,
        )))
    }
}

/// The rows of `input`, a scan of one data file, that `deletes` leaves live.
/// The deletes are read at the first poll and held until the stream ends.
fn live_rows(
    input: SendableRecordBatchStream,
    deletes: Arc<RewriteDeletes>,
    pos_index: usize,
    context: Arc<TaskContext>,
) -> SendableRecordBatchStream {
    let schema = input.schema();
    let rows = futures::stream::once(async move {
        let deleted = deletes.positions(&context).await?;
        Ok::<_, DataFusionError>(input.map(move |batch| deleted.live_rows(batch?, pos_index)))
    })
    .try_flatten();
    Box::pin(RecordBatchStreamAdapter::new(schema, rows))
}

/// Pull from `stream` until the first batch that carries rows, then hand back
/// the stream with that batch put in front of it. `None` means the whole stream
/// was empty, so the compaction has nothing to write and must create no file.
///
/// Replaces the old "collect the whole output, then check the batches are not
/// all empty" guard: one batch is enough to decide.
async fn first_nonempty(
    mut stream: SendableRecordBatchStream,
) -> Result<Option<SendableRecordBatchStream>> {
    let schema = stream.schema();
    while let Some(batch) = stream.next().await {
        let batch = batch?;
        if batch.num_rows() == 0 {
            continue;
        }
        let head = futures::stream::once(std::future::ready(Ok(batch)));
        return Ok(Some(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            head.chain(stream),
        ))));
    }
    Ok(None)
}

/// [`first_nonempty`] of `sorted`, a compaction output sorted by the table's
/// sort order, or — when it fails before emitting a row — of `unsorted`, the
/// same rows in the order an unsorted compaction writes them.
///
/// A sort is blocking: it evaluates every key over every row before it emits
/// one, so a key that fails to evaluate (a division by zero, a failing cast)
/// fails it here. The order is a layout preference, so such a key writes the
/// rows unsorted rather than fail the compaction, as an insert keeps their
/// arrival order. `unsorted` re-executes the sources from a fresh plan state
/// (`reset_plan_states`).
///
/// Only a key's failure falls back, told apart by its tag
/// ([`crate::sort::tag_key_failures`] on `sorted`'s ordering). Any other error
/// (a source that cannot be read, a sort that runs out of memory or of spill
/// disk) fails the compaction: written unsorted, the file would keep that
/// order for good, with nothing to say why.
async fn first_nonempty_sorted(
    sorted: Result<SendableRecordBatchStream>,
    unsorted: impl FnOnce() -> Result<SendableRecordBatchStream>,
) -> Result<Option<SendableRecordBatchStream>> {
    let failed = match sorted {
        Ok(sorted) => match first_nonempty(sorted).await {
            Ok(first) => return Ok(first),
            Err(error) => error,
        },
        Err(error) => error,
    };
    if !crate::sort::is_sort_key_failure(&failed) {
        return Err(failed);
    }
    first_nonempty(unsorted()?).await
}

/// A file's partition identity, normalized for grouping and comparison: the spec
/// generation it was written under (`None` for an unpartitioned file) and its
/// per-key values ordered by `partition_key_index`.
///
/// Two files may be merged only when this matches exactly. Ordering by it also
/// clusters same-partition files together, so bin-packing needs no extra pass.
fn partition_key(file: &DuckLakeTableFile) -> (Option<i64>, Vec<Option<String>>) {
    let mut values = file.partition_values.clone();
    values.sort_by_key(|(index, _)| *index);
    (
        file.partition_id,
        values.into_iter().map(|(_, value)| value).collect(),
    )
}

/// Group the files of a rewrite into the files it writes, as official does for
/// one (`GenerateCompactions`, `ducklake_compaction_functions.cpp`): files of
/// one schema version and one partition, in the order of `begin_snapshot`,
/// `row_id_start` (`NULL` last) and `data_file_id`, each counted at its size
/// times its live fraction. A group ends before the file that would leave it no
/// closer to `target` than it is.
///
/// `live_fraction` is the share of a file's rows that are not deleted. A file
/// of unknown schema version, and with a `target` of 0 every file, is a group
/// of its own.
fn rewrite_bins(
    mut files: Vec<&DuckLakeTableFile>,
    target: u64,
    live_fraction: impl Fn(&DuckLakeTableFile) -> f64,
) -> Vec<Vec<&DuckLakeTableFile>> {
    files.sort_by_key(|f| {
        (
            f.schema_version,
            partition_key(f),
            f.begin_snapshot,
            f.row_id_start.is_none(),
            f.row_id_start,
            f.data_file_id,
        )
    });
    let mut bins: Vec<Vec<&DuckLakeTableFile>> = Vec::new();
    let mut packed: u64 = 0;
    for file in files {
        let live = (file.file.file_size_bytes.max(0) as f64 * live_fraction(file)) as u64;
        let joins = target > 0
            && file.schema_version.is_some()
            && bins.last().is_some_and(|bin| {
                bin[0].schema_version == file.schema_version
                    && partition_key(bin[0]) == partition_key(file)
            })
            && (packed == 0
                || packed.saturating_add(live).abs_diff(target) < packed.abs_diff(target));
        match bins.last_mut() {
            Some(bin) if joins => {
                bin.push(file);
                packed = packed.saturating_add(live);
            },
            _ => {
                bins.push(vec![file]);
                packed = live;
            },
        }
    }
    bins
}

/// Re-key normalized partition values back to the `(partition_key_index, value)`
/// pairs [`DataFileInfo::with_partition`](crate::metadata_writer::DataFileInfo::with_partition) persists.
fn partition_value_pairs(values: &[Option<String>]) -> Vec<(i32, Option<String>)> {
    values
        .iter()
        .enumerate()
        .map(|(index, value)| (index as i32, value.clone()))
        .collect()
}

/// Resolve a table's live sort specification into the ordering compaction and
/// `UPDATE` apply to their rewritten rows, against `data_schema` — the table's
/// data columns, which are the LEADING columns of a rewrite batch. `None` means
/// "write unsorted".
///
/// The keys are those an insert sorts by ([`crate::sort::sort_exprs`]): a bare
/// column by position (a float one as DuckDB orders it, `nan` last and `-0.0`
/// equal to `0.0`), any other expression evaluated with DataFusion's
/// semantics. No key of the `duckdb` dialect, or one DataFusion cannot plan,
/// is `None`: the order is layout only, so the rows keep the order an unsorted
/// compaction writes them in. A key naming a column the table lacks fails
/// with official's binder error.
///
/// Resolved ONCE per operation, before any source file is read, so a
/// specification official refuses fails the whole compaction rather than
/// depending on which bin happened to contain rows.
pub(crate) fn compaction_ordering(
    data_schema: &Schema,
    sort_spec: Option<&SortSpec>,
) -> Result<Option<LexOrdering>> {
    let Some(sort_spec) = sort_spec else {
        return Ok(None);
    };
    let Some(ordering) = LexOrdering::new(crate::sort::sort_exprs(sort_spec, data_schema)?) else {
        return Ok(None);
    };
    // A key of a type DataFusion's sort cannot order (a map, say) is one
    // DataFusion cannot plan: the rows keep their order, as for any such key,
    // rather than fail every compaction of the table.
    let sortable = ordering
        .iter()
        .map(|key| {
            key.expr
                .data_type(data_schema)
                .map(|data_type| arrow::row::SortField::new_with_options(data_type, key.options))
        })
        .collect::<DataFusionResult<Vec<_>>>()
        .is_ok_and(|fields| arrow::row::RowConverter::supports_fields(&fields));
    Ok(sortable.then_some(ordering))
}

/// Stream already-materialized rewrite output through the same path as a
/// compaction plan. `UPDATE` holds its rewritten rows in memory (it interleaves
/// them with per-file delete authoring), so it enters here rather than at
/// [`sorted_rewrite_output`].
pub(crate) fn sorted_rewrite_batches(
    context: Arc<TaskContext>,
    batches: Vec<RecordBatch>,
    ordering: Option<&LexOrdering>,
) -> Result<SendableRecordBatchStream> {
    let schema = batches
        .first()
        .ok_or_else(|| DuckLakeError::Internal("cannot sort empty compaction input".to_string()))?
        .schema();
    let input = MemorySourceConfig::try_new_exec(&[batches], schema, None)?;
    // One in-memory partition: nothing to read ahead.
    sorted_rewrite_output(context, input, ordering, 0, None)
}

/// Stream compaction output through DataFusion's spilling sort.
///
/// `input` carries `[data columns..., rowid]`, plus the embedded snapshot-id
/// column for a partial merge. `ordering` (from [`compaction_ordering`])
/// resolves against the leading data columns; `None` leaves the input unsorted.
///
/// `input` has one partition per source file (or byte range). They are read
/// one after another, `read_ahead` past the one being emitted
/// ([`source_ordered_output`]), so the readers open at once, and the batches
/// they hold, are bounded by `read_ahead` rather than by the number of
/// sources: a merge of hundreds of files does not decode them all at once.
/// The rows reach the sort, or the output, in source order. Official DuckLake
/// does not preserve an order for these merges (`DONT_PRESERVE_ORDER`), only
/// for rowid-adjacent ones, which write in source order too; either order is
/// safe, since each row carries its rowid (and origin snapshot) as columns,
/// and delete positions are resolved by rescanning the rewritten file.
///
/// With `sort`, the sources read in `context` and only the sort reserves from
/// `sort`'s pool ([`SortOptions`]).
pub(crate) fn sorted_rewrite_output(
    context: Arc<TaskContext>,
    input: Arc<dyn ExecutionPlan>,
    ordering: Option<&LexOrdering>,
    read_ahead: usize,
    sort: Option<&SortOptions>,
) -> Result<SendableRecordBatchStream> {
    let schema = input.schema();
    let input: Arc<dyn ExecutionPlan> = if input.output_partitioning().partition_count() > 1 {
        Arc::new(StreamingTableExec::try_new(
            Arc::clone(&schema),
            vec![Arc::new(InSourceOrder {
                schema: Arc::clone(&schema),
                input,
                read_ahead,
            })],
            None,
            Vec::<LexOrdering>::new(),
            false,
            None,
        )?)
    } else {
        input
    };
    let Some(ordering) = ordering else {
        return Ok(input.execute(0, context)?);
    };
    if let Some(sort) = sort {
        return sorted_in_pool(context, input, ordering, sort);
    }
    let sorted: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(ordering.clone(), input));
    let output = Arc::new(ColumnRenameExec::new(sorted, schema, HashMap::new()));
    Ok(output.execute(0, context)?)
}

/// `input`, one partition, sorted by `ordering` in `sort`'s pool: `input`
/// executes in `context`, so its reads and read-ahead are charged where they
/// would be without `sort`, and the sort runs in a task context of its own
/// on `sort.pool` ([`crate::keyed_mutation::staged::sort_context`]), fed
/// batches of at most `sort.batch_bytes` of rows ([`SortOptions`]).
///
/// The keys are evaluated over each batch as it arrives, in the types they
/// were planned against, and sorted as columns of their own, as a keyed
/// mutation sorts its staged rows: so every column, keys included, can be
/// sorted in the offset layout ([`crate::keyed_mutation::staged::sort_schema`]),
/// whose batches are charged for what they hold. A key that fails to
/// evaluate fails the stream with a [`crate::sort::SortKeyFailure`].
fn sorted_in_pool(
    context: Arc<TaskContext>,
    input: Arc<dyn ExecutionPlan>,
    ordering: &LexOrdering,
    sort: &SortOptions,
) -> Result<SendableRecordBatchStream> {
    use crate::keyed_mutation::staged::{SortInput, relaid, row_bytes, sort_context, sort_schema};
    use crate::sort::SortKeyFailure;
    use datafusion::execution::memory_pool::MemoryLimit;
    use datafusion::physical_expr::PhysicalSortExpr;
    use datafusion::physical_expr::expressions::Column;

    if sort.batch_bytes == 0 {
        return Err(DuckLakeError::InvalidConfig(
            "SortOptions::batch_bytes must be above 0".to_string(),
        ));
    }
    let output = input.schema();
    let width = output.fields().len();
    let tagged = |error: DataFusionError| {
        if crate::sort::is_sort_key_failure(&error) {
            error
        } else {
            DataFusionError::External(Box::new(SortKeyFailure(error)))
        }
    };
    // `output`'s columns, then one column per key.
    let mut fields: Vec<_> = output.fields().iter().cloned().collect();
    let mut keyed = Vec::with_capacity(ordering.len());
    for (index, key) in ordering.iter().enumerate() {
        let data_type = key.expr.data_type(&output).map_err(tagged)?;
        fields.push(Arc::new(Field::new(
            format!("__ducklake_sort_{index}"),
            data_type,
            true,
        )));
        keyed.push(PhysicalSortExpr::new(
            Arc::new(Column::new(
                &format!("__ducklake_sort_{index}"),
                width + index,
            )),
            key.options,
        ));
    }
    let keyed_schema = Arc::new(Schema::new_with_metadata(fields, output.metadata().clone()));
    let schema = sort_schema(&keyed_schema);
    let keyed = LexOrdering::new(keyed)
        .ok_or_else(|| DuckLakeError::Internal("a compaction sort needs a key".to_string()))?;
    let keys: Vec<Arc<dyn PhysicalExpr>> =
        ordering.iter().map(|key| Arc::clone(&key.expr)).collect();
    let rows = input.execute(0, Arc::clone(&context))?;
    let (pool, batch_bytes) = (Arc::clone(&sort.pool), sort.batch_bytes);
    let sorted_schema = Arc::clone(&output);
    let sorted = async move {
        let mut rows: futures::stream::BoxStream<'static, DataFusionResult<RecordBatch>> = {
            let schema = Arc::clone(&schema);
            rows.map(move |batch| {
                let batch = batch?;
                let n = batch.num_rows();
                let mut columns = batch.columns().to_vec();
                for key in &keys {
                    columns.push(
                        key.evaluate(&batch)
                            .and_then(|value| value.into_array(n))
                            .map_err(tagged)?,
                    );
                }
                let keyed = RecordBatch::try_new_with_options(
                    Arc::clone(&keyed_schema),
                    columns,
                    &arrow::record_batch::RecordBatchOptions::new().with_row_count(Some(n)),
                )?;
                relaid(&keyed, &schema)
            })
            .boxed()
        };
        // Sized from the first batch with rows; an error reaches the sort's
        // reader, as any later batch's does.
        let mut leading = Vec::new();
        let first = loop {
            match rows.next().await {
                Some(Ok(batch)) if batch.num_rows() == 0 => leading.push(Ok(batch)),
                other => break other,
            }
        };
        let piece_rows = move |row_bytes: usize, most: usize| {
            (batch_bytes / row_bytes.max(1)).clamp(1, most.max(1))
        };
        let batch_rows = piece_rows(
            first
                .as_ref()
                .and_then(|batch| batch.as_ref().ok())
                .map_or(1, row_bytes),
            context.session_config().batch_size(),
        );
        // Copies, not slices: a slice is charged with the whole of the
        // buffers it shares. Each piece is copied as the sort asks for it.
        let rows = futures::stream::iter(leading.into_iter().chain(first))
            .chain(rows)
            .map(move |batch| {
                let batch = batch?;
                let fit = piece_rows(row_bytes(&batch), usize::MAX);
                let pieces: futures::stream::BoxStream<'static, DataFusionResult<RecordBatch>> =
                    if batch.num_rows() <= fit {
                        futures::stream::once(async move { Ok(batch) }).boxed()
                    } else {
                        let rows = batch.num_rows();
                        futures::stream::iter((0..rows).step_by(fit))
                            .map(move |start| {
                                let end = (start + fit).min(rows);
                                let positions = arrow::array::UInt64Array::from_iter_values(
                                    start as u64..end as u64,
                                );
                                Ok(arrow::compute::take_record_batch(&batch, &positions)?)
                            })
                            .boxed()
                    };
                Ok::<_, DataFusionError>(pieces)
            })
            .try_flatten()
            .boxed();
        let input = Arc::new(StreamingTableExec::try_new(
            Arc::clone(&schema),
            vec![Arc::new(SortInput {
                schema: Arc::clone(&schema),
                rows: std::sync::Mutex::new(Some(rows)),
            })],
            None,
            Vec::<LexOrdering>::new(),
            false,
            None,
        )?);
        let limit = match pool.memory_limit() {
            MemoryLimit::Finite(limit) => limit,
            MemoryLimit::Infinite | MemoryLimit::Unknown => usize::MAX,
        };
        let sort_context =
            sort_context(&context, pool, limit, batch_rows).map_err(DataFusionError::from)?;
        let sorted = SortExec::new(keyed, input).execute(0, sort_context)?;
        let data: Vec<usize> = (0..width).collect();
        Ok::<_, DataFusionError>(sorted.map(move |batch| {
            let batch = batch?.project(&data)?;
            let batch = relaid(&batch, &sorted_schema)?;
            Ok(RecordBatch::try_new_with_options(
                Arc::clone(&sorted_schema),
                batch.columns().to_vec(),
                &arrow::record_batch::RecordBatchOptions::new()
                    .with_row_count(Some(batch.num_rows())),
            )?)
        }))
    };
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        output,
        futures::stream::once(sorted).try_flatten(),
    )))
}

/// The partitions of a plan read in order, `read_ahead` past the one being
/// emitted, as one partition ([`source_ordered_output`]).
#[derive(Debug)]
struct InSourceOrder {
    schema: SchemaRef,
    input: Arc<dyn ExecutionPlan>,
    read_ahead: usize,
}

impl PartitionStream for InSourceOrder {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        match source_ordered_output(ctx, Arc::clone(&self.input), self.read_ahead) {
            Ok(stream) => stream,
            Err(e) => Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                futures::stream::once(async move {
                    Err(datafusion::error::DataFusionError::External(Box::new(e)))
                }),
            )),
        }
    }
}

/// The `row_id_start` a merge of `bin` keeps, when its sources are
/// rowid-adjacent in the order their rows are written.
///
/// Official DuckLake's rule (`GenerateCompactionCommand` in
/// `ducklake_compaction_functions.cpp`): every source has a `row_id_start`,
/// and each one's equals the previous source's `row_id_start + row_count`.
/// The merged file then covers the range `[first start, first start + total
/// rows)`, is written in source order and keeps the first source's
/// `row_id_start`. Like every merge output it embeds each row's rowid: a sort
/// reorders the rows, and a source that embeds rowids (a flush, an `UPDATE`'s
/// new row versions) need not hold its range in position order, so position
/// does not give a row's rowid. Any other bin returns `None` and records no
/// `row_id_start`.
///
/// Merge sources have no deletes, so `row_count` is the catalog
/// `record_count` (`max_row_count`); a source without one cannot be shown
/// adjacent.
fn adjacent_row_id_start(bin: &[&DuckLakeTableFile]) -> Option<i64> {
    let mut next: Option<i64> = None;
    for tf in bin {
        let start = tf.row_id_start?;
        if next.is_some_and(|next| next != start) {
            return None;
        }
        next = Some(start.checked_add(tf.max_row_count?)?);
    }
    bin.first()?.row_id_start
}

/// Stream a rowid-adjacent merge's rows in source order, as official writes
/// them (`PRESERVE_ORDER` on its copy of adjacent files).
///
/// The partitions of `input` are numbered in source order (the union lists the
/// bin's sources in order and the byte-range split numbers a file's ranges
/// ascending), so reading them one after another is the source order. Batches
/// in flight are bounded by `read_ahead`, not by the partition count. With
/// `read_ahead` 0 the scan's work stealing is left as configured; on by
/// default, it has each source's first partition pop all of its ranges in order.
///
/// `read_ahead` partitions past the one being emitted are read by spawned
/// producers, each into a channel of `READ_AHEAD_CHANNEL_BATCHES`, so their
/// object-store requests overlap the writer's encoding; work stealing is off
/// for them so none takes another's ranges. Each producer reserves a batch in
/// the memory pool before decoding it, sized by the largest batch so far. Once
/// the pool refuses, no further partition is read ahead and the merge falls
/// back to reading in place rather than failing. Read-ahead starts after the
/// first batch, which gives the first size to reserve.
///
/// On a high-latency object store, the default two partitions of read-ahead
/// cut a three-file merge from 21.7 s (sequential) to 14.1 s, at a peak RSS well
/// below that of a sort-preserving merge.
fn source_ordered_output(
    context: Arc<TaskContext>,
    input: Arc<dyn ExecutionPlan>,
    read_ahead: usize,
) -> Result<SendableRecordBatchStream> {
    let schema = input.schema();
    let partitions = input.output_partitioning().partition_count();
    if read_ahead == 0 || partitions < 2 {
        // `execute` runs as each partition's turn comes, so no later partition
        // opens a reader, or fetches a footer, before the earlier ones are
        // drained.
        let stream = futures::stream::iter(0..partitions)
            .map(move |partition| input.execute(partition, Arc::clone(&context)))
            .try_flatten();
        return Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)));
    }
    let context = without_work_stealing(&context);
    let reservation = Arc::new(
        MemoryConsumer::new("DuckLakeMergeReadAhead")
            // Spillable in the pool's sense: under pressure it gives memory up
            // by reading ahead no further, so it takes a fair share, not the
            // rest.
            .with_can_spill(true)
            .register(context.memory_pool()),
    );
    let state = ReadAhead {
        input,
        context,
        partitions,
        read_ahead,
        next_partition: 0,
        window: VecDeque::with_capacity(read_ahead),
        current: None,
        reservation,
        shared: Arc::new(ReadAheadShared::default()),
    };
    let stream = futures::stream::try_unfold(state, |mut state| async move {
        Ok(state.next_batch().await?.map(|batch| (batch, state)))
    });
    Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
}

/// `context` with file-scan work stealing turned off.
///
/// With it on, the partitions of one scan pop byte ranges from a shared queue
/// as they open, so a partition read ahead would take ranges the one being
/// written has yet to reach, and emit them out of order. Off, each partition
/// reads exactly the ranges its file group lists.
fn without_work_stealing(context: &TaskContext) -> Arc<TaskContext> {
    let mut config = context.session_config().clone();
    config
        .options_mut()
        .execution
        .enable_file_stream_work_stealing = false;
    Arc::new(TaskContext::new(
        context.task_id(),
        context.session_id(),
        config,
        context.scalar_functions().clone(),
        context.higher_order_functions().clone(),
        context.aggregate_functions().clone(),
        context.window_functions().clone(),
        context.runtime_env(),
    ))
}

/// How many decoded batches a read-ahead partition may hold beyond the one its
/// reader is producing: the channel's capacity. With the batch a producer holds
/// while it waits to send, a partition runs at most this plus one batches ahead.
const READ_AHEAD_CHANNEL_BATCHES: usize = 1;

/// Read-ahead state shared between [`ReadAhead`] and its producers.
#[derive(Default)]
struct ReadAheadShared {
    /// The largest decoded batch seen so far, in bytes: what a producer reserves
    /// before it decodes its next batch.
    largest_batch: AtomicUsize,
    /// Set once a reservation is refused. From then on the merge reads
    /// sequentially: no partition is read ahead, and producers already running
    /// hand their readers back.
    exhausted: AtomicBool,
    /// Held while a producer grows the merge's reservation. A pool can check a
    /// request against the reservation's size, which the reservation updates
    /// only after the pool grants it, so two requests at once could each be
    /// checked without the other.
    growing: std::sync::Mutex<()>,
}

impl ReadAheadShared {
    fn observe(&self, batch: &RecordBatch) {
        self.largest_batch
            .fetch_max(batch.get_array_memory_size(), Ordering::Relaxed);
    }
}

/// A batch a producer decoded ahead of its turn, with the charge that holds it
/// in the pool until it is emitted.
type ReadAheadItem = DataFusionResult<(RecordBatch, ReadAheadCharge)>;

/// `bytes` of the merge's one read-ahead reservation, given back on drop.
///
/// Every batch read ahead is charged to that one reservation, not to one of its
/// own, so a pool that judges a request by the size of the reservation making
/// it (`FairSpillPool` does, for a spillable consumer) sees everything the
/// read-ahead holds.
struct ReadAheadCharge {
    reservation: Arc<MemoryReservation>,
    bytes: usize,
}

impl ReadAheadCharge {
    /// Reserve `bytes`, or `None` when the pool refuses them.
    fn try_new(
        reservation: &Arc<MemoryReservation>,
        shared: &ReadAheadShared,
        bytes: usize,
    ) -> Option<Self> {
        let _growing = shared
            .growing
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reservation.try_grow(bytes).ok()?;
        Some(Self {
            reservation: Arc::clone(reservation),
            bytes,
        })
    }

    /// Charge `bytes` instead, without asking the pool: the batch is decoded
    /// already, and a batch larger than any before it is charged in full.
    fn resize(&mut self, bytes: usize) {
        if bytes > self.bytes {
            self.reservation.grow(bytes - self.bytes);
        } else {
            self.reservation.shrink(self.bytes - bytes);
        }
        self.bytes = bytes;
    }
}

impl Drop for ReadAheadCharge {
    fn drop(&mut self) {
        self.reservation.shrink(self.bytes);
    }
}

/// A partition being read ahead by a spawned producer.
struct ReadAheadPartition {
    batches: tokio::sync::mpsc::Receiver<ReadAheadItem>,
    /// Resolves to the partition's reader when the producer stopped before the
    /// end because memory ran out; the rest of the partition is read in place.
    producer: SpawnedTask<Option<SendableRecordBatchStream>>,
}

enum CurrentPartition {
    ReadAhead(ReadAheadPartition),
    InPlace(SendableRecordBatchStream),
}

/// [`source_ordered_output`] with `read_ahead` partitions open past the one
/// being emitted.
struct ReadAhead {
    input: Arc<dyn ExecutionPlan>,
    context: Arc<TaskContext>,
    partitions: usize,
    read_ahead: usize,
    /// The next partition not yet opened. Partitions open in ascending order,
    /// so `current` is always below everything in `window`.
    next_partition: usize,
    window: VecDeque<ReadAheadPartition>,
    current: Option<CurrentPartition>,
    /// Holds every batch read ahead and not yet emitted.
    reservation: Arc<MemoryReservation>,
    shared: Arc<ReadAheadShared>,
}

impl ReadAhead {
    /// Open partitions ahead until `read_ahead` are, once a first batch has
    /// given a size to reserve, and unless memory has run out.
    fn fill_window(&mut self) -> DataFusionResult<()> {
        while self.window.len() < self.read_ahead
            && self.next_partition < self.partitions
            && self.current.is_some()
            && self.shared.largest_batch.load(Ordering::Relaxed) > 0
            && !self.shared.exhausted.load(Ordering::Relaxed)
        {
            let stream = self
                .input
                .execute(self.next_partition, Arc::clone(&self.context))?;
            self.next_partition += 1;
            let (tx, rx) = tokio::sync::mpsc::channel(READ_AHEAD_CHANNEL_BATCHES);
            let producer = SpawnedTask::spawn(read_ahead_producer(
                stream,
                tx,
                Arc::clone(&self.reservation),
                Arc::clone(&self.shared),
            ));
            self.window.push_back(ReadAheadPartition {
                batches: rx,
                producer,
            });
        }
        Ok(())
    }

    async fn next_batch(&mut self) -> DataFusionResult<Option<RecordBatch>> {
        loop {
            self.fill_window()?;
            match &mut self.current {
                None => {
                    if let Some(partition) = self.window.pop_front() {
                        self.current = Some(CurrentPartition::ReadAhead(partition));
                    } else if self.next_partition < self.partitions {
                        let stream = self
                            .input
                            .execute(self.next_partition, Arc::clone(&self.context))?;
                        self.next_partition += 1;
                        self.current = Some(CurrentPartition::InPlace(stream));
                    } else {
                        return Ok(None);
                    }
                },
                Some(CurrentPartition::InPlace(stream)) => match stream.next().await {
                    Some(batch) => {
                        let batch = batch?;
                        self.shared.observe(&batch);
                        // The first batch gives the size to reserve: open the
                        // read-ahead now, before the writer encodes it.
                        self.fill_window()?;
                        return Ok(Some(batch));
                    },
                    None => self.current = None,
                },
                Some(CurrentPartition::ReadAhead(partition)) => {
                    match partition.batches.recv().await {
                        // The charge is released as the batch is handed on, as
                        // the in-place reader's batch would be.
                        Some(item) => return item.map(|(batch, _charge)| Some(batch)),
                        None => {
                            let Some(CurrentPartition::ReadAhead(partition)) = self.current.take()
                            else {
                                unreachable!("matched above")
                            };
                            let rest = partition
                                .producer
                                .join_unwind()
                                .await
                                .map_err(|e| DataFusionError::External(Box::new(e)))?;
                            self.current = rest.map(CurrentPartition::InPlace);
                        },
                    }
                },
            }
        }
    }
}

/// Read `stream` into `tx`, reserving each batch before decoding it. Returns
/// the reader, at the batch it stopped before, when the pool refuses a
/// reservation or another producer's was refused; `None` once the stream ends,
/// fails, or the consumer goes away.
///
/// The reservation is sized from the largest batch seen so far and resized to
/// the decoded batch's size, so a batch larger than any before it is charged
/// in full although only the smaller size was granted.
async fn read_ahead_producer(
    mut stream: SendableRecordBatchStream,
    tx: tokio::sync::mpsc::Sender<ReadAheadItem>,
    reservation: Arc<MemoryReservation>,
    shared: Arc<ReadAheadShared>,
) -> Option<SendableRecordBatchStream> {
    loop {
        if shared.exhausted.load(Ordering::Relaxed) {
            return Some(stream);
        }
        let largest = shared.largest_batch.load(Ordering::Relaxed);
        let Some(mut charge) = ReadAheadCharge::try_new(&reservation, &shared, largest) else {
            shared.exhausted.store(true, Ordering::Relaxed);
            return Some(stream);
        };
        let item = match stream.next().await {
            None => return None,
            Some(Err(e)) => Err(e),
            Some(Ok(batch)) => {
                shared.observe(&batch);
                charge.resize(batch.get_array_memory_size());
                Ok((batch, charge))
            },
        };
        let failed = item.is_err();
        if tx.send(item).await.is_err() || failed {
            return None;
        }
    }
}

impl DuckLakeTable {
    /// The Hive directory a compaction output of the partition `(partition_id,
    /// values)` lands in, whose sources include `source`: named as official
    /// names a partition's directory (`GetPartitionKeyName`) when
    /// `partition_id` is the live generation, else the source's own Hive
    /// directory, which its generation's writer named. Empty names (positional
    /// `key=…`) only when neither is known, as for a key whose column has since
    /// been dropped. The catalog is the authoritative source of partition
    /// values, so the directory costs readability only — never correctness.
    #[cfg(feature = "write")]
    fn partition_subpath(
        &self,
        live: Option<&PartitionSpec>,
        partition_id: i64,
        values: &[Option<String>],
        column_ids: &[i64],
        source: &DuckLakeTableFile,
    ) -> String {
        if let Some(spec) = live.filter(|spec| spec.partition_id == partition_id) {
            let schema = self.physical_schema();
            let keys: Option<Vec<(String, &crate::partition::PartitionTransform)>> = spec
                .columns
                .iter()
                .map(|column| {
                    let index = column_ids.iter().position(|id| *id == column.column_id)?;
                    Some((schema.field(index).name().to_string(), &column.transform))
                })
                .collect();
            if let Some(keys) = keys {
                let names = crate::partition::hive_key_names(
                    keys.iter()
                        .map(|(name, transform)| (name.as_str(), *transform)),
                );
                return crate::partition::hive_subpath(&names, values);
            }
        }
        if source.file.path_is_relative
            && let Some((directory, _)) = source.file.path.rsplit_once('/')
            && !directory.is_empty()
            && directory.split('/').all(|segment| segment.contains('='))
        {
            return directory.to_string();
        }
        crate::partition::hive_subpath(&[], values)
    }

    /// Merge several small adjacent data files of this table into fewer larger
    /// ones, committing the new layout in ONE snapshot.
    ///
    /// Candidates are the table's live files that have no live delete file, whose
    /// size is in `[min_file_size, target_file_size)`, and whose origin snapshot
    /// and schema version are known. They are grouped by schema version (so a DDL
    /// boundary is never crossed) AND by partition identity — matching official
    /// DuckLake, which merges only *within* a partition — and, within a group,
    /// bin-packed in official DuckLake's candidate order (`begin_snapshot`,
    /// `row_id_start`, `data_file_id`) until a bin reaches `target_file_size`;
    /// only bins of two or more files are merged. Delete-bearing files are
    /// deliberately left to [`rewrite_data_files`](Self::rewrite_data_files).
    ///
    /// A merged file inherits its sources' `partition_id` and partition values and
    /// lands in their Hive directory: every file in a bin shares one partition, so
    /// the output belongs to exactly that partition. The inherited generation may be
    /// a *retired* one (files written before a `SET`/`RESET PARTITIONED BY`); that is
    /// correct — the merged rows really do have that generation's layout, and
    /// preserving it keeps them prunable exactly as before.
    ///
    /// The merged file embeds each row's rowid as a column, so every row keeps
    /// its rowid, as official DuckLake's merge does since duckdb/ducklake#1611.
    /// When the bin's sources are rowid-adjacent (each one's `row_id_start` is
    /// the previous one's `row_id_start + record_count`), the merged file also
    /// keeps the first source's `row_id_start` and, without a sort order, holds
    /// the rows in source order; with one it holds them in sorted order. A
    /// merged file whose rows span more than one origin snapshot is
    /// written as a partial file (embedding the per-row
    /// `_ducklake_internal_snapshot_id` column and recording `partial_max`). The
    /// sources are retired and scheduled for deletion in the same commit.
    ///
    /// A source may itself be a partial file. Whether its rows carry their own
    /// origins is decided by the PHYSICAL presence of the embedded column in its
    /// parquet footer — never by the catalog's `partial_max`, which providers may
    /// leave NULL on a file that has the column — so those origins are copied
    /// into the output instead of being replaced by one file-level
    /// `begin_snapshot`. Merging a partial source requires this table to be
    /// opened at a snapshot at or above its `partial_max` (all its rows must be
    /// visible to the handle doing the merge); that is an error, while a bin
    /// whose catalog calls a source partial that carries no such column is
    /// skipped.
    ///
    /// Returns no-op metrics (and commits no snapshot) when nothing qualifies.
    /// Errors if the table is read-only (open the catalog with a writer) or if a
    /// source file's rowid lineage cannot be reconstructed.
    ///
    /// Inlined rows and inlined deletions stay where they are, as official's
    /// `ducklake_merge_adjacent_files` leaves them. A file with inlined
    /// deletions is not merged (its deletions would be lost with it); a flush
    /// ([`DuckLakeCatalog::flush_inlined_data`](crate::DuckLakeCatalog::flush_inlined_data)
    /// or [`DuckLakeCatalog::checkpoint`](crate::DuckLakeCatalog::checkpoint))
    /// turns them into a delete file, after which [`Self::rewrite_data_files`]
    /// reclaims it. An opt-in
    /// [`InlinedFlushPolicy`](crate::table_writer::InlinedFlushPolicy) on the
    /// table's write options, an addition of this crate, flushes the table
    /// first when it is due; the merge then plans over the table at the flush
    /// snapshot, which the result's `inlined_flush_snapshot` reports.
    pub async fn merge_adjacent_files(
        &self,
        state: &dyn Session,
        opts: MergeOptions,
    ) -> Result<CompactionResult> {
        match self
            .flush_inlined_if_due(state, "merge_adjacent_files")
            .await?
        {
            Some((flushed, snapshot)) => {
                let mut result = flushed.merge_adjacent_files_planned(state, opts).await?;
                result.inlined_flush_snapshot = Some(snapshot);
                Ok(result)
            },
            None => self.merge_adjacent_files_planned(state, opts).await,
        }
    }

    /// [`Self::merge_adjacent_files`] after its flush step.
    async fn merge_adjacent_files_planned(
        &self,
        state: &dyn Session,
        opts: MergeOptions,
    ) -> Result<CompactionResult> {
        let writer = self.writer().ok_or_else(|| {
            DuckLakeError::InvalidConfig(
                "merge_adjacent_files: table is read-only; open the catalog with a writer"
                    .to_string(),
            )
        })?;
        let schema_name = self.schema_name().ok_or_else(|| {
            DuckLakeError::Internal("writable table has no schema name".to_string())
        })?;
        crate::inlined_flush::refuse_encrypted_catalog(writer.as_ref(), "merge_adjacent_files")?;
        self.write_options().validate()?;
        if !self.write_options().auto_compact.unwrap_or(true) {
            return Ok(CompactionResult::empty());
        }

        // Candidates: live, delete-free, below-target files with a known origin
        // snapshot + schema version, ordered so adjacency and same-version
        // grouping fall out of the sort.
        //
        // A partial file IS a candidate: its scan projects the embedded
        // `_ducklake_internal_snapshot_id` column, so each of its rows keeps its
        // own origin through the merge. Official DuckLake likewise applies no
        // `partial_max` filter to its compaction candidates
        // (`GetFilesForCompaction`). Excluding them instead strands every merge
        // output on a table taking appends between merge passes, leaving each
        // partition a floor of files nothing can reduce.
        // Read in one consistent read of the catalog, so that a flush of
        // inlined deletions meanwhile cannot show a file without its deletions.
        let (table_files, inlined_deletes) = self.read_consistently(|table| {
            Ok::<_, DuckLakeError>((table.files()?, table.inlined_deletes_by_file()?))
        })?;
        let mut candidates: Vec<&DuckLakeTableFile> = table_files
            .iter()
            .filter(|f| {
                f.delete_file_id.is_none()
                    // Removing a source with inlined deletes would erase its masked rows
                    // from every snapshot while leaving metadata that points at the file.
                    && !inlined_deletes.contains_key(&f.data_file_id)
                    && f.begin_snapshot.is_some()
                    && f.schema_version.is_some()
                    && (f.file.file_size_bytes as u64) >= opts.min_file_size
                    && (f.file.file_size_bytes as u64) < opts.target_file_size
            })
            .collect();
        // Group by (schema_version, partition identity) so both the DDL
        // boundary and the partition boundary fall out of the sort, and within
        // a group take official DuckLake's candidate order: `begin_snapshot`,
        // then `row_id_start` (NULL last), then `data_file_id`
        // (`GetFilesForCompaction`, `ducklake_metadata_manager.cpp`). The order
        // decides both the bins and whether a bin's ranges are adjacent: an
        // earlier merge's output takes a new, higher `data_file_id` but keeps
        // its sources' `begin_snapshot` and range, so it sorts before files
        // appended after those sources.
        candidates.sort_by_key(|f| {
            (
                f.schema_version.unwrap_or(0),
                partition_key(f),
                f.begin_snapshot,
                f.row_id_start.is_none(),
                f.row_id_start,
                f.data_file_id,
            )
        });
        candidates.truncate(opts.max_merged_files);

        // Bin-pack within each (schema-version, partition) run; only bins of >= 2
        // files merge. Merging across partitions would produce a file that belongs
        // to no single partition — unprunable, and unrepresentable in
        // `ducklake_file_partition_value`.
        let mut bins: Vec<Vec<&DuckLakeTableFile>> = Vec::new();
        let mut i = 0;
        while i < candidates.len() {
            let version = candidates[i].schema_version;
            let partition = partition_key(candidates[i]);
            let mut running: u64 = 0;
            let mut bin: Vec<&DuckLakeTableFile> = Vec::new();
            while i < candidates.len()
                && candidates[i].schema_version == version
                && partition_key(candidates[i]) == partition
            {
                bin.push(candidates[i]);
                running += candidates[i].file.file_size_bytes as u64;
                i += 1;
                if running >= opts.target_file_size {
                    break;
                }
            }
            if bin.len() >= 2 {
                bins.push(bin);
            }
        }
        if bins.is_empty() {
            return Ok(CompactionResult::empty());
        }

        // A partial source's rows are ALL visible only at a snapshot at or above
        // its `partial_max`, and a merge reads every live row of its sources. A
        // handle pinned below that would fold rows the handle itself cannot see
        // into a new output, and commit them against a base snapshot that never
        // contained them. Refuse loudly rather than compact from a historical
        // handle: the caller wants a head handle.

        // Safety, from each source's parquet footer:
        //
        // - The merged output is written at the table's CURRENT schema, so a
        //   source carrying a column dropped since it was written would lose that
        //   column's data (and its source is then removed).
        // - A source the catalog calls partial must physically carry the
        //   `_ducklake_internal_snapshot_id` column its rows' origins live in.
        //   Without it the catalog and the file disagree about the file's own
        //   history, and the read path already refuses such a file below
        //   `partial_max` (`build_exec_for_partial_file`); merging it would carry
        //   that disagreement into a new file and remove the evidence.
        //
        // Either way the bin is dropped entirely — those files are left
        // uncompacted rather than silently losing data or lineage. (The common
        // case — files at the current schema, or an older schema that only ADDED
        // columns — is unaffected.) Settled before anything else, so a table with
        // only such bins stays a pure no-op.
        //
        // The facts are kept because the per-bin planning below needs
        // `has_embedded_snapshot` again, and re-asking would re-walk the footers.
        let mut source_facts: HashMap<i64, MergeSourceFacts> = HashMap::new();
        let mut viable: Vec<Vec<&DuckLakeTableFile>> = Vec::with_capacity(bins.len());
        for bin in bins {
            let mut mergeable = true;
            for tf in &bin {
                let facts = self.merge_source_facts(state, &tf.file).await?;
                source_facts.insert(tf.data_file_id, facts);
                if facts.drops_current_columns {
                    mergeable = false;
                } else if tf.partial_max.is_some() && !facts.has_embedded_snapshot {
                    tracing::warn!(
                        file = %tf.file.path,
                        partial_max = ?tf.partial_max,
                        "skipping merge bin: the catalog records this file as partial but it \
                         carries no embedded snapshot-id column"
                    );
                    mergeable = false;
                } else if tf.partial_max.is_some_and(|pm| self.base_snapshot() < pm) {
                    // A handle opened below the file's reach would fold rows it
                    // cannot see into the output and commit them against a base
                    // that never held them. Cost the bin rather than the sweep:
                    // a compactor on a slightly stale handle should still make
                    // progress on everything else, which is the failure this
                    // branch exists to end.
                    tracing::warn!(
                        file = %tf.file.path,
                        partial_max = ?tf.partial_max,
                        base_snapshot = self.base_snapshot(),
                        "skipping merge bin: this table is opened below the snapshot the \
                         source's rows reach; re-open at the current snapshot to merge it"
                    );
                    mergeable = false;
                }
                if !mergeable {
                    break;
                }
            }
            if mergeable {
                viable.push(bin);
            }
        }
        let bins = viable;
        if bins.is_empty() {
            return Ok(CompactionResult::empty());
        }

        let object_store = state
            .runtime_env()
            .object_store(self.object_store_url().as_ref())?;
        // Inherit the table's write options, exactly as the insert path does
        // (`insert_exec.rs`). Compaction re-encodes data that already exists, so
        // writing with the format defaults does not merely fail to optimise — it
        // *undoes* the settings the data was written with. A table written LZ4
        // with a bounded row group comes back uncompressed and, below a million
        // rows, as a single row group nothing can prune into.
        //
        // Official DuckLake has no such gap: its compaction builds its copy
        // options through the same `DuckLakeInsert::GetCopyOptions` inserts use,
        // so a merged file inherits the catalog's configured
        // `parquet_compression` / `parquet_compression_level`
        // (`ducklake_compaction_functions.cpp:655`, `ducklake_insert.cpp:511`).
        // Taking them from the table rather than from a per-call option keeps
        // that single source of truth: one catalog setting, both paths.
        let table_writer = DuckLakeTableWriter::new(Arc::clone(writer), object_store)?
            .with_options(&self.write_options);
        let column_ids = self.column_ids();
        let top_level_column_ids = self.top_level_column_ids();
        let physical_schema = self.physical_schema();

        // Apply the table's live sort order to each merged file (mirroring official
        // DuckLake compaction), so the compacted file's rows are ordered and its
        // per-column min/max stay tight for range pruning. Bin-packing already
        // bounds each output near target_file_size, so no extra file rollover is
        // needed here.
        let sort_spec = self.live_sort_spec()?;
        // Tagged, so a key that fails to evaluate is the one error that writes
        // the bin unsorted (`first_nonempty_sorted`).
        let ordering = compaction_ordering(physical_schema.as_ref(), sort_spec.as_ref())?
            .map(|ordering| crate::sort::tag_key_failures(&ordering));
        // Only for naming the output's Hive directory; the partition identity a
        // merged file carries comes from its sources, not from this.
        let live_partition_spec = self.live_partition_spec()?;

        let mut sources: Vec<CompactionSourceFile> = Vec::new();
        let mut outputs: Vec<CompactionOutputFile> = Vec::new();
        let mut files_processed = 0usize;
        let mut rows_written = 0i64;

        for bin in &bins {
            // Every source's snapshot bounds are catalog metadata, so the shape
            // of the output is settled before a single row is read.
            //
            // A source spans the snapshot RANGE `[begin_snapshot, partial_max]` —
            // a point for an ordinary file, a genuine interval for a partial one
            // — so the output spans the union of those ranges: it begins at the
            // MINIMUM origin (so historical reads back to that point see it,
            // row-filtered by origin) and its `partial_max` is the maximum origin
            // any of its rows carries. `GetCompactionChanges`
            // (`ducklake_transaction_state.cpp`) derives the same two values the
            // same way. The sources are then redundant for every snapshot, so the
            // commit removes + schedules them.
            //
            // The output is partial whenever its rows do not all share one
            // origin, and ALSO whenever any source physically carries the
            // embedded column. That second disjunct is what keeps a re-merge
            // lossless when the catalog understates a source: writing a
            // non-partial output would drop the snapshot column AND record
            // `partial_max` NULL, so no reader would look for those origins
            // again — and this same commit removes the sources.
            let mut range_mins: Vec<i64> = Vec::with_capacity(bin.len());
            let mut range_maxes: Vec<i64> = Vec::with_capacity(bin.len());
            for tf in bin {
                let begin = tf.begin_snapshot.ok_or_else(|| {
                    DuckLakeError::Internal("merge candidate missing begin_snapshot".to_string())
                })?;
                range_mins.push(begin);
                range_maxes.push(tf.partial_max.unwrap_or(begin));
            }
            let min_origin = range_mins.iter().copied().min();
            let max_origin = range_maxes.iter().copied().max();
            let embeds_origins = |tf: &DuckLakeTableFile| {
                source_facts
                    .get(&tf.data_file_id)
                    .is_some_and(|facts| facts.has_embedded_snapshot)
            };
            let partial = min_origin != max_origin || bin.iter().any(|tf| embeds_origins(tf));

            // Every merge output embeds each row's rowid, as official's has
            // since duckdb/ducklake#1611. Rowid-adjacent sources
            // (`adjacent_row_id_start`) are also written in source order and
            // the output keeps the first source's `row_id_start`; under a sort
            // order their rows are written in sorted order instead, each
            // keeping its rowid.
            let carried_row_id_start = adjacent_row_id_start(bin);
            // Seeded from the catalog so a bin that embeds nothing still reports
            // its range; every leaf raises it to what it actually emitted.
            let observed_max_origin = Arc::new(AtomicI64::new(max_origin.unwrap_or(i64::MIN)));

            // ONE execution over the whole bin, so DataFusion reads every source
            // concurrently instead of one object-store round trip at a time.
            // Each source contributes a leaf that carries its own rowid lineage
            // (and, for a partial merge, its origin snapshot) as columns, which
            // is what makes the single scan possible — the same shape official
            // DuckLake compaction uses.
            let mut leaves: Vec<Arc<dyn ExecutionPlan>> = Vec::with_capacity(bin.len());
            for (tf, begin) in bin.iter().zip(&range_mins) {
                // One fact — does this file physically carry the embedded column
                // — decides both the scan's projection and where the exec reads
                // origins from, so the two can never disagree and stamp a
                // per-row-origin source with a single `begin_snapshot`. A source
                // that carries it forces `partial`, so the column always has
                // somewhere to go.
                let source_embeds_origins = embeds_origins(tf);
                let origin = partial.then_some(if source_embeds_origins {
                    OriginSource::Embedded
                } else {
                    OriginSource::Constant(*begin)
                });
                let scan = self
                    .build_update_scan_with_snapshot(
                        state,
                        tf,
                        source_embeds_origins,
                        inlined_deletes.get(&tf.data_file_id),
                        None,
                    )
                    .await?;
                leaves.push(Arc::new(CompactionSourceExec::new(
                    Arc::new(scan),
                    Arc::clone(&physical_schema),
                    origin,
                    Arc::clone(&observed_max_origin),
                )));
                sources.push(CompactionSourceFile {
                    data_file_id: tf.data_file_id,
                    delete_file_id: None,
                });
                files_processed += 1;
            }

            // Fresh plan state each time: a scan executed once hands its
            // files out from a shared queue, which a second execution of the
            // same plan finds drained.
            let unsorted = || -> Result<SendableRecordBatchStream> {
                let input = reset_plan_states(UnionExec::try_new(leaves.clone())?)?;
                match carried_row_id_start {
                    Some(_) => {
                        source_ordered_output(state.task_ctx(), input, opts.read_ahead_partitions)
                    },
                    None => sorted_rewrite_output(
                        state.task_ctx(),
                        input,
                        None,
                        opts.read_ahead_partitions,
                        None,
                    ),
                }
            };
            // A bin whose sources hold no rows at all writes no file; its
            // sources are still retired by the commit below.
            let merged = match ordering.as_ref() {
                None => first_nonempty(unsorted()?).await?,
                Some(ordering) => {
                    let sorted = UnionExec::try_new(leaves.clone())
                        .map_err(DuckLakeError::from)
                        .and_then(|input| {
                            sorted_rewrite_output(
                                state.task_ctx(),
                                input,
                                Some(ordering),
                                opts.read_ahead_partitions,
                                opts.sort.as_ref(),
                            )
                        });
                    first_nonempty_sorted(sorted, unsorted).await?
                },
            };
            let Some(merged) = merged else {
                continue;
            };
            // Every file in the bin shares one partition identity (that is the
            // grouping key), so the merged output inherits it: same Hive directory,
            // same `partition_id` + values in the catalog.
            let (partition_id, partition_values) = partition_key(bin[0]);
            let subpath = partition_id
                .filter(|_| self.write_options().hive_file_pattern.unwrap_or(true))
                .map(|pid| {
                    self.partition_subpath(
                        live_partition_spec.as_ref(),
                        pid,
                        &partition_values,
                        &top_level_column_ids,
                        bin[0],
                    )
                });
            let mut file = table_writer
                .write_compacted_file_stream(
                    schema_name,
                    self.table_name(),
                    physical_schema.as_ref(),
                    &column_ids,
                    &top_level_column_ids,
                    merged,
                    partial,
                    subpath.as_deref(),
                )
                .await?;
            if let Some(start) = carried_row_id_start {
                // The count closes the range: the file holds exactly as many
                // rows as the sources' ranges cover.
                let expected: i64 = bin.iter().filter_map(|tf| tf.max_row_count).sum();
                if file.record_count != expected {
                    return Err(DuckLakeError::Internal(format!(
                        "rowid-adjacent merge wrote {} rows, its sources hold {expected}",
                        file.record_count
                    )));
                }
                file.row_id_start = RowIdStart::Preserved(start);
            }
            rows_written += file.record_count;
            let file = match partition_id {
                Some(pid) => file.with_partition(pid, partition_value_pairs(&partition_values)),
                None => file,
            };
            // Read after the write has drained the stream: the bound the
            // catalog claimed, raised to whatever the merge actually emitted.
            let partial_max = partial.then(|| observed_max_origin.load(Ordering::Relaxed));
            outputs.push(CompactionOutputFile {
                file,
                partial_max,
                begin_snapshot: min_origin,
            });
        }

        if sources.is_empty() {
            return Ok(CompactionResult::empty());
        }
        if let Err(error) = writer.commit_compaction(
            self.table_id(),
            self.base_snapshot(),
            &sources,
            &outputs,
            SourceRetirement::Remove,
        ) {
            let files = outputs
                .iter()
                .map(|output| (output.file.path.as_str(), output.file.path_is_relative));
            return Err(table_writer
                .release_refused_files(schema_name, self.table_name(), error, files)
                .await);
        }
        Ok(CompactionResult {
            files_processed,
            files_created: outputs.len(),
            rows_written,
            inlined_flush_snapshot: None,
        })
    }

    /// Rewrite data files whose deleted fraction is at least
    /// `opts.delete_threshold`, dropping their deleted rows, in ONE snapshot.
    ///
    /// The LIVE rows of the files with at least that fraction of their rows
    /// deleted are read (delete-aware) and packed into new files of up to about
    /// [`RewriteOptions::target_file_size`], files of one schema version and one
    /// partition together, as official packs them. Each row keeps its original
    /// rowid; the old data files AND their delete files are retired. Files whose
    /// rows are all deleted are retired with no replacement.
    ///
    /// Returns no-op metrics (and commits no snapshot) when no file exceeds the
    /// threshold. Errors if the table is read-only or `delete_threshold` is
    /// outside `[0.0, 1.0]`.
    ///
    /// Inlined deletions of a file count towards its deleted fraction, and a
    /// file whose rows they all delete is retired like any other. Inlined rows
    /// stay inlined, as official's `ducklake_rewrite_data_files` leaves them,
    /// unless an opt-in
    /// [`InlinedFlushPolicy`](crate::table_writer::InlinedFlushPolicy) flushes
    /// them first, as for [`Self::merge_adjacent_files`].
    pub async fn rewrite_data_files(
        &self,
        state: &dyn Session,
        opts: RewriteOptions,
    ) -> Result<CompactionResult> {
        match self
            .flush_inlined_if_due(state, "rewrite_data_files")
            .await?
        {
            Some((flushed, snapshot)) => {
                let mut result = flushed.rewrite_data_files_planned(state, opts).await?;
                result.inlined_flush_snapshot = Some(snapshot);
                Ok(result)
            },
            None => self.rewrite_data_files_planned(state, opts).await,
        }
    }

    /// Flush this table's inlined data when its opt-in
    /// [`InlinedFlushPolicy`](crate::table_writer::InlinedFlushPolicy) says so,
    /// returning the table reopened at the flush snapshot and the snapshot;
    /// `None` when it flushed nothing (the default policy, read-only,
    /// `auto_compact` off, an encrypted catalog, or no trigger fired).
    async fn flush_inlined_if_due(
        &self,
        state: &dyn Session,
        operation: &str,
    ) -> Result<Option<(DuckLakeTable, i64)>> {
        let Some(writer) = self.writer() else {
            return Ok(None);
        };
        let Some(schema_name) = self.schema_name() else {
            return Ok(None);
        };
        self.write_options().validate()?;
        // The policy is opt-in: without one, nothing is read from the catalog.
        let policy = self
            .write_options()
            .inlined_flush_policy
            .unwrap_or_default();
        if policy.min_inlined_rows.is_none() && policy.max_inlined_age.is_none() {
            return Ok(None);
        }
        if !self.write_options().auto_compact.unwrap_or(true) || writer.catalog_encrypted()? {
            return Ok(None);
        }
        let Some(backlog) = self.inlined_flush_backlog(state).await? else {
            return Ok(None);
        };
        let pending = backlog.rows + backlog.file_deletes;
        if pending == 0 {
            return Ok(None);
        }
        let due = policy.min_inlined_rows.is_some_and(|min| pending >= min)
            || match (policy.max_inlined_age, backlog.oldest_snapshot) {
                (Some(age), Some(oldest)) => self
                    .snapshot_age(oldest)?
                    .is_some_and(|elapsed| elapsed >= age),
                _ => false,
            };
        if !due {
            return Ok(None);
        }
        tracing::debug!(
            table = self.table_name(),
            pending,
            operation,
            "flushing inlined data before compaction"
        );
        // The flush writes with the options the compaction was asked to use
        // (compression, row groups, rollover, Hive paths), over the table's
        // stored ones as every write applies them.
        let catalog =
            crate::DuckLakeCatalog::with_writer(Arc::clone(self.provider()), Arc::clone(writer))?
                .with_write_options(self.write_options().clone());
        let outcome = catalog
            .flush_inlined_data_with(
                crate::inlined_flush::FlushObjectStores::Session(Arc::clone(state.runtime_env())),
                Some(schema_name),
                Some(self.table_name()),
                None,
            )
            .await?;
        let Some(snapshot) = outcome.snapshot_id else {
            return Ok(None);
        };
        Ok(Some((self.reopened_at_head()?, snapshot)))
    }

    /// What a flush of this table at the head would move: its inlined rows
    /// (those live at the table's snapshot), the inlined deletions of Parquet
    /// rows the flush moves (a retired data file's that cannot merge into its
    /// delete file history stay inlined, and do not count), and the smallest
    /// `begin_snapshot` among everything it moves, deleted inlined rows
    /// included. `None` when the metadata provider does not read inlined data
    /// for a flush (a third-party provider without the flush reads), which
    /// leaves nothing to flush.
    async fn inlined_flush_backlog(&self, state: &dyn Session) -> Result<Option<FlushBacklog>> {
        let provider = self.provider();
        let head = provider.get_current_snapshot()?;
        let unsupported = |error: &DuckLakeError| matches!(error, DuckLakeError::Unsupported(_));
        let oldest_row = match provider.oldest_inlined_row_snapshot(self.table_id(), head) {
            Err(error) if unsupported(&error) => {
                tracing::debug!(table = self.table_name(), %error, "not flushing inlined data");
                return Ok(None);
            },
            result => result?,
        };
        let file_deletes = match provider.get_inlined_file_deletes_for_flush(self.table_id(), head)
        {
            Err(error) if unsupported(&error) => {
                tracing::debug!(table = self.table_name(), %error, "not flushing inlined data");
                return Ok(None);
            },
            result => result?,
        };
        let rows: u64 = self
            .inlined_data_with_row_ids()?
            .iter()
            .map(|rows| rows.row_ids.len() as u64)
            .sum();
        let (file_deletes, oldest_delete) = if file_deletes.is_empty() {
            (0, None)
        } else {
            let store = state
                .runtime_env()
                .object_store(self.object_store_url().as_ref())?;
            crate::inlined_flush::flushed_file_deletes(self, store.as_ref(), file_deletes).await?
        };
        Ok(Some(FlushBacklog {
            rows,
            file_deletes,
            oldest_snapshot: oldest_row.into_iter().chain(oldest_delete).min(),
        }))
    }

    /// How long ago snapshot `snapshot` was committed. An expired snapshot
    /// takes the time of the first surviving snapshot after it, the earliest
    /// time known to follow it. `None` when no such snapshot has a time.
    fn snapshot_age(&self, snapshot: i64) -> Result<Option<std::time::Duration>> {
        let Some(timestamp) = self
            .provider()
            .list_snapshots()?
            .into_iter()
            .filter(|candidate| candidate.snapshot_id >= snapshot)
            .min_by_key(|candidate| candidate.snapshot_id)
            .and_then(|candidate| candidate.timestamp)
            .and_then(|raw| crate::metadata_provider::parse_snapshot_timestamp(&raw))
        else {
            return Ok(None);
        };
        // A snapshot time ahead of this clock (the catalog server's clock
        // runs ahead) is no age at all.
        let now = chrono::Utc::now().naive_utc();
        Ok(Some((now - timestamp).to_std().unwrap_or_default()))
    }

    /// [`Self::rewrite_data_files`] after its flush step.
    async fn rewrite_data_files_planned(
        &self,
        state: &dyn Session,
        mut opts: RewriteOptions,
    ) -> Result<CompactionResult> {
        self.write_options().validate()?;
        if !self.write_options().auto_compact.unwrap_or(true) {
            return Ok(CompactionResult::empty());
        }
        if opts.delete_threshold == RewriteOptions::default().delete_threshold {
            opts.delete_threshold = self
                .write_options()
                .rewrite_delete_threshold
                .unwrap_or(opts.delete_threshold);
        }
        if !(0.0..=1.0).contains(&opts.delete_threshold) {
            return Err(DuckLakeError::InvalidConfig(format!(
                "rewrite_data_files: delete_threshold must be in [0.0, 1.0], got {}",
                opts.delete_threshold
            )));
        }
        let writer = self.writer().ok_or_else(|| {
            DuckLakeError::InvalidConfig(
                "rewrite_data_files: table is read-only; open the catalog with a writer"
                    .to_string(),
            )
        })?;
        crate::inlined_flush::refuse_encrypted_catalog(writer.as_ref(), "rewrite_data_files")?;
        let schema_name = self.schema_name().ok_or_else(|| {
            DuckLakeError::Internal("writable table has no schema name".to_string())
        })?;

        let object_store = state
            .runtime_env()
            .object_store(self.object_store_url().as_ref())?;
        // Inherit the table's write options, for the reasons given in
        // `merge_adjacent_files`. A rewrite re-encodes just as a merge does, so
        // it has to carry them too — the two writer constructions are the only
        // places in this crate that could silently disagree about it.
        let table_writer = DuckLakeTableWriter::new(Arc::clone(writer), object_store)?
            .with_options(&self.write_options);
        let column_ids = self.column_ids();
        let top_level_column_ids = self.top_level_column_ids();
        let physical_schema = self.physical_schema();

        // Select the files to rewrite up front, so a table with nothing over the
        // threshold stays a pure no-op — it must not fail on, say, a sort order
        // this crate cannot honour.
        let selected_ids = opts
            .data_file_ids
            .map(|ids| ids.into_iter().collect::<HashSet<_>>());
        // Read in one consistent read of the catalog, so that a flush of
        // inlined deletions meanwhile cannot show a file without its deletions.
        let (table_files, mut inlined_deletes) = self.read_consistently(|table| {
            Ok::<_, DuckLakeError>((table.files()?, table.inlined_deletes_by_file()?))
        })?;
        // A file's deleted rows, Parquet and inlined deletes both.
        let delete_count = |tf: &DuckLakeTableFile| {
            tf.delete_count.unwrap_or(0)
                + inlined_deletes
                    .get(&tf.data_file_id)
                    .map_or(0, |positions| positions.len() as i64)
        };
        let candidates: Vec<&DuckLakeTableFile> = table_files
            .iter()
            .filter(|tf| match &selected_ids {
                Some(selected_ids) => selected_ids.contains(&tf.data_file_id),
                None => {
                    let record_count = tf.max_row_count.unwrap_or(0);
                    let delete_count = delete_count(tf);
                    delete_count > 0
                        && record_count > 0
                        && delete_count as f64 / record_count as f64 >= opts.delete_threshold
                },
            })
            .collect();
        if candidates.is_empty() {
            return Ok(CompactionResult::empty());
        }
        let target_file_size = opts.target_file_size.unwrap_or_else(|| {
            self.write_options()
                .target_file_size
                .unwrap_or(crate::table_writer::DEFAULT_TARGET_FILE_SIZE) as u64
        });
        let bins = rewrite_bins(candidates, target_file_size, |tf| {
            let records = tf.max_row_count.unwrap_or(0);
            if records <= 0 {
                return 1.0;
            }
            (1.0 - delete_count(tf) as f64 / records as f64).clamp(0.0, 1.0)
        });

        // Re-apply the table's live sort order to each file written so its rows
        // stay ordered (tight min/max) after the delete-driven rewrite.
        let sort_spec = self.live_sort_spec()?;
        // Tagged, as a merge's (`first_nonempty_sorted`).
        let ordering = compaction_ordering(physical_schema.as_ref(), sort_spec.as_ref())?
            .map(|ordering| crate::sort::tag_key_failures(&ordering));
        // Only for naming the output's Hive directory (see `partition_path_names`);
        // a file written inherits its partition identity from the files it replaces.
        let live_partition_spec = self.live_partition_spec()?;

        let mut sources: Vec<CompactionSourceFile> = Vec::new();
        let mut outputs: Vec<CompactionOutputFile> = Vec::new();
        let mut files_processed = 0usize;
        let mut rows_written = 0i64;

        for bin in bins {
            // Every source of the bin is a leaf of one plan, as in a merge, so
            // it is read a few files at a time however many it packs. The scan
            // of a file splits it across partitions itself, since this plan is
            // executed directly and never reaches the optimizer's repartition
            // rule. Rowid lineage rides out of the scan as a column.
            let mut leaves: Vec<Arc<dyn ExecutionPlan>> = Vec::with_capacity(bin.len());
            for tf in &bin {
                let (scan, deletes) = self
                    .build_rewrite_scan(state, tf, inlined_deletes.remove(&tf.data_file_id))
                    .await?;
                leaves.push(Arc::new(
                    CompactionSourceExec::new(
                        Arc::new(scan),
                        Arc::clone(&physical_schema),
                        // A delete-rewrite emits no origin column, so nothing
                        // raises this and nothing reads it.
                        None,
                        Arc::new(AtomicI64::new(i64::MIN)),
                    )
                    .with_deletes(deletes),
                ));
                sources.push(CompactionSourceFile {
                    data_file_id: tf.data_file_id,
                    delete_file_id: tf.delete_file_id,
                });
                files_processed += 1;
            }
            let source = UnionExec::try_new(leaves)?;
            // Fresh plan state, as for a merge: the sorted run drained the
            // scan's shared file queue.
            let unsorted = || {
                sorted_rewrite_output(
                    state.task_ctx(),
                    reset_plan_states(Arc::clone(&source))?,
                    None,
                    DEFAULT_READ_AHEAD_PARTITIONS,
                    None,
                )
            };
            let sorted = match ordering.as_ref() {
                None => first_nonempty(unsorted()?).await?,
                Some(ordering) => {
                    let sorted = sorted_rewrite_output(
                        state.task_ctx(),
                        Arc::clone(&source),
                        Some(ordering),
                        DEFAULT_READ_AHEAD_PARTITIONS,
                        opts.sort.as_ref(),
                    );
                    first_nonempty_sorted(sorted, unsorted).await?
                },
            };

            // Every row deleted: the sources are retired with no replacement.
            let Some(sorted) = sorted else {
                continue;
            };

            // Every source of a bin is of one partition, and the output holds a
            // subset of their rows: inherit the identity and the Hive directory.
            let (partition_id, partition_values) = partition_key(bin[0]);
            let subpath = partition_id
                .filter(|_| self.write_options().hive_file_pattern.unwrap_or(true))
                .map(|pid| {
                    self.partition_subpath(
                        live_partition_spec.as_ref(),
                        pid,
                        &partition_values,
                        &top_level_column_ids,
                        bin[0],
                    )
                });
            let file = table_writer
                .write_compacted_file_stream(
                    schema_name,
                    self.table_name(),
                    physical_schema.as_ref(),
                    &column_ids,
                    &top_level_column_ids,
                    sorted,
                    false,
                    subpath.as_deref(),
                )
                .await?;
            rows_written += file.record_count;
            let file = match partition_id {
                Some(pid) => file.with_partition(pid, partition_value_pairs(&partition_values)),
                None => file,
            };
            // A rewrite output holds only currently-live rows and begins at
            // the compaction snapshot (begin_snapshot = None); its
            // pre-compaction history is served by the retained sources.
            outputs.push(CompactionOutputFile {
                file,
                partial_max: None,
                begin_snapshot: None,
            });
        }

        if sources.is_empty() {
            return Ok(CompactionResult::empty());
        }
        // Retire (do not remove) the sources: they still serve time travel to
        // pre-rewrite snapshots until their snapshots are expired.
        if let Err(error) = writer.commit_compaction(
            self.table_id(),
            self.base_snapshot(),
            &sources,
            &outputs,
            SourceRetirement::Retire,
        ) {
            let files = outputs
                .iter()
                .map(|output| (output.file.path.as_str(), output.file.path_is_relative));
            return Err(table_writer
                .release_refused_files(schema_name, self.table_name(), error, files)
                .await);
        }
        Ok(CompactionResult {
            files_processed,
            files_created: outputs.len(),
            rows_written,
            inlined_flush_snapshot: None,
        })
    }
}

/// What [`DuckLakeCatalog::checkpoint`](crate::DuckLakeCatalog::checkpoint) did,
/// phase by phase.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CheckpointResult {
    /// Tables whose inlined rows were flushed to Parquet.
    pub flushed: Vec<crate::inlined_flush::FlushedInlinedTable>,
    /// Snapshots expired; empty when `expire_older_than` is not set.
    pub expired: Vec<crate::maintenance::ExpiredSnapshot>,
    /// `(schema, table, result)` for every table `merge_adjacent_files` compacted.
    pub merged: Vec<(String, String, CompactionResult)>,
    /// `(schema, table, result)` for every table `rewrite_data_files` rewrote.
    pub rewritten: Vec<(String, String, CompactionResult)>,
    /// Paths `cleanup_old_files` deleted.
    pub cleaned_up: Vec<String>,
    /// Paths `delete_orphaned_files` deleted.
    pub orphans_deleted: Vec<String>,
}

/// `delete_older_than`'s default, as official's cleanup functions read it.
const DEFAULT_DELETE_OLDER_THAN: &str = "2 days";

impl crate::DuckLakeCatalog {
    /// Run official DuckLake's `CHECKPOINT`: its six maintenance phases in its
    /// order, each committing on its own, with official's option defaults.
    ///
    /// 1. [`Self::flush_inlined_data`] on every table (it can produce many small
    ///    files, which compaction then merges).
    /// 2. Snapshot expiry of the snapshots older than the catalog's
    ///    `expire_older_than` option; skipped when the option is not set, as
    ///    official's `ducklake_expire_snapshots` without arguments is.
    /// 3. [`DuckLakeTable::merge_adjacent_files`] on every table, up to the
    ///    table's `target_file_size`, with no cap on the files merged.
    /// 4. [`DuckLakeTable::rewrite_data_files`] on every table, at the table's
    ///    `rewrite_delete_threshold` (default `0.95`).
    /// 5. File cleanup of the files scheduled for deletion before the catalog's
    ///    `delete_older_than` option (default `2 days`).
    /// 6. Deletion of the unreferenced Parquet files older than
    ///    `delete_older_than`.
    ///
    /// Tables with `auto_compact` set to `false` are skipped by phases 1, 3 and
    /// 4, as official does. Each phase stays callable on its own: the methods
    /// above, and the backend's
    /// [`CatalogMaintenance`](crate::maintenance::CatalogMaintenance) commands.
    /// A failing phase stops the checkpoint with the phases before it committed,
    /// as official's `CHECKPOINT` does.
    ///
    /// Phases 2, 5 and 6 are backend-specific and dispatched through
    /// [`MetadataWriter::maintenance`](crate::metadata_writer::MetadataWriter::maintenance).
    /// A writer without them (the single-catalog PostgreSQL writer) fails with
    /// [`DuckLakeError::Unsupported`] before any phase runs. On a catalog whose
    /// `encrypted` option is `true` the phases that write Parquet (1, 3 and 4)
    /// are skipped, since this crate writes no encrypted Parquet files, and
    /// expiry and cleanup run. Errors also when the catalog is read-only, or an
    /// interval option does not parse.
    pub async fn checkpoint(&self, state: &dyn Session) -> Result<CheckpointResult> {
        let writer = self.writer().ok_or_else(|| {
            DuckLakeError::InvalidConfig(
                "checkpoint: catalog is read-only; open it with a writer".to_string(),
            )
        })?;
        if writer.maintenance().is_none() {
            return Err(DuckLakeError::Unsupported(
                "checkpoint: this metadata writer implements no snapshot expiry or file \
                 cleanup; run flush_inlined_data, merge_adjacent_files and \
                 rewrite_data_files on their own"
                    .to_string(),
            ));
        }
        let provider = self.provider();
        let settings = provider.get_metadata_settings(None, None)?;
        let encrypted = writer.catalog_encrypted()?;
        if encrypted {
            tracing::warn!(
                "checkpoint: the catalog is encrypted; skipping the flush, merge and rewrite \
                 phases, which would write unencrypted Parquet"
            );
        }
        let expire_older_than = settings
            .get("expire_older_than")
            .filter(|value| !value.is_empty())
            .cloned();
        let delete_older_than = settings
            .get("delete_older_than")
            .cloned()
            .unwrap_or_else(|| DEFAULT_DELETE_OLDER_THAN.to_string());
        // As official's CHECKPOINT runs its phases one after another, an
        // option a phase cannot use fails that phase, after the earlier ones
        // committed.

        // 1. Flush.
        let flushed = if encrypted {
            Vec::new()
        } else {
            self.flush_inlined_data(state, None, None).await?
        };
        let mut result = CheckpointResult {
            flushed,
            ..CheckpointResult::default()
        };
        let maintenance = writer
            .maintenance()
            .expect("maintenance support checked above");

        // 2. Expire.
        if let Some(interval) = &expire_older_than {
            let cutoff = crate::maintenance::interval_before(interval, chrono::Utc::now())?;
            result.expired = maintenance
                .expire_snapshots(crate::maintenance::ExpireCriteria::OlderThan(cutoff))
                .await?;
        }

        // 3. Merge adjacent files.
        let compacted_tables = if encrypted {
            Vec::new()
        } else {
            self.live_table_names()?
        };
        for (schema, table) in compacted_tables.iter().cloned() {
            if let Some(handle) = self.open_table(&schema, &table).await? {
                let options = MergeOptions {
                    target_file_size: handle
                        .write_options()
                        .target_file_size
                        .unwrap_or(crate::table_writer::DEFAULT_TARGET_FILE_SIZE)
                        as u64,
                    max_merged_files: usize::MAX,
                    min_file_size: 0,
                    ..MergeOptions::default()
                };
                let merged = handle.merge_adjacent_files(state, options).await?;
                if merged.did_work() {
                    result.merged.push((schema, table, merged));
                }
            }
        }

        // 4. Rewrite data files.
        let rewritten_tables = if encrypted {
            Vec::new()
        } else {
            self.live_table_names()?
        };
        for (schema, table) in rewritten_tables {
            if let Some(handle) = self.open_table(&schema, &table).await? {
                let options = RewriteOptions {
                    delete_threshold: rewrite_delete_threshold(
                        &handle,
                        provider
                            .get_schema_by_name(&schema, provider.get_current_snapshot()?)?
                            .map(|meta| meta.schema_id),
                    )?,
                    ..RewriteOptions::default()
                };
                let rewritten = handle.rewrite_data_files(state, options).await?;
                if rewritten.did_work() {
                    result.rewritten.push((schema, table, rewritten));
                }
            }
        }

        // 5. and 6. Clean up old and orphaned files.
        if delete_older_than.is_empty() {
            return Err(DuckLakeError::InvalidConfig(
                "ducklake_cleanup_old_files: either cleanup_all OR older_than must be specified"
                    .to_string(),
            ));
        }
        let data_path = provider.get_data_path()?;
        let (url, _) = crate::path_resolver::parse_object_store_url(&data_path)?;
        let object_store = state.runtime_env().object_store(&url)?;
        let cutoff = crate::maintenance::older_than(&delete_older_than, chrono::Utc::now())?;
        result.cleaned_up = maintenance
            .cleanup_old_files(
                Arc::clone(&object_store),
                crate::maintenance::CleanupCriteria::OlderThan(cutoff),
                false,
            )
            .await?;
        let cutoff = crate::maintenance::older_than(&delete_older_than, chrono::Utc::now())?;
        result.orphans_deleted = maintenance
            .delete_orphaned_files(
                object_store,
                crate::maintenance::CleanupCriteria::OlderThan(cutoff),
                false,
            )
            .await?;
        Ok(result)
    }

    /// `(schema, table)` for every table live at the catalog head.
    fn live_table_names(&self) -> Result<Vec<(String, String)>> {
        let provider = self.provider();
        let snapshot = provider.get_current_snapshot()?;
        let mut names = Vec::new();
        for schema in provider.list_schemas(snapshot)? {
            for table in provider.list_tables(schema.schema_id, snapshot)? {
                names.push((schema.schema_name.clone(), table.table_name));
            }
        }
        Ok(names)
    }

    /// Open `schema.table` at the catalog head; `None` for a view or a table
    /// dropped meanwhile.
    async fn open_table(&self, schema: &str, table: &str) -> Result<Option<Arc<DuckLakeTable>>> {
        use datafusion::catalog::CatalogProvider;
        let Some(schema) = self.schema(schema) else {
            return Ok(None);
        };
        let Some(provider) = schema.table(table).await? else {
            return Ok(None);
        };
        Ok(provider
            .downcast_ref::<DuckLakeTable>()
            .map(|table| Arc::new(table.clone())))
    }
}

/// The table's `rewrite_delete_threshold` option (table, then schema, then
/// global), `0.95` when unset, as official's rewrite reads it.
fn rewrite_delete_threshold(table: &DuckLakeTable, schema_id: Option<i64>) -> Result<f64> {
    let settings = table
        .provider()
        .get_metadata_settings(schema_id, Some(table.table_id()))?;
    let Some(value) = settings.get("rewrite_delete_threshold") else {
        return Ok(0.95);
    };
    // Read with DuckDB's `VARCHAR` cast, as official reads a stored `DOUBLE`.
    let threshold = crate::duckdb_cast::varchar_to_double(value).ok_or_else(|| {
        DuckLakeError::InvalidConfig(format!(
            "rewrite_delete_threshold '{value}' is not a number"
        ))
    })?;
    if !(0.0..=1.0).contains(&threshold) {
        return Err(DuckLakeError::InvalidConfig(
            "The delete_threshold option must be between 0 and 1".to_string(),
        ));
    }
    Ok(threshold)
}

/// What a flush of one table would move; see
/// [`DuckLakeTable::inlined_flush_backlog`].
struct FlushBacklog {
    rows: u64,
    file_deletes: u64,
    oldest_snapshot: Option<i64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sort::{DUCKDB_DIALECT, NullOrder, SortDirection, SortField};

    fn key(expression: &str) -> SortSpec {
        SortSpec {
            sort_id: 7,
            fields: vec![SortField {
                sort_key_index: 0,
                expression: expression.to_string(),
                dialect: DUCKDB_DIALECT.to_string(),
                direction: SortDirection::Asc,
                null_order: NullOrder::NullsLast,
            }],
        }
    }

    #[test]
    fn compaction_orders_by_expression_sort_keys() {
        let data_schema = Schema::new(vec![Field::new("id", DataType::Int64, false)]);
        let ordering = compaction_ordering(&data_schema, Some(&key("-((id / 2))")))
            .unwrap()
            .expect("an expression key DataFusion plans orders the output");
        assert_eq!(ordering.len(), 1);
        // Keys DataFusion cannot plan (a function it lacks, DuckDB's `//`
        // operator) keep the unsorted order.
        for unplannable in ["main.list_value(id)", "-((id // 2))"] {
            assert!(
                compaction_ordering(&data_schema, Some(&key(unplannable)))
                    .unwrap()
                    .is_none(),
                "{unplannable}"
            );
        }
        // A key naming a missing column fails, as official's binder fails it.
        assert!(compaction_ordering(&data_schema, Some(&key("(gone + 1)"))).is_err());
    }

    mod read_ahead {
        use super::*;
        use datafusion::execution::memory_pool::{
            FairSpillPool, GreedyMemoryPool, MemoryPool, TrackConsumersPool,
        };
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;
        use std::num::NonZeroUsize;
        use std::time::{Duration, Instant};

        const PARTITIONS: usize = 6;
        const BATCHES: usize = 4;
        const ROWS: usize = 1024;

        /// `PARTITIONS` partitions of `BATCHES` batches each, numbering every
        /// row in partition-then-batch order.
        fn input() -> Arc<dyn ExecutionPlan> {
            let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
            let partitions: Vec<Vec<RecordBatch>> = (0..PARTITIONS)
                .map(|p| {
                    (0..BATCHES)
                        .map(|b| {
                            let lo = ((p * BATCHES + b) * ROWS) as i64;
                            RecordBatch::try_new(
                                Arc::clone(&schema),
                                vec![Arc::new(Int64Array::from_iter_values(lo..lo + ROWS as i64))],
                            )
                            .unwrap()
                        })
                        .collect()
                })
                .collect();
            MemorySourceConfig::try_new_exec(&partitions, schema, None).unwrap()
        }

        fn batch_bytes() -> usize {
            let plan = input();
            let partition = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
            let batch = futures::executor::block_on(partition.collect::<Vec<_>>())
                .remove(0)
                .unwrap();
            batch.get_array_memory_size()
        }

        fn context(pool: Arc<dyn MemoryPool>) -> Arc<TaskContext> {
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(pool)
                .build_arc()
                .unwrap();
            Arc::new(TaskContext::default().with_runtime(runtime))
        }

        async fn values(stream: SendableRecordBatchStream) -> Vec<i64> {
            let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
            batches
                .iter()
                .flat_map(|b| {
                    b.column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .values()
                        .to_vec()
                })
                .collect()
        }

        /// One partition of a source that counts the partitions open at once.
        #[derive(Debug)]
        struct Counted {
            schema: SchemaRef,
            batches: Vec<RecordBatch>,
            open: Arc<AtomicUsize>,
            peak: Arc<AtomicUsize>,
        }

        struct Close(Arc<AtomicUsize>);

        impl Drop for Close {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }

        impl PartitionStream for Counted {
            fn schema(&self) -> &SchemaRef {
                &self.schema
            }

            fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
                let now = self.open.fetch_add(1, Ordering::SeqCst) + 1;
                self.peak.fetch_max(now, Ordering::SeqCst);
                let close = Close(Arc::clone(&self.open));
                let batches = self.batches.clone();
                // Each batch takes a moment, so a source left open by a
                // reader that starts every partition stays open beside the
                // others.
                let stream = futures::stream::iter(batches).then(move |batch| {
                    let _open = &close;
                    async move {
                        tokio::time::sleep(Duration::from_millis(2)).await;
                        Ok(batch)
                    }
                });
                Box::pin(RecordBatchStreamAdapter::new(
                    Arc::clone(&self.schema),
                    stream,
                ))
            }
        }

        /// `input()`'s partitions, counting how many are open at once.
        fn counted_input() -> (Arc<dyn ExecutionPlan>, Arc<AtomicUsize>) {
            let plan = input();
            let schema = plan.schema();
            let open = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let partitions: Vec<Arc<dyn PartitionStream>> = (0..PARTITIONS)
                .map(|p| {
                    let stream = plan.execute(p, Arc::new(TaskContext::default())).unwrap();
                    let batches: Vec<RecordBatch> =
                        futures::executor::block_on(stream.try_collect::<Vec<_>>()).unwrap();
                    Arc::new(Counted {
                        schema: Arc::clone(&schema),
                        batches,
                        open: Arc::clone(&open),
                        peak: Arc::clone(&peak),
                    }) as Arc<dyn PartitionStream>
                })
                .collect();
            let exec = StreamingTableExec::try_new(
                schema,
                partitions,
                None,
                Vec::<LexOrdering>::new(),
                false,
                None,
            )
            .unwrap();
            (Arc::new(exec), peak)
        }

        /// A pool that records the most it held and the consumers that
        /// reserved from it.
        #[derive(Debug)]
        struct Recording {
            inner: GreedyMemoryPool,
            peak: AtomicUsize,
            consumers: std::sync::Mutex<HashSet<String>>,
        }

        impl Recording {
            fn new(limit: usize) -> Arc<Self> {
                Arc::new(Self {
                    inner: GreedyMemoryPool::new(limit),
                    peak: AtomicUsize::new(0),
                    consumers: Default::default(),
                })
            }

            fn saw(&self, name: &str) -> bool {
                self.consumers
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|c| c.contains(name))
            }

            fn note(&self, reservation: &MemoryReservation) {
                self.consumers
                    .lock()
                    .unwrap()
                    .insert(reservation.consumer().name().to_string());
                self.peak.fetch_max(self.inner.reserved(), Ordering::SeqCst);
            }
        }

        impl std::fmt::Display for Recording {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "Recording({})", self.inner)
            }
        }

        impl MemoryPool for Recording {
            fn name(&self) -> &str {
                "recording"
            }

            fn grow(&self, reservation: &MemoryReservation, additional: usize) {
                self.inner.grow(reservation, additional);
                self.note(reservation);
            }

            fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
                self.inner.shrink(reservation, shrink);
            }

            fn try_grow(
                &self,
                reservation: &MemoryReservation,
                additional: usize,
            ) -> DataFusionResult<()> {
                self.inner.try_grow(reservation, additional)?;
                self.note(reservation);
                Ok(())
            }

            fn reserved(&self) -> usize {
                self.inner.reserved()
            }

            fn memory_limit(&self) -> datafusion::execution::memory_pool::MemoryLimit {
                self.inner.memory_limit()
            }
        }

        fn descending() -> LexOrdering {
            LexOrdering::new(vec![datafusion::physical_expr::PhysicalSortExpr::new(
                Arc::new(datafusion::physical_expr::expressions::Column::new("n", 0)),
                arrow::compute::SortOptions {
                    descending: true,
                    nulls_first: false,
                },
            )])
            .unwrap()
        }

        /// Regression. With `SortOptions`, the sort reserves only from its
        /// own pool and spills there, while the sources' read-ahead stays in
        /// the session's pool; every row arrives, sorted. Without them, the
        /// sort reserves from the session's pool.
        #[tokio::test(flavor = "multi_thread")]
        async fn a_sort_in_its_own_pool_spills_there_and_reads_in_the_sessions() {
            // The rows are about 192 KiB, which a sort holds twice over.
            const SORT_POOL: usize = 128 * 1024;
            let session = Recording::new(usize::MAX);
            let sort_pool = Recording::new(SORT_POOL);
            let options = SortOptions {
                pool: Arc::clone(&sort_pool) as Arc<dyn MemoryPool>,
                batch_bytes: 8 * 1024,
            };
            let output = sorted_rewrite_output(
                context(Arc::clone(&session) as Arc<dyn MemoryPool>),
                input(),
                Some(&descending()),
                2,
                Some(&options),
            )
            .unwrap();
            let got = values(output).await;
            let every: Vec<i64> = (0..(PARTITIONS * BATCHES * ROWS) as i64).rev().collect();
            assert_eq!(got, every, "every row, sorted descending");
            assert!(
                sort_pool.saw("ExternalSorter"),
                "the sort reserved from its pool"
            );
            assert!(
                !session.saw("ExternalSorter"),
                "the sort reserved nothing from the session's pool"
            );
            assert!(
                session.saw("ReadAhead"),
                "the read-ahead stays in the session's pool"
            );
            assert!(sort_pool.peak.load(Ordering::SeqCst) <= SORT_POOL);
        }

        /// A batch size of 0 is refused.
        #[test]
        fn a_sort_of_zero_batch_bytes_is_refused() {
            let options = SortOptions {
                pool: Arc::new(GreedyMemoryPool::new(1 << 20)),
                batch_bytes: 0,
            };
            assert!(
                sorted_rewrite_output(
                    context(Arc::new(GreedyMemoryPool::new(usize::MAX))),
                    input(),
                    Some(&descending()),
                    2,
                    Some(&options),
                )
                .is_err()
            );
        }

        /// Regression. A sort its pool refuses fails the compaction instead
        /// of writing the rows unsorted: the unsorted run is never read.
        #[tokio::test(flavor = "multi_thread")]
        async fn a_sort_out_of_memory_fails_rather_than_writing_unsorted() {
            let options = SortOptions {
                // Under the merge's set-aside: no sort can start.
                pool: Arc::new(GreedyMemoryPool::new(1024)),
                batch_bytes: 8 * 1024,
            };
            let session: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
            let sorted = sorted_rewrite_output(
                context(Arc::clone(&session)),
                input(),
                Some(&crate::sort::tag_key_failures(&descending())),
                2,
                Some(&options),
            );
            let read_unsorted = AtomicBool::new(false);
            let result = first_nonempty_sorted(sorted, || {
                read_unsorted.store(true, Ordering::SeqCst);
                sorted_rewrite_output(context(Arc::clone(&session)), input(), None, 2, None)
            })
            .await;
            assert!(result.is_err(), "a refused sort fails");
            assert!(
                !read_unsorted.load(Ordering::SeqCst),
                "nothing is written unsorted"
            );
        }

        /// A key that fails to evaluate still writes the rows unsorted, in
        /// the session's pool or in a pool of its own.
        #[tokio::test(flavor = "multi_thread")]
        async fn a_failing_sort_key_writes_the_rows_unsorted() {
            use datafusion::logical_expr::Operator;
            use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};

            // `n / 0` fails on every row.
            let key = Arc::new(BinaryExpr::new(
                Arc::new(Column::new("n", 0)),
                Operator::Divide,
                Arc::new(Literal::new(datafusion::scalar::ScalarValue::Int64(Some(
                    0,
                )))),
            ));
            let ordering = crate::sort::tag_key_failures(
                &LexOrdering::new(vec![datafusion::physical_expr::PhysicalSortExpr::new(
                    key,
                    Default::default(),
                )])
                .unwrap(),
            );
            let session: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
            let own = SortOptions {
                pool: Arc::new(GreedyMemoryPool::new(64 << 20)),
                batch_bytes: 8 * 1024,
            };
            for sort in [None, Some(&own)] {
                let sorted = sorted_rewrite_output(
                    context(Arc::clone(&session)),
                    input(),
                    Some(&ordering),
                    2,
                    sort,
                );
                let output = first_nonempty_sorted(sorted, || {
                    sorted_rewrite_output(context(Arc::clone(&session)), input(), None, 2, None)
                })
                .await
                .unwrap()
                .expect("rows");
                let every: Vec<i64> = (0..(PARTITIONS * BATCHES * ROWS) as i64).collect();
                assert_eq!(values(output).await, every, "in source order");
            }
        }

        /// A key that fails only on a late row, after the sort in its own pool
        /// has spilled, still writes the rows unsorted.
        #[tokio::test(flavor = "multi_thread")]
        async fn a_key_failing_after_a_spill_writes_the_rows_unsorted() {
            use datafusion::logical_expr::Operator;
            use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};

            let late = (PARTITIONS * BATCHES * ROWS - 100) as i64;
            // `1 / (n - late)` fails at the row `late` only.
            let key = Arc::new(BinaryExpr::new(
                Arc::new(Literal::new(datafusion::scalar::ScalarValue::Int64(Some(
                    1,
                )))),
                Operator::Divide,
                Arc::new(BinaryExpr::new(
                    Arc::new(Column::new("n", 0)),
                    Operator::Minus,
                    Arc::new(Literal::new(datafusion::scalar::ScalarValue::Int64(Some(
                        late,
                    )))),
                )),
            ));
            let ordering = crate::sort::tag_key_failures(
                &LexOrdering::new(vec![datafusion::physical_expr::PhysicalSortExpr::new(
                    key,
                    Default::default(),
                )])
                .unwrap(),
            );
            let session: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
            let own = SortOptions {
                pool: Arc::new(GreedyMemoryPool::new(128 * 1024)),
                batch_bytes: 8 * 1024,
            };
            let sorted = sorted_rewrite_output(
                context(Arc::clone(&session)),
                input(),
                Some(&ordering),
                2,
                Some(&own),
            );
            let output = first_nonempty_sorted(sorted, || {
                sorted_rewrite_output(context(Arc::clone(&session)), input(), None, 2, None)
            })
            .await
            .unwrap()
            .expect("rows");
            let every: Vec<i64> = (0..(PARTITIONS * BATCHES * ROWS) as i64).collect();
            assert_eq!(values(output).await, every, "in source order");
        }

        /// An expression key over a table with a view column sorts in its own
        /// small pool: the key is evaluated over the views and the views are
        /// sorted in the offset layout, then come back as views.
        #[tokio::test(flavor = "multi_thread")]
        async fn an_expression_key_sorts_view_columns_in_its_own_pool() {
            use arrow::array::StringViewArray;
            use datafusion::logical_expr::Operator;
            use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};

            let schema = Arc::new(Schema::new(vec![
                Field::new("n", DataType::Int64, false),
                Field::new("s", DataType::Utf8View, false),
            ]));
            let rows = 20_000i64;
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(0..rows)),
                    Arc::new(StringViewArray::from_iter_values(
                        (0..rows).map(|n| format!("{n:0>64}")),
                    )),
                ],
            )
            .unwrap();
            let partitions: Vec<Vec<RecordBatch>> = (0..4)
                .map(|p| vec![batch.slice(p * 5_000, 5_000)])
                .collect();
            let input =
                MemorySourceConfig::try_new_exec(&partitions, Arc::clone(&schema), None).unwrap();
            // `-n`, an expression: descending `n`.
            let key = Arc::new(BinaryExpr::new(
                Arc::new(Literal::new(datafusion::scalar::ScalarValue::Int64(Some(
                    0,
                )))),
                Operator::Minus,
                Arc::new(Column::new("n", 0)),
            ));
            let ordering = crate::sort::tag_key_failures(
                &LexOrdering::new(vec![datafusion::physical_expr::PhysicalSortExpr::new(
                    key,
                    Default::default(),
                )])
                .unwrap(),
            );
            let own = SortOptions {
                pool: Arc::new(GreedyMemoryPool::new(512 * 1024)),
                batch_bytes: 16 * 1024,
            };
            let output = sorted_rewrite_output(
                context(Arc::new(GreedyMemoryPool::new(usize::MAX))),
                input,
                Some(&ordering),
                2,
                Some(&own),
            )
            .unwrap();
            let batches: Vec<RecordBatch> = output.try_collect().await.unwrap();
            assert_eq!(
                batches[0].schema().field(1).data_type(),
                &DataType::Utf8View
            );
            let got: Vec<i64> = batches
                .iter()
                .flat_map(|b| {
                    b.column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .values()
                        .to_vec()
                })
                .collect();
            assert_eq!(got, (0..rows).rev().collect::<Vec<_>>());
        }

        /// A merge that is not rowid-adjacent (and a delete rewrite) reads its
        /// sources through the same window as an adjacent one: at most
        /// `read_ahead + 1` open at once, sorted or not, rather than every
        /// source at once; and every row still arrives, in source order when
        /// the rewrite does not sort.
        #[tokio::test(flavor = "multi_thread")]
        async fn a_rewrite_opens_at_most_its_read_ahead_and_one() {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
            let every: Vec<i64> = (0..(PARTITIONS * BATCHES * ROWS) as i64).collect();
            let ordering =
                LexOrdering::new(vec![datafusion::physical_expr::PhysicalSortExpr::new(
                    Arc::new(datafusion::physical_expr::expressions::Column::new("n", 0)),
                    Default::default(),
                )])
                .unwrap();
            for k in [0, 1, 2] {
                for sorted in [false, true] {
                    let (plan, peak) = counted_input();
                    let output = sorted_rewrite_output(
                        context(Arc::clone(&pool)),
                        plan,
                        sorted.then_some(&ordering),
                        k,
                        None,
                    )
                    .unwrap();
                    // `every` is the rows in source order, and sorted: unsorted,
                    // the rows arrive in the order of their sources.
                    let got = values(output).await;
                    assert_eq!(got, every, "read ahead {k}, sorted {sorted}: every row");
                    let peak = peak.load(Ordering::SeqCst);
                    assert!(
                        peak <= k + 1,
                        "read ahead {k}, sorted {sorted}: {peak} sources open at once"
                    );
                }
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn read_ahead_keeps_the_sequential_order() {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
            let sequential =
                values(source_ordered_output(context(Arc::clone(&pool)), input(), 0).unwrap())
                    .await;
            assert_eq!(
                sequential,
                (0..(PARTITIONS * BATCHES * ROWS) as i64).collect::<Vec<_>>()
            );
            for k in [1, 2, 4, PARTITIONS, 4 * PARTITIONS] {
                // Repeated, since the producers race each other and the writer.
                for _ in 0..20 {
                    let output =
                        source_ordered_output(context(Arc::clone(&pool)), input(), k).unwrap();
                    assert_eq!(values(output).await, sequential, "read_ahead={k}");
                    assert_eq!(pool.reserved(), 0, "read_ahead={k} released everything");
                }
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn read_ahead_batches_are_charged_to_the_pool_and_bounded() {
            const K: usize = 2;
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
            let mut output = source_ordered_output(context(Arc::clone(&pool)), input(), K).unwrap();
            // The first batch opens the read-ahead; the writer then stalls.
            output.next().await.unwrap().unwrap();
            let bound = K * (READ_AHEAD_CHANNEL_BATCHES + 1) * batch_bytes();
            let deadline = Instant::now() + Duration::from_secs(30);
            // Each producer stops once its channel is full and it holds one
            // more batch: then the charge stops changing at the bound.
            while pool.reserved() < bound {
                assert!(
                    Instant::now() < deadline,
                    "read-ahead never charged its batches: {} of {bound}",
                    pool.reserved()
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(pool.reserved(), bound);
            // Once a partition read ahead is the one being written, its
            // producer keeps running ahead beside the next `K`.
            let bound = (K + 1) * (READ_AHEAD_CHANNEL_BATCHES + 1) * batch_bytes();
            let mut rest = 1;
            while let Some(batch) = output.next().await {
                batch.unwrap();
                rest += 1;
                assert!(pool.reserved() <= bound, "{} > {bound}", pool.reserved());
            }
            assert_eq!(rest, PARTITIONS * BATCHES);
            assert_eq!(pool.reserved(), 0);
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn read_ahead_falls_back_to_sequential_in_a_tight_pool() {
            let expected = (0..(PARTITIONS * BATCHES * ROWS) as i64).collect::<Vec<_>>();
            // Smaller than one batch: nothing can be read ahead. Then room for
            // a few batches: some partitions are read ahead before the pool
            // refuses one.
            for limit in [batch_bytes() / 2, 3 * batch_bytes()] {
                for k in [1, 2, 4] {
                    let pools: [Arc<dyn MemoryPool>; 2] = [
                        Arc::new(GreedyMemoryPool::new(limit)),
                        Arc::new(FairSpillPool::new(limit)),
                    ];
                    for pool in pools {
                        let output =
                            source_ordered_output(context(Arc::clone(&pool)), input(), k).unwrap();
                        assert_eq!(
                            values(output).await,
                            expected,
                            "limit={limit} read_ahead={k}"
                        );
                        assert_eq!(pool.reserved(), 0);
                    }
                }
            }
        }

        /// A pool that judges a spillable consumer by the size of the
        /// reservation asking (`FairSpillPool`) still bounds the read-ahead as
        /// a whole: the batches it holds never pass the pool's size.
        #[tokio::test(flavor = "multi_thread")]
        async fn read_ahead_stays_within_a_fair_pool() {
            let limit = 3 * batch_bytes();
            for k in [2, 4, PARTITIONS] {
                let pool = Arc::new(TrackConsumersPool::new(
                    FairSpillPool::new(limit),
                    NonZeroUsize::new(4).unwrap(),
                ));
                let shared: Arc<dyn MemoryPool> = Arc::clone(&pool) as _;
                let mut output =
                    source_ordered_output(context(Arc::clone(&shared)), input(), k).unwrap();
                let mut seen = Vec::new();
                while let Some(batch) = output.next().await {
                    let batch = batch.unwrap();
                    seen.extend(
                        batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap()
                            .values()
                            .iter()
                            .copied(),
                    );
                    assert!(
                        pool.reserved() <= limit,
                        "read_ahead={k}: {} held in a pool of {limit}",
                        pool.reserved()
                    );
                }
                assert_eq!(
                    seen,
                    (0..(PARTITIONS * BATCHES * ROWS) as i64).collect::<Vec<_>>()
                );
                assert_eq!(pool.reserved(), 0);
            }
        }
    }
}
