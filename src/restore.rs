//! Restore a table's rows to an earlier snapshot in one forward commit.
//!
//! [`DuckLakeTable::restore_rows_to`] makes a table's live rows equal to its
//! rows at an earlier snapshot, the *mark*, by committing one new snapshot.
//! History is never rewritten: every snapshot, including those between the mark
//! and the restore, still reads what it read. A restored row keeps the `rowid`
//! it had at the mark, so anything keyed by `rowid` stays valid.
//!
//! This is a library extension with no official equivalent. It commits what a
//! SQL `UPDATE` commits (deletes of row versions plus inserts that keep their
//! row ids) through the same staged write, so the catalog and the change ledger
//! look as they would after an `UPDATE`.
//!
//! # What changes
//!
//! The restore compares where the table's rows live at the mark and at the
//! snapshot the table was opened at (its *head*). Only the mark must survive:
//! snapshots between the two can be expired, and the files only they reach
//! cleaned up.
//!
//! - **Removed**: rows live at the head but not at the mark (rows of files
//!   added since, rows a partial file live at both holds from after the mark,
//!   and inlined rows inserted since), deleted as a `DELETE` deletes them.
//! - **Restored**: rows live at the mark but not at the head (rows of files
//!   ended since, rows of files live at both that were deleted since, and
//!   inlined rows ended since), inserted again with their row ids. They are
//!   inlined within the table's `data_inlining_row_limit`, else written to
//!   Parquet files that embed each row's id, routed to its partition on a
//!   partitioned table.
//!
//! An update since the mark is both: its new version is removed and its old one
//! restored. A flush or merge that wrote a partial file leaves the moved rows
//! where they are; a rewrite has its new files ended and the rows of the files
//! it ended restored.
//!
//! # Column changes
//!
//! The table keeps its columns as they are at the head. Columns added since
//! the mark, and columns widened since by one of the lossless widenings
//! [`crate::types::is_promotable`] allows (an integer to a wider one of the
//! same signedness, `FLOAT` to `DOUBLE`), are carried across: each restored
//! row is written in the current columns, as the head reads the row's version
//! at the mark, its widened values cast and each added column holding that
//! column's `initial_default`, else NULL. A changed default, or a dropped
//! `NOT NULL`, changes nothing restored. Any other change since the mark
//! refuses the restore with [`DuckLakeError::Unsupported`]: a column dropped,
//! renamed, changed to any other type (narrowed, or a nested column's fields
//! changed) or made `NOT NULL`, a column added since that is `NOT NULL` with
//! no initial default, and a change of the partition spec.
//!
//! # Requirements
//!
//! The table must have been opened at the head of a writable catalog
//! ([`DuckLakeCatalog::with_writer`](crate::DuckLakeCatalog::with_writer)), on
//! a writer that stages row mutations (SQLite, DuckDB, MySQL and multi-catalog
//! PostgreSQL; single-catalog PostgreSQL refuses with
//! [`DuckLakeError::Unsupported`], as it refuses `UPDATE` and `DELETE`). The
//! commit is based on the table's snapshot, and any commit to the table since
//! that snapshot (one the change ledger names it in) aborts it with
//! [`DuckLakeError::Conflict`], so the rows it leaves are the mark's. A
//! PostgreSQL commit guard approves it as it approves any other commit.
//!
//! # Cost
//!
//! The comparison reads the catalog's file lists at both snapshots, the delete
//! files of the data files live at both, and the embedded snapshots of partial
//! files read at the mark. The restored rows are read file by file and
//! streamed into the files they are written to; they are held in memory only
//! when they are few enough to inline.
//!
//! The data files are compared `target_partitions` at a time. Each holds its
//! delete map and the sets of positions it compares while it is compared;
//! the positions it removes and restores are then logged, past a buffer of
//! [`RestoreOptions::position_buffer_bytes`] (32 MiB by default) a log
//! spilling sorted runs to the session's disk manager, and read
//! back a file at a time: those restored as that file's rows are read, those
//! removed as its deletions are recorded, as a keyed mutation records its
//! own. So the restore holds the positions of a few files at a time, not of
//! every file it changes, and needs the disk manager to spill them. What the
//! deletions keep until the commit (positions inlined, and a rewritten delete
//! file's) is held until it.
//!
//! All of these are taken from the session's memory pool (the runtime's
//! `memory_pool`) as they are held, and given back as they are let go. A
//! reservation the pool refuses fails the restore before anything is
//! committed, with DataFusion's `ResourcesExhausted` (as
//! [`DuckLakeError::DataFusion`], its chain kept), under a message saying
//! what it could not hold; files it already wrote are removed. Not taken:
//! the catalog's file lists, the inlined rows and inlined deletions, read
//! whole, the batches being read and written, and the restored rows held to
//! be inlined.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::array::{BooleanArray, RecordBatch};
use arrow::datatypes::SchemaRef;
use datafusion::catalog::Session;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use futures::future::BoxFuture;
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};

use crate::DuckLakeError;
use crate::keyed_mutation::position_log::{FilePositions, MergedPositions, NextFile, PositionLog};
use crate::keyed_mutation::{Recorded, from_df, record_positions, spilling_position_log};
use crate::metadata_provider::{DuckLakeTableColumn, DuckLakeTableFile};
use crate::metadata_writer::{DroppedDataFile, InlinedRowRef, StagedTableData};
use crate::table::{DuckLakeTable, rewrite_output_schema, rewrite_scanned_batch};
use crate::table_writer::DuckLakeTableWriter;

/// How [`DuckLakeTable::restore_rows_to_with`] reads. The default reads as
/// [`DuckLakeTable::restore_rows_to`] does. No option changes the rows a
/// restore writes, or their row ids.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RestoreOptions {
    /// The bytes each batch of a restored data file's rows is read in: the
    /// file is read in batches of this many bytes over the widest row its
    /// footer records (the largest uncompressed size per row of its row
    /// groups), at least one row and at most the session's batch size. Each
    /// file is sized on its own, so a very wide file does not shrink the
    /// batches of the others. `None` (the default) reads every file in
    /// batches of the session's batch size.
    ///
    /// The width is estimated from the footer: each column chunk at its
    /// physical type's width, a byte array at the bytes its values held
    /// before encoding where the writer recorded them (else its
    /// uncompressed size) and a 4-byte offset a row. Restored rows written
    /// to Parquet by a writer that rolls its files at a target size roll
    /// them at a batch boundary, so smaller batches can cut the same rows
    /// into more files, as a smaller session batch size does.
    pub batch_target_bytes: Option<usize>,
    /// The bytes of positions (16 each) each of the restore's three logs
    /// (the positions it removes, and the two lists of those it restores)
    /// holds before it sorts them and spills them to the session's disk
    /// manager, which a restore of more positions than this needs. 32 MiB by
    /// default, as a keyed mutation's
    /// [`position_buffer_bytes`](crate::KeyedMutationOptions::position_buffer_bytes);
    /// at least one position is held.
    pub position_buffer_bytes: usize,
}

impl Default for RestoreOptions {
    fn default() -> Self {
        Self {
            batch_target_bytes: None,
            position_buffer_bytes: crate::KeyedMutationOptions::default().position_buffer_bytes,
        }
    }
}

impl RestoreOptions {
    /// Set [`position_buffer_bytes`](Self::position_buffer_bytes).
    #[must_use]
    pub fn with_position_buffer_bytes(mut self, bytes: usize) -> Self {
        self.position_buffer_bytes = bytes;
        self
    }

    /// Set [`batch_target_bytes`](Self::batch_target_bytes).
    #[must_use]
    pub fn with_batch_target_bytes(mut self, bytes: usize) -> Self {
        self.batch_target_bytes = Some(bytes);
        self
    }
}

/// What [`DuckLakeTable::restore_rows_to`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RestoreResult {
    /// The snapshot the restore committed, or `None` when the table's rows
    /// already equalled its rows at the mark and nothing was committed.
    pub snapshot_id: Option<i64>,
    /// Rows live at the head that were not live at the mark, now removed.
    pub rows_removed: u64,
    /// Rows live at the mark that were not live at the head, now inserted
    /// again with their row ids.
    pub rows_restored: u64,
    /// Data files the restore ended: those added since the mark, and any file
    /// whose remaining rows it deleted.
    pub files_ended: usize,
}

impl DuckLakeTable {
    /// Restore this table's rows to their state at `snapshot`, keeping each
    /// restored row's `rowid`, in one new snapshot; see the
    /// [`restore`](crate::restore) module docs.
    ///
    /// Errors:
    ///
    /// - [`DuckLakeError::InvalidConfig`] when the table was not opened from a
    ///   writable catalog, `snapshot` is not before the snapshot the table was
    ///   opened at, or the table does not exist at `snapshot`;
    /// - [`DuckLakeError::InvalidSnapshot`] when `snapshot` is not in the
    ///   catalog: it has expired (or was never one of this catalog's), so the
    ///   rows it read may be gone;
    /// - [`DuckLakeError::Unsupported`] when the writer does not stage row
    ///   mutations (single-catalog PostgreSQL), the table's columns changed
    ///   since `snapshot` other than by added columns and lossless widenings
    ///   (see [Column changes](crate::restore#column-changes)), or its
    ///   partition spec changed since `snapshot`;
    /// - [`DuckLakeError::Conflict`] when the table's rows changed since the
    ///   snapshot it was opened at; a PostgreSQL commit guard that refuses
    ///   it fails it with `CommitRefused`.
    ///
    /// None of these refusals commits anything.
    pub async fn restore_rows_to(
        &self,
        state: &dyn Session,
        snapshot: i64,
    ) -> crate::Result<RestoreResult> {
        self.restore_rows_to_with(state, snapshot, RestoreOptions::default())
            .await
    }

    /// [`Self::restore_rows_to`] under `options`, which change how the
    /// restore reads, not what it writes.
    pub async fn restore_rows_to_with(
        &self,
        state: &dyn Session,
        snapshot: i64,
        options: RestoreOptions,
    ) -> crate::Result<RestoreResult> {
        let context = RestoreContext::new(self, state, snapshot, options)?;
        // Each step's state lives on the heap, keeping this future small for
        // a caller that awaits it inside its own.
        let diff = Box::pin(context.diff(state)).await?;
        // An expiry commits no snapshot, so the commit's checks cannot see
        // one: the mark surviving the diff's catalog reads shows they read it
        // whole. A data file cleaned up since fails the read of its rows.
        mark_survives(self, snapshot)?;
        if diff.rows_removed == 0 && diff.rows_restored == 0 {
            return Ok(RestoreResult::default());
        }
        Box::pin(context.commit(state, diff)).await
    }
}

/// Refuses a restore to `snapshot` when it is not in the catalog: it has
/// expired, or was never one of its snapshots.
fn mark_survives(head: &DuckLakeTable, snapshot: i64) -> crate::Result<()> {
    if head
        .provider()
        .snapshot_ids_between(snapshot, snapshot)?
        .is_empty()
    {
        return Err(DuckLakeError::InvalidSnapshot(format!(
            "restore of '{}': snapshot {snapshot} is not in the catalog; it has expired or was \
             never one of its snapshots, and the rows it read may be gone",
            head.table_name()
        )));
    }
    Ok(())
}

/// What a restore works with, resolved and checked once.
struct RestoreContext<'a> {
    head: &'a DuckLakeTable,
    /// The table at the mark.
    mark: DuckLakeTable,
    table_writer: DuckLakeTableWriter,
    schema_name: String,
    /// The table's columns at the head, which restored rows are written in.
    physical_schema: SchemaRef,
    /// The table's scoped `data_inlining_row_limit`.
    inline_limit: usize,
    concurrency: usize,
    options: RestoreOptions,
}

/// One data file's rows (as read at the mark) the restore inserts again; its
/// positions are in one of the diff's logs.
struct RestoredFile {
    file: DuckLakeTableFile,
    /// Whether the logged positions are the file's rows not restored, every
    /// other being restored, rather than the rows restored: the smaller of
    /// the two, so a large file restored whole costs no list of its rows.
    all_but: bool,
}

/// Positions of a data file, sorted and distinct, held as the smaller list
/// (see [`RestoredFile::all_but`]), with their bytes in the session's pool.
struct Positions {
    all_but: bool,
    sorted: Vec<i64>,
    _reservation: MemoryReservation,
}

impl Positions {
    fn contains(&self, position: i64) -> bool {
        self.sorted.binary_search(&position).is_ok() != self.all_but
    }
}

/// How many of `rows` positions `removed` leaves.
fn remaining(rows: i64, removed: &HashSet<i64>) -> u64 {
    let gone = removed
        .iter()
        .filter(|pos| (0..rows).contains(*pos))
        .count();
    (rows.max(0) as u64).saturating_sub(gone as u64)
}

/// What a restore reads from the catalog, in one consistent read.
struct RestoreReads {
    head_files: Vec<DuckLakeTableFile>,
    mark_files: Vec<DuckLakeTableFile>,
    head_inlined: HashMap<i64, HashSet<i64>>,
    mark_inlined: HashMap<i64, HashSet<i64>>,
    head_rows: Vec<crate::metadata_provider::DuckLakeInlinedData>,
    head_rows_at_mark: Vec<crate::metadata_provider::DuckLakeInlinedData>,
}

/// The rows a restore removes and inserts again. The positions of data files
/// are logged, spilling to the session's disk manager, rather than held: a
/// restore of many rows holds a bounded part of them at a time.
struct RestoreDiff {
    ended: Vec<DroppedDataFile>,
    /// The positions removed, by data file, each live at the head.
    removed: PositionLog,
    /// The data files `removed` holds positions of, by id.
    removed_files: HashMap<i64, DuckLakeTableFile>,
    removed_inlined: Vec<InlinedRowRef>,
    rows_removed: u64,
    /// In catalog order.
    restored: Vec<RestoredFile>,
    /// The positions of the files of `restored` that restore them.
    restored_only: PositionLog,
    /// The positions of the files of `restored` (`all_but`) that do not.
    restored_all_but: PositionLog,
    /// Inlined rows to insert again, `[physical columns..., rowid]`.
    restored_inlined: Vec<RecordBatch>,
    rows_restored: u64,
}

/// A data file at the mark, whether its positions are its rows not restored,
/// its positions (sorted and distinct), and the rows restored.
type RestoredPart = (DuckLakeTableFile, bool, Vec<i64>, u64);

/// One data file's part of the diff, with the bytes its positions hold in
/// the session's pool until they are logged.
enum FileDiff {
    Ended(DroppedDataFile, u64),
    Changed {
        /// The file and its removed positions, sorted and distinct.
        removed: Option<Box<(DuckLakeTableFile, Vec<i64>)>>,
        /// What it restores.
        restored: Option<Box<RestoredPart>>,
        _held: MemoryReservation,
    },
}

/// Take `bytes` for a data file's comparison from the session's pool through
/// `reservation`, refusing it as the pool refuses.
fn charge(reservation: &MemoryReservation, bytes: usize) -> DataFusionResult<()> {
    reservation.try_grow(bytes).map_err(|error| {
        error.context(
            "a restore could not hold a data file's deletions as it compares the snapshots: \
             the session's memory pool has no room for them",
        )
    })
}

/// The bytes a hash table of `capacity` entries of `entry` bytes takes: the
/// entries and a control byte each.
fn map_bytes(capacity: usize, entry: usize) -> usize {
    capacity.saturating_mul(entry + 1)
}

/// The bytes a data file's delete map, as read, takes.
fn entries_bytes(entries: &HashMap<i64, Option<i64>>) -> usize {
    map_bytes(
        entries.capacity(),
        std::mem::size_of::<(i64, Option<i64>)>(),
    )
}

/// The bytes a set of positions takes.
fn set_bytes(set: &HashSet<i64>) -> usize {
    map_bytes(set.capacity(), std::mem::size_of::<i64>())
}

/// `set` as a sorted list.
fn sorted(set: &HashSet<i64>) -> Vec<i64> {
    let mut list: Vec<i64> = set.iter().copied().collect();
    list.sort_unstable();
    list
}

impl<'a> RestoreContext<'a> {
    fn new(
        head: &'a DuckLakeTable,
        state: &dyn Session,
        snapshot: i64,
        options: RestoreOptions,
    ) -> crate::Result<Self> {
        let name = head.table_name();
        let writer = head.writer().cloned().ok_or_else(|| {
            DuckLakeError::InvalidConfig(format!(
                "restore of '{name}': the table was not opened from a writable catalog"
            ))
        })?;
        if !writer.supports_inlined_row_mutations() {
            return Err(DuckLakeError::Unsupported(
                "restoring rows needs a writer that stages row mutations (SQLite, DuckDB, \
                 MySQL or multi-catalog PostgreSQL)"
                    .to_string(),
            ));
        }
        let schema_name = head
            .schema_name()
            .ok_or_else(|| {
                DuckLakeError::InvalidConfig(format!(
                    "restore of '{name}': the table has no schema name"
                ))
            })?
            .to_string();
        let base = head.snapshot_id();
        if snapshot >= base {
            return Err(DuckLakeError::InvalidConfig(format!(
                "restore of '{name}': snapshot {snapshot} is not before snapshot {base}, the \
                 one the table was read at"
            )));
        }
        let provider = head.provider();
        mark_survives(head, snapshot)?;
        if provider
            .get_table_structure(head.table_id(), snapshot)?
            .is_empty()
        {
            return Err(DuckLakeError::InvalidConfig(format!(
                "restore of '{name}': the table does not exist at snapshot {snapshot}"
            )));
        }
        let mark = DuckLakeTable::new(
            head.table_id(),
            name,
            Arc::clone(provider),
            snapshot,
            Arc::clone(head.object_store_url()),
            head.table_path().to_string(),
        )?;
        if let Some(change) = column_change(mark.table_columns(), head.table_columns())? {
            return Err(DuckLakeError::Unsupported(format!(
                "restore of '{name}': its columns changed since snapshot {snapshot}: {change}"
            )));
        }
        let physical_schema = head.physical_schema();
        let partition_id = |at: i64| -> crate::Result<Option<i64>> {
            Ok(provider
                .get_partition_spec(head.table_id(), at)?
                .map(|spec| spec.partition_id))
        };
        if partition_id(snapshot)? != partition_id(base)? {
            return Err(DuckLakeError::Unsupported(format!(
                "restore of '{name}': its partition spec changed since snapshot {snapshot}"
            )));
        }
        let object_store = state
            .runtime_env()
            .object_store(head.object_store_url().as_ref())
            .map_err(|e| DuckLakeError::Internal(e.to_string()))?;
        let table_writer =
            DuckLakeTableWriter::new(writer, object_store)?.with_options(head.write_options());
        let inline_limit = table_writer.table_data_inlining_row_limit(&schema_name, name)?;
        Ok(Self {
            head,
            mark,
            table_writer,
            schema_name,
            physical_schema,
            inline_limit,
            concurrency: state.config().target_partitions().max(1),
            options,
        })
    }

    /// The rows the restore removes and inserts again. The data files are
    /// compared `concurrency` at a time, each file's positions logged as its
    /// comparison ends.
    async fn diff(&self, state: &dyn Session) -> crate::Result<RestoreDiff> {
        let head = self.head;
        let mark = &self.mark;
        // Both snapshots' files, inlined deletions and inlined rows, read in
        // one consistent read of the catalog (`DuckLakeTable::read_consistently`).
        let reads = head.read_consistently(|head_read| {
            let mark_read = if Arc::ptr_eq(head_read.provider(), head.provider()) {
                mark.clone()
            } else {
                mark.with_metadata_provider(Arc::clone(head_read.provider()))
            };
            Ok::<_, DuckLakeError>(RestoreReads {
                head_files: head_read.files()?,
                mark_files: mark_read.files()?,
                head_inlined: head_read.inlined_deletes_by_file().map_err(from_df)?,
                mark_inlined: mark_read.inlined_deletes_by_file().map_err(from_df)?,
                head_rows: head_read.inlined_data_with_row_ids()?,
                head_rows_at_mark: head_read.inlined_data_with_row_ids_at(mark.snapshot_id())?,
            })
        })?;
        let RestoreReads {
            head_files,
            mark_files,
            head_inlined,
            mark_inlined,
            head_rows,
            head_rows_at_mark,
        } = reads;
        let mut mark_files: HashMap<i64, DuckLakeTableFile> = mark_files
            .into_iter()
            .map(|file| (file.data_file_id, file))
            .collect();
        let pool = Arc::clone(&state.runtime_env().memory_pool);
        let reservation = || MemoryConsumer::new("restore comparison").register(&pool);

        let mut pending: Vec<BoxFuture<'_, DataFusionResult<FileDiff>>> = Vec::new();
        for file in head_files {
            let at_mark = mark_files.remove(&file.data_file_id);
            let head_inlined = head_inlined.get(&file.data_file_id);
            let mark_inlined = mark_inlined.get(&file.data_file_id);
            let held = reservation();
            pending.push(Box::pin(async move {
                match at_mark {
                    None => {
                        added_file(head, state, file, head_inlined, self.inline_limit, held).await
                    },
                    Some(at_mark) => {
                        shared_file(
                            head,
                            mark,
                            state,
                            file,
                            at_mark,
                            head_inlined,
                            mark_inlined,
                            held,
                        )
                        .await
                    },
                }
            }));
        }
        for file in mark_files.into_values() {
            let mark_inlined = mark_inlined.get(&file.data_file_id);
            let held = reservation();
            pending.push(Box::pin(async move {
                let removed = removed_at(mark, state, &file, mark_inlined, None).await?;
                charge(&held, set_bytes(&removed))?;
                let rows = remaining(row_count(mark, state, &file).await?, &removed);
                let all_but = sorted(&removed);
                drop(removed);
                Ok(FileDiff::Changed {
                    removed: None,
                    restored: (rows > 0).then(|| Box::new((file, true, all_but, rows))),
                    _held: held,
                })
            }));
        }

        let mut diff = RestoreDiff {
            ended: Vec::new(),
            removed: spilling_position_log(state, self.options.position_buffer_bytes),
            removed_files: HashMap::new(),
            removed_inlined: Vec::new(),
            rows_removed: 0,
            restored: Vec::new(),
            restored_only: spilling_position_log(state, self.options.position_buffer_bytes),
            restored_all_but: spilling_position_log(state, self.options.position_buffer_bytes),
            restored_inlined: Vec::new(),
            rows_restored: 0,
        };
        // Each file's positions are logged as its comparison ends, so only
        // the files being compared hold theirs.
        let mut files = stream::iter(pending).buffer_unordered(self.concurrency);
        while let Some(file) = files.next().await {
            match file.map_err(from_df)? {
                FileDiff::Ended(ended, rows) => {
                    diff.rows_removed += rows;
                    diff.ended.push(ended);
                },
                FileDiff::Changed {
                    removed,
                    restored,
                    _held,
                } => {
                    if let Some(removed) = removed {
                        let (file, positions) = *removed;
                        diff.rows_removed += positions.len() as u64;
                        diff.removed
                            .append(file.data_file_id, positions)
                            .await
                            .map_err(from_df)?;
                        diff.removed_files.insert(file.data_file_id, file);
                    }
                    if let Some(restored) = restored {
                        let (file, all_but, positions, rows) = *restored;
                        diff.rows_restored += rows;
                        let log = if all_but {
                            &mut diff.restored_all_but
                        } else {
                            &mut diff.restored_only
                        };
                        log.append(file.data_file_id, positions)
                            .await
                            .map_err(from_df)?;
                        diff.restored.push(RestoredFile {
                            file,
                            all_but,
                        });
                    }
                },
            }
        }
        drop(files);
        // In catalog order, whatever order the comparisons finished in.
        diff.ended.sort_by_key(|ended| ended.data_file_id);
        diff.restored.sort_by_key(|file| file.file.data_file_id);

        // An inlined row version is the same version at both snapshots exactly
        // when its table, row id and begin snapshot agree: an update ends a
        // version and inserts its successor with the same row id.
        let mut at_head = HashSet::new();
        for rows in head_rows {
            check_aligned(&rows)?;
            for (row_id, begin) in rows.row_ids.iter().zip(&rows.begin_snapshots) {
                at_head.insert((rows.table_name.clone(), *row_id, *begin));
                if *begin > mark.snapshot_id() {
                    diff.removed_inlined.push(InlinedRowRef {
                        table_name: rows.table_name.clone(),
                        row_id: *row_id,
                    });
                }
            }
        }
        diff.rows_removed += diff.removed_inlined.len() as u64;
        let out_schema = rewrite_output_schema(&self.physical_schema);
        // Read in the head's columns, as the head reads them.
        for rows in head_rows_at_mark {
            check_aligned(&rows)?;
            let keep = BooleanArray::from(
                rows.row_ids
                    .iter()
                    .zip(&rows.begin_snapshots)
                    .map(|(row_id, begin)| {
                        !at_head.contains(&(rows.table_name.clone(), *row_id, *begin))
                    })
                    .collect::<Vec<_>>(),
            );
            if keep.true_count() == 0 {
                continue;
            }
            let Some((batch, _)) = head.apply_update_to_inlined(&rows, None, &[])? else {
                continue;
            };
            let kept = arrow::compute::filter_record_batch(&batch, &keep)?;
            diff.rows_restored += kept.num_rows() as u64;
            diff.restored_inlined.push(RecordBatch::try_new(
                Arc::clone(&out_schema),
                kept.columns().to_vec(),
            )?);
        }
        Ok(diff)
    }

    /// Commit `diff` in one snapshot based on the table's.
    async fn commit(&self, state: &dyn Session, diff: RestoreDiff) -> crate::Result<RestoreResult> {
        let RestoreDiff {
            ended,
            removed,
            removed_files,
            removed_inlined,
            rows_removed,
            restored,
            restored_only,
            restored_all_but,
            restored_inlined,
            rows_restored,
        } = diff;
        let head = self.head;
        let base_snapshot = head.snapshot_id();
        let table_name = head.table_name();
        let (data, row_ids) = Box::pin(self.stage_restored(
            state,
            restored,
            [restored_only, restored_all_but],
            restored_inlined,
            rows_restored,
        ))
        .await?;
        let data_files = |data: &StagedTableData| match data {
            StagedTableData::Files(files) => files
                .iter()
                .map(|file| (file.path.clone(), file.path_is_relative))
                .collect(),
            _ => Vec::new(),
        };

        // Each file's removed rows are deleted as official's
        // `DuckLakeDelete::FlushDelete` deletes them, one file at a time read
        // back from the log, as a keyed mutation records its deletions.
        let recorded = match record_positions(head, state, removed, &removed_files).await {
            Ok(recorded) => recorded,
            Err(error) => {
                self.table_writer
                    .remove_unstaged(&self.schema_name, table_name, data_files(&data))
                    .await;
                return Err(error);
            },
        };
        // What the deletions keep stays charged until the commit.
        let Recorded {
            deletions: mut recorded_deletions,
            failure,
            held: _held,
            ..
        } = recorded;
        if let Some(error) = failure {
            let mut written = data_files(&data);
            written.extend(
                recorded_deletions
                    .positional
                    .iter()
                    .map(|entry| &entry.delete)
                    .chain(
                        recorded_deletions
                            .rewritten
                            .iter()
                            .map(|rewritten| &rewritten.entry.delete.delete),
                    )
                    .map(|delete| (delete.path.clone(), delete.path_is_relative)),
            );
            self.table_writer
                .remove_unstaged(&self.schema_name, table_name, written)
                .await;
            return Err(error);
        }
        // In catalog order, whatever order the files were recorded in.
        recorded_deletions
            .positional
            .sort_by_key(|entry| entry.data_file_id);
        recorded_deletions
            .rewritten
            .sort_by_key(|rewritten| rewritten.entry.data_file_id);
        recorded_deletions
            .inlined
            .sort_by_key(|inlined| inlined.data_file_id);
        recorded_deletions
            .dropped
            .sort_by_key(|dropped| dropped.data_file_id);
        let mut deletions = recorded_deletions;
        deletions.dropped.extend(ended);
        let files_ended = deletions.dropped.len();

        let mut transaction = self.table_writer.transaction();
        transaction
            .stage_row_mutation(
                &self.schema_name,
                table_name,
                head.table_id(),
                head.column_ids(),
                self.physical_schema.as_ref(),
                base_snapshot,
                data,
                row_ids,
                Vec::new(),
                deletions.positional,
                deletions.rewritten,
                removed_inlined,
                deletions.inlined,
                deletions.dropped,
            )
            .await?;
        // Any commit to the table since its snapshot aborts the restore: the
        // rows it leaves are the mark's only if the head it compared against
        // is still the head. An `UPDATE`'s checks alone would admit a
        // concurrent insert, a second restore re-inserting the same rows, or a
        // rewrite whose new files begin before the snapshot.
        transaction.make_last_write_exclusive();
        let snapshot_id = transaction
            .commit()
            .await?
            .first()
            .map(|result| result.snapshot_id);
        Ok(RestoreResult {
            snapshot_id,
            rows_removed,
            rows_restored,
            files_ended,
        })
    }

    /// The restored rows as staged data: inlined with their row ids when they
    /// number at most the limit and the backend inlines them, else written to
    /// Parquet files that embed their row ids, streamed file by file. Each
    /// file's positions are read back from `logs` (its restored positions,
    /// then its positions not restored) as its rows are read.
    async fn stage_restored(
        &self,
        state: &dyn Session,
        restored: Vec<RestoredFile>,
        logs: [PositionLog; 2],
        restored_inlined: Vec<RecordBatch>,
        rows: u64,
    ) -> crate::Result<(StagedTableData, Option<Vec<i64>>)> {
        if rows == 0 {
            return Ok((StagedTableData::None, None));
        }
        let head = self.head;
        let table_name = head.table_name();
        let [only, all_but] = logs;
        let cursors = [
            LogCursor::new(only.into_merged().await.map_err(from_df)?),
            LogCursor::new(all_but.into_merged().await.map_err(from_df)?),
        ];
        let files = stream::unfold(
            (restored.into_iter(), cursors),
            move |(mut files, mut cursors)| async move {
                let file = files.next()?;
                let cursor = &mut cursors[usize::from(file.all_but)];
                let read = cursor.take(file.file.data_file_id).await;
                Some((
                    read.map(|(sorted, reservation)| {
                        (
                            file.file,
                            Positions {
                                all_but: file.all_but,
                                sorted,
                                _reservation: reservation,
                            },
                        )
                    }),
                    (files, cursors),
                ))
            },
        );
        let batch_target_bytes = self.options.batch_target_bytes;
        let source = files
            .map(move |file| match file {
                Ok((file, positions)) => {
                    file_rows(head, state, file, positions, batch_target_bytes)
                },
                Err(error) => stream::once(async move { Err(error) }).boxed(),
            })
            .flatten()
            .chain(stream::iter(restored_inlined.into_iter().map(Ok)))
            .boxed();
        if self.inline_limit > 0 && rows <= self.inline_limit as u64 {
            let batches: Vec<RecordBatch> = source.try_collect().await.map_err(from_df)?;
            let width = self.physical_schema.fields().len();
            let new_versions = batches
                .iter()
                .map(|batch| {
                    RecordBatch::try_new(
                        Arc::clone(&self.physical_schema),
                        batch.columns()[..width].to_vec(),
                    )
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if self.table_writer.should_inline(
                &self.schema_name,
                table_name,
                rows as usize,
                self.physical_schema.as_ref(),
                &new_versions,
            )? {
                let row_ids = batches
                    .iter()
                    .flat_map(|batch| row_ids_of(batch).to_vec())
                    .collect();
                return Ok((StagedTableData::Inlined(new_versions), Some(row_ids)));
            }
            let files = crate::update_exec::write_rewritten_stream(
                self.restored_files_session()?,
                stream::iter(batches.into_iter().map(Ok)),
            )
            .await
            .map_err(from_df)?;
            return Ok((StagedTableData::Files(files), None));
        }
        let files =
            crate::update_exec::write_rewritten_stream(self.restored_files_session()?, source)
                .await
                .map_err(from_df)?;
        Ok((StagedTableData::Files(files), None))
    }

    /// A session writing restored rows to Parquet files that embed their row
    /// ids, rolling over at the target file size, based on the table's
    /// snapshot.
    fn restored_files_session(&self) -> crate::Result<crate::table_writer::TableWriteSession> {
        Ok(self
            .table_writer
            .begin_rolling_write_with_embedded_rowid(
                &self.schema_name,
                self.head.table_name(),
                self.physical_schema.as_ref(),
                crate::metadata_writer::WriteMode::Append,
            )?
            .with_base_snapshot_id(self.head.snapshot_id()))
    }
}

/// A merged position log read file by file, in order of file id.
struct LogCursor {
    merged: MergedPositions,
    /// The next file read and not yet taken.
    next: Option<FilePositions>,
    done: bool,
}

impl LogCursor {
    fn new(merged: MergedPositions) -> Self {
        Self {
            merged,
            next: None,
            done: false,
        }
    }

    /// The positions logged of data file `id`, with their reservation; none
    /// when it has none. Files are taken in order of id.
    async fn take(&mut self, id: i64) -> DataFusionResult<(Vec<i64>, MemoryReservation)> {
        loop {
            match &self.next {
                Some(next) if next.data_file_id == id => {
                    let next = self.next.take().expect("matched above");
                    return Ok((next.positions, next.reservation));
                },
                Some(next) if next.data_file_id > id => break,
                _ if self.done => break,
                _ => {},
            }
            match self.merged.next_file(None).await? {
                NextFile::File(file) => self.next = Some(file),
                // Nothing else of the restore's is in flight to give memory
                // back.
                NextFile::Refused(_, error) => return Err(error),
                NextFile::Done => self.done = true,
            }
        }
        Ok((Vec::new(), self.merged.empty_reservation()))
    }
}

/// A head file not live at the mark: all its live rows are removed, as
/// official's `DELETE` removes every row of a file
/// (`DuckLakeDelete::FlushDelete`). A file without a delete file is ended
/// whole, by metadata only. One with a delete file has at most the scoped
/// `inline_limit` of them recorded in `ducklake_inlined_delete_<table_id>`,
/// and is ended whole when they are more. A file with deletions already in
/// `ducklake_inlined_delete_<table_id>` is never ended, as official does not
/// count them towards its rows deleted; its live rows are deleted as a
/// `DELETE` deletes them. What the comparison holds is taken from the
/// session's pool through `held`.
async fn added_file(
    head: &DuckLakeTable,
    state: &dyn Session,
    file: DuckLakeTableFile,
    inlined: Option<&HashSet<i64>>,
    inline_limit: usize,
    held: MemoryReservation,
) -> DataFusionResult<FileDiff> {
    let existing = match &file.delete_file {
        Some(delete_file) => head.read_delete_file_entries(state, delete_file).await?,
        None => HashMap::new(),
    };
    charge(&held, entries_bytes(&existing))?;
    let removed = removed_at(head, state, &file, inlined, Some(&existing)).await?;
    drop(existing);
    charge(&held, set_bytes(&removed))?;
    let rows = row_count(head, state, &file).await?;
    let live = remaining(rows, &removed);
    if live == 0 {
        return Ok(FileDiff::Changed {
            removed: None,
            restored: None,
            _held: held,
        });
    }
    let inlines = file.delete_file_id.is_some() && inline_limit > 0 && live <= inline_limit as u64;
    if inlines || inlined.is_some_and(|inlined| !inlined.is_empty()) {
        charge(&held, live as usize * std::mem::size_of::<i64>())?;
        let positions: Vec<i64> = (0..rows).filter(|pos| !removed.contains(pos)).collect();
        return Ok(FileDiff::Changed {
            removed: Some(Box::new((file, positions))),
            restored: None,
            _held: held,
        });
    }
    Ok(FileDiff::Ended(
        DroppedDataFile {
            data_file_id: file.data_file_id,
            expected_delete_file: file.delete_file_id,
        },
        live,
    ))
}

/// A file live at both snapshots: the positions live at the head but not at
/// the mark are removed, those live at the mark but not at the head restored.
/// What the comparison holds is taken from the session's pool through `held`.
#[allow(clippy::too_many_arguments)]
async fn shared_file(
    head: &DuckLakeTable,
    mark: &DuckLakeTable,
    state: &dyn Session,
    file: DuckLakeTableFile,
    at_mark: DuckLakeTableFile,
    head_inlined: Option<&HashSet<i64>>,
    mark_inlined: Option<&HashSet<i64>>,
    held: MemoryReservation,
) -> DataFusionResult<FileDiff> {
    let existing = match &file.delete_file {
        Some(delete_file) => head.read_delete_file_entries(state, delete_file).await?,
        None => HashMap::new(),
    };
    charge(&held, entries_bytes(&existing))?;
    let removed_at_head = removed_at(head, state, &file, head_inlined, Some(&existing)).await?;
    charge(&held, set_bytes(&removed_at_head))?;
    // The same delete file at both snapshots dates each position it records,
    // so the mark's set needs no second read.
    let same_delete_file =
        file.delete_file_id.is_some() && file.delete_file_id == at_mark.delete_file_id;
    let removed_at_mark = removed_at(
        mark,
        state,
        &at_mark,
        mark_inlined,
        same_delete_file.then_some(&existing),
    )
    .await?;
    drop(existing);
    charge(&held, set_bytes(&removed_at_mark))?;
    let rows = row_count(head, state, &file).await?;
    let mut removed: Vec<i64> = removed_at_mark
        .difference(&removed_at_head)
        .copied()
        .filter(|pos| (0..rows).contains(pos))
        .collect();
    removed.sort_unstable();
    let mut restored: Vec<i64> = removed_at_head
        .difference(&removed_at_mark)
        .copied()
        .filter(|pos| (0..rows).contains(pos))
        .collect();
    restored.sort_unstable();
    charge(
        &held,
        (removed.capacity() + restored.capacity()) * std::mem::size_of::<i64>(),
    )?;
    let restored_rows = restored.len() as u64;
    Ok(FileDiff::Changed {
        removed: (!removed.is_empty()).then(|| Box::new((file, removed))),
        restored: (!restored.is_empty())
            .then(|| Box::new((at_mark, false, restored, restored_rows))),
        _held: held,
    })
}

/// The positions of `file` holding no live row at `table`'s snapshot: those its
/// delete file (as `entries`, when already read) and `inlined` deletions
/// remove as of the snapshot, and those a partial file holds from after it.
async fn removed_at(
    table: &DuckLakeTable,
    state: &dyn Session,
    file: &DuckLakeTableFile,
    inlined: Option<&HashSet<i64>>,
    entries: Option<&HashMap<i64, Option<i64>>>,
) -> DataFusionResult<HashSet<i64>> {
    let mut removed = match entries {
        // A position the file records no snapshot for was deleted at the
        // file's own `begin_snapshot`, which a live file's is not after.
        Some(entries) => {
            let mut removed: HashSet<i64> = entries
                .iter()
                .filter(|(_, snapshot)| snapshot.is_none_or(|s| s <= table.snapshot_id()))
                .map(|(position, _)| *position)
                .collect();
            removed.extend(inlined.into_iter().flatten());
            removed
        },
        None => {
            table
                .deleted_positions_at_snapshot(state, file, inlined)
                .await?
        },
    };
    removed.extend(table.positions_inserted_later(state, file).await?);
    Ok(removed)
}

/// The number of rows `file` holds, from the catalog or else its footer.
async fn row_count(
    table: &DuckLakeTable,
    state: &dyn Session,
    file: &DuckLakeTableFile,
) -> DataFusionResult<i64> {
    match file.max_row_count {
        Some(rows) => Ok(rows),
        None => table.data_file_row_count(state, &file.file).await,
    }
}

/// The rows of `file` at `positions`, read in `table`'s columns as
/// `[physical columns..., rowid]` with each row's `rowid`, its delete files
/// not applied: the positions include rows deleted since. `file` need not be
/// live at `table`'s snapshot. The positions are held until the stream ends.
/// With `batch_target_bytes`, the file is read in batches of about that many
/// bytes ([`file_batch_rows`]); without it, of the session's batch size.
fn file_rows<'a>(
    table: &'a DuckLakeTable,
    state: &'a dyn Session,
    file: DuckLakeTableFile,
    positions: Positions,
    batch_target_bytes: Option<usize>,
) -> BoxStream<'a, DataFusionResult<RecordBatch>> {
    let physical_schema = table.physical_schema();
    let out_schema = rewrite_output_schema(&physical_schema);
    let positions = Arc::new(positions);
    stream::once(async move {
        let mut unmasked = file;
        unmasked.delete_file = None;
        unmasked.delete_file_id = None;
        let scan = table
            .build_update_scan_with_snapshot(state, &unmasked, false, None, None)
            .await?;
        let context = match batch_target_bytes {
            Some(target) => {
                let rows = file_batch_rows(table, state, &unmasked, target).await?;
                with_batch_size(state, rows)
            },
            None => state.task_ctx(),
        };
        let rows = datafusion::physical_plan::execute_stream(Arc::clone(&scan.scan), context)?;
        Ok::<_, DataFusionError>(
            rows.map(move |batch| {
                let Some(rewritten) = rewrite_scanned_batch(
                    &physical_schema,
                    &out_schema,
                    &scan,
                    &batch?,
                    None,
                    &[],
                )?
                else {
                    return Ok(None);
                };
                let keep = BooleanArray::from(
                    rewritten
                        .positions
                        .iter()
                        .map(|position| positions.contains(*position))
                        .collect::<Vec<_>>(),
                );
                let kept = arrow::compute::filter_record_batch(&rewritten.batch, &keep)?;
                Ok((kept.num_rows() > 0).then_some(kept))
            })
            .try_filter_map(|batch| futures::future::ready(Ok(batch))),
        )
    })
    .try_flatten()
    .boxed()
}

/// The rows of `file` that take about `target` bytes, by the widest row its
/// footer records: at least one, at most the session's batch size.
async fn file_batch_rows(
    table: &DuckLakeTable,
    state: &dyn Session,
    file: &DuckLakeTableFile,
    target: usize,
) -> DataFusionResult<usize> {
    let session = state.config().batch_size().max(1);
    let widest = table.data_file_widest_row(state, &file.file).await?;
    if widest == 0 {
        return Ok(session);
    }
    Ok((target / widest).clamp(1, session))
}

/// `state`'s task context, reading batches of `rows` rows.
fn with_batch_size(state: &dyn Session, rows: usize) -> Arc<datafusion::execution::TaskContext> {
    let task = state.task_ctx();
    Arc::new(datafusion::execution::TaskContext::new(
        task.task_id(),
        task.session_id(),
        task.session_config().clone().with_batch_size(rows),
        task.scalar_functions().clone(),
        task.higher_order_functions().clone(),
        task.aggregate_functions().clone(),
        task.window_functions().clone(),
        task.runtime_env(),
    ))
}

/// The trailing `rowid` column of a `[physical columns..., rowid]` batch.
fn row_ids_of(batch: &RecordBatch) -> &[i64] {
    batch
        .column(batch.num_columns() - 1)
        .as_any()
        .downcast_ref::<arrow::array::Int64Array>()
        .expect("rowid column is Int64")
        .values()
}

/// What changed between `at_mark` and `at_head`, the table's columns at the
/// mark and at the head, that a restore cannot carry its rows across, or
/// `None` when every column live at the mark is live at the head under its
/// name, in its type or widened losslessly ([`crate::types::is_promotable`]),
/// and nullable if it was. Columns added since (nullable, or with an initial
/// default), a dropped `NOT NULL` and a changed default are not changes it
/// refuses.
fn column_change(
    at_mark: &[DuckLakeTableColumn],
    at_head: &[DuckLakeTableColumn],
) -> crate::Result<Option<String>> {
    let live_at_mark: HashSet<i64> = at_mark.iter().map(|column| column.column_id).collect();
    // A column added since that is `NOT NULL` with no initial default reads
    // NULL in every restored row.
    for added in at_head
        .iter()
        .filter(|column| !live_at_mark.contains(&column.column_id))
    {
        let defaulted = added
            .initial_default
            .as_deref()
            .is_some_and(|value| !value.eq_ignore_ascii_case("NULL"));
        if !added.is_nullable && !defaulted {
            return Ok(Some(format!(
                "column '{}' was added NOT NULL with no default",
                added.column_name
            )));
        }
    }
    let at_head: HashMap<i64, &DuckLakeTableColumn> = at_head
        .iter()
        .map(|column| (column.column_id, column))
        .collect();
    for was in at_mark {
        let name = &was.column_name;
        let Some(now) = at_head.get(&was.column_id) else {
            return Ok(Some(format!("column '{name}' was dropped")));
        };
        if now.column_name != *name {
            return Ok(Some(format!(
                "column '{name}' was renamed to '{}'",
                now.column_name
            )));
        }
        let (from, to) = (was.data_type()?, now.data_type()?);
        let same_type = was.column_type == now.column_type
            && from == to
            && was.nested_column_ids == now.nested_column_ids
            && was.nested_initial_defaults == now.nested_initial_defaults;
        let widened = !from.is_nested()
            && !to.is_nested()
            && from != to
            && crate::types::is_promotable(&was.column_type, &now.column_type);
        if !same_type && !widened {
            let spell = |column: &DuckLakeTableColumn, data_type: &arrow::datatypes::DataType| {
                if data_type.is_nested() {
                    data_type.to_string()
                } else {
                    column.column_type.clone()
                }
            };
            return Ok(Some(format!(
                "column '{name}' changed type from {} to {}, which is not a lossless widening",
                spell(was, &from),
                spell(now, &to)
            )));
        }
        // A restored row may hold a NULL the column now refuses. A default
        // changes nothing restored: the rows are read as the head reads them.
        if was.is_nullable && !now.is_nullable {
            return Ok(Some(format!("column '{name}' became NOT NULL")));
        }
    }
    Ok(None)
}

fn check_aligned(rows: &crate::metadata_provider::DuckLakeInlinedData) -> crate::Result<()> {
    if rows.begin_snapshots.len() != rows.row_ids.len() {
        return Err(DuckLakeError::Internal(format!(
            "inlined rows of '{}' carry {} begin snapshots for {} row ids",
            rows.table_name,
            rows.begin_snapshots.len(),
            rows.row_ids.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(id: i64, name: &str, column_type: &str) -> DuckLakeTableColumn {
        DuckLakeTableColumn::new(id, name.to_string(), column_type.to_string(), true)
    }

    fn change(at_mark: &[DuckLakeTableColumn], at_head: &[DuckLakeTableColumn]) -> Option<String> {
        column_change(at_mark, at_head).unwrap()
    }

    /// A struct column `s` with fields `a` (id 11) and, when `with_b`, `b`
    /// (id 12), `a` of type `a_type`.
    fn struct_column(a_type: arrow::datatypes::DataType, with_b: bool) -> DuckLakeTableColumn {
        use arrow::datatypes::{DataType, Field};
        let mut fields = vec![Field::new("a", a_type, true)];
        let mut ids = vec![11];
        if with_b {
            fields.push(Field::new("b", DataType::Utf8, true));
            ids.push(12);
        }
        let mut column = column(10, "s", "struct");
        column.data_type = Some(DataType::Struct(fields.into()));
        column.nested_column_ids = ids;
        column
    }

    #[test]
    fn carries_added_columns_and_lossless_widenings() {
        let mark = [
            column(1, "id", "int64"),
            column(2, "i8", "int8"),
            column(3, "i16", "int16"),
            column(4, "u8", "uint8"),
            column(5, "u32", "uint32"),
            column(6, "f", "float32"),
            column(7, "v", "varchar"),
        ];
        assert_eq!(change(&mark, &mark), None);
        let mut head = vec![
            column(1, "id", "int64"),
            column(2, "i8", "int64"),
            column(3, "i16", "int32"),
            column(4, "u8", "uint16"),
            column(5, "u32", "uint64"),
            column(6, "f", "float64"),
            column(7, "v", "varchar"),
        ];
        assert_eq!(change(&mark, &head), None);
        let mut added = column(8, "a", "int32");
        added.initial_default = Some("7".to_string());
        added.is_nullable = false;
        head.push(added);
        head.push(column(9, "b", "varchar"));
        assert_eq!(change(&mark, &head), None);
        let nested = [struct_column(arrow::datatypes::DataType::Int32, false)];
        assert_eq!(change(&nested, &nested), None);

        // A default set, or re-encoded by another writer's widening, and a
        // dropped NOT NULL.
        let mut not_null = column(2, "n", "int32");
        not_null.is_nullable = false;
        let mut defaulted = column(2, "n", "int64");
        defaulted.default_value_type = Some("literal".to_string());
        defaulted.default_value_dialect = Some("duckdb".to_string());
        defaulted.default_value = Some("5".to_string());
        assert_eq!(change(&[not_null], &[defaulted]), None);
    }

    #[test]
    fn refuses_every_other_column_change() {
        let mark = [column(1, "id", "int64"), column(2, "n", "int32")];
        let refused = |head: Vec<DuckLakeTableColumn>, expected: &str| {
            let change = change(&mark, &head).expect("a change the restore refuses");
            assert!(change.contains(expected), "{change}");
        };
        refused(vec![column(1, "id", "int64")], "column 'n' was dropped");
        refused(
            vec![column(1, "id", "int64"), column(3, "n", "int32")],
            "column 'n' was dropped",
        );
        refused(
            vec![column(1, "id", "int64"), column(2, "m", "int32")],
            "column 'n' was renamed to 'm'",
        );
        for narrowed_or_other in ["int16", "int8", "uint32", "uint64", "float64", "varchar"] {
            refused(
                vec![column(1, "id", "int64"), column(2, "n", narrowed_or_other)],
                &format!("from int32 to {narrowed_or_other}"),
            );
        }
        refused(
            vec![column(1, "id", "int32"), column(2, "n", "int32")],
            "column 'id' changed type from int64 to int32",
        );
        let mut not_null = column(2, "n", "int32");
        not_null.is_nullable = false;
        refused(
            vec![column(1, "id", "int64"), not_null],
            "column 'n' became NOT NULL",
        );
        let mut widened_not_null = column(2, "n", "int64");
        widened_not_null.is_nullable = false;
        refused(
            vec![column(1, "id", "int64"), widened_not_null],
            "column 'n' became NOT NULL",
        );
        for initial_default in [None, Some("NULL"), Some("null")] {
            let mut added = column(3, "a", "int32");
            added.is_nullable = false;
            added.initial_default = initial_default.map(str::to_string);
            refused(
                vec![column(1, "id", "int64"), column(2, "n", "int32"), added],
                "column 'a' was added NOT NULL with no default",
            );
        }
    }

    #[test]
    fn refuses_a_nested_column_change() {
        use arrow::datatypes::DataType;
        let mark = [struct_column(DataType::Int32, false)];
        for head in [struct_column(DataType::Int32, true), struct_column(DataType::Int64, false)] {
            let change = change(&mark, &[head]).expect("a nested change");
            assert!(
                change.contains("column 's' changed type from Struct"),
                "{change}"
            );
        }
    }

    /// A narrow file and a wide one, read for a restore with a batch target
    /// of 64 KiB: the narrow file in batches of many rows, the wide one in
    /// batches of a few, each sized from its own footer; and every row read
    /// either way. Guards against one batch size, the widest file's, for
    /// every file.
    #[cfg(all(feature = "write-sqlite", feature = "metadata-sqlite"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn each_file_is_read_in_batches_of_its_own_rows() {
        use crate::MetadataWriter as _;
        use arrow::array::{Int64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use datafusion::catalog::TableProvider as _;
        use datafusion::execution::memory_pool::MemoryConsumer;
        let temp = tempfile::TempDir::new().unwrap();
        let url = format!("sqlite:{}?mode=rwc", temp.path().join("c.db").display());
        let writer = Arc::new(
            crate::SqliteMetadataWriter::new_with_init(&url)
                .await
                .unwrap(),
        );
        writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Utf8, false),
        ]));
        let rows = |ids: std::ops::Range<i64>, width: usize| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(ids.clone())) as _,
                    Arc::new(StringArray::from_iter_values(
                        ids.map(|id| format!("{id:0>width$}")),
                    )),
                ],
            )
            .unwrap()
        };
        let metadata: Arc<dyn crate::MetadataWriter> = writer.clone();
        let table_writer = DuckLakeTableWriter::new(
            metadata,
            Arc::new(object_store::local::LocalFileSystem::new()),
        )
        .unwrap()
        .with_options(&crate::DuckLakeWriteOptions::default().with_data_inlining_row_limit(0));
        table_writer
            .append_table("main", "t", &[rows(0..20_000, 8)])
            .await
            .unwrap();
        table_writer
            .append_table("main", "t", &[rows(20_000..20_200, 10_000)])
            .await
            .unwrap();
        let provider = Arc::new(crate::SqliteMetadataProvider::new(&url).await.unwrap());
        let ctx = datafusion::prelude::SessionContext::new();
        let catalog = crate::DuckLakeCatalog::with_writer(provider, writer).unwrap();
        crate::DuckLakeCatalog::register(&ctx, "lake", catalog);
        let provider = ctx
            .catalog("lake")
            .unwrap()
            .schema("main")
            .unwrap()
            .table("t")
            .await
            .unwrap()
            .unwrap();
        let table = (provider.as_ref() as &dyn std::any::Any)
            .downcast_ref::<DuckLakeTable>()
            .unwrap()
            .clone();
        assert_eq!(table.schema().fields().len(), 2);
        let state = ctx.state();
        let pool = Arc::clone(&state.runtime_env().memory_pool);
        let mut read = Vec::new();
        for file in table.files().unwrap() {
            let mut sizes = Vec::new();
            for target in [None, Some(64 << 10)] {
                let positions = Positions {
                    all_but: true,
                    sorted: Vec::new(),
                    _reservation: MemoryConsumer::new("test").register(&pool),
                };
                let batches: Vec<RecordBatch> =
                    file_rows(&table, &state, file.clone(), positions, target)
                        .try_collect()
                        .await
                        .unwrap();
                let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
                let widest = batches.iter().map(RecordBatch::num_rows).max().unwrap();
                sizes.push((rows, widest));
            }
            read.push(sizes);
        }
        read.sort();
        let session = state.config().batch_size();
        // The wide file: 200 rows of 10 KB, six rows a batch with the target.
        assert_eq!(read[0][0], (200, 200));
        assert_eq!(read[0][1].0, 200);
        assert!(read[0][1].1 <= 6, "{read:?}");
        // The narrow file: 20,000 rows of about 20 bytes, thousands a batch.
        assert_eq!(read[1][0], (20_000, session));
        assert_eq!(read[1][1].0, 20_000);
        assert!(read[1][1].1 >= 2_000, "{read:?}");
    }
}
