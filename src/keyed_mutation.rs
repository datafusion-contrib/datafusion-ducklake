//! Keyed mutations of a table from a staged batch: delete, update or upsert the
//! rows whose key columns equal a staged row's.
//!
//! - [`KeyedMutation::delete_by_keys`] is `DELETE FROM t WHERE (k...) IN
//!   (SELECT k... FROM staged)`;
//! - [`KeyedMutation::update_by_keys`] is `MERGE INTO t USING staged ON k...
//!   WHEN MATCHED THEN UPDATE SET *`: each matched row takes the staged row's
//!   values, matched to the table's columns by name, and keeps its `rowid`;
//! - [`KeyedMutation::upsert_by_keys`] deletes the matched rows and appends
//!   every staged row, with new `rowid`s, in the same snapshot.
//!
//! Matches are found in Parquet files and inlined rows alike, and recorded as
//! official DuckLake's `DELETE` and `UPDATE` record them: a file's deletions
//! within the table's `data_inlining_row_limit` go to
//! `ducklake_inlined_delete_<table_id>`, even when they empty the file; above
//! it, a file they empty is ended and any other gets a delete file. Matched
//! inlined rows are ended. New rows are inlined when the statement
//! writes at most the limit's rows, else written to Parquet. Everything commits
//! in one snapshot, with the conflict checks and retries of a SQL `DELETE` or
//! `UPDATE`
//! ([`DuckLakeWriteTransaction::commit`](crate::DuckLakeWriteTransaction::commit)).
//!
//! A key matches when every key column, found in the staged batch by name, is
//! equal. A staged row with a NULL key matches nothing, as `NULL = NULL` is not
//! true in SQL; an upsert still appends it.
//!
//! # Staged types
//!
//! Staged batches are typed Arrow data, and no value is converted as DuckDB
//! converts text: every staged key and value column (found by name) must have
//! its table column's Arrow type, or a type that widens to it without loss:
//!
//! - a signed integer to a wider signed one; an unsigned integer to a wider
//!   unsigned or signed one; `Float32` to `Float64`;
//! - a decimal to one with at least as many integer digits and at least its
//!   scale;
//! - `Utf8`, `LargeUtf8` and `Utf8View` to one another; `Binary`,
//!   `LargeBinary` and `BinaryView` to one another, and `FixedSizeBinary` to
//!   any of them;
//! - `Date32` and `Date64` to one another, a `Date64` value that is not a
//!   whole day refused; a timestamp to the same time zone at the same or a
//!   finer unit;
//! - a list, struct (the same field names, in order) or map whose children
//!   widen under these rules, field ids and metadata ignored.
//!
//! A staged column may be nullable where the table's is `NOT NULL`; a NULL
//! written there fails the mutation with the `NOT NULL constraint failed`
//! error. Any other type fails it with [`DuckLakeError::InvalidConfig`]
//! (``column `id`: expected Int64, got Utf8``) before anything is written.
//!
//! Keys compare in the table column's type, after widening: exactly, and
//! floats numerically at any depth of a nested key, as DuckDB's `DISTINCT`
//! compares them (`-0.0` equals `0`, and NaN equals NaN).
//!
//! # Cost
//!
//! The methods taking a `Vec<RecordBatch>` hold those batches, as their
//! caller does, and with them an entry for each distinct staged key and the
//! positions the keys match (16 bytes each). They sort no keys (an upsert
//! sorts its rows in memory where an insert does), write no temporary file
//! and need no disk manager, and [`KeyedMutationOptions`] does not apply to
//! them.
//!
//! The `_from` methods ([`KeyedMutation::delete_by_keys_from`],
//! [`KeyedMutation::update_by_keys_from`],
//! [`KeyedMutation::upsert_by_keys_from`], and
//! [`KeyedMutation::delete_rowids_from`], whose staged keys are rowids) read
//! the staged rows from an execution plan as they are needed, and hold a
//! bounded part of them and of the table at a time, whatever their size
//! ([`KeyedMutationOptions`],
//! [`KeyedMutation::memory_bound`]); the rest is on local disk, under the
//! session's disk manager, which they need. The options change neither the
//! rows a mutation matches, deletes, updates or appends, nor how it records
//! them; they do change the order an update writes its new versions in.
//!
//! - The staged keys are sorted, with a sort that spills past
//!   [`sort_memory_bytes`](KeyedMutationOptions::sort_memory_bytes), which
//!   also brings the rows staged with one key together. An update sorts its
//!   staged rows whole; a delete or an upsert only their keys. A sort holds
//!   its widest piece several times over, so a piece of staged rows of more
//!   than an eighth of `sort_memory_bytes` (a single wide row, or a run of
//!   rows much wider than their batch's average, which a batch is cut by)
//!   raises the sort's threshold to eight times the piece.
//! - The sorted keys are matched against the table a chunk of at most
//!   [`key_chunk_bytes`](KeyedMutationOptions::key_chunk_bytes) at a time.
//!   Files are pruned by the catalog statistics of the key columns (each key
//!   column's minimum and maximum in the chunk, and for a single key column
//!   of more than 20 values, up to 64 ranges cut at the widest gaps between
//!   them), so a mutation touching a few keys of a large table reads only the
//!   files whose bounds admit them, and keys in a few far-apart clusters only
//!   the files of those clusters; each remaining file's key columns are read
//!   once per chunk, `concurrency` files at a time
//!   ([`KeyedMutation::with_concurrency`]), skipping the row groups the same
//!   bounds and ranges rule out. An update also reads each such file's
//!   existing deletions (its delete file, whole) once per chunk. The table's
//!   inlined rows are read once per chunk too. With staged keys that fit one
//!   chunk, which the default size makes the common case, every file is read
//!   once. A delete by rowid locates a chunk's ids as
//!   [`DuckLakeTable::locate_rowids`] does instead: a file whose rows take
//!   their `rowid` from position by arithmetic, reading only its deletions
//!   of the rows its range holds; of a file that embeds them, only the row
//!   groups and pages whose `rowid` statistics may hold one of the ids, and
//!   nothing when its footer's bounds hold none. Each file's footer is read
//!   once per table, not per chunk.
//! - The positions matched are logged, spilling past
//!   [`position_buffer_bytes`](KeyedMutationOptions::position_buffer_bytes)
//!   or when the session's memory pool has no room for more, read back
//!   merged at most 32 runs at a time (more are merged into longer runs
//!   first), and recorded one data file at a time once every chunk is
//!   matched, since
//!   how a file's deletions are stored depends on how many of its rows the
//!   whole mutation deletes.
//! - Beyond those bounds, a mutation holds in proportion to the rows it
//!   deletes only: while a data file's deletions are recorded, that file's
//!   matched positions (8 bytes each, and 8 more for each of one row group's
//!   rows while its delete file is written), `concurrency` files at a time;
//!   while a file is matched against a chunk, the batch being matched and
//!   its matching positions until they are logged (a file's positions are
//!   logged a batch at a time, never gathered whole) and, for an update, the
//!   file's existing deletions; until
//!   the commit, for a file that already has a delete file, every deletion of
//!   its replacement (24 bytes each, its earlier ones included), so that the
//!   commit can date them again; and until the commit, each matched inlined
//!   row's id and the name of its inlined table.
//! - All of this but the batches being read and written is taken from the
//!   session's memory pool as it grows, and a refusal fails the mutation
//!   before anything is committed ([`KeyedMutation::memory_bound`] lists
//!   it). `concurrency` files are recorded at once while the pool has room;
//!   past that, fewer.
//! - An update writes each new version as it is matched: chunk after chunk
//!   in key order, and within a chunk in the order the batches of the files
//!   read at once arrive. An upsert reads its staged rows a second time to
//!   append them. Both hold at most the table's `data_inlining_row_limit`
//!   rows, the most that can be inlined, and stream any more to Parquet.
//!
//! # Staged order
//!
//! Where the order of the staged rows matters (which of the rows staged with
//! one key an update takes, and the order an upsert appends its rows in), the
//! rows of a `Vec<RecordBatch>` are in the order of the batches. The rows of
//! a plan are in the order of its partitions, and within a partition in the
//! order the partition returns them, however the partitions are read. A plan
//! is read one partition after another. A plan that holds a
//! `RepartitionExec` would buffer the partitions that are not being read,
//! without bound, so its partitions are read together: the staged order, and
//! so the row an update takes, is the same, but an upsert that does not sort
//! its rows and writes them to Parquet appends them as they arrive. Where a
//! partition's own order is not deterministic (a repartition of several
//! inputs, whose rows interleave as they arrive), neither is the staged
//! order, so the row an update takes from a key staged more than once is not
//! specified.
//!
//! # Example
//!
//! ```no_run
//! # async fn example(
//! #     ctx: &datafusion::prelude::SessionContext,
//! #     table: &datafusion_ducklake::DuckLakeTable,
//! #     staged: Vec<arrow::record_batch::RecordBatch>,
//! # ) -> datafusion_ducklake::Result<()> {
//! let state = ctx.state();
//! let result = table
//!     .keyed_mutation(&["id"])
//!     .upsert_by_keys(&state, staged)
//!     .await?;
//! println!("{} replaced, {} written", result.rows_deleted, result.rows_inserted);
//! # Ok(())
//! # }
//! ```

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BooleanArray, BooleanBuilder, RecordBatch};
use arrow::compute::take;
use arrow::datatypes::{DataType, Schema, SchemaRef};
use arrow::row::{RowConverter, SortField};
use datafusion::catalog::Session;
use datafusion::common::ScalarValue;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion::logical_expr::{ColumnarValue, Operator};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion::physical_plan::ExecutionPlan;
use futures::future::BoxFuture;
use futures::{StreamExt, TryStreamExt};

pub(crate) mod position_log;
pub(crate) mod staged;

use crate::rowid_lookup::bounded;

use crate::DuckLakeError;
use crate::delete_exec::{DeletionTarget, FileDeletions};
use crate::metadata_provider::DuckLakeTableFile;
use crate::metadata_writer::{InlinedRowRef, StagedTableData, WriteMode};
use crate::table::{DuckLakeTable, UpdateSourceScan};
use crate::table_writer::DuckLakeTableWriter;

/// What a keyed mutation did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct KeyedMutationResult {
    /// The snapshot the mutation committed, or `None` when it changed nothing
    /// and committed no snapshot.
    pub snapshot_id: Option<i64>,
    /// Rows deleted: by [`KeyedMutation::delete_by_keys`], or replaced by
    /// [`KeyedMutation::upsert_by_keys`].
    pub rows_deleted: u64,
    /// Rows [`KeyedMutation::update_by_keys`] or
    /// [`DuckLakeTable::update_rowids`] gave new values.
    pub rows_updated: u64,
    /// Rows [`KeyedMutation::upsert_by_keys`] appended.
    pub rows_inserted: u64,
}

/// A keyed mutation of one table, from [`DuckLakeTable::keyed_mutation`].
///
/// See the [module docs](self) for the semantics of each operation. The
/// table must have been opened from a writable catalog
/// ([`DuckLakeCatalog::with_writer`](crate::DuckLakeCatalog::with_writer)), on
/// a writer that stages row mutations (SQLite, DuckDB, MySQL and
/// multi-catalog PostgreSQL); it reads the table at the snapshot it was opened
/// at, and a conflicting commit since aborts the mutation with
/// [`DuckLakeError::Conflict`].
#[derive(Debug)]
pub struct KeyedMutation<'a> {
    table: &'a DuckLakeTable,
    key_columns: Vec<String>,
    concurrency: Option<usize>,
    /// Set for [`DuckLakeTable::delete_positions`],
    /// [`DuckLakeTable::delete_rowids`] and [`DuckLakeTable::update_rowids`],
    /// which name rows without keys.
    by_position: bool,
    options: KeyedMutationOptions,
}

/// How much memory a keyed mutation that reads its staged rows from a plan
/// works in ([`KeyedMutation::delete_by_keys_from`],
/// [`KeyedMutation::update_by_keys_from`],
/// [`KeyedMutation::upsert_by_keys_from`],
/// [`KeyedMutation::delete_rowids_from`]). The methods taking a
/// `Vec<RecordBatch>` hold their rows as their caller does, and take no notice
/// of these.
///
/// The options change neither the rows a mutation matches, deletes, updates or
/// appends, nor how it records them. One thing written does depend on
/// [`key_chunk_bytes`](Self::key_chunk_bytes): an update writes its new
/// versions chunk after chunk, so their order in the files it writes follows
/// the chunks. Official's `UPDATE` orders the rows it writes by no rule
/// either.
///
/// See [`KeyedMutation::memory_bound`] for what the three sizes add up to and
/// the [module docs](self#cost) for how they are used. A size of 0 is refused
/// with [`DuckLakeError::InvalidConfig`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct KeyedMutationOptions {
    /// The bytes past which the sort of the staged keys, and of the appended
    /// rows of an upsert whose insert sorts them, spills to the session's
    /// disk manager. The bytes the sort holds are taken from the session's
    /// memory pool ([`KeyedMutation::memory_bound`]). A [`KeyedMutation::update_by_keys_from`] sorts its staged
    /// rows whole. A piece of staged rows of more than an eighth of this (a
    /// single wide row, or a run of rows much wider than their batch's
    /// average) raises the sort's memory to eight times the piece. A sort
    /// that still does not fit fails with DataFusion's resources-exhausted
    /// error, under a message that names this option. 128 MiB by default.
    pub sort_memory_bytes: usize,
    /// The estimated bytes of staged keys (for an update, staged rows)
    /// matched against the table at a time, with their key set: the sorted
    /// keys are cut into chunks of at most this, and at least one key. Each
    /// chunk reads the files whose statistics admit its keys, so a smaller
    /// value reads a file once per chunk whose key range it overlaps.
    /// 128 MiB by default.
    pub key_chunk_bytes: usize,
    /// The bytes of matched positions (16 each) held before they are sorted
    /// and written to the session's disk manager. 32 MiB by default.
    pub position_buffer_bytes: usize,
}

impl Default for KeyedMutationOptions {
    fn default() -> Self {
        Self {
            sort_memory_bytes: 128 << 20,
            key_chunk_bytes: 128 << 20,
            position_buffer_bytes: 32 << 20,
        }
    }
}

impl KeyedMutationOptions {
    /// Set [`sort_memory_bytes`](Self::sort_memory_bytes).
    #[must_use]
    pub fn with_sort_memory_bytes(mut self, bytes: usize) -> Self {
        self.sort_memory_bytes = bytes;
        self
    }

    /// Set [`key_chunk_bytes`](Self::key_chunk_bytes).
    #[must_use]
    pub fn with_key_chunk_bytes(mut self, bytes: usize) -> Self {
        self.key_chunk_bytes = bytes;
        self
    }

    /// Set [`position_buffer_bytes`](Self::position_buffer_bytes).
    #[must_use]
    pub fn with_position_buffer_bytes(mut self, bytes: usize) -> Self {
        self.position_buffer_bytes = bytes;
        self
    }

    /// How the mutation sorts: spilling past `sort_memory_bytes`, every byte
    /// it holds taken from `state`'s memory pool.
    fn sort_memory(&self, state: &dyn Session) -> staged::SortMemory {
        staged::SortMemory {
            bytes: self.sort_memory_bytes,
            pool: Some(session_pool(state)),
        }
    }

    /// Refuse a size of 0, under which a mutation could hold nothing.
    fn validate(&self) -> crate::Result<()> {
        for (name, bytes) in [
            ("sort_memory_bytes", self.sort_memory_bytes),
            ("key_chunk_bytes", self.key_chunk_bytes),
            ("position_buffer_bytes", self.position_buffer_bytes),
        ] {
            if bytes == 0 {
                return Err(DuckLakeError::InvalidConfig(format!(
                    "KeyedMutationOptions::{name} must be more than 0"
                )));
            }
        }
        Ok(())
    }
}

impl DuckLakeTable {
    /// A keyed mutation of this table on `key_columns` (names of its
    /// columns); see [`KeyedMutation`].
    pub fn keyed_mutation(&self, key_columns: &[&str]) -> KeyedMutation<'_> {
        KeyedMutation {
            table: self,
            key_columns: key_columns.iter().map(|name| (*name).to_string()).collect(),
            concurrency: None,
            by_position: false,
            options: KeyedMutationOptions::default(),
        }
    }

    /// Delete the rows at `positions`, `(data_file_id, physical positions)` of
    /// this table's live data files, in one snapshot, recording them as
    /// official DuckLake's `DELETE` records them (see the
    /// [`keyed_mutation`](crate::keyed_mutation) module docs): a file's
    /// positions that number at most the table's `data_inlining_row_limit` go
    /// to `ducklake_inlined_delete_<table_id>`, even when they are every row of
    /// the file; above the limit, a file they empty is ended, a file with a
    /// live delete file gets a new one carrying every position with its
    /// snapshot, and any other file a delete file of its positions.
    /// Positions already deleted are skipped; a file not live at this table's
    /// snapshot, a file given more than once, or a position past its rows, is
    /// refused with [`DuckLakeError::InvalidConfig`].
    ///
    /// This is the inlining-aware form of writing a delete file
    /// ([`DuckLakeTableWriter::write_delete_file`]) and committing it with
    /// [`MetadataWriter::set_delete_file`](crate::MetadataWriter::set_delete_file).
    pub async fn delete_positions(
        &self,
        state: &dyn Session,
        positions: Vec<(i64, Vec<i64>)>,
    ) -> crate::Result<KeyedMutationResult> {
        self.delete_located(state, positions, Vec::new()).await
    }

    /// Delete the live rows with `row_ids` at this table's snapshot, wherever
    /// they live ([`DuckLakeTable::locate_rowids`]): inlined rows are ended,
    /// Parquet rows deleted as [`Self::delete_positions`] deletes them, in one
    /// snapshot. Ids no live row has are ignored.
    pub async fn delete_rowids(
        &self,
        state: &dyn Session,
        row_ids: &[i64],
    ) -> crate::Result<KeyedMutationResult> {
        let mut positions: HashMap<i64, Vec<i64>> = HashMap::new();
        let mut inlined = Vec::new();
        for row in self.locate_rowids(state, row_ids).await? {
            match row.location {
                crate::rowid_lookup::RowLocation::Inlined {
                    table_name,
                } => {
                    inlined.push(InlinedRowRef {
                        table_name,
                        row_id: row.row_id,
                    });
                },
                crate::rowid_lookup::RowLocation::File {
                    data_file_id,
                    position,
                    ..
                } => positions.entry(data_file_id).or_default().push(position),
            }
        }
        self.delete_located(state, positions.into_iter().collect(), inlined)
            .await
    }

    /// Give each live row whose `rowid` is in `rows` that row's values,
    /// keeping its `rowid`, in one snapshot, as official DuckLake's `UPDATE`
    /// records it: the old versions are deleted as
    /// [`KeyedMutation::update_by_keys`] deletes them (inlined rows ended,
    /// Parquet positions deleted as [`Self::delete_positions`] deletes them),
    /// and the new versions are inlined when they number at most the table's
    /// `data_inlining_row_limit`, else written to Parquet with their rowids
    /// embedded. A changed partition value moves the row to its partition. The
    /// new versions are not sorted by the table's `SET SORTED BY` order, as
    /// official's `UPDATE` sorts none.
    ///
    /// Each batch of `rows` has the table's physical columns, found by name,
    /// followed by the `rowid` as its last column, taken by position (any
    /// name; `rowid` by convention), so a table column named `rowid` is never
    /// read as it. The values are conformed as
    /// [`KeyedMutation::update_by_keys`] conforms them ([module docs](self)).
    /// The old values are not read: every column of the new version comes
    /// from `rows`.
    ///
    /// Refused with [`DuckLakeError::InvalidConfig`] before anything is
    /// written: a missing or extra column, a value whose type does not widen
    /// to its column's without loss, a `rowid` column that is not `Int64`
    /// (each checked in empty batches too), and a NULL `rowid`. A NULL in a
    /// `NOT NULL` column of a row that replaces a live row fails with the
    /// `NOT NULL constraint failed` error, also before anything is written.
    ///
    /// A `rowid` given more than once takes its first staged row, in batch
    /// order, and the others are ignored. Official's `UPDATE ... FROM` applies
    /// one of a row's matches and ignores the others.
    ///
    /// A `rowid` no live row has at this table's snapshot (deleted, never
    /// assigned, or a row of a merged file inserted after the snapshot) is
    /// ignored. [`rows_updated`](KeyedMutationResult::rows_updated) counts the
    /// live rows replaced. When none matches, nothing is committed and
    /// `snapshot_id` is `None`.
    ///
    /// The table is read at the snapshot it was opened at; a conflicting
    /// commit since aborts the update with [`DuckLakeError::Conflict`], as
    /// [`KeyedMutation`] does. Files are read `target_partitions` at a time.
    pub async fn update_rowids(
        &self,
        state: &dyn Session,
        rows: Vec<RecordBatch>,
    ) -> crate::Result<KeyedMutationResult> {
        let mutation = KeyedMutation {
            table: self,
            key_columns: Vec::new(),
            concurrency: None,
            by_position: true,
            options: KeyedMutationOptions::default(),
        };
        let context = mutation.context(state)?;
        let width = context.physical_schema.fields().len();
        let mut values = Vec::with_capacity(rows.len());
        let mut row_ids: Vec<arrow::array::Int64Array> = Vec::with_capacity(rows.len());
        for batch in &rows {
            if batch.num_columns() != width + 1 {
                return Err(DuckLakeError::InvalidConfig(format!(
                    "staged rows have {} columns, an update by rowid of '{}' needs its {} \
                     columns and a trailing rowid",
                    batch.num_columns(),
                    self.table_name(),
                    width
                )));
            }
            let ids = batch.column(width);
            let ids = ids
                .as_any()
                .downcast_ref::<arrow::array::Int64Array>()
                .ok_or_else(|| {
                    DuckLakeError::InvalidConfig(format!(
                        "the trailing rowid column must be Int64, got {}",
                        ids.data_type()
                    ))
                })?;
            if ids.null_count() > 0 {
                return Err(DuckLakeError::InvalidConfig(
                    "the trailing rowid column holds a NULL".to_string(),
                ));
            }
            // The rowids of the non-empty batches, as `conform` returns them.
            if batch.num_rows() > 0 {
                row_ids.push(ids.clone());
            }
            values.push(batch.project(&(0..width).collect::<Vec<_>>())?);
        }
        let all: Vec<usize> = (0..width).collect();
        let staged = context.conform(&values, &all, true)?;

        // Each rowid's first staged row, as (batch, row in batch). Later rows
        // of the same rowid are ignored.
        let mut source: HashMap<i64, (usize, usize)> = HashMap::new();
        for (batch, ids) in row_ids.iter().enumerate() {
            for (row, row_id) in ids.values().iter().enumerate() {
                source.entry(*row_id).or_insert((batch, row));
            }
        }
        let wanted: Vec<i64> = source.keys().copied().collect();
        let (located, mut files, inlined_deletes) =
            self.locate_rowids_in_files(state, &wanted).await?;

        let mut superseded_inlined = Vec::new();
        let mut by_file: std::collections::BTreeMap<i64, Vec<(i64, i64)>> =
            std::collections::BTreeMap::new();
        for row in located {
            match row.location {
                crate::rowid_lookup::RowLocation::Inlined {
                    table_name,
                } => superseded_inlined.push(InlinedRowRef {
                    table_name,
                    row_id: row.row_id,
                }),
                crate::rowid_lookup::RowLocation::File {
                    data_file_id,
                    position,
                    ..
                } => by_file
                    .entry(data_file_id)
                    .or_default()
                    .push((position, row.row_id)),
            }
        }
        // The new versions: each file's rows by position, files by id, then
        // each inlined table's rows by rowid, tables in the order they are read.
        let mut order: Vec<i64> = Vec::new();
        for rows in by_file.values_mut() {
            rows.sort_unstable();
            order.extend(rows.iter().map(|(_, row_id)| *row_id));
        }
        for run in superseded_inlined.chunk_by_mut(|a, b| a.table_name == b.table_name) {
            run.sort_unstable_by_key(|row| row.row_id);
        }
        order.extend(superseded_inlined.iter().map(|row| row.row_id));
        let rows_updated = order.len() as u64;
        if rows_updated == 0 {
            return Ok(KeyedMutationResult::default());
        }

        let picks: Vec<(usize, usize)> = order.iter().map(|row_id| source[row_id]).collect();
        let mut columns = Vec::with_capacity(width + 1);
        for column in 0..width {
            let parts: Vec<&dyn Array> = staged
                .iter()
                .map(|batch| batch.column(column).as_ref())
                .collect();
            columns.push(arrow::compute::interleave(&parts, &picks)?);
        }
        columns.push(Arc::new(arrow::array::Int64Array::from(order)) as ArrayRef);
        let mut fields: Vec<_> = permissive(&context.physical_schema)
            .fields()
            .iter()
            .cloned()
            .collect();
        fields.push(Arc::new(crate::row_id::rowid_field()));
        let updated = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)?;

        let table = self;
        type Superseded = (UpdateSourceScan, Vec<i64>);
        let pending: Vec<BoxFuture<'_, DataFusionResult<Superseded>>> = by_file
            .into_iter()
            .map(|(data_file_id, rows)| {
                let file = files.remove(&data_file_id);
                let inlined = inlined_deletes.get(&data_file_id);
                let pending: BoxFuture<'_, DataFusionResult<Superseded>> = Box::pin(async move {
                    let file = file.ok_or_else(|| {
                        DataFusionError::Internal(format!(
                            "located data file {data_file_id} is not a file of the \
                             table's read"
                        ))
                    })?;
                    let scan = table
                        .build_update_scan_filtered(state, &file, inlined, None)
                        .await?;
                    Ok((
                        scan,
                        rows.into_iter().map(|(position, _)| position).collect(),
                    ))
                });
                pending
            })
            .collect();
        let scans = bounded(pending, mutation.concurrency(state))
            .await
            .map_err(from_df)?;
        let superseded_positions = scans
            .iter()
            .map(|(scan, positions)| {
                (
                    crate::delete_exec::DeletionTarget::of_scan(scan),
                    positions.clone(),
                )
            })
            .collect();

        let snapshot_id = crate::update_exec::commit_row_versions(
            &crate::update_exec::RowVersionCommit {
                table: self,
                table_writer: &context.table_writer,
                context: state.task_ctx(),
                schema_name: &context.schema_name,
                table_name: self.table_name(),
                base_snapshot: self.snapshot_id(),
                inline_capable: true,
                inline_limit: context.inline_limit,
            },
            vec![updated],
            None,
            superseded_positions,
            Vec::new(),
            superseded_inlined,
        )
        .await
        .map_err(from_df)?;
        Ok(KeyedMutationResult {
            snapshot_id,
            rows_updated,
            ..KeyedMutationResult::default()
        })
    }

    async fn delete_located(
        &self,
        state: &dyn Session,
        positions: Vec<(i64, Vec<i64>)>,
        inlined_rows: Vec<InlinedRowRef>,
    ) -> crate::Result<KeyedMutationResult> {
        let mutation = KeyedMutation {
            table: self,
            key_columns: Vec::new(),
            concurrency: None,
            by_position: true,
            options: KeyedMutationOptions::default(),
        };
        let context = mutation.context(state)?;
        let (files, inlined_deletes) = self.read_consistently(|table| {
            Ok::<_, DuckLakeError>((
                table.files()?,
                table.inlined_deletes_by_file().map_err(from_df)?,
            ))
        })?;
        let mut live: HashMap<i64, DuckLakeTableFile> = files
            .into_iter()
            .map(|file| (file.data_file_id, file))
            .collect();
        let mut targets = Vec::with_capacity(positions.len());
        let mut seen = std::collections::HashSet::with_capacity(positions.len());
        for (data_file_id, positions) in positions {
            if !seen.insert(data_file_id) {
                return Err(DuckLakeError::InvalidConfig(format!(
                    "data file {data_file_id} appears more than once; pass each file's \
                     positions in one entry"
                )));
            }
            let file = live.remove(&data_file_id).ok_or_else(|| {
                DuckLakeError::InvalidConfig(format!(
                    "data file {data_file_id} is not a live file of '{}' at snapshot {}",
                    self.table_name(),
                    self.snapshot_id()
                ))
            })?;
            // A file whose catalog row records no count is bounded by its
            // footer's.
            let rows = match file.max_row_count {
                Some(rows) => rows,
                None => self
                    .data_file_row_count(state, &file.file)
                    .await
                    .map_err(from_df)?,
            };
            if let Some(position) = positions.iter().find(|p| **p < 0 || **p >= rows) {
                return Err(DuckLakeError::InvalidConfig(format!(
                    "position {position} is outside data file {data_file_id}'s {rows} rows"
                )));
            }
            targets.push((file, positions));
        }
        let table = self;
        let pending: Vec<BoxFuture<'_, DataFusionResult<Option<FileMatch>>>> = targets
            .into_iter()
            .map(|(file, positions)| {
                let inlined = inlined_deletes.get(&file.data_file_id);
                let pending: BoxFuture<'_, DataFusionResult<Option<FileMatch>>> =
                    Box::pin(async move {
                        let existing = match &file.delete_file {
                            Some(delete_file) => {
                                table.read_delete_file_entries(state, delete_file).await?
                            },
                            None => HashMap::new(),
                        };
                        let mut positions: Vec<i64> = positions
                            .into_iter()
                            .filter(|position| {
                                !existing.contains_key(position)
                                    && !inlined.is_some_and(|set| set.contains(position))
                            })
                            .collect();
                        positions.sort_unstable();
                        positions.dedup();
                        Ok((!positions.is_empty()).then_some(FileMatch {
                            file,
                            positions,
                        }))
                    });
                pending
            })
            .collect();
        let files: Vec<FileMatch> = bounded(pending, mutation.concurrency(state))
            .await
            .map_err(from_df)?
            .into_iter()
            .flatten()
            .collect();
        let matched = MatchedRows {
            files,
            inlined_rows,
        };
        let rows_deleted = matched.row_count();
        if rows_deleted == 0 {
            return Ok(KeyedMutationResult::default());
        }
        let snapshot_id = mutation.commit_located(&context, state, matched).await?;
        Ok(KeyedMutationResult {
            snapshot_id,
            rows_deleted,
            ..KeyedMutationResult::default()
        })
    }
}

impl<'a> KeyedMutation<'a> {
    /// Read at most `files` data files at once while matching keys. Defaults
    /// to the session's `target_partitions`.
    #[must_use]
    pub fn with_concurrency(mut self, files: usize) -> Self {
        self.concurrency = Some(files.max(1));
        self
    }

    /// Run the `_from` methods under `options`: the memory the mutation
    /// sorts, matches and logs positions in. The methods taking a
    /// `Vec<RecordBatch>` take no notice of them.
    #[must_use]
    pub fn with_options(mut self, options: KeyedMutationOptions) -> Self {
        self.options = options;
        self
    }

    /// The sum of the sizes this mutation's options configure:
    /// [`sort_memory_bytes`](KeyedMutationOptions::sort_memory_bytes),
    /// [`key_chunk_bytes`](KeyedMutationOptions::key_chunk_bytes) and
    /// [`position_buffer_bytes`](KeyedMutationOptions::position_buffer_bytes).
    ///
    /// It is not a bound on what the mutation holds. The sort spills at
    /// `sort_memory_bytes` but raises that threshold to hold its widest piece
    /// of staged rows, and what the mutation holds beyond the three sizes
    /// grows with the matched positions of the largest data file, the runs
    /// read back, the deletions kept until the commit and the matched inlined
    /// rows. Everything the mutation holds in these is instead taken, as it
    /// grows, from the session's memory pool (the runtime's `memory_pool`),
    /// and given back as it lets go:
    ///
    /// - every byte the sort reserves, its spillable buffer and its merge
    ///   workspace as two consumers of the pool, as DataFusion's own sort
    ///   takes them; a growth the sort takes without asking (for a batch
    ///   already in memory) is taken past the pool's limit if need be, as
    ///   DataFusion's sort takes it;
    /// - the estimated bytes of the chunk of staged keys being matched;
    /// - the buffer of matched positions, 16 bytes a position, before it
    ///   grows (a growth the pool refuses spills the buffer instead);
    /// - 128 KiB for each run of matched positions read back, at most 32 at
    ///   once (more are merged into longer runs first), and a block of 128 KiB
    ///   written while they are merged; when the pool refuses room for 32
    ///   runs, fewer are merged at a time, down to two, so reading back a log
    ///   that spilled needs room for about 384 KiB however few its positions;
    /// - while a data file's deletions are recorded: its matched positions
    ///   (8 bytes each), its delete file's deletions and, for a merged file,
    ///   the positions of its later rows, each as its hash table holds them,
    ///   and the positions the deletions copy (16 bytes each, its delete
    ///   file's included); of these, what the deletions keep until the
    ///   commit stays taken until the mutation returns;
    /// - the matched inlined rows' ids and table names, until it returns;
    /// - while the table is matched against a chunk, `concurrency` files at
    ///   a time: each batch a file's scan hands over, while it is matched;
    ///   each batch's matching positions (and, for an update, its new
    ///   versions), until they are logged (and written); an update's
    ///   existing deletions and later rows of each file it reads, while it
    ///   reads it; and a delete by rowid's reads of each file (the batches
    ///   it decodes, a delete file read whole) and the positions it locates
    ///   there.
    ///
    /// Not taken, as they follow the session and the table rather than the
    /// staged rows: what DataFusion's Parquet reader holds inside a scan
    /// before it hands a batch over, the staged batch being read, the
    /// Parquet writer's row groups and uploads, new rows at most the table's
    /// `data_inlining_row_limit` (held to be inlined), the catalog rows of
    /// the files that match, and the table's inlined rows and inlined
    /// deletions, which are read whole.
    ///
    /// A reservation the pool refuses fails the mutation before anything is
    /// committed, with DataFusion's
    /// [`ResourcesExhausted`](DataFusionError::ResourcesExhausted) (as
    /// [`DuckLakeError::DataFusion`], its chain kept) under a message saying
    /// what the memory was for; delete files already written are removed. A
    /// sort the pool refuses spills first, and fails only when spilling does
    /// not make room. A data file whose recording the pool refuses while
    /// other files are being recorded keeps its positions charged and waits
    /// until one of them is recorded, then is tried again; refused with no
    /// other file in flight, it fails the mutation. The pool is not a hard
    /// bound: it shares memory as its own rules do, and a refusal may clear
    /// once other work lets go.
    pub fn memory_bound(&self) -> usize {
        self.options
            .sort_memory_bytes
            .saturating_add(self.options.key_chunk_bytes)
            .saturating_add(self.options.position_buffer_bytes)
    }

    /// Delete every row whose key equals the key of a row of `keys`, which
    /// needs only the key columns, found by name (other columns are ignored).
    /// Each key column must have its table column's type or a lossless
    /// widening of it ([module docs](self)).
    pub async fn delete_by_keys(
        self,
        state: &dyn Session,
        keys: Vec<RecordBatch>,
    ) -> crate::Result<KeyedMutationResult> {
        let context = self.context(state)?;
        let keys = context.conform(&keys, &context.key_indices, false)?;
        let mut matched = Matched::held(state);
        self.match_chunk(&context, state, &keys, &mut matched)
            .await?;
        self.delete_matched(&context, state, matched, true).await
    }

    /// [`Self::delete_by_keys`] of the rows `keys` returns, read as they are
    /// needed rather than held: `keys` is executed once, and its key columns
    /// are found by name in its schema. See the [module docs](self#cost) for
    /// what the mutation holds in memory, and for the session's disk manager
    /// it needs.
    pub async fn delete_by_keys_from(
        self,
        state: &dyn Session,
        keys: Arc<dyn ExecutionPlan>,
    ) -> crate::Result<KeyedMutationResult> {
        let context = self.planned_context(state)?;
        let source = Arc::new(context.source(keys, &context.key_indices, false)?);
        let columns: Vec<usize> = (0..context.key_indices.len()).collect();
        let mut keys = self
            .sorted_keys(state, source, columns.clone(), columns, None)
            .await?;
        let mut matched = Matched::spilling(state, &self.options);
        while let Some(chunk) = keys.next_chunk().await? {
            self.match_chunk(&context, state, &chunk, &mut matched)
                .await?;
        }
        drop(keys);
        self.delete_matched(&context, state, matched, true).await
    }

    /// [`DuckLakeTable::delete_rowids`] of the ids `row_ids` returns, read as
    /// they are needed rather than held: delete the live rows with those
    /// `rowid`s at the table's snapshot, wherever they live. Inlined rows are
    /// ended and Parquet rows deleted as
    /// [`DuckLakeTable::delete_positions`] deletes them, in one snapshot.
    /// Ids no live row has are ignored, and an id given more than once
    /// deletes its row once; when none matches, nothing is committed and
    /// `snapshot_id` is `None`.
    ///
    /// `row_ids` has one column, taken by position (any name; `rowid` by
    /// convention), of type `Int64`. A plan of another number of columns, or
    /// whose column is of another type, is refused with
    /// [`DuckLakeError::InvalidConfig`] before it is run; a NULL id is
    /// refused with it too, before anything is written. The mutation's key
    /// columns are not read: start it from
    /// [`DuckLakeTable::keyed_mutation`] with none.
    ///
    /// `row_ids` is executed once. The ids are sorted as the `_from` methods
    /// sort staged keys and located a chunk of
    /// [`key_chunk_bytes`](KeyedMutationOptions::key_chunk_bytes) at a time:
    /// each chunk reads the catalog's inlined rows and file listing again, at
    /// the table's snapshot, and of the data files only those whose `rowid`
    /// range may hold one of the chunk's ids, as
    /// [`DuckLakeTable::locate_rowids`] reads them. The positions found are
    /// logged and recorded one data file at a time once every chunk is
    /// located. See the [module docs](self#cost) for what the mutation holds
    /// in memory, and for the session's disk manager it needs.
    pub async fn delete_rowids_from(
        self,
        state: &dyn Session,
        row_ids: Arc<dyn ExecutionPlan>,
    ) -> crate::Result<KeyedMutationResult> {
        let mutation = KeyedMutation {
            table: self.table,
            key_columns: Vec::new(),
            concurrency: self.concurrency,
            by_position: true,
            options: self.options,
        };
        let context = mutation.planned_context(state)?;
        let schema = row_ids.schema();
        if schema.fields().len() != 1 {
            return Err(DuckLakeError::InvalidConfig(format!(
                "a delete by rowid reads one Int64 rowid column, the plan has {} columns",
                schema.fields().len()
            )));
        }
        let data_type = schema.field(0).data_type();
        if data_type != &DataType::Int64 {
            return Err(DuckLakeError::InvalidConfig(format!(
                "the rowid column must be Int64, got {data_type}"
            )));
        }
        let staged = Arc::new(Schema::new(vec![
            crate::row_id::rowid_field().with_nullable(true),
        ]));
        let source = Arc::new(staged::StagedSource::new(row_ids, vec![0], staged));
        let mut ids = staged::SortedKeys::new(staged::KeySort {
            source,
            session: state.task_ctx(),
            key_columns: vec![0],
            carried: vec![0],
            not_null: None,
            null_key: Some("the rowid column holds a NULL".to_string()),
            sort_memory: mutation.options.sort_memory(state),
            chunk_bytes: mutation.options.key_chunk_bytes,
        })
        .await?;
        let mut matched = Matched::spilling(state, &mutation.options);
        while let Some(chunk) = ids.next_chunk().await? {
            mutation
                .locate_rowid_chunk(state, &chunk, &mut matched)
                .await?;
        }
        drop(ids);
        // The positions located are live rows at the table's snapshot:
        // already cleared of the rows deleted, and of those inserted after
        // it.
        mutation
            .delete_matched(&context, state, matched, false)
            .await
    }

    /// Log the live rows whose `rowid` is in `chunk` (batches of one `Int64`
    /// column, no NULL) to `matched`: per data file whose `rowid` range may
    /// hold one, the positions of those rows, and the visible inlined rows
    /// with one. The table's inlined rows and files are read in one
    /// consistent read of the catalog, at its snapshot
    /// ([`DuckLakeTable::rowid_sources`]), so no row of the chunk is missed
    /// or found twice by a flush or merge between the reads; one between two
    /// chunks' reads conflicts at the commit, as it does for the keyed
    /// methods.
    async fn locate_rowid_chunk(
        &self,
        state: &dyn Session,
        chunk: &[RecordBatch],
        matched: &mut Matched,
    ) -> crate::Result<()> {
        let mut sorted: Vec<i64> = Vec::new();
        for batch in chunk {
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<arrow::array::Int64Array>()
                .ok_or_else(|| {
                    DuckLakeError::Internal(format!(
                        "a chunk of rowids is {}, not Int64",
                        batch.column(0).data_type()
                    ))
                })?;
            sorted.extend(ids.iter().flatten());
        }
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.is_empty() {
            return Ok(());
        }
        let wanted: std::collections::HashSet<i64> = sorted.iter().copied().collect();
        let table = self.table;
        let sources = table.rowid_sources()?;
        for rows in &sources.inlined {
            for row_id in &rows.row_ids {
                if wanted.contains(row_id) {
                    matched.inlined_rows.push(InlinedRowRef {
                        table_name: rows.table_name.clone(),
                        row_id: *row_id,
                    });
                }
            }
        }
        matched.charge_inlined()?;
        let snapshot_id = table.snapshot_id();
        let (wanted, sorted, inlined_deletes) = (&wanted, &sorted, &sources.inlined_deletes);
        let pool = session_pool(state);
        type Found = (DuckLakeTableFile, Vec<i64>, MemoryReservation);
        let pending: Vec<BoxFuture<'_, crate::Result<Found>>> = sources
            .files
            .into_iter()
            .map(|file| {
                let pool = Arc::clone(&pool);
                let pending: BoxFuture<'_, crate::Result<Found>> = Box::pin(async move {
                    // What the read holds (the batches it decodes, the rows
                    // it keeps, a delete file read whole) is charged to the
                    // session's pool while it is held.
                    let held = MemoryConsumer::new("keyed mutation match").register(&pool);
                    let accounting = crate::rowid_lookup::RowIdReadAccounting::new(Some(&held));
                    let located = table
                        .locate_positions_in_file(
                            state,
                            &file,
                            wanted,
                            sorted,
                            inlined_deletes.get(&file.data_file_id),
                            snapshot_id,
                            &accounting,
                        )
                        .await
                        .map_err(|error| match error {
                            DuckLakeError::DataFusion(error) => DuckLakeError::DataFusion(
                                reading_refused(error, "a data file's rows as it locates them"),
                            ),
                            other => other,
                        })?;
                    drop(accounting);
                    let kept = held.new_empty();
                    kept.try_grow(located.len() * std::mem::size_of::<i64>())
                        .map_err(|error| {
                            from_df(reading_refused(error, "a data file's located rows"))
                        })?;
                    let mut positions: Vec<i64> =
                        located.into_iter().map(|(position, _)| position).collect();
                    positions.sort_unstable();
                    Ok((file, positions, kept))
                });
                pending
            })
            .collect();
        // A file's positions are logged as its read ends, so only the files
        // being read hold theirs.
        let mut reads = futures::stream::iter(pending).buffer_unordered(self.concurrency(state));
        while let Some(found) = reads.next().await {
            let (file, positions, _kept) = found?;
            if positions.is_empty() {
                continue;
            }
            matched
                .log
                .append(file.data_file_id, positions)
                .await
                .map_err(from_df)?;
            matched.files.entry(file.data_file_id).or_insert(file);
        }
        Ok(())
    }

    /// Record and commit the deletion of the rows `matched` logs. With
    /// `filter`, the positions logged are first cleared of the rows that are
    /// not live ([`Self::record_matches`]).
    async fn delete_matched(
        &self,
        context: &MutationContext,
        state: &dyn Session,
        matched: Matched,
        filter: bool,
    ) -> crate::Result<KeyedMutationResult> {
        // The inlined rows stay charged to the caller's pool until the
        // mutation returns.
        let Matched {
            log,
            files,
            inlined_rows,
            inlined_reservation: _inlined_reservation,
        } = matched;
        let recorded = self
            .record_matches(context, state, log, &files, filter)
            .await?;
        if let Some(error) = recorded.failure {
            context
                .remove_unstaged(written_delete_files(&recorded.deletions))
                .await;
            return Err(error);
        }
        let rows_deleted = recorded.rows + inlined_rows.len() as u64;
        if rows_deleted == 0 {
            return Ok(KeyedMutationResult::default());
        }
        let snapshot_id = self
            .commit_recorded(
                context,
                recorded.deletions,
                inlined_rows,
                StagedTableData::None,
            )
            .await?;
        Ok(KeyedMutationResult {
            snapshot_id,
            rows_deleted,
            ..KeyedMutationResult::default()
        })
    }

    /// Delete every row whose key equals the key of a row of `rows`, and
    /// append every row of `rows`, in one snapshot. `rows` must carry every
    /// column of the table, matched by name, each of its table column's type
    /// or a lossless widening of it ([module docs](self)). The appended rows
    /// are laid out as official's insert lays them out under the table's
    /// stored `sort_on_insert`
    /// ([`DuckLakeTableWriter::table_sort_on_insert`]): in its `SET SORTED
    /// BY` order with the option on; with it off, sorted only when they go to
    /// Parquet while inlining is enabled. Official has no upsert; this
    /// follows its `DELETE` followed by `INSERT`, the statements an upsert is
    /// checked against.
    pub async fn upsert_by_keys(
        self,
        state: &dyn Session,
        rows: Vec<RecordBatch>,
    ) -> crate::Result<KeyedMutationResult> {
        let context = self.context(state)?;
        let all: Vec<usize> = (0..context.physical_schema.fields().len()).collect();
        let rows = context.conform(&rows, &all, true)?;
        let rows_inserted: u64 = rows.iter().map(|batch| batch.num_rows() as u64).sum();
        if rows_inserted == 0 {
            return Ok(KeyedMutationResult::default());
        }
        let mut matched = Matched::held(state);
        self.match_chunk(&context, state, &rows, &mut matched)
            .await?;
        let data = context
            .table_writer
            .stage_inserted_rows(
                &context.schema_name,
                &context.table_name,
                &context.physical_schema,
                context.base_snapshot,
                &context.insert_layout,
                rows,
            )
            .await?;
        self.upsert_matched(&context, state, matched, data, rows_inserted)
            .await
    }

    /// [`Self::upsert_by_keys`] of the rows `rows` returns, read as they are
    /// needed rather than held. `rows` is executed twice, once for its keys
    /// and once for the rows to append, and must return the same rows both
    /// times: another number of rows, or other keys, fails the mutation
    /// before anything is committed. (A third time, when a sort key of the
    /// table's `SET SORTED BY` order fails to evaluate over the rows, which
    /// are then appended unsorted, as an insert appends them.) Its schema
    /// must carry exactly the table's columns, found by name. Every row is
    /// checked against the table's `NOT NULL` columns on the first read. See
    /// the [module docs](self#cost) for what the mutation holds in memory, and
    /// for the session's disk manager it needs.
    pub async fn upsert_by_keys_from(
        self,
        state: &dyn Session,
        rows: Arc<dyn ExecutionPlan>,
    ) -> crate::Result<KeyedMutationResult> {
        let context = self.planned_context(state)?;
        let all: Vec<usize> = (0..context.physical_schema.fields().len()).collect();
        let source = Arc::new(context.source(rows, &all, true)?);
        // Every row is appended, so each is checked against the NOT NULL
        // columns on this first read, before anything is written.
        let mut keys = self
            .sorted_keys(
                state,
                Arc::clone(&source),
                context.key_indices.clone(),
                context.key_indices.clone(),
                Some(Arc::clone(&context.physical_schema)),
            )
            .await?;
        let mut matched = Matched::spilling(state, &self.options);
        while let Some(chunk) = keys.next_chunk().await? {
            self.match_chunk(&context, state, &chunk, &mut matched)
                .await?;
        }
        let staged = keys.digest();
        drop(keys);
        if staged.rows == 0 {
            return Ok(KeyedMutationResult::default());
        }
        let data = self
            .stage_new_rows(&context, state, &source, staged)
            .await?;
        self.upsert_matched(&context, state, matched, data, staged.rows)
            .await
    }

    /// Delete every row whose key equals the key of a row of `keys`, and
    /// append every row of `rows`, in one snapshot: [`Self::upsert_by_keys`]
    /// for when the rows to delete are not only the ones `rows` replaces,
    /// such as a materialized view whose changed rows are partly removed
    /// and partly rewritten. `keys` needs only the key columns, found by
    /// name, as [`Self::delete_by_keys`] takes them; `rows` must carry every
    /// column of the table and is laid out as [`Self::upsert_by_keys`] lays
    /// it out. The rows of `rows` are appended whatever their keys: a key of
    /// `rows` missing from `keys` adds a row without deleting one. When
    /// nothing matches and `rows` is empty, nothing is committed and
    /// `snapshot_id` is `None`.
    ///
    /// Unlike the other keyed mutations, this one has no `_from` form: it
    /// takes both batches held, so what it holds grows with them rather than
    /// staying within [`KeyedMutationOptions`].
    pub async fn delete_keys_and_append(
        self,
        state: &dyn Session,
        keys: Vec<RecordBatch>,
        rows: Vec<RecordBatch>,
    ) -> crate::Result<KeyedMutationResult> {
        let context = self.context(state)?;
        let keys = context.conform(&keys, &context.key_indices, false)?;
        let all: Vec<usize> = (0..context.physical_schema.fields().len()).collect();
        let rows = context.conform(&rows, &all, true)?;
        let rows_inserted: u64 = rows.iter().map(|batch| batch.num_rows() as u64).sum();
        let mut matched = Matched::held(state);
        if keys.iter().any(|batch| batch.num_rows() > 0) {
            self.match_chunk(&context, state, &keys, &mut matched)
                .await?;
        }
        if rows_inserted == 0 {
            return self.delete_matched(&context, state, matched, true).await;
        }
        let data = context
            .table_writer
            .stage_inserted_rows(
                &context.schema_name,
                &context.table_name,
                &context.physical_schema,
                context.base_snapshot,
                &context.insert_layout,
                rows,
            )
            .await?;
        self.upsert_matched(&context, state, matched, data, rows_inserted)
            .await
    }

    /// Record the deletion of the rows `matched` logs and commit it with
    /// `data`, the `rows_inserted` appended rows.
    async fn upsert_matched(
        &self,
        context: &MutationContext,
        state: &dyn Session,
        matched: Matched,
        data: StagedTableData,
        rows_inserted: u64,
    ) -> crate::Result<KeyedMutationResult> {
        let data_files = |data: &StagedTableData| match data {
            StagedTableData::Files(files) => files
                .iter()
                .map(|file| (file.path.clone(), file.path_is_relative))
                .collect(),
            _ => Vec::new(),
        };
        // The inlined rows stay charged to the caller's pool until the
        // mutation returns.
        let Matched {
            log,
            files,
            inlined_rows,
            inlined_reservation: _inlined_reservation,
        } = matched;
        // Until the transaction takes `data`'s files and the delete files
        // written here over, a failure removes them.
        let recorded = match self.record_matches(context, state, log, &files, true).await {
            Ok(recorded) => recorded,
            Err(error) => {
                context.remove_unstaged(data_files(&data)).await;
                return Err(error);
            },
        };
        if let Some(error) = recorded.failure {
            let mut written = data_files(&data);
            written.extend(written_delete_files(&recorded.deletions));
            context.remove_unstaged(written).await;
            return Err(error);
        }
        let rows_deleted = recorded.rows + inlined_rows.len() as u64;
        let snapshot_id = self
            .commit_recorded(context, recorded.deletions, inlined_rows, data)
            .await?;
        Ok(KeyedMutationResult {
            snapshot_id,
            rows_deleted,
            rows_inserted,
            ..KeyedMutationResult::default()
        })
    }

    /// Give every row whose key equals the key of a row of `rows` that row's
    /// values, keeping its `rowid`, in one snapshot, as `MERGE INTO t USING
    /// rows ON k... WHEN MATCHED THEN UPDATE SET *`, values matched to the
    /// table's columns by name. Rows of `rows` matching no row of the table are
    /// ignored. `rows` must carry every column of the table, each of its table
    /// column's type or a lossless widening of it ([module docs](self)), every
    /// row checked before anything is matched. Several rows of `rows` may share
    /// a key, as
    /// `MERGE` accepts them: a matched row takes the last one's values (official
    /// leaves the choice to its execution order; a small source updates in
    /// source order) and counts once in
    /// [`rows_updated`](KeyedMutationResult::rows_updated), where `MERGE`
    /// counts every source row. The new versions are not sorted by the
    /// table's `SET SORTED BY` order, as official's `UPDATE` and `MERGE` sort
    /// none: they are written in the order they are matched, which follows
    /// the batches of the files read at once.
    pub async fn update_by_keys(
        self,
        state: &dyn Session,
        rows: Vec<RecordBatch>,
    ) -> crate::Result<KeyedMutationResult> {
        let context = self.context(state)?;
        let all: Vec<usize> = (0..context.physical_schema.fields().len()).collect();
        let rows = context.conform(&rows, &all, true)?;
        let mut matched = Matched::held(state);
        let mut sink = VersionSink::new(&context);
        if let Err(error) = self
            .update_chunk(&context, state, &rows, &mut matched, &mut sink)
            .await
        {
            sink.abort().await;
            return Err(error);
        }
        self.update_matched(&context, state, matched, sink).await
    }

    /// [`Self::update_by_keys`] of the rows `rows` returns, read as they are
    /// needed rather than held: `rows` is executed once, and its schema must
    /// carry exactly the table's columns, found by name. The last row with a
    /// key is the last in the staged order ([module docs](self#staged-order)).
    /// See the [module docs](self#cost) for what the mutation holds in memory,
    /// and for the session's disk manager it needs.
    pub async fn update_by_keys_from(
        self,
        state: &dyn Session,
        rows: Arc<dyn ExecutionPlan>,
    ) -> crate::Result<KeyedMutationResult> {
        let context = self.planned_context(state)?;
        let all: Vec<usize> = (0..context.physical_schema.fields().len()).collect();
        let source = Arc::new(context.source(rows, &all, true)?);
        let mut keys = self
            .sorted_keys(state, source, context.key_indices.clone(), all, None)
            .await?;
        let mut matched = Matched::spilling(state, &self.options);
        let mut sink = VersionSink::new(&context);
        loop {
            let updated = match keys.next_chunk().await {
                Ok(Some(chunk)) => {
                    self.update_chunk(&context, state, &chunk, &mut matched, &mut sink)
                        .await
                },
                Ok(None) => break,
                Err(error) => Err(error),
            };
            if let Err(error) = updated {
                sink.abort().await;
                return Err(error);
            }
        }
        drop(keys);
        self.update_matched(&context, state, matched, sink).await
    }

    /// Record the deletion of the versions `matched` logs and commit it with
    /// the new versions written to `sink`.
    async fn update_matched(
        &self,
        context: &MutationContext,
        state: &dyn Session,
        matched: Matched,
        sink: VersionSink<'_>,
    ) -> crate::Result<KeyedMutationResult> {
        let rows_updated = sink.rows;
        if rows_updated == 0 {
            return Ok(KeyedMutationResult::default());
        }
        // The inlined rows stay charged to the caller's pool until the
        // mutation returns.
        let Matched {
            log,
            files,
            inlined_rows,
            inlined_reservation: _inlined_reservation,
        } = matched;
        // The positions were matched against each file's deletions, so they
        // are recorded as they are.
        let recorded = match self
            .record_matches(context, state, log, &files, false)
            .await
        {
            Ok(recorded) => recorded,
            Err(error) => {
                sink.abort().await;
                return Err(error);
            },
        };
        if let Some(error) = recorded.failure {
            context
                .remove_unstaged(written_delete_files(&recorded.deletions))
                .await;
            sink.abort().await;
            return Err(error);
        }
        let snapshot_id = sink
            .commit(self.table, recorded.deletions, inlined_rows)
            .await?;
        Ok(KeyedMutationResult {
            snapshot_id,
            rows_updated,
            ..KeyedMutationResult::default()
        })
    }

    /// The staged keys of `source` in key order ([`staged::SortedKeys`]),
    /// under this mutation's options.
    async fn sorted_keys(
        &self,
        state: &dyn Session,
        source: Arc<staged::StagedSource>,
        key_columns: Vec<usize>,
        carried: Vec<usize>,
        not_null: Option<SchemaRef>,
    ) -> crate::Result<staged::SortedKeys> {
        staged::SortedKeys::new(staged::KeySort {
            source,
            session: state.task_ctx(),
            key_columns,
            carried,
            not_null,
            null_key: None,
            sort_memory: self.options.sort_memory(state),
            chunk_bytes: self.options.key_chunk_bytes,
        })
        .await
    }

    /// [`Self::context`] for a mutation that reads its staged rows from a
    /// plan, which sorts them and logs positions in bounded memory and
    /// spills the rest to the session's disk manager: its options are
    /// checked. An encrypted catalog is treated like any other, as in
    /// official DuckDB, whose temporary files a DuckLake catalog's
    /// `encrypted` option does not encrypt either.
    fn planned_context(&self, state: &dyn Session) -> crate::Result<MutationContext> {
        self.options.validate()?;
        self.context(state)
    }

    fn concurrency(&self, state: &dyn Session) -> usize {
        self.concurrency
            .unwrap_or_else(|| state.config().target_partitions().max(1))
    }

    fn context(&self, state: &dyn Session) -> crate::Result<MutationContext> {
        let table = self.table;
        let writer = table.writer().cloned().ok_or_else(|| {
            DuckLakeError::InvalidConfig(format!(
                "keyed mutation of '{}': the table was not opened from a writable catalog",
                table.table_name()
            ))
        })?;
        if !writer.supports_inlined_row_mutations() {
            return Err(DuckLakeError::Unsupported(
                "keyed mutations need a writer that stages row mutations (SQLite, DuckDB, \
                 MySQL or multi-catalog PostgreSQL)"
                    .to_string(),
            ));
        }
        let schema_name = table
            .schema_name()
            .ok_or_else(|| {
                DuckLakeError::InvalidConfig(format!(
                    "keyed mutation of '{}': the table has no schema name",
                    table.table_name()
                ))
            })?
            .to_string();
        if self.key_columns.is_empty() && !self.by_position {
            return Err(DuckLakeError::InvalidConfig(
                "a keyed mutation needs at least one key column".to_string(),
            ));
        }
        let physical_schema = table.physical_schema();
        let key_indices = self
            .key_columns
            .iter()
            .map(|name| {
                physical_schema.index_of(name).map_err(|_| {
                    DuckLakeError::InvalidConfig(format!(
                        "key column '{name}' is not a column of '{}'",
                        table.table_name()
                    ))
                })
            })
            .collect::<crate::Result<Vec<_>>>()?;
        let object_store = state
            .runtime_env()
            .object_store(table.object_store_url().as_ref())
            .map_err(|e| DuckLakeError::Internal(e.to_string()))?;
        let table_writer = DuckLakeTableWriter::new(Arc::clone(&writer), object_store)?
            .with_options(table.write_options());
        // The stored table, schema or catalog-wide limit, else the writer's:
        // a table opened without the catalog's options (`DuckLakeTable::new`)
        // carries no resolved limit of its own.
        let inline_limit =
            table_writer.table_data_inlining_row_limit(&schema_name, table.table_name())?;
        let insert_layout = table_writer.insert_layout(
            &schema_name,
            table.table_name(),
            &physical_schema,
            table.live_sort_spec()?,
        )?;
        let mut version_fields: Vec<_> = permissive(&physical_schema)
            .fields()
            .iter()
            .cloned()
            .collect();
        version_fields.push(Arc::new(crate::row_id::rowid_field()));
        Ok(MutationContext {
            version_schema: Arc::new(Schema::new(version_fields)),
            table_writer,
            schema_name,
            physical_schema,
            key_indices,
            inline_limit,
            insert_layout,
            table_name: table.table_name().to_string(),
            base_snapshot: table.snapshot_id(),
        })
    }

    /// The table's inlined deletions, its visible inlined rows, and the files
    /// whose statistics `predicate`'s key range may match, read in one
    /// consistent read of the catalog (`DuckLakeTable::read_consistently`).
    #[allow(clippy::type_complexity)]
    fn read_rows_and_files(
        &self,
        predicate: &KeyPredicate,
    ) -> crate::Result<(
        HashMap<i64, std::collections::HashSet<i64>>,
        (
            Vec<crate::metadata_provider::DuckLakeInlinedData>,
            Vec<DuckLakeTableFile>,
        ),
    )> {
        self.table.read_consistently(|table| {
            Ok((
                table.inlined_deletes_by_file().map_err(from_df)?,
                table.inlined_rows_then_files(
                    || table.files_matching(&predicate.range_or_true()),
                    |file| file.data_file_id,
                )?,
            ))
        })
    }

    /// Log every row of the table whose key is in `chunk` (staged rows with
    /// their key columns, in the table's types) to `matched`: per data file
    /// whose statistics admit the chunk's keys, the positions that match,
    /// deleted or not, and the visible inlined rows that match.
    async fn match_chunk(
        &self,
        context: &MutationContext,
        state: &dyn Session,
        chunk: &[RecordBatch],
        matched: &mut Matched,
    ) -> crate::Result<()> {
        let keys = KeySet::build(&context.physical_schema, &context.key_indices, chunk)?;
        if keys.is_empty() {
            return Ok(());
        }
        let predicate = keys.predicate(&context.physical_schema, &context.key_indices)?;
        let (_, (inlined, files)) = self.read_rows_and_files(&predicate)?;
        let combined = predicate.combined();
        let table = self.table;
        let pool = session_pool(state);
        // `concurrency` files are read at once, each scan batch charged to
        // the session's pool while it is matched, and each batch's matching
        // positions logged as it is matched, charged until they are: no file's
        // positions are gathered whole.
        let reads: Vec<futures::stream::BoxStream<'_, DataFusionResult<MatchedPositions>>> = files
            .into_iter()
            .map(|file| {
                let file = Arc::new(file);
                let combined = Arc::clone(&combined);
                let pool = Arc::clone(&pool);
                let read: BoxFuture<'_, DataFusionResult<_>> = Box::pin(async move {
                    let scan = MemoryConsumer::new("keyed mutation match").register(&pool);
                    let positions = table
                        .positions_matching(state, &file.file, combined, scan)
                        .await?;
                    let held = MemoryConsumer::new("keyed mutation match").register(&pool);
                    Ok(positions.and_then(move |positions| {
                        let held = held.new_empty();
                        let charged = held.try_grow(positions.get_array_memory_size()).map(|()| {
                            MatchedPositions {
                                file: Arc::clone(&file),
                                positions,
                                _held: held,
                            }
                        });
                        futures::future::ready(charged)
                    }))
                });
                futures::stream::once(read).try_flatten().boxed()
            })
            .collect();
        let mut found =
            futures::stream::iter(reads).flatten_unordered(Some(self.concurrency(state)));
        while let Some(next) = found.next().await {
            let next = next
                .map_err(|error| reading_refused(error, "a data file's rows as it matches them"))
                .map_err(from_df)?;
            let id = next.file.data_file_id;
            matched
                .log
                .append(id, next.positions.values().iter().copied())
                .await
                .map_err(from_df)?;
            matched
                .files
                .entry(id)
                .or_insert_with(|| next.file.as_ref().clone());
        }
        drop(found);

        for rows in inlined {
            let batch = coerce_to_schema(&rows.batch, &context.physical_schema)?;
            let mask = keys.contains(&batch)?;
            for (row, row_id) in rows.row_ids.iter().enumerate() {
                if mask.value(row) {
                    matched.inlined_rows.push(InlinedRowRef {
                        table_name: rows.table_name.clone(),
                        row_id: *row_id,
                    });
                }
            }
        }
        matched.charge_inlined()
    }

    /// Write to `sink` the new version of every live row whose key is in
    /// `chunk` (staged rows of all the table's columns, in its types), and log
    /// the rows they supersede to `matched`. Only the key columns, rowid and
    /// position of a data file's rows are read: every value of a new version
    /// comes from its staged row.
    async fn update_chunk(
        &self,
        context: &MutationContext,
        state: &dyn Session,
        chunk: &[RecordBatch],
        matched: &mut Matched,
        sink: &mut VersionSink<'_>,
    ) -> crate::Result<()> {
        let keys = KeySet::build(&context.physical_schema, &context.key_indices, chunk)?;
        if keys.is_empty() {
            return Ok(());
        }
        let predicate = keys.predicate(&context.physical_schema, &context.key_indices)?;
        let (inlined_deletes, (inlined, files)) = self.read_rows_and_files(&predicate)?;
        let combined = predicate.combined();
        let table = self.table;
        for rows in inlined {
            if let Some((batch, superseded)) = table
                .apply_update_to_inlined(&rows, Some(&combined), &[])
                .map_err(from_df)?
            {
                let key_columns: Vec<ArrayRef> = context
                    .key_indices
                    .iter()
                    .map(|index| Arc::clone(batch.column(*index)))
                    .collect();
                let row_ids = Arc::clone(batch.column(batch.num_columns() - 1));
                let versions = context
                    .new_versions(&key_columns, row_ids, chunk, &keys)
                    .map_err(from_df)?;
                sink.write(versions).await?;
                matched.inlined_rows.extend(superseded);
            }
        }
        matched.charge_inlined()?;

        // The files are read `concurrency` at a time; each batch's new
        // versions go to the sink, and its superseded positions to the log,
        // as they are built, so none are held per file. What a file's read
        // holds is charged to the session's pool: its existing deletions and
        // later rows while it is read, each scan batch while it is matched,
        // and each batch's versions and positions until they are written and
        // logged.
        let (sender, mut built) = tokio::sync::mpsc::channel::<Built>(1);
        let pool = session_pool(state);
        let pending: Vec<BoxFuture<'_, DataFusionResult<()>>> = files
            .into_iter()
            .map(|file| {
                let file = Arc::new(file);
                let inlined = inlined_deletes.get(&file.data_file_id);
                let combined = Arc::clone(&combined);
                let sender = sender.clone();
                let keys = &keys;
                let pool = Arc::clone(&pool);
                let pending: BoxFuture<'_, DataFusionResult<()>> = Box::pin(async move {
                    let held = MemoryConsumer::new("keyed mutation match").register(&pool);
                    let existing = match &file.delete_file {
                        Some(delete_file) => {
                            table.read_delete_file_entries(state, delete_file).await?
                        },
                        None => HashMap::new(),
                    };
                    held.try_grow(map_bytes(
                        existing.capacity(),
                        std::mem::size_of::<(i64, Option<i64>)>(),
                    ))?;
                    // A merged file read before its `partial_max` holds rows
                    // of later snapshots, which are not rows of the table here.
                    let later = table.positions_inserted_later(state, &file).await?;
                    held.try_grow(map_bytes(later.capacity(), std::mem::size_of::<i64>()))?;
                    let mut rows = table
                        .match_rows_with_row_ids(state, &file, &combined, held.new_empty())
                        .await?;
                    while let Some(found) = rows.next().await {
                        let found = found?;
                        let charge = held.new_empty();
                        charge.try_grow(
                            found.data.get_array_memory_size()
                                + found.positions.get_array_memory_size()
                                + found.row_ids.get_array_memory_size(),
                        )?;
                        let live: BooleanArray = found
                            .positions
                            .values()
                            .iter()
                            .map(|position| {
                                Some(
                                    !existing.contains_key(position)
                                        && !later.contains(position)
                                        && !inlined.is_some_and(|set| set.contains(position)),
                                )
                            })
                            .collect();
                        if live.true_count() == 0 {
                            continue;
                        }
                        let data = arrow::compute::filter_record_batch(&found.data, &live)?;
                        let row_ids = arrow::compute::filter(&found.row_ids, &live)?;
                        let key_columns = context
                            .key_indices
                            .iter()
                            .map(|index| {
                                found
                                    .columns
                                    .iter()
                                    .position(|column| column == index)
                                    .map(|at| Arc::clone(data.column(at)))
                                    .ok_or_else(|| {
                                        DataFusionError::Internal(format!(
                                            "the keyed match of '{}' did not read key column {index}",
                                            file.file.path
                                        ))
                                    })
                            })
                            .collect::<DataFusionResult<Vec<_>>>()?;
                        let versions = context.new_versions(&key_columns, row_ids, chunk, keys)?;
                        let positions: Vec<i64> = found
                            .positions
                            .values()
                            .iter()
                            .zip(live.iter())
                            .filter(|(_, live)| *live == Some(true))
                            .map(|(position, _)| *position)
                            .collect();
                        // What goes on to be written and logged stays charged
                        // until it is; the scan batch is given back here.
                        let sent = held.new_empty();
                        sent.try_grow(
                            versions.get_array_memory_size()
                                + positions.capacity() * std::mem::size_of::<i64>(),
                        )?;
                        drop(charge);
                        let item = Built {
                            file: Arc::clone(&file),
                            versions,
                            positions,
                            _held: sent,
                        };
                        if sender.send(item).await.is_err() {
                            return Err(DataFusionError::Execution(
                                "the keyed update stopped writing new versions".to_string(),
                            ));
                        }
                    }
                    Ok(())
                });
                pending
            })
            .collect();
        drop(sender);
        let concurrency = self.concurrency(state);
        let scan = async {
            let mut scans = futures::stream::iter(pending).buffer_unordered(concurrency);
            while let Some(found) = scans.next().await {
                found
                    .map_err(|error| {
                        reading_refused(error, "a data file's rows as it matches them")
                    })
                    .map_err(from_df)?;
            }
            Ok::<_, DuckLakeError>(())
        };
        let log = &mut matched.log;
        let matched_files = &mut matched.files;
        let write = async {
            while let Some(built) = built.recv().await {
                sink.write(built.versions).await?;
                let id = built.file.data_file_id;
                log.append(id, built.positions).await.map_err(from_df)?;
                matched_files
                    .entry(id)
                    .or_insert_with(|| built.file.as_ref().clone());
            }
            Ok::<_, DuckLakeError>(())
        };
        futures::try_join!(scan, write)?;
        Ok(())
    }

    /// Record the deletion of the positions in `log`, each data file's in one
    /// call with every position the mutation matched in it, as official
    /// records a `DELETE`'s deletions per file ([`FileDeletions::record`]):
    /// whether a file is ended, or its deletions inlined or written to a
    /// delete file, depends on how many of its rows the statement deletes.
    ///
    /// With `filter`, a file's positions are first cleared of the rows that
    /// are not live rows of the table: those its delete file or inlined
    /// deletions already delete, and those inserted after the table's
    /// snapshot. `concurrency` files are recorded at once, and only they hold
    /// their positions and delete maps.
    ///
    /// A file that fails to record does not stop the others in flight: the
    /// result carries the failure with the delete files the others wrote,
    /// which the caller removes.
    async fn record_matches(
        &self,
        context: &MutationContext,
        state: &dyn Session,
        log: position_log::PositionLog,
        files: &HashMap<i64, DuckLakeTableFile>,
        filter: bool,
    ) -> crate::Result<Recorded> {
        let table = self.table;
        let mut recorded = Recorded {
            deletions: FileDeletions::default(),
            rows: 0,
            failure: None,
            held: Vec::new(),
        };
        if files.is_empty() {
            return Ok(recorded);
        }
        let commit_snapshot = context.commit_snapshot()?;
        let inlined_deletes = if filter {
            table.read_consistently(|table| table.inlined_deletes_by_file().map_err(from_df))?
        } else {
            HashMap::new()
        };
        let inlined_deletes = &inlined_deletes;
        let mut merged = log.into_merged().await.map_err(from_df)?;
        let concurrency = self.concurrency(state);
        let mut in_flight: futures::stream::FuturesUnordered<
            BoxFuture<'_, DataFusionResult<FileRecording>>,
        > = futures::stream::FuturesUnordered::new();
        // Files whose recording the session's pool refused while other files
        // were in flight: `waiting` until one of those is recorded and lets go
        // of its memory, then `ready` to be tried again. A refused file wakes
        // none: it keeps its positions, and waking on it could pass the same
        // refusals round the files in flight forever. While any file waits or
        // is ready, no further file is read back, so that retries go first.
        // And a file the pool refused while its positions were read back, to
        // read on from once a file in flight has finished.
        let mut waiting: Vec<position_log::FilePositions> = Vec::new();
        let mut ready: std::collections::VecDeque<position_log::FilePositions> =
            std::collections::VecDeque::new();
        let mut partial: Option<position_log::FilePositions> = None;
        let mut exhausted = false;
        loop {
            while recorded.failure.is_none() && in_flight.len() < concurrency {
                let next = match ready.pop_front() {
                    Some(file) => file,
                    None if exhausted || !waiting.is_empty() => break,
                    None => match merged.next_file(partial.take()).await {
                        Ok(position_log::NextFile::File(next)) => next,
                        Ok(position_log::NextFile::Done) => {
                            exhausted = true;
                            break;
                        },
                        Ok(position_log::NextFile::Refused(read, error)) => {
                            // Read on once a file in flight lets go of its
                            // memory; with none in flight, nothing will.
                            if in_flight.is_empty() {
                                recorded.failure = Some(from_df(error));
                            } else {
                                partial = Some(read);
                            }
                            break;
                        },
                        Err(error) => {
                            recorded.failure = Some(from_df(error));
                            break;
                        },
                    },
                };
                let Some(file) = files.get(&next.data_file_id) else {
                    recorded.failure = Some(DuckLakeError::Internal(format!(
                        "matched data file {} is not a file of the table's read",
                        next.data_file_id
                    )));
                    break;
                };
                in_flight.push(Box::pin(self.record_file(
                    context,
                    state,
                    file,
                    next,
                    filter.then_some(inlined_deletes),
                    commit_snapshot,
                )));
            }
            let Some(done) = in_flight.next().await else {
                break;
            };
            match done {
                Ok(FileRecording::Recorded {
                    deletions,
                    rows,
                    held,
                }) => {
                    // It let go of what it took beyond what it keeps: the
                    // files waiting for that may go again.
                    ready.extend(waiting.drain(..));
                    recorded.deletions.absorb(deletions);
                    recorded.rows += rows;
                    recorded.held.push(held);
                },
                // With no other file in flight, nothing will give memory
                // back: the refusal fails the mutation.
                Ok(FileRecording::Refused(file, error)) => {
                    if in_flight.is_empty() {
                        recorded.failure =
                            recorded.failure.or(Some(from_df(position_log::refused(
                                error,
                                "a data file's deletions as it records them",
                            ))));
                    } else {
                        waiting.push(file);
                    }
                },
                Err(error) => {
                    recorded.failure = recorded.failure.or(Some(from_df(error)));
                },
            }
        }
        Ok(recorded)
    }

    /// Record the deletion of `found`'s positions of `file`, with `filter`'s
    /// inlined deletions when the positions are to be cleared of the rows
    /// that are not live ([`Self::record_matches`]).
    ///
    /// What the recording holds is taken from the session's pool under
    /// `found`'s reservation, which already holds the positions: the delete
    /// map and the set of later rows once they are read, before they are
    /// used, and the positions the deletions copy or keep until the commit
    /// before they are copied. What the deletions keep stays taken in the
    /// reservation returned. A charge the pool refuses, which comes before
    /// anything is written, gives the positions back with their reservation,
    /// still holding their bytes, and the refusal ([`FileRecording::Refused`]),
    /// for [`Self::record_matches`] to try again or fail.
    #[allow(clippy::too_many_arguments)]
    async fn record_file(
        &self,
        context: &MutationContext,
        state: &dyn Session,
        file: &DuckLakeTableFile,
        found: position_log::FilePositions,
        filter: Option<&HashMap<i64, std::collections::HashSet<i64>>>,
        commit_snapshot: i64,
    ) -> DataFusionResult<FileRecording> {
        let table = self.table;
        let position_log::FilePositions {
            data_file_id,
            mut positions,
            reservation,
        } = found;
        // The positions' own bytes, which go back with them on a refusal;
        // what was taken here beyond them is given back.
        let own = reservation.size();
        let refused =
            |error: DataFusionError, positions: Vec<i64>, reservation: MemoryReservation| {
                reservation.shrink(reservation.size() - own);
                Ok(FileRecording::Refused(
                    position_log::FilePositions {
                        data_file_id,
                        positions,
                        reservation,
                    },
                    error,
                ))
            };
        let existing = if filter.is_some()
            || needs_existing_deletes(file, positions.len(), context.inline_limit)
        {
            match &file.delete_file {
                Some(delete_file) => table.read_delete_file_entries(state, delete_file).await?,
                None => HashMap::new(),
            }
        } else {
            HashMap::new()
        };
        let entry = std::mem::size_of::<(i64, Option<i64>)>();
        if let Err(error) = reservation.try_grow(map_bytes(existing.capacity(), entry)) {
            return refused(error, positions, reservation);
        }
        if let Some(inlined_deletes) = filter {
            // A merged file read before its `partial_max` holds rows of later
            // snapshots, which are not rows of the table here, as the scan
            // leaves them out.
            let later = table.positions_inserted_later(state, file).await?;
            if let Err(error) =
                reservation.try_grow(map_bytes(later.capacity(), std::mem::size_of::<i64>()))
            {
                return refused(error, positions, reservation);
            }
            let inlined = inlined_deletes.get(&data_file_id);
            positions.retain(|position| {
                !later.contains(position)
                    && !existing.contains_key(position)
                    && !inlined.is_some_and(|set| set.contains(position))
            });
        }
        let rows = positions.len() as u64;
        // What the deletions copy the positions into, and what they keep
        // until the commit: the positions inlined, or a rewritten delete
        // file's old and new positions with their snapshots.
        let copied = positions.len() * std::mem::size_of::<(i64, i64)>()
            + existing.len() * std::mem::size_of::<(i64, i64)>();
        if let Err(error) = reservation.try_grow(copied) {
            return refused(error, positions, reservation);
        }
        let mut deletions = FileDeletions::dated(commit_snapshot);
        deletions
            .record(
                table,
                &context.table_writer,
                &context.schema_name,
                &context.table_name,
                &DeletionTarget::of_file(file, &existing),
                positions,
                context.inline_limit,
                context.base_snapshot,
            )
            .await?;
        // What the deletions keep stays taken until the mutation returns;
        // the rest is given back as `reservation` drops.
        let held = reservation.split(deletions.held_bytes().min(reservation.size()));
        Ok(FileRecording::Recorded {
            deletions,
            rows,
            held,
        })
    }

    /// The staged rows of `source` as one staged write's data, stored as an
    /// insert stores them ([`DuckLakeTableWriter::stage_inserted_rows`]): at
    /// most the table's inlining limit are read whole and staged by it; more
    /// are written to Parquet as they are read, through a spilling sort where
    /// the insert sorts them. A source that returns other rows than
    /// `expected`, the rows its keys were read from (another number of them,
    /// or other keys), fails, and what was written is removed.
    async fn stage_new_rows(
        &self,
        context: &MutationContext,
        state: &dyn Session,
        source: &Arc<staged::StagedSource>,
        expected: staged::KeyDigest,
    ) -> crate::Result<StagedTableData> {
        let unchanged = |found: staged::KeyDigest| {
            if found == expected {
                return Ok(());
            }
            Err(DuckLakeError::InvalidConfig(
                if found.rows == expected.rows {
                    format!(
                        "the staged rows of '{}' changed between reads: {} rows both times, \
                         with other keys",
                        context.table_name, expected.rows
                    )
                } else {
                    format!(
                        "the staged rows of '{}' changed between reads: {} rows, then {}",
                        context.table_name, expected.rows, found.rows
                    )
                },
            ))
        };
        let session = state.task_ctx();
        let read =
            || staged::digested_rows(source, Arc::clone(&session), context.key_indices.clone());
        if expected.rows <= context.inline_limit as u64 {
            let (rows, digest) = read()?;
            let mut rows: Vec<staged::StagedBatch> = rows.try_collect().await.map_err(from_df)?;
            unchanged(digest.get())?;
            // In the staged order, however the plan's partitions were read.
            rows.sort_by_key(|(ordinal, _)| *ordinal);
            return context
                .table_writer
                .stage_inserted_rows(
                    &context.schema_name,
                    &context.table_name,
                    &context.physical_schema,
                    context.base_snapshot,
                    &context.insert_layout,
                    rows.into_iter().map(|(_, batch)| batch).collect(),
                )
                .await;
        }
        let sort_keys = context
            .insert_layout
            .file_sort_keys(&context.physical_schema)?;
        let arrival = |rows: futures::stream::BoxStream<'static, _>| {
            rows.map_ok(|(_, batch): staged::StagedBatch| batch).boxed()
        };
        let (rows, mut digest) = read()?;
        let mut rows = if sort_keys.is_empty() {
            arrival(rows)
        } else {
            staged::sorted_rows(
                source.schema(),
                rows,
                &session,
                sort_keys.clone(),
                &self.options.sort_memory(state),
            )
            .await?
        };
        let mut first = rows.next().await;
        // A sort reads every row before it emits one, so a key that fails to
        // evaluate over the rows fails it here. The order is a layout
        // preference: the rows are then written in arrival order, as an insert
        // writes them. Nothing else is taken for a key's failure: a source
        // that cannot be read, or a sort its memory or disk cannot hold,
        // fails the mutation.
        if matches!(&first, Some(Err(error)) if staged::is_sort_key_failure(error)) {
            let (unsorted, read_again) = read()?;
            digest = read_again;
            rows = arrival(unsorted);
            first = rows.next().await;
        }
        let mut write = context
            .table_writer
            .begin_write(
                &context.schema_name,
                &context.table_name,
                &context.physical_schema,
                WriteMode::Append,
            )?
            .with_base_snapshot_id(context.base_snapshot);
        let written: crate::Result<()> = async {
            let mut next = first;
            while let Some(batch) = next {
                let batch = batch.map_err(from_df)?;
                crate::table_writer::validate_not_null_batches(
                    &context.physical_schema,
                    std::slice::from_ref(&batch),
                )?;
                let batch = RecordBatch::try_new(
                    Arc::clone(&context.physical_schema),
                    batch.columns().to_vec(),
                )?;
                write.write_batch_async(&batch).await?;
                next = rows.next().await;
            }
            unchanged(digest.get())
        }
        .await;
        match written {
            Ok(()) => Ok(write
                .finish_staged()
                .await?
                .unwrap_or(StagedTableData::None)),
            Err(failure) => {
                if let Err(error) = write.abort().await {
                    tracing::warn!(%error, "failed to remove the files of a failed keyed upsert");
                }
                Err(failure)
            },
        }
    }

    /// Record `matched`, rows named by position, as official records a
    /// `DELETE`'s deletions and commit them in one snapshot.
    async fn commit_located(
        &self,
        context: &MutationContext,
        state: &dyn Session,
        matched: MatchedRows,
    ) -> crate::Result<Option<i64>> {
        let table = self.table;
        let base_snapshot = context.base_snapshot;
        let commit_snapshot = context.commit_snapshot()?;
        // Every file's outcome, so a failure still knows the delete files the
        // others wrote.
        let pending: Vec<BoxFuture<'_, DataFusionResult<DataFusionResult<FileDeletions>>>> =
            matched
                .files
                .iter()
                .map(
                    |found| -> BoxFuture<'_, DataFusionResult<DataFusionResult<FileDeletions>>> {
                        Box::pin(async move {
                            // Read again here rather than kept from the
                            // match: only the files being recorded at once
                            // hold their delete maps, not every file matched.
                            // Deletions that are inlined, or end the file,
                            // need only the delete file's id.
                            let existing = match &found.file.delete_file {
                                Some(delete_file)
                                    if needs_existing_deletes(
                                        &found.file,
                                        found.positions.len(),
                                        context.inline_limit,
                                    ) =>
                                {
                                    match table.read_delete_file_entries(state, delete_file).await {
                                        Ok(existing) => existing,
                                        Err(error) => return Ok(Err(error)),
                                    }
                                },
                                _ => HashMap::new(),
                            };
                            let mut deletions = FileDeletions::dated(commit_snapshot);
                            let recorded = deletions
                                .record(
                                    table,
                                    &context.table_writer,
                                    &context.schema_name,
                                    &context.table_name,
                                    &DeletionTarget::of_file(&found.file, &existing),
                                    found.positions.clone(),
                                    context.inline_limit,
                                    base_snapshot,
                                )
                                .await;
                            Ok(recorded.map(|()| deletions))
                        })
                    },
                )
                .collect();
        let recorded = bounded(pending, self.concurrency(state))
            .await
            .map_err(from_df)?;
        let mut deletions = FileDeletions::default();
        let mut failure = None;
        for recorded in recorded {
            match recorded {
                Ok(recorded) => deletions.absorb(recorded),
                Err(error) => failure = failure.or(Some(error)),
            }
        }
        if let Some(error) = failure {
            context
                .remove_unstaged(written_delete_files(&deletions))
                .await;
            return Err(from_df(error));
        }
        self.commit_recorded(
            context,
            deletions,
            matched.inlined_rows,
            StagedTableData::None,
        )
        .await
    }

    /// Commit `deletions`, the end of `inlined_rows` and `data`, the appended
    /// rows, in one snapshot.
    async fn commit_recorded(
        &self,
        context: &MutationContext,
        deletions: FileDeletions,
        inlined_rows: Vec<InlinedRowRef>,
        data: StagedTableData,
    ) -> crate::Result<Option<i64>> {
        let table = self.table;
        let mut transaction = context.table_writer.transaction();
        transaction
            .stage_row_mutation(
                &context.schema_name,
                &context.table_name,
                table.table_id(),
                table.column_ids(),
                context.physical_schema.as_ref(),
                context.base_snapshot,
                data,
                None,
                Vec::new(),
                deletions.positional,
                deletions.rewritten,
                inlined_rows,
                deletions.inlined,
                deletions.dropped,
            )
            .await?;
        Ok(transaction
            .commit()
            .await?
            .first()
            .map(|result| result.snapshot_id))
    }
}

/// Whether recording the deletion of `positions` rows of `file` reads the
/// positions its live delete file deletes ([`FileDeletions::record`]): only
/// when the file has one and the deletions are not inlined.
fn needs_existing_deletes(file: &DuckLakeTableFile, positions: usize, inline_limit: usize) -> bool {
    file.delete_file.is_some() && !(inline_limit > 0 && positions <= inline_limit)
}

/// The delete files `deletions` wrote, `(path, path_is_relative)`.
fn written_delete_files(deletions: &FileDeletions) -> Vec<(String, bool)> {
    deletions
        .positional
        .iter()
        .map(|entry| &entry.delete)
        .chain(
            deletions
                .rewritten
                .iter()
                .map(|rewritten| &rewritten.entry.delete.delete),
        )
        .map(|delete| (delete.path.clone(), delete.path_is_relative))
        .collect()
}

/// What a keyed mutation has matched so far.
struct Matched {
    /// The matched positions of data files.
    log: position_log::PositionLog,
    /// The data files with logged positions, by id.
    files: HashMap<i64, DuckLakeTableFile>,
    /// The matched inlined rows.
    inlined_rows: Vec<InlinedRowRef>,
    /// Their bytes in the caller's pool, when given.
    inlined_reservation: Option<MemoryReservation>,
}

impl Matched {
    /// For a mutation whose caller holds its staged rows: the positions are
    /// held too, taken from `state`'s memory pool.
    fn held(state: &dyn Session) -> Self {
        Self {
            log: position_log::PositionLog::held(session_pool(state)),
            files: HashMap::new(),
            inlined_rows: Vec::new(),
            inlined_reservation: Some(inlined_reservation(state)),
        }
    }

    /// For a mutation that reads its staged rows from a plan: the positions
    /// spill to `state`'s disk manager past `options`' buffer.
    fn spilling(state: &dyn Session, options: &KeyedMutationOptions) -> Self {
        Self {
            log: position_log::PositionLog::new(
                Arc::clone(&state.runtime_env().disk_manager),
                options.position_buffer_bytes,
                session_pool(state),
            ),
            files: HashMap::new(),
            inlined_rows: Vec::new(),
            inlined_reservation: Some(inlined_reservation(state)),
        }
    }

    /// Take the matched inlined rows' bytes from the session's pool as they
    /// now stand.
    fn charge_inlined(&self) -> crate::Result<()> {
        let Some(reservation) = &self.inlined_reservation else {
            return Ok(());
        };
        let bytes = self.inlined_rows.capacity() * std::mem::size_of::<InlinedRowRef>()
            + self
                .inlined_rows
                .iter()
                .map(|row| row.table_name.capacity())
                .sum::<usize>();
        reservation
            .try_resize(bytes)
            .map_err(|error| position_log::refused(error, "its matched inlined rows"))
            .map_err(DuckLakeError::DataFusion)
    }
}

/// A log of positions that spills past `buffer_bytes` to `state`'s disk
/// manager, its memory taken from `state`'s memory pool, as a keyed
/// mutation that reads its staged rows from a plan logs its matches.
pub(crate) fn spilling_position_log(
    state: &dyn Session,
    buffer_bytes: usize,
) -> position_log::PositionLog {
    position_log::PositionLog::new(
        Arc::clone(&state.runtime_env().disk_manager),
        buffer_bytes,
        session_pool(state),
    )
}

/// Record the deletion of the positions `log` holds, of `table`'s data files
/// `files` (by id), as a keyed mutation records its matches
/// ([`KeyedMutation::record_matches`], the positions already live): each
/// file's at once, `target_partitions` files at a time, what each holds
/// taken from `state`'s memory pool. The deletions are absorbed in the order
/// the files finish.
pub(crate) async fn record_positions(
    table: &DuckLakeTable,
    state: &dyn Session,
    log: position_log::PositionLog,
    files: &HashMap<i64, DuckLakeTableFile>,
) -> crate::Result<Recorded> {
    let mutation = KeyedMutation {
        table,
        key_columns: Vec::new(),
        concurrency: None,
        by_position: true,
        options: KeyedMutationOptions::default(),
    };
    let context = mutation.context(state)?;
    mutation
        .record_matches(&context, state, log, files, false)
        .await
}

/// The memory pool of `state`, which a keyed mutation takes what it holds
/// from.
fn session_pool(state: &dyn Session) -> Arc<dyn MemoryPool> {
    Arc::clone(&state.runtime_env().memory_pool)
}

/// The reservation the matched inlined rows are held under.
fn inlined_reservation(state: &dyn Session) -> MemoryReservation {
    MemoryConsumer::new("keyed mutation inlined rows").register(&session_pool(state))
}

/// The outcome of [`KeyedMutation::record_file`].
enum FileRecording {
    Recorded {
        deletions: FileDeletions,
        rows: u64,
        /// What `deletions` keep until the commit, in the session's pool.
        held: MemoryReservation,
    },
    /// The session's pool had no room: the file's positions, still charged,
    /// to record again, and the refusal.
    Refused(position_log::FilePositions, DataFusionError),
}

/// The outcome of [`KeyedMutation::record_matches`].
pub(crate) struct Recorded {
    /// The deletions recorded, of every file that did not fail.
    pub(crate) deletions: FileDeletions,
    /// The rows they delete.
    pub(crate) rows: u64,
    /// The first failure, after which no further file was recorded.
    pub(crate) failure: Option<DuckLakeError>,
    /// What the deletions hold until the commit, in the session's memory
    /// pool.
    pub(crate) held: Vec<MemoryReservation>,
}

/// One batch of a keyed update's matches: the new versions it writes and the
/// positions of the rows they supersede, of one data file, with their bytes
/// in the session's pool until they are written and logged.
struct Built {
    file: Arc<DuckLakeTableFile>,
    versions: RecordBatch,
    positions: Vec<i64>,
    _held: MemoryReservation,
}

/// One scan batch's matching positions of one data file, with their bytes in
/// the session's pool until they are logged.
struct MatchedPositions {
    file: Arc<DuckLakeTableFile>,
    positions: arrow::array::Int64Array,
    _held: MemoryReservation,
}

/// `error`, of reading the table to match it, under a message saying what it
/// could not hold when it is the session's pool refusing memory; any other as
/// it is.
fn reading_refused(error: DataFusionError, what: &str) -> DataFusionError {
    if matches!(error.find_root(), DataFusionError::ResourcesExhausted(_)) {
        return position_log::refused(error, what);
    }
    error
}

/// The bytes a hash table of `capacity` entries of `entry` bytes takes: the
/// entries and a control byte each.
fn map_bytes(capacity: usize, entry: usize) -> usize {
    capacity.saturating_mul(entry + 1)
}

/// Where a keyed update's new row versions (`[physical columns..., rowid]`)
/// go as they are built, stored as official's `UPDATE` stores them: held
/// while they number at most the table's inlining limit, to be inlined if
/// they still do at the end, and otherwise written to Parquet files that
/// embed their rowids, in the order they arrive.
struct VersionSink<'a> {
    context: &'a MutationContext,
    held: Vec<RecordBatch>,
    write: Option<crate::table_writer::TableWriteSession>,
    rows: u64,
}

impl<'a> VersionSink<'a> {
    fn new(context: &'a MutationContext) -> Self {
        Self {
            context,
            held: Vec::new(),
            write: None,
            rows: 0,
        }
    }

    /// The write session, begun on first use.
    fn session(&mut self) -> crate::Result<&mut crate::table_writer::TableWriteSession> {
        if self.write.is_none() {
            let context = self.context;
            self.write = Some(
                context
                    .table_writer
                    .begin_write_with_embedded_rowid(
                        &context.schema_name,
                        &context.table_name,
                        context.physical_schema.as_ref(),
                        WriteMode::Append,
                    )?
                    .with_base_snapshot_id(context.base_snapshot),
            );
        }
        Ok(self.write.as_mut().expect("begun above"))
    }

    async fn write(&mut self, versions: RecordBatch) -> crate::Result<()> {
        self.rows += versions.num_rows() as u64;
        if self.write.is_none() && self.rows <= self.context.inline_limit as u64 {
            self.held.push(versions);
            return Ok(());
        }
        let held = std::mem::take(&mut self.held);
        let write = self.session()?;
        for held in &held {
            write.write_batch_async(held).await?;
        }
        write.write_batch_async(&versions).await
    }

    /// Give the write up and remove the files it uploaded.
    async fn abort(self) {
        if let Some(write) = self.write
            && let Err(error) = write.abort().await
        {
            tracing::warn!(%error, "failed to remove the files of a failed keyed update");
        }
    }

    /// Commit the new versions with `deletions`, the deletion of the versions
    /// they supersede in data files, and the end of `superseded_inlined`, in
    /// one snapshot, as [`crate::update_exec::commit_row_versions`] commits
    /// an `UPDATE`.
    async fn commit(
        mut self,
        table: &DuckLakeTable,
        deletions: FileDeletions,
        superseded_inlined: Vec<InlinedRowRef>,
    ) -> crate::Result<Option<i64>> {
        let context = self.context;
        let physical_schema = &context.physical_schema;
        // The held versions without their rowid column, in the table's types.
        let new_versions = self
            .held
            .iter()
            .map(|batch| {
                let columns = batch.columns()[..batch.num_columns() - 1].to_vec();
                RecordBatch::try_new(Arc::clone(physical_schema), columns)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let inline = self.write.is_none()
            && self.rows > 0
            && self.rows <= context.inline_limit as u64
            && context.table_writer.should_inline(
                &context.schema_name,
                &context.table_name,
                self.rows as usize,
                physical_schema.as_ref(),
                &new_versions,
            )?;
        let staged = inline || deletions.needs_staged_commit() || !superseded_inlined.is_empty();
        if !inline {
            // Versions held for an inlining that did not happen.
            let held = std::mem::take(&mut self.held);
            let write = self.session()?;
            for held in &held {
                write.write_batch_async(held).await?;
            }
        }
        if !staged {
            // The session removes the delete files with its own when the
            // commit definitely registered nothing.
            let write = self.write.take().expect("begun above");
            let committed = write.finish_with_deletes(&deletions.positional).await?;
            return Ok(Some(committed.snapshot_id));
        }
        let (data, row_ids) = if inline {
            let row_ids: Vec<i64> = self
                .held
                .iter()
                .flat_map(|batch| {
                    batch
                        .column(batch.num_columns() - 1)
                        .as_any()
                        .downcast_ref::<arrow::array::Int64Array>()
                        .expect("rowid column is Int64")
                        .values()
                        .to_vec()
                })
                .collect();
            (StagedTableData::Inlined(new_versions), Some(row_ids))
        } else {
            let write = self.write.take().expect("begun above");
            (StagedTableData::Files(write.finish_files().await?), None)
        };
        let mut transaction = context.table_writer.transaction();
        transaction
            .stage_row_mutation(
                &context.schema_name,
                &context.table_name,
                table.table_id(),
                table.column_ids(),
                physical_schema.as_ref(),
                context.base_snapshot,
                data,
                row_ids,
                Vec::new(),
                deletions.positional,
                deletions.rewritten,
                superseded_inlined,
                deletions.inlined,
                deletions.dropped,
            )
            .await?;
        Ok(transaction
            .commit()
            .await?
            .first()
            .map(|result| result.snapshot_id))
    }
}

/// What a keyed mutation works with, resolved once.
struct MutationContext {
    table_writer: DuckLakeTableWriter,
    schema_name: String,
    table_name: String,
    physical_schema: SchemaRef,
    key_indices: Vec<usize>,
    /// The table's scoped `data_inlining_row_limit`.
    inline_limit: usize,
    /// How an insert lays the table's rows out, at the head.
    insert_layout: crate::table_writer::InsertLayout,
    base_snapshot: i64,
    /// A new row version: the physical columns, nullable so that a NULL in a
    /// NOT NULL column reaches the shared validator, then the `rowid`.
    version_schema: SchemaRef,
}

impl MutationContext {
    /// Where staged rows of `schema` carry the table's columns `indices` (of
    /// its physical schema), found by name. A missing column, or one whose
    /// type does not widen to the table's without loss, is refused; `exact`
    /// refuses a schema with columns besides them too.
    fn staged_columns(
        &self,
        schema: &Schema,
        indices: &[usize],
        exact: bool,
    ) -> crate::Result<Vec<usize>> {
        if exact && schema.fields().len() != indices.len() {
            return Err(DuckLakeError::InvalidConfig(format!(
                "staged rows have {} columns, table '{}' has {}",
                schema.fields().len(),
                self.table_name,
                indices.len()
            )));
        }
        indices
            .iter()
            .map(|index| {
                let field = self.physical_schema.field(*index);
                let position = schema.index_of(field.name()).map_err(|_| {
                    DuckLakeError::InvalidConfig(format!(
                        "staged rows have no column '{}'",
                        field.name()
                    ))
                })?;
                check_staged_type(
                    field.name(),
                    schema.field(position).data_type(),
                    field.data_type(),
                )?;
                Ok(position)
            })
            .collect()
    }

    /// The non-empty `batches`' columns `indices` (of the table's physical
    /// schema), found by name and conformed to the table's types
    /// ([`conform_column`]), in a schema of those columns made nullable. A
    /// missing column, or one whose type does not widen to the table's
    /// without loss, is refused for every batch before any is converted;
    /// `exact` refuses a batch with columns besides them too.
    fn conform(
        &self,
        batches: &[RecordBatch],
        indices: &[usize],
        exact: bool,
    ) -> crate::Result<Vec<RecordBatch>> {
        let found = batches
            .iter()
            .map(|batch| self.staged_columns(&batch.schema(), indices, exact))
            .collect::<crate::Result<Vec<_>>>()?;
        let schema = self.staged_schema(indices);
        batches
            .iter()
            .zip(found)
            .filter(|(batch, _)| batch.num_rows() > 0)
            .map(|(batch, positions)| {
                let columns = positions
                    .iter()
                    .zip(schema.fields())
                    .map(|(position, field)| conform_column(batch.column(*position), field))
                    .collect::<crate::Result<Vec<_>>>()?;
                Ok(RecordBatch::try_new(Arc::clone(&schema), columns)?)
            })
            .collect()
    }

    /// The staged columns `indices` (of the table's physical schema) in a
    /// schema of their own, every field nullable.
    fn staged_schema(&self, indices: &[usize]) -> SchemaRef {
        let fields: Vec<_> = indices
            .iter()
            .map(|index| self.physical_schema.field(*index).clone())
            .collect();
        permissive(&Arc::new(Schema::new(fields)))
    }

    /// The rows of `plan` as a staged source of the table's columns `indices`
    /// (of its physical schema), found by name in the plan's schema. A
    /// missing column, or one whose type does not widen to the table's
    /// without loss, is refused here, before the plan is run; `exact` refuses
    /// a plan with columns besides them too. Each batch is conformed as it is
    /// read ([`conform_column`]).
    fn source(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        indices: &[usize],
        exact: bool,
    ) -> crate::Result<staged::StagedSource> {
        let positions = self.staged_columns(&plan.schema(), indices, exact)?;
        Ok(staged::StagedSource::new(
            plan,
            positions,
            self.staged_schema(indices),
        ))
    }

    /// The snapshot id the commit is expected to take, which rewritten
    /// delete files date the mutation's deletions to: the catalog's next, and
    /// at least the one after the snapshot read.
    fn commit_snapshot(&self) -> crate::Result<i64> {
        Ok(self
            .table_writer
            .next_snapshot_id()?
            .map_or(self.base_snapshot + 1, |next| {
                next.max(self.base_snapshot + 1)
            }))
    }

    /// Remove, best effort, `files` (`(path, path_is_relative)`) this
    /// mutation uploaded and no transaction took over.
    async fn remove_unstaged(&self, files: Vec<(String, bool)>) {
        self.table_writer
            .remove_unstaged(&self.schema_name, &self.table_name, files)
            .await;
    }

    /// The new versions (`[physical columns..., rowid]`) of matched rows
    /// whose key columns (in key order) are `key_columns` and rowids
    /// `row_ids`: each takes the values of the staged row (of `staged`, every
    /// column of the table, conformed) with its key, and keeps its `rowid`.
    fn new_versions(
        &self,
        key_columns: &[ArrayRef],
        row_ids: ArrayRef,
        staged: &[RecordBatch],
        keys: &KeySet,
    ) -> DataFusionResult<RecordBatch> {
        // Each matched row's staged row, as (batch, row in batch).
        let mut starts = Vec::with_capacity(staged.len());
        let mut start = 0usize;
        for batch in staged {
            starts.push(start);
            start += batch.num_rows();
        }
        let mut wanted: Vec<Vec<u64>> = vec![Vec::new(); staged.len()];
        let mut picks = Vec::with_capacity(row_ids.len());
        for index in keys.staged_rows_of(key_columns, row_ids.len())? {
            let batch = starts.partition_point(|start| *start <= index) - 1;
            picks.push((batch, wanted[batch].len()));
            wanted[batch].push((index - starts[batch]) as u64);
        }
        let width = self.physical_schema.fields().len();
        let mut columns = Vec::with_capacity(width + 1);
        for column in 0..width {
            let parts = staged
                .iter()
                .zip(&wanted)
                .map(|(batch, rows)| {
                    let rows = arrow::array::UInt64Array::from(rows.clone());
                    take(batch.column(column).as_ref(), &rows, None)
                })
                .collect::<Result<Vec<ArrayRef>, _>>()?;
            let parts: Vec<&dyn Array> = parts.iter().map(AsRef::as_ref).collect();
            columns.push(arrow::compute::interleave(&parts, &picks)?);
        }
        crate::table_writer::validate_not_null_batches(
            &self.physical_schema,
            &[RecordBatch::try_new(permissive(&self.physical_schema), columns.clone())?],
        )
        .map_err(to_df)?;
        columns.push(row_ids);
        Ok(RecordBatch::try_new(
            Arc::clone(&self.version_schema),
            columns,
        )?)
    }
}

/// `schema` with every field nullable, so staged rows with NULLs in a NOT
/// NULL column reach the shared validator, which names the column.
fn permissive(schema: &SchemaRef) -> SchemaRef {
    Arc::new(Schema::new(
        schema
            .fields()
            .iter()
            .map(|field| Arc::new(field.as_ref().clone().with_nullable(true)))
            .collect::<Vec<_>>(),
    ))
}

/// `batch` (inlined rows in catalog column order) in `schema`'s types.
fn coerce_to_schema(batch: &RecordBatch, schema: &SchemaRef) -> crate::Result<RecordBatch> {
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| crate::column_rename::coerce_column(column, field.data_type()))
        .collect::<DataFusionResult<Vec<_>>>()
        .map_err(from_df)?;
    Ok(RecordBatch::try_new(permissive(schema), columns)?)
}

/// One data file's rows named by position. Its live delete file's entries
/// are read again when its deletions are recorded
/// ([`KeyedMutation::commit_located`]), so a deletion over many files does
/// not hold every file's delete map.
struct FileMatch {
    file: DuckLakeTableFile,
    /// Matched positions not deleted already, sorted.
    positions: Vec<i64>,
}

/// The live rows a deletion by position or rowid names.
struct MatchedRows {
    files: Vec<FileMatch>,
    inlined_rows: Vec<InlinedRowRef>,
}

impl MatchedRows {
    fn row_count(&self) -> u64 {
        self.files
            .iter()
            .map(|file| file.positions.len() as u64)
            .sum::<u64>()
            + self.inlined_rows.len() as u64
    }
}

/// The distinct non-NULL keys of a staged batch, encoded with Arrow's row
/// format, each with the staged row that carries it.
struct KeySet {
    keys: Arc<KeySetRef>,
    /// The key columns' names, by which every batch's key columns are found.
    names: Vec<String>,
    /// Per key column, the smallest and largest staged value, where the type
    /// orders values the way file statistics do.
    bounds: Vec<Option<(ScalarValue, ScalarValue)>>,
    /// The distinct staged values of a single key column: the membership test
    /// is then DataFusion's `IN` list, which the Parquet reader can prune row
    /// groups with.
    single: Option<Vec<ScalarValue>>,
}

impl fmt::Debug for KeySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeySet")
            .field("types", &self.keys.0.types)
            .field("keys", &self.keys.0.rows.len())
            .finish_non_exhaustive()
    }
}

impl KeySet {
    /// The keys of `batches` (from [`MutationContext::conform`], so in the
    /// table's types), whose key columns are `schema`'s `key_indices`. A key
    /// staged twice keeps its last row.
    fn build(
        schema: &SchemaRef,
        key_indices: &[usize],
        batches: &[RecordBatch],
    ) -> crate::Result<Self> {
        let names: Vec<String> = key_indices
            .iter()
            .map(|index| schema.field(*index).name().clone())
            .collect();
        let types: Vec<DataType> = key_indices
            .iter()
            .map(|index| schema.field(*index).data_type().clone())
            .collect();
        let converter = RowConverter::new(
            types
                .iter()
                .map(|data_type| SortField::new(data_type.clone()))
                .collect(),
        )?;
        let mut rows = HashMap::new();
        let accumulator = |max: bool| {
            types
                .iter()
                .map(|data_type| {
                    if !orderable(data_type) {
                        return Ok(None);
                    }
                    Ok(Some(if max {
                        Box::new(
                            datafusion::functions_aggregate::min_max::MaxAccumulator::try_new(
                                data_type,
                            )?,
                        ) as Box<dyn datafusion::logical_expr::Accumulator>
                    } else {
                        Box::new(
                            datafusion::functions_aggregate::min_max::MinAccumulator::try_new(
                                data_type,
                            )?,
                        )
                    }))
                })
                .collect::<DataFusionResult<Vec<_>>>()
                .map_err(from_df)
        };
        let mut min = accumulator(false)?;
        let mut max = accumulator(true)?;
        let mut offset: usize = 0;
        // An `IN` list compares floats by their bits, not as DuckDB does.
        let mut single = (key_indices.len() == 1 && !has_float(&types[0])).then(Vec::new);
        for batch in batches {
            let columns = staged_key_columns(batch, &names)?;
            let encoded = converter.convert_columns(&columns)?;
            let valid = all_valid(&columns, batch.num_rows());
            for row in 0..batch.num_rows() {
                if !valid.value(row) {
                    continue;
                }
                let index = offset + row;
                let previous =
                    rows.insert(encoded.row(row).as_ref().to_vec().into_boxed_slice(), index);
                if previous.is_none()
                    && let Some(values) = single.as_mut()
                {
                    values.push(ScalarValue::try_from_array(&columns[0], row).map_err(from_df)?);
                }
            }
            for (position, column) in columns.iter().enumerate() {
                if let Some(acc) = min[position].as_mut() {
                    acc.update_batch(std::slice::from_ref(column))
                        .map_err(from_df)?;
                }
                if let Some(acc) = max[position].as_mut() {
                    acc.update_batch(std::slice::from_ref(column))
                        .map_err(from_df)?;
                }
            }
            offset += batch.num_rows();
        }
        let bounds = min
            .iter_mut()
            .zip(max.iter_mut())
            .map(|(min, max)| match (min.as_mut(), max.as_mut()) {
                (Some(min), Some(max)) => {
                    let (min, max) = (min.evaluate()?, max.evaluate()?);
                    Ok((!min.is_null() && !max.is_null()).then_some((min, max)))
                },
                _ => Ok(None),
            })
            .collect::<DataFusionResult<Vec<_>>>()
            .map_err(from_df)?;
        Ok(Self {
            keys: Arc::new(KeySetRef(SharedKeys {
                converter,
                types,
                rows,
            })),
            names,
            bounds,
            single,
        })
    }

    fn is_empty(&self) -> bool {
        self.keys.0.rows.is_empty()
    }

    /// Which rows of `batch` (in the table's column order) carry a staged key.
    fn contains(&self, batch: &RecordBatch) -> DataFusionResult<BooleanArray> {
        let keys = &self.keys.0;
        let columns = table_key_columns(batch, &self.names, &keys.types).map_err(to_df)?;
        keys.contains(&columns, batch.num_rows())
    }

    /// For each row of `batch` (carrying a staged key), the staged row with it.
    #[cfg(test)]
    fn staged_rows(&self, batch: &RecordBatch) -> DataFusionResult<Vec<usize>> {
        let columns = self
            .names
            .iter()
            .map(|name| {
                batch.column_by_name(name).cloned().ok_or_else(|| {
                    DataFusionError::Internal(format!("table rows have no key column '{name}'"))
                })
            })
            .collect::<DataFusionResult<Vec<_>>>()?;
        self.staged_rows_of(&columns, batch.num_rows())
    }

    /// For each of `rows` rows of the table whose key columns (in key order)
    /// are `columns`, each carrying a staged key, the staged row with it.
    fn staged_rows_of(&self, columns: &[ArrayRef], rows: usize) -> DataFusionResult<Vec<usize>> {
        let keys = &self.keys.0;
        let columns = columns
            .iter()
            .zip(&keys.types)
            .map(|(column, data_type)| table_key_column(column, data_type))
            .collect::<DataFusionResult<Vec<_>>>()?;
        let encoded = keys.converter.convert_columns(&columns)?;
        (0..rows)
            .map(|row| {
                keys.rows
                    .get(encoded.row(row).as_ref())
                    .copied()
                    .ok_or_else(|| {
                        DataFusionError::Internal("a matched row carries no staged key".to_string())
                    })
            })
            .collect()
    }

    /// The predicate over the table's physical columns a matched row
    /// satisfies: each key column within the staged bounds, and the key in
    /// this set.
    fn predicate(&self, schema: &SchemaRef, key_indices: &[usize]) -> crate::Result<KeyPredicate> {
        let mut range: Option<Arc<dyn PhysicalExpr>> = None;
        for (position, index) in key_indices.iter().enumerate() {
            let Some((min, max)) = &self.bounds[position] else {
                continue;
            };
            let column: Arc<dyn PhysicalExpr> =
                Arc::new(Column::new(schema.field(*index).name(), *index));
            let lower: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                Arc::clone(&column),
                Operator::GtEq,
                Arc::new(Literal::new(min.clone())),
            ));
            let upper: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                column,
                Operator::LtEq,
                Arc::new(Literal::new(max.clone())),
            ));
            let bound: Arc<dyn PhysicalExpr> =
                Arc::new(BinaryExpr::new(lower, Operator::And, upper));
            range = Some(match range {
                None => bound,
                Some(range) => Arc::new(BinaryExpr::new(range, Operator::And, bound)),
            });
        }
        if let (Some(values), [index]) = (&self.single, key_indices) {
            // A list too long for DataFusion's pruning to rewrite prunes by
            // the bounds beside it and, where the type orders values as file
            // statistics do, by the ranges of the staged values' clusters.
            let bands = (values.len() > PRUNABLE_IN_LIST
                && orderable(schema.field(*index).data_type()))
            .then(|| key_bands(values))
            .flatten()
            .map(|bands| {
                let column: Arc<dyn PhysicalExpr> =
                    Arc::new(Column::new(schema.field(*index).name(), *index));
                bands_predicate(&column, bands)
            });
            let list = values
                .iter()
                .map(|value| Arc::new(Literal::new(value.clone())) as Arc<dyn PhysicalExpr>)
                .collect();
            let member = datafusion::physical_expr::expressions::InListExpr::try_new(
                Arc::new(Column::new(schema.field(*index).name(), *index)),
                list,
                false,
                schema,
            )
            .map_err(from_df)?;
            return Ok(KeyPredicate {
                in_list: values.len() <= PRUNABLE_IN_LIST || range.is_none(),
                range,
                bands,
                member: Arc::new(member),
            });
        }
        Ok(KeyPredicate {
            in_list: false,
            range,
            bands: None,
            member: Arc::new(KeyMembership {
                columns: key_indices
                    .iter()
                    .map(|index| {
                        Arc::new(Column::new(schema.field(*index).name(), *index))
                            as Arc<dyn PhysicalExpr>
                    })
                    .collect(),
                keys: Arc::clone(&self.keys),
            }),
        })
    }
}

/// The longest `IN` list DataFusion's pruning rewrites under its default
/// `max_in_list_size`: a single key column with more staged values prunes by
/// [`key_bands`] instead.
const PRUNABLE_IN_LIST: usize = 20;

/// The most closed ranges [`key_bands`] covers a key column's staged values
/// with, which bounds the pruning predicate however many keys are staged.
const KEY_BANDS: usize = 64;

/// At most [`KEY_BANDS`] closed ranges, in order, that together cover every
/// one of `values` (distinct, non-NULL, of one type), or `None` when two of
/// them do not compare.
///
/// The ranges are cut at the widest gaps between consecutive values, so keys
/// in a few clusters (a handful of tenants, a few date ranges) prune to the
/// files and row groups of those clusters, where their overall bounds would
/// span everything between them. Up to [`KEY_BANDS`] values, each is a range
/// of its own.
fn key_bands(values: &[ScalarValue]) -> Option<Vec<(ScalarValue, ScalarValue)>> {
    let mut sorted: Vec<&ScalarValue> = values.iter().collect();
    let mut comparable = true;
    sorted.sort_by(|a, b| {
        a.partial_cmp(b).unwrap_or_else(|| {
            comparable = false;
            std::cmp::Ordering::Equal
        })
    });
    if !comparable || sorted.is_empty() {
        return None;
    }
    if sorted.len() <= KEY_BANDS {
        return Some(
            sorted
                .into_iter()
                .map(|value| (value.clone(), value.clone()))
                .collect(),
        );
    }
    // The gap before each value, widest first; a band starts after each of
    // the `KEY_BANDS - 1` widest.
    let mut gaps: Vec<(GapWidth, usize)> = (1..sorted.len())
        .map(|at| (gap_width(sorted[at - 1], sorted[at]), at))
        .collect();
    gaps.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut cuts: Vec<usize> = gaps.iter().take(KEY_BANDS - 1).map(|(_, at)| *at).collect();
    cuts.sort_unstable();
    let mut bands = Vec::with_capacity(cuts.len() + 1);
    let mut start = 0;
    for cut in cuts.into_iter().chain(std::iter::once(sorted.len())) {
        bands.push((sorted[start].clone(), sorted[cut - 1].clone()));
        start = cut;
    }
    Some(bands)
}

/// How far apart two consecutive staged values are, to rank the gaps
/// [`key_bands`] cuts at; only the order of widths matters. Numbers, dates,
/// timestamps and decimals by their difference; strings and binary by the
/// length of their common prefix (shorter is wider), then the first byte that
/// differs.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum GapWidth {
    Bytes {
        unshared: usize,
        first_byte: u8,
    },
    Distance(u64),
}

fn gap_width(low: &ScalarValue, high: &ScalarValue) -> GapWidth {
    if let Some(distance) = low.distance_u64(high) {
        return GapWidth::Distance(distance);
    }
    let bytes = |value: &ScalarValue| -> Option<Vec<u8>> {
        match value {
            ScalarValue::Utf8(Some(v))
            | ScalarValue::LargeUtf8(Some(v))
            | ScalarValue::Utf8View(Some(v)) => Some(v.as_bytes().to_vec()),
            ScalarValue::Binary(Some(v))
            | ScalarValue::LargeBinary(Some(v))
            | ScalarValue::BinaryView(Some(v))
            | ScalarValue::FixedSizeBinary(_, Some(v)) => Some(v.clone()),
            _ => None,
        }
    };
    match (bytes(low), bytes(high)) {
        (Some(low), Some(high)) => {
            let shared = low.iter().zip(&high).take_while(|(a, b)| a == b).count();
            GapWidth::Bytes {
                unshared: usize::MAX - shared,
                first_byte: high
                    .get(shared)
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(low.get(shared).copied().unwrap_or(0)),
            }
        },
        // Any cut is sound: a value of another kind just has no gap to rank.
        _ => GapWidth::Distance(0),
    }
}

/// `column` within any one of `bands`: a balanced `OR` of `column = value` for
/// a band of one value and `column >= low AND column <= high` otherwise.
fn bands_predicate(
    column: &Arc<dyn PhysicalExpr>,
    bands: Vec<(ScalarValue, ScalarValue)>,
) -> Arc<dyn PhysicalExpr> {
    let mut ranges: Vec<Arc<dyn PhysicalExpr>> = bands
        .into_iter()
        .map(|(low, high)| -> Arc<dyn PhysicalExpr> {
            if low == high {
                return Arc::new(BinaryExpr::new(
                    Arc::clone(column),
                    Operator::Eq,
                    Arc::new(Literal::new(low)),
                ));
            }
            Arc::new(BinaryExpr::new(
                Arc::new(BinaryExpr::new(
                    Arc::clone(column),
                    Operator::GtEq,
                    Arc::new(Literal::new(low)),
                )),
                Operator::And,
                Arc::new(BinaryExpr::new(
                    Arc::clone(column),
                    Operator::LtEq,
                    Arc::new(Literal::new(high)),
                )),
            ))
        })
        .collect();
    while ranges.len() > 1 {
        ranges = ranges
            .chunks(2)
            .map(|pair| match pair {
                [left, right] => Arc::new(BinaryExpr::new(
                    Arc::clone(left),
                    Operator::Or,
                    Arc::clone(right),
                )) as Arc<dyn PhysicalExpr>,
                [only] => Arc::clone(only),
                _ => unreachable!("chunks of two"),
            })
            .collect();
    }
    ranges.pop().expect("key_bands returns at least one band")
}

/// The predicate a keyed mutation matches rows with.
struct KeyPredicate {
    /// Whether `member` stands alone: an `IN` list over a single key column
    /// short enough for DataFusion's pruning to rewrite, which prunes as well
    /// as the bounds would and needs none beside it.
    in_list: bool,
    /// The key columns' staged bounds, for file and row-group pruning; `None`
    /// when no key column has orderable bounds.
    range: Option<Arc<dyn PhysicalExpr>>,
    /// For a single key column with more staged values than an `IN` list
    /// prunes with, the [`key_bands`] covering them: a finer prune than the
    /// bounds where the values cluster, and the last test a row meets.
    bands: Option<Arc<dyn PhysicalExpr>>,
    /// Membership of the key in the staged set.
    member: Arc<dyn PhysicalExpr>,
}

impl KeyPredicate {
    /// The bounds and bands (or an `IN` list), or `true`, for pruning files
    /// by their statistics.
    fn range_or_true(&self) -> Arc<dyn PhysicalExpr> {
        if self.in_list {
            return Arc::clone(&self.member);
        }
        conjunction([self.range.clone(), self.bands.clone()])
            .unwrap_or_else(|| Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))))
    }

    /// What a matched row satisfies: the bounds, the membership test and the
    /// bands, in that order. DataFusion evaluates a conjunction left to right
    /// on the rows still undecided, so the bands, a test per range, run only
    /// on rows the membership test admits, while the reader prunes with every
    /// conjunct. An `IN` list stands alone.
    fn combined(&self) -> Arc<dyn PhysicalExpr> {
        if self.in_list {
            return Arc::clone(&self.member);
        }
        conjunction([self.range.clone(), Some(Arc::clone(&self.member)), self.bands.clone()])
            .expect("the membership test is always present")
    }
}

/// `AND` of the present `parts`, left to right; `None` when none is.
fn conjunction<const N: usize>(
    parts: [Option<Arc<dyn PhysicalExpr>>; N],
) -> Option<Arc<dyn PhysicalExpr>> {
    parts.into_iter().flatten().reduce(|left, right| {
        Arc::new(BinaryExpr::new(left, Operator::And, right)) as Arc<dyn PhysicalExpr>
    })
}

/// Whether file statistics order `data_type`'s values as comparison does, so
/// a staged minimum and maximum can prune files. Floats are left out: a NaN
/// sits outside a file's recorded bounds.
fn orderable(data_type: &DataType) -> bool {
    data_type.is_integer()
        || matches!(
            data_type,
            DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
                | DataType::Date32
                | DataType::Date64
                | DataType::Timestamp(_, _)
                | DataType::Decimal128(_, _)
                | DataType::Decimal256(_, _)
                | DataType::Boolean
        )
}

/// Refuse a staged column `name` of type `staged` for a table column of type
/// `table` unless its values widen to `table` without loss ([`widens`]).
fn check_staged_type(name: &str, staged: &DataType, table: &DataType) -> crate::Result<()> {
    if widens(staged, table) {
        return Ok(());
    }
    Err(DuckLakeError::InvalidConfig(format!(
        "column `{name}`: expected {table}, got {staged}"
    )))
}

/// Whether every value of `staged` converts to `table` without loss, by the
/// rules of the [module docs](self): equal types, and the lossless numeric,
/// string, binary, date and timestamp widenings, applied recursively to the
/// children of lists, structs and maps. Nullability, field ids and metadata
/// are not compared.
fn widens(staged: &DataType, table: &DataType) -> bool {
    use DataType::*;
    use arrow::datatypes::TimeUnit;
    let unit_rank = |unit: &TimeUnit| match unit {
        TimeUnit::Second => 0,
        TimeUnit::Millisecond => 1,
        TimeUnit::Microsecond => 2,
        TimeUnit::Nanosecond => 3,
    };
    let decimal = |data_type: &DataType| match data_type {
        Decimal32(precision, scale)
        | Decimal64(precision, scale)
        | Decimal128(precision, scale)
        | Decimal256(precision, scale) => Some((i16::from(*precision), i16::from(*scale))),
        _ => None,
    };
    match (staged, table) {
        (Int8, Int8 | Int16 | Int32 | Int64)
        | (Int16, Int16 | Int32 | Int64)
        | (Int32, Int32 | Int64)
        | (Int64, Int64)
        | (UInt8, UInt8 | UInt16 | UInt32 | UInt64 | Int16 | Int32 | Int64)
        | (UInt16, UInt16 | UInt32 | UInt64 | Int32 | Int64)
        | (UInt32, UInt32 | UInt64 | Int64)
        | (UInt64, UInt64)
        | (Float32, Float32 | Float64)
        | (Float64, Float64)
        | (Utf8 | LargeUtf8 | Utf8View, Utf8 | LargeUtf8 | Utf8View)
        | (
            Binary | LargeBinary | BinaryView | FixedSizeBinary(_),
            Binary | LargeBinary | BinaryView,
        )
        | (Date32 | Date64, Date32 | Date64) => true,
        (FixedSizeBinary(staged), FixedSizeBinary(table)) => staged == table,
        (Timestamp(staged_unit, staged_tz), Timestamp(table_unit, table_tz)) => {
            staged_tz == table_tz && unit_rank(staged_unit) <= unit_rank(table_unit)
        },
        (List(staged) | LargeList(staged), List(table) | LargeList(table)) => {
            widens(staged.data_type(), table.data_type())
        },
        (FixedSizeList(staged, staged_size), FixedSizeList(table, table_size)) => {
            staged_size == table_size && widens(staged.data_type(), table.data_type())
        },
        (Struct(staged), Struct(table)) => {
            staged.len() == table.len()
                && staged.iter().zip(table.iter()).all(|(staged, table)| {
                    staged.name() == table.name() && widens(staged.data_type(), table.data_type())
                })
        },
        (Map(staged, staged_sorted), Map(table, table_sorted)) if staged_sorted == table_sorted => {
            match (staged.data_type(), table.data_type()) {
                // Entries are `(key, value)` by position, whatever they are named.
                (Struct(staged), Struct(table)) => {
                    staged.len() == table.len()
                        && staged
                            .iter()
                            .zip(table.iter())
                            .all(|(staged, table)| widens(staged.data_type(), table.data_type()))
                },
                _ => false,
            }
        },
        _ => match (decimal(staged), decimal(table)) {
            (Some((precision, scale)), Some((table_precision, table_scale))) => {
                table_scale >= scale && table_precision - table_scale >= precision - scale
            },
            _ => staged == table,
        },
    }
}

/// A staged `column` (checked by [`check_staged_type`]) in `field`'s type. A
/// conversion can still fail on a value its type should not hold (a decimal
/// past its precision, a timestamp out of a finer unit's range, a NULL map
/// key: every other nested field of a table is nullable), with
/// [`DuckLakeError::InvalidConfig`].
fn conform_column(column: &ArrayRef, field: &arrow::datatypes::Field) -> crate::Result<ArrayRef> {
    let target = field.data_type();
    let invalid = |error: &dyn fmt::Display| {
        DuckLakeError::InvalidConfig(format!("column `{}`: {error}", field.name()))
    };
    let column = if column.data_type().equals_datatype(target) {
        Arc::clone(column)
    } else {
        // A `Date64` to `Date32` cast truncates a value that is not a whole
        // day: refused, as the widening is lossless only for whole days.
        if !date64_whole_days(column.as_ref()).map_err(|error| invalid(&error))? {
            return Err(invalid(&"a Date64 value is not a whole day"));
        }
        let options = arrow::compute::CastOptions {
            safe: false,
            ..Default::default()
        };
        arrow::compute::cast_with_options(column, target, &options)
            .map_err(|error| invalid(&error))?
    };
    crate::column_rename::coerce_column(&column, target).map_err(|error| invalid(&error))
}

/// Whether every valid `Date64` value of `column`, at any depth of a list,
/// struct or map, is a whole day. Only those values are read: a value under a
/// NULL parent, or of any other type, is not.
fn date64_whole_days(column: &dyn Array) -> Result<bool, arrow::error::ArrowError> {
    use arrow::array::{AsArray, make_array};
    use arrow::buffer::NullBuffer;
    use arrow::datatypes::Date64Type;
    const DAY_MILLIS: i64 = 86_400_000;
    if !has_date64(column.data_type()) {
        return Ok(true);
    }
    let valid = (0..column.len()).filter(|row| column.is_valid(*row));
    match column.data_type() {
        DataType::Date64 => Ok(column
            .as_primitive::<Date64Type>()
            .iter()
            .flatten()
            .all(|millis| millis % DAY_MILLIS == 0)),
        DataType::List(_) => {
            let list = column.as_list::<i32>();
            for row in valid {
                if !date64_whole_days(list.value(row).as_ref())? {
                    return Ok(false);
                }
            }
            Ok(true)
        },
        DataType::LargeList(_) => {
            let list = column.as_list::<i64>();
            for row in valid {
                if !date64_whole_days(list.value(row).as_ref())? {
                    return Ok(false);
                }
            }
            Ok(true)
        },
        DataType::FixedSizeList(..) => {
            let list = column.as_fixed_size_list();
            for row in valid {
                if !date64_whole_days(list.value(row).as_ref())? {
                    return Ok(false);
                }
            }
            Ok(true)
        },
        DataType::Map(..) => {
            let map = column.as_map();
            for row in valid {
                if !date64_whole_days(&map.value(row))? {
                    return Ok(false);
                }
            }
            Ok(true)
        },
        DataType::Struct(_) => {
            let parent = column.as_struct();
            for child in parent.columns() {
                // The child's values under a NULL row are not the row's.
                let nulls = NullBuffer::union(parent.nulls(), child.nulls());
                let child = make_array(child.to_data().into_builder().nulls(nulls).build()?);
                if !date64_whole_days(child.as_ref())? {
                    return Ok(false);
                }
            }
            Ok(true)
        },
        _ => Ok(true),
    }
}

/// Whether `data_type` holds a `Date64`, at any depth.
fn has_date64(data_type: &DataType) -> bool {
    match data_type {
        DataType::Date64 => true,
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => has_date64(field.data_type()),
        DataType::Struct(fields) => fields.iter().any(|field| has_date64(field.data_type())),
        _ => false,
    }
}

/// Whether `data_type` holds a float, at any depth.
fn has_float(data_type: &DataType) -> bool {
    match data_type {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => true,
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => has_float(field.data_type()),
        DataType::Struct(fields) => fields.iter().any(|field| has_float(field.data_type())),
        DataType::Dictionary(_, value) => has_float(value),
        _ => false,
    }
}

/// `column` with every float zero positive and every NaN one NaN, at any
/// depth of a list, struct or map, so the row format, which orders floats by
/// their bits, compares them as DuckDB does.
fn canonical_floats(column: ArrayRef) -> DataFusionResult<ArrayRef> {
    use arrow::array::{
        AsArray, FixedSizeListArray, LargeListArray, ListArray, MapArray, StructArray,
    };
    use arrow::datatypes::{Float32Type, Float64Type};
    if !has_float(column.data_type()) {
        return Ok(column);
    }
    Ok(match column.data_type() {
        DataType::Float64 => Arc::new(arrow::compute::kernels::arity::unary::<_, _, Float64Type>(
            column.as_primitive::<Float64Type>(),
            |value| {
                if value.is_nan() {
                    f64::NAN
                } else {
                    value + 0.0
                }
            },
        )),
        DataType::Float32 => Arc::new(arrow::compute::kernels::arity::unary::<_, _, Float32Type>(
            column.as_primitive::<Float32Type>(),
            |value| {
                if value.is_nan() {
                    f32::NAN
                } else {
                    value + 0.0
                }
            },
        )),
        DataType::Struct(fields) => {
            let array = column.as_struct();
            let children = array
                .columns()
                .iter()
                .map(|child| canonical_floats(Arc::clone(child)))
                .collect::<DataFusionResult<Vec<_>>>()?;
            Arc::new(StructArray::try_new(
                fields.clone(),
                children,
                array.nulls().cloned(),
            )?)
        },
        DataType::List(field) => {
            let array = column.as_list::<i32>();
            Arc::new(ListArray::try_new(
                Arc::clone(field),
                array.offsets().clone(),
                canonical_floats(Arc::clone(array.values()))?,
                array.nulls().cloned(),
            )?)
        },
        DataType::LargeList(field) => {
            let array = column.as_list::<i64>();
            Arc::new(LargeListArray::try_new(
                Arc::clone(field),
                array.offsets().clone(),
                canonical_floats(Arc::clone(array.values()))?,
                array.nulls().cloned(),
            )?)
        },
        DataType::FixedSizeList(field, size) => {
            let array = column.as_fixed_size_list();
            Arc::new(FixedSizeListArray::try_new(
                Arc::clone(field),
                *size,
                canonical_floats(Arc::clone(array.values()))?,
                array.nulls().cloned(),
            )?)
        },
        DataType::Map(field, ordered) => {
            let array = column.as_map();
            let entries = canonical_floats(Arc::new(array.entries().clone()))?;
            Arc::new(MapArray::try_new(
                Arc::clone(field),
                array.offsets().clone(),
                entries.as_struct().clone(),
                array.nulls().cloned(),
                *ordered,
            )?)
        },
        // A float in a list view or dictionary is compared by its bits.
        _ => column,
    })
}

/// The key columns `names` of a staged batch (from
/// [`MutationContext::conform`]), found by name.
fn staged_key_columns(batch: &RecordBatch, names: &[String]) -> crate::Result<Vec<ArrayRef>> {
    names
        .iter()
        .map(|name| {
            let column = batch.column_by_name(name).ok_or_else(|| {
                DuckLakeError::InvalidConfig(format!("staged keys have no column '{name}'"))
            })?;
            canonical_floats(Arc::clone(column)).map_err(from_df)
        })
        .collect()
}

/// A key column of the table's rows in its table type `data_type`.
fn table_key_column(column: &ArrayRef, data_type: &DataType) -> DataFusionResult<ArrayRef> {
    canonical_floats(crate::column_rename::coerce_column(column, data_type)?)
}

/// The key columns `names` of a batch of the table's rows, found by name.
fn table_key_columns(
    batch: &RecordBatch,
    names: &[String],
    types: &[DataType],
) -> crate::Result<Vec<ArrayRef>> {
    names
        .iter()
        .zip(types)
        .map(|(name, data_type)| {
            let column = batch.column_by_name(name).ok_or_else(|| {
                DuckLakeError::Internal(format!("table rows have no key column '{name}'"))
            })?;
            table_key_column(column, data_type).map_err(from_df)
        })
        .collect()
}

fn all_valid(columns: &[ArrayRef], rows: usize) -> BooleanArray {
    let mut out = BooleanBuilder::with_capacity(rows);
    for row in 0..rows {
        out.append_value(columns.iter().all(|column| column.is_valid(row)));
    }
    out.finish()
}

/// The staged keys, each with the staged row that carries it, shared by
/// every copy of a [`KeyMembership`].
struct SharedKeys {
    converter: RowConverter,
    /// The key columns' types, in key order.
    types: Vec<DataType>,
    rows: HashMap<Box<[u8]>, usize>,
}

impl SharedKeys {
    /// Which rows of the key `columns` (in `types`) carry a staged key; a
    /// NULL in any key column matches nothing.
    fn contains(&self, columns: &[ArrayRef], rows: usize) -> DataFusionResult<BooleanArray> {
        let encoded = self.converter.convert_columns(columns)?;
        let valid = all_valid(columns, rows);
        let mut out = BooleanBuilder::with_capacity(rows);
        for row in 0..rows {
            out.append_value(valid.value(row) && self.rows.contains_key(encoded.row(row).as_ref()));
        }
        Ok(out.finish())
    }
}

/// [`SharedKeys`] compared and hashed by identity, so a [`KeyMembership`]
/// equals only its own copies.
struct KeySetRef(SharedKeys);

/// `(k...) IN staged keys`, over the key columns: true for a row whose key is
/// one of the staged ones, false otherwise (a NULL key included).
#[derive(Clone)]
struct KeyMembership {
    columns: Vec<Arc<dyn PhysicalExpr>>,
    keys: Arc<KeySetRef>,
}

impl fmt::Debug for KeyMembership {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeyMembership")
            .field("columns", &self.columns)
            .field("keys", &self.keys.0.rows.len())
            .finish()
    }
}

impl fmt::Display for KeyMembership {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "(")?;
        for (index, column) in self.columns.iter().enumerate() {
            if index > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{column}")?;
        }
        write!(f, ") IN <{} staged keys>", self.keys.0.rows.len())
    }
}

impl PartialEq for KeyMembership {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.keys, &other.keys) && self.columns == other.columns
    }
}

impl Eq for KeyMembership {}

impl Hash for KeyMembership {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (Arc::as_ptr(&self.keys) as usize).hash(state);
        self.columns.hash(state);
    }
}

impl PhysicalExpr for KeyMembership {
    fn data_type(&self, _input_schema: &Schema) -> DataFusionResult<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, _input_schema: &Schema) -> DataFusionResult<bool> {
        Ok(false)
    }

    fn evaluate(&self, batch: &RecordBatch) -> DataFusionResult<ColumnarValue> {
        let rows = batch.num_rows();
        let keys = &self.keys.0;
        let columns = self
            .columns
            .iter()
            .zip(&keys.types)
            .map(|(column, data_type)| {
                let values = column.evaluate(batch)?.into_array(rows)?;
                table_key_column(&values, data_type)
            })
            .collect::<DataFusionResult<Vec<_>>>()?;
        Ok(ColumnarValue::Array(Arc::new(
            keys.contains(&columns, rows)?,
        )))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        self.columns.iter().collect()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> DataFusionResult<Arc<dyn PhysicalExpr>> {
        if children.len() != self.columns.len() {
            return Err(DataFusionError::Internal(format!(
                "key membership over {} columns given {} children",
                self.columns.len(),
                children.len()
            )));
        }
        Ok(Arc::new(Self {
            columns: children,
            keys: Arc::clone(&self.keys),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

pub(crate) fn from_df(error: DataFusionError) -> DuckLakeError {
    match error {
        DataFusionError::External(inner) => match inner.downcast::<DuckLakeError>() {
            Ok(error) => *error,
            Err(inner) => DuckLakeError::DataFusion(DataFusionError::External(inner)),
        },
        other => DuckLakeError::DataFusion(other),
    }
}

fn to_df(error: DuckLakeError) -> DataFusionError {
    DataFusionError::External(Box::new(error))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int64Array as I64, StringArray};
    use arrow::datatypes::Field;

    /// The whole-day check reads only `Date64` values: a struct whose float
    /// sibling widens holds a signaling NaN, whose payload a round trip
    /// through `Float64` changes, and still conforms; a `Date64` that is not
    /// a whole day is refused, and one under a NULL struct row is not read.
    /// Guards against comparing the whole round-tripped column.
    #[test]
    fn date64_check_reads_only_dates() {
        use arrow::array::{Date64Array, Float32Array, StructArray};
        use arrow::buffer::NullBuffer;
        const DAY: i64 = 86_400_000;
        let staged_fields =
            vec![Field::new("d", DataType::Date64, true), Field::new("f", DataType::Float32, true)];
        let table_fields =
            vec![Field::new("d", DataType::Date32, true), Field::new("f", DataType::Float64, true)];
        let column = |days: Vec<i64>, nulls: Option<NullBuffer>| -> ArrayRef {
            let rows = days.len();
            Arc::new(StructArray::new(
                staged_fields.clone().into(),
                vec![
                    Arc::new(Date64Array::from(days)),
                    Arc::new(Float32Array::from(vec![f32::from_bits(0x7f80_0001); rows])),
                ],
                nulls,
            ))
        };
        let target = Field::new("s", DataType::Struct(table_fields.into()), true);

        let conformed = conform_column(&column(vec![DAY, -3 * DAY], None), &target).unwrap();
        assert_eq!(conformed.len(), 2);
        let refused = conform_column(&column(vec![DAY, DAY + 1], None), &target).unwrap_err();
        assert!(refused.to_string().contains("not a whole day"), "{refused}");
        let hidden = column(
            vec![DAY, DAY + 1],
            Some(NullBuffer::from(vec![true, false])),
        );
        conform_column(&hidden, &target).unwrap();
    }

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("name", DataType::Utf8, true),
        ]))
    }

    fn batch(ids: Vec<Option<i64>>, names: Vec<Option<&str>>) -> RecordBatch {
        RecordBatch::try_new(
            schema(),
            vec![Arc::new(I64::from(ids)), Arc::new(StringArray::from(names))],
        )
        .unwrap()
    }

    #[test]
    fn membership_ignores_null_keys_and_matches_values() {
        let staged = batch(
            vec![Some(1), None, Some(3)],
            vec![Some("a"), Some("b"), None],
        );
        let keys = KeySet::build(&schema(), &[0], &[staged]).unwrap();
        assert_eq!(keys.keys.0.rows.len(), 2);
        let probe = batch(vec![Some(3), None, Some(2), Some(1)], vec![None; 4]);
        let mask = keys.contains(&probe).unwrap();
        assert_eq!(
            mask.iter().map(Option::unwrap).collect::<Vec<_>>(),
            vec![true, false, false, true]
        );
        let predicate = keys.predicate(&schema(), &[0]).unwrap().combined();
        let mask = predicate.evaluate(&probe).unwrap().into_array(4).unwrap();
        let mask = mask.as_any().downcast_ref::<BooleanArray>().unwrap();
        assert_eq!(
            mask.iter()
                .map(|value| value == Some(true))
                .collect::<Vec<_>>(),
            vec![true, false, false, true]
        );
    }

    #[test]
    fn composite_keys_match_on_every_column() {
        let staged = batch(vec![Some(1), Some(1)], vec![Some("a"), Some("b")]);
        let keys = KeySet::build(&schema(), &[0, 1], &[staged]).unwrap();
        let probe = batch(
            vec![Some(1), Some(1), Some(2)],
            vec![Some("b"), Some("c"), Some("a")],
        );
        let mask = keys.contains(&probe).unwrap();
        assert_eq!(
            mask.iter().map(Option::unwrap).collect::<Vec<_>>(),
            vec![true, false, false]
        );
        assert_eq!(keys.staged_rows(&probe.slice(0, 1)).unwrap()[0], 1);
    }

    #[test]
    fn a_key_staged_twice_keeps_its_last_row() {
        let staged = batch(vec![Some(1), Some(1)], vec![Some("a"), Some("b")]);
        let keys = KeySet::build(&schema(), &[0], &[staged]).unwrap();
        let probe = batch(vec![Some(1)], vec![None]);
        assert_eq!(keys.staged_rows(&probe).unwrap()[0], 1);
    }

    #[test]
    fn staged_types_widen_without_loss_only() {
        use arrow::datatypes::{Fields, TimeUnit};
        let utc = Some(Arc::from("UTC"));
        let accepted = [
            (DataType::Int8, DataType::Int64),
            (DataType::Int32, DataType::Int64),
            (DataType::UInt8, DataType::Int16),
            (DataType::UInt32, DataType::UInt64),
            (DataType::UInt32, DataType::Int64),
            (DataType::Float32, DataType::Float64),
            (DataType::Decimal128(5, 2), DataType::Decimal128(10, 3)),
            (DataType::Decimal256(10, 2), DataType::Decimal128(12, 2)),
            (DataType::Decimal32(4, 1), DataType::Decimal128(4, 1)),
            (DataType::Utf8View, DataType::Utf8),
            (DataType::LargeUtf8, DataType::Utf8View),
            (DataType::BinaryView, DataType::LargeBinary),
            (DataType::FixedSizeBinary(16), DataType::Binary),
            (DataType::Date64, DataType::Date32),
            (
                DataType::Timestamp(TimeUnit::Millisecond, utc.clone()),
                DataType::Timestamp(TimeUnit::Microsecond, utc.clone()),
            ),
            (
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                DataType::LargeList(Arc::new(Field::new("element", DataType::Int64, false))),
            ),
            (
                DataType::Struct(Fields::from(vec![Field::new("a", DataType::Float32, true)])),
                DataType::Struct(Fields::from(vec![Field::new(
                    "a",
                    DataType::Float64,
                    false,
                )])),
            ),
        ];
        for (staged, table) in accepted {
            assert!(widens(&staged, &table), "{staged} -> {table}");
        }
        let refused = [
            (DataType::Utf8, DataType::Int64),
            (DataType::Int64, DataType::Int32),
            (DataType::Int8, DataType::UInt64),
            (DataType::UInt64, DataType::Int64),
            (DataType::Float64, DataType::Int64),
            (DataType::Int32, DataType::Float64),
            (DataType::Float64, DataType::Float32),
            (DataType::Decimal128(5, 2), DataType::Decimal128(5, 3)),
            (DataType::Decimal128(5, 2), DataType::Decimal128(4, 1)),
            (DataType::Decimal128(3, 1), DataType::Int32),
            (DataType::Utf8, DataType::Binary),
            (DataType::Binary, DataType::FixedSizeBinary(16)),
            (
                DataType::Date32,
                DataType::Timestamp(TimeUnit::Microsecond, None),
            ),
            (
                DataType::Timestamp(TimeUnit::Microsecond, None),
                DataType::Timestamp(TimeUnit::Millisecond, None),
            ),
            (
                DataType::Timestamp(TimeUnit::Microsecond, None),
                DataType::Timestamp(TimeUnit::Microsecond, utc),
            ),
            (
                DataType::Struct(Fields::from(vec![Field::new("b", DataType::Int64, true)])),
                DataType::Struct(Fields::from(vec![Field::new("a", DataType::Int64, true)])),
            ),
            (
                DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            ),
            (DataType::Null, DataType::Int64),
        ];
        for (staged, table) in refused {
            assert!(!widens(&staged, &table), "{staged} -> {table}");
        }
        // A map's sorted flag is part of its type: Arrow casts no map to one
        // of the other flag, so a staged map of the other flag gets the
        // typed error before any value is converted.
        let entries = Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::Int32, true),
            ])),
            false,
        ));
        let sorted = DataType::Map(Arc::clone(&entries), true);
        let unsorted = DataType::Map(entries, false);
        assert!(widens(&unsorted, &unsorted));
        assert!(
            check_staged_type("m", &sorted, &unsorted)
                .unwrap_err()
                .to_string()
                .contains("column `m`: expected Map(")
        );
        assert_eq!(
            check_staged_type("id", &DataType::Utf8, &DataType::Int64)
                .unwrap_err()
                .to_string(),
            DuckLakeError::InvalidConfig("column `id`: expected Int64, got Utf8".to_string())
                .to_string()
        );
    }

    /// `-0.0` reads as `0.0` and every NaN as one NaN inside a list and a
    /// map, as at the top level and in a struct.
    #[test]
    fn canonical_floats_reach_list_and_map_values() {
        use arrow::array::{
            AsArray, Float64Array, Float64Builder, ListArray, MapBuilder, StringBuilder,
        };
        use arrow::datatypes::Float64Type;
        let canonical = |values: &Float64Array| -> Vec<u64> {
            values
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect()
        };
        let expected = vec![0.0f64.to_bits(), f64::NAN.to_bits(), 1.5f64.to_bits()];
        let negative_nan = f64::from_bits(f64::NAN.to_bits() | (1 << 63) | 1);

        let list = ListArray::from_iter_primitive::<Float64Type, _, _>(vec![
            Some(vec![Some(-0.0), Some(negative_nan)]),
            Some(vec![Some(1.5)]),
        ]);
        let canon = canonical_floats(Arc::new(list)).unwrap();
        assert_eq!(
            canonical(
                canon
                    .as_list::<i32>()
                    .values()
                    .as_primitive::<Float64Type>()
            ),
            expected
        );

        let mut map = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
        map.keys().append_value("a");
        map.values().append_value(-0.0);
        map.keys().append_value("b");
        map.values().append_value(negative_nan);
        map.append(true).unwrap();
        map.keys().append_value("c");
        map.values().append_value(1.5);
        map.append(true).unwrap();
        let canon = canonical_floats(Arc::new(map.finish())).unwrap();
        assert_eq!(
            canonical(canon.as_map().values().as_primitive::<Float64Type>()),
            expected
        );
    }

    #[test]
    fn nested_float_keys_compare_numerically() {
        use arrow::array::{Float64Array, StructArray};
        use arrow::datatypes::Fields;
        let fields = Fields::from(vec![Field::new("f", DataType::Float64, true)]);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Struct(fields.clone()),
            true,
        )]));
        let rows = |values: Vec<f64>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(StructArray::new(
                    fields.clone(),
                    vec![Arc::new(Float64Array::from(values))],
                    None,
                ))],
            )
            .unwrap()
        };
        let keys = KeySet::build(&schema, &[0], &[rows(vec![-0.0, f64::NAN])]).unwrap();
        assert!(keys.single.is_none(), "a nested float key is no IN list");
        let probe = rows(vec![0.0, -f64::NAN, 1.0]);
        assert_eq!(
            keys.contains(&probe)
                .unwrap()
                .iter()
                .map(Option::unwrap)
                .collect::<Vec<_>>(),
            vec![true, true, false]
        );
    }

    #[test]
    fn a_long_in_list_prunes_by_its_bands() {
        let few = batch(vec![Some(1), Some(5)], vec![None; 2]);
        let keys = KeySet::build(&schema(), &[0], &[few]).unwrap();
        assert!(keys.predicate(&schema(), &[0]).unwrap().in_list);
        let many = batch((0..25).map(Some).collect(), vec![None; 25]);
        let keys = KeySet::build(&schema(), &[0], &[many]).unwrap();
        let predicate = keys.predicate(&schema(), &[0]).unwrap();
        assert!(!predicate.in_list && predicate.range.is_some());
        // 25 values, each a band of its own: an `OR` of equalities, which
        // file statistics read, where the bounds would span the gaps.
        let bands = predicate.bands.as_ref().expect("past the list, bands");
        assert_eq!(bands.to_string().matches(" OR ").count(), 24, "{bands}");
        let prune = predicate.range_or_true();
        let prune = datafusion::physical_expr::split_conjunction(&prune);
        assert_eq!(
            prune.last().unwrap().to_string(),
            bands.to_string(),
            "files prune by the bounds and the bands"
        );
        // The bands are the last conjunct a row is tested with, so they run
        // only on the rows the membership test admits.
        let combined = predicate.combined();
        let combined = datafusion::physical_expr::split_conjunction(&combined);
        let [.., member, last] = combined.as_slice() else {
            panic!("bounds, membership and bands");
        };
        assert_eq!(last.to_string(), bands.to_string());
        assert_eq!(member.to_string(), predicate.member.to_string());
    }

    /// Up to [`KEY_BANDS`] values each get a range of their own; past it the
    /// cuts fall at the widest gaps, so two clusters stay two groups of
    /// ranges with nothing between them, and every value is covered.
    #[test]
    fn key_bands_cut_at_the_widest_gaps() {
        let few: Vec<ScalarValue> = [9, 1, 5].map(|v| ScalarValue::Int64(Some(v))).into();
        assert_eq!(
            key_bands(&few).unwrap(),
            [1, 5, 9].map(|v| (ScalarValue::Int64(Some(v)), ScalarValue::Int64(Some(v))))
        );

        let low = 0..500i64;
        let high = 1_000_000..1_000_500i64;
        let values: Vec<ScalarValue> = low
            .clone()
            .chain(high.clone())
            .rev()
            .map(|v| ScalarValue::Int64(Some(v)))
            .collect();
        let bands = key_bands(&values).unwrap();
        assert!(bands.len() <= KEY_BANDS);
        assert!(
            !bands
                .iter()
                .any(|(lo, hi)| lo <= &ScalarValue::Int64(Some(499))
                    && hi >= &ScalarValue::Int64(Some(1_000_000))),
            "no range may span the gap between the clusters: {bands:?}"
        );
        for value in &values {
            assert!(bands.iter().any(|(lo, hi)| lo <= value && value <= hi));
        }
        assert!(
            bands.windows(2).all(|pair| pair[0].1 < pair[1].0),
            "ranges are in order"
        );
    }

    /// Strings rank gaps by how early two consecutive values differ.
    #[test]
    fn string_key_bands_keep_clusters_apart() {
        let values: Vec<ScalarValue> = (0..200)
            .map(|i| format!("tenant-a/{i:05}"))
            .chain((0..200).map(|i| format!("tenant-z/{i:05}")))
            .map(|v| ScalarValue::Utf8(Some(v)))
            .collect();
        let bands = key_bands(&values).unwrap();
        let last_a = ScalarValue::Utf8(Some("tenant-a/00199".into()));
        let first_z = ScalarValue::Utf8(Some("tenant-z/00000".into()));
        assert!(
            !bands.iter().any(|(lo, hi)| lo <= &last_a && hi >= &first_z),
            "no range may span the two tenants"
        );
        for value in &values {
            assert!(bands.iter().any(|(lo, hi)| lo <= value && value <= hi));
        }
    }

    /// The bands never change which rows match: the membership test beside
    /// them decides, and every staged value lies in a band.
    #[test]
    fn bands_select_exactly_the_staged_keys() {
        let ids: Vec<Option<i64>> = (0..100)
            .map(|i| Some(i * 10))
            .chain((0..100).map(|i| Some(1_000_000 + i)))
            .collect();
        let n = ids.len();
        let keys = KeySet::build(&schema(), &[0], &[batch(ids, vec![None; n])]).unwrap();
        let combined = keys.predicate(&schema(), &[0]).unwrap().combined();
        let probe = batch(
            vec![Some(0), Some(5), Some(990), Some(500_000), Some(1_000_099), None],
            vec![None; 6],
        );
        let mask = combined.evaluate(&probe).unwrap().into_array(6).unwrap();
        let mask = mask.as_any().downcast_ref::<BooleanArray>().unwrap();
        assert_eq!(
            mask.iter().map(|v| v == Some(true)).collect::<Vec<_>>(),
            vec![true, false, true, false, true, false]
        );
    }

    /// The Parquet reader skips the row groups between two clusters of
    /// staged keys. With only the keys' overall bounds it reads all four.
    #[tokio::test]
    async fn the_reader_skips_row_groups_between_clusters() {
        use datafusion::datasource::listing::PartitionedFile;
        use datafusion::datasource::physical_plan::FileScanConfigBuilder;
        use datafusion::datasource::source::DataSourceExec;
        use datafusion::execution::object_store::ObjectStoreUrl;
        use datafusion::physical_plan::{
            ExecutionPlan, collect, display::DisplayableExecutionPlan,
        };
        use datafusion::prelude::SessionContext;
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::WriterProperties;

        const GROUP: i64 = 1000;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys.parquet");
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(GROUP as usize))
            .build();
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), schema(), Some(props))
                .unwrap();
        let rows = 4 * GROUP as usize;
        writer
            .write(&batch((0..4 * GROUP).map(Some).collect(), vec![None; rows]))
            .unwrap();
        writer.close().unwrap();
        let size = std::fs::metadata(&path).unwrap().len();

        // 50 keys in the first row group and 50 in the last.
        let ids: Vec<Option<i64>> = (0..50).chain(3 * GROUP..3 * GROUP + 50).map(Some).collect();
        let keys = KeySet::build(&schema(), &[0], &[batch(ids, vec![None; 100])]).unwrap();
        let predicate = keys.predicate(&schema(), &[0]).unwrap();

        let ctx = SessionContext::new();
        let matched = |predicate: Arc<dyn PhysicalExpr>| {
            let ctx = &ctx;
            let path = &path;
            async move {
                let source = crate::table::session_parquet_source(&ctx.state(), schema())
                    .with_predicate(predicate);
                let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
                    FileScanConfigBuilder::new(
                        ObjectStoreUrl::local_filesystem(),
                        Arc::new(source),
                    )
                    .with_file(PartitionedFile::new(path.to_str().unwrap(), size))
                    .build(),
                );
                collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
                DisplayableExecutionPlan::with_metrics(plan.as_ref())
                    .indent(true)
                    .to_string()
            }
        };

        let bounds: Arc<dyn PhysicalExpr> = {
            let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("id", 0));
            Arc::new(BinaryExpr::new(
                Arc::new(BinaryExpr::new(
                    Arc::clone(&column),
                    Operator::GtEq,
                    Arc::new(Literal::new(ScalarValue::Int64(Some(0)))),
                )),
                Operator::And,
                Arc::new(BinaryExpr::new(
                    column,
                    Operator::LtEq,
                    Arc::new(Literal::new(ScalarValue::Int64(Some(3 * GROUP + 49)))),
                )),
            ))
        };
        let by_bounds = matched(Arc::new(BinaryExpr::new(
            bounds,
            Operator::And,
            Arc::clone(&predicate.member),
        )))
        .await;
        assert!(
            by_bounds.contains("row_groups_pruned_statistics=4 total → 4 matched"),
            "the keys' overall bounds span every row group:\n{by_bounds}"
        );
        let by_bands = matched(predicate.combined()).await;
        assert!(
            by_bands.contains("row_groups_pruned_statistics=4 total → 2 matched"),
            "the bands read only the two row groups holding keys:\n{by_bands}"
        );
    }

    #[test]
    fn bounds_cover_the_staged_keys() {
        let staged = batch(vec![Some(5), Some(-2), None], vec![None; 3]);
        let keys = KeySet::build(&schema(), &[0], &[staged]).unwrap();
        assert_eq!(
            keys.bounds[0],
            Some((ScalarValue::Int64(Some(-2)), ScalarValue::Int64(Some(5))))
        );
    }
}
