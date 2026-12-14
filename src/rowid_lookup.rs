//! Find rows by `rowid`: where each lives, and the rows themselves.
//!
//! A row's `rowid` (DuckLake row lineage) is stable across updates, flushes and
//! compaction, but where the row lives is not. It may be
//!
//! - **inlined** in the catalog (`ducklake_inlined_data_<table_id>_<version>`),
//!   where its id is a column of the inlined table;
//! - in a Parquet file that **embeds** a `_ducklake_internal_row_id` column (a
//!   flush, an `UPDATE`'s new row versions, a merge or rewrite), where its id is
//!   that column's value. Such a file may still record a `row_id_start` (a flush
//!   records its smallest row id) and its ids need not be contiguous, so
//!   `row_id_start + position` names the wrong row;
//! - in any other Parquet file, at position `rowid - row_id_start`.
//!
//! [`DuckLakeTable::locate_rowids`] answers where each live row is,
//! [`DuckLakeTable::read_columns_by_rowid`] reads the columns a caller asks
//! for of each, with its `rowid`, and `DuckLakeTable::read_rows_by_rowid`
//! (with the `write` feature) reads them whole, all at the table's snapshot
//! and without the caller knowing which case applies.
//! [`DuckLakeTable::file_row_id_layout`] tells, for one file, which of the two
//! Parquet cases it is.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::array::ArrayRef;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion::catalog::{Session, TableProvider};
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::parquet::arrow::arrow_reader::{RowSelection, RowSelector};
use futures::future::BoxFuture;

use futures::{StreamExt, TryStreamExt};

use crate::DuckLakeError;
use crate::metadata_provider::{DuckLakeInlinedData, DuckLakeTableFile};
use crate::table::DuckLakeTable;

/// A selection of `positions` out of a file of `rows` rows.
pub(crate) fn positions_selection(positions: &HashSet<i64>, rows: i64) -> RowSelection {
    let mut sorted: Vec<i64> = positions
        .iter()
        .copied()
        .filter(|p| (0..rows).contains(p))
        .collect();
    sorted.sort_unstable();
    let runs = || position_runs(sorted.iter().copied());
    runs_selection(runs(), rows, runs_selector_count(runs(), rows))
}

/// Sorted positions as inclusive runs `(first, last)` of consecutive
/// positions, a position given more than once counted once.
pub(crate) fn position_runs(sorted: impl Iterator<Item = i64>) -> impl Iterator<Item = (i64, i64)> {
    let mut sorted = sorted.peekable();
    std::iter::from_fn(move || {
        let first = sorted.next()?;
        let mut last = first;
        while let Some(&next) = sorted.peek() {
            if next > last.saturating_add(1) {
                break;
            }
            last = next;
            sorted.next();
        }
        Some((first, last))
    })
}

/// How many selectors [`runs_selection`] makes of `runs` in a file of `rows`
/// rows.
pub(crate) fn runs_selector_count(runs: impl Iterator<Item = (i64, i64)>, rows: i64) -> usize {
    let (mut selectors, mut at) = (0usize, 0i64);
    for (first, last) in runs {
        selectors += usize::from(first > at) + 1;
        at = last + 1;
    }
    selectors + usize::from(rows > at)
}

/// A selection of a file of `rows` rows that reads `runs`, as
/// [`position_runs`] gives them and all within the file, and skips every
/// other row. `selectors` is their [`runs_selector_count`], so the selectors
/// are allocated once, at their size.
pub(crate) fn runs_selection(
    runs: impl Iterator<Item = (i64, i64)>,
    rows: i64,
    selectors: usize,
) -> RowSelection {
    let mut out = Vec::with_capacity(selectors);
    let mut at = 0i64;
    for (first, last) in runs {
        if first > at {
            out.push(RowSelector::skip((first - at) as usize));
        }
        out.push(RowSelector::select((last - first + 1) as usize));
        at = last + 1;
    }
    if rows > at {
        out.push(RowSelector::skip((rows - at) as usize));
    }
    debug_assert_eq!(out.len(), selectors);
    out.into()
}

/// Options for [`DuckLakeTable::read_columns_by_rowid_with`].
#[derive(Debug, Default, Clone, Copy)]
#[non_exhaustive]
pub struct RowIdReadOptions<'a> {
    /// Memory the read charges what it holds to:
    ///
    /// - each batch it reads, from a data file (its `rowid`, snapshot or
    ///   requested columns) or from a delete file, while it holds it;
    /// - the rows it keeps of them and of the inlined rows, until the result
    ///   is built;
    /// - a delete file read whole into the table's delete memo, estimated
    ///   from its row count before the read starts;
    /// - the result, before it is built.
    ///
    /// A batch is charged once the Parquet reader hands it over, so the read
    /// may exceed the pool by the batches in flight: one per file read at once
    /// (at most the session's `target_partitions`). A charge the pool refuses
    /// fails the read with the pool's
    /// [`DataFusionError::ResourcesExhausted`](datafusion::error::DataFusionError::ResourcesExhausted)
    /// (as [`DuckLakeError::DataFusion`]), with nothing more allocated for
    /// it, and the reservation back at its size before the call, as it is for
    /// a read cancelled by dropping its future. A read that returns leaves the
    /// reservation grown by the returned batch's memory size, for the caller to
    /// shrink when it drops the batch. `None` charges nothing.
    ///
    /// Not charged: the catalog's listing of the table's files, inlined rows
    /// and inlined deletions, which is read before the lookup starts, as a
    /// scan reads it; the files' footers and page indexes; the set of
    /// requested ids; and the delete memo's own positions, which its byte
    /// budget bounds.
    pub reservation: Option<&'a MemoryReservation>,
}

impl<'a> RowIdReadOptions<'a> {
    /// Charge what the read holds to `reservation`
    /// ([`Self::reservation`]).
    #[must_use]
    pub fn with_reservation(mut self, reservation: &'a MemoryReservation) -> Self {
        self.reservation = Some(reservation);
        self
    }
}

/// What a lookup by `rowid` charged and decoded so far.
pub(crate) struct RowIdReadAccounting<'a> {
    reservation: Option<&'a MemoryReservation>,
    /// Bytes this lookup grew `reservation` by and has not shrunk.
    grown: AtomicUsize,
    /// Rows decoded from data files.
    decoded: AtomicUsize,
}

impl<'a> RowIdReadAccounting<'a> {
    pub(crate) fn new(reservation: Option<&'a MemoryReservation>) -> Self {
        Self {
            reservation,
            grown: AtomicUsize::new(0),
            decoded: AtomicUsize::new(0),
        }
    }

    /// Count `rows` decoded from a data file.
    pub(crate) fn decoded(&self, rows: usize) {
        self.decoded.fetch_add(rows, Ordering::Relaxed);
    }

    /// Charge `bytes`, or fail with the pool's error when it refuses them.
    pub(crate) fn try_grow(&self, bytes: usize) -> datafusion::error::Result<()> {
        if let Some(reservation) = self.reservation {
            reservation.try_grow(bytes)?;
            self.grown.fetch_add(bytes, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Release `bytes` this lookup charged.
    pub(crate) fn shrink(&self, bytes: usize) {
        if let Some(reservation) = self.reservation {
            reservation.shrink(bytes);
            self.grown.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    /// Release every byte this lookup charged.
    pub(crate) fn release(&self) {
        let grown = self.grown.swap(0, Ordering::Relaxed);
        if let Some(reservation) = self.reservation {
            reservation.shrink(grown);
        }
    }

    /// An accounting charging the same reservation, so that a read whose
    /// failure the lookup survives can release what it charged, and only that.
    fn child(&self) -> RowIdReadAccounting<'a> {
        RowIdReadAccounting::new(self.reservation)
    }

    /// Keep what `child` charged and decoded as this lookup's.
    fn absorb(&self, child: RowIdReadAccounting<'_>) {
        self.grown
            .fetch_add(child.grown.swap(0, Ordering::Relaxed), Ordering::Relaxed);
        self.decoded(child.decoded.load(Ordering::Relaxed));
    }
}

impl Drop for RowIdReadAccounting<'_> {
    /// A read dropped before it finishes, cancelled with its future,
    /// releases what it charged.
    fn drop(&mut self) {
        self.release();
    }
}

/// What a lookup by `rowid` locates rows in ([`DuckLakeTable::rowid_sources`]).
pub(crate) struct RowIdSources {
    /// The inlined deletions of the table's files, by data file id.
    pub(crate) inlined_deletes: HashMap<i64, HashSet<i64>>,
    /// The inlined rows visible at the table's snapshot, with their ids.
    pub(crate) inlined: Vec<DuckLakeInlinedData>,
    /// The table's live data files.
    pub(crate) files: Vec<DuckLakeTableFile>,
}

/// What [`DuckLakeTable::locate_rowids`] read: where each row is, and the
/// inlined rows, the files and their inlined deletions it found them in.
struct Located {
    rows: Vec<RowIdLocation>,
    inlined: Vec<DuckLakeInlinedData>,
    files: Vec<DuckLakeTableFile>,
    #[cfg_attr(not(feature = "write"), allow(dead_code))]
    inlined_deletes: std::collections::HashMap<i64, HashSet<i64>>,
    /// What [`DuckLakeTable::read_ahead`] read of each file, by data file id.
    read_ahead: HashMap<i64, ReadAhead>,
}

/// One file's rows read at guessed positions while it was being located.
struct ReadAhead {
    /// The position guessed for each requested `rowid`.
    guesses: HashMap<i64, i64>,
    /// The rows read at the guessed positions, as `read_file_columns_at`
    /// returns them; charged to the read's accounting.
    parts: Vec<(Vec<ArrayRef>, arrow::array::Int64Array)>,
}

impl ReadAhead {
    /// The bytes [`Self::parts`] hold, as their read charged them.
    fn held(&self) -> usize {
        self.parts
            .iter()
            .map(|(columns, positions)| {
                columns
                    .iter()
                    .map(|c| c.get_array_memory_size())
                    .sum::<usize>()
                    + arrow::array::Array::get_array_memory_size(positions)
            })
            .sum()
    }
}

/// Where a Parquet file's rows take their `rowid` from
/// ([`DuckLakeTable::file_row_id_layout`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RowIdLayout {
    /// The row at position `p` has `rowid` `row_id_start + p`.
    Positional {
        /// The file's catalog `row_id_start`.
        row_id_start: i64,
    },
    /// Each row carries its `rowid` in an embedded `_ducklake_internal_row_id`
    /// column; positions say nothing about it.
    Embedded,
}

/// Where a live row is stored.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RowLocation {
    /// In the catalog's inlined data table `table_name`.
    Inlined {
        /// The physical inlined data table holding the row.
        table_name: String,
    },
    /// In a Parquet data file, at its physical `position` (the position a
    /// delete file records).
    File {
        /// The data file's catalog id.
        data_file_id: i64,
        /// The data file's catalog path.
        path: String,
        /// The row's physical position in the file.
        position: i64,
    },
}

/// One located row: its `rowid` and where it is.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RowIdLocation {
    /// The row's `rowid`.
    pub row_id: i64,
    /// Where the row is.
    pub location: RowLocation,
}

impl DuckLakeTableFile {
    /// Whether the catalog says this file may embed its rows' `rowid`s (it
    /// records no `row_id_start`, or it is a partial file a flush or merge
    /// wrote), in which case `row_id_start + position` is not a row's `rowid`.
    /// `false` is not a proof that the file embeds none: only its footer says
    /// ([`DuckLakeTable::file_row_id_layout`]).
    #[must_use]
    pub fn may_embed_row_ids(&self) -> bool {
        self.row_id_start.is_none() || self.partial_max.is_some()
    }
}

impl DuckLakeTable {
    /// Where each live row with one of `row_ids` is at this table's snapshot,
    /// in no particular order. A `rowid` no live row has (deleted, or never
    /// assigned) is left out; one requested twice is reported once.
    ///
    /// Inlined rows come from the catalog. A Parquet file whose rows take
    /// their `rowid` from position ([`RowIdLayout::Positional`]) is located by
    /// arithmetic and read only for its deletions; of a file that embeds them
    /// ([`RowIdLayout::Embedded`]), only the row groups and pages whose row id
    /// statistics may hold a requested id are read, and none when its
    /// footer's bounds hold none. Each file's footer is read once per table
    /// to learn which it is.
    pub async fn locate_rowids(
        &self,
        state: &dyn Session,
        row_ids: &[i64],
    ) -> crate::Result<Vec<RowIdLocation>> {
        Ok(self
            .locate(state, row_ids, None, &RowIdReadAccounting::new(None))
            .await?
            .rows)
    }

    /// [`Self::locate_rowids`], with the files it read and their inlined
    /// deletions, by data file id.
    #[cfg(feature = "write")]
    #[allow(clippy::type_complexity)]
    pub(crate) async fn locate_rowids_in_files(
        &self,
        state: &dyn Session,
        row_ids: &[i64],
    ) -> crate::Result<(
        Vec<RowIdLocation>,
        HashMap<i64, DuckLakeTableFile>,
        std::collections::HashMap<i64, HashSet<i64>>,
    )> {
        let located = self
            .locate(state, row_ids, None, &RowIdReadAccounting::new(None))
            .await?;
        let files = located
            .files
            .into_iter()
            .map(|file| (file.data_file_id, file))
            .collect();
        Ok((located.rows, files, located.inlined_deletes))
    }

    /// What a lookup by `rowid` locates rows in, read in one consistent read
    /// of the catalog: the inlined deletions, then the visible inlined rows,
    /// then the live files, in the order a scan reads them, so that a flush
    /// between the reads moves no row out of all of them or into two
    /// ([`DuckLakeTable::inlined_rows_then_files`]).
    pub(crate) fn rowid_sources(&self) -> crate::Result<RowIdSources> {
        let (inlined_deletes, (inlined, files)) = self.read_consistently(|table| {
            Ok::<_, DuckLakeError>((
                table.inlined_deletes_by_file().map_err(df_error)?,
                table.inlined_rows_then_files(|| table.files(), |file| file.data_file_id)?,
            ))
        })?;
        Ok(RowIdSources {
            inlined_deletes,
            inlined,
            files,
        })
    }

    /// [`Self::locate_rowids`], with what it read the rows from. The inlined
    /// deletions, then the inlined rows, then the files are read, in the
    /// order a scan reads them, so that a flush between the reads moves no
    /// row out of all of them or into two
    /// ([`DuckLakeTable::inlined_rows_then_files`]).
    /// With `read_ahead`, each file that embeds its `rowid`s is also read, for
    /// those columns, at the positions its page index guesses
    /// ([`Self::read_ahead`]), alongside locating its rows.
    async fn locate(
        &self,
        state: &dyn Session,
        row_ids: &[i64],
        read_ahead: Option<&[usize]>,
        accounting: &RowIdReadAccounting<'_>,
    ) -> crate::Result<Located> {
        let wanted: HashSet<i64> = row_ids.iter().copied().collect();
        if wanted.is_empty() {
            return Ok(Located {
                rows: Vec::new(),
                inlined: Vec::new(),
                files: Vec::new(),
                inlined_deletes: std::collections::HashMap::new(),
                read_ahead: HashMap::new(),
            });
        }
        let RowIdSources {
            inlined_deletes,
            inlined,
            files,
        } = self.rowid_sources()?;
        let mut located = Vec::new();
        for rows in &inlined {
            for row_id in &rows.row_ids {
                if wanted.contains(row_id) {
                    located.push(RowIdLocation {
                        row_id: *row_id,
                        location: RowLocation::Inlined {
                            table_name: rows.table_name.clone(),
                        },
                    });
                }
            }
        }
        let snapshot_id = self.snapshot_id();
        let wanted = &wanted;
        let sorted: Vec<i64> = {
            let mut sorted: Vec<i64> = wanted.iter().copied().collect();
            sorted.sort_unstable();
            sorted
        };
        let sorted = &sorted;
        let inlined_deletes_ref = &inlined_deletes;
        let concurrency = state.config().target_partitions().max(1);
        type InFile = (Vec<RowIdLocation>, Option<(i64, ReadAhead)>);
        let pending: Vec<BoxFuture<'_, crate::Result<InFile>>> = files
            .iter()
            .map(|file| -> BoxFuture<'_, crate::Result<InFile>> {
                let inlined = inlined_deletes_ref.get(&file.data_file_id);
                Box::pin(async move {
                    // The guesses come from the file's footer and page index,
                    // read here before either read starts: the two reads then
                    // find them cached instead of each fetching them.
                    let guesses = match read_ahead {
                        Some(_) => self.read_ahead_guesses(state, file, sorted).await,
                        None => None,
                    };
                    let locating = self.locate_in_file(
                        state,
                        file,
                        wanted,
                        sorted,
                        inlined,
                        snapshot_id,
                        accounting,
                    );
                    let (Some(columns), Some(guesses)) = (read_ahead, guesses) else {
                        return Ok((locating.await?, None));
                    };
                    let reading = self.read_ahead(state, file, guesses, columns, accounting);
                    let (rows, ahead) = futures::join!(locating, reading);
                    Ok((rows?, ahead.map(|ahead| (file.data_file_id, ahead))))
                })
            })
            .collect();
        let mut ahead_by_file = HashMap::new();
        for (rows, ahead) in bounded(pending, concurrency).await? {
            located.extend(rows);
            ahead_by_file.extend(ahead);
        }
        Ok(Located {
            rows: located,
            inlined,
            files,
            inlined_deletes,
            read_ahead: ahead_by_file,
        })
    }

    /// The position `file`'s embedded `rowid` page index guesses for each id
    /// of `sorted` ([`crate::table::embedded_row_id_guesses`]); `None` when
    /// the file embeds no `rowid`s or has no guess.
    async fn read_ahead_guesses(
        &self,
        state: &dyn Session,
        file: &DuckLakeTableFile,
        sorted: &[i64],
    ) -> Option<HashMap<i64, i64>> {
        let layout = self.file_row_id_layout(state, file).await.ok()?;
        if layout != Some(RowIdLayout::Embedded) {
            return None;
        }
        let guesses = self
            .embedded_row_id_guesses(state, &file.file, sorted)
            .await
            .ok()?;
        (!guesses.is_empty()).then_some(guesses)
    }

    /// The columns `columns` of `file`'s rows at the positions `guesses`
    /// names, read while the file is being located so that a guess that
    /// holds costs no second round trip. `None` when the read fails: what it
    /// charged is released, and the caller reads the located rows as without
    /// it.
    async fn read_ahead(
        &self,
        state: &dyn Session,
        file: &DuckLakeTableFile,
        guesses: HashMap<i64, i64>,
        columns: &[usize],
        accounting: &RowIdReadAccounting<'_>,
    ) -> Option<ReadAhead> {
        let positions: HashSet<i64> = guesses.values().copied().collect();
        let own = accounting.child();
        let parts = self
            .read_file_columns_at(state, file, &positions, columns, &own)
            .await;
        match parts {
            Ok(parts) => {
                accounting.absorb(own);
                Some(ReadAhead {
                    guesses,
                    parts,
                })
            },
            Err(error) => {
                accounting.decoded(own.decoded.load(Ordering::Relaxed));
                tracing::debug!(%error, path = %file.file.path, "rowid read-ahead failed");
                None
            },
        }
    }

    /// The live rows of `file` whose `rowid` is one of `wanted`, at this
    /// table's snapshot ([`Self::locate_positions_in_file`]).
    #[allow(clippy::too_many_arguments)]
    async fn locate_in_file(
        &self,
        state: &dyn Session,
        file: &DuckLakeTableFile,
        wanted: &HashSet<i64>,
        sorted: &[i64],
        inlined: Option<&HashSet<i64>>,
        snapshot_id: i64,
        accounting: &RowIdReadAccounting<'_>,
    ) -> crate::Result<Vec<RowIdLocation>> {
        Ok(self
            .locate_positions_in_file(
                state,
                file,
                wanted,
                sorted,
                inlined,
                snapshot_id,
                accounting,
            )
            .await?
            .into_iter()
            .map(|(position, row_id)| RowIdLocation {
                row_id,
                location: RowLocation::File {
                    data_file_id: file.data_file_id,
                    path: file.file.path.clone(),
                    position,
                },
            })
            .collect())
    }

    /// The live rows of `file` whose `rowid` is one of `wanted` (`sorted`
    /// holds the same ids, ascending and distinct), at this table's
    /// snapshot, as `(position, rowid)`; `inlined` is the file's inlined
    /// deletions. A file whose rows take their `rowid` from position is
    /// located by arithmetic over the ids its range holds, and read only for
    /// their deletions and, for a merged file, their snapshots; of a file
    /// that embeds them, only the row groups and pages whose `rowid`
    /// statistics may hold one of the ids are read, and nothing when its
    /// footer's bounds hold none. The footer is read once per table.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn locate_positions_in_file(
        &self,
        state: &dyn Session,
        file: &DuckLakeTableFile,
        wanted: &HashSet<i64>,
        sorted: &[i64],
        inlined: Option<&HashSet<i64>>,
        snapshot_id: i64,
        accounting: &RowIdReadAccounting<'_>,
    ) -> crate::Result<Vec<(i64, i64)>> {
        // A file's footer says which layout it has: an embedded row id column
        // may hold ids below the file's `row_id_start` (an `UPDATE`'s new row
        // versions keep their rows' ids under a new `row_id_start`), so only a
        // positional file is skipped by its range.
        let layout = self
            .file_row_id_layout(state, file)
            .await
            .map_err(df_error)?;
        let candidates: Vec<(i64, i64)> = match layout {
            Some(RowIdLayout::Positional {
                row_id_start,
            }) => {
                // A catalog without `record_count` bounds the positions by
                // the file's footer, so no id past its rows is located.
                let rows = match file.max_row_count {
                    Some(rows) => rows,
                    None => self
                        .file_row_count(state, &file.file)
                        .await
                        .map_err(df_error)?,
                };
                // The ids in `row_id_start..row_id_start + rows`, found in
                // `sorted` by bisection, so a file costs nothing per id it
                // cannot hold.
                let first = sorted.partition_point(|row_id| *row_id < row_id_start);
                let candidates: Vec<(i64, i64)> = sorted[first..]
                    .iter()
                    .map_while(|row_id| {
                        let position = row_id.checked_sub(row_id_start)?;
                        (position < rows).then_some((position, *row_id))
                    })
                    .collect();
                // A merge of adjacent files keeps positional row ids but holds
                // rows of several snapshots: those inserted after this one are
                // not rows of the table here.
                if candidates.is_empty() {
                    candidates
                } else {
                    let positions: HashSet<i64> =
                        candidates.iter().map(|(position, _)| *position).collect();
                    let later = self
                        .positions_inserted_later_among(
                            state,
                            file,
                            Some(&positions),
                            Some(accounting),
                        )
                        .await
                        .map_err(df_error)?;
                    candidates
                        .into_iter()
                        .filter(|(position, _)| !later.contains(position))
                        .collect()
                }
            },
            Some(RowIdLayout::Embedded) => {
                let partial = file.partial_max.is_some_and(|max| max > snapshot_id);
                self.embedded_rows_matching(state, file, wanted, sorted, partial, accounting)
                    .await
                    .map_err(df_error)?
                    .unwrap_or_default()
                    .into_iter()
                    // Read at a snapshot before a partial file's last, a row
                    // shows when its snapshot is at most this one; a NULL one
                    // fails official's `<=` filter too.
                    .filter(|(_, _, snapshot)| {
                        !partial || snapshot.is_some_and(|snapshot| snapshot <= snapshot_id)
                    })
                    .map(|(position, row_id, _)| (position, row_id))
                    .collect()
            },
            None => {
                return Err(DuckLakeError::InvalidConfig(format!(
                    "file \"{}\" has no embedded `_ducklake_internal_row_id` column and no \
                     `row_id_start`: its rows have no rowid",
                    file.file.path
                )));
            },
        };
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let positions: HashSet<i64> = candidates.iter().map(|(position, _)| *position).collect();
        let deleted = self
            .deleted_positions_among(state, file, inlined, &positions, accounting)
            .await
            .map_err(df_error)?;
        Ok(candidates
            .into_iter()
            .filter(|(position, _)| !deleted.contains(position))
            .collect())
    }

    /// The live rows with one of `row_ids` at this table's snapshot, as
    /// batches of the table's columns followed by a `rowid` column, in no
    /// particular order. Missing ids are left out, as
    /// [`Self::locate_rowids`] leaves them out.
    ///
    /// Only the files holding a requested row are read, each once.
    #[cfg(feature = "write")]
    pub async fn read_rows_by_rowid(
        &self,
        state: &dyn Session,
        row_ids: &[i64],
    ) -> crate::Result<Vec<arrow::record_batch::RecordBatch>> {
        let located = self
            .locate(state, row_ids, None, &RowIdReadAccounting::new(None))
            .await?;
        let mut inlined_ids = HashSet::new();
        let mut by_file: std::collections::HashMap<i64, HashSet<i64>> =
            std::collections::HashMap::new();
        for row in &located.rows {
            match &row.location {
                RowLocation::Inlined {
                    ..
                } => {
                    inlined_ids.insert(row.row_id);
                },
                RowLocation::File {
                    data_file_id,
                    position,
                    ..
                } => {
                    by_file.entry(*data_file_id).or_default().insert(*position);
                },
            }
        }
        let mut batches = Vec::new();
        if !inlined_ids.is_empty() {
            for rows in &located.inlined {
                if !rows
                    .row_ids
                    .iter()
                    .any(|row_id| inlined_ids.contains(row_id))
                {
                    continue;
                }
                let predicate: std::sync::Arc<dyn datafusion::physical_expr::PhysicalExpr> =
                    std::sync::Arc::new(datafusion::physical_expr::expressions::Literal::new(
                        datafusion::common::ScalarValue::Boolean(Some(true)),
                    ));
                if let Some((batch, _)) =
                    self.apply_update_to_inlined(rows, Some(&predicate), &[])?
                {
                    let ids = batch
                        .column(batch.num_columns() - 1)
                        .as_any()
                        .downcast_ref::<arrow::array::Int64Array>()
                        .expect("rowid column is Int64")
                        .clone();
                    let keep = arrow::array::BooleanArray::from(
                        ids.values()
                            .iter()
                            .map(|row_id| inlined_ids.contains(row_id))
                            .collect::<Vec<_>>(),
                    );
                    batches.push(arrow::compute::filter_record_batch(&batch, &keep)?);
                }
            }
        }
        if by_file.is_empty() {
            return Ok(batches);
        }
        let files: Vec<DuckLakeTableFile> = located
            .files
            .into_iter()
            .filter(|file| by_file.contains_key(&file.data_file_id))
            .collect();
        let by_file = &by_file;
        let inlined_deletes = &located.inlined_deletes;
        let concurrency = state.config().target_partitions().max(1);
        type Read = datafusion::error::Result<Vec<arrow::record_batch::RecordBatch>>;
        let pending: Vec<BoxFuture<'_, Read>> = files
            .into_iter()
            .map(|file| -> BoxFuture<'_, Read> {
                Box::pin(async move {
                    self.read_file_rows_at(
                        state,
                        &file,
                        &by_file[&file.data_file_id],
                        inlined_deletes.get(&file.data_file_id),
                    )
                    .await
                })
            })
            .collect();
        let read = bounded(pending, concurrency).await.map_err(df_error)?;
        batches.extend(read.into_iter().flatten());
        Ok(batches)
    }
}

/// The rows [`DuckLakeTable::read_columns_by_rowid`] found.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RowsByRowId {
    /// The `rowid` of each row of [`Self::batch`], row for row.
    pub row_ids: Vec<i64>,
    /// The requested columns of the rows found, under the table's names and
    /// types, in the order their `rowid`s were first requested.
    pub batch: RecordBatch,
    /// The rows read out of data and delete files to find and read these
    /// rows: of a file that embeds `rowid`s, every row of the pages whose
    /// `rowid` statistics may hold a requested id; of a merged file read at an
    /// earlier snapshot, the requested rows' snapshots; of a delete file, the
    /// rows of the pages whose `pos` statistics may hold a requested row's
    /// position, or every row when the table's delete memo first reads it;
    /// and the requested rows' columns. A measure of the read's work, not of its result: the
    /// pages holding these rows are decoded whole.
    pub rows_decoded: u64,
}

impl RowsByRowId {
    /// The ids of `requested` that no row was found for, each once, in the
    /// order first requested: ids of rows deleted at the table's snapshot,
    /// inserted after it, or never assigned.
    #[must_use]
    pub fn missing(&self, requested: &[i64]) -> Vec<i64> {
        let found: HashSet<i64> = self.row_ids.iter().copied().collect();
        let mut seen = HashSet::new();
        requested
            .iter()
            .copied()
            .filter(|row_id| !found.contains(row_id) && seen.insert(*row_id))
            .collect()
    }
}

/// Rows read from one place, inlined rows or a data file: the values of the
/// read columns and each row's `rowid`.
struct ReadPart {
    columns: Vec<ArrayRef>,
    row_ids: Vec<i64>,
}

impl DuckLakeTable {
    /// The live rows with one of `row_ids` at this table's snapshot, with
    /// the columns `projection` names, as a scan with that projection reads
    /// them, and each row's `rowid`.
    ///
    /// `projection` holds indices into the table's schema (its
    /// `TableProvider::schema`, which ends with `rowid` when the table was
    /// opened with row lineage), as a scan takes them; `None` reads every
    /// column. Columns read under the table's current names and types: a
    /// renamed column reads its values from before the rename, a column a
    /// row predates reads its initial default, and a column stored narrower
    /// is widened.
    ///
    /// A row is found wherever it is: inlined in the catalog, or in a data
    /// file, with its `rowid` taken as the table's scans take it. A row the
    /// table does not hold at its snapshot (deleted by a delete file or an
    /// inlined deletion, inserted after the snapshot, including the later rows
    /// of a merged file, or never assigned) is not found. The result has one
    /// row per found id, in the order the ids were first requested, whatever
    /// order the reads finish in; [`RowsByRowId::missing`] lists the ids not
    /// found.
    ///
    /// Only the data files that hold a requested row are read, at most the
    /// session's `target_partitions` at once, and of each only the pages of
    /// the projected columns that hold the requested rows. A projection of
    /// only `rowid`, or of nothing, reads no data page.
    ///
    /// A table kept across calls keeps what it learnt of each file's footer,
    /// so a later call reads no footer again; its catalog reads (the file
    /// listing, the inlined rows and inlined deletions) are made on every
    /// call, unless the table's provider memoizes them
    /// ([`CatalogReadMemo`](crate::CatalogReadMemo)).
    ///
    /// A file that embeds its rows' `rowid`s (a merge's, a rewrite's or a
    /// flush's) is skipped by the bounds its footer's `rowid` statistics
    /// record, and of a file that may hold a requested row only the row
    /// groups and pages whose `rowid` statistics may hold one are decoded. A
    /// lookup in a file whose rows are ordered by `rowid` therefore decodes a
    /// few pages; in one sorted by another column, whose pages each span most
    /// ids, it decodes most of the `rowid` column.
    ///
    /// [`Self::read_columns_by_rowid_with`] charges what it holds to a memory
    /// reservation.
    pub async fn read_columns_by_rowid(
        &self,
        state: &dyn Session,
        row_ids: &[i64],
        projection: Option<&[usize]>,
    ) -> crate::Result<RowsByRowId> {
        self.read_columns_by_rowid_with(state, row_ids, projection, RowIdReadOptions::default())
            .await
    }

    /// [`Self::read_columns_by_rowid`] with `options`: with a
    /// [`RowIdReadOptions::reservation`], the batches it reads and the result
    /// it builds are charged to it before they are kept, and a charge the
    /// pool refuses fails the read.
    pub async fn read_columns_by_rowid_with(
        &self,
        state: &dyn Session,
        row_ids: &[i64],
        projection: Option<&[usize]>,
        options: RowIdReadOptions<'_>,
    ) -> crate::Result<RowsByRowId> {
        let accounting = RowIdReadAccounting::new(options.reservation);
        let read = self
            .read_columns_by_rowid_accounted(state, row_ids, projection, &accounting)
            .await;
        // What the parts held is released whatever the outcome; a result
        // keeps its own batch charged.
        accounting.release();
        let mut read = read?;
        if let Some(reservation) = options.reservation {
            reservation
                .try_grow(read.batch.get_array_memory_size())
                .map_err(DuckLakeError::DataFusion)?;
        }
        read.rows_decoded = accounting.decoded.load(Ordering::Relaxed) as u64;
        Ok(read)
    }

    async fn read_columns_by_rowid_accounted(
        &self,
        state: &dyn Session,
        row_ids: &[i64],
        projection: Option<&[usize]>,
        accounting: &RowIdReadAccounting<'_>,
    ) -> crate::Result<RowsByRowId> {
        let schema = TableProvider::schema(self);
        let physical_len = self.physical_schema().fields().len();
        let projection: Vec<usize> = match projection {
            Some(projection) => projection.to_vec(),
            None => (0..schema.fields().len()).collect(),
        };
        if let Some(index) = projection
            .iter()
            .find(|&&index| index >= schema.fields().len())
        {
            return Err(DuckLakeError::InvalidConfig(format!(
                "projection index {index} is out of range for table \"{}\" with {} columns",
                self.table_name(),
                schema.fields().len()
            )));
        }
        let output_schema = Arc::new(schema.project(&projection)?);
        // The physical columns to read, each once, in catalog order. An index
        // at or past them is the `rowid` column, which needs no read.
        let read: Vec<usize> = projection
            .iter()
            .copied()
            .filter(|&index| index < physical_len)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();

        let mut located = self
            .locate(
                state,
                row_ids,
                (!read.is_empty()).then_some(&read[..]),
                accounting,
            )
            .await?;
        let mut parts: Vec<ReadPart> = Vec::new();
        let mut inlined_ids = HashSet::new();
        let mut by_file: HashMap<i64, HashMap<i64, i64>> = HashMap::new();
        for row in &located.rows {
            match &row.location {
                RowLocation::Inlined {
                    ..
                } => {
                    inlined_ids.insert(row.row_id);
                },
                RowLocation::File {
                    data_file_id,
                    position,
                    ..
                } => {
                    by_file
                        .entry(*data_file_id)
                        .or_default()
                        .insert(*position, row.row_id);
                },
            }
        }

        for rows in &located.inlined {
            let keep = arrow::array::BooleanArray::from(
                rows.row_ids
                    .iter()
                    .map(|row_id| inlined_ids.contains(row_id))
                    .collect::<Vec<_>>(),
            );
            if keep.true_count() == 0 {
                continue;
            }
            if rows.batch.num_columns() != physical_len {
                return Err(DuckLakeError::Internal(format!(
                    "inlined rows of \"{}\" have {} columns, the table has {physical_len}",
                    rows.table_name,
                    rows.batch.num_columns(),
                )));
            }
            // The kept rows' share of the inlined columns, charged before
            // they are copied out.
            let kept = keep.true_count();
            let total = rows.batch.num_rows().max(1);
            let estimate = read
                .iter()
                .map(|&index| {
                    rows.batch
                        .column(index)
                        .get_array_memory_size()
                        .saturating_mul(kept)
                        .div_ceil(total)
                })
                .sum::<usize>()
                + kept * std::mem::size_of::<i64>();
            accounting.try_grow(estimate)?;
            let mut columns = Vec::with_capacity(read.len());
            for &index in &read {
                let column = arrow::compute::filter(rows.batch.column(index), &keep)?;
                columns.push(
                    crate::column_rename::coerce_column(&column, schema.field(index).data_type())
                        .map_err(df_error)?,
                );
            }
            let row_ids: Vec<i64> = rows
                .row_ids
                .iter()
                .copied()
                .filter(|row_id| inlined_ids.contains(row_id))
                .collect();
            // Trued up to what the copy holds.
            let held = columns
                .iter()
                .map(|column| column.get_array_memory_size())
                .sum::<usize>()
                + row_ids.len() * std::mem::size_of::<i64>();
            accounting.shrink(estimate);
            accounting.try_grow(held)?;
            parts.push(ReadPart {
                columns,
                row_ids,
            });
        }

        if read.is_empty() {
            // Nothing to read from the files: their rows' ids are all that is
            // asked for, and locating them found those.
            for positions in by_file.values() {
                parts.push(ReadPart {
                    columns: Vec::new(),
                    row_ids: positions.values().copied().collect(),
                });
            }
        } else if !by_file.is_empty() {
            // A file read ahead serves each located row of it that sits at the
            // position guessed for its id, and the file is read for the
            // others; a read ahead that serves none is dropped.
            let mut ahead: HashMap<i64, (ReadAhead, HashSet<i64>)> = HashMap::new();
            for (data_file_id, read_ahead) in std::mem::take(&mut located.read_ahead) {
                let served: HashSet<i64> = by_file
                    .get(&data_file_id)
                    .into_iter()
                    .flatten()
                    .filter(|(position, row_id)| read_ahead.guesses.get(row_id) == Some(position))
                    .map(|(position, _)| *position)
                    .collect();
                if served.is_empty() {
                    accounting.shrink(read_ahead.held());
                } else {
                    ahead.insert(data_file_id, (read_ahead, served));
                }
            }
            let ahead = &ahead;
            let by_file = &by_file;
            let read = &read;
            let concurrency = state.config().target_partitions().max(1);
            let pending: Vec<BoxFuture<'_, crate::Result<Vec<ReadPart>>>> = located
                .files
                .iter()
                .filter_map(|file| {
                    let positions = by_file.get(&file.data_file_id)?;
                    Some(Box::pin(async move {
                        let mut wanted: HashSet<i64> = positions.keys().copied().collect();
                        let mut batches = Vec::new();
                        if let Some((read_ahead, served)) = ahead.get(&file.data_file_id) {
                            batches = keep_positions(&read_ahead.parts, served)?;
                            wanted.retain(|position| !served.contains(position));
                        }
                        if !wanted.is_empty() {
                            batches.extend(
                                self.read_file_columns_at(state, file, &wanted, read, accounting)
                                    .await
                                    .map_err(df_error)?,
                            );
                        }
                        Ok(batches
                            .into_iter()
                            .map(|(columns, read_positions)| ReadPart {
                                columns,
                                row_ids: read_positions
                                    .values()
                                    .iter()
                                    .map(|position| positions[position])
                                    .collect(),
                            })
                            .collect())
                    })
                        as BoxFuture<'_, crate::Result<Vec<ReadPart>>>)
                })
                .collect();
            // Collected in listing order, whatever order the reads finish in.
            let files: Vec<Vec<ReadPart>> = futures::stream::iter(pending)
                .buffered(concurrency)
                .try_collect()
                .await?;
            parts.extend(files.into_iter().flatten());
        }

        assemble(
            &output_schema,
            &projection,
            &read,
            row_ids,
            &parts,
            accounting,
        )
    }
}

/// The rows of `parts` (columns, then each row's position) at one of
/// `positions`: a read ahead's rows, less those not located there (deleted, or
/// not visible at the table's snapshot).
fn keep_positions(
    parts: &[(Vec<ArrayRef>, arrow::array::Int64Array)],
    positions: &HashSet<i64>,
) -> crate::Result<Vec<(Vec<ArrayRef>, arrow::array::Int64Array)>> {
    let mut out = Vec::new();
    for (columns, read_positions) in parts {
        let keep = arrow::array::BooleanArray::from(
            read_positions
                .values()
                .iter()
                .map(|position| positions.contains(position))
                .collect::<Vec<_>>(),
        );
        if keep.true_count() == 0 {
            continue;
        }
        let columns = columns
            .iter()
            .map(|column| arrow::compute::filter(column, &keep))
            .collect::<Result<Vec<_>, _>>()?;
        let kept = arrow::compute::filter(read_positions, &keep)?
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .expect("positions are Int64")
            .clone();
        out.push((columns, kept));
    }
    Ok(out)
}

/// The rows of `parts` with one of `requested`, one per id in the order the
/// ids were first requested, as `output_schema`: each of `projection`'s
/// columns taken from the part's column of the same index in `read`, or, past
/// the physical columns `read` names, the row's `rowid`.
fn assemble(
    output_schema: &SchemaRef,
    projection: &[usize],
    read: &[usize],
    requested: &[i64],
    parts: &[ReadPart],
    accounting: &RowIdReadAccounting<'_>,
) -> crate::Result<RowsByRowId> {
    let mut at: HashMap<i64, (usize, usize)> = HashMap::new();
    for (part_index, part) in parts.iter().enumerate() {
        for (row, row_id) in part.row_ids.iter().enumerate() {
            at.entry(*row_id).or_insert((part_index, row));
        }
    }
    let mut seen = HashSet::new();
    let mut indices = Vec::new();
    let mut row_ids = Vec::new();
    for row_id in requested {
        if let Some(&index) = at.get(row_id)
            && seen.insert(*row_id)
        {
            indices.push(index);
            row_ids.push(*row_id);
        }
    }
    if indices.is_empty() {
        return Ok(RowsByRowId {
            row_ids,
            batch: RecordBatch::new_empty(Arc::clone(output_schema)),
            rows_decoded: 0,
        });
    }
    // The result copies at most the rows the parts hold, once each: charged
    // before it is built.
    accounting.try_grow(
        parts
            .iter()
            .flat_map(|part| part.columns.iter())
            .map(|column| column.get_array_memory_size())
            .sum::<usize>()
            + row_ids.len() * std::mem::size_of::<i64>(),
    )?;
    let mut read_columns: Vec<ArrayRef> = Vec::with_capacity(read.len());
    for column in 0..read.len() {
        let arrays: Vec<&dyn arrow::array::Array> = parts
            .iter()
            .map(|part| part.columns[column].as_ref())
            .collect();
        read_columns.push(arrow::compute::interleave(&arrays, &indices)?);
    }
    let row_id_column: ArrayRef = Arc::new(arrow::array::Int64Array::from(row_ids.clone()));
    let columns: Vec<ArrayRef> = projection
        .iter()
        .map(|index| match read.binary_search(index) {
            Ok(position) => Arc::clone(&read_columns[position]),
            Err(_) => Arc::clone(&row_id_column),
        })
        .collect();
    let batch = RecordBatch::try_new_with_options(
        Arc::clone(output_schema),
        columns,
        &arrow::record_batch::RecordBatchOptions::new().with_row_count(Some(row_ids.len())),
    )?;
    Ok(RowsByRowId {
        row_ids,
        batch,
        rows_decoded: 0,
    })
}

/// Run `pending`, at most `limit` at once, and collect their results in
/// completion order. The futures are boxed so the caller's future stays
/// `Send` for every lifetime it borrows.
pub(crate) async fn bounded<'a, T, E>(
    pending: Vec<BoxFuture<'a, Result<T, E>>>,
    limit: usize,
) -> Result<Vec<T>, E> {
    futures::stream::iter(pending)
        .buffer_unordered(limit.max(1))
        .try_collect()
        .await
}

fn df_error(error: datafusion::error::DataFusionError) -> DuckLakeError {
    match error {
        datafusion::error::DataFusionError::External(inner) => {
            match inner.downcast::<DuckLakeError>() {
                Ok(error) => *error,
                Err(inner) => {
                    DuckLakeError::DataFusion(datafusion::error::DataFusionError::External(inner))
                },
            }
        },
        other => DuckLakeError::DataFusion(other),
    }
}
