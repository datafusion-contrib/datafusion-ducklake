//! High-level table writer for DuckLake catalogs.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use arrow::array::Array;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion::error::DataFusionError;
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{FutureExt, StreamExt};
use object_store::buffered::BufWriter as ObjectBufWriter;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, ObjectStoreExt};
use parquet::arrow::ArrowWriter;
use parquet::basic::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel};
use parquet::file::properties::{WriterProperties, WriterVersion};
use tempfile::NamedTempFile;
use tokio::io::AsyncWriteExt;
use uuid::Uuid;

use crate::Result;
use crate::metadata_provider::DuckLakeInlinedData;
use crate::metadata_writer::{
    ColumnDef, DataFileInfo, DeleteFileEntry, DeleteFileInfo, InlinedRowRef, MetadataWriter,
    SnapshotCommitMetadata, StagedTableData, StagedTableWrite, WriteMode, WriteResult,
    WriteSetupResult, validate_delete_entries,
};
use crate::parallel_encode::{EncodePool, EncodedRowGroup, RowGroupAppender, RowGroupQueue};
use crate::path_resolver::{join_paths, parse_object_store_url};
use crate::row_id::{embedded_rowid_field, embedded_snapshot_id_field};
use crate::table::{DELETE_POS_COL, delete_file_schema};
use crate::write_encoding::{DataFileProperties, DataFileWriter, RowGroupSampledWriter};

// The partition-group shape is shared with the split logic in `partition`.
pub use crate::partition::PartitionGroup;

/// Default cap on parquet files a partitioned streaming write keeps open at once,
/// matching DuckDB's `partition_write_max_open_files`. A streaming write cannot
/// know how many partitions its rows will touch, so it holds one open writer per
/// partition seen and, on reaching this cap, finalizes the least-recently-opened
/// file to make room (that partition simply gets another file if more of its rows
/// arrive). Without a cap, a high-cardinality partition key would exhaust file
/// descriptors and memory.
pub const DEFAULT_MAX_OPEN_PARTITIONS: usize = 100;

/// The most rows a data page is capped at: a larger
/// [`DuckLakeWriteOptions::data_page_row_count_limit`] means no row cap.
/// parquet-rs adds the limit to a row offset, so it must stay well below
/// `usize::MAX`.
const MAX_DATA_PAGE_ROW_COUNT_LIMIT: usize = i32::MAX as usize;

/// How many finished data files a write uploads to object storage concurrently.
///
/// A rolling write finishes each file to local disk and starts uploading it while
/// the write goes on, so the uploads are independent I/O with no ordering
/// requirement between them — only the *resulting* `DataFileInfo` order matters,
/// because `register_data_files` assigns `row_id_start` by walking that list in
/// order. Uploading them one at a time leaves the link idle for most of the write.
///
/// Kept modest rather than core-count-scaled, because the real cost is memory and
/// sockets rather than CPU — and it is larger than "one buffer per upload" suggests.
/// `object_store`'s `BufWriter` holds a 10 MiB buffer AND keeps up to 8 multipart
/// requests in flight on its own, so N concurrent uploads of large files peak near
/// `N * 9 * 10 MiB`: roughly 360 MiB at the default of 4, not 40 MiB. Raise this
/// only against a memory budget that accounts for that multiplier.
pub const DEFAULT_UPLOAD_CONCURRENCY: usize = 4;

/// Floor on the target data file size, matching official DuckLake's
/// `MINIMUM_WRITE_FILE_SIZE` (`ducklake_insert.cpp`), which clamps with
/// `MaxValue<idx_t>(target_file_size, 4096)`. A smaller request would roll a new file
/// per batch and produce a file per row group.
pub const MINIMUM_TARGET_FILE_SIZE: usize = 4096;

/// Default target data file size: 512 MiB, matching official DuckLake's
/// `target_file_size` default (`1 << 29`). A write rolls over to a new file once
/// it reaches this size, so no single write can produce a file too large for
/// later compaction to reorganize (DuckLake compaction merges, never splits).
pub const DEFAULT_TARGET_FILE_SIZE: usize = 1 << 29;

/// Default scoped `data_inlining_row_limit`, matching official DuckLake's
/// (`DuckLakeCatalog::DataInliningRowLimit`): an insert of at most this many rows
/// is stored in the catalog rather than in a Parquet file. It applies to every
/// write path when neither the catalog (table, schema or catalog-wide option)
/// nor the writer ([`MetadataWriter::data_inlining_row_limit`],
/// [`DuckLakeWriteOptions::with_data_inlining_row_limit`]) sets a limit; set
/// either to `0` to write every insert to Parquet.
pub const DEFAULT_DATA_INLINING_ROW_LIMIT: usize = 10;

/// When the routine compaction entry points
/// ([`DuckLakeTable::merge_adjacent_files`](crate::DuckLakeTable::merge_adjacent_files)
/// and [`DuckLakeTable::rewrite_data_files`](crate::DuckLakeTable::rewrite_data_files))
/// first flush a table's inlined data to Parquet, as
/// [`DuckLakeCatalog::flush_inlined_data`](crate::DuckLakeCatalog::flush_inlined_data)
/// flushes it. An addition of this crate: official DuckLake's
/// `ducklake_merge_adjacent_files` and `ducklake_rewrite_data_files` never
/// flush, and only its `CHECKPOINT` and `ducklake_flush_inlined_data` do.
///
/// The default, [`Self::never`], matches official: a merge or rewrite leaves
/// inlined rows and inlined deletions where they are, and
/// [`DuckLakeCatalog::checkpoint`](crate::DuckLakeCatalog::checkpoint) or an
/// explicit flush moves them. Opting in with [`Self::when_due`] (or the
/// builders) makes a pass flush the table first when either trigger fires,
/// then plan its merge or rewrite over the flushed files, so a trickle of
/// small writes does not stay in the catalog until the next checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct InlinedFlushPolicy {
    /// Flush when the table holds at least this many live inlined rows and
    /// inlined deletions of Parquet rows together; `None` never flushes on
    /// count.
    pub min_inlined_rows: Option<u64>,
    /// Flush when the table has inlined rows or deletions and its oldest
    /// inlined change not flushed since was committed at least this long ago;
    /// `None` never flushes on age.
    pub max_inlined_age: Option<std::time::Duration>,
}

impl InlinedFlushPolicy {
    /// Row trigger of [`Self::when_due`]: `10_000` inlined rows and deletions.
    pub const DEFAULT_MIN_INLINED_ROWS: u64 = 10_000;
    /// Age trigger of [`Self::when_due`]: one hour.
    pub const DEFAULT_MAX_INLINED_AGE: std::time::Duration = std::time::Duration::from_secs(3600);

    /// Never flush from a compaction pass, as official; the default.
    #[must_use]
    pub const fn never() -> Self {
        Self {
            min_inlined_rows: None,
            max_inlined_age: None,
        }
    }

    /// Flush once the table holds [`Self::DEFAULT_MIN_INLINED_ROWS`] inlined
    /// rows and inlined deletions, or its oldest unflushed inlined change is
    /// [`Self::DEFAULT_MAX_INLINED_AGE`] old.
    #[must_use]
    pub const fn when_due() -> Self {
        Self {
            min_inlined_rows: Some(Self::DEFAULT_MIN_INLINED_ROWS),
            max_inlined_age: Some(Self::DEFAULT_MAX_INLINED_AGE),
        }
    }

    /// Flush whenever the table holds any inlined row or deletion.
    #[must_use]
    pub const fn always() -> Self {
        Self {
            min_inlined_rows: Some(1),
            max_inlined_age: None,
        }
    }

    /// Set the row trigger; `None` disables it.
    #[must_use]
    pub const fn with_min_inlined_rows(mut self, rows: Option<u64>) -> Self {
        self.min_inlined_rows = rows;
        self
    }

    /// Set the age trigger; `None` disables it.
    #[must_use]
    pub const fn with_max_inlined_age(mut self, age: Option<std::time::Duration>) -> Self {
        self.max_inlined_age = age;
        self
    }
}

impl Default for InlinedFlushPolicy {
    /// [`Self::never`], as official's merge and rewrite flush nothing.
    fn default() -> Self {
        Self::never()
    }
}

/// Write and maintenance options carried from the catalog down to each table.
/// A SQL `INSERT`, update rewrite, or compaction output uses the same compression,
/// row-group caps, file-rollover target, sorting, and partition-path policy.
/// A `None` field leaves the receiving writer's configured value unchanged.
/// Catalog-derived options populate DuckDB's defaults: Snappy, 122,880 rows per
/// row group, [`DEFAULT_TARGET_FILE_SIZE`] rollover, and inlining of inserts of at
/// most [`DEFAULT_DATA_INLINING_ROW_LIMIT`] rows.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct DuckLakeWriteOptions {
    /// Maximum rows stored in catalog-backed inlined storage. Zero disables
    /// inlining; `None` leaves the receiving writer's limit unchanged.
    pub data_inlining_row_limit: Option<usize>,
    /// Parquet compression codec; `None` leaves the writer's codec unchanged.
    pub compression: Option<Compression>,
    /// Parquet format version; `None` leaves the writer's version unchanged.
    pub parquet_version: Option<WriterVersion>,
    /// Max rows per row group; `None` = parquet default.
    pub max_row_group_rows: Option<usize>,
    /// Max uncompressed bytes per row group; `None` = parquet default.
    pub max_row_group_bytes: Option<usize>,
    /// Target number of rows per Parquet data page; `None` = parquet default
    /// (20,000). Smaller pages let a read of a few rows, located through the
    /// file's page index, fetch and decode less of each column. The writer
    /// checks the limit after each mini-batch of values it encodes, so keep
    /// [`Self::write_batch_size`] at or below it for pages this small.
    /// `usize::MAX` leaves pages uncapped by rows, so only the byte limits
    /// close a page. Clamped to `1..=i32::MAX`. A physical Parquet setting:
    /// official DuckLake has no such option, and the files it produces read
    /// as any other.
    pub data_page_row_count_limit: Option<usize>,
    /// Target encoded bytes per Parquet data page; `None` = parquet default
    /// (1 MiB). Best effort: the writer compares its estimate of the page's
    /// encoded size with the limit between mini-batches, so a page can run
    /// past it. A physical Parquet setting with no official equivalent, as
    /// [`Self::data_page_row_count_limit`].
    pub data_page_size_limit: Option<usize>,
    /// Values the Parquet writer encodes per mini-batch, between which it
    /// checks the page limits; `None` = parquet default (1,024). Clamped to
    /// at least 1. A physical Parquet setting with no official equivalent.
    pub write_batch_size: Option<usize>,
    /// Parquet settings for single columns, keyed by top-level column name;
    /// empty by default. Each applies to every leaf of the named column (the
    /// values of a list or struct too), in every table written with these
    /// options that has a column of that name; a name no column has is
    /// ignored. Physical Parquet settings with no official equivalent, as
    /// [`Self::data_page_row_count_limit`].
    pub column_options: HashMap<String, ColumnWriteOptions>,
    /// Target data file size for rollover (approx encoded bytes); `None` leaves
    /// the writer default ([`DEFAULT_TARGET_FILE_SIZE`]).
    pub target_file_size: Option<usize>,
    /// Max parquet files a partitioned streaming write keeps open at once; `None`
    /// leaves the writer default ([`DEFAULT_MAX_OPEN_PARTITIONS`]).
    pub max_open_partitions: Option<usize>,
    /// How many finished data files to upload concurrently; `None` leaves the
    /// writer default ([`DEFAULT_UPLOAD_CONCURRENCY`]). Clamped to at least 1.
    pub upload_concurrency: Option<usize>,
    /// How many threads encode a write's data files, row group by row group;
    /// `None` leaves the writer default (1: the thread that writes, one batch
    /// at a time). Clamped to at least 1. Above 1, each row group is encoded
    /// as a job of its own on a pool of this many threads, shared by every
    /// file, partition and lane of the write, and appended to its file in
    /// write order. Official DuckLake's writer (DuckDB's Parquet writer) also
    /// prepares row groups on several threads, but appends them in the order
    /// they finish, as an insert does not preserve insertion order; write
    /// order is one of the orders it can produce.
    ///
    /// The files hold the same rows, in the same order, as the files one
    /// thread writes, but not the same bytes. Row groups close at
    /// [`Self::max_row_group_rows`] exactly, or once their rows' size in
    /// memory reaches [`Self::max_row_group_bytes`], as DuckDB closes them by
    /// buffered input, rather than by the running estimate of their encoded
    /// size; each row group's dictionaries and bloom filters are chosen from
    /// its own rows, as DuckDB chooses each column chunk's, rather than from
    /// the file's first row group; and files roll over at row group
    /// boundaries. The statistics are those of one thread's files but for
    /// three things: the column sizes follow the different encoding; files
    /// that roll at other rows have other per-file statistics; and a string
    /// or blob bound is gathered per row group and combined
    /// ([`crate::stats_collect::WrittenLeafStats::merge_ordered`]), so where
    /// a value over 256 bytes truncates short of its 256th byte, the bound
    /// recorded can be looser than one thread's, or missing where one thread
    /// records one. Every bound recorded still bounds the values.
    ///
    /// The pool has at most `2 × threads` row groups out (handed to it and
    /// not yet appended) across the whole write, plus one for each other
    /// file sequence, open partition file or lane holding rows, each as
    /// large as the row group size makes it. With `max_row_group_bytes` set,
    /// a row group is also held back while the input and encoded pages of
    /// those out pass four times that a thread, unless its own file sequence
    /// has none out. Files written with content-defined chunking, and
    /// encrypted files, are still encoded on the thread that writes.
    ///
    /// [`Self::encode_pool`], when set, takes precedence: the write encodes
    /// on that pool instead, whatever this says.
    pub encode_parallelism: Option<usize>,
    /// A pool, shared across writes, that encodes this write's row groups
    /// instead of a pool of the write's own ([`Self::encode_parallelism`],
    /// which a pool set here overrides); `None` leaves the writer's pool
    /// unchanged. Its threads and byte budget bound every write sharing it
    /// together, and a row group it cannot take is encoded on the thread
    /// that writes rather than refused; see [`EncodePool`]. A write's files
    /// are those it writes on a pool of its own, whichever pool encodes
    /// them, so at any `encode_parallelism`, 1 included, they are a parallel
    /// write's files ([`Self::encode_parallelism`]).
    pub encode_pool: Option<Arc<EncodePool>>,
    /// The write's own byte budget for what encoding its row groups holds
    /// on an encode pool, beside the pool's budget: every byte a row group
    /// holds while it is assembled, encoded (on the pool or, when the pool
    /// cannot take it, on the writing thread) and waits to be appended is
    /// counted in it. A row group is handed to the pool only when this has
    /// room for it as well as the pool's budget; otherwise the write goes on
    /// exactly as when the pool's budget is spent: it appends its earliest
    /// row group out first, and with none out a shared pool's write encodes
    /// the row group on the writing thread while a write's own pool hands it
    /// out regardless. A budget too small for any row group therefore makes
    /// a shared pool's write encode every row group on the writing thread.
    /// It never changes what is written: row groups, encodings and files
    /// are the same with or without it. Before the row group being
    /// assembled grows past it, the write appends its earliest row group
    /// out, waiting for its encoding if need be; only a queue with none of
    /// its own row groups out goes past it, as it could not otherwise go on.
    /// Each data file being written at once (a write's file sequence, each
    /// of its lanes, each open partition) has a queue of its own, which
    /// appends only its own row groups. Each lane of a write split into `n`
    /// lanes ([`TableWriteSession::lanes`]) writes from an equal share of
    /// the budget, `1 / n` of its limit, and each open partition of a
    /// partitioned write (or of a lane) from an equal share of the budget
    /// (or of the lane's share) over the partitions open when it asks,
    /// taking every byte from the budget too: so one queue never spends another's room,
    /// and a queue past its share drains its own row groups first. (A
    /// budget whose pool reports no limit is not divided.) A queue goes
    /// past its share only with none of its own row groups out, by at most
    /// about three row groups' in-memory size (the row group being
    /// assembled, and twice it for the same row group encoded or handed
    /// out), plus the excess of an encoded row group's true size over its
    /// charge. The bytes the rows already hold, and an encoded row group's
    /// true size, are counted even past its limit ([`MemoryPool::grow`]), so
    /// a caller that wants a bound gives each queue's share room for three
    /// row groups (three times the row-group byte cap) before the write
    /// starts.
    /// A write dropped mid-write gives back the bytes of its row groups on
    /// the pool once the pool's threads let go of them, not at the drop.
    /// `None` counts nothing beyond the pool's budget. Applies to writes on
    /// an encode pool, shared or the write's own.
    ///
    /// [`MemoryPool::grow`]: datafusion::execution::memory_pool::MemoryPool::grow
    pub encode_memory: Option<Arc<dyn datafusion::execution::memory_pool::MemoryPool>>,
    /// Whether inserts honor the table's active sort order where the catalog
    /// stores no `sort_on_insert` setting: a stored table, schema or
    /// catalog-wide setting outranks it, as official has no session override
    /// of its stored option ([`DuckLakeTableWriter::table_sort_on_insert`]).
    pub sort_on_insert: Option<bool>,
    /// Whether partition values appear as Hive-style directories in file paths.
    pub hive_file_pattern: Option<bool>,
    /// Whether merge and rewrite maintenance include this table.
    pub auto_compact: Option<bool>,
    /// Minimum deleted-row fraction for automatic rewrite selection.
    pub rewrite_delete_threshold: Option<f64>,
    /// When merge and rewrite first flush the table's inlined data; `None`
    /// takes [`InlinedFlushPolicy::default`], which never does.
    pub inlined_flush_policy: Option<InlinedFlushPolicy>,
    deferred_error: Option<String>,
}

/// Parquet writer settings for one column ([`DuckLakeWriteOptions::column_options`]).
/// A `None` field leaves the file-wide setting.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct ColumnWriteOptions {
    /// Target encoded bytes per data page of this column, in place of
    /// [`DuckLakeWriteOptions::data_page_size_limit`]. Best effort, as that is.
    pub page_size_limit: Option<usize>,
    /// Compression codec of this column, in place of the file's. `LZO`,
    /// which the Parquet writer cannot produce, is refused.
    pub compression: Option<Compression>,
    /// Whether this column is dictionary-encoded. Set, it replaces the choice a
    /// data file otherwise makes from its first row group, and the column gets
    /// no bloom filter unless [`Self::bloom_filter`] gives it one.
    pub dictionary_enabled: Option<bool>,
    /// Whether this column gets a bloom filter, at DuckDB's false-positive
    /// rate of 0.01. Set, it replaces the choice a data file otherwise makes
    /// from its first row group, which gives a filter only to a column that
    /// keeps its dictionary. So `true` gives a column of mostly distinct values,
    /// such as an id, a filter that a point lookup can skip row groups with.
    /// The filter is sized for a full row group and folded down to the values
    /// written, so a small file gets a small filter.
    pub bloom_filter: Option<bool>,
    /// The column's value encoding; with a dictionary, the encoding used once
    /// the dictionary falls back. A write refuses, before it writes anything, a
    /// dictionary encoding (`RLE_DICTIONARY`, `PLAIN_DICTIONARY`; use
    /// [`Self::dictionary_enabled`]) and an encoding a leaf's Parquet type
    /// cannot take: `RLE` is for booleans, `DELTA_BINARY_PACKED` for 32- and
    /// 64-bit integers, `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY` for
    /// strings and binary, `BYTE_STREAM_SPLIT` for floats, integers and
    /// fixed-length binary; `PLAIN` takes any.
    pub encoding: Option<Encoding>,
}

impl ColumnWriteOptions {
    /// Settings that leave every file-wide setting in place.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`Self::page_size_limit`].
    #[must_use]
    pub fn with_page_size_limit(mut self, bytes: usize) -> Self {
        self.page_size_limit = Some(bytes);
        self
    }

    /// Sets [`Self::compression`].
    #[must_use]
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = Some(compression);
        self
    }

    /// Sets [`Self::dictionary_enabled`].
    #[must_use]
    pub fn with_dictionary_enabled(mut self, enabled: bool) -> Self {
        self.dictionary_enabled = Some(enabled);
        self
    }

    /// Sets [`Self::encoding`].
    #[must_use]
    pub fn with_encoding(mut self, encoding: Encoding) -> Self {
        self.encoding = Some(encoding);
        self
    }

    /// Sets [`Self::bloom_filter`].
    #[must_use]
    pub fn with_bloom_filter(mut self, enabled: bool) -> Self {
        self.bloom_filter = Some(enabled);
        self
    }

    /// `self` with each field `overrides` sets replaced.
    fn with_overrides(mut self, overrides: &Self) -> Self {
        if overrides.page_size_limit.is_some() {
            self.page_size_limit = overrides.page_size_limit;
        }
        if overrides.compression.is_some() {
            self.compression = overrides.compression;
        }
        if overrides.dictionary_enabled.is_some() {
            self.dictionary_enabled = overrides.dictionary_enabled;
        }
        if overrides.encoding.is_some() {
            self.encoding = overrides.encoding;
        }
        if overrides.bloom_filter.is_some() {
            self.bloom_filter = overrides.bloom_filter;
        }
        self
    }
}

/// Refuse an `encoding` parquet-rs cannot write for a leaf of `physical_type`
/// (it panics opening such a column rather than returning an error), and a
/// dictionary encoding, which is not a value encoding there.
fn check_column_encoding(
    column: &str,
    encoding: Encoding,
    physical_type: parquet::basic::Type,
) -> Result<()> {
    use parquet::basic::Type;
    let supported = match encoding {
        Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
            return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                "column {column}: {encoding} is a dictionary encoding; set \
                 dictionary_enabled instead"
            )));
        },
        Encoding::PLAIN => true,
        Encoding::RLE => physical_type == Type::BOOLEAN,
        Encoding::DELTA_BINARY_PACKED => matches!(physical_type, Type::INT32 | Type::INT64),
        Encoding::DELTA_LENGTH_BYTE_ARRAY | Encoding::DELTA_BYTE_ARRAY => {
            physical_type == Type::BYTE_ARRAY
        },
        Encoding::BYTE_STREAM_SPLIT => matches!(
            physical_type,
            Type::FLOAT | Type::DOUBLE | Type::INT32 | Type::INT64 | Type::FIXED_LEN_BYTE_ARRAY
        ),
        _ => false,
    };
    if supported {
        Ok(())
    } else {
        Err(crate::error::DuckLakeError::InvalidConfig(format!(
            "column {column}: encoding {encoding} cannot write {physical_type} values"
        )))
    }
}

/// Merge `overrides` into `options` column by column, field by field.
fn merge_column_options(
    options: &mut HashMap<String, ColumnWriteOptions>,
    overrides: &HashMap<String, ColumnWriteOptions>,
) {
    for (column, column_overrides) in overrides {
        let merged = options
            .remove(column)
            .unwrap_or_default()
            .with_overrides(column_overrides);
        options.insert(column.clone(), merged);
    }
}

impl DuckLakeWriteOptions {
    /// Sets the Parquet settings of the top-level column `column`
    /// ([`Self::column_options`]), replacing any set before.
    #[must_use]
    pub fn with_column_options(
        mut self,
        column: impl Into<String>,
        options: ColumnWriteOptions,
    ) -> Self {
        self.column_options.insert(column.into(), options);
        self
    }

    pub(crate) fn from_metadata_settings(settings: &HashMap<String, String>) -> Result<Self> {
        let compression_name = settings
            .get("parquet_compression")
            .map(String::as_str)
            .unwrap_or("snappy");
        let compression_level = compression_name
            .eq_ignore_ascii_case("zstd")
            .then(|| {
                setting_i32(settings, "parquet_compression_level").map(|level| level.or(Some(3)))
            })
            .transpose()?
            .flatten();

        Ok(Self {
            data_inlining_row_limit: Some(
                settings
                    .get("data_inlining_row_limit")
                    .map(|value| crate::metadata_writer::stored_inlining_limit(value))
                    .transpose()?
                    .unwrap_or(DEFAULT_DATA_INLINING_ROW_LIMIT),
            ),
            compression: Some(setting_compression(compression_name, compression_level)?),
            parquet_version: setting_parquet_version(settings)?,
            max_row_group_rows: setting_usize(settings, "parquet_row_group_size", Some(122_880))?,
            max_row_group_bytes: setting_size(settings, "parquet_row_group_size_bytes", None)?,
            // Official stores no page settings; a writer's own apply.
            data_page_row_count_limit: None,
            data_page_size_limit: None,
            write_batch_size: None,
            column_options: HashMap::new(),
            target_file_size: setting_size(
                settings,
                "target_file_size",
                Some(DEFAULT_TARGET_FILE_SIZE),
            )?,
            max_open_partitions: None,
            upload_concurrency: None,
            encode_parallelism: None,
            encode_pool: None,
            encode_memory: None,
            // Official sorts only while the option reads exactly `true`.
            sort_on_insert: Some(
                settings
                    .get("sort_on_insert")
                    .is_none_or(|value| value == "true"),
            ),
            // Official writes Hive-style paths only while the option reads
            // exactly `true` (`UseHiveFilePattern`).
            hive_file_pattern: Some(
                settings
                    .get("hive_file_pattern")
                    .is_none_or(|value| value == "true"),
            ),
            // Official compacts and flushes a table only while its option
            // reads exactly `true`; any other value turns them off.
            auto_compact: Some(
                settings
                    .get("auto_compact")
                    .is_none_or(|value| value == "true"),
            ),
            rewrite_delete_threshold: setting_f64(
                settings,
                "rewrite_delete_threshold",
                Some(0.95),
            )?,
            inlined_flush_policy: None,
            deferred_error: None,
        })
    }

    pub(crate) fn from_metadata_settings_deferred(settings: &HashMap<String, String>) -> Self {
        Self::from_metadata_settings(settings).unwrap_or_else(|e| Self {
            deferred_error: Some(e.to_string()),
            ..Self::default()
        })
    }

    /// Sets the `data_inlining_row_limit` a [`DuckLakeTableWriter`] (or a
    /// catalog's SQL writes, through
    /// [`DuckLakeCatalog::with_write_options`](crate::DuckLakeCatalog::with_write_options))
    /// applies where the catalog stores none, as official's
    /// `DATA_INLINING_ROW_LIMIT` attach option applies: a stored table, schema
    /// or catalog-wide setting outranks it, and it outranks the metadata
    /// writer's own ([`MetadataWriter::data_inlining_row_limit`]). It decides
    /// whether a write is inlined, whether reserved column names are refused,
    /// and whether a new schema version gets an inlined data table. Without
    /// any of them, official's default ([`DEFAULT_DATA_INLINING_ROW_LIMIT`])
    /// applies; `0` writes every row to Parquet.
    #[must_use]
    pub fn with_data_inlining_row_limit(mut self, limit: usize) -> Self {
        self.data_inlining_row_limit = Some(limit);
        self
    }

    /// Sets the pool, shared across writes, that encodes row groups
    /// ([`Self::encode_pool`]).
    #[must_use]
    pub fn with_encode_pool(mut self, pool: Arc<EncodePool>) -> Self {
        self.encode_pool = Some(pool);
        self
    }

    /// Sets the write's own byte budget for what encoding its row groups
    /// holds ([`Self::encode_memory`]).
    #[must_use]
    pub fn with_encode_memory(
        mut self,
        memory: Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
    ) -> Self {
        self.encode_memory = Some(memory);
        self
    }

    /// Sets when merge and rewrite first flush a table's inlined data
    /// ([`InlinedFlushPolicy`]).
    #[must_use]
    pub fn with_inlined_flush_policy(mut self, policy: InlinedFlushPolicy) -> Self {
        self.inlined_flush_policy = Some(policy);
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        match &self.deferred_error {
            Some(error) => Err(crate::error::DuckLakeError::InvalidConfig(format!(
                "Invalid DuckLake write settings: {error}"
            ))),
            None => Ok(()),
        }
    }

    pub(crate) fn with_overrides(mut self, overrides: &Self) -> Self {
        if overrides.data_inlining_row_limit.is_some() {
            self.data_inlining_row_limit = overrides.data_inlining_row_limit;
        }
        if overrides.compression.is_some() {
            self.compression = overrides.compression;
        }
        if overrides.parquet_version.is_some() {
            self.parquet_version = overrides.parquet_version;
        }
        if overrides.max_row_group_rows.is_some() {
            self.max_row_group_rows = overrides.max_row_group_rows;
        }
        if overrides.max_row_group_bytes.is_some() {
            self.max_row_group_bytes = overrides.max_row_group_bytes;
        }
        if overrides.data_page_row_count_limit.is_some() {
            self.data_page_row_count_limit = overrides.data_page_row_count_limit;
        }
        if overrides.data_page_size_limit.is_some() {
            self.data_page_size_limit = overrides.data_page_size_limit;
        }
        if overrides.write_batch_size.is_some() {
            self.write_batch_size = overrides.write_batch_size;
        }
        merge_column_options(&mut self.column_options, &overrides.column_options);
        if overrides.target_file_size.is_some() {
            self.target_file_size = overrides.target_file_size;
        }
        if overrides.max_open_partitions.is_some() {
            self.max_open_partitions = overrides.max_open_partitions;
        }
        if overrides.upload_concurrency.is_some() {
            self.upload_concurrency = overrides.upload_concurrency;
        }
        if overrides.encode_parallelism.is_some() {
            self.encode_parallelism = overrides.encode_parallelism;
        }
        if overrides.encode_pool.is_some() {
            self.encode_pool.clone_from(&overrides.encode_pool);
        }
        if overrides.encode_memory.is_some() {
            self.encode_memory.clone_from(&overrides.encode_memory);
        }
        if overrides.sort_on_insert.is_some() {
            self.sort_on_insert = overrides.sort_on_insert;
        }
        if overrides.hive_file_pattern.is_some() {
            self.hive_file_pattern = overrides.hive_file_pattern;
        }
        if overrides.auto_compact.is_some() {
            self.auto_compact = overrides.auto_compact;
        }
        if overrides.rewrite_delete_threshold.is_some() {
            self.rewrite_delete_threshold = overrides.rewrite_delete_threshold;
        }
        if overrides.inlined_flush_policy.is_some() {
            self.inlined_flush_policy = overrides.inlined_flush_policy;
        }
        self
    }
}

/// A stored `UBIGINT` option, read with DuckDB's `VARCHAR` cast as official
/// reads it.
fn setting_usize(
    settings: &HashMap<String, String>,
    key: &str,
    default: Option<usize>,
) -> Result<Option<usize>> {
    settings
        .get(key)
        .map(|value| {
            crate::duckdb_cast::varchar_to_ubigint(value)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| {
                    crate::error::DuckLakeError::InvalidConfig(format!(
                        "Invalid ducklake_metadata {key} value '{value}': could not convert it \
                         to UBIGINT"
                    ))
                })
        })
        .transpose()
        .map(|value| value.or(default))
}

fn setting_i32(settings: &HashMap<String, String>, key: &str) -> Result<Option<i32>> {
    settings
        .get(key)
        .map(|value| {
            value.parse::<i32>().map_err(|e| {
                crate::error::DuckLakeError::InvalidConfig(format!(
                    "Invalid ducklake_metadata {key} value '{value}': {e}"
                ))
            })
        })
        .transpose()
}

fn setting_f64(
    settings: &HashMap<String, String>,
    key: &str,
    default: Option<f64>,
) -> Result<Option<f64>> {
    // Read with DuckDB's `VARCHAR` cast, as official reads a stored `DOUBLE`.
    let value = settings
        .get(key)
        .map(|value| {
            crate::duckdb_cast::varchar_to_double(value).ok_or_else(|| {
                crate::error::DuckLakeError::InvalidConfig(format!(
                    "Invalid ducklake_metadata {key} value '{value}': could not convert it to \
                     DOUBLE"
                ))
            })
        })
        .transpose()?
        .or(default);
    // `value < 0 || value > 1`, which a NaN passes, as `ducklake_set_option`
    // accepts it.
    #[allow(clippy::manual_range_contains)]
    if value.is_some_and(|value| value < 0.0 || value > 1.0) {
        return Err(crate::error::DuckLakeError::InvalidConfig(format!(
            "ducklake_metadata {key} must be in [0.0, 1.0]"
        )));
    }
    Ok(value)
}

fn setting_parquet_version(settings: &HashMap<String, String>) -> Result<Option<WriterVersion>> {
    settings
        .get("parquet_version")
        .map(|value| match value.to_ascii_lowercase().as_str() {
            "1" | "v1" => Ok(WriterVersion::PARQUET_1_0),
            "2" | "v2" => Ok(WriterVersion::PARQUET_2_0),
            _ => Err(crate::error::DuckLakeError::InvalidConfig(format!(
                "Invalid ducklake_metadata parquet_version '{value}'; expected 1, 2, V1, or V2"
            ))),
        })
        .transpose()
}

fn setting_size(
    settings: &HashMap<String, String>,
    key: &str,
    default: Option<usize>,
) -> Result<Option<usize>> {
    // Official stores a byte count and reads it as a `UBIGINT`; a value with a
    // unit (`512MB`), which releases before this one stored as given, still
    // reads as that many bytes.
    settings
        .get(key)
        .map(|value| {
            match crate::duckdb_cast::varchar_to_ubigint(value)
                .and_then(|value| usize::try_from(value).ok())
            {
                Some(bytes) => Ok(bytes),
                None => parse_size(key, value),
            }
        })
        .transpose()
        .map(|value| value.or(default))
}

fn parse_size(key: &str, value: &str) -> Result<usize> {
    let value = value.trim();
    let digits = value.bytes().take_while(u8::is_ascii_digit).count();
    let (number, unit) = value.split_at(digits);
    if number.is_empty() {
        return Err(crate::error::DuckLakeError::InvalidConfig(format!(
            "Invalid ducklake_metadata {key} size '{value}'"
        )));
    }
    let number = number.parse::<usize>().map_err(|e| {
        crate::error::DuckLakeError::InvalidConfig(format!(
            "Invalid ducklake_metadata {key} size '{value}': {e}"
        ))
    })?;
    let multiplier = match unit.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "kb" => 1_000,
        "mb" => 1_000_000,
        "gb" => 1_000_000_000,
        "tb" => 1_000_000_000_000,
        "kib" => 1 << 10,
        "mib" => 1 << 20,
        "gib" => 1 << 30,
        "tib" => 1usize << 40,
        _ => {
            return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                "Invalid ducklake_metadata {key} size unit in '{value}'"
            )));
        },
    };
    number.checked_mul(multiplier).ok_or_else(|| {
        crate::error::DuckLakeError::InvalidConfig(format!(
            "ducklake_metadata {key} size '{value}' exceeds usize"
        ))
    })
}

fn setting_compression(name: &str, level: Option<i32>) -> Result<Compression> {
    let invalid = |e: parquet::errors::ParquetError| {
        crate::error::DuckLakeError::InvalidConfig(format!(
            "Invalid ducklake_metadata parquet_compression_level {}: {e}",
            level.unwrap_or_default()
        ))
    };
    match name.to_ascii_lowercase().as_str() {
        "uncompressed" => Ok(Compression::UNCOMPRESSED),
        "snappy" => Ok(Compression::SNAPPY),
        "gzip" => Ok(Compression::GZIP(GzipLevel::default())),
        "brotli" => Ok(Compression::BROTLI(BrotliLevel::default())),
        "zstd" => Ok(Compression::ZSTD(match level {
            None | Some(0) => ZstdLevel::default(),
            Some(level) => ZstdLevel::try_new(level).map_err(invalid)?,
        })),
        "lz4" | "lz4_raw" => Ok(Compression::LZ4_RAW),
        _ => Err(crate::error::DuckLakeError::InvalidConfig(format!(
            "Unsupported ducklake_metadata parquet_compression '{name}'"
        ))),
    }
}

/// Options shared by streaming and partitioned table writes.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TableWriteOptions {
    /// Metadata recorded in the snapshot change row.
    pub commit_metadata: SnapshotCommitMetadata,
    /// Catalog snapshot against which this write read its input.
    ///
    /// The commit fails if the target table's data files, delete files or
    /// inlined rows changed after this snapshot, including a commit that only
    /// deleted rows. Commits to other tables do not cause a conflict.
    pub expected_base_snapshot_id: Option<i64>,
}

impl TableWriteOptions {
    /// Creates default write options.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            commit_metadata: SnapshotCommitMetadata::new(),
            expected_base_snapshot_id: None,
        }
    }

    /// Attaches metadata to the committed snapshot.
    #[must_use]
    pub fn with_commit_metadata(mut self, commit_metadata: SnapshotCommitMetadata) -> Self {
        self.commit_metadata = commit_metadata;
        self
    }

    /// Requires the write to commit against the target table's data-file
    /// generation visible at `snapshot_id`.
    #[must_use]
    pub const fn with_expected_base_snapshot_id(mut self, snapshot_id: i64) -> Self {
        self.expected_base_snapshot_id = Some(snapshot_id);
        self
    }
}

/// The rows of a delete file's `file_path` column built at a time: a
/// multiple of the Parquet writer's mini-batch of a required column (1024
/// rows), so the column's pages are those of one array of every row.
const DELETE_FILE_PATH_ROWS: usize = 64 * 1024;

/// Write the rows of a delete file of `schema` (`file_path`, `pos`, then the
/// snapshot of each position when `snapshots` is given) with `writer`, and
/// return what it wrote to.
///
/// The file is the one [`ArrowWriter::write`] writes of one batch of every
/// row: the same row groups, each column handed to its column writer whole,
/// except that `file_path`, which repeats the data file's path in every row,
/// is built and handed over `path_rows` rows at a time, so only that many
/// copies of the path are held rather than one per deleted row. That column
/// has no NULLs, and its writer cuts pages in mini-batches of the writer's
/// `write_batch_size`, which `path_rows` keeps whole.
fn write_delete_rows<W: std::io::Write + Send>(
    writer: ArrowWriter<W>,
    schema: &SchemaRef,
    data_file_path: &str,
    positions: &[i64],
    snapshots: Option<&[i64]>,
    path_rows: usize,
) -> Result<W> {
    use arrow::array::{ArrayRef, Int64Array, StringArray};
    use parquet::arrow::arrow_writer::compute_leaves;

    let (mut file, columns) = writer.into_serialized_writer()?;
    let group_rows = file
        .properties()
        .max_row_group_row_count()
        .unwrap_or(usize::MAX)
        .max(1);
    let path_rows = path_rows.max(1);
    if let Some(snapshots) = snapshots
        && snapshots.len() != positions.len()
    {
        return Err(crate::DuckLakeError::Internal(format!(
            "a delete file of {} positions was given {} snapshots",
            positions.len(),
            snapshots.len()
        )));
    }
    let write = |writer: &mut parquet::arrow::arrow_writer::ArrowColumnWriter,
                 field: &Field,
                 array: ArrayRef|
     -> Result<()> {
        for leaf in compute_leaves(field, &array)? {
            writer.write(&leaf)?;
        }
        Ok(())
    };
    for (group, start) in (0..positions.len()).step_by(group_rows).enumerate() {
        let end = start.saturating_add(group_rows).min(positions.len());
        let mut writers = columns.create_column_writers(group)?;
        for from in (start..end).step_by(path_rows) {
            let to = from.saturating_add(path_rows).min(end);
            let paths =
                StringArray::from_iter_values(std::iter::repeat_n(data_file_path, to - from));
            write(&mut writers[0], schema.field(0), Arc::new(paths))?;
        }
        let pos = Int64Array::from(positions[start..end].to_vec());
        write(&mut writers[1], schema.field(1), Arc::new(pos))?;
        if let Some(snapshots) = snapshots {
            let snapshots = Int64Array::from(snapshots[start..end].to_vec());
            write(&mut writers[2], schema.field(2), Arc::new(snapshots))?;
        }
        let mut row_group = file.next_row_group()?;
        for writer in writers {
            writer.close()?.append_to_row_group(&mut row_group)?;
        }
        row_group.close()?;
    }
    Ok(file.into_inner()?)
}

#[derive(Debug)]
struct PreparedTableWrite {
    write: StagedTableWrite,
    object_paths: Vec<ObjectPath>,
    files_written: usize,
    records_written: i64,
    /// What each of `write.rewritten_deletes` holds, in the same order.
    rewrite_sources: Vec<RewrittenDeleteSource>,
}

/// What a statement's rewritten delete file holds, kept so the commit can
/// write it again with the statement's deletions dated to a later snapshot.
#[derive(Debug, Clone)]
pub(crate) struct RewrittenDeleteSource {
    /// The data file the deletions target, as its delete file records it.
    pub(crate) data_file_path: String,
    /// The replaced delete file's positions with the snapshot that deleted each.
    pub(crate) existing: Vec<(i64, i64)>,
    /// The statement's positions.
    pub(crate) positions: Vec<i64>,
}

/// A delete file a statement rewrote, with what it holds.
#[derive(Debug, Clone)]
pub(crate) struct RewrittenDelete {
    pub(crate) entry: crate::metadata_writer::InlinedFlushFileDelete,
    pub(crate) source: RewrittenDeleteSource,
}

/// Attempts of a staged commit whose rewritten delete files must be re-dated
/// because other snapshots landed first: official DuckLake's default
/// `ducklake_max_retry_count`, which bounds its attempts, the first included.
const MAX_COMMIT_ATTEMPTS: u32 = 10;

/// How many delete files a retried commit rewrites at once. Official rewrites
/// them as concurrent tasks (duckdb/ducklake#1875) on its async scheduler
/// (#1999): each mostly waits on storage, and the retry cannot take its
/// snapshot id until all are written, so the fewer round trips, the shorter
/// the window in which another commit can take the id first.
const REDATE_CONCURRENCY: usize = 16;

/// Official DuckLake's default `ducklake_retry_wait_ms`.
const RETRY_WAIT_MS: f64 = 100.0;

/// Official DuckLake's default `ducklake_retry_backoff`.
const RETRY_BACKOFF: f64 = 1.5;

/// The wait before the attempt after failed attempt `attempt` (0-based), as
/// official waits: `retry_wait_ms * [0.5, 1.0) * retry_backoff ^ attempt`.
fn retry_wait(attempt: u32) -> std::time::Duration {
    let random = (uuid::Uuid::new_v4().as_u128() >> 75) as f64 / (1u64 << 53) as f64;
    let multiplier = (random + 1.0) / 2.0;
    std::time::Duration::from_secs_f64(
        RETRY_WAIT_MS * multiplier * RETRY_BACKOFF.powi(attempt as i32) / 1_000.0,
    )
}

/// A set of table changes committed in one DuckLake snapshot.
///
/// DuckDB, SQLite, MySQL, and both PostgreSQL writers finalize new or existing
/// tables in this transaction. Empty staging calls add no result entry, and an
/// empty transaction returns without publishing a snapshot. Inlined deletes
/// ignore missing row identities and rows inserted by the same transaction;
/// concurrent changes still conflict. An explicit expected-base snapshot adds
/// a table-state precondition, including for append stages.
#[derive(Debug)]
pub struct DuckLakeWriteTransaction<'a> {
    writer: &'a DuckLakeTableWriter,
    writes: Vec<PreparedTableWrite>,
    commit_metadata: SnapshotCommitMetadata,
    expected_base_snapshot_id: Option<i64>,
}

/// High-level writer for DuckLake tables.
#[derive(Debug, Clone)]
pub struct DuckLakeTableWriter {
    metadata: Arc<dyn MetadataWriter>,
    /// The snapshot a SQL statement planned against, when earlier than the
    /// head its write begins at: changes committed since it conflict with
    /// the write as they do with official's insert.
    planned_base_snapshot: Option<i64>,
    object_store: Arc<dyn ObjectStore>,
    /// The key path portion of the data_path (e.g., "/prefix/data/")
    base_key_path: String,
    /// Compression codec for written data files. Defaults to `UNCOMPRESSED`;
    /// override via [`DuckLakeTableWriter::with_compression`] to trade write
    /// CPU for ~2x smaller files (e.g. `LZ4`, `SNAPPY`, `ZSTD`).
    compression: Compression,
    writer_version: WriterVersion,
    /// Optional max rows per parquet row group. `None` leaves the parquet
    /// default. Set via [`DuckLakeTableWriter::with_max_row_group_rows`].
    max_row_group_rows: Option<usize>,
    /// Optional max *uncompressed* bytes per parquet row group. `None` leaves
    /// the parquet default (rows-only). A reader decodes a whole row group at
    /// once, so a byte cap bounds reader memory for wide schemas (e.g. large
    /// vector columns). Set via [`DuckLakeTableWriter::with_max_row_group_bytes`].
    max_row_group_bytes: Option<usize>,
    /// Optional Parquet data page row count limit, data page byte limit and
    /// write batch size ([`DuckLakeWriteOptions::data_page_row_count_limit`]
    /// and its siblings). `None` leaves each parquet default.
    data_page_row_count_limit: Option<usize>,
    data_page_size_limit: Option<usize>,
    write_batch_size: Option<usize>,
    /// Per-column Parquet settings ([`DuckLakeWriteOptions::column_options`]).
    column_options: HashMap<String, ColumnWriteOptions>,
    /// How many finished data files a write uploads concurrently. Defaults to
    /// [`DEFAULT_UPLOAD_CONCURRENCY`]; override via
    /// [`DuckLakeTableWriter::with_upload_concurrency`].
    upload_concurrency: usize,
    /// Threads that encode a write's row groups. Defaults to 1; override via
    /// [`DuckLakeTableWriter::with_encode_parallelism`].
    encode_parallelism: usize,
    /// A pool shared across writes that encodes row groups in place of a
    /// pool of the write's own; set via
    /// [`DuckLakeTableWriter::with_encode_pool`].
    encode_pool: Option<Arc<EncodePool>>,
    /// The write's own byte budget for what encoding its row groups holds;
    /// set via [`DuckLakeTableWriter::with_encode_memory`].
    encode_memory: Option<Arc<dyn datafusion::execution::memory_pool::MemoryPool>>,
    /// Target data file size in approximate encoded bytes. A write rolls over to a
    /// new file once the current file's estimated encoded size reaches this, so a
    /// large write produces several files instead of one. Paired with a sort order,
    /// each file then covers a contiguous, non-overlapping value range — which is
    /// what lets DuckLake skip whole files by their min/max at query time. Defaults
    /// to [`DEFAULT_TARGET_FILE_SIZE`] (matching official DuckLake); override via
    /// [`DuckLakeTableWriter::with_target_file_size`].
    target_file_size: usize,
    /// Max parquet files a partitioned streaming write keeps open concurrently.
    /// Defaults to [`DEFAULT_MAX_OPEN_PARTITIONS`]; override via
    /// [`DuckLakeTableWriter::with_max_open_partitions`].
    max_open_partitions: usize,
    data_inlining_row_limit: Option<usize>,
    /// The `sort_on_insert` applied where the catalog stores none
    /// ([`Self::table_sort_on_insert`]).
    sort_on_insert: bool,
    /// Set by the deprecated flush: every write goes to Parquet, whatever
    /// inlining limit is stored, and sorts by the table's sort order whatever
    /// `sort_on_insert` says, as official's flush does.
    flushing_inlined: bool,
    hive_file_pattern: bool,
}

/// Whether an error came from the metadata database or the object store or
/// file system, after which this crate leaves files it wrote in place rather
/// than guess whether anything references them.
pub(crate) fn is_transport_error(error: &crate::error::DuckLakeError) -> bool {
    use crate::error::DuckLakeError;
    match error {
        DuckLakeError::ObjectStore(_) | DuckLakeError::Io(_) => true,
        #[cfg(any(
            feature = "metadata-postgres",
            feature = "metadata-mysql",
            feature = "metadata-sqlite"
        ))]
        DuckLakeError::Sqlx(_) => true,
        #[cfg(feature = "metadata-duckdb")]
        DuckLakeError::DuckDb(_) => true,
        _ => false,
    }
}

impl DuckLakeTableWriter {
    pub fn new(
        metadata: Arc<dyn MetadataWriter>,
        object_store: Arc<dyn ObjectStore>,
    ) -> Result<Self> {
        let data_path_str = metadata.get_data_path()?;
        let (_, key_path) = parse_object_store_url(&data_path_str)?;

        Ok(Self {
            metadata,
            planned_base_snapshot: None,
            object_store,
            base_key_path: key_path,
            compression: Compression::UNCOMPRESSED,
            writer_version: WriterVersion::PARQUET_2_0,
            max_row_group_rows: None,
            max_row_group_bytes: None,
            data_page_row_count_limit: None,
            data_page_size_limit: None,
            write_batch_size: None,
            column_options: HashMap::new(),
            upload_concurrency: DEFAULT_UPLOAD_CONCURRENCY,
            encode_parallelism: 1,
            encode_pool: None,
            encode_memory: None,
            target_file_size: DEFAULT_TARGET_FILE_SIZE,
            max_open_partitions: DEFAULT_MAX_OPEN_PARTITIONS,
            data_inlining_row_limit: None,
            sort_on_insert: true,
            flushing_inlined: false,
            hive_file_pattern: true,
        })
    }

    /// Starts a write transaction that can stage changes for multiple tables.
    #[must_use]
    pub fn transaction(&self) -> DuckLakeWriteTransaction<'_> {
        DuckLakeWriteTransaction {
            writer: self,
            writes: Vec::new(),
            commit_metadata: SnapshotCommitMetadata::default(),
            expected_base_snapshot_id: None,
        }
    }

    /// Override the parquet compression codec used for written data files.
    /// Defaults to [`Compression::UNCOMPRESSED`].
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }

    /// Cap the number of rows per parquet row group. Leaves the parquet
    /// default when unset.
    pub fn with_max_row_group_rows(mut self, rows: usize) -> Self {
        self.max_row_group_rows = Some(rows);
        self
    }

    /// Cap the *uncompressed* bytes per parquet row group, flushing the row
    /// group once it is reached. Because a parquet reader must decode an entire
    /// row group into memory at once, this bounds reader memory for wide
    /// schemas (e.g. large `List`/`FixedSizeList` vector columns) that would
    /// otherwise build multi-GiB row groups at the rows-only default. Leaves
    /// the parquet default when unset.
    pub fn with_max_row_group_bytes(mut self, bytes: usize) -> Self {
        self.max_row_group_bytes = Some(bytes);
        self
    }

    /// Override the target data file size (approx encoded bytes) at which a write
    /// rolls over to a new file, estimated from the writer's flushed + in-progress
    /// size and checked at batch boundaries once the file's first row group is
    /// complete, so a file holds at least one row group. Combined with a sort order, each file
    /// holds a contiguous value range with a tight min/max, enabling file-level
    /// pruning. Defaults to [`DEFAULT_TARGET_FILE_SIZE`].
    pub fn with_target_file_size(mut self, bytes: usize) -> Self {
        self.target_file_size = bytes.max(MINIMUM_TARGET_FILE_SIZE);
        self
    }

    /// The target file size at which writes roll over (see
    /// [`with_target_file_size`](Self::with_target_file_size)).
    pub fn target_file_size(&self) -> usize {
        self.target_file_size
    }

    /// Cap the number of parquet files a partitioned streaming write keeps open at
    /// once. Defaults to [`DEFAULT_MAX_OPEN_PARTITIONS`]. Clamped to at least 1.
    pub fn with_max_open_partitions(mut self, files: usize) -> Self {
        self.max_open_partitions = files.max(1);
        self
    }

    /// Override how many finished data files a write uploads concurrently.
    /// Defaults to [`DEFAULT_UPLOAD_CONCURRENCY`]. Values below 1 are clamped to 1
    /// (a write must still upload its files).
    #[must_use]
    pub fn with_upload_concurrency(mut self, files: usize) -> Self {
        self.upload_concurrency = files.max(1);
        self
    }

    /// Encode each write's data files row group by row group on a pool of
    /// `threads` threads. Defaults to 1, the thread that writes. Values below 1
    /// are clamped to 1. The files hold the same rows, in the same order, at
    /// any value, but not the same bytes, and some statistics can differ; see
    /// [`DuckLakeWriteOptions::encode_parallelism`].
    #[must_use]
    pub fn with_encode_parallelism(mut self, threads: usize) -> Self {
        self.encode_parallelism = threads.max(1);
        self
    }

    /// Encode each write's row groups on `pool`, a pool shared across writes
    /// ([`EncodePool::try_new`]), rather than on a pool of the write's own.
    /// Takes precedence over [`Self::with_encode_parallelism`]. See
    /// [`DuckLakeWriteOptions::encode_pool`].
    #[must_use]
    pub fn with_encode_pool(mut self, pool: Arc<EncodePool>) -> Self {
        self.encode_pool = Some(pool);
        self
    }

    /// Count what encoding this writer's row groups holds in `memory` too,
    /// beside the encode pool's budget. See
    /// [`DuckLakeWriteOptions::encode_memory`].
    #[must_use]
    pub fn with_encode_memory(
        mut self,
        memory: Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
    ) -> Self {
        self.encode_memory = Some(memory);
        self
    }

    /// Apply a [`DuckLakeWriteOptions`] set (compression, row-group caps, data
    /// page limits, rollover target, open-partition cap, upload concurrency,
    /// encode parallelism, encode pool, encode memory). Each field overrides
    /// the corresponding setting only when present.
    pub fn with_options(mut self, options: &DuckLakeWriteOptions) -> Self {
        if let Some(limit) = options.data_inlining_row_limit {
            self.data_inlining_row_limit = Some(limit);
        }
        if let Some(compression) = options.compression {
            self.compression = compression;
        }
        if let Some(writer_version) = options.parquet_version {
            self.writer_version = writer_version;
        }
        if let Some(rows) = options.max_row_group_rows {
            self.max_row_group_rows = Some(rows);
        }
        if let Some(bytes) = options.max_row_group_bytes {
            self.max_row_group_bytes = Some(bytes);
        }
        if let Some(rows) = options.data_page_row_count_limit {
            self.data_page_row_count_limit = Some(rows.clamp(1, MAX_DATA_PAGE_ROW_COUNT_LIMIT));
        }
        if let Some(bytes) = options.data_page_size_limit {
            self.data_page_size_limit = Some(bytes);
        }
        if let Some(values) = options.write_batch_size {
            self.write_batch_size = Some(values.max(1));
        }
        merge_column_options(&mut self.column_options, &options.column_options);
        if let Some(bytes) = options.target_file_size {
            self.target_file_size = bytes;
        }
        if let Some(files) = options.max_open_partitions {
            self.max_open_partitions = files.max(1);
        }
        if let Some(files) = options.upload_concurrency {
            self.upload_concurrency = files.max(1);
        }
        if let Some(threads) = options.encode_parallelism {
            self.encode_parallelism = threads.max(1);
        }
        if let Some(pool) = &options.encode_pool {
            self.encode_pool = Some(Arc::clone(pool));
        }
        if let Some(memory) = &options.encode_memory {
            self.encode_memory = Some(Arc::clone(memory));
        }
        if let Some(sort_on_insert) = options.sort_on_insert {
            self.sort_on_insert = sort_on_insert;
        }
        if let Some(hive_file_pattern) = options.hive_file_pattern {
            self.hive_file_pattern = hive_file_pattern;
        }
        self
    }

    /// The file-wide parquet [`WriterProperties`] of every data file this
    /// writer writes: its compression, row-group caps and data page limits.
    ///
    /// Statistics and the offset index keep the parquet defaults: page-level
    /// statistics, so every column chunk gets a column index and an offset
    /// index. Page limits only narrow a read of a few rows because the reader
    /// finds their pages through that page index.
    ///
    /// Float footer statistics differ from DuckDB's writer, which declares
    /// type-defined order and omits min/max for a chunk holding NaN. parquet-rs
    /// declares IEEE 754 total order and keeps the bounds, and has no setting
    /// for either. Both record the `nan_count` DuckDB checks before pruning, so
    /// DuckDB reads these files correctly; see COMPATIBILITY.md and #448.
    fn base_writer_props(&self) -> WriterProperties {
        let mut builder = WriterProperties::builder()
            .set_writer_version(self.writer_version)
            .set_compression(self.compression);
        if let Some(rows) = self.max_row_group_rows {
            builder = builder.set_max_row_group_row_count(Some(rows));
        }
        if let Some(bytes) = self.max_row_group_bytes {
            builder = builder.set_max_row_group_bytes(Some(bytes));
        }
        if let Some(rows) = self.data_page_row_count_limit {
            builder = builder.set_data_page_row_count_limit(rows);
        }
        if let Some(bytes) = self.data_page_size_limit {
            builder = builder.set_data_page_size_limit(bytes);
        }
        if let Some(values) = self.write_batch_size {
            builder = builder.set_write_batch_size(values);
        }
        builder.build()
    }

    /// The pool that encodes a data file's row groups: the shared one when
    /// set, else one of the write's own from `encode_parallelism`, or none.
    fn data_file_pool(&self) -> Option<Arc<EncodePool>> {
        self.encode_pool
            .clone()
            .or_else(|| EncodePool::new(self.encode_parallelism, self.max_row_group_bytes))
    }

    /// The properties shared by every data file write path for a file of
    /// `schema` (the field-id-tagged parquet schema): [`Self::base_writer_props`]
    /// with each configured column's settings on every leaf of that column.
    /// Without column settings, exactly the base properties.
    fn build_writer_props(&self, schema: &Schema) -> Result<DataFileProperties> {
        let base = self.base_writer_props();
        if self.column_options.is_empty() {
            return Ok(DataFileProperties {
                pool: self.data_file_pool(),
                encode_memory: self.encode_memory.clone(),
                ..base.into()
            });
        }
        let parquet_schema = parquet::arrow::ArrowSchemaConverter::new().convert(schema)?;
        let mut builder = base.into_builder();
        let mut dictionary_set = std::collections::HashSet::new();
        let mut bloom_filter_set = std::collections::HashSet::new();
        for leaf in parquet_schema.columns() {
            let path = leaf.path();
            let Some(options) = path
                .parts()
                .first()
                .and_then(|column| self.column_options.get(column))
            else {
                continue;
            };
            if let Some(bytes) = options.page_size_limit {
                builder = builder.set_column_data_page_size_limit(path.clone(), bytes);
            }
            if let Some(compression) = options.compression {
                // parquet-rs panics opening a column whose codec this build
                // cannot create; LZO is the one it never can.
                if compression == Compression::LZO {
                    return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                        "column {}: the LZO codec is not supported",
                        path.parts()[0]
                    )));
                }
                builder = builder.set_column_compression(path.clone(), compression);
            }
            if let Some(enabled) = options.dictionary_enabled {
                builder = builder.set_column_dictionary_enabled(path.clone(), enabled);
                dictionary_set.insert(path.parts()[0].clone());
            }
            if let Some(encoding) = options.encoding {
                check_column_encoding(&path.string(), encoding, leaf.physical_type())?;
                builder = builder.set_column_encoding(path.clone(), encoding);
            }
            if let Some(enabled) = options.bloom_filter {
                builder = builder.set_column_bloom_filter_enabled(path.clone(), enabled);
                if enabled {
                    // No distinct count: the writer sizes the filter for a full
                    // row group and folds it down to the values written.
                    builder = builder.set_column_bloom_filter_fpp(
                        path.clone(),
                        crate::write_encoding::BLOOM_FILTER_FPP,
                    );
                }
                bloom_filter_set.insert(path.parts()[0].clone());
            }
        }
        Ok(DataFileProperties {
            props: builder.build(),
            dictionary_set: Arc::new(dictionary_set),
            bloom_filter_set: Arc::new(bloom_filter_set),
            pool: self.data_file_pool(),
            encode_memory: self.encode_memory.clone(),
        })
    }

    /// Check the write against the changes committed since `snapshot_id`, the
    /// snapshot its rows were planned at, rather than since the head it begins
    /// at. SQL `INSERT` passes the snapshot its source and target were read at.
    pub(crate) fn with_planned_base_snapshot(mut self, snapshot_id: i64) -> Self {
        self.planned_base_snapshot = Some(snapshot_id);
        self
    }

    /// Refuse a write that creates `table_name` with, or adds to it, a
    /// top-level column whose name the catalog's DuckLake format reserves, as
    /// official refuses `CREATE TABLE`, `ADD COLUMN` and `RENAME COLUMN`: in
    /// 1.1 any name starting with `_ducklake_`, at any inlining limit; in 1.0
    /// an inlined system column name, while the table's scoped inlining limit
    /// is above `0`. It runs before the setup, which on some backends
    /// creates the table, and before anything is uploaded; the commit checks
    /// again under its lock.
    fn refuse_new_reserved_columns(
        &self,
        schema_name: &str,
        table_name: &str,
        columns: &[ColumnDef],
    ) -> Result<()> {
        let names = columns
            .iter()
            .map(|column| column.name().to_string())
            .collect::<Vec<_>>();
        // Most writes name no reserved column: one lookup decides them.
        if self.metadata.reserved_inlining_column(&names)?.is_none() {
            return Ok(());
        }
        let existing = self
            .metadata
            .get_table_column_nullability(schema_name, table_name)?
            .unwrap_or_default();
        let new_columns = names
            .into_iter()
            .filter(|name| {
                !existing
                    .iter()
                    .any(|(old, _)| old.eq_ignore_ascii_case(name))
            })
            .collect::<Vec<_>>();
        let Some(column) = self.metadata.reserved_inlining_column(&new_columns)? else {
            return Ok(());
        };
        let reserves_prefix = self.metadata.reserves_ducklake_prefix()?;
        if !reserves_prefix && self.table_data_inlining_row_limit(schema_name, table_name)? == 0 {
            return Ok(());
        }
        Err(crate::metadata_writer::reserved_column_error(
            &column,
            reserves_prefix,
        ))
    }

    /// [`MetadataWriter::begin_write_transaction`], based at the planned
    /// snapshot when one was set and is earlier.
    fn begin_write_transaction(
        &self,
        schema_name: &str,
        table_name: &str,
        columns: &[ColumnDef],
        mode: WriteMode,
    ) -> Result<WriteSetupResult> {
        self.refuse_new_reserved_columns(schema_name, table_name, columns)?;
        let mut setup = self.with_inlining_limit(|| {
            self.metadata
                .begin_write_transaction(schema_name, table_name, columns, mode)
        })?;
        if let Some(planned) = self.planned_base_snapshot {
            setup.base_snapshot_id = setup.base_snapshot_id.min(planned);
        }
        Ok(setup)
    }

    /// Begin a streaming write session.
    /// If mode is `WriteMode::Replace`, ends existing files.
    ///
    /// **Partition-aware**: when the target table is partitioned, the session splits
    /// each batch by the transformed partition key and keeps one open parquet per
    /// partition (up to
    /// [`max_open_partitions`](Self::with_max_open_partitions), finalizing the
    /// least-recently-opened file beyond that), rolling each over at
    /// [`target_file_size`](Self::with_target_file_size). Every file produced is
    /// committed in ONE snapshot by [`TableWriteSession::finish`], so a partitioned
    /// streaming write stays as atomic as an unpartitioned one.
    ///
    /// **Sort order is the caller's responsibility here** — rows are written in
    /// arrival order. Unlike [`Self::write_rows`], a streaming session cannot apply
    /// the table's sort order itself: the useful sort is a GLOBAL one (official
    /// DuckLake achieves it with a blocking `PhysicalOrder` above the insert plan),
    /// and doing that here would mean buffering the entire write — the very thing
    /// streaming exists to avoid, and unbounded across
    /// `max_open_partitions` open files. Sorting only *within* each file would buy
    /// nothing at the file level either, since a file's min/max is the min/max of its
    /// rows however they are ordered; only its row-group bounds would tighten.
    ///
    /// So to get the file-skipping benefit of a sort order from this path, feed
    /// batches already in sort order, or use [`Self::write_rows`] when the write fits
    /// in memory. Writing unsorted costs pruning quality only, never correctness.
    ///
    /// **Rolls by default.** A new data file is started once the current one exceeds
    /// [`target_file_size`](Self::with_target_file_size), and
    /// [`TableWriteSession::finish`] commits them all in one snapshot. Official
    /// DuckLake rotates an unpartitioned insert the same way (`result.rotate = true`
    /// in `ducklake_insert.cpp`), and a single unbounded file could never be
    /// reorganized afterwards — DuckLake compaction merges but never splits. A
    /// partitioned session rolls each partition's files too, which official does not.
    ///
    /// This is also the right default for a session finished with
    /// [`TableWriteSession::finish_with_deletes`]: that commit registers every
    /// appended file, however many the session rolled or partitioned into, in the
    /// same snapshot as the deletes.
    ///
    /// **Inlines small writes.** While the rows written number at most the
    /// table's `data_inlining_row_limit` (its stored table, schema or
    /// catalog-wide setting, else this writer's limit, else
    /// [`MetadataWriter::data_inlining_row_limit`], else
    /// [`DEFAULT_DATA_INLINING_ROW_LIMIT`]), the session holds them in memory
    /// instead of writing Parquet; the first batch past the limit writes them
    /// to the Parquet output, so the session never holds more than the limit's
    /// rows. A session that finishes still holding them commits them inlined in
    /// the catalog, as official DuckLake's insert stores a statement of at most
    /// the limit's rows: [`TableWriteSession::finish`] reports
    /// `files_written == 0`, and [`TableWriteSession::finish_with_deletes`]
    /// commits them with its deletes in one snapshot.
    /// [`TableWriteSession::is_inlining`] tells whether it still holds them.
    /// Rows of types or values the backend cannot inline go to Parquet.
    ///
    /// With the table's `sort_on_insert` on ([`Self::table_sort_on_insert`],
    /// read when the session begins), [`TableWriteSession::finish`] and
    /// [`TableWriteSession::finish_with_deletes`] inline the rows it holds in
    /// the table's `SET SORTED BY` order, as official's insert does. A sort
    /// key naming a column the rows lack fails the session's start, with the
    /// option on or while inlining is enabled, as it fails official's insert
    /// however many rows it holds. Rows
    /// written to Parquet stream in the order they arrive, where official's
    /// insert would sort them: a session cannot sort a write globally without
    /// holding all of it, so a caller wanting files in the sort order sorts
    /// its batches first (or uses [`Self::write_rows`]).
    pub fn begin_write(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
    ) -> Result<TableWriteSession> {
        let table_key = self.table_key(schema_name, table_name)?;
        let file_name = format!("{}.parquet", Uuid::new_v4());
        self.begin_write_internal(
            schema_name,
            table_name,
            arrow_schema,
            table_key,
            file_name.clone(),
            file_name,
            true,
            false,
            mode,
            StreamPartitionMode::Split,
            true,
            true,
        )
    }

    /// How an insert into `schema_name.table_name`, whose live `SET SORTED BY`
    /// order is `sort_spec`, lays its rows out. The table's `sort_on_insert`
    /// and whether it inlines are read only where they decide a sort.
    pub(crate) fn insert_layout(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        sort_spec: Option<crate::sort::SortSpec>,
    ) -> Result<InsertLayout> {
        let (sort_on_insert, inlining_enabled) = match &sort_spec {
            Some(_) => {
                let on = self.table_sort_on_insert(schema_name, table_name)?;
                let enabled =
                    !on && self.inlining_enabled(schema_name, table_name, arrow_schema)?;
                (on, enabled)
            },
            None => (false, false),
        };
        Ok(InsertLayout {
            sort_spec,
            sort_on_insert,
            inlining_enabled,
        })
    }

    /// `rows` (the table's columns `arrow_schema`, in order) as one staged
    /// write's data, without committing them, as official's insert stores
    /// rows (`DuckLakeCatalog::PlanInsert`): inlined when they number at most
    /// the scoped limit and the backend inlines them, else written to Parquet
    /// files the caller's commit registers, in the table's `SET SORTED BY`
    /// order where `layout` sorts them. `StagedTableData::None` when there are
    /// no rows.
    pub(crate) async fn stage_inserted_rows(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &SchemaRef,
        base_snapshot: i64,
        layout: &InsertLayout,
        rows: Vec<RecordBatch>,
    ) -> Result<StagedTableData> {
        // The shared validator names a NULL in a NOT NULL column before the
        // table's schema, which refuses it with an Arrow error, is applied.
        validate_not_null_batches(arrow_schema, &rows)?;
        let rows = rows
            .into_iter()
            .map(|batch| RecordBatch::try_new(Arc::clone(arrow_schema), batch.columns().to_vec()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let count: usize = rows.iter().map(RecordBatch::num_rows).sum();
        let inline = self.should_inline(schema_name, table_name, count, arrow_schema, &rows)?;
        // The sort keys' columns are validated whenever official's insert
        // plans the sort, inlined rows or not.
        if let Some(spec) = &layout.sort_spec
            && (layout.sort_on_insert || layout.inlining_enabled)
        {
            crate::sort::validate_sort_columns(spec, arrow_schema)?;
        }
        let sort = insert_sorts(layout.sort_on_insert, layout.inlining_enabled, inline);
        let rows = match layout.sort_spec.as_ref().filter(|_| sort) {
            Some(spec) => sort_insert_rows(rows, arrow_schema, spec)?,
            None => rows,
        };
        if inline {
            return Ok(StagedTableData::Inlined(rows));
        }
        let mut session = self
            .begin_write(schema_name, table_name, arrow_schema, WriteMode::Append)?
            .with_base_snapshot_id(base_snapshot);
        for batch in &rows {
            session.write_batch_async(batch).await?;
        }
        Ok(session
            .finish_staged()
            .await?
            .unwrap_or(StagedTableData::None))
    }

    /// Begin a streaming write session that writes ONE data file, however large the
    /// input.
    ///
    /// A single file is not reorganizable later — DuckLake compaction merges but never
    /// splits — so prefer [`Self::begin_write`] unless the caller genuinely needs one
    /// output object (for example to address the whole write by path).
    ///
    /// It inlines a small write as [`Self::begin_write`] does: a session that
    /// finishes holding at most the table's `data_inlining_row_limit` rows
    /// writes no file at all, and [`TableWriteSession::file_path`] then names no
    /// object.
    pub fn begin_write_single_file(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
    ) -> Result<TableWriteSession> {
        let table_key = self.table_key(schema_name, table_name)?;
        let file_name = format!("{}.parquet", Uuid::new_v4());
        self.begin_write_internal(
            schema_name,
            table_name,
            arrow_schema,
            table_key,
            file_name.clone(),
            file_name,
            true,
            false,
            mode,
            StreamPartitionMode::Split,
            false,
            true,
        )
    }

    /// Begin a streaming write session whose parquet output carries an extra
    /// embedded row-id column (field-id [`ROW_ID_PARQUET_FIELD_ID`]) appended
    /// after the table's data columns, so rewritten rows preserve their DuckLake
    /// row lineage across the file rewrite (the commit behind `UPDATE` /
    /// compaction).
    ///
    /// `arrow_schema` describes ONLY the table's data columns (no rowid), exactly
    /// as for [`begin_write`](Self::begin_write); the embedded column is added to
    /// the parquet schema here and is NOT registered as a catalog column. Batches
    /// passed to [`TableWriteSession::write_batch`] must therefore have the data
    /// columns in order followed by a trailing `Int64` rowid column holding each
    /// row's original rowid. A later read detects the embedded column by its
    /// field-id and serves those rowids inline instead of synthesizing
    /// `row_id_start + position`.
    ///
    /// On a partitioned table, rows route through the standard partition sink: each
    /// rewritten row's partition is re-derived from its OWN (possibly updated) key
    /// values, so a row whose partition-key value changed lands in its NEW partition
    /// rather than inheriting the source file's. The embedded rowid column travels
    /// with the row into whichever partition file it lands in, so lineage survives a
    /// rewrite that spreads rows over several files, and
    /// [`TableWriteSession::finish_with_deletes`] commits all of them in the one
    /// snapshot that carries the deletes.
    ///
    /// It never inlines: its rows carry row ids of their own, which only the
    /// staged commit of an `UPDATE` keeps for inlined rows.
    ///
    /// [`ROW_ID_PARQUET_FIELD_ID`]: crate::row_id::ROW_ID_PARQUET_FIELD_ID
    pub fn begin_write_with_embedded_rowid(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
    ) -> Result<TableWriteSession> {
        self.begin_embedded_rowid_write(schema_name, table_name, arrow_schema, mode, false)
    }

    /// [`Self::begin_write_with_embedded_rowid`] rolling over to a new file
    /// once one exceeds the target file size, as [`Self::begin_write`] does,
    /// for a caller that commits the files with [`TableWriteSession::finish_files`].
    #[cfg(feature = "restore")]
    pub(crate) fn begin_rolling_write_with_embedded_rowid(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
    ) -> Result<TableWriteSession> {
        self.begin_embedded_rowid_write(schema_name, table_name, arrow_schema, mode, true)
    }

    fn begin_embedded_rowid_write(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        roll: bool,
    ) -> Result<TableWriteSession> {
        let table_key = self.table_key(schema_name, table_name)?;
        let file_name = format!("{}.parquet", Uuid::new_v4());
        self.begin_write_internal(
            schema_name,
            table_name,
            arrow_schema,
            table_key,
            file_name.clone(),
            file_name,
            true,
            true,
            mode,
            StreamPartitionMode::Split,
            roll,
            false,
        )
    }

    /// Begin a streaming write session with a custom file path (registered as absolute).
    ///
    /// It never inlines: the caller chose the file the rows must land in.
    pub fn begin_write_to_path(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        file_dir: &str,
        file_name: String,
        mode: WriteMode,
    ) -> Result<TableWriteSession> {
        let full_path = join_paths(file_dir, &file_name)?;
        self.begin_write_internal(
            schema_name,
            table_name,
            arrow_schema,
            file_dir.to_string(),
            file_name,
            full_path,
            false,
            false,
            mode,
            StreamPartitionMode::Reject {
                entry_point: "begin_write_to_path",
            },
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_write_internal(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        file_dir: String,
        file_name: String,
        catalog_path: String,
        path_is_relative: bool,
        embed_rowid: bool,
        mode: WriteMode,
        partition_mode: StreamPartitionMode,
        roll: bool,
        inline: bool,
    ) -> Result<TableWriteSession> {
        self.refuse_encrypted_parquet("write a data file")?;
        let validation_schema =
            Arc::new(self.validation_schema(schema_name, table_name, arrow_schema)?);
        let columns = arrow_schema_to_column_defs(&validation_schema)?;
        let setup = self.begin_write_transaction(schema_name, table_name, &columns, mode)?;
        // A session buffers its first rows while they number at most the
        // table's limit, as official's insert does, and commits them inlined
        // when the write ends there.
        let inline_limit = if inline && self.metadata.supports_data_inlining(arrow_schema) {
            let limit = self.table_data_inlining_row_limit(schema_name, table_name)?;
            (limit > 0
                && self
                    .metadata
                    .table_types_support_inlining(schema_name, table_name)?)
            .then_some(limit)
        } else {
            None
        };
        let inline_sort = if inline {
            self.session_inline_sort(
                schema_name,
                table_name,
                setup.table_id,
                arrow_schema,
                inline_limit.is_some(),
            )?
        } else {
            None
        };
        // Data columns carry their catalog field-ids. When embedding row lineage,
        // append the reserved-field-id rowid column AFTER them; it is a parquet-only
        // column (not a catalog column), so it is absent from `columns`/`column_ids`
        // and the metadata commit never sees it.
        let schema_with_ids = {
            let mut schema = build_schema_with_field_ids(arrow_schema, &setup.field_ids)?;
            if embed_rowid {
                let mut fields: Vec<Field> =
                    schema.fields().iter().map(|f| f.as_ref().clone()).collect();
                fields.push(embedded_rowid_field());
                schema = Schema::new_with_metadata(fields, schema.metadata().clone());
            }
            Arc::new(schema)
        };

        let object_path_str = join_paths(&file_dir, &file_name)?;
        // Strip leading slash for object_store Path (it expects relative keys)
        let object_path = ObjectPath::from(object_path_str.trim_start_matches('/'));

        // Apply caller-configured row-group caps and page limits. The ArrowWriter
        // enforces both row-group caps natively (flushing the row group when
        // either is hit). The byte cap matters for wide schemas: a parquet
        // reader decodes a whole row group at once, so an uncapped large vector
        // column builds multi-GiB row groups that OOM readers.
        let props = self.build_writer_props(&schema_with_ids)?;
        // Stream the parquet to a local staging file rather than an in-memory
        // buffer: a multi-GB table would otherwise be held whole in RAM and,
        // worse, uploaded as a single PUT (object stores cap a single PUT at
        // 5 GiB). `finish()` streams this file out via a multipart upload.
        let temp = NamedTempFile::new()?;
        let staging = std::io::BufWriter::new(temp.reopen()?);
        let writer = DataFileWriter::try_new(
            staging,
            schema_with_ids.clone(),
            props,
            schema_with_ids.fields().len(),
        )?;

        // A partitioned target routes rows through a per-partition sink. The
        // single-file writer above is still created: with zero rows the sink
        // produces no file, and a Replace then needs that 0-row marker to retire the
        // prior generation.
        let table_key = self.table_key(schema_name, table_name)?;
        let partition_sink =
            match self.resolve_partition(setup.table_id, &setup.column_ids, arrow_schema)? {
                None => None,
                Some(spec) => match partition_mode {
                    StreamPartitionMode::Reject {
                        entry_point,
                    } => {
                        return Err(crate::error::DuckLakeError::Unsupported(format!(
                            "{entry_point} does not support a partitioned table: it writes to one \
                         caller-determined file, but the table's partition spec requires rows \
                         to be split across one file per partition"
                        )));
                    },
                    StreamPartitionMode::Split => Some(PartitionSink {
                        key_names: spec.key_names(),
                        spec,
                        table_key: table_key.clone(),
                        schema_with_ids: schema_with_ids.clone(),
                        props: self.build_writer_props(&schema_with_ids)?,
                        target_file_size: self.target_file_size,
                        max_open: self.max_open_partitions,
                        hive_file_pattern: self.hive_file_pattern,
                        open: Vec::new(),
                        uploads: StagedUploads::new(
                            Arc::clone(&self.object_store),
                            &setup.column_ids,
                            self.upload_concurrency,
                        ),
                        staged_values: Vec::new(),
                        failed: false,
                        encode_split: self
                            .encode_memory
                            .clone()
                            .map(crate::parallel_encode::BudgetSplit::new),
                    }),
                },
            };

        // A partitioned target already rolls inside its per-partition sink, so a
        // second roller would be redundant (and would double-write).
        let roller = if roll && partition_sink.is_none() {
            Some(RollingFileWriter::new(
                table_key.clone(),
                None,
                schema_with_ids.clone(),
                arrow_schema.fields().len(),
                self.build_writer_props(&schema_with_ids)?,
                self.target_file_size,
                // Keep `TableWriteSession::file_path` accurate for the first file.
                Some(catalog_path.clone()),
            ))
        } else {
            None
        };

        let rolled = StagedUploads::new(
            Arc::clone(&self.object_store),
            &setup.column_ids,
            self.upload_concurrency,
        );
        Ok(TableWriteSession {
            metadata: Arc::clone(&self.metadata),
            configured_inlining_limit: self.configured_inlining_limit(),
            inline_buffer: inline_limit.map(|limit| InlineBuffer {
                limit,
                rows: 0,
                batches: Vec::new(),
            }),
            inline_sort,
            object_store: Arc::clone(&self.object_store),
            object_path,
            table_key,
            schema_name: schema_name.to_string(),
            table_name: table_name.to_string(),
            snapshot_id: setup.snapshot_id,
            base_snapshot_id: setup.base_snapshot_id,
            expected_base_snapshot_id: None,
            table_id: setup.table_id,
            columns,
            column_ids: setup.column_ids,
            field_ids: setup.field_ids,
            schema_with_ids,
            validation_schema,
            writer: Some(writer),
            temp: Some(temp),
            catalog_path,
            path_is_relative,
            mode,
            row_count: 0,
            partition_sink,
            roller,
            rolled,
            token: NEXT_SESSION_TOKEN.fetch_add(1, Ordering::Relaxed),
            split: None,
            commit_metadata: SnapshotCommitMetadata::default(),
        })
    }

    /// Write batches to a table, replacing any existing data.
    ///
    /// Goes through [`Self::write_rows`], so a partitioned target is split into one
    /// file per partition and large inputs roll over by
    /// [`target_file_size`](Self::with_target_file_size).
    pub async fn write_table(
        &self,
        schema_name: &str,
        table_name: &str,
        batches: &[RecordBatch],
    ) -> Result<WriteResult> {
        self.write_all(schema_name, table_name, batches, WriteMode::Replace)
            .await
    }

    /// Write batches to a table, appending to existing data.
    ///
    /// Goes through [`Self::write_rows`], so a partitioned target is split into one
    /// file per partition and large inputs roll over by
    /// [`target_file_size`](Self::with_target_file_size).
    pub async fn append_table(
        &self,
        schema_name: &str,
        table_name: &str,
        batches: &[RecordBatch],
    ) -> Result<WriteResult> {
        self.write_all(schema_name, table_name, batches, WriteMode::Append)
            .await
    }

    /// Flush the catalog-inlined rows of one table to Parquet: the same flush as
    /// [`DuckLakeCatalog::flush_inlined_data`](crate::DuckLakeCatalog::flush_inlined_data)
    /// restricted to `schema_name.table_name`, writing through this writer's
    /// object store and reading through `provider`.
    ///
    /// The flush reads the inlined rows at `expected_base_snapshot_id` and commits
    /// against it: a concurrent drop, inlined delete or flush of the table since
    /// then aborts the commit with [`DuckLakeError::Conflict`](crate::DuckLakeError::Conflict)
    /// and removes the files this call wrote. The files take the table's own write
    /// settings (compression, row groups, `target_file_size`), as every flush does;
    /// this writer's own settings do not apply. Flushed rows are deleted from the
    /// inlined tables, and empty superseded inlined tables are dropped after the
    /// commit. An error from that drop is returned although the flush
    /// committed. Returns `None` when the table has nothing inlined, or has
    /// `auto_compact` set to `false`; a flush that only moved inlined deletions
    /// of Parquet rows into delete files reports no files or rows written.
    pub async fn flush_table_inlined_data(
        &self,
        provider: Arc<dyn crate::metadata_provider::MetadataProvider>,
        schema_name: &str,
        table_name: &str,
        expected_base_snapshot_id: i64,
    ) -> Result<Option<WriteResult>> {
        let catalog =
            crate::DuckLakeCatalog::with_writer(Arc::clone(&provider), Arc::clone(&self.metadata))?;
        let outcome = catalog
            .flush_inlined_data_with(
                crate::inlined_flush::FlushObjectStores::Fixed(Arc::clone(&self.object_store)),
                Some(schema_name),
                Some(table_name),
                Some(expected_base_snapshot_id),
            )
            .await?;
        let Some(snapshot_id) = outcome.snapshot_id else {
            return Ok(None);
        };
        if let Some(table) = outcome.tables.into_iter().next() {
            return Ok(Some(WriteResult {
                snapshot_id,
                table_id: table.table_id,
                schema_id: table.schema_id,
                files_written: table.files_written,
                records_written: table.flushed.rows_flushed,
            }));
        }
        // The commit moved only inlined deletions of Parquet rows into delete
        // files: no row was flushed.
        let schema = provider
            .get_schema_by_name(schema_name, snapshot_id)?
            .ok_or_else(|| crate::DuckLakeError::SchemaNotFound(schema_name.to_string()))?;
        let table = provider
            .get_table_by_name(schema.schema_id, table_name, snapshot_id)?
            .ok_or_else(|| {
                crate::DuckLakeError::TableNotFound(format!("{schema_name}.{table_name}"))
            })?;
        Ok(Some(WriteResult {
            snapshot_id,
            table_id: table.table_id,
            schema_id: schema.schema_id,
            files_written: 0,
            records_written: 0,
        }))
    }

    /// Materialize visible inlined rows as Parquet in one fenced snapshot.
    ///
    /// The caller reads `inlined_data` at `expected_base_snapshot_id`. The
    /// commit registers the resulting data files and ends those exact inlined
    /// row identities atomically. Empty input is a no-op.
    ///
    /// Unlike official DuckLake's flush, the rows get new row ids and the
    /// files begin at the flush snapshot, and the ended inlined rows stay in
    /// their tables; [`Self::flush_table_inlined_data`] flushes as official does.
    #[deprecated(note = "use DuckLakeCatalog::flush_inlined_data, which matches DuckLake's flush")]
    pub async fn flush_inlined_data(
        &self,
        schema_name: &str,
        table_name: &str,
        inlined_data: &[DuckLakeInlinedData],
        expected_base_snapshot_id: i64,
    ) -> Result<Option<WriteResult>> {
        if inlined_data.is_empty() {
            return Ok(None);
        }

        let mut batches = Vec::with_capacity(inlined_data.len());
        let mut rows = Vec::new();
        for inlined in inlined_data {
            if inlined.row_ids.len() != inlined.batch.num_rows()
                || inlined.begin_snapshots.len() != inlined.batch.num_rows()
            {
                return Err(crate::DuckLakeError::InvalidConfig(format!(
                    "inlined row identities for '{}' do not match its {} batch rows",
                    inlined.table_name,
                    inlined.batch.num_rows(),
                )));
            }
            batches.push(inlined.batch.clone());
            rows.extend(inlined.row_ids.iter().map(|row_id| InlinedRowRef {
                table_name: inlined.table_name.clone(),
                row_id: *row_id,
            }));
        }

        let schema = batches[0].schema();
        if batches
            .iter()
            .any(|batch| !batch.schema().contains(schema.as_ref()))
        {
            return Err(crate::DuckLakeError::InvalidConfig(
                "inlined flush batches do not share one compatible schema".to_string(),
            ));
        }

        let write_options = DuckLakeWriteOptions {
            data_inlining_row_limit: Some(0),
            target_file_size: Some(usize::MAX),
            ..DuckLakeWriteOptions::default()
        };
        // Ordered as official's flush orders them whatever `sort_on_insert`
        // says: by the table's current sort order, then row id and insert
        // snapshot. The rows go in by row id and snapshot; the writer's
        // stable sort by the sort order keeps that order among ties.
        let batches = by_row_id(schema.as_ref(), batches, inlined_data)?;
        let mut flush_writer = self.clone().with_options(&write_options);
        flush_writer.flushing_inlined = true;
        let transaction_options =
            TableWriteOptions::new().with_expected_base_snapshot_id(expected_base_snapshot_id);
        let mut transaction = flush_writer
            .transaction()
            .with_options(&transaction_options);
        transaction
            .stage_write_with_deletes(
                schema_name,
                table_name,
                schema.as_ref(),
                WriteMode::Append,
                &batches,
                &[],
                &rows,
            )
            .await?;
        transaction
            .writes
            .last_mut()
            .expect("flush stages one table")
            .write
            .inlined_flush = true;
        let mut results = transaction.commit().await?;
        if results.len() != 1 {
            return Err(crate::DuckLakeError::Internal(format!(
                "inlined flush committed {} table results, expected 1",
                results.len(),
            )));
        }
        Ok(results.pop())
    }

    /// Shared body of [`Self::write_table`] / [`Self::append_table`].
    ///
    /// A row-bearing input goes through the layout-aware [`Self::write_rows`]. An
    /// input of only empty batches keeps the single-file session path: `write_rows`
    /// produces no file at all, which for `Replace` would skip the truncation of the
    /// prior generation, whereas the session registers the 0-row file that carries it.
    async fn write_all(
        &self,
        schema_name: &str,
        table_name: &str,
        batches: &[RecordBatch],
        mode: WriteMode,
    ) -> Result<WriteResult> {
        if batches.is_empty() {
            return Err(crate::error::DuckLakeError::InvalidConfig(
                "No batches to write".to_string(),
            ));
        }

        let arrow_schema = batches[0].schema();
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        if total_rows > 0 {
            return self
                .write_rows(schema_name, table_name, &arrow_schema, mode, batches)
                .await;
        }

        let mut session = self.begin_write(schema_name, table_name, &arrow_schema, mode)?;
        for batch in batches {
            session.write_batch(batch)?;
        }
        session.finish().await
    }

    /// Refuse to write a Parquet file for `operation` into an encrypted catalog
    /// (see [`MetadataWriter::catalog_encrypted`]).
    pub(crate) fn refuse_encrypted_parquet(&self, operation: &str) -> Result<()> {
        if self.metadata.catalog_encrypted()? {
            return Err(crate::inlined_flush::encrypted_catalog_error(operation));
        }
        Ok(())
    }

    fn validation_schema(
        &self,
        schema_name: &str,
        table_name: &str,
        incoming_schema: &Schema,
    ) -> Result<Schema> {
        let existing = self
            .metadata
            .get_table_column_nullability(schema_name, table_name)?;
        let Some(columns) = existing else {
            return Ok(incoming_schema.clone());
        };
        let nullability: HashMap<String, bool> = columns
            .iter()
            .map(|(name, nullable)| (name.to_lowercase(), *nullable))
            .collect();
        let fields: Vec<Arc<Field>> = incoming_schema
            .fields()
            .iter()
            .map(|field| {
                nullability.get(&field.name().to_lowercase()).map_or_else(
                    || Arc::clone(field),
                    |nullable| Arc::new(field.as_ref().clone().with_nullable(*nullable)),
                )
            })
            .collect();
        Ok(Schema::new_with_metadata(
            fields,
            incoming_schema.metadata().clone(),
        ))
    }

    /// Remove the delete files of `deletes`, written under
    /// `schema_name.table_name` for a commit that failed with `error`, when it
    /// definitely registered nothing (see [`commit_definitely_rolled_back`]), and
    /// return `error`.
    pub(crate) async fn release_written_delete_files(
        &self,
        schema_name: &str,
        table_name: &str,
        error: crate::error::DuckLakeError,
        deletes: &[DeleteFileEntry],
    ) -> crate::error::DuckLakeError {
        let files = deletes
            .iter()
            .map(|entry| (entry.delete.path.as_str(), entry.delete.path_is_relative));
        self.release_files_if(
            schema_name,
            table_name,
            error,
            files,
            commit_definitely_rolled_back,
        )
        .await
    }

    /// Write a positional `(file_path, pos)` delete parquet, upload it, and
    /// return the [`DeleteFileInfo`] to register via
    /// [`MetadataWriter::set_delete_file`].
    ///
    /// `positions` is the CUMULATIVE set of still-deleted physical row positions
    /// for `data_file_path`: the engine keeps at most one live delete file per
    /// data file, so each write carries the full set (the prior file is retired
    /// on commit). The delete file lands beside the data files it masks — the
    /// same `cat_{id}/{schema}/{table}/` layout as [`Self::begin_write`] — and is
    /// registered relative to the table, so the reader resolves it exactly like a
    /// data file. Readers key deletes off `pos`; `file_path` is recorded for
    /// provenance.
    ///
    /// Sees only Parquet data and delete files, never inlined rows or inlined
    /// deletions. On a table with data inlining enabled, use
    /// [`DuckLakeTable::keyed_mutation`](crate::DuckLakeTable::keyed_mutation), a
    /// scan, or [`DuckLakeTable::locate_rowids`](crate::DuckLakeTable::locate_rowids)
    /// instead.
    pub async fn write_delete_file(
        &self,
        schema_name: &str,
        table_name: &str,
        data_file_path: &str,
        positions: &[i64],
    ) -> Result<DeleteFileInfo> {
        self.refuse_encrypted_parquet("write a delete file")?;
        let table_key = self.table_key(schema_name, table_name)?;
        self.write_delete_file_inner(&table_key, data_file_path, positions, None)
            .await
    }

    /// Write the delete file a statement rewrites: `source`'s existing
    /// positions with their snapshots and its new positions dated `date`.
    /// Returns the file with its `begin_snapshot` (the earliest deletion) and
    /// `partial_max` (the latest).
    pub(crate) async fn write_rewritten_delete_file(
        &self,
        schema_name: &str,
        table_name: &str,
        source: &RewrittenDeleteSource,
        date: i64,
    ) -> Result<(DeleteFileInfo, i64, i64)> {
        self.refuse_encrypted_parquet("write a delete file")?;
        let table_key = self.table_key(schema_name, table_name)?;
        self.write_rewritten_delete_file_at(&table_key, source, date, &mut Vec::new())
            .await
    }

    /// [`Self::write_rewritten_delete_file`] in the table directory
    /// `table_key` ([`Self::table_key`]), reading no catalog metadata: the
    /// caller checks [`Self::refuse_encrypted_parquet`]. The object's key is
    /// pushed to `written` before the upload starts.
    async fn write_rewritten_delete_file_at(
        &self,
        table_key: &str,
        source: &RewrittenDeleteSource,
        date: i64,
        written: &mut Vec<ObjectPath>,
    ) -> Result<(DeleteFileInfo, i64, i64)> {
        let mut deletions = source
            .existing
            .iter()
            .copied()
            .chain(source.positions.iter().map(|position| (*position, date)))
            .collect::<Vec<_>>();
        deletions.sort_unstable();
        let begin_snapshot = deletions.iter().map(|(_, s)| *s).min().unwrap_or(date);
        let partial_max = deletions.iter().map(|(_, s)| *s).max().unwrap_or(date);
        let delete = self
            .write_delete_file_with_snapshots_at(
                table_key,
                &source.data_file_path,
                &deletions,
                written,
            )
            .await?;
        Ok((delete, begin_snapshot, partial_max))
    }

    /// Write a delete file that records, beside each `(file_path, pos)`, the
    /// snapshot that deleted the row (`_ducklake_internal_snapshot_id`, the
    /// layout official DuckLake's flush writes). `deletions` pairs each position
    /// with its snapshot; readers apply a position only at snapshots at or after
    /// its own.
    ///
    /// The object's key is pushed to `written` before the upload starts, so a
    /// caller that abandons the write can remove it.
    pub(crate) async fn write_delete_file_with_snapshots(
        &self,
        schema_name: &str,
        table_name: &str,
        data_file_path: &str,
        deletions: &[(i64, i64)],
        written: &mut Vec<ObjectPath>,
    ) -> Result<DeleteFileInfo> {
        let table_key = self.delete_file_table_key(schema_name, table_name)?;
        self.write_delete_file_with_snapshots_at(&table_key, data_file_path, deletions, written)
            .await
    }

    /// The table directory [`Self::write_delete_file_with_snapshots_at`] takes.
    /// Refuses an encrypted catalog, as that write reads no catalog metadata.
    pub(crate) fn delete_file_table_key(
        &self,
        schema_name: &str,
        table_name: &str,
    ) -> Result<String> {
        self.refuse_encrypted_parquet("write a delete file")?;
        self.table_key(schema_name, table_name)
    }

    /// [`Self::write_delete_file_with_snapshots`] in the table directory
    /// `table_key` ([`Self::table_key`]), reading no catalog metadata.
    pub(crate) async fn write_delete_file_with_snapshots_at(
        &self,
        table_key: &str,
        data_file_path: &str,
        deletions: &[(i64, i64)],
        written: &mut Vec<ObjectPath>,
    ) -> Result<DeleteFileInfo> {
        let positions = deletions.iter().map(|(pos, _)| *pos).collect::<Vec<_>>();
        let snapshots = deletions
            .iter()
            .map(|(_, snapshot)| *snapshot)
            .collect::<Vec<_>>();
        self.write_delete_file_inner(
            table_key,
            data_file_path,
            &positions,
            Some((&snapshots, written)),
        )
        .await
    }

    async fn write_delete_file_inner(
        &self,
        table_key: &str,
        data_file_path: &str,
        positions: &[i64],
        snapshots: Option<(&[i64], &mut Vec<ObjectPath>)>,
    ) -> Result<DeleteFileInfo> {
        let file_name = format!("{}.parquet", Uuid::new_v4());
        let object_path_str = join_paths(table_key, &file_name)?;
        // Strip leading slash for object_store Path (it expects relative keys).
        let object_path = ObjectPath::from(object_path_str.trim_start_matches('/'));

        let mut fields: Vec<Field> = delete_file_schema()
            .fields()
            .iter()
            .map(|field| field.as_ref().clone())
            .collect();
        let snapshots = match snapshots {
            Some((snapshots, written)) => {
                fields.push(embedded_snapshot_id_field());
                written.push(object_path.clone());
                Some(snapshots)
            },
            None => None,
        };
        let schema = Arc::new(Schema::new(fields));

        // Stream to a local staging file, then multipart-upload it — the same
        // bounded-memory path `finish()` uses for data files.
        // Positions are distinct, so a dictionary of them only grows the file,
        // and a reader must fetch that dictionary whole to decode any page of
        // them, which defeats reading the few pages a lookup needs.
        let props = WriterProperties::builder()
            .set_writer_version(self.writer_version)
            .set_compression(self.compression)
            .set_column_dictionary_enabled(
                parquet::schema::types::ColumnPath::from(DELETE_POS_COL),
                false,
            )
            .build();
        let temp = NamedTempFile::new()?;
        let staging = std::io::BufWriter::new(temp.reopen()?);
        let writer = ArrowWriter::try_new(staging, Arc::clone(&schema), Some(props))?;
        let staged = write_delete_rows(
            writer,
            &schema,
            data_file_path,
            positions,
            snapshots,
            DELETE_FILE_PATH_ROWS,
        )?;
        let mut file = staged
            .into_inner()
            .map_err(|e| crate::error::DuckLakeError::Io(e.into_error()))?;
        let file_size = file.metadata()?.len() as i64;
        let footer_size = read_footer_size(&mut file)?;

        let local = tokio::fs::File::open(temp.path()).await?;
        let mut reader = tokio::io::BufReader::new(local);
        let mut upload = ObjectBufWriter::new(Arc::clone(&self.object_store), object_path);
        stream_to_upload(&mut reader, &mut upload).await?;

        // Registered relative to the table path (like data files); the reader
        // resolves it against the same table data dir.
        Ok(
            DeleteFileInfo::new(file_name, file_size, positions.len() as i64)
                .with_footer_size(footer_size),
        )
    }

    /// Write rows that carry their embedded row id and insert snapshot into one or
    /// more Parquet files under the table's directory (or its `partition_subpath`),
    /// rolling over to a new file whenever the current one reaches
    /// [`target_file_size`](Self::with_target_file_size) when `roll_over` is set,
    /// as official DuckLake's flush `COPY` rotates the files of an unpartitioned
    /// table; otherwise into one file. Performs no catalog work.
    ///
    /// Each batch holds `data_schema`'s columns, then an `Int64` row id and an
    /// `Int64` snapshot id, in the order the files should hold them; files hold a
    /// whole number of input batches, in input order. Returns one
    /// [`DataFileInfo`] per file, in write order. Every object key is pushed to
    /// `written` before its upload starts, so a caller that abandons the write can
    /// remove what it left.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn write_rolled_lineage_files(
        &self,
        schema_name: &str,
        table_name: &str,
        data_schema: &Schema,
        data_column_ids: &[i64],
        stats_column_ids: &[i64],
        batches: &[RecordBatch],
        partition_subpath: Option<&str>,
        roll_over: bool,
        written: &mut Vec<ObjectPath>,
    ) -> Result<Vec<DataFileInfo>> {
        self.refuse_encrypted_parquet("write a data file")?;
        let table_key = self.table_key(schema_name, table_name)?;
        let schema_with_ids = {
            let base = build_schema_with_field_ids(data_schema, data_column_ids)?;
            let mut fields: Vec<Field> = base.fields().iter().map(|f| f.as_ref().clone()).collect();
            fields.push(embedded_rowid_field());
            fields.push(embedded_snapshot_id_field());
            Arc::new(Schema::new_with_metadata(fields, base.metadata().clone()))
        };
        let props = self.build_writer_props(&schema_with_ids)?;
        let mut roller = RollingFileWriter::new(
            table_key,
            partition_subpath
                .filter(|prefix| !prefix.is_empty())
                .map(str::to_string),
            schema_with_ids,
            stats_column_ids.len(),
            props,
            if roll_over {
                self.target_file_size
            } else {
                usize::MAX
            },
            None,
        );
        let mut files = Vec::new();
        for batch in batches {
            for staged in roller.write(batch)? {
                written.push(staged.object_path.clone());
                files.push(upload_staged_file(staged, &self.object_store, stats_column_ids).await?);
            }
        }
        for staged in roller.finish()? {
            written.push(staged.object_path.clone());
            files.push(upload_staged_file(staged, &self.object_store, stats_column_ids).await?);
        }
        Ok(files)
    }

    /// Write ONE compacted parquet file to the table's data directory and return
    /// its [`DataFileInfo`], performing NO catalog work — the compaction commit
    /// ([`MetadataWriter::commit_compaction`]) registers the file and retires the
    /// sources atomically.
    ///
    /// The output embeds each row's original rowid (field-id
    /// [`ROW_ID_PARQUET_FIELD_ID`](crate::row_id::ROW_ID_PARQUET_FIELD_ID)) so
    /// row lineage survives the rewrite, exactly like the `UPDATE` writer; when
    /// `embed_snapshot_id` is set it ALSO embeds the per-row
    /// `_ducklake_internal_snapshot_id` column (field-id
    /// [`SNAPSHOT_ID_PARQUET_FIELD_ID`](crate::row_id::SNAPSHOT_ID_PARQUET_FIELD_ID))
    /// that marks a merged partial file.
    ///
    /// `data_schema` describes ONLY the table's data columns (catalog types, no
    /// rowid/snapshot); `data_column_ids` are their catalog `column_id`s (baked
    /// in as parquet field-ids so a read maps them back), including nested field
    /// ids. `stats_column_ids` contains only the top-level catalog ids used to
    /// label per-column statistics. Each batch in `batches` must have the data
    /// columns in order, then a trailing `Int64` rowid column, and — when
    /// `embed_snapshot_id` — a further trailing `Int64` snapshot-id column.
    /// Streams to a local staging file and multipart-uploads it, so peak memory
    /// stays bounded regardless of file size.
    #[allow(clippy::too_many_arguments)]
    pub async fn write_compacted_file(
        &self,
        schema_name: &str,
        table_name: &str,
        data_schema: &Schema,
        data_column_ids: &[i64],
        stats_column_ids: &[i64],
        batches: &[RecordBatch],
        embed_snapshot_id: bool,
        partition_subpath: Option<&str>,
    ) -> Result<DataFileInfo> {
        let stream_schema = batches.first().map_or_else(
            || {
                let mut fields: Vec<Field> = data_schema
                    .fields()
                    .iter()
                    .map(|field| field.as_ref().clone())
                    .collect();
                fields.push(embedded_rowid_field());
                if embed_snapshot_id {
                    fields.push(embedded_snapshot_id_field());
                }
                Arc::new(Schema::new(fields))
            },
            RecordBatch::schema,
        );
        let batches = batches.to_vec();
        let stream =
            futures::stream::iter(batches.into_iter().map(Ok::<RecordBatch, DataFusionError>));
        let stream = Box::pin(RecordBatchStreamAdapter::new(stream_schema, stream));
        self.write_compacted_file_stream(
            schema_name,
            table_name,
            data_schema,
            data_column_ids,
            stats_column_ids,
            stream,
            embed_snapshot_id,
            partition_subpath,
        )
        .await
    }

    /// Write one compacted parquet file from a record-batch stream.
    ///
    /// This lets compaction feed a spilling DataFusion sort directly into
    /// Parquet without retaining the sorted output in memory.
    #[allow(clippy::too_many_arguments)]
    pub async fn write_compacted_file_stream(
        &self,
        schema_name: &str,
        table_name: &str,
        data_schema: &Schema,
        data_column_ids: &[i64],
        stats_column_ids: &[i64],
        mut batches: SendableRecordBatchStream,
        embed_snapshot_id: bool,
        partition_subpath: Option<&str>,
    ) -> Result<DataFileInfo> {
        self.refuse_encrypted_parquet("write a compacted data file")?;
        let table_key = self.table_key(schema_name, table_name)?;
        // A compacted file of a partitioned table lands in its partition's Hive
        // directory, like every other write of that partition; the returned
        // `DataFileInfo.path` is relative to the table dir either way.
        let file_name = match partition_subpath {
            Some(prefix) if !prefix.is_empty() => {
                format!("{prefix}/{}.parquet", Uuid::new_v4())
            },
            _ => format!("{}.parquet", Uuid::new_v4()),
        };
        let object_path_str = join_paths(&table_key, &file_name)?;
        let object_path = ObjectPath::from(object_path_str.trim_start_matches('/'));

        // Data columns carry their catalog field-ids; append the reserved-field-id
        // embedded rowid column and, for a merged partial file, the snapshot-id
        // column. Neither embedded column is a catalog column.
        let schema_with_ids = {
            let base = build_schema_with_field_ids(data_schema, data_column_ids)?;
            let mut fields: Vec<Field> = base.fields().iter().map(|f| f.as_ref().clone()).collect();
            fields.push(embedded_rowid_field());
            if embed_snapshot_id {
                fields.push(embedded_snapshot_id_field());
            }
            Arc::new(Schema::new_with_metadata(fields, base.metadata().clone()))
        };

        let props = self.build_writer_props(&schema_with_ids)?;

        let temp = NamedTempFile::new()?;
        let staging = std::io::BufWriter::new(temp.reopen()?);
        // The writer notes NaN presence and string bounds of the catalog
        // columns as the batches stream to disk: the footer records neither
        // as official does.
        let mut writer = DataFileWriter::try_new(
            staging,
            schema_with_ids.clone(),
            props,
            stats_column_ids.len(),
        )?;
        let mut row_count: i64 = 0;
        while let Some(batch) = batches.next().await {
            let batch = batch?;
            if batch.num_columns() != schema_with_ids.fields().len() {
                return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                    "write_compacted_file: batch has {} columns, expected {}",
                    batch.num_columns(),
                    schema_with_ids.fields().len()
                )));
            }
            let batch_with_ids = apply_field_ids(&batch, schema_with_ids.clone())?;
            writer.write(&batch_with_ids)?;
            row_count += batch.num_rows() as i64;
        }
        let (staged, leaf_stats) = writer.into_inner()?;
        let mut file = staged
            .into_inner()
            .map_err(|e| crate::error::DuckLakeError::Io(e.into_error()))?;
        let file_size = file.metadata()?.len() as i64;
        let footer_size = read_footer_size(&mut file)?;

        let local = tokio::fs::File::open(temp.path()).await?;
        let mut reader = tokio::io::BufReader::new(local);
        let mut upload = ObjectBufWriter::new(Arc::clone(&self.object_store), object_path);
        stream_to_upload(&mut reader, &mut upload).await?;

        // Collect stats for catalog columns only. NaN presence and string
        // bounds were tracked while consuming the stream: the footer records
        // neither as official does.
        let column_stats = crate::stats_collect::collect_own_written_column_stats(
            temp.path(),
            stats_column_ids,
            row_count,
            &leaf_stats,
        );

        Ok(DataFileInfo::new(file_name, file_size, row_count)
            .with_footer_size(footer_size)
            .with_column_stats(column_stats))
    }

    /// Write a partitioned dataset: each group is written to its own parquet file
    /// (Hive-style `col=value/…` subpath under the table dir), then ALL files are
    /// registered in ONE snapshot via
    /// [`MetadataWriter::register_data_files`].
    ///
    /// `arrow_schema` is the table's data columns (no rowid). `partition_id` is the
    /// active spec generation; `key_names` are the partition-key column names in key
    /// order (used only to build the readable Hive path — the catalog is
    /// authoritative). Each group is `(values, batches)` where `values[i]` is the
    /// DuckDB-canonical partition value (or `None` for NULL) for key `i`, shared by
    /// every row in `batches`. Groups must be non-empty.
    #[allow(clippy::too_many_arguments)]
    pub async fn write_partitioned(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        partition_id: i64,
        key_names: &[String],
        groups: Vec<PartitionGroup>,
    ) -> Result<WriteResult> {
        self.write_partitioned_with_commit_metadata(
            schema_name,
            table_name,
            arrow_schema,
            mode,
            partition_id,
            key_names,
            groups,
            &SnapshotCommitMetadata::default(),
        )
        .await
    }

    /// Writes a partitioned dataset with metadata attached to its snapshot.
    ///
    /// Returns an error when the configured metadata writer does not support
    /// non-empty commit metadata.
    #[allow(clippy::too_many_arguments)]
    pub async fn write_partitioned_with_commit_metadata(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        partition_id: i64,
        key_names: &[String],
        groups: Vec<PartitionGroup>,
        commit_metadata: &SnapshotCommitMetadata,
    ) -> Result<WriteResult> {
        let options = TableWriteOptions::new().with_commit_metadata(commit_metadata.clone());
        self.write_partitioned_with_options(
            schema_name,
            table_name,
            arrow_schema,
            mode,
            partition_id,
            key_names,
            groups,
            &options,
        )
        .await
    }

    /// Writes a partitioned dataset with snapshot metadata and an optional
    /// replacement precondition.
    #[allow(clippy::too_many_arguments)]
    pub async fn write_partitioned_with_options(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        partition_id: i64,
        key_names: &[String],
        groups: Vec<PartitionGroup>,
        options: &TableWriteOptions,
    ) -> Result<WriteResult> {
        self.write_partition_groups_inlined_in(
            schema_name,
            table_name,
            arrow_schema,
            mode,
            partition_id,
            key_names,
            groups,
            options,
            None,
            InsertSortPlan::default(),
        )
        .await
    }

    /// [`Self::write_partitioned_with_options`], inlining `in_order` (the
    /// rows of `groups` in the order they were written) when the write is
    /// small enough to inline: official inlines a partitioned table's rows in
    /// their insert order, which their row ids follow.
    ///
    /// `in_order` comes from the SQL `INSERT` plan, and `plan` says what it
    /// decided about their order ([`InsertSortPlan`]). Rows the plan did not
    /// sort are sorted here as official's insert sorts them ([`insert_sorts`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn write_partition_groups_inlined_in(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        partition_id: i64,
        key_names: &[String],
        groups: Vec<PartitionGroup>,
        options: &TableWriteOptions,
        in_order: Option<Vec<RecordBatch>>,
        plan: InsertSortPlan,
    ) -> Result<WriteResult> {
        if groups.is_empty() {
            return Err(crate::error::DuckLakeError::InvalidConfig(
                "write_partitioned: no partition groups".to_string(),
            ));
        }
        let validation_schema = self.validation_schema(schema_name, table_name, arrow_schema)?;
        for (_, batches) in &groups {
            validate_not_null_batches(&validation_schema, batches)?;
        }
        let columns = arrow_schema_to_column_defs(&validation_schema)?;
        let records_written: usize = groups
            .iter()
            .flat_map(|(_, batches)| batches)
            .map(RecordBatch::num_rows)
            .sum();
        // Refused before the setup, which on some backends creates the table.
        let all_batches: Vec<RecordBatch> = groups
            .iter()
            .flat_map(|(_, batches)| batches.iter().cloned())
            .collect();
        let decision = self.inline_decision(
            schema_name,
            table_name,
            records_written,
            arrow_schema,
            &all_batches,
        )?;
        let inline = decision.inline;
        if !inline {
            self.refuse_encrypted_parquet("write a data file")?;
        }
        let setup = self.begin_write_transaction(schema_name, table_name, &columns, mode)?;

        // Validate the caller's assignment against the live spec BEFORE writing
        // anything (inline or Parquet), so a bad one costs no uploads. A wrong
        // arity or an unparseable value would otherwise be persisted and then
        // used as an exact pruning bound, silently dropping rows from later
        // reads. (Whether each group's rows really carry its values is the
        // caller's assertion — as in official DuckLake's add_data_files, that
        // cannot be checked without reading data.)
        if let Some(spec) =
            self.resolve_partition(setup.table_id, &setup.column_ids, arrow_schema)?
        {
            if spec.partition_id != partition_id {
                return Err(crate::error::DuckLakeError::Conflict(format!(
                    "write_partitioned targets partition spec {partition_id} but the table's live \
                     generation is {}; re-resolve the spec and retry",
                    spec.partition_id
                )));
            }
            for (values, _) in &groups {
                spec.validate_values(arrow_schema, values)?;
            }
        } else {
            return Err(crate::DuckLakeError::Conflict(
                "partition spec changed before write; retry the write".to_string(),
            ));
        }

        // In the table's sort order, as official's insert lays them out
        // ([`insert_sorts`]): the inlined rows as one, each partition's on its
        // own, as a global sort split by partition orders them.
        let sort_spec = self.insert_sort_spec(
            schema_name,
            table_name,
            setup.table_id,
            arrow_schema,
            decision,
            plan,
        )?;
        let batches = in_order.unwrap_or(all_batches);
        if inline {
            let batches = match &sort_spec {
                Some(spec) => sort_insert_rows(batches, arrow_schema, spec)?,
                None => batches,
            };
            let batches = crate::metadata_writer::materialize_null_columns(&batches, &columns)?;
            let committed = self.with_inlining_limit(|| {
                self.metadata.register_inlined_data(
                    setup.table_id,
                    schema_name,
                    table_name,
                    setup.snapshot_id,
                    &batches,
                    mode,
                    setup.base_snapshot_id,
                    &columns,
                    &setup.field_ids,
                    &options.commit_metadata,
                    options.expected_base_snapshot_id,
                )
            })?;
            return Ok(WriteResult {
                snapshot_id: committed.snapshot_id,
                table_id: committed.table_id,
                schema_id: committed.schema_id,
                files_written: 0,
                records_written: records_written as i64,
            });
        }
        let schema_with_ids =
            Arc::new(build_schema_with_field_ids(arrow_schema, &setup.field_ids)?);

        let table_key = self.table_key(schema_name, table_name)?;

        let groups = match &sort_spec {
            Some(spec) => groups
                .into_iter()
                .map(|(values, rows)| Ok((values, sort_insert_rows(rows, arrow_schema, spec)?)))
                .collect::<Result<Vec<_>>>()?,
            None => groups,
        };
        let file_infos = self
            .write_partition_groups(
                &table_key,
                schema_with_ids,
                &setup.column_ids,
                partition_id,
                key_names,
                &groups,
            )
            .await?;
        let records_written: i64 = file_infos.iter().map(|f| f.record_count).sum();

        if file_infos.is_empty() {
            return Err(crate::error::DuckLakeError::InvalidConfig(
                "write_partitioned: partition groups produced no rows".to_string(),
            ));
        }

        let committed = match self.with_inlining_limit(|| {
            self.metadata.register_data_files_with_commit_metadata(
                setup.table_id,
                schema_name,
                table_name,
                setup.snapshot_id,
                &file_infos,
                mode,
                options
                    .expected_base_snapshot_id
                    .unwrap_or(setup.base_snapshot_id),
                &columns,
                &setup.field_ids,
                &options.commit_metadata,
                options.expected_base_snapshot_id,
            )
        }) {
            Ok(committed) => committed,
            Err(e) => {
                return Err(self
                    .release_written_files(schema_name, table_name, e, &file_infos)
                    .await);
            },
        };

        Ok(WriteResult {
            snapshot_id: committed.snapshot_id,
            table_id: committed.table_id,
            schema_id: committed.schema_id,
            files_written: file_infos.len(),
            records_written,
        })
    }

    /// Write `batches` to a table as ONE OR MORE data files (rolling over by
    /// [`target_file_size`](Self::with_target_file_size)) and commit them in one
    /// snapshot via [`MetadataWriter::register_data_files`].
    ///
    /// **Layout-aware**: the table's live partition AND sort specs are resolved here,
    /// so a partitioned target splits `batches` into one Hive directory per partition
    /// with each file's `partition_id` + values stamped, and a sorted target has its
    /// rows globally sorted before rolling — exactly as SQL `INSERT` does. This is
    /// what keeps a direct caller (no SQL, no
    /// [`crate::metadata_provider::MetadataProvider`]) from writing files the
    /// partition fence would reject, or files whose ranges overlap when the table
    /// declares a sort order.
    ///
    /// The sort is global across `batches`, mirroring official DuckLake's blocking
    /// `PhysicalOrder` in the insert plan, so successive rolled files cover
    /// contiguous, non-overlapping ranges. It therefore holds the whole write in
    /// memory; the streaming [`Self::begin_write`] path cannot do this and leaves the
    /// order of its Parquet rows to the caller. Rows are sorted as official's
    /// insert sorts them: all of them with `sort_on_insert` on, and with it off
    /// only rows written to Parquet while inlining is enabled.
    ///
    /// The spec is read after the write transaction opens, which is the only view a
    /// caller without a `MetadataProvider` has. A spec change racing the commit is
    /// still caught by the fence.
    ///
    /// Callers that DID make a layout decision earlier (the SQL `INSERT` path, which
    /// resolves the spec at plan time and pre-splits) must use
    /// `write_rows_unpartitioned_as_planned` instead, so a spec that went
    /// live in between surfaces as a conflict rather than being silently applied to a
    /// write planned without it.
    ///
    /// `batches` must hold at least one row (the caller keeps the single-file session
    /// path for empty Replace truncation). `arrow_schema` is the table's data columns
    /// (no rowid).
    pub async fn write_rows(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        batches: &[RecordBatch],
    ) -> Result<WriteResult> {
        self.write_rows_inner(
            schema_name,
            table_name,
            arrow_schema,
            mode,
            batches,
            true,
            InsertSortPlan::default(),
        )
        .await
    }

    /// Write `batches` as UNPARTITIONED because the caller already established that
    /// the target has no partition spec.
    ///
    /// Used by the SQL `INSERT` path, which resolves the spec at plan time. If a
    /// `SET PARTITIONED BY` went live between planning and this commit, the partition
    /// fence rejects with a conflict and the caller retries against the new spec —
    /// deliberately, rather than re-laying-out the rows under a spec the plan never
    /// saw. `plan` says what the plan decided about the rows' order
    /// ([`InsertSortPlan`]); rows it did not sort are sorted here as official's
    /// insert sorts them.
    pub(crate) async fn write_rows_unpartitioned_as_planned(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        batches: &[RecordBatch],
        plan: InsertSortPlan,
    ) -> Result<WriteResult> {
        self.write_rows_inner(
            schema_name,
            table_name,
            arrow_schema,
            mode,
            batches,
            false,
            plan,
        )
        .await
    }

    /// Shared body of [`Self::write_rows`] and
    /// `write_rows_unpartitioned_as_planned`. `resolve_layout` selects
    /// whether the table's live partition spec drives the layout, or the caller's
    /// earlier "unpartitioned" determination stands (and the fence adjudicates).
    /// `plan` is the SQL `INSERT` plan's sort decision ([`InsertSortPlan`]).
    #[allow(clippy::too_many_arguments)]
    async fn write_rows_inner(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        batches: &[RecordBatch],
        resolve_layout: bool,
        plan: InsertSortPlan,
    ) -> Result<WriteResult> {
        let validation_schema = self.validation_schema(schema_name, table_name, arrow_schema)?;
        validate_not_null_batches(&validation_schema, batches)?;
        let columns = arrow_schema_to_column_defs(&validation_schema)?;
        let records_written: usize = batches.iter().map(RecordBatch::num_rows).sum();
        // Refused before the setup, which on some backends creates the table.
        let decision = self.inline_decision(
            schema_name,
            table_name,
            records_written,
            arrow_schema,
            batches,
        )?;
        let inline = decision.inline;
        if !inline {
            self.refuse_encrypted_parquet("write a data file")?;
        }
        let setup = self.begin_write_transaction(schema_name, table_name, &columns, mode)?;

        if !resolve_layout && self.metadata.live_partition_spec(setup.table_id)?.is_some() {
            return Err(crate::DuckLakeError::Conflict(
                "table gained a partition spec before write; retry the write".to_string(),
            ));
        }
        // Lay the rows out in the table's sort order before inlining, splitting
        // or rolling them, as official's insert plan does ([`insert_sorts`]).
        // This is a GLOBAL sort over the whole write, matching official's
        // blocking PhysicalOrder: that is what makes successive rolled files
        // cover contiguous, non-overlapping ranges, so a reader can skip whole
        // files. Splitting by partition afterwards preserves relative order
        // within each partition, so every file it produces stays sorted.
        let sort_spec = self.insert_sort_spec(
            schema_name,
            table_name,
            setup.table_id,
            arrow_schema,
            decision,
            plan,
        )?;
        let sorted_owned = match &sort_spec {
            Some(spec) => sort_insert_rows(batches.to_vec(), arrow_schema, spec)?,
            None => Vec::new(),
        };
        let batches: &[RecordBatch] = if sort_spec.is_some() {
            &sorted_owned
        } else {
            batches
        };
        if inline {
            let batches = crate::metadata_writer::materialize_null_columns(batches, &columns)?;
            let committed = self.with_inlining_limit(|| {
                self.metadata.register_inlined_data(
                    setup.table_id,
                    schema_name,
                    table_name,
                    setup.snapshot_id,
                    &batches,
                    mode,
                    setup.base_snapshot_id,
                    &columns,
                    &setup.field_ids,
                    &SnapshotCommitMetadata::new(),
                    None,
                )
            })?;
            return Ok(WriteResult {
                snapshot_id: committed.snapshot_id,
                table_id: committed.table_id,
                schema_id: committed.schema_id,
                files_written: 0,
                records_written: records_written as i64,
            });
        }
        let schema_with_ids =
            Arc::new(build_schema_with_field_ids(arrow_schema, &setup.field_ids)?);

        let table_key = self.table_key(schema_name, table_name)?;

        let partition = if resolve_layout {
            self.resolve_partition(setup.table_id, &setup.column_ids, arrow_schema)?
        } else {
            None
        };

        let file_infos = match partition.as_ref() {
            Some(spec) => {
                let output_schema: SchemaRef = Arc::new(arrow_schema.clone());
                let groups =
                    crate::partition::split_batches_by_partition(&output_schema, batches, spec)?;
                self.write_partition_groups(
                    &table_key,
                    schema_with_ids,
                    &setup.column_ids,
                    spec.partition_id,
                    &spec.key_names(),
                    &groups,
                )
                .await?
            },
            None => {
                self.write_rolled_files(
                    &table_key,
                    None,
                    schema_with_ids,
                    &setup.column_ids,
                    batches,
                )
                .await?
            },
        };
        if file_infos.is_empty() {
            return Err(crate::error::DuckLakeError::InvalidConfig(
                "write_rows: input produced no rows".to_string(),
            ));
        }
        let records_written: i64 = file_infos.iter().map(|f| f.record_count).sum();

        let committed = match self.with_inlining_limit(|| {
            self.metadata.register_data_files(
                setup.table_id,
                schema_name,
                table_name,
                setup.snapshot_id,
                &file_infos,
                mode,
                setup.base_snapshot_id,
                &columns,
                &setup.field_ids,
            )
        }) {
            Ok(committed) => committed,
            Err(e) => {
                return Err(self
                    .release_written_files(schema_name, table_name, e, &file_infos)
                    .await);
            },
        };

        Ok(WriteResult {
            snapshot_id: committed.snapshot_id,
            table_id: committed.table_id,
            schema_id: committed.schema_id,
            files_written: file_infos.len(),
            records_written,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn prepare_rows_inner(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        batches: &[RecordBatch],
        resolve_layout: bool,
        columns: Option<&[ColumnDef]>,
    ) -> Result<PreparedTableWrite> {
        let validation_schema = self.validation_schema(schema_name, table_name, arrow_schema)?;
        validate_not_null_batches(&validation_schema, batches)?;
        let columns = match columns {
            Some(columns) => columns.to_vec(),
            None => arrow_schema_to_column_defs(&validation_schema)?,
        };
        let records_written: usize = batches.iter().map(RecordBatch::num_rows).sum();
        // Refused before the setup, which on some backends creates the table.
        let decision = self.inline_decision(
            schema_name,
            table_name,
            records_written,
            arrow_schema,
            batches,
        )?;
        let inline = decision.inline;
        if records_written > 0 && !inline {
            self.refuse_encrypted_parquet("write a data file")?;
        }
        let setup = self.begin_write_transaction(schema_name, table_name, &columns, mode)?;

        if records_written == 0 {
            return Err(crate::error::DuckLakeError::InvalidConfig(
                "multi-table row stage requires at least one row".to_string(),
            ));
        }

        if !resolve_layout && self.metadata.live_partition_spec(setup.table_id)?.is_some() {
            return Err(crate::DuckLakeError::Conflict(
                "table gained a partition spec before write; retry the write".to_string(),
            ));
        }
        // In the table's sort order, as official's insert lays them out
        // ([`insert_sorts`]).
        let sort_spec = self.insert_sort_spec(
            schema_name,
            table_name,
            setup.table_id,
            arrow_schema,
            decision,
            InsertSortPlan::default(),
        )?;
        let sorted_owned = match &sort_spec {
            Some(spec) => sort_insert_rows(batches.to_vec(), arrow_schema, spec)?,
            None => Vec::new(),
        };
        let batches: &[RecordBatch] = if sort_spec.is_some() {
            &sorted_owned
        } else {
            batches
        };
        if inline {
            return Ok(PreparedTableWrite {
                write: StagedTableWrite {
                    table_id: setup.table_id,
                    schema_name: schema_name.to_string(),
                    table_name: table_name.to_string(),
                    base_snapshot_id: setup.base_snapshot_id,
                    mode,
                    columns,
                    column_ids: setup.field_ids,
                    data: StagedTableData::Inlined(batches.to_vec()),
                    snapshot_id_columns: Vec::new(),
                    positional_deletes: Vec::new(),
                    inlined_deletes: Vec::new(),
                    inlined_row_ids: None,
                    inserted_files: Vec::new(),
                    inlined_file_deletes: Vec::new(),
                    rewritten_deletes: Vec::new(),
                    dropped_files: Vec::new(),
                    inlined_flush: false,
                    exclusive: false,
                },
                object_paths: Vec::new(),
                files_written: 0,
                records_written: records_written as i64,
                rewrite_sources: Vec::new(),
            });
        }

        let schema_with_ids =
            Arc::new(build_schema_with_field_ids(arrow_schema, &setup.field_ids)?);
        let table_key = self.table_key(schema_name, table_name)?;
        let partition = if resolve_layout {
            self.resolve_partition(setup.table_id, &setup.column_ids, arrow_schema)?
        } else {
            None
        };
        let file_infos = match partition.as_ref() {
            Some(spec) => {
                let output_schema = Arc::new(arrow_schema.clone());
                let groups =
                    crate::partition::split_batches_by_partition(&output_schema, batches, spec)?;
                self.write_partition_groups(
                    &table_key,
                    schema_with_ids,
                    &setup.column_ids,
                    spec.partition_id,
                    &spec.key_names(),
                    &groups,
                )
                .await?
            },
            None => {
                self.write_rolled_files(
                    &table_key,
                    None,
                    schema_with_ids,
                    &setup.column_ids,
                    batches,
                )
                .await?
            },
        };
        let object_paths = file_infos
            .iter()
            .map(|file| {
                self.staged_object_path(schema_name, table_name, &file.path, file.path_is_relative)
            })
            .collect::<Result<Vec<_>>>()?;
        let records_written = file_infos.iter().map(|file| file.record_count).sum();
        let files_written = file_infos.len();

        Ok(PreparedTableWrite {
            write: StagedTableWrite {
                table_id: setup.table_id,
                schema_name: schema_name.to_string(),
                table_name: table_name.to_string(),
                base_snapshot_id: setup.base_snapshot_id,
                mode,
                columns,
                column_ids: setup.field_ids,
                data: StagedTableData::Files(file_infos),
                snapshot_id_columns: Vec::new(),
                positional_deletes: Vec::new(),
                inlined_deletes: Vec::new(),
                inlined_row_ids: None,
                inserted_files: Vec::new(),
                inlined_file_deletes: Vec::new(),
                rewritten_deletes: Vec::new(),
                dropped_files: Vec::new(),
                inlined_flush: false,
                exclusive: false,
            },
            object_paths,
            files_written,
            records_written,
            rewrite_sources: Vec::new(),
        })
    }

    /// Remove `file_infos`, written under `schema_name.table_name` for a commit
    /// that failed with `error`, when it definitely registered nothing (see
    /// [`commit_definitely_rolled_back`]), and return `error`.
    async fn release_written_files(
        &self,
        schema_name: &str,
        table_name: &str,
        error: crate::error::DuckLakeError,
        file_infos: &[DataFileInfo],
    ) -> crate::error::DuckLakeError {
        let files = file_infos
            .iter()
            .map(|file| (file.path.as_str(), file.path_is_relative));
        self.release_files_if(
            schema_name,
            table_name,
            error,
            files,
            commit_definitely_rolled_back,
        )
        .await
    }

    /// Remove `files`, written under `schema_name.table_name` for a commit that
    /// failed with `error`, when a commit guard refused it, and return `error`.
    /// For the commits outside the [`MetadataWriter`] contract (see
    /// [`commit_refused`]); `files` are catalog paths with their
    /// `path_is_relative` flag.
    pub(crate) async fn release_refused_files<'a>(
        &self,
        schema_name: &str,
        table_name: &str,
        error: crate::error::DuckLakeError,
        files: impl IntoIterator<Item = (&'a str, bool)>,
    ) -> crate::error::DuckLakeError {
        self.release_files_if(schema_name, table_name, error, files, commit_refused)
            .await
    }

    async fn release_files_if<'a>(
        &self,
        schema_name: &str,
        table_name: &str,
        error: crate::error::DuckLakeError,
        files: impl IntoIterator<Item = (&'a str, bool)>,
        rolled_back: fn(&crate::error::DuckLakeError) -> bool,
    ) -> crate::error::DuckLakeError {
        if !rolled_back(&error) {
            return error;
        }
        let objects = files
            .into_iter()
            .map(|(path, is_relative)| {
                self.staged_object_path(schema_name, table_name, path, is_relative)
            })
            .collect::<Result<Vec<_>>>();
        match objects {
            Ok(objects) => {
                for failure in remove_objects(&self.object_store, objects).await {
                    tracing::warn!(error = %failure, "failed to remove a file of a rejected commit");
                }
            },
            Err(path_error) => {
                tracing::warn!(error = %path_error, "failed to resolve a file of a rejected commit");
            },
        }
        error
    }

    /// Remove, best effort, objects this writer uploaded for `schema_name.
    /// table_name` that no transaction took over: `(path, path_is_relative)`
    /// as the catalog would record them.
    pub(crate) async fn remove_unstaged(
        &self,
        schema_name: &str,
        table_name: &str,
        files: Vec<(String, bool)>,
    ) {
        let paths = files
            .iter()
            .filter_map(|(path, relative)| {
                self.staged_object_path(schema_name, table_name, path, *relative)
                    .ok()
            })
            .collect();
        for failure in remove_objects(&self.object_store, paths).await {
            tracing::warn!(error = %failure, "failed to remove an unstaged file");
        }
    }

    pub(crate) fn staged_object_path(
        &self,
        schema_name: &str,
        table_name: &str,
        path: &str,
        path_is_relative: bool,
    ) -> Result<ObjectPath> {
        object_key(
            &self.table_key(schema_name, table_name)?,
            path,
            path_is_relative,
        )
    }

    /// Object-store key of a table's directory: where its stored schema and
    /// table paths put it, as readers resolve them
    /// ([`MetadataWriter::get_table_directory`]). A table whose schema does not
    /// exist yet, or a writer that does not look the paths up, gets
    /// `{base}/[cat_{id}/]{schema}/{table}`.
    fn table_key(&self, schema_name: &str, table_name: &str) -> Result<String> {
        if let Some(directory) = self.metadata.get_table_directory(schema_name, table_name)? {
            return Ok(parse_object_store_url(&directory)?.1);
        }
        // Multicatalog backends share one physical `data_path`, so without a
        // per-catalog segment two catalogs writing the same (schema, table)
        // would dump files into the same directory. Prepend `cat_{id}` to keep
        // them physically isolated. Single-catalog backends report `None` and
        // skip the segment, preserving the historical `{schema}/{table}/…`
        // layout. `cat_` prefix + numeric id is rename-safe and needs no
        // sanitisation.
        let scoped_base = match self.metadata.catalog_id() {
            Some(id) => join_paths(&self.base_key_path, &format!("cat_{id}"))?,
            None => self.base_key_path.clone(),
        };
        join_paths(&join_paths(&scoped_base, schema_name)?, table_name)
    }

    /// The id the catalog's next snapshot is expected to take, or `None` when
    /// the backend does not say
    /// ([`MetadataWriter::next_snapshot_id`]).
    pub(crate) fn next_snapshot_id(&self) -> Result<Option<i64>> {
        self.metadata.next_snapshot_id()
    }

    /// The `data_inlining_row_limit` this writer applies where the catalog
    /// stores none: its own ([`DuckLakeWriteOptions::with_data_inlining_row_limit`]),
    /// else its metadata writer's
    /// ([`MetadataWriter::data_inlining_row_limit`]); `None` when neither is
    /// set, and official's default applies.
    fn configured_inlining_limit(&self) -> Option<usize> {
        self.data_inlining_row_limit
            .or_else(|| self.metadata.data_inlining_row_limit())
    }

    /// The `data_inlining_row_limit` in effect for `schema_name.table_name`:
    /// its stored table, schema or catalog-wide setting, else this writer's
    /// limit ([`DuckLakeWriteOptions::with_data_inlining_row_limit`]), else
    /// its metadata writer's, else `10`
    /// ([`MetadataWriter::table_data_inlining_row_limit`]).
    pub fn table_data_inlining_row_limit(
        &self,
        schema_name: &str,
        table_name: &str,
    ) -> Result<usize> {
        self.with_inlining_limit(|| {
            self.metadata
                .table_data_inlining_row_limit(schema_name, table_name)
        })
    }

    /// Run `f`, a commit through this writer's metadata writer, with this
    /// writer's limit as the one it applies where the catalog stores none
    /// ([`crate::metadata_writer::with_inlining_limit`]).
    fn with_inlining_limit<T>(&self, f: impl FnOnce() -> T) -> T {
        crate::metadata_writer::with_inlining_limit(self.configured_inlining_limit(), f)
    }

    /// Whether `rows` rows of `schema_name.table_name` go to inlined storage:
    /// at most the scoped limit, of types and values this writer inlines, in a
    /// table whose columns official inlines (no GEOMETRY).
    pub(crate) fn should_inline(
        &self,
        schema_name: &str,
        table_name: &str,
        rows: usize,
        arrow_schema: &Schema,
        batches: &[RecordBatch],
    ) -> Result<bool> {
        Ok(self
            .inline_decision(schema_name, table_name, rows, arrow_schema, batches)?
            .inline)
    }

    /// [`Self::should_inline`], with the scoped limit it read to decide, so
    /// the rest of the write does not read it again.
    fn inline_decision(
        &self,
        schema_name: &str,
        table_name: &str,
        rows: usize,
        arrow_schema: &Schema,
        batches: &[RecordBatch],
    ) -> Result<InlineDecision> {
        let mut decision = InlineDecision {
            inline: false,
            limit: None,
        };
        // The deprecated flush writes the rows it flushes to Parquet.
        if self.flushing_inlined || rows == 0 || !self.metadata.supports_data_inlining(arrow_schema)
        {
            return Ok(decision);
        }
        let limit = self.table_data_inlining_row_limit(schema_name, table_name)?;
        decision.limit = Some(limit);
        decision.inline = rows <= limit
            && self.metadata.supports_data_inlining_values(batches)
            && self
                .metadata
                .table_types_support_inlining(schema_name, table_name)?;
        Ok(decision)
    }

    /// Whether inlining is enabled for `schema_name.table_name`, as official's
    /// `DuckLakeCatalog::GetInliningLimit` decides it: its scoped
    /// `data_inlining_row_limit` is above `0` and its columns can be inlined.
    pub(crate) fn inlining_enabled(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
    ) -> Result<bool> {
        self.inlining_enabled_under(schema_name, table_name, arrow_schema, None)
    }

    /// [`Self::inlining_enabled`], under the scoped `limit` when the write
    /// already read it ([`InlineDecision::limit`]).
    fn inlining_enabled_under(
        &self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        limit: Option<usize>,
    ) -> Result<bool> {
        if !self.metadata.supports_data_inlining(arrow_schema) {
            return Ok(false);
        }
        let limit = match limit {
            Some(limit) => limit,
            None => self.table_data_inlining_row_limit(schema_name, table_name)?,
        };
        Ok(limit > 0
            && self
                .metadata
                .table_types_support_inlining(schema_name, table_name)?)
    }

    /// The `sort_on_insert` in effect for `schema_name.table_name`, as
    /// official's `PlanInsert` reads it: the table's stored setting, else its
    /// schema's, else the catalog-wide one ([`MetadataWriter::table_setting`]),
    /// on only while it reads exactly `true`; else this writer's
    /// ([`DuckLakeWriteOptions::sort_on_insert`]), else `true`. Official has no
    /// session setting that outranks the stored one, so neither does this
    /// writer's.
    pub fn table_sort_on_insert(&self, schema_name: &str, table_name: &str) -> Result<bool> {
        Ok(resolve_sort_on_insert(
            self.metadata
                .table_setting(schema_name, table_name, "sort_on_insert")?,
            self.sort_on_insert,
        ))
    }

    /// The live sort order an insert of rows into table `table_id` lays them
    /// out in ([`insert_sorts`]), or `None` when they keep their order.
    /// `decision` is the write's [`Self::inline_decision`]; `plan` is the SQL
    /// `INSERT` plan's decision ([`InsertSortPlan`]): nothing is sorted here
    /// when the plan sorted every row, and its `sort_on_insert` is used when
    /// it read one.
    ///
    /// Official plans a sort, and so validates its keys' columns
    /// ([`crate::sort::validate_sort_columns`]), with `sort_on_insert` on, or
    /// off while inlining is enabled, whether or not the rows are inlined; a
    /// key naming a missing column then fails the write. The setting is read
    /// only for a sorted table, and the inlining limit not again.
    fn insert_sort_spec(
        &self,
        schema_name: &str,
        table_name: &str,
        table_id: i64,
        arrow_schema: &Schema,
        decision: InlineDecision,
        plan: InsertSortPlan,
    ) -> Result<Option<crate::sort::SortSpec>> {
        if self.flushing_inlined {
            return self.metadata.live_sort_spec(table_id);
        }
        if plan.sorted {
            return Ok(None);
        }
        let Some(spec) = self.metadata.live_sort_spec(table_id)? else {
            return Ok(None);
        };
        let sort_on_insert = match plan.sort_on_insert {
            Some(sort_on_insert) => sort_on_insert,
            None => self.table_sort_on_insert(schema_name, table_name)?,
        };
        // Rows that inline are proof that inlining is enabled.
        let inlining_enabled = !sort_on_insert
            && (decision.inline
                || self.inlining_enabled_under(
                    schema_name,
                    table_name,
                    arrow_schema,
                    decision.limit,
                )?);
        if !sort_on_insert && !inlining_enabled {
            return Ok(None);
        }
        crate::sort::validate_sort_columns(&spec, arrow_schema)?;
        Ok(insert_sorts(sort_on_insert, inlining_enabled, decision.inline).then_some(spec))
    }

    /// The sort order an inserting session (`begin_write`,
    /// `begin_write_single_file`) inlines its held rows in: the table's live
    /// one with `sort_on_insert` on, read when the session begins, as
    /// official reads it when it plans its insert. The keys' columns are
    /// validated whenever official plans the sort
    /// ([`crate::sort::validate_sort_columns`]): with `sort_on_insert` on, or
    /// off while inlining is enabled (`inlining_enabled`), so an empty
    /// session fails as official's empty insert does.
    fn session_inline_sort(
        &self,
        schema_name: &str,
        table_name: &str,
        table_id: i64,
        arrow_schema: &Schema,
        inlining_enabled: bool,
    ) -> Result<Option<crate::sort::SortSpec>> {
        let Some(spec) = self.metadata.live_sort_spec(table_id)? else {
            return Ok(None);
        };
        let sort_on_insert = self.table_sort_on_insert(schema_name, table_name)?;
        if sort_on_insert || inlining_enabled {
            crate::sort::validate_sort_columns(&spec, arrow_schema)?;
        }
        Ok(sort_on_insert.then_some(spec))
    }

    /// Resolve the table's live partition spec against the columns this write is
    /// about to produce, or `None` when the table is unpartitioned.
    ///
    /// `column_ids[i]` is the catalog id of `arrow_schema` field `i` (the pairing
    /// `begin_write_transaction` returns). Errors on a spec this crate cannot
    /// produce (`bucket`/unknown) rather than writing files that violate it.
    fn resolve_partition(
        &self,
        table_id: i64,
        column_ids: &[i64],
        arrow_schema: &Schema,
    ) -> Result<Option<crate::partition::PartitionWriteSpec>> {
        match self.metadata.live_partition_spec(table_id)? {
            None => Ok(None),
            Some(spec) => Ok(Some(crate::partition::PartitionWriteSpec::resolve(
                &spec,
                column_ids,
                arrow_schema,
            )?)),
        }
    }

    /// Write each partition group to its own Hive directory under `table_key`,
    /// stamping `partition_id` and the group's values on every file produced.
    ///
    /// A group may roll over into several files (each a contiguous slice of the
    /// group's rows); all of them share that group's partition values, so the
    /// catalog records one partition per file as the spec requires.
    async fn write_partition_groups(
        &self,
        table_key: &str,
        schema_with_ids: SchemaRef,
        column_ids: &[i64],
        partition_id: i64,
        key_names: &[String],
        groups: &[PartitionGroup],
    ) -> Result<Vec<DataFileInfo>> {
        let mut file_infos: Vec<DataFileInfo> = Vec::with_capacity(groups.len());
        for (values, batches) in groups {
            // Readable Hive-style relative subpath; files land under the table dir
            // and are registered relative to it.
            let rel = if self.hive_file_pattern {
                crate::partition::hive_subpath(key_names, values)
            } else {
                String::new()
            };
            let rel_prefix = if rel.is_empty() {
                None
            } else {
                Some(rel.as_str())
            };
            let group_files = self
                .write_rolled_files(
                    table_key,
                    rel_prefix,
                    schema_with_ids.clone(),
                    column_ids,
                    batches,
                )
                .await?;
            let partition_values: Vec<(i32, Option<String>)> = values
                .iter()
                .enumerate()
                .map(|(i, v)| (i as i32, v.clone()))
                .collect();
            for info in group_files {
                file_infos.push(info.with_partition(partition_id, partition_values.clone()));
            }
        }
        Ok(file_infos)
    }

    /// Write `batches` into ONE OR MORE parquet files under `table_key` (data
    /// columns with catalog field-ids, no embedded rowid), rolling over to a new file
    /// whenever the current file reaches `target_file_size`. `rel_prefix`, when set, is
    /// a Hive-style subpath (a partition group) each file is placed under.
    ///
    /// Rollover mechanics live in [`RollingFileWriter`], shared with the streaming
    /// session's per-partition sink so the two cannot drift. This path differs only in
    /// its upload policy: having `await` available, it uploads each file as soon as it
    /// rolls, so at most one staged file occupies local disk at a time.
    ///
    /// Returns one [`DataFileInfo`] per file (relative catalog path set, stats and
    /// footer harvested); empty rows produce no file, and a write below
    /// `target_file_size` yields exactly one.
    async fn write_rolled_files(
        &self,
        table_key: &str,
        rel_prefix: Option<&str>,
        schema_with_ids: SchemaRef,
        column_ids: &[i64],
        batches: &[RecordBatch],
    ) -> Result<Vec<DataFileInfo>> {
        self.refuse_encrypted_parquet("write a data file")?;
        let data_column_count = schema_with_ids.fields().len();
        let props = self.build_writer_props(&schema_with_ids)?;
        let mut roller = RollingFileWriter::new(
            table_key.to_string(),
            rel_prefix.map(str::to_string),
            schema_with_ids,
            data_column_count,
            props,
            self.target_file_size,
            None,
        );
        let mut files: Vec<DataFileInfo> = Vec::new();
        for batch in batches {
            for staged in roller.write(batch)? {
                files.push(upload_staged_file(staged, &self.object_store, column_ids).await?);
            }
        }
        for staged in roller.finish()? {
            files.push(upload_staged_file(staged, &self.object_store, column_ids).await?);
        }
        Ok(files)
    }
}

impl<'a> DuckLakeWriteTransaction<'a> {
    /// Make the last staged write conflict with any commit to its table since
    /// the snapshot it was staged against, as a row restore needs.
    #[cfg(feature = "restore")]
    pub(crate) fn make_last_write_exclusive(&mut self) {
        if let Some(prepared) = self.writes.last_mut() {
            prepared.write.exclusive = true;
        }
    }
}

impl DuckLakeWriteTransaction<'_> {
    /// Applies commit metadata and a shared table-state precondition.
    #[must_use]
    pub fn with_options(mut self, options: &TableWriteOptions) -> Self {
        self.commit_metadata = options.commit_metadata.clone();
        self.expected_base_snapshot_id = options.expected_base_snapshot_id;
        self
    }

    /// Stages one table write without committing catalog metadata.
    pub async fn stage_write(
        &mut self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        batches: &[RecordBatch],
    ) -> Result<()> {
        if batches.iter().all(|batch| batch.num_rows() == 0) {
            return Ok(());
        }

        let prepared = self
            .writer
            .prepare_rows_inner(
                schema_name,
                table_name,
                arrow_schema,
                mode,
                batches,
                true,
                None,
            )
            .await?;
        self.writes.push(prepared);
        Ok(())
    }

    /// Stages one table write whose catalog columns are `columns` rather than
    /// those `arrow_schema` derives, as a CTAS records nested children nullable.
    pub(crate) async fn stage_write_with_columns(
        &mut self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        columns: &[ColumnDef],
        mode: WriteMode,
        batches: &[RecordBatch],
    ) -> Result<()> {
        let prepared = self
            .writer
            .prepare_rows_inner(
                schema_name,
                table_name,
                arrow_schema,
                mode,
                batches,
                true,
                Some(columns),
            )
            .await?;
        self.writes.push(prepared);
        Ok(())
    }

    /// Stages one table write with options that apply only to this stage.
    pub async fn stage_write_with_options(
        &mut self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        batches: &[RecordBatch],
        options: &DuckLakeWriteOptions,
    ) -> Result<()> {
        if batches.iter().all(|batch| batch.num_rows() == 0) {
            return Ok(());
        }

        let writer = self.writer.clone().with_options(options);
        let prepared = writer
            .prepare_rows_inner(
                schema_name,
                table_name,
                arrow_schema,
                mode,
                batches,
                true,
                None,
            )
            .await?;
        self.writes.push(prepared);
        Ok(())
    }

    /// Stages an inline write whose nullable snapshot columns use the commit snapshot.
    #[allow(clippy::too_many_arguments)]
    pub async fn stage_write_with_snapshot_columns(
        &mut self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        batches: &[RecordBatch],
        options: &DuckLakeWriteOptions,
        snapshot_id_columns: &[&str],
    ) -> Result<()> {
        if batches.iter().all(|batch| batch.num_rows() == 0) {
            return Ok(());
        }

        let writer = self.writer.clone().with_options(options);
        if !writer.should_inline(
            schema_name,
            table_name,
            batches.iter().map(RecordBatch::num_rows).sum(),
            arrow_schema,
            batches,
        )? {
            return Err(crate::DuckLakeError::InvalidConfig(
                "commit snapshot columns require an inlined table stage".to_string(),
            ));
        }
        for name in snapshot_id_columns {
            if !arrow_schema
                .fields()
                .iter()
                .any(|field| field.name() == name)
            {
                return Err(crate::DuckLakeError::InvalidConfig(format!(
                    "commit snapshot column '{name}' is not present in the staged schema"
                )));
            }
        }
        let mut prepared = writer
            .prepare_rows_inner(
                schema_name,
                table_name,
                arrow_schema,
                mode,
                batches,
                true,
                None,
            )
            .await?;
        prepared.write.snapshot_id_columns = snapshot_id_columns
            .iter()
            .map(|name| (*name).to_string())
            .collect();
        self.writes.push(prepared);
        Ok(())
    }

    /// Stages an inline write with deletes and commit-snapshot columns.
    #[allow(clippy::too_many_arguments)]
    pub async fn stage_write_with_deletes_and_snapshot_columns(
        &mut self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        batches: &[RecordBatch],
        positional_deletes: &[DeleteFileEntry],
        inlined_deletes: &[InlinedRowRef],
        options: &DuckLakeWriteOptions,
        snapshot_id_columns: &[&str],
    ) -> Result<()> {
        if batches.iter().all(|batch| batch.num_rows() == 0) {
            return self.stage_deletes(
                schema_name,
                table_name,
                arrow_schema,
                positional_deletes,
                inlined_deletes,
            );
        }

        if !positional_deletes.is_empty() {
            validate_delete_entries(mode, positional_deletes)?;
        }
        let delete_paths = positional_deletes
            .iter()
            .map(|entry| {
                self.writer.staged_object_path(
                    schema_name,
                    table_name,
                    &entry.delete.path,
                    entry.delete.path_is_relative,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        self.stage_write_with_snapshot_columns(
            schema_name,
            table_name,
            arrow_schema,
            mode,
            batches,
            options,
            snapshot_id_columns,
        )
        .await?;
        let prepared = self
            .writes
            .last_mut()
            .expect("snapshot-column stage appended one table");
        prepared.object_paths.extend(delete_paths);
        prepared.write.positional_deletes = positional_deletes.to_vec();
        prepared.write.inlined_deletes = inlined_deletes.to_vec();
        Ok(())
    }

    /// Stages inserted rows and deletes for one table.
    ///
    /// The transaction takes ownership of the positional delete objects and removes them if the
    /// transaction aborts or its metadata commit fails with nothing committed.
    #[allow(clippy::too_many_arguments)]
    pub async fn stage_write_with_deletes(
        &mut self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        mode: WriteMode,
        batches: &[RecordBatch],
        positional_deletes: &[DeleteFileEntry],
        inlined_deletes: &[InlinedRowRef],
    ) -> Result<()> {
        if batches.iter().all(|batch| batch.num_rows() == 0) {
            return self.stage_deletes(
                schema_name,
                table_name,
                arrow_schema,
                positional_deletes,
                inlined_deletes,
            );
        }

        if !positional_deletes.is_empty() {
            validate_delete_entries(mode, positional_deletes)?;
        }

        let delete_paths = positional_deletes
            .iter()
            .map(|entry| {
                self.writer.staged_object_path(
                    schema_name,
                    table_name,
                    &entry.delete.path,
                    entry.delete.path_is_relative,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        self.stage_write(schema_name, table_name, arrow_schema, mode, batches)
            .await?;
        let prepared = self
            .writes
            .last_mut()
            .expect("stage_write appended one table");
        prepared.object_paths.extend(delete_paths);
        prepared.write.positional_deletes = positional_deletes.to_vec();
        prepared.write.inlined_deletes = inlined_deletes.to_vec();
        Ok(())
    }

    /// Stages deletes for a table without inserting replacement rows.
    ///
    /// The transaction takes ownership of the positional delete objects and removes them if the
    /// transaction aborts or its metadata commit fails with nothing committed.
    pub fn stage_deletes(
        &mut self,
        schema_name: &str,
        table_name: &str,
        arrow_schema: &Schema,
        positional_deletes: &[DeleteFileEntry],
        inlined_deletes: &[InlinedRowRef],
    ) -> Result<()> {
        validate_delete_entries(WriteMode::Append, positional_deletes)?;
        if positional_deletes.is_empty() && inlined_deletes.is_empty() {
            return Ok(());
        }
        let validation_schema =
            self.writer
                .validation_schema(schema_name, table_name, arrow_schema)?;
        let columns = arrow_schema_to_column_defs(&validation_schema)?;
        let setup = self.writer.begin_write_transaction(
            schema_name,
            table_name,
            &columns,
            WriteMode::Append,
        )?;
        let object_paths = positional_deletes
            .iter()
            .map(|entry| {
                self.writer.staged_object_path(
                    schema_name,
                    table_name,
                    &entry.delete.path,
                    entry.delete.path_is_relative,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        self.writes.push(PreparedTableWrite {
            write: StagedTableWrite {
                table_id: setup.table_id,
                schema_name: schema_name.to_string(),
                table_name: table_name.to_string(),
                base_snapshot_id: setup.base_snapshot_id,
                mode: WriteMode::Append,
                columns,
                column_ids: setup.field_ids,
                data: StagedTableData::None,
                snapshot_id_columns: Vec::new(),
                positional_deletes: positional_deletes.to_vec(),
                inlined_deletes: inlined_deletes.to_vec(),
                inlined_row_ids: None,
                inserted_files: Vec::new(),
                inlined_file_deletes: Vec::new(),
                rewritten_deletes: Vec::new(),
                dropped_files: Vec::new(),
                inlined_flush: false,
                exclusive: false,
            },
            object_paths,
            files_written: 0,
            records_written: 0,
            rewrite_sources: Vec::new(),
        });
        Ok(())
    }

    /// Stages the changes one SQL `UPDATE`, `DELETE` or `MERGE` makes to a table
    /// read at `base_snapshot`: `data` holds the new row versions (Parquet files
    /// the caller uploaded, or inlined rows that keep `inlined_row_ids`),
    /// `inserted_files` a `MERGE`'s inserted rows, which draw new row ids,
    /// followed by the deletions of the rows they replace or remove. The transaction owns
    /// the uploaded data and delete files: they are removed when staging them
    /// fails validation or the commit is rejected. A database or transport
    /// error while staging leaves them, as it does at the commit, to
    /// orphan-file cleanup.
    ///
    /// `table_id` and `column_ids` (the table's field ids, flattened as
    /// [`MetadataWriter::begin_write_transaction`] returns them) are those of the
    /// table as read: the statement changes no column, so it reserves no ids,
    /// and the commit refuses it if the table's columns changed since.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn stage_row_mutation(
        &mut self,
        schema_name: &str,
        table_name: &str,
        table_id: i64,
        column_ids: Vec<i64>,
        arrow_schema: &Schema,
        base_snapshot: i64,
        data: StagedTableData,
        inlined_row_ids: Option<Vec<i64>>,
        inserted_files: Vec<DataFileInfo>,
        positional_deletes: Vec<DeleteFileEntry>,
        rewritten: Vec<RewrittenDelete>,
        inlined_deletes: Vec<InlinedRowRef>,
        inlined_file_deletes: Vec<crate::metadata_writer::InlinedFileDelete>,
        dropped_files: Vec<crate::metadata_writer::DroppedDataFile>,
    ) -> Result<()> {
        let data_files: &[DataFileInfo] = match &data {
            StagedTableData::Files(files) => files,
            _ => &[],
        };
        let written: Vec<ObjectPath> = positional_deletes
            .iter()
            .map(|entry| &entry.delete)
            .chain(
                rewritten
                    .iter()
                    .map(|rewritten| &rewritten.entry.delete.delete),
            )
            .map(|delete| (&delete.path, delete.path_is_relative))
            .chain(
                data_files
                    .iter()
                    .chain(&inserted_files)
                    .map(|file| (&file.path, file.path_is_relative)),
            )
            .filter_map(|(path, relative)| {
                self.writer
                    .staged_object_path(schema_name, table_name, path, relative)
                    .ok()
            })
            .collect();
        let staged = self.prepare_row_mutation(
            schema_name,
            table_name,
            table_id,
            column_ids,
            arrow_schema,
            base_snapshot,
            data,
            inlined_row_ids,
            inserted_files,
            positional_deletes,
            rewritten,
            inlined_deletes,
            inlined_file_deletes,
            dropped_files,
        );
        if let Err(error) = &staged
            && !is_transport_error(error)
        {
            for path in &written {
                if let Err(cleanup) = self.writer.object_store.delete(path).await {
                    tracing::warn!(%path, error = %cleanup, "failed to remove an unstaged file");
                }
            }
        }
        staged
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_row_mutation(
        &mut self,
        schema_name: &str,
        table_name: &str,
        table_id: i64,
        column_ids: Vec<i64>,
        arrow_schema: &Schema,
        base_snapshot: i64,
        data: StagedTableData,
        inlined_row_ids: Option<Vec<i64>>,
        inserted_files: Vec<DataFileInfo>,
        positional_deletes: Vec<DeleteFileEntry>,
        rewritten: Vec<RewrittenDelete>,
        inlined_deletes: Vec<InlinedRowRef>,
        inlined_file_deletes: Vec<crate::metadata_writer::InlinedFileDelete>,
        dropped_files: Vec<crate::metadata_writer::DroppedDataFile>,
    ) -> Result<()> {
        validate_delete_entries(WriteMode::Append, &positional_deletes)?;
        let (rewritten_deletes, rewrite_sources): (Vec<_>, Vec<_>) = rewritten
            .into_iter()
            .map(|rewritten| (rewritten.entry, rewritten.source))
            .unzip();
        let validation_schema =
            self.writer
                .validation_schema(schema_name, table_name, arrow_schema)?;
        let columns = arrow_schema_to_column_defs(&validation_schema)?;
        let catalog_columns = crate::metadata_writer::catalog_column_defs(&columns)?;
        if catalog_columns.len() != column_ids.len() {
            return Err(crate::error::DuckLakeError::Internal(format!(
                "row mutation of {schema_name}.{table_name}: {} columns but {} field ids",
                catalog_columns.len(),
                column_ids.len()
            )));
        }
        let mut object_paths = positional_deletes
            .iter()
            .map(|entry| &entry.delete)
            .chain(rewritten_deletes.iter().map(|entry| &entry.delete.delete))
            .map(|delete| {
                self.writer.staged_object_path(
                    schema_name,
                    table_name,
                    &delete.path,
                    delete.path_is_relative,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let (files_written, records_written) = match &data {
            StagedTableData::Files(files) => {
                for file in files {
                    object_paths.push(self.writer.staged_object_path(
                        schema_name,
                        table_name,
                        &file.path,
                        file.path_is_relative,
                    )?);
                }
                (
                    files.len(),
                    files.iter().map(|file| file.record_count).sum(),
                )
            },
            StagedTableData::Inlined(batches) => {
                (0, batches.iter().map(|batch| batch.num_rows() as i64).sum())
            },
            StagedTableData::None => (0, 0),
        };
        for file in &inserted_files {
            object_paths.push(self.writer.staged_object_path(
                schema_name,
                table_name,
                &file.path,
                file.path_is_relative,
            )?);
        }
        let files_written = files_written + inserted_files.len();
        let records_written = records_written
            + inserted_files
                .iter()
                .map(|file| file.record_count)
                .sum::<i64>();
        self.writes.push(PreparedTableWrite {
            write: StagedTableWrite {
                table_id,
                schema_name: schema_name.to_string(),
                table_name: table_name.to_string(),
                base_snapshot_id: base_snapshot,
                mode: WriteMode::Append,
                columns,
                column_ids,
                data,
                snapshot_id_columns: Vec::new(),
                positional_deletes,
                rewritten_deletes,
                inlined_deletes,
                inlined_row_ids,
                inserted_files,
                inlined_file_deletes,
                dropped_files,
                inlined_flush: false,
                exclusive: false,
            },
            object_paths,
            files_written,
            records_written,
            rewrite_sources,
        });
        Ok(())
    }

    /// Commits every staged table change in one metadata transaction.
    ///
    /// A `DELETE` or `UPDATE` that rewrites a delete file dates its deletions
    /// to the snapshot after the one it read. When the catalog committed other
    /// snapshots first, the commit is refused, and the deletions are re-dated,
    /// the delete files written again and the commit retried, as official
    /// DuckLake retries it: each retry waits official's backoff, re-dates to
    /// the snapshot after the catalog's latest and rewrites the files
    /// concurrently, so another commit has as little time as it can to take
    /// that id first. The refused attempt's files are removed after the next
    /// attempt, not before it. A writer that opts in to reserving the id
    /// ([`MetadataWriter::reserve_commit_snapshot`], not DuckLake behaviour)
    /// instead re-dates to the reserved id, writes the files and commits while
    /// it holds the catalog lock, so the retry cannot lose the id again.
    /// Either way at most 10 attempts are made, as official's default
    /// `ducklake_max_retry_count` allows; then the commit fails with
    /// official's "Exceeded the maximum retry count" error.
    /// Each attempt checks the commit's conflicts first: another transaction's
    /// deletion from, or compaction of, a data file the statement deletes
    /// from since it read the file aborts with
    /// [`DuckLakeError::Conflict`](crate::DuckLakeError::Conflict) and is not
    /// retried.
    pub async fn commit(mut self) -> Result<Vec<WriteResult>> {
        if self.writes.is_empty() {
            return Ok(Vec::new());
        }
        let writer = self.writer;
        let mut attempt = 0;
        // The snapshot the next attempt commits at, reserved under the catalog
        // lock, when the backend reserves one.
        let mut reserved: Option<Box<dyn crate::metadata_writer::ReservedCommitSnapshot + '_>> =
            None;
        // The refused attempt's delete files, which nothing references. They
        // are removed after the next attempt, so removing them does not widen
        // the window in which another commit can take that attempt's id (or,
        // with a reservation, hold the catalog lock longer).
        let mut stale = Vec::new();
        let committed = loop {
            let writes = self
                .writes
                .iter()
                .map(|prepared| prepared.write.clone().with_materialized_nulls())
                .collect::<Result<Vec<_>>>()?;
            let reservation = reserved.take();
            let committed = writer.with_inlining_limit(|| match reservation {
                Some(reservation) => reservation.commit(
                    &writes,
                    &self.commit_metadata,
                    self.expected_base_snapshot_id,
                ),
                None => writer.metadata.commit_multi_table(
                    &writes,
                    &self.commit_metadata,
                    self.expected_base_snapshot_id,
                ),
            });
            remove_stale(&writer.object_store, std::mem::take(&mut stale)).await;
            let e = match committed {
                Ok(committed) => break committed,
                Err(e) => e,
            };
            // Only the refusal of a rewritten delete file's date is retried, as
            // official retries only a commit that lost the race for its
            // snapshot id and passes the conflict check.
            if let Some(dated) = self
                .rewritten_deletes_date()
                .filter(|_| crate::metadata_writer::is_rewritten_delete_conflict(&e))
            {
                attempt += 1;
                if attempt >= MAX_COMMIT_ATTEMPTS {
                    return Err(self
                        .fail_cleaned(crate::error::DuckLakeError::Conflict(format!(
                            "Failed to commit DuckLake transaction.\nExceeded the maximum retry \
                             count of {MAX_COMMIT_ATTEMPTS} set by the ducklake_max_retry_count \
                             setting.\n. Consider increasing the value with: e.g., \"SET \
                             ducklake_max_retry_count = {};\"\n{e}",
                            MAX_COMMIT_ATTEMPTS * 10
                        )))
                        .await);
                }
                // Everything the files are written with is read before the
                // catalog is locked, so writing them reads no catalog metadata
                // while a reservation holds the lock (and a pool connection).
                let keys = match self.prepare_redate() {
                    Ok(keys) => keys,
                    Err(error) => return Err(self.fail_cleaned(error).await),
                };
                let date = match writer.metadata.reserve_commit_snapshot() {
                    Err(error) => return Err(self.fail_cleaned(error).await),
                    Ok(Some(reservation)) => {
                        let date = reservation.snapshot_id();
                        reserved = Some(reservation);
                        (date > dated).then_some(date)
                    },
                    Ok(None) => match self.redate_target(dated) {
                        Err(error) => return Err(self.fail_cleaned(error).await),
                        Ok(None) => None,
                        Ok(Some(next)) => {
                            // Wait before choosing the date, not after: the time
                            // from choosing it to committing is when another
                            // commit can take it.
                            tokio::time::sleep(retry_wait(attempt - 1)).await;
                            match self.redate_target(dated) {
                                Ok(now) => Some(now.map_or(next, |now| now.max(next))),
                                Err(error) => return Err(self.fail_cleaned(error).await),
                            }
                        },
                    },
                };
                if let Some(date) = date {
                    if let Err(error) = self.redate(date, &keys, &mut stale).await {
                        // Dropping the reservation rolls it back.
                        drop(reserved.take());
                        remove_stale(&writer.object_store, std::mem::take(&mut stale)).await;
                        return Err(self.fail_cleaned(error).await);
                    }
                    continue;
                }
                // The next snapshot is not past the date, so the refusal had
                // another cause.
                drop(reserved.take());
            }
            // Remove the staged files unless the outcome is unknown: a
            // networked COMMIT that failed may still have applied, and
            // deleting the objects then would leave a committed snapshot
            // pointing at missing files. See `commit_definitely_rolled_back`.
            if commit_definitely_rolled_back(&e) {
                return Err(self.fail_cleaned(e).await);
            }
            return Err(e);
        };
        if committed.tables.len() != self.writes.len() {
            return Err(crate::error::DuckLakeError::Internal(format!(
                "multi-table commit returned {} table ids for {} stages",
                committed.tables.len(),
                self.writes.len()
            )));
        }

        Ok(self
            .writes
            .iter()
            .zip(committed.tables)
            .map(|(prepared, table)| WriteResult {
                snapshot_id: committed.snapshot_id,
                table_id: table.table_id,
                schema_id: table.schema_id,
                files_written: prepared.files_written,
                records_written: prepared.records_written,
            })
            .collect())
    }

    /// The snapshot the stages' rewritten delete files date their deletions
    /// to, or `None` when no stage rewrites a delete file.
    fn rewritten_deletes_date(&self) -> Option<i64> {
        self.writes
            .iter()
            .filter_map(|prepared| {
                crate::metadata_writer::rewritten_deletes_snapshot(&prepared.write)
            })
            .min()
    }

    /// The snapshot to re-date rewritten delete files dated `dated` to after
    /// a refused commit, on a backend that reserves no snapshot: the one after
    /// the catalog's latest, when that is later than `dated`. `None` when the
    /// backend does not report its next snapshot id, or that id is not past
    /// the date, so the refusal had another cause.
    fn redate_target(&self, dated: i64) -> Result<Option<i64>> {
        let Some(next) = self.writer.metadata.next_snapshot_id()? else {
            return Ok(None);
        };
        Ok((next > dated).then_some(next))
    }

    /// What [`Self::redate`] reads from the catalog, read up front: the
    /// directory of each stage's table, in stage order, for the stages that
    /// rewrite a delete file (`None` for the others). Also refuses an
    /// encrypted catalog, as writing any delete file does.
    fn prepare_redate(&self) -> Result<Vec<Option<String>>> {
        self.writer
            .refuse_encrypted_parquet("write a delete file")?;
        self.writes
            .iter()
            .map(|prepared| {
                if prepared.write.rewritten_deletes.is_empty() {
                    return Ok(None);
                }
                self.writer
                    .table_key(&prepared.write.schema_name, &prepared.write.table_name)
                    .map(Some)
            })
            .collect()
    }

    /// Write every rewritten delete file again with the statement's deletions
    /// dated `date`, up to [`REDATE_CONCURRENCY`] at once, as official does.
    /// `keys` are the stages' table directories ([`Self::prepare_redate`]);
    /// this reads no catalog metadata, so it can run while a reservation holds
    /// the catalog lock. The files of the refused attempt each new file
    /// replaces are pushed to `stale`, for the caller to remove, even when
    /// another file fails; a failed file's partial upload is staged for
    /// cleanup.
    async fn redate(
        &mut self,
        date: i64,
        keys: &[Option<String>],
        stale: &mut Vec<ObjectPath>,
    ) -> Result<()> {
        let writer = self.writer;
        // Boxed, so the stream's futures name no closure lifetimes, which
        // would keep the commit future from being `Send`.
        let mut rewrites: Vec<futures::future::BoxFuture<'_, _>> = Vec::new();
        for (stage, (prepared, key)) in self.writes.iter().zip(keys).enumerate() {
            let Some(key) = key.as_deref() else {
                continue;
            };
            for (index, source) in prepared.rewrite_sources.iter().enumerate() {
                rewrites.push(Box::pin(async move {
                    let mut written = Vec::new();
                    let outcome = writer
                        .write_rewritten_delete_file_at(key, source, date, &mut written)
                        .await;
                    (stage, index, written, outcome)
                }));
            }
        }
        let rewritten = futures::stream::iter(rewrites)
            .buffer_unordered(REDATE_CONCURRENCY)
            .collect::<Vec<_>>()
            .await;
        let mut failure = None;
        for (stage, index, written, outcome) in rewritten {
            let prepared = &mut self.writes[stage];
            let (delete, begin_snapshot, partial_max) = match outcome {
                Ok(outcome) => outcome,
                Err(error) => {
                    prepared.object_paths.extend(written);
                    failure.get_or_insert(error);
                    continue;
                },
            };
            let table_key = keys[stage].as_deref().unwrap_or_default();
            let entry = &mut prepared.write.rewritten_deletes[index];
            let paths =
                object_key(table_key, &delete.path, delete.path_is_relative).and_then(|new_path| {
                    object_key(
                        table_key,
                        &entry.delete.delete.path,
                        entry.delete.delete.path_is_relative,
                    )
                    .map(|old_path| (new_path, old_path))
                });
            let (new_path, old_path) = match paths {
                Ok(paths) => paths,
                Err(error) => {
                    prepared.object_paths.extend(written);
                    failure.get_or_insert(error);
                    continue;
                },
            };
            prepared.object_paths.push(new_path);
            prepared.object_paths.retain(|path| *path != old_path);
            stale.push(old_path);
            entry.delete.delete = delete;
            entry.delete.begin_snapshot = begin_snapshot;
            entry.delete.partial_max = Some(partial_max);
        }
        failure.map_or(Ok(()), Err)
    }

    /// `error`, once the staged files are removed: the metadata transaction
    /// was rolled back, so nothing references them. A cleanup failure is
    /// logged rather than returned, so the caller still sees the error it
    /// decides a retry on.
    async fn fail_cleaned(
        &mut self,
        error: crate::error::DuckLakeError,
    ) -> crate::error::DuckLakeError {
        if let Err(cleanup) = self.cleanup().await {
            tracing::warn!(error = %cleanup, "failed to remove a file of a rejected commit");
        }
        error
    }

    /// Removes uploaded files without committing the staged metadata.
    pub async fn abort(mut self) -> Result<()> {
        self.cleanup().await
    }

    async fn cleanup(&mut self) -> Result<()> {
        let paths = self
            .writes
            .iter()
            .flat_map(|prepared| prepared.object_paths.iter().cloned())
            .collect();
        let failures = remove_objects(&self.writer.object_store, paths).await;
        if !failures.is_empty() {
            return Err(crate::error::DuckLakeError::Internal(format!(
                "failed to remove staged files: {}",
                failures.join("; ")
            )));
        }
        Ok(())
    }
}

/// Remove the delete files a retried commit replaced. Nothing references them,
/// so a failure only leaves an orphan for the orphan sweep, and is logged.
async fn remove_stale(object_store: &Arc<dyn ObjectStore>, stale: Vec<ObjectPath>) {
    for failure in remove_objects(object_store, stale).await {
        tracing::warn!(error = %failure, "failed to remove a replaced delete file");
    }
}

/// Whether a failed commit is known to have registered nothing: every failure
/// except a `COMMIT` that failed on a networked catalog
/// (see [`MetadataWriter`] for the contract writers keep).
///
/// Official DuckLake removes a transaction's files on any failed commit
/// (`DuckLakeTransactionState::CleanupFiles`), including one whose `COMMIT` failed.
/// Here that one case keeps them: on PostgreSQL or MySQL the server may have
/// applied the `COMMIT` before the connection failed, and removing the files then
/// would leave a committed snapshot naming objects that no longer exist. The price
/// is an orphan when the commit did roll back, left for the orphan sweep, which
/// removes only files no snapshot references.
pub(crate) fn commit_definitely_rolled_back(error: &crate::error::DuckLakeError) -> bool {
    match error {
        #[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql"))]
        crate::error::DuckLakeError::CommitOutcomeUnknown(_) => false,
        _ => true,
    }
}

/// Remove the data and delete files written for a commit that failed, when it
/// definitely registered nothing, and return the commit's error. See
/// [`commit_definitely_rolled_back`] for the one failure that keeps them.
async fn release_after_failed_commit(
    object_store: &Arc<dyn ObjectStore>,
    error: crate::error::DuckLakeError,
    objects: Vec<ObjectPath>,
) -> crate::error::DuckLakeError {
    if commit_definitely_rolled_back(&error) {
        for failure in remove_objects(object_store, objects).await {
            tracing::warn!(error = %failure, "failed to remove a file of a rejected commit");
        }
    }
    error
}

/// Whether `error` is a commit guard's refusal, which rolled the transaction back
/// before its `COMMIT` was sent. Unlike [`commit_definitely_rolled_back`], this
/// holds for the commits outside the [`MetadataWriter`] contract too, which do
/// not tell a failed `COMMIT` apart from their other errors.
fn commit_refused(error: &crate::error::DuckLakeError) -> bool {
    #[cfg(feature = "write-postgres")]
    if let crate::error::DuckLakeError::CommitRefused(_) = error {
        return true;
    }
    let _ = error;
    false
}

/// `batches`, the rows of `inlined` (one batch each, in `schema`), as one
/// batch ordered by row id, then insert snapshot.
fn by_row_id(
    schema: &Schema,
    batches: Vec<RecordBatch>,
    inlined: &[DuckLakeInlinedData],
) -> Result<Vec<RecordBatch>> {
    let combined = arrow::compute::concat_batches(&Arc::new(schema.clone()), &batches)?;
    let key = |values: Vec<i64>| arrow::compute::SortColumn {
        values: Arc::new(arrow::array::Int64Array::from(values)),
        options: None,
    };
    let columns = [
        key(inlined
            .iter()
            .flat_map(|data| data.row_ids.iter().copied())
            .collect()),
        key(inlined
            .iter()
            .flat_map(|data| data.begin_snapshots.iter().copied())
            .collect()),
    ];
    let indices = arrow::compute::lexsort_to_indices(&columns, None)?;
    let sorted = combined
        .columns()
        .iter()
        .map(|column| arrow::compute::take(column.as_ref(), &indices, None))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(vec![RecordBatch::try_new(combined.schema(), sorted)?])
}

/// The `sort_on_insert` a `stored` setting gives, as official's `PlanInsert`
/// reads it (`GetConfigOption(...) == "true"`): on only while it reads exactly
/// `true`; `fallback` (a writer's or table handle's option) where none is
/// stored.
pub(crate) fn resolve_sort_on_insert(stored: Option<String>, fallback: bool) -> bool {
    match stored {
        Some(value) => value == "true",
        None => fallback,
    }
}

/// What a SQL `INSERT` plan decided about its rows' order, handed to the
/// writer so the write lays them out under the `sort_on_insert` the
/// statement was planned with, as official reads it once, in `PlanInsert`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct InsertSortPlan {
    /// The `sort_on_insert` the plan read; `None` when it read none (the
    /// table has no sort order, or the write was not planned), and the
    /// writer reads it.
    pub(crate) sort_on_insert: Option<bool>,
    /// Whether the plan sorted every row.
    pub(crate) sorted: bool,
}

/// How a write's rows are stored ([`DuckLakeTableWriter::inline_decision`]).
#[derive(Debug, Clone, Copy)]
struct InlineDecision {
    /// Whether they go to inlined storage.
    inline: bool,
    /// The table's scoped `data_inlining_row_limit`, when read to decide.
    limit: Option<usize>,
}

/// How an insert lays its rows out ([`DuckLakeTableWriter::insert_layout`]).
pub(crate) struct InsertLayout {
    /// The table's live `SET SORTED BY` order, if any.
    sort_spec: Option<crate::sort::SortSpec>,
    /// The table's `sort_on_insert`
    /// ([`DuckLakeTableWriter::table_sort_on_insert`]); read only when
    /// `sort_spec` is set.
    sort_on_insert: bool,
    /// Whether inlining is enabled for the table
    /// ([`DuckLakeTableWriter::inlining_enabled`]); read only when `sort_spec`
    /// is set and `sort_on_insert` off.
    inlining_enabled: bool,
}

impl InsertLayout {
    /// The keys an insert sorts the rows it writes to Parquet by
    /// ([`insert_sorts`], for rows that are not inlined), bound to
    /// `arrow_schema`; empty when it sorts none, or when DataFusion cannot
    /// plan a key ([`crate::sort::sort_exprs`]). The sort keys' columns are
    /// validated whenever official's insert plans the sort, as
    /// [`DuckLakeTableWriter::stage_inserted_rows`] validates them.
    pub(crate) fn file_sort_keys(
        &self,
        arrow_schema: &Schema,
    ) -> Result<Vec<datafusion::physical_expr::PhysicalSortExpr>> {
        let Some(spec) = &self.sort_spec else {
            return Ok(Vec::new());
        };
        if !insert_sorts(self.sort_on_insert, self.inlining_enabled, false) {
            return Ok(Vec::new());
        }
        crate::sort::validate_sort_columns(spec, arrow_schema)?;
        crate::sort::sort_exprs(spec, arrow_schema)
    }
}

/// Whether an insert lays its rows out in the table's `SET SORTED BY` order,
/// as official's `DuckLakeCatalog::PlanInsert` plans it: with `sort_on_insert`
/// on, its sort sits below the inlining operator and orders every row; with
/// it off but inlining enabled, a sort above that operator orders only the
/// rows that reach Parquet (`inlined` false); otherwise nothing is sorted.
pub(crate) fn insert_sorts(sort_on_insert: bool, inlining_enabled: bool, inlined: bool) -> bool {
    sort_on_insert || (inlining_enabled && !inlined)
}

/// `batches` globally sorted by `sort_spec`
/// ([`crate::sort::sort_batches_by_spec`]), re-sliced to their own lengths so
/// file rollover sees the boundaries it would without the sort.
pub(crate) fn sort_insert_rows(
    batches: Vec<RecordBatch>,
    data_schema: &Schema,
    sort_spec: &crate::sort::SortSpec,
) -> Result<Vec<RecordBatch>> {
    let lengths: Vec<usize> = batches.iter().map(RecordBatch::num_rows).collect();
    let sorted = crate::sort::sort_batches_by_spec(batches, data_schema, Some(sort_spec))?;
    Ok(reslice_to_lengths(sorted, &lengths))
}

/// Split `batches` back into slices of `lengths` rows, in order.
///
/// A global sort returns one concatenated batch, but rollover is evaluated per batch,
/// so handing that single batch to a [`RollingFileWriter`] would emit one file of
/// unbounded size — losing rollover exactly where a sort order makes it most valuable.
/// `RecordBatch::slice` is a zero-copy view, so restoring the caller's boundaries costs
/// no data movement.
///
/// Returns the input untouched when it already matches `lengths` (no sort was applied)
/// or when the totals disagree, so a mismatch degrades to "write what we have" rather
/// than dropping or duplicating rows.
pub(crate) fn reslice_to_lengths(batches: Vec<RecordBatch>, lengths: &[usize]) -> Vec<RecordBatch> {
    let total: usize = lengths.iter().sum();
    if batches.len() != 1 || batches[0].num_rows() != total || lengths.len() <= 1 {
        return batches;
    }
    let combined = &batches[0];
    let mut out = Vec::with_capacity(lengths.len());
    let mut offset = 0usize;
    for len in lengths {
        if *len == 0 {
            continue;
        }
        out.push(combined.slice(offset, *len));
        offset += *len;
    }
    out
}

/// A local staging file a data file is written to.
type StagingFile = std::io::BufWriter<std::fs::File>;

/// How an [`OpenFile`] is encoded.
#[derive(Debug)]
enum OpenWriter {
    /// Batch by batch, on the writing thread.
    Sampled(Box<RowGroupSampledWriter<StagingFile>>),
    /// Row group by row group, encoded on a pool ([`crate::parallel_encode`]).
    RowGroups(Box<RowGroupAppender<StagingFile>>),
}

impl OpenWriter {
    fn into_inner(self) -> Result<StagingFile> {
        match self {
            Self::Sampled(writer) => writer.into_inner(),
            Self::RowGroups(writer) => writer.into_inner(),
        }
    }
}

/// One parquet file being written to local staging.
#[derive(Debug)]
struct OpenFile {
    writer: OpenWriter,
    temp: NamedTempFile,
    /// Path relative to the table directory (includes any Hive subpath).
    catalog_path: String,
    object_path: ObjectPath,
    row_count: i64,
    leaf_stats: crate::stats_collect::WrittenLeafStats,
}

/// A finished parquet whose footer is written and whose staging file is complete on
/// disk, awaiting upload.
///
/// Holds a [`tempfile::TempPath`], not a `NamedTempFile`: nothing touches the file
/// again until upload, so keeping a descriptor open would make a writer's open-fd count
/// grow with the TOTAL number of files it produced rather than staying bounded.
/// `TempPath` keeps the file on disk (still deleted on drop) with no descriptor held.
#[derive(Debug)]
struct StagedFile {
    temp: tempfile::TempPath,
    catalog_path: String,
    object_path: ObjectPath,
    row_count: i64,
    leaf_stats: crate::stats_collect::WrittenLeafStats,
}

/// Writes batches into a sequence of parquet files, starting a new one whenever the
/// current file reaches `target_file_size`.
///
/// The single home for rollover, used by both the buffered
/// [`DuckLakeTableWriter::write_rolled_files`] and the streaming session's
/// per-partition sink, so neither path can skip the check.
///
/// With a pool in its properties, row groups are encoded on the pool ahead of
/// the files ([`crate::parallel_encode`]) and appended in order to the file in
/// progress, which is finished as soon as one takes it past the target. A file
/// overshoots the target by at most one row group either way.
///
/// Synchronous, and does not upload: `write` returns finished [`StagedFile`]s
/// whenever a roll happens and leaves uploading to the caller, so the streaming
/// session keeps [`TableWriteSession::write_batch`] synchronous (handing files to
/// a background [`StagedUploads`]) while the buffered path awaits each upload.
#[derive(Debug)]
struct RollingFileWriter {
    table_key: String,
    rel_prefix: Option<String>,
    schema_with_ids: SchemaRef,
    /// Number of catalog data columns, for NaN-flag accumulation.
    data_column_count: usize,
    props: DataFileProperties,
    target_file_size: usize,
    open: Option<OpenFile>,
    /// Row groups being encoded on the pool of `props`, created by the first
    /// write; `None` without a pool.
    queue: Option<RowGroupQueue>,
    /// Catalog path to use for the FIRST file instead of minting a fresh name.
    ///
    /// A streaming session pre-computes its output path at `begin_write` and exposes it
    /// through [`TableWriteSession::file_path`]. Handing that path to the roller keeps
    /// that accessor accurate for the first (and, for a write below
    /// `target_file_size`, only) file, so rolling does not silently change what an
    /// existing caller observes. Taken on first use.
    first_catalog_path: Option<String>,
}

impl RollingFileWriter {
    fn new(
        table_key: String,
        rel_prefix: Option<String>,
        schema_with_ids: SchemaRef,
        data_column_count: usize,
        props: DataFileProperties,
        target_file_size: usize,
        first_catalog_path: Option<String>,
    ) -> Self {
        Self {
            first_catalog_path,
            table_key,
            rel_prefix,
            schema_with_ids,
            data_column_count,
            props,
            target_file_size,
            open: None,
            queue: None,
        }
    }

    /// Append `batch`, opening a file if none is in progress. Returns the
    /// finished [`StagedFile`]s, in order, of the files this batch pushed past
    /// `target_file_size`.
    ///
    /// Encoded on the writing thread, a file rolls at a batch boundary, so it
    /// holds a whole number of batches; it reports no size until its first
    /// row group is complete, so it never rolls before holding one (see
    /// [`crate::write_encoding`]). Encoded on a pool, a file rolls at a row
    /// group boundary, and the row groups of one batch can fill several
    /// files. Either way rows keep their order across files.
    ///
    /// `batch` must carry the table's data columns positionally; the field-id-tagged
    /// schema is re-imposed here.
    fn write(&mut self, batch: &RecordBatch) -> Result<Vec<StagedFile>> {
        let mut finished = Vec::new();
        if batch.num_rows() == 0 {
            return Ok(finished);
        }
        let batch_with_ids = apply_field_ids(batch, self.schema_with_ids.clone())?;
        if self.queue.is_none() {
            self.queue = RowGroupQueue::try_new(
                self.schema_with_ids.clone(),
                &self.props,
                self.data_column_count,
            )?;
        }
        if let Some(mut queue) = self.queue.take() {
            let pushed = queue.push(&batch_with_ids, &mut |group| {
                self.append_row_group(group, &mut finished)
            });
            self.queue = Some(queue);
            pushed?;
            return Ok(finished);
        }

        if self.open.is_none() {
            self.open = Some(self.open_file(false)?);
        }
        let open = self.open.as_mut().expect("file opened above");
        let OpenWriter::Sampled(writer) = &mut open.writer else {
            return Err(crate::error::DuckLakeError::Internal(
                "a file of encoded row groups was given a batch".to_string(),
            ));
        };
        open.leaf_stats
            .accumulate(&batch_with_ids, self.data_column_count);
        writer.write(&batch_with_ids)?;
        open.row_count += batch.num_rows() as i64;

        // Estimated encoded size = finished row groups + the in-progress one.
        // Strictly greater, matching official's parquet rotate predicate
        // (`FileSize() > file_size_bytes`), so a write landing exactly on the target
        // stays in one file.
        if writer.bytes_written() + writer.in_progress_size() > self.target_file_size {
            finished.push(finalize_open_file(self.open.take().expect("file open"))?);
        }
        Ok(finished)
    }

    /// Append an encoded row group to the file in progress, opening one if
    /// none is, and finish the file once the row group takes it past
    /// `target_file_size`, by the predicate [`Self::write`] uses.
    fn append_row_group(
        &mut self,
        group: EncodedRowGroup,
        finished: &mut Vec<StagedFile>,
    ) -> Result<()> {
        if self.open.is_none() {
            self.open = Some(self.open_file(true)?);
        }
        let open = self.open.as_mut().expect("file opened above");
        let OpenWriter::RowGroups(writer) = &mut open.writer else {
            return Err(crate::error::DuckLakeError::Internal(
                "a file of batches was given an encoded row group".to_string(),
            ));
        };
        let (rows, leaf_stats) = writer.append(group)?;
        open.row_count += rows as i64;
        open.leaf_stats.merge_ordered(&leaf_stats);
        if writer.bytes_written() > self.target_file_size {
            finished.push(finalize_open_file(self.open.take().expect("file open"))?);
        }
        Ok(())
    }

    /// Finish the trailing (or only) files, if any rows were written: every
    /// row group still encoding is appended first, which can roll files too.
    fn finish(&mut self) -> Result<Vec<StagedFile>> {
        let mut finished = Vec::new();
        if let Some(mut queue) = self.queue.take() {
            let drained = queue.finish(&mut |group| self.append_row_group(group, &mut finished));
            self.queue = Some(queue);
            drained?;
        }
        if let Some(open) = self.open.take() {
            finished.push(finalize_open_file(open)?);
        }
        Ok(finished)
    }

    /// Whether rows written since the last roll are yet to be finished: a file
    /// in progress, or row groups still encoding.
    fn has_open_file(&self) -> bool {
        self.open.is_some() || self.queue.as_ref().is_some_and(|q| !q.is_empty())
    }

    /// [`Self::fresh`], writing from one of `shares` equal shares of the
    /// write's encode budget, when it has one.
    fn fresh_sharing(&self, shares: usize) -> Self {
        let mut fresh = self.fresh();
        fresh.props.encode_memory = fresh
            .props
            .encode_memory
            .as_ref()
            .map(|budget| crate::parallel_encode::BudgetShare::of(budget, shares));
        fresh
    }

    /// A roller writing the same table with the same settings, with no file
    /// in progress, whose files are named afresh. It shares the pool.
    fn fresh(&self) -> Self {
        Self::new(
            self.table_key.clone(),
            self.rel_prefix.clone(),
            self.schema_with_ids.clone(),
            self.data_column_count,
            self.props.clone(),
            self.target_file_size,
            None,
        )
    }

    /// Open the next file, for encoded row groups when `row_groups` is set
    /// and for batches otherwise. Encoded on the writing thread, a file's
    /// encoding is chosen from its first row group; see
    /// [`crate::write_encoding`].
    fn open_file(&mut self, row_groups: bool) -> Result<OpenFile> {
        let catalog_path = match self.first_catalog_path.take() {
            Some(path) => path,
            None => {
                let file_name = format!("{}.parquet", Uuid::new_v4());
                match self.rel_prefix.as_deref() {
                    Some(prefix) if !prefix.is_empty() => format!("{prefix}/{file_name}"),
                    _ => file_name,
                }
            },
        };
        let object_path_str = join_paths(&self.table_key, &catalog_path)?;
        let object_path = ObjectPath::from(object_path_str.trim_start_matches('/'));
        let temp = NamedTempFile::new()?;
        let staging = std::io::BufWriter::new(temp.reopen()?);
        let writer = if row_groups {
            OpenWriter::RowGroups(Box::new(RowGroupAppender::try_new(
                staging,
                self.schema_with_ids.clone(),
                &self.props.props,
            )?))
        } else {
            OpenWriter::Sampled(Box::new(RowGroupSampledWriter::new(
                staging,
                self.schema_with_ids.clone(),
                self.props.clone(),
            )))
        };
        Ok(OpenFile {
            writer,
            temp,
            catalog_path,
            object_path,
            row_count: 0,
            leaf_stats: Default::default(),
        })
    }
}

/// Write the parquet footer and flush the staging file to disk, releasing its
/// descriptor. Synchronous, so a streaming write needs no await to roll a file.
#[tracing::instrument(name = "ducklake.finalize_open_file", level = "info", skip_all)]
fn finalize_open_file(file: OpenFile) -> Result<StagedFile> {
    let staged = file.writer.into_inner()?;
    // `into_inner` flushes the buffered footer bytes to the OS file; dropping the
    // returned handle closes that descriptor.
    staged
        .into_inner()
        .map_err(|e| crate::error::DuckLakeError::Io(e.into_error()))?;
    Ok(StagedFile {
        temp: file.temp.into_temp_path(),
        catalog_path: file.catalog_path,
        object_path: file.object_path,
        row_count: file.row_count,
        leaf_stats: file.leaf_stats,
    })
}

/// Upload a finished staging file and harvest its per-column stats, returning the
/// [`DataFileInfo`] for the catalog commit (relative path; the caller stamps any
/// partition).
///
/// On a COPY failure the multipart upload is aborted, so no partial object is left.
/// On a FLUSH failure it deliberately is not — `BufWriter::abort` panics once the
/// writer has been shut down — so a rejected or unacknowledged
/// `CompleteMultipartUpload` can leave the upload dangling for a bucket lifecycle
/// rule to reclaim. See [`stream_to_upload`].
#[tracing::instrument(name = "ducklake.upload_staged_file", level = "info", skip_all)]
async fn upload_staged_file(
    staged: StagedFile,
    object_store: &Arc<dyn ObjectStore>,
    column_ids: &[i64],
) -> Result<DataFileInfo> {
    // Reopen the staged file (its descriptor was released at finalize time).
    let mut file = std::fs::File::open(&staged.temp)?;
    let file_size = file.metadata()?.len() as i64;
    let footer_size = read_footer_size(&mut file)?;

    let local = tokio::fs::File::open(&staged.temp).await?;
    let mut reader = tokio::io::BufReader::new(local);
    let mut upload = ObjectBufWriter::new(Arc::clone(object_store), staged.object_path.clone());
    stream_to_upload(&mut reader, &mut upload).await?;

    let column_stats = crate::stats_collect::collect_own_written_column_stats(
        &staged.temp,
        column_ids,
        staged.row_count,
        &staged.leaf_stats,
    );
    Ok(
        DataFileInfo::new(&staged.catalog_path, file_size, staged.row_count)
            .with_footer_size(footer_size)
            .with_column_stats(column_stats),
    )
}

/// Hand `finished` files to `uploads` in order, or, with none, let the
/// uploads already waiting start.
fn stage_all(uploads: &mut StagedUploads, finished: Vec<StagedFile>) {
    if finished.is_empty() {
        uploads.advance();
    }
    for staged in finished {
        uploads.add(staged);
    }
}

/// How a streaming write session handles a partitioned target.
#[derive(Debug, Clone, Copy)]
enum StreamPartitionMode {
    /// Split rows across one file per partition (a [`PartitionSink`]).
    Split,
    /// Refuse: this entry point writes to a single file the caller chose (a custom
    /// path, or a file carrying embedded row lineage), which cannot also satisfy a
    /// partition spec. Errors with the entry point named, rather than letting the
    /// commit fail later with a partition-fence conflict that reads as a concurrent
    /// DDL change.
    Reject {
        entry_point: &'static str,
    },
}

/// Routes a streaming write's rows into one parquet file per partition.
///
/// Mirrors DuckDB's partitioned COPY sink (which is how official DuckLake writes a
/// partitioned table): keep a writer open per partition seen, and finalize the
/// least-recently-opened one when the number of open files would exceed `max_open`.
/// Unlike it, each partition's file also rolls at `target_file_size`; official
/// DuckLake does not rotate a partitioned insert (`rotate = false` in
/// `ducklake_insert.cpp`). All files produced are committed in ONE
/// snapshot, so a partitioned streaming write is as atomic as an unpartitioned one.
///
/// Each partition's file sequence is a [`RollingFileWriter`] — the same rollover
/// implementation the buffered path uses — so the two cannot drift. This sink differs
/// only in upload policy: `write_batch` must stay synchronous, so rolled and evicted
/// files are handed to a [`StagedUploads`], which uploads them in the background.
#[derive(Debug)]
struct PartitionSink {
    spec: crate::partition::PartitionWriteSpec,
    key_names: Vec<String>,
    /// Object-store key prefix of the table directory; Hive subpaths hang off it.
    table_key: String,
    /// Field-id-tagged schema every written batch carries.
    schema_with_ids: SchemaRef,
    props: DataFileProperties,
    target_file_size: usize,
    max_open: usize,
    hive_file_pattern: bool,
    /// One roller per partition with a file in progress, oldest first (eviction takes
    /// from the front). Paired with the partition values its files carry.
    open: Vec<(Vec<Option<String>>, RollingFileWriter)>,
    /// Uploads every finished partition file.
    uploads: StagedUploads,
    /// The partition values of each file handed to `uploads`, in the same order.
    staged_values: Vec<Vec<Option<String>>>,
    /// Set by the first write or close that failed. A failure can drop rows
    /// with no roller left to report it: an evicted partition's roller leaves
    /// `open` before its finish, which is where a row group that failed to
    /// encode on the pool surfaces. So every later write, close and finish
    /// refuses, and the write commits nothing.
    failed: bool,
    /// The encode budget of `props`, split over the partitions open.
    encode_split: Option<Arc<crate::parallel_encode::BudgetSplit>>,
}

impl PartitionSink {
    /// Split `batch` by partition and write each group to that partition's roller.
    fn write_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        self.check_not_failed()?;
        let written = self.write_batch_inner(batch);
        self.failed |= written.is_err();
        written
    }

    fn write_batch_inner(&mut self, batch: &RecordBatch) -> Result<()> {
        let batch_with_ids = apply_field_ids(batch, self.schema_with_ids.clone())?;
        let groups = crate::partition::split_batches_by_partition(
            &self.schema_with_ids,
            std::slice::from_ref(&batch_with_ids),
            &self.spec,
        )?;
        for (values, batches) in groups {
            for group_batch in batches {
                if group_batch.num_rows() == 0 {
                    continue;
                }
                self.write_group_batch(&values, &group_batch)?;
            }
        }
        Ok(())
    }

    /// Append one partition's rows to its roller, opening one (and evicting another
    /// partition's file if already at `max_open`) when this partition has none.
    fn write_group_batch(&mut self, values: &[Option<String>], batch: &RecordBatch) -> Result<()> {
        let index = match self.open.iter().position(|(v, _)| v == values) {
            Some(index) => index,
            None => {
                if self.open.len() >= self.max_open {
                    // Evict the least-recently-opened partition: finish its file so it
                    // is complete on disk, and start its upload. That partition
                    // simply gets another file if more of its rows arrive.
                    let (evicted_values, mut evicted) = self.open.remove(0);
                    for staged in evicted.finish()? {
                        self.stage(evicted_values.clone(), staged);
                    }
                }
                let rel = if self.hive_file_pattern {
                    crate::partition::hive_subpath(&self.key_names, values)
                } else {
                    String::new()
                };
                // Each open partition writes from an equal share of the
                // write's encode budget over the partitions open, so one
                // cannot spend another's room.
                let mut props = self.props.clone();
                props.encode_memory = self.encode_split.as_ref().map(|split| split.member());
                self.open.push((
                    values.to_vec(),
                    RollingFileWriter::new(
                        self.table_key.clone(),
                        if rel.is_empty() {
                            None
                        } else {
                            Some(rel)
                        },
                        self.schema_with_ids.clone(),
                        self.schema_with_ids.fields().len(),
                        props,
                        self.target_file_size,
                        None,
                    ),
                ));
                self.open.len() - 1
            },
        };

        let (partition_values, roller) = &mut self.open[index];
        let finished = roller.write(batch)?;
        if !finished.is_empty() {
            let partition_values = partition_values.clone();
            for staged in finished {
                self.stage(partition_values.clone(), staged);
            }
            // The roller rolled its file; drop it from `open` unless it already has
            // rows in progress, so the open-file cap counts real open files.
            if !self.open[index].1.has_open_file() {
                self.open.remove(index);
            }
        }
        Ok(())
    }

    /// [`Self::fresh`], writing from one of `shares` equal shares of the
    /// write's encode budget, split over its own open partitions.
    fn fresh_sharing(&self, shares: usize) -> Self {
        let mut fresh = self.fresh();
        fresh.props.encode_memory = fresh
            .props
            .encode_memory
            .as_ref()
            .map(|budget| crate::parallel_encode::BudgetShare::of(budget, shares));
        fresh.encode_split = fresh
            .props
            .encode_memory
            .clone()
            .map(crate::parallel_encode::BudgetSplit::new);
        fresh
    }

    /// A sink writing the same table with the same settings, with no file open
    /// and nothing staged.
    fn fresh(&self) -> Self {
        Self {
            encode_split: self
                .props
                .encode_memory
                .clone()
                .map(crate::parallel_encode::BudgetSplit::new),
            spec: self.spec.clone(),
            key_names: self.key_names.clone(),
            table_key: self.table_key.clone(),
            schema_with_ids: self.schema_with_ids.clone(),
            props: self.props.clone(),
            target_file_size: self.target_file_size,
            max_open: self.max_open,
            hive_file_pattern: self.hive_file_pattern,
            open: Vec::new(),
            uploads: self.uploads.fresh(),
            staged_values: Vec::new(),
            failed: false,
        }
    }

    /// Refuse to go on once an earlier write or close of this sink failed.
    fn check_not_failed(&self) -> Result<()> {
        if self.failed {
            return Err(crate::error::DuckLakeError::Internal(
                "an earlier write to this partitioned write's files failed".to_string(),
            ));
        }
        Ok(())
    }

    /// Finish every open file, staging it for upload; the uploads go on.
    fn close_open_files(&mut self) -> Result<()> {
        self.check_not_failed()?;
        let closed = self.close_open_files_inner();
        self.failed |= closed.is_err();
        closed
    }

    fn close_open_files_inner(&mut self) -> Result<()> {
        for (values, mut roller) in std::mem::take(&mut self.open) {
            for staged in roller.finish()? {
                self.stage(values.clone(), staged);
            }
        }
        Ok(())
    }

    /// Hand a finished file of the partition `values` to the uploads.
    fn stage(&mut self, values: Vec<Option<String>>, staged: StagedFile) {
        self.staged_values.push(values);
        self.uploads.add(staged);
    }

    /// Finish every open file and wait for every upload, returning the files to
    /// commit — each [`DataFileInfo`] stamped with its partition.
    ///
    /// Fails, and removes every file it already uploaded, once any write or close
    /// of this sink failed.
    async fn finish_uploads(&mut self) -> Result<UploadedFiles> {
        if let Err(error) = self.close_open_files() {
            for failure in self.uploads.remove_started().await {
                tracing::warn!(error = %failure, "failed to remove a data file of a failed write");
            }
            return Err(error);
        }
        let mut uploaded = self.uploads.finish().await?;
        // `zip` is positional and truncates silently; `finish` returns one info per
        // file handed in, in the same order `staged_values` was filled, which is
        // what makes this pairing sound. A mismatch would commit files under the
        // wrong partition or drop some, so it fails the write and removes the files.
        if uploaded.infos.len() != self.staged_values.len() {
            for failure in remove_objects(&self.uploads.object_store, uploaded.objects).await {
                tracing::warn!(error = %failure, "failed to remove a data file of a failed write");
            }
            return Err(crate::error::DuckLakeError::Internal(format!(
                "{} partition files were uploaded for {} staged",
                uploaded.infos.len(),
                self.staged_values.len()
            )));
        }
        uploaded.infos = std::mem::take(&mut self.staged_values)
            .into_iter()
            .zip(uploaded.infos)
            .map(|(values, info)| {
                let partition_values: Vec<(i32, Option<String>)> = values
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| (i as i32, v))
                    .collect();
                info.with_partition(self.spec.partition_id, partition_values)
            })
            .collect();
        Ok(uploaded)
    }
}

/// Uploads a streaming write's finished files while the write goes on, and hands
/// the commit their [`DataFileInfo`]s in write order.
///
/// A file starts uploading as soon as it is finished (rolled, evicted from the
/// open-partition set, or closed by `finish`), with at most `concurrency`
/// uploads in flight; later files wait on local disk. A local copy is removed
/// when its upload ends, so a writer that waits for room
/// ([`TableWriteSession::write_batch_async`]) holds at most `concurrency`
/// finished files on disk. Official DuckLake likewise writes files straight to
/// storage during the statement, and only the commit makes them visible.
///
/// Uploads run as tasks on the tokio runtime current when the first one
/// starts, so they progress while the caller encodes, even from a blocking
/// thread driving `write_batch`. With no runtime current, files wait for
/// [`Self::finish`].
///
/// Order is load-bearing: `register_data_files` assigns `row_id_start` from a
/// running counter, so results are kept by write position, never completion
/// order, as official assigns row ids in collection order.
///
/// Until [`Self::finish`] hands the objects to the commit, this owns them: a
/// failed upload, an abort or a drop removes every object it started (best
/// effort; a survivor is an unreferenced orphan). After the handover, the
/// session removes them if the commit fails with nothing committed, as official
/// does, but keeps them when a networked catalog's `COMMIT` fails with its
/// outcome unknown, where official removes them; see
/// [`commit_definitely_rolled_back`].
#[derive(Debug)]
struct StagedUploads {
    object_store: Arc<dyn ObjectStore>,
    column_ids: Arc<[i64]>,
    /// How many uploads may be in flight at once.
    concurrency: usize,
    /// Finished files not yet started, oldest first, with their write position.
    waiting: VecDeque<(usize, StagedFile)>,
    /// Started uploads not yet collected, with their write position.
    running: Vec<(usize, tokio::task::JoinHandle<Result<DataFileInfo>>)>,
    /// One entry per file handed in, by write position; filled as uploads finish.
    uploaded: Vec<Option<DataFileInfo>>,
    /// The object key of every upload started: what a cleanup removes.
    started: Vec<ObjectPath>,
    /// The first upload failure, until it is returned to the caller.
    failure: Option<crate::error::DuckLakeError>,
    /// Set by the first upload failure. Nothing starts after it: each upload carries
    /// the object store's own retry budget (minutes per request), so continuing to
    /// start uploads against a failing store turns an outage into an hours-long hang.
    failed: bool,
    /// The runtime the uploads run on; a drop schedules its cleanup there.
    runtime: Option<tokio::runtime::Handle>,
    /// Set once the uploaded objects belong to the commit, or have been removed.
    settled: bool,
}

/// The files a [`StagedUploads`] uploaded, ready to commit.
#[derive(Debug)]
struct UploadedFiles {
    /// One per file, in write order.
    infos: Vec<DataFileInfo>,
    /// The object key of every file, for the caller to remove if the commit is
    /// rejected.
    objects: Vec<ObjectPath>,
}

impl StagedUploads {
    fn new(object_store: Arc<dyn ObjectStore>, column_ids: &[i64], concurrency: usize) -> Self {
        Self {
            object_store,
            column_ids: column_ids.into(),
            concurrency: concurrency.max(1),
            waiting: VecDeque::new(),
            running: Vec::new(),
            uploaded: Vec::new(),
            started: Vec::new(),
            failure: None,
            failed: false,
            runtime: None,
            settled: false,
        }
    }

    /// Uploads to the same store, at the same concurrency, with nothing staged.
    fn fresh(&self) -> Self {
        Self::new(
            Arc::clone(&self.object_store),
            &self.column_ids,
            self.concurrency,
        )
    }

    /// Queue a finished file and start whatever uploads now fit. Never blocks.
    fn add(&mut self, staged: StagedFile) {
        self.waiting.push_back((self.uploaded.len(), staged));
        self.uploaded.push(None);
        self.advance();
    }

    /// Collect the uploads that have ended and start waiting files in their place.
    /// Never blocks.
    fn advance(&mut self) {
        self.collect_finished();
        self.start_waiting();
    }

    /// Return the upload failure observed since the last call, if any; once one has
    /// been returned, every later call fails too.
    fn check(&mut self) -> Result<()> {
        if let Some(error) = self.failure.take() {
            return Err(error);
        }
        if self.failed {
            return Err(crate::error::DuckLakeError::Internal(
                "an earlier data file upload in this write failed".to_string(),
            ));
        }
        Ok(())
    }

    fn start_waiting(&mut self) {
        if self.failed {
            return;
        }
        if self.runtime.is_none() {
            self.runtime = tokio::runtime::Handle::try_current().ok();
        }
        let Some(runtime) = &self.runtime else {
            return;
        };
        while self.running.len() < self.concurrency {
            let Some((position, staged)) = self.waiting.pop_front() else {
                break;
            };
            self.started.push(staged.object_path.clone());
            let object_store = Arc::clone(&self.object_store);
            let column_ids = Arc::clone(&self.column_ids);
            let upload =
                async move { upload_staged_file(staged, &object_store, &column_ids).await };
            let task = runtime.spawn(tracing::Instrument::in_current_span(upload));
            self.running.push((position, task));
        }
    }

    /// Record every upload that has already ended, without waiting.
    fn collect_finished(&mut self) {
        let mut index = 0;
        while index < self.running.len() {
            // `is_finished` makes the poll below ready, except that tokio's
            // cooperative budget can defer it; the task is then collected later.
            if self.running[index].1.is_finished()
                && let Some(outcome) = (&mut self.running[index].1).now_or_never()
            {
                let (position, _) = self.running.swap_remove(index);
                self.record(position, outcome);
                continue;
            }
            index += 1;
        }
    }

    /// Wait for whichever running upload ends first, and record it.
    async fn collect_next(&mut self) {
        if self.running.is_empty() {
            return;
        }
        let (outcome, index, _) =
            futures::future::select_all(self.running.iter_mut().map(|(_, task)| task)).await;
        let (position, _) = self.running.swap_remove(index);
        self.record(position, outcome);
    }

    fn record(
        &mut self,
        position: usize,
        outcome: std::result::Result<Result<DataFileInfo>, tokio::task::JoinError>,
    ) {
        let outcome = outcome.unwrap_or_else(|join| {
            Err(crate::error::DuckLakeError::Internal(format!(
                "data file upload task failed: {join}"
            )))
        });
        match outcome {
            Ok(info) => self.uploaded[position] = Some(info),
            Err(error) if !self.failed => {
                self.failed = true;
                self.failure = Some(error);
            },
            // Logged rather than dropped: several uploads can fail before the stop
            // takes effect, and a systemic cause (an expired credential, a store
            // that went away) shows as several failures of which only one is
            // returned.
            Err(error) => tracing::warn!(
                error = %error,
                file_index = position,
                "additional upload failure in the same write"
            ),
        }
    }

    /// Wait until no finished file is waiting for an upload slot: on return, at most
    /// `concurrency` finished files remain on local disk.
    async fn wait_for_room(&mut self) -> Result<()> {
        self.advance();
        self.check()?;
        while !self.waiting.is_empty() && !self.running.is_empty() {
            self.collect_next().await;
            self.advance();
            self.check()?;
        }
        Ok(())
    }

    /// Upload every file still waiting, and hand all of them to the commit in write
    /// order.
    ///
    /// On failure, uploads already in flight are awaited — dropping one
    /// mid-multipart strands upload state only a bucket lifecycle rule could
    /// reclaim — files not yet started are dropped, and every object started is
    /// removed. Paths whose upload failed are included: an upload that fails at its
    /// final `CompleteMultipartUpload` can still have created its object.
    #[tracing::instrument(
        name = "ducklake.upload_staged_files",
        level = "info",
        skip_all,
        fields(files = self.uploaded.len(), concurrency = self.concurrency)
    )]
    async fn finish(&mut self) -> Result<UploadedFiles> {
        loop {
            self.advance();
            if self.failed {
                break;
            }
            if self.running.is_empty() {
                if self.waiting.is_empty() {
                    break;
                }
                self.failed = true;
                self.failure = Some(crate::error::DuckLakeError::Internal(
                    "uploading data files requires a tokio runtime".to_string(),
                ));
                break;
            }
            self.collect_next().await;
        }
        if self.failed {
            let error = self.check().err().unwrap_or_else(|| {
                crate::error::DuckLakeError::Internal("a data file upload failed".to_string())
            });
            for failure in self.remove_started().await {
                tracing::warn!(error = %failure, "failed to remove a data file after an aborted upload");
            }
            return Err(error);
        }
        let mut infos = Vec::with_capacity(self.uploaded.len());
        for (position, info) in self.uploaded.drain(..).enumerate() {
            // Unreachable while the loop above only exits with every file recorded
            // or a failure set; checked anyway, because registering fewer files
            // than were written would lose rows with no error.
            let info = info.ok_or_else(|| {
                crate::error::DuckLakeError::Internal(format!(
                    "data file {position} was neither uploaded nor reported failed"
                ))
            })?;
            infos.push(info);
        }
        self.settled = true;
        Ok(UploadedFiles {
            infos,
            objects: std::mem::take(&mut self.started),
        })
    }

    /// Abandon every upload: drop the files not yet started, await the uploads in
    /// flight, then remove every object started. Returns the removals that failed.
    ///
    /// Cancel-safe: an upload leaves `running` only once it has ended, and
    /// `started` is cleared and `settled` set only once the removal has finished,
    /// so a drop part-way through still awaits the rest and removes everything.
    async fn remove_started(&mut self) -> Vec<String> {
        self.waiting.clear();
        while let Some((_, task)) = self.running.last_mut() {
            let _ = task.await;
            self.running.pop();
        }
        let failures = remove_objects(&self.object_store, self.started.clone()).await;
        self.started.clear();
        self.settled = true;
        failures
    }
}

impl Drop for StagedUploads {
    /// A write dropped before its uploads were committed or removed — the caller
    /// stopped after an error, or its future was cancelled — leaves objects no
    /// snapshot will reference. Removing them needs `await`, so it is scheduled on
    /// the runtime the uploads ran on; if that runtime has shut down, the removal
    /// never runs and the objects stay as orphans. [`TableWriteSession::abort`] is
    /// the form that finishes the removal before it returns. Files not yet started
    /// need nothing: their local copies are removed as they drop.
    fn drop(&mut self) {
        if self.settled || self.started.is_empty() {
            return;
        }
        let Some(runtime) = self.runtime.take() else {
            return;
        };
        let running = std::mem::take(&mut self.running);
        let started = std::mem::take(&mut self.started);
        let object_store = Arc::clone(&self.object_store);
        runtime.spawn(async move {
            for (_, task) in running {
                let _ = task.await;
            }
            for failure in remove_objects(&object_store, started).await {
                tracing::warn!(
                    error = %failure,
                    "failed to remove a data file of an abandoned write"
                );
            }
        });
    }
}

/// The object-store key of a catalog file path: relative to `table_key`, or
/// absolute.
fn object_key(table_key: &str, path: &str, path_is_relative: bool) -> Result<ObjectPath> {
    let path = if path_is_relative {
        join_paths(table_key, path)?
    } else {
        path.to_string()
    };
    Ok(ObjectPath::from(path.trim_start_matches('/')))
}

/// Remove `paths` from `object_store`, best effort, returning the removals that
/// failed. A path that is already gone counts as removed: a file whose upload never
/// started was never created.
///
/// `delete_stream`, not a loop of `delete`: its S3 implementation batches into
/// `DeleteObjects` and other backends run deletes concurrently. A sequential loop
/// costs one full retry budget per file precisely when the store is unhealthy.
pub(crate) async fn remove_objects(
    object_store: &Arc<dyn ObjectStore>,
    paths: Vec<ObjectPath>,
) -> Vec<String> {
    let mut failures = Vec::new();
    if paths.is_empty() {
        return failures;
    }
    let to_delete = futures::stream::iter(paths.into_iter().map(Ok));
    let mut deletions = object_store.delete_stream(to_delete.boxed());
    while let Some(outcome) = deletions.next().await {
        match outcome {
            Ok(_)
            | Err(object_store::Error::NotFound {
                ..
            }) => {},
            Err(error) => failures.push(error.to_string()),
        }
    }
    failures
}

/// Where one lane of a split write sends its rows: a rolling file sequence
/// or a partition sink, with its own uploads.
#[derive(Debug)]
enum LaneTarget {
    // Boxed, both: a lane moves between threads, and the writers are large.
    Rolling {
        roller: Box<RollingFileWriter>,
        uploads: Box<StagedUploads>,
    },
    Partitioned(Box<PartitionSink>),
}

impl LaneTarget {
    /// Write `batch` to the lane's files, starting the upload of any file it
    /// finishes. Returns an upload failure as soon as it is observed.
    fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        match self {
            Self::Rolling {
                roller,
                uploads,
            } => {
                stage_all(uploads, roller.write(batch)?);
                uploads.check()
            },
            Self::Partitioned(sink) => {
                sink.write_batch(batch)?;
                sink.uploads.advance();
                sink.uploads.check()
            },
        }
    }

    fn uploads_mut(&mut self) -> &mut StagedUploads {
        match self {
            Self::Rolling {
                uploads,
                ..
            } => uploads,
            Self::Partitioned(sink) => &mut sink.uploads,
        }
    }

    /// Finish the file in progress (or every open partition file) and stage
    /// it for upload. The uploads go on.
    fn close(&mut self) -> Result<()> {
        match self {
            Self::Rolling {
                roller,
                uploads,
            } => {
                stage_all(uploads, roller.finish()?);
                Ok(())
            },
            Self::Partitioned(sink) => sink.close_open_files(),
        }
    }

    /// Wait for every upload and hand over the files, in the order written,
    /// each stamped with its partition where the table has one.
    async fn finish(&mut self) -> Result<UploadedFiles> {
        match self {
            Self::Rolling {
                roller,
                uploads,
            } => {
                stage_all(uploads, roller.finish()?);
                uploads.finish().await
            },
            Self::Partitioned(sink) => sink.finish_uploads().await,
        }
    }
}

/// One of the parallel writers of a split [`TableWriteSession`]
/// ([`TableWriteSession::lanes`]).
///
/// A lane writes its own data files, with the session's settings, and
/// uploads them as it finishes them; it commits nothing. It can be moved to
/// another thread, so several lanes write at once. Hand it back to the
/// session it came from with [`TableWriteSession::join_lanes`]; the session's
/// commit then registers its files after those of every lane before it.
#[derive(Debug)]
pub struct WriteLane {
    /// The [`TableWriteSession::token`] of the session that split.
    session: u64,
    target: LaneTarget,
    schema_with_ids: SchemaRef,
    validation_schema: SchemaRef,
    rows: i64,
    /// Set while the write may still be inlined: the lane then holds its rows
    /// rather than writing them to Parquet.
    held: Option<LaneHeld>,
}

/// The rows a [`WriteLane`] holds while those of the whole split write
/// number at most the table's `data_inlining_row_limit`.
#[derive(Debug)]
struct LaneHeld {
    limit: usize,
    /// The rows held across the session and all its lanes.
    total: Arc<AtomicUsize>,
    batches: Vec<RecordBatch>,
}

impl WriteLane {
    /// Write `batch` to this lane's files, as [`TableWriteSession::write_batch`]
    /// writes to the session's.
    ///
    /// While the rows of the session and every lane together number at most
    /// the table's inlining limit, the lane holds `batch` instead; the batch
    /// that takes them past it writes what the lane holds to Parquet first, as
    /// official's insert passes a thread's inlined rows through once its
    /// threads together pass the limit (`ducklake_inline_data.cpp`).
    pub fn write_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        validate_batch_for(&self.schema_with_ids, &self.validation_schema, batch)?;
        let rows = batch.num_rows();
        if let Some(held) = &mut self.held {
            let total = held.total.fetch_add(rows, Ordering::SeqCst) + rows;
            if total <= held.limit {
                if rows > 0 {
                    held.batches.push(batch.clone());
                }
                self.rows += rows as i64;
                return Ok(());
            }
            for held in self.held.take().expect("checked above").batches {
                self.target.write(&held)?;
            }
        }
        self.target.write(batch)?;
        self.rows += rows as i64;
        Ok(())
    }

    /// [`Self::write_batch`], then wait until every finished file has started
    /// uploading, as [`TableWriteSession::write_batch_async`] does.
    pub async fn write_batch_async(&mut self, batch: &RecordBatch) -> Result<()> {
        self.write_batch(batch)?;
        self.target.uploads_mut().wait_for_room().await
    }

    /// Rows written to this lane.
    pub fn rows(&self) -> i64 {
        self.rows
    }
}

/// Streaming write session. Batches stream to local staging files. A rolling or
/// partitioned session uploads each file as soon as it is finished; a single-file
/// session uploads its one file in `finish()`. Nothing is committed before
/// `finish()`, which registers every file in one snapshot. A session dropped or
/// [aborted](Self::abort) without finishing removes its staging files and every
/// object it uploaded, and so does a `finish()` that fails with nothing committed.
/// A `COMMIT` on a networked catalog that fails with its outcome unknown keeps
/// them, where official DuckLake removes them, since the commit may have applied.
/// Top-level column IDs drive statistics and partitions, while recursive field
/// IDs drive catalog rows and Parquet metadata.
#[derive(Debug)]
pub struct TableWriteSession {
    metadata: Arc<dyn MetadataWriter>,
    /// The `data_inlining_row_limit` of the writer that began this session,
    /// applied by its commit where the catalog stores none.
    configured_inlining_limit: Option<usize>,
    /// The rows written so far while they number at most the table's
    /// `data_inlining_row_limit`; `None` once they exceed it (they are then in
    /// the Parquet output) or when the session cannot inline.
    inline_buffer: Option<InlineBuffer>,
    /// The sort order the held rows are inlined in: the table's, when the
    /// session began with `sort_on_insert` on
    /// ([`DuckLakeTableWriter::session_inline_sort`]).
    inline_sort: Option<crate::sort::SortSpec>,
    object_store: Arc<dyn ObjectStore>,
    object_path: ObjectPath,
    /// Object-store key of the table directory, which a relative delete-file path
    /// passed to [`Self::finish_with_deletes`] resolves against.
    table_key: String,
    /// Target identifiers threaded to `register_data_file`. Multicatalog Postgres
    /// writes the schema/table metadata at the commit (keyed by these names);
    /// single-catalog SQLite ignores them (it created them at begin).
    schema_name: String,
    table_name: String,
    snapshot_id: i64,
    /// Catalog head observed at `begin_write_transaction`; threaded to
    /// `register_data_file` so a `Replace` commit can abort if another writer
    /// published a newer generation of the table since this write began.
    base_snapshot_id: i64,
    /// Explicit table-state precondition supplied through [`TableWriteOptions`].
    expected_base_snapshot_id: Option<i64>,
    table_id: i64,
    /// Top-level Arrow column generation for this write. Threaded to the metadata
    /// writer at `finish()` so single-catalog backends can flatten and insert the
    /// recursive column rows with `field_ids` at the atomic commit.
    columns: Vec<ColumnDef>,
    column_ids: Vec<i64>,
    field_ids: Vec<i64>,
    schema_with_ids: SchemaRef,
    validation_schema: SchemaRef,
    /// Parquet writer streaming to the local staging file (`temp`). Batches are
    /// written to disk as they arrive rather than buffered in memory, so peak
    /// memory stays bounded by the parquet row-group size regardless of table
    /// size. The finished file is streamed to object storage in `finish()`.
    /// It also notes what the batches show of each Parquet leaf that the
    /// footer does not record exactly (NaN presence, DuckDB's string and blob
    /// bounds), for `collect_own_written_column_stats` at finish.
    writer: Option<DataFileWriter<std::io::BufWriter<std::fs::File>>>,
    /// Local staging file backing `writer`. Kept alive for the session; the
    /// finished parquet is uploaded from it and the file is removed on drop.
    temp: Option<NamedTempFile>,
    /// Path to register in catalog (may be relative filename or absolute path)
    catalog_path: String,
    /// Whether the catalog_path is relative to table path
    path_is_relative: bool,
    /// Replace vs Append; passed to `register_data_file` so the head advance and
    /// (for Replace) prior-generation retirement commit atomically with the file.
    mode: WriteMode,
    row_count: i64,
    /// Set when the target table is partitioned: batches are routed here, one file
    /// per partition, and `writer`/`temp` above stay `None`. `finish` then commits
    /// every file the sink produced in a single snapshot.
    partition_sink: Option<PartitionSink>,
    /// Set unless the session is single-file (see
    /// [`DuckLakeTableWriter::begin_write_single_file`]): batches are routed
    /// through this instead of the single `writer` above, starting a new file each
    /// time one reaches `target_file_size`, and `finish` commits them all in one
    /// snapshot. `None` for a single-file session.
    roller: Option<RollingFileWriter>,
    /// Uploads the files the roller finishes, as it finishes them.
    rolled: StagedUploads,
    /// Tells this session's lanes from another's: every [`WriteLane`] it
    /// hands out carries it.
    token: u64,
    /// Set by [`Self::lanes`]: the session itself takes no more rows.
    split: Option<Split>,
    commit_metadata: SnapshotCommitMetadata,
}

/// Source of [`TableWriteSession::token`].
static NEXT_SESSION_TOKEN: AtomicU64 = AtomicU64::new(0);

/// What a [`TableWriteSession`] split into lanes knows of them.
#[derive(Debug)]
struct Split {
    /// Lanes handed out by [`TableWriteSession::lanes`].
    issued: usize,
    /// Lanes handed back by [`TableWriteSession::join_lanes`], in join order:
    /// their rows come after the session's own, in that order.
    joined: Vec<JoinedLane>,
    /// Set when a [`TableWriteSession::join_lanes`] failed: the lanes it was
    /// handed are lost, so the write cannot commit.
    failed: bool,
    /// The rows the session and its lanes hold to inline, counted across all
    /// of them; `None` when the session could not inline when it split.
    held_rows: Option<Arc<AtomicUsize>>,
}

/// A lane handed back to its session.
#[derive(Debug)]
struct JoinedLane {
    target: LaneTarget,
    /// The lane's rows, while it holds them to inline ([`LaneHeld`]).
    held: Option<Vec<RecordBatch>>,
}

/// The rows a [`TableWriteSession`] holds while they number at most the
/// table's `data_inlining_row_limit`.
#[derive(Debug)]
struct InlineBuffer {
    limit: usize,
    rows: usize,
    batches: Vec<RecordBatch>,
}

impl TableWriteSession {
    /// Run `f`, this session's commit, with the limit of the writer that began
    /// it as the one it applies where the catalog stores none
    /// ([`crate::metadata_writer::with_inlining_limit`]).
    fn with_inlining_limit<T>(&self, f: impl FnOnce() -> T) -> T {
        crate::metadata_writer::with_inlining_limit(self.configured_inlining_limit, f)
    }

    /// Whether the rows written so far are still held to be committed inlined:
    /// they number at most the table's `data_inlining_row_limit` (see
    /// [`DuckLakeTableWriter::begin_write`]).
    ///
    /// A write split into lanes ([`Self::lanes`]) counts the rows of every
    /// lane with the session's own.
    pub fn is_inlining(&self) -> bool {
        let Some(buffer) = &self.inline_buffer else {
            return false;
        };
        match self
            .split
            .as_ref()
            .and_then(|split| split.held_rows.as_ref())
        {
            Some(held) => held.load(Ordering::SeqCst) <= buffer.limit,
            None => true,
        }
    }

    /// Write the held rows to the Parquet output, once they exceed the limit
    /// or cannot be inlined.
    fn spill_inline_buffer(&mut self) -> Result<()> {
        if let Some(buffer) = self.inline_buffer.take() {
            self.row_count -= buffer.rows as i64;
            for batch in &buffer.batches {
                self.write_to_files(batch)?;
            }
        }
        Ok(())
    }

    /// `batches`, the held rows a finish inlines, in the table's sort order
    /// when the session began with `sort_on_insert` on, as official's insert
    /// inlines them ([`insert_sorts`]).
    fn inline_order(&self, batches: Vec<RecordBatch>) -> Result<Vec<RecordBatch>> {
        match &self.inline_sort {
            Some(spec) => sort_insert_rows(batches, &self.validation_schema, spec),
            None => Ok(batches),
        }
    }

    /// Write every row the session and its joined lanes hold to inline to
    /// their Parquet output: the session's to its own files, each lane's to
    /// that lane's.
    fn spill_held_rows(&mut self) -> Result<()> {
        self.spill_inline_buffer()?;
        if let Some(split) = &mut self.split {
            for lane in &mut split.joined {
                for batch in lane.held.take().unwrap_or_default() {
                    lane.target.write(&batch)?;
                }
            }
        }
        Ok(())
    }

    /// The rows to commit inlined, in write order, when the write ends with
    /// rows but no more than the table's limit, of values the backend
    /// inlines; else `None`, every held row written to Parquet.
    ///
    /// A write split into lanes is counted whole, the session's rows and
    /// every lane's, as official's insert counts the rows of all its threads
    /// against the limit (`ducklake_inline_data.cpp`).
    fn take_inlinable_rows(&mut self) -> Result<Option<Vec<RecordBatch>>> {
        self.check_lanes_joined()?;
        let Some(buffer) = self.inline_buffer.as_ref() else {
            return Ok(None);
        };
        let lanes: &[JoinedLane] = self.split.as_ref().map_or(&[], |split| &split.joined);
        let mut rows = buffer.rows;
        let mut batches = buffer.batches.clone();
        let mut all_held = true;
        for lane in lanes {
            match &lane.held {
                Some(held) => {
                    rows += held.iter().map(RecordBatch::num_rows).sum::<usize>();
                    batches.extend(held.iter().cloned());
                },
                // The lane wrote its rows to Parquet: together they passed the limit.
                None => all_held = false,
            }
        }
        if all_held
            && rows > 0
            && rows <= buffer.limit
            && self.metadata.supports_data_inlining_values(&batches)
        {
            validate_not_null_batches(&self.validation_schema, &batches)?;
            self.inline_buffer = None;
            if let Some(split) = &mut self.split {
                for lane in &mut split.joined {
                    lane.held = None;
                }
            }
            return Ok(Some(batches));
        }
        self.spill_held_rows()?;
        Ok(None)
    }

    /// Refuse to commit a write split into lanes unless every lane was
    /// joined back, by joins that all succeeded.
    fn check_lanes_joined(&self) -> Result<()> {
        let Some(split) = &self.split else {
            return Ok(());
        };
        if split.failed {
            return Err(crate::error::DuckLakeError::InvalidConfig(
                "joining this write's lanes failed, so the write cannot commit".to_string(),
            ));
        }
        if split.joined.len() != split.issued {
            return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                "{} of this write's {} lanes were joined: every lane must be joined before \
                 the write commits",
                split.joined.len(),
                split.issued
            )));
        }
        Ok(())
    }

    // Keep the read plan's snapshot for source-scoped conflict checks without
    // enabling the broader table-generation precondition.
    pub(crate) const fn with_base_snapshot_id(mut self, snapshot_id: i64) -> Self {
        self.base_snapshot_id = snapshot_id;
        self
    }

    /// Applies snapshot metadata and an optional table-state precondition.
    #[must_use]
    pub fn with_options(mut self, options: &TableWriteOptions) -> Self {
        self.commit_metadata = options.commit_metadata.clone();
        if let Some(snapshot_id) = options.expected_base_snapshot_id {
            self.base_snapshot_id = snapshot_id;
        }
        self.expected_base_snapshot_id = options.expected_base_snapshot_id;
        self
    }

    /// Attaches metadata to the snapshot committed by this write.
    ///
    /// [`Self::finish`] returns an error when the configured metadata writer
    /// does not support non-empty commit metadata.
    #[must_use]
    pub fn with_commit_metadata(mut self, commit_metadata: SnapshotCommitMetadata) -> Self {
        self.commit_metadata = commit_metadata;
        self
    }

    /// Write `batch` to the session's current file.
    ///
    /// A rolling or partitioned session starts uploading each file as soon as it is
    /// finished, in the background on the current tokio runtime; nothing is committed
    /// until [`Self::finish`]. This call never waits for an upload, so when batches
    /// arrive faster than files upload, finished files queue on local disk. Use
    /// [`Self::write_batch_async`] to wait for room instead.
    ///
    /// Returns an upload failure as soon as it is observed. The session must then be
    /// dropped or [aborted](Self::abort), which removes what it uploaded.
    pub fn write_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        if self.split.is_some() {
            return Err(crate::error::DuckLakeError::InvalidConfig(
                "this write was split into lanes: write to the lanes".to_string(),
            ));
        }
        if self.inline_buffer.is_some() {
            self.validate_batch_schema(batch)?;
            let rows = batch.num_rows();
            let buffer = self.inline_buffer.as_mut().expect("checked above");
            if buffer.rows + rows <= buffer.limit {
                if rows > 0 {
                    buffer.rows += rows;
                    buffer.batches.push(batch.clone());
                    self.row_count += rows as i64;
                }
                return Ok(());
            }
            self.spill_inline_buffer()?;
        }
        self.write_to_files(batch)
    }

    /// Route `batch` to the session's Parquet output.
    fn write_to_files(&mut self, batch: &RecordBatch) -> Result<()> {
        // Rolling or partitioned target: validate up front so the shared borrow of
        // `self` that `validate_batch_schema` takes is released before the roller or
        // sink is borrowed mutably.
        if self.roller.is_some() || self.partition_sink.is_some() {
            self.validate_batch_schema(batch)?;
        }
        if let Some(roller) = &mut self.roller {
            let rows = batch.num_rows() as i64;
            // `roller` and `rolled` are distinct fields, so both can be borrowed here.
            stage_all(&mut self.rolled, roller.write(batch)?);
            self.row_count += rows;
            return self.rolled.check();
        }
        if let Some(sink) = &mut self.partition_sink {
            let rows = batch.num_rows() as i64;
            sink.write_batch(batch)?;
            sink.uploads.advance();
            self.row_count += rows;
            return sink.uploads.check();
        }
        if self.writer.is_none() {
            return Err(crate::error::DuckLakeError::Internal(
                "Writer already closed".to_string(),
            ));
        }
        self.validate_batch_schema(batch)?;

        let batch_with_ids = apply_field_ids(batch, self.schema_with_ids.clone())?;
        let writer = self.writer.as_mut().unwrap();
        writer.write(&batch_with_ids)?;
        self.row_count += batch.num_rows() as i64;
        Ok(())
    }

    /// Write `batch` like [`Self::write_batch`], then wait until every finished file
    /// has started uploading.
    ///
    /// That bounds local disk: a rolling session then holds at most
    /// `upload_concurrency` finished files plus the one being written, and a
    /// partitioned one at most `upload_concurrency` plus its open partition files
    /// (`max_open_partitions`) — however large the write. A single-file session
    /// uploads only at `finish`, so for it this is `write_batch`.
    pub async fn write_batch_async(&mut self, batch: &RecordBatch) -> Result<()> {
        self.write_batch(batch)?;
        if self.roller.is_some() {
            self.rolled.wait_for_room().await?;
        } else if let Some(sink) = &mut self.partition_sink {
            sink.uploads.wait_for_room().await?;
        }
        Ok(())
    }

    /// Split the rest of this write into lanes, which can write at once on
    /// different threads: `n` lanes (at least one) when the table is
    /// unpartitioned and its `per_thread_output` option reads `true`, and one
    /// lane otherwise. Each lane writes its own data files with this
    /// session's settings, and uploads them as it goes.
    ///
    /// Lanes are official DuckLake's per-thread output: with the table's
    /// `per_thread_output` on, official's insert into an unpartitioned table
    /// writes separate files on each thread, and with it off (the default)
    /// one output it all goes through. An insert into a partitioned table is
    /// a partitioned copy, which DuckDB never writes per thread whatever the
    /// option says, so a partitioned write always splits into one lane. The
    /// option is read here, table over schema over catalog-wide, as official
    /// reads it when it plans an insert, and only when `n` is over one and
    /// the table unpartitioned.
    ///
    /// The write is still one write: hand every lane back with
    /// [`Self::join_lanes`], and [`Self::finish`] commits every file in one
    /// snapshot, the session's own first, then each lane's in the order the
    /// lanes were joined. A write with a lane not joined back, or whose join
    /// failed, cannot commit. Rows get their row ids in that order, so a
    /// caller that gives lane `i` the `i`-th part of its input, and joins the
    /// lanes in order, numbers its rows as one writer would. Splitting only
    /// adds files: each lane fills its own, so a lane's last file can be
    /// smaller than the target size.
    ///
    /// Each lane runs its own uploads and holds its own open file: a write
    /// split into `n` lanes has up to `n` × `upload_concurrency` uploads in
    /// flight. The lanes share the session's `encode_parallelism` encoding
    /// threads, their memory budget and their count of row groups out
    /// ([`DuckLakeTableWriter::with_encode_parallelism`]); with an encode
    /// budget ([`DuckLakeWriteOptions::encode_memory`]), each lane writes
    /// from an equal share of it. A lane uploads in
    /// the background on the tokio runtime of the thread that writes to it; a
    /// lane written on a thread without one uploads its files only when the
    /// write finishes.
    ///
    /// After this the session takes no rows itself. The write is inlined as
    /// one write is: rows the session holds to inline stay held, each lane
    /// holds its rows while the rows of the session and every lane together
    /// number at most the table's inlining limit, and a write that ends there
    /// commits all of them inlined. A single-file session cannot split.
    pub fn lanes(&mut self, n: usize) -> Result<Vec<WriteLane>> {
        if self.split.is_some() {
            return Err(crate::error::DuckLakeError::InvalidConfig(
                "this write was already split into lanes".to_string(),
            ));
        }
        if self.roller.is_none() && self.partition_sink.is_none() {
            return Err(crate::error::DuckLakeError::Unsupported(
                "a write to one caller-determined file cannot be split into lanes".to_string(),
            ));
        }
        // Official sets `partition_output` on a partitioned insert, and
        // DuckDB's copy takes that path before `per_thread_output`; an
        // unpartitioned insert writes a file per thread only while the option
        // reads exactly `true` (`ducklake_insert.cpp`).
        let n = if n > 1
            && self.roller.is_some()
            && self
                .metadata
                .table_setting(&self.schema_name, &self.table_name, "per_thread_output")?
                .as_deref()
                == Some("true")
        {
            n
        } else {
            1
        };
        let held_rows = self
            .inline_buffer
            .as_ref()
            .map(|buffer| (buffer.limit, Arc::new(AtomicUsize::new(buffer.rows))));
        let mut lanes = Vec::with_capacity(n);
        for _ in 0..n {
            let target = match (&self.roller, &self.partition_sink) {
                (Some(roller), _) => LaneTarget::Rolling {
                    // Each lane writes from its share of the write's encode
                    // budget, so one cannot spend another's room.
                    roller: Box::new(roller.fresh_sharing(n)),
                    uploads: Box::new(self.rolled.fresh()),
                },
                (None, Some(sink)) => LaneTarget::Partitioned(Box::new(sink.fresh_sharing(n))),
                (None, None) => unreachable!("checked above"),
            };
            lanes.push(WriteLane {
                session: self.token,
                target,
                schema_with_ids: self.schema_with_ids.clone(),
                validation_schema: self.validation_schema.clone(),
                rows: 0,
                held: held_rows.as_ref().map(|(limit, total)| LaneHeld {
                    limit: *limit,
                    total: Arc::clone(total),
                    batches: Vec::new(),
                }),
            });
        }
        self.split = Some(Split {
            issued: n,
            joined: Vec::new(),
            failed: false,
            held_rows: held_rows.map(|(_, total)| total),
        });
        Ok(lanes)
    }

    /// Take back lanes of [`Self::lanes`], in the order their rows come in
    /// the write, finishing the file each has in progress. Their uploads go
    /// on; [`Self::finish`] waits for them. Called more than once, each call's
    /// lanes come after the last's.
    ///
    /// Refuses a lane of another session. A join that fails loses the lanes
    /// it was handed, so the write can then only be aborted or dropped: every
    /// finish refuses it.
    pub fn join_lanes(&mut self, lanes: Vec<WriteLane>) -> Result<()> {
        let token = self.token;
        let Some(split) = self.split.as_mut() else {
            return Err(crate::error::DuckLakeError::InvalidConfig(
                "lanes were joined to a write that was not split".to_string(),
            ));
        };
        let mut rows = 0;
        let joined = || -> Result<()> {
            for mut lane in lanes {
                if lane.session != token {
                    return Err(crate::error::DuckLakeError::InvalidConfig(
                        "a lane of another write was joined to this one".to_string(),
                    ));
                }
                lane.target.close()?;
                rows += lane.rows;
                split.joined.push(JoinedLane {
                    target: lane.target,
                    held: lane.held.map(|held| held.batches),
                });
            }
            Ok(())
        };
        let result = joined();
        if result.is_err() {
            split.failed = true;
        }
        self.row_count += rows;
        result
    }

    /// Upload the files this session wrote, then each joined lane's, and hand
    /// them over in that order. Takes the session's roller or partition sink.
    ///
    /// On a failure every file already handed over is removed; the lanes not
    /// yet finished stay in the session, whose drop or abort removes theirs.
    async fn finish_file_uploads(&mut self) -> Result<UploadedFiles> {
        let own = if let Some(mut roller) = self.roller.take() {
            match roller.finish() {
                Ok(finished) => {
                    stage_all(&mut self.rolled, finished);
                    self.rolled.finish().await
                },
                Err(e) => Err(e),
            }
        } else if let Some(mut sink) = self.partition_sink.take() {
            sink.finish_uploads().await
        } else {
            Ok(UploadedFiles {
                infos: Vec::new(),
                objects: Vec::new(),
            })
        };
        let mut out = own?;
        let Some(split) = &mut self.split else {
            return Ok(out);
        };
        for lane in &mut split.joined {
            match lane.target.finish().await {
                Ok(uploaded) => {
                    out.infos.extend(uploaded.infos);
                    out.objects.extend(uploaded.objects);
                },
                Err(e) => {
                    for failure in remove_objects(&self.object_store, out.objects).await {
                        tracing::warn!(error = %failure, "failed to remove a data file of a failed write");
                    }
                    return Err(e);
                },
            }
        }
        split.joined.clear();
        Ok(out)
    }

    /// Abandon the write without committing, and remove every file it already
    /// uploaded.
    ///
    /// Waits for the uploads in flight, so none lands after the removal. Dropping
    /// the session does the same in the background; this is the form to use when
    /// the caller needs the removal finished, or its failures reported.
    pub async fn abort(mut self) -> Result<()> {
        let mut failures = self.rolled.remove_started().await;
        if let Some(sink) = &mut self.partition_sink {
            failures.extend(sink.uploads.remove_started().await);
        }
        if let Some(split) = &mut self.split {
            for lane in &mut split.joined {
                failures.extend(lane.target.uploads_mut().remove_started().await);
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(crate::error::DuckLakeError::Internal(format!(
                "failed to remove uploaded data files: {}",
                failures.join("; ")
            )))
        }
    }

    fn validate_batch_schema(&self, batch: &RecordBatch) -> Result<()> {
        validate_batch_for(&self.schema_with_ids, &self.validation_schema, batch)
    }
}

/// Check `batch` against a write's field-id-tagged schema and its NOT NULL
/// constraints, as every batch a session or one of its lanes takes is checked.
fn validate_batch_for(
    schema_with_ids: &SchemaRef,
    validation_schema: &SchemaRef,
    batch: &RecordBatch,
) -> Result<()> {
    {
        let batch_schema = batch.schema();
        let expected_schema = schema_with_ids;

        if batch_schema.fields().len() != expected_schema.fields().len() {
            return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                "Schema mismatch: batch has {} columns, expected {}",
                batch_schema.fields().len(),
                expected_schema.fields().len()
            )));
        }

        for (i, (batch_field, expected_field)) in batch_schema
            .fields()
            .iter()
            .zip(expected_schema.fields().iter())
            .enumerate()
        {
            if !TableWriteSession::data_type_contains_ignoring_nested_names(
                expected_field.data_type(),
                batch_field.data_type(),
            ) {
                return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                    "Schema mismatch at column {}: batch has type {:?}, expected {:?}",
                    i,
                    batch_field.data_type(),
                    expected_field.data_type()
                )));
            }
        }
        validate_not_null_batches(validation_schema, std::slice::from_ref(batch))?;
        Ok(())
    }
}

impl TableWriteSession {
    fn data_type_contains_ignoring_nested_names(expected: &DataType, actual: &DataType) -> bool {
        match (expected, actual) {
            (DataType::List(expected), DataType::List(actual))
            | (DataType::LargeList(expected), DataType::LargeList(actual))
            | (DataType::ListView(expected), DataType::ListView(actual))
            | (DataType::LargeListView(expected), DataType::LargeListView(actual)) => {
                Self::field_contains_ignoring_name(expected, actual)
            },
            (
                DataType::FixedSizeList(expected, expected_size),
                DataType::FixedSizeList(actual, actual_size),
            ) => {
                expected_size == actual_size && Self::field_contains_ignoring_name(expected, actual)
            },
            (DataType::Map(expected, expected_sorted), DataType::Map(actual, actual_sorted)) => {
                expected_sorted == actual_sorted
                    && Self::field_contains_ignoring_name(expected, actual)
            },
            (DataType::Struct(expected), DataType::Struct(actual)) => {
                expected.len() == actual.len()
                    && expected
                        .iter()
                        .zip(actual.iter())
                        .all(|(expected, actual)| {
                            Self::field_contains_ignoring_name(expected, actual)
                        })
            },
            (
                DataType::Dictionary(expected_key, expected_value),
                DataType::Dictionary(actual_key, actual_value),
            ) => {
                Self::data_type_contains_ignoring_nested_names(expected_key, actual_key)
                    && Self::data_type_contains_ignoring_nested_names(expected_value, actual_value)
            },
            _ => expected.contains(actual),
        }
    }

    fn field_contains_ignoring_name(expected: &Field, actual: &Field) -> bool {
        Self::data_type_contains_ignoring_nested_names(expected.data_type(), actual.data_type())
            && expected.dict_is_ordered() == actual.dict_is_ordered()
            && (expected.is_nullable() || !actual.is_nullable())
            && actual.metadata().iter().all(|(key, value)| {
                expected
                    .metadata()
                    .get(key)
                    .is_some_and(|expected| expected == value)
            })
    }

    pub fn row_count(&self) -> i64 {
        self.row_count
    }

    pub fn snapshot_id(&self) -> i64 {
        self.snapshot_id
    }

    /// The object path this session writes to.
    ///
    /// For a partitioned session there is no single output file (one file per
    /// partition, plus rollovers), so this returns the table directory the partition
    /// subpaths hang off.
    pub fn file_path(&self) -> &str {
        self.object_path.as_ref()
    }

    #[tracing::instrument(name = "ducklake.write_session_finish", level = "info", skip_all)]
    pub async fn finish(mut self) -> Result<WriteResult> {
        if let Some(batches) = self.take_inlinable_rows()? {
            let batches = self.inline_order(batches)?;
            return self.commit_inlined(batches);
        }
        // Rolling or partitioned, with any lanes: upload every file this
        // session and its lanes produced, and commit them in ONE snapshot, so
        // a write of many files is as atomic as one of a single file.
        if self.roller.is_none() && self.partition_sink.is_none() && self.split.is_none() {
            return self.finish_single_file().await;
        }
        let uploaded = self.finish_file_uploads().await?;
        if uploaded.infos.is_empty() {
            // No rows arrived. Fall through to the single-file path, which
            // registers the 0-row marker a Replace needs to retire the prior
            // generation (and which is exempt from the partition fence).
            return self.finish_single_file().await;
        }
        let file_infos = uploaded.infos;
        let records_written: i64 = file_infos.iter().map(|f| f.record_count).sum();
        let committed = match self.with_inlining_limit(|| {
            self.metadata.register_data_files_with_commit_metadata(
                self.table_id,
                &self.schema_name,
                &self.table_name,
                self.snapshot_id,
                &file_infos,
                self.mode,
                self.base_snapshot_id,
                &self.columns,
                &self.field_ids,
                &self.commit_metadata,
                self.expected_base_snapshot_id,
            )
        }) {
            Ok(committed) => committed,
            Err(e) => {
                return Err(
                    release_after_failed_commit(&self.object_store, e, uploaded.objects).await,
                );
            },
        };
        Ok(WriteResult {
            snapshot_id: committed.snapshot_id,
            table_id: committed.table_id,
            schema_id: committed.schema_id,
            files_written: file_infos.len(),
            records_written,
        })
    }

    /// Commit the session's rows inlined, in one snapshot, as
    /// [`MetadataWriter::register_inlined_data`] stores them.
    fn commit_inlined(self, batches: Vec<RecordBatch>) -> Result<WriteResult> {
        let batches = crate::metadata_writer::materialize_null_columns(&batches, &self.columns)?;
        let committed = self.with_inlining_limit(|| {
            self.metadata.register_inlined_data(
                self.table_id,
                &self.schema_name,
                &self.table_name,
                self.snapshot_id,
                &batches,
                self.mode,
                self.base_snapshot_id,
                &self.columns,
                &self.field_ids,
                &self.commit_metadata,
                self.expected_base_snapshot_id,
            )
        })?;
        Ok(WriteResult {
            snapshot_id: committed.snapshot_id,
            table_id: committed.table_id,
            schema_id: committed.schema_id,
            files_written: 0,
            records_written: self.row_count,
        })
    }

    /// Commit the session's rows inlined together with `deletes`, the
    /// positional deletes of [`Self::finish_with_deletes`], in one snapshot.
    async fn commit_inlined_with_deletes(
        self,
        batches: Vec<RecordBatch>,
        deletes: &[DeleteFileEntry],
        delete_objects: Vec<ObjectPath>,
    ) -> Result<WriteResult> {
        let write = StagedTableWrite {
            table_id: self.table_id,
            schema_name: self.schema_name.clone(),
            table_name: self.table_name.clone(),
            base_snapshot_id: self.base_snapshot_id,
            mode: self.mode,
            columns: self.columns.clone(),
            column_ids: self.field_ids.clone(),
            data: StagedTableData::Inlined(batches),
            snapshot_id_columns: Vec::new(),
            positional_deletes: deletes.to_vec(),
            rewritten_deletes: Vec::new(),
            inlined_deletes: Vec::new(),
            inlined_row_ids: None,
            inserted_files: Vec::new(),
            inlined_file_deletes: Vec::new(),
            dropped_files: Vec::new(),
            inlined_flush: false,
            exclusive: false,
        }
        .with_materialized_nulls()?;
        let committed = self.with_inlining_limit(|| {
            self.metadata.commit_multi_table(
                std::slice::from_ref(&write),
                &self.commit_metadata,
                self.expected_base_snapshot_id,
            )
        });
        let committed = match committed {
            Ok(committed) => committed,
            Err(e) => {
                return Err(
                    release_after_failed_commit(&self.object_store, e, delete_objects).await,
                );
            },
        };
        let table = committed.tables.first().ok_or_else(|| {
            crate::error::DuckLakeError::Internal(
                "multi-table commit returned no table ids for one stage".to_string(),
            )
        })?;
        Ok(WriteResult {
            snapshot_id: committed.snapshot_id,
            table_id: table.table_id,
            schema_id: table.schema_id,
            files_written: 0,
            records_written: self.row_count,
        })
    }

    /// Commit this session's single staged file (the unpartitioned path, and the
    /// 0-row truncate marker of a partitioned Replace).
    async fn finish_single_file(mut self) -> Result<WriteResult> {
        let (file_info, object) = self.upload_staged().await?;
        // register_data_file returns the ids actually committed (snapshot id
        // assigned at commit; real schema/table ids, which may differ from the
        // begin-time reservations under a concurrent create). Report those.
        let committed = match self.with_inlining_limit(|| {
            self.metadata.register_data_file_with_commit_metadata(
                self.table_id,
                &self.schema_name,
                &self.table_name,
                self.snapshot_id,
                &file_info,
                self.mode,
                self.base_snapshot_id,
                &self.columns,
                &self.field_ids,
                &self.commit_metadata,
                self.expected_base_snapshot_id,
            )
        }) {
            Ok(committed) => committed,
            Err(e) => {
                return Err(release_after_failed_commit(&self.object_store, e, vec![object]).await);
            },
        };

        Ok(WriteResult {
            snapshot_id: committed.snapshot_id,
            table_id: committed.table_id,
            schema_id: committed.schema_id,
            files_written: 1,
            records_written: self.row_count,
        })
    }

    /// Like [`finish`](Self::finish), but atomically applies positional
    /// `deletes` to existing data files in the SAME snapshot as this append —
    /// the commit behind an update/upsert (supersede rows and insert their new
    /// versions in one snapshot). The caller resolves the positions and writes
    /// each delete file (see [`DuckLakeTableWriter::write_delete_file`]) before
    /// calling this; `deletes` may be empty, which delegates to
    /// [`finish`](Self::finish).
    ///
    /// A rolling or partitioned session may have produced several appended files;
    /// all of them commit in the same snapshot as the deletes.
    ///
    /// The session takes ownership of the delete files: if this call fails with
    /// nothing committed, they are removed with the appended files, as official
    /// DuckLake removes a failed transaction's delete files. Only a `COMMIT` whose
    /// outcome is unknown (`DuckLakeError::CommitOutcomeUnknown`) keeps them.
    pub async fn finish_with_deletes(mut self, deletes: &[DeleteFileEntry]) -> Result<WriteResult> {
        // No deletes means this IS a plain append, so take the ordinary commit path
        // and make the documented equivalence literal. This matters beyond
        // tidiness: the delete-carrying commit is implemented only by the backends
        // that support positional deletes, whereas `finish` reaches
        // `register_data_file`/`register_data_files`, which every backend
        // implements. Routing an empty-delete finish through the delete commit
        // would therefore fail as unsupported on a backend that can commit the
        // append perfectly well — and only after uploading, leaving orphaned
        // objects behind.
        if deletes.is_empty() {
            return self.finish().await;
        }
        let delete_objects = deletes
            .iter()
            .map(|entry| {
                object_key(
                    &self.table_key,
                    &entry.delete.path,
                    entry.delete.path_is_relative,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        // Reject an unsupported combination before uploading anything more. A
        // rolling or partitioned session has already uploaded the files it
        // finished, so remove those and the delete files rather than leave them as
        // orphans.
        if let Err(error) = validate_delete_entries(self.mode, deletes) {
            let object_store = Arc::clone(&self.object_store);
            if let Err(cleanup) = self.abort().await {
                tracing::warn!(error = %cleanup, "failed to remove the files of a rejected write");
            }
            for failure in remove_objects(&object_store, delete_objects).await {
                tracing::warn!(error = %failure, "failed to remove a delete file of a rejected write");
            }
            return Err(error);
        }
        match self
            .take_inlinable_rows()
            .and_then(|rows| rows.map(|batches| self.inline_order(batches)).transpose())
        {
            Ok(Some(batches)) => {
                return self
                    .commit_inlined_with_deletes(batches, deletes, delete_objects)
                    .await;
            },
            Ok(None) => {},
            Err(error) => {
                for failure in remove_objects(&self.object_store, delete_objects).await {
                    tracing::warn!(error = %failure, "failed to remove a delete file of a failed write");
                }
                return Err(error);
            },
        }
        // Every failure from here on commits nothing, except a `COMMIT` whose
        // outcome is unknown; the delete files are removed with the appended ones.
        let (file_infos, mut objects) = match self.finish_appended().await {
            Ok(appended) => appended,
            Err(error) => {
                for failure in remove_objects(&self.object_store, delete_objects).await {
                    tracing::warn!(error = %failure, "failed to remove a delete file of a failed write");
                }
                return Err(error);
            },
        };
        objects.extend(delete_objects);
        let records_written: i64 = file_infos.iter().map(|f| f.record_count).sum();
        // One appended file goes through the single-file commit, so a backend that
        // implements only that form keeps working; N>1 needs the multi-file commit.
        let committed = self.with_inlining_limit(|| match file_infos.as_slice() {
            [file_info] => self
                .metadata
                .register_data_file_with_deletes_and_commit_metadata(
                    self.table_id,
                    &self.schema_name,
                    &self.table_name,
                    self.snapshot_id,
                    file_info,
                    deletes,
                    self.mode,
                    self.base_snapshot_id,
                    &self.columns,
                    &self.field_ids,
                    &self.commit_metadata,
                    self.expected_base_snapshot_id,
                ),
            file_infos => self
                .metadata
                .register_data_files_with_deletes_and_commit_metadata(
                    self.table_id,
                    &self.schema_name,
                    &self.table_name,
                    self.snapshot_id,
                    file_infos,
                    deletes,
                    self.mode,
                    self.base_snapshot_id,
                    &self.columns,
                    &self.field_ids,
                    &self.commit_metadata,
                    self.expected_base_snapshot_id,
                ),
        });
        let committed = match committed {
            Ok(committed) => committed,
            Err(e) => return Err(release_after_failed_commit(&self.object_store, e, objects).await),
        };
        Ok(WriteResult {
            snapshot_id: committed.snapshot_id,
            table_id: committed.table_id,
            schema_id: committed.schema_id,
            files_written: file_infos.len(),
            records_written,
        })
    }

    /// Finish and upload every appended file, returning each one's
    /// [`DataFileInfo`] and object key. A session with no rows yields the 0-row
    /// single file, whose marker is what carries a Replace truncation.
    async fn finish_appended(&mut self) -> Result<(Vec<DataFileInfo>, Vec<ObjectPath>)> {
        self.check_lanes_joined()?;
        self.spill_held_rows()?;
        if self.split.is_some() {
            let uploaded = self.finish_file_uploads().await?;
            if !uploaded.infos.is_empty() {
                return Ok((uploaded.infos, uploaded.objects));
            }
            // No rows arrived: the 0-row marker carries a Replace truncation.
            let (info, object) = self.upload_staged().await?;
            return Ok((vec![info], vec![object]));
        }
        Ok(if let Some(mut sink) = self.partition_sink.take() {
            let uploaded = sink.finish_uploads().await?;
            if uploaded.infos.is_empty() {
                // No rows reached any partition. Fall through to the single-file
                // path, whose 0-row marker is what carries a Replace truncation
                // (and is exempt from the partition fence).
                let (info, object) = self.upload_staged().await?;
                (vec![info], vec![object])
            } else {
                (uploaded.infos, uploaded.objects)
            }
        } else if let Some(mut roller) = self.roller.take() {
            // `finish` writes the last file's parquet footer locally.
            stage_all(&mut self.rolled, roller.finish()?);
            let uploaded = self.rolled.finish().await?;
            if uploaded.infos.is_empty() {
                // No rows arrived. Fall through to the single-file path, whose
                // 0-row marker is what carries a Replace truncation (and is exempt
                // from the partition fence) — same behaviour as a non-rolling
                // session.
                let (info, object) = self.upload_staged().await?;
                (vec![info], vec![object])
            } else {
                (uploaded.infos, uploaded.objects)
            }
        } else {
            let (info, object) = self.upload_staged().await?;
            (vec![info], vec![object])
        })
    }

    /// The session's rows as one staged write's data, without committing
    /// them: inlined when the session still holds them
    /// ([`Self::is_inlining`]), else its uploaded files. The caller commits
    /// them together with other changes and owns the files' removal from then
    /// on. `None` when the session holds no rows.
    pub(crate) async fn finish_staged(mut self) -> Result<Option<StagedTableData>> {
        if let Some(batches) = self.take_inlinable_rows()? {
            return Ok(Some(StagedTableData::Inlined(batches)));
        }
        if self.row_count == 0 {
            self.abort().await?;
            return Ok(None);
        }
        Ok(Some(StagedTableData::Files(
            self.finish_appended().await?.0,
        )))
    }

    /// Upload the files this session wrote without committing them, for a
    /// caller that commits them together with other changes in one staged
    /// write, and that owns their removal from then on.
    pub(crate) async fn finish_files(mut self) -> Result<Vec<DataFileInfo>> {
        Ok(self.finish_appended().await?.0)
    }

    /// Finalise + upload the staged parquet and return its [`DataFileInfo`] and
    /// object key, leaving the metadata commit to the caller. Shared by
    /// [`finish`](Self::finish) and [`finish_with_deletes`](Self::finish_with_deletes).
    #[tracing::instrument(name = "ducklake.upload_staged", level = "info", skip_all)]
    async fn upload_staged(&mut self) -> Result<(DataFileInfo, ObjectPath)> {
        let writer = self.writer.take().ok_or_else(|| {
            crate::error::DuckLakeError::Internal("Writer already closed".to_string())
        })?;
        let temp = self.temp.take().ok_or_else(|| {
            crate::error::DuckLakeError::Internal("Writer already closed".to_string())
        })?;

        // Finalise the parquet footer, then unwrap the `BufWriter` (its
        // `into_inner` flushes any buffered footer bytes to the OS file) so the
        // staging file on disk is the complete parquet.
        let (staged, leaf_stats) = writer.into_inner()?;
        let mut file = staged
            .into_inner()
            .map_err(|e| crate::error::DuckLakeError::Io(e.into_error()))?;

        let file_size = file.metadata()?.len() as i64;
        let footer_size = read_footer_size(&mut file)?;

        // Stream the staged file to object storage. `BufWriter` chunks the
        // payload and switches to a multipart upload for large files, so there
        // is no 5 GiB single-PUT ceiling and memory stays bounded. A failure at
        // the final `CompleteMultipartUpload` can still have created the object,
        // so it is removed.
        let local = tokio::fs::File::open(temp.path()).await?;
        let mut reader = tokio::io::BufReader::new(local);
        let mut upload =
            ObjectBufWriter::new(Arc::clone(&self.object_store), self.object_path.clone());
        if let Err(error) = stream_to_upload(&mut reader, &mut upload).await {
            for failure in remove_objects(&self.object_store, vec![self.object_path.clone()]).await
            {
                tracing::warn!(error = %failure, "failed to remove a data file after a failed upload");
            }
            return Err(error.into());
        }

        // Harvest per-column statistics from the parquet footer we just wrote
        // (mirrors DuckLake reading its writer's WRITTEN_FILE_STATISTICS) and
        // attach them for the catalog commit. Best-effort: on failure the file
        // is registered without stats, which is spec-safe.
        let column_stats = crate::stats_collect::collect_own_written_column_stats(
            temp.path(),
            &self.column_ids,
            self.row_count,
            &leaf_stats,
        );

        let mut file_info = DataFileInfo::new(&self.catalog_path, file_size, self.row_count)
            .with_footer_size(footer_size)
            .with_column_stats(column_stats);
        if !self.path_is_relative {
            file_info = file_info.with_absolute_path();
        }
        Ok((file_info, self.object_path.clone()))
    }
}

// Drop deletes the staging files, and each `StagedUploads` removes the objects
// it uploaded, so a session abandoned before `finish()` leaves nothing behind.

/// Stream a finished local parquet file to object storage and finalise the
/// upload. `BufWriter` switches to a multipart upload once the payload exceeds
/// its buffer, so files larger than the object store's single-PUT limit (5 GiB
/// on S3) upload fine and memory stays bounded.
async fn stream_to_upload<R>(reader: &mut R, upload: &mut ObjectBufWriter) -> std::io::Result<()>
where
    R: tokio::io::AsyncRead + Unpin + ?Sized,
{
    // The abort decision lives here rather than at each call site, because only ONE
    // of the two failure modes may be aborted and getting it wrong is a panic, not a
    // wrong result: `BufWriter::abort` panics if the writer has already been shut
    // down, and a failing `shutdown` leaves it in exactly that state. So aborting
    // after a flush failure turns a recoverable upload error into a panicking task.
    // Aborting after a copy failure is both safe and necessary — it releases the
    // multipart upload instead of stranding it.
    if let Err(e) = tokio::io::copy(reader, upload).await {
        let _ = upload.abort().await;
        return Err(e);
    }
    upload.shutdown().await
}

/// Read the Parquet Thrift metadata length from the tail of a finished file.
/// The 8-byte length-and-magic trailer is excluded. Stored as the nullable
/// `footer_size` hint in the catalog; readers fall back to a standard footer
/// read when it is absent.
fn read_footer_size(file: &mut std::fs::File) -> Result<i64> {
    let len = file.metadata()?.len();
    if len < 8 {
        return Err(crate::error::DuckLakeError::Internal(
            "Invalid Parquet file: too small".to_string(),
        ));
    }
    file.seek(SeekFrom::End(-8))?;
    let mut tail = [0u8; 8];
    file.read_exact(&mut tail)?;
    calculate_footer_size_from_bytes(&tail)
}

fn arrow_schema_to_column_defs(schema: &Schema) -> Result<Vec<ColumnDef>> {
    schema
        .fields()
        .iter()
        .map(|field| ColumnDef::from_arrow(field.name(), field.data_type(), field.is_nullable()))
        .collect()
}

pub(crate) fn validate_not_null_batches(
    target_schema: &Schema,
    batches: &[RecordBatch],
) -> Result<()> {
    for batch in batches {
        if batch.num_columns() < target_schema.fields().len() {
            return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                "Schema mismatch: batch has {} columns, expected at least {}",
                batch.num_columns(),
                target_schema.fields().len()
            )));
        }

        for (field, array) in target_schema.fields().iter().zip(batch.columns()) {
            // `logical_null_count`: an Arrow `Null` array holds only NULLs but
            // reports no physical null buffer.
            if !field.is_nullable() && array.logical_null_count() > 0 {
                return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                    "NOT NULL constraint failed: {}",
                    field.name()
                )));
            }
        }
    }
    Ok(())
}

fn build_schema_with_field_ids(schema: &Schema, column_ids: &[i64]) -> Result<Schema> {
    fn with_field_id(field: &Field, column_ids: &[i64], next_id: &mut usize) -> Result<Field> {
        let field_id = column_ids.get(*next_id).copied().ok_or_else(|| {
            crate::error::DuckLakeError::Internal(format!(
                "Missing field id for Arrow field '{}' at recursive position {}",
                field.name(),
                *next_id,
            ))
        })?;
        *next_id += 1;
        let data_type = match field.data_type() {
            DataType::List(child) => DataType::List(Arc::new(
                with_field_id(child, column_ids, next_id)?.with_name("element"),
            )),
            DataType::LargeList(child) => DataType::LargeList(Arc::new(
                with_field_id(child, column_ids, next_id)?.with_name("element"),
            )),
            DataType::FixedSizeList(child, size) => DataType::FixedSizeList(
                Arc::new(with_field_id(child, column_ids, next_id)?.with_name("element")),
                *size,
            ),
            DataType::Struct(children) => DataType::Struct(
                children
                    .iter()
                    .map(|child| with_field_id(child, column_ids, next_id).map(Arc::new))
                    .collect::<Result<Vec<_>>>()?
                    .into(),
            ),
            DataType::Map(entries, sorted) => {
                let DataType::Struct(children) = entries.data_type() else {
                    return Err(crate::error::DuckLakeError::InvalidConfig(
                        "Arrow map entries must be a struct".to_string(),
                    ));
                };
                let entries_type = DataType::Struct(
                    children
                        .iter()
                        .map(|child| with_field_id(child, column_ids, next_id).map(Arc::new))
                        .collect::<Result<Vec<_>>>()?
                        .into(),
                );
                DataType::Map(
                    Arc::new(
                        Field::new("key_value", entries_type, entries.is_nullable())
                            .with_metadata(entries.metadata().clone()),
                    ),
                    *sorted,
                )
            },
            data_type => data_type.clone(),
        };
        let mut metadata = field.metadata().clone();
        metadata.insert("PARQUET:field_id".to_string(), field_id.to_string());
        Ok(Field::new(field.name(), data_type, field.is_nullable()).with_metadata(metadata))
    }

    let mut next_id = 0;
    let fields = schema
        .fields()
        .iter()
        .map(|field| with_field_id(field, column_ids, &mut next_id))
        .collect::<Result<Vec<_>>>()?;
    if next_id != column_ids.len() {
        return Err(crate::error::DuckLakeError::Internal(format!(
            "Field id count {} exceeds Arrow schema node count {next_id}",
            column_ids.len(),
        )));
    }

    Ok(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

fn apply_field_ids(batch: &RecordBatch, schema: SchemaRef) -> Result<RecordBatch> {
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| {
            crate::column_rename::array_with_data_type(column, field.data_type())
                .map_err(crate::error::DuckLakeError::Arrow)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(crate::column_rename::record_batch_with_schema(
        schema, columns,
    )?)
}

fn calculate_footer_size_from_bytes(buffer: &[u8]) -> Result<i64> {
    if buffer.len() < 8 {
        return Err(crate::error::DuckLakeError::Internal(
            "Invalid Parquet file: too small".to_string(),
        ));
    }

    let footer_bytes = &buffer[buffer.len() - 8..];

    if &footer_bytes[4..8] != b"PAR1" {
        return Err(crate::error::DuckLakeError::Internal(
            "Invalid Parquet file: missing PAR1 magic".to_string(),
        ));
    }

    let metadata_len =
        u32::from_le_bytes([footer_bytes[0], footer_bytes[1], footer_bytes[2], footer_bytes[3]]);
    Ok(i64::from(metadata_len))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writing a delete file holds a part of its rows' paths at a time, not
    /// one per row: 2M deletions of a data file with a 200-byte path peak
    /// well under the 400 MB a path per row takes. Guards against building
    /// the `file_path` column of every row at once.
    #[test]
    fn a_delete_file_holds_a_part_of_its_paths() {
        let positions: Vec<i64> = (0..2_000_000).collect();
        let path = "p".repeat(200);
        let schema = delete_file_schema();
        let (written, measured) = crate::test_alloc::measure(|| {
            let writer = ArrowWriter::try_new(std::io::sink(), Arc::clone(&schema), None).unwrap();
            write_delete_rows(
                writer,
                &schema,
                &path,
                &positions,
                None,
                DELETE_FILE_PATH_ROWS,
            )
        });
        written.unwrap();
        assert!(
            measured.peak < 64 << 20,
            "writing the delete file held {} bytes",
            measured.peak
        );
    }

    /// A delete file written with its paths built a part at a time is byte
    /// for byte the file `ArrowWriter` writes of one batch, under the
    /// properties the writer gives a delete file (its Parquet version and
    /// compression, no dictionary of positions) at both versions: of no row,
    /// of a row count off every page and part boundary, and across row
    /// groups, with and without snapshots. Guards against the parts moving a
    /// page or row group boundary, or an encoding.
    #[test]
    fn a_delete_file_written_in_parts_is_the_one_batch_file() {
        let path = "main/t/ducklake-0193b7a4-0000-7000-8000-000000000000.parquet";
        for rows in [0, 70_001, 1_200_000] {
            let positions: Vec<i64> = (0..rows).map(|row| row * 3 + 1).collect();
            let snapshots: Vec<i64> = (0..rows).map(|row| 7 + row % 5).collect();
            for version in [WriterVersion::PARQUET_2_0, WriterVersion::PARQUET_1_0] {
                for compression in [
                    Compression::ZSTD(Default::default()),
                    Compression::SNAPPY,
                    Compression::UNCOMPRESSED,
                ] {
                    for snapshots in [None, Some(snapshots.as_slice())] {
                        let mut fields: Vec<Field> = delete_file_schema()
                            .fields()
                            .iter()
                            .map(|field| field.as_ref().clone())
                            .collect();
                        if snapshots.is_some() {
                            fields.push(embedded_snapshot_id_field());
                        }
                        let schema: SchemaRef = Arc::new(Schema::new(fields));
                        // As `write_delete_file_inner` builds them.
                        let props = || {
                            WriterProperties::builder()
                                .set_writer_version(version)
                                .set_compression(compression)
                                .set_column_dictionary_enabled(
                                    parquet::schema::types::ColumnPath::from(DELETE_POS_COL),
                                    false,
                                )
                                .build()
                        };
                        let one_batch = || {
                            let mut writer = ArrowWriter::try_new(
                                Vec::new(),
                                Arc::clone(&schema),
                                Some(props()),
                            )
                            .unwrap();
                            let mut columns: Vec<arrow::array::ArrayRef> = vec![
                                Arc::new(arrow::array::StringArray::from(vec![
                                    path;
                                    positions.len()
                                ])),
                                Arc::new(arrow::array::Int64Array::from(positions.clone())),
                            ];
                            if let Some(snapshots) = snapshots {
                                columns.push(Arc::new(arrow::array::Int64Array::from(
                                    snapshots.to_vec(),
                                )));
                            }
                            writer
                                .write(&RecordBatch::try_new(Arc::clone(&schema), columns).unwrap())
                                .unwrap();
                            writer.into_inner().unwrap()
                        };
                        let file = |path_rows: usize| {
                            let writer = ArrowWriter::try_new(
                                Vec::new(),
                                Arc::clone(&schema),
                                Some(props()),
                            )
                            .unwrap();
                            write_delete_rows(
                                writer, &schema, path, &positions, snapshots, path_rows,
                            )
                            .unwrap()
                        };
                        let expected = one_batch();
                        for path_rows in [DELETE_FILE_PATH_ROWS, 1024, usize::MAX] {
                            assert!(
                                file(path_rows) == expected,
                                "{rows} rows, {version:?}, {compression:?}, snapshots {}, paths \
                                 {path_rows} at a time",
                                snapshots.is_some()
                            );
                        }
                    }
                }
            }
        }
    }

    /// Snapshots that do not number the positions are refused, not sliced.
    #[test]
    fn a_delete_file_refuses_snapshots_that_do_not_match_its_positions() {
        let mut fields: Vec<Field> = delete_file_schema()
            .fields()
            .iter()
            .map(|field| field.as_ref().clone())
            .collect();
        fields.push(embedded_snapshot_id_field());
        let schema: SchemaRef = Arc::new(Schema::new(fields));
        let writer = ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), None).unwrap();
        let refused = write_delete_rows(writer, &schema, "f.parquet", &[1, 2, 3], Some(&[7]), 1024);
        assert!(matches!(
            refused,
            Err(crate::DuckLakeError::Internal(message)) if message.contains("3 positions")
        ));
    }

    /// A row group that fails to encode while rows are still being written
    /// fails the write for good: the write that sees it fails, and so do
    /// every later write and the finish, which commits nothing rather than a
    /// file missing the row group's rows.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_row_group_failed_mid_write_fails_the_finish_and_commits_nothing() {
        let temp = tempfile::TempDir::new().unwrap();
        let options = DuckLakeWriteOptions {
            max_row_group_rows: Some(100),
            ..Default::default()
        }
        .with_data_inlining_row_limit(0);
        let writer = props_test_writer(&temp)
            .await
            .with_options(&options)
            .with_encode_parallelism(2);
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = |lo: i64| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow::array::Int64Array::from_iter_values(lo..lo + 100))],
            )
            .unwrap()
        };
        let mut session = writer
            .begin_write("main", "t", schema.as_ref(), WriteMode::Append)
            .unwrap();
        session
            .roller
            .as_ref()
            .and_then(|roller| roller.props.pool.as_ref())
            .expect("a rolling session with an encode pool")
            .set_before_encode(Arc::new(|sequence| {
                if sequence == 0 {
                    panic!("row group {sequence} failed");
                }
            }));
        // A write sees the failure at the latest once the pool is full and
        // the first row group must be appended.
        let mut writes = 0;
        while session.write_batch(&batch(writes * 100)).is_ok() {
            writes += 1;
            assert!(writes < 100, "no write saw the failed row group");
        }
        assert!(
            session.write_batch(&batch(0)).is_err(),
            "a write after the failure must fail"
        );
        let error = session
            .finish()
            .await
            .expect_err("a write missing a row group must not commit");
        assert!(error.to_string().contains("earlier row group"), "{error}");
        let url = format!("sqlite:{}", temp.path().join("c.db").display());
        let pool = sqlx::SqlitePool::connect(&url).await.unwrap();
        let (files,): (i64,) = sqlx::query_as("SELECT count(*) FROM ducklake_data_file")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(files, 0);
    }

    /// A shared encode pool reaches every data file a writer builds, from
    /// [`DuckLakeTableWriter::with_encode_pool`] or from the options, with
    /// column settings or without, and wins over `encode_parallelism`;
    /// overrides keep it unless they set their own.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test]
    async fn a_shared_encode_pool_takes_precedence_over_encode_parallelism() {
        let temp = tempfile::TempDir::new().unwrap();
        let schema = Schema::new(vec![Field::new("id", DataType::Int64, false)]);
        let pool = EncodePool::try_new(3, 1 << 20).unwrap();
        let built_pool = |writer: &DuckLakeTableWriter| {
            writer
                .build_writer_props(&schema)
                .unwrap()
                .pool
                .expect("a pool")
        };

        let writer = props_test_writer(&temp)
            .await
            .with_encode_parallelism(4)
            .with_encode_pool(Arc::clone(&pool));
        assert!(Arc::ptr_eq(&built_pool(&writer), &pool));
        let with_columns = writer.clone().with_options(
            &DuckLakeWriteOptions::default()
                .with_column_options("id", ColumnWriteOptions::new().with_page_size_limit(1024)),
        );
        assert!(Arc::ptr_eq(&built_pool(&with_columns), &pool));
        // An option set without a pool leaves the writer's.
        let reconfigured = writer.clone().with_options(&DuckLakeWriteOptions {
            encode_parallelism: Some(8),
            ..Default::default()
        });
        assert!(Arc::ptr_eq(&built_pool(&reconfigured), &pool));

        let options = DuckLakeWriteOptions {
            encode_parallelism: Some(4),
            ..Default::default()
        }
        .with_encode_pool(Arc::clone(&pool));
        let from_options = props_test_writer(&temp).await.with_options(&options);
        assert!(Arc::ptr_eq(&built_pool(&from_options), &pool));

        // Overrides keep the base's pool unless they set one.
        let other = EncodePool::try_new(1, 1).unwrap();
        let kept = options
            .clone()
            .with_overrides(&DuckLakeWriteOptions::default());
        assert!(Arc::ptr_eq(kept.encode_pool.as_ref().unwrap(), &pool));
        let replaced = options
            .with_overrides(&DuckLakeWriteOptions::default().with_encode_pool(Arc::clone(&other)));
        assert!(Arc::ptr_eq(replaced.encode_pool.as_ref().unwrap(), &other));

        // Without one, `encode_parallelism` makes a pool of the write's own,
        // or none at 1.
        let own = props_test_writer(&temp).await.with_encode_parallelism(4);
        assert!(!Arc::ptr_eq(&built_pool(&own), &pool));
        let single = props_test_writer(&temp).await;
        assert!(single.build_writer_props(&schema).unwrap().pool.is_none());
    }

    /// Writes sharing a pool give its whole budget back: a write that
    /// commits, a write dropped before it finished, and a write whose row
    /// group failed. Two of them are open on the pool at once, and the
    /// charges out never pass its budget.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn writes_give_a_shared_encode_pool_its_budget_back() {
        async fn given_back(pool: &EncodePool) {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while pool.reserved() != 0 || pool.out() != 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "{} bytes and {} row groups were never given back",
                    pool.reserved(),
                    pool.out()
                );
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        }
        let temp = tempfile::TempDir::new().unwrap();
        // Room for two of the write's 100-row groups at a time, each charged
        // twice its 800 bytes.
        let budget = 2 * 2 * 800 + 1;
        let pool = EncodePool::try_new(2, budget).unwrap();
        let options = DuckLakeWriteOptions {
            max_row_group_rows: Some(100),
            ..Default::default()
        }
        .with_data_inlining_row_limit(0)
        .with_encode_pool(Arc::clone(&pool));
        let writer = props_test_writer(&temp).await.with_options(&options);
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = |lo: i64| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow::array::Int64Array::from_iter_values(lo..lo + 250))],
            )
            .unwrap()
        };

        let mut committed = writer
            .begin_write("main", "committed", schema.as_ref(), WriteMode::Append)
            .unwrap();
        let mut dropped = writer
            .begin_write("main", "dropped", schema.as_ref(), WriteMode::Append)
            .unwrap();
        for i in 0..20 {
            committed.write_batch(&batch(i * 250)).unwrap();
            dropped.write_batch(&batch(i * 250)).unwrap();
        }
        assert_eq!(committed.finish().await.unwrap().records_written, 20 * 250);
        drop(dropped);
        given_back(&pool).await;
        assert!(pool.peak_out() > 0, "no row group went to the pool");
        assert!(pool.peak_reserved() <= budget, "{}", pool.peak_reserved());

        pool.set_before_encode(Arc::new(|sequence| {
            if sequence == 3 {
                panic!("row group {sequence} failed");
            }
        }));
        let mut failed = writer
            .begin_write("main", "failed", schema.as_ref(), WriteMode::Append)
            .unwrap();
        let mut writes = 0;
        while failed.write_batch(&batch(writes * 250)).is_ok() {
            writes += 1;
            assert!(writes < 100, "no write saw the failed row group");
        }
        failed
            .finish()
            .await
            .expect_err("a write missing a row group must not commit");
        given_back(&pool).await;
    }

    /// A memory pool that records the most it held at once, for the write's
    /// own encode budget.
    #[derive(Debug)]
    struct PeakPool {
        inner: datafusion::execution::memory_pool::GreedyMemoryPool,
        peak: std::sync::atomic::AtomicUsize,
    }

    impl PeakPool {
        fn new(limit: usize) -> Arc<Self> {
            Arc::new(Self {
                inner: datafusion::execution::memory_pool::GreedyMemoryPool::new(limit),
                peak: std::sync::atomic::AtomicUsize::new(0),
            })
        }

        fn peak(&self) -> usize {
            self.peak.load(std::sync::atomic::Ordering::Relaxed)
        }

        fn note(&self) {
            use datafusion::execution::memory_pool::MemoryPool;
            self.peak
                .fetch_max(self.inner.reserved(), std::sync::atomic::Ordering::Relaxed);
        }
    }

    impl std::fmt::Display for PeakPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PeakPool")
        }
    }

    impl datafusion::execution::memory_pool::MemoryPool for PeakPool {
        fn name(&self) -> &str {
            "PeakPool"
        }

        fn grow(
            &self,
            reservation: &datafusion::execution::memory_pool::MemoryReservation,
            additional: usize,
        ) {
            self.inner.grow(reservation, additional);
            self.note();
        }

        fn shrink(
            &self,
            reservation: &datafusion::execution::memory_pool::MemoryReservation,
            shrink: usize,
        ) {
            self.inner.shrink(reservation, shrink);
        }

        fn try_grow(
            &self,
            reservation: &datafusion::execution::memory_pool::MemoryReservation,
            additional: usize,
        ) -> datafusion::error::Result<()> {
            self.inner.try_grow(reservation, additional)?;
            self.note();
            Ok(())
        }

        fn reserved(&self) -> usize {
            self.inner.reserved()
        }

        fn memory_limit(&self) -> datafusion::execution::memory_pool::MemoryLimit {
            self.inner.memory_limit()
        }
    }

    /// The bytes of every data file under `dir`, sorted, so two writes of the
    /// same rows compare whatever their file names.
    fn data_files_of(dir: &std::path::Path) -> Vec<Vec<u8>> {
        fn walk(dir: &std::path::Path, out: &mut Vec<Vec<u8>>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|e| e == "parquet") {
                    out.push(std::fs::read(&path).unwrap());
                }
            }
        }
        let mut out = Vec::new();
        walk(dir, &mut out);
        out.sort();
        out
    }

    /// A write's own encode budget changes nothing it writes: the same rows
    /// written with no budget, an ample one, one with room for a single row
    /// group, and one with room for nothing (every row group then encoded on
    /// the writing thread) give byte-identical data files. Every budget gets
    /// its bytes back once the write ends, and one with room counted the row
    /// groups it held.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn an_encode_memory_budget_changes_no_file_written() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let batch = |lo: i64| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(arrow::array::Int64Array::from_iter_values(lo..lo + 250)),
                    Arc::new(arrow::array::StringArray::from_iter_values(
                        (lo..lo + 250).map(|i| format!("row-{i:06}")),
                    )),
                ],
            )
            .unwrap()
        };
        // Every row group is 100 rows of about 2,000 bytes in memory, charged
        // twice that. A shared pool with room for many, one with room for
        // two (so it refuses where the budget accepts), and a write's own
        // pool; each with no budget, an ample one, one with room for one row
        // group, and one with room for nothing.
        let group = 2 * 2_000;
        let roomy = EncodePool::try_new(2, 1 << 30).unwrap();
        let tight = EncodePool::try_new(2, 2 * group + 1).unwrap();
        let pools: Vec<(&str, Option<Arc<EncodePool>>)> = vec![
            ("a roomy shared pool", Some(Arc::clone(&roomy))),
            ("a tight shared pool", Some(Arc::clone(&tight))),
            ("the write's own pool", None),
        ];
        let mut written = Vec::new();
        let mut labels = Vec::new();
        for (pool_name, pool) in &pools {
            // Budgets of each pool's own, so each shows what its writes counted.
            let budgets: Vec<Option<Arc<PeakPool>>> = vec![
                None,
                Some(PeakPool::new(1 << 30)),
                Some(PeakPool::new(group)),
                Some(PeakPool::new(1)),
            ];
            for memory in &budgets {
                // A catalog of its own each, so the files' field ids agree.
                let temp = tempfile::TempDir::new().unwrap();
                let mut options = DuckLakeWriteOptions {
                    max_row_group_rows: Some(100),
                    ..Default::default()
                }
                .with_data_inlining_row_limit(0);
                options = match pool {
                    Some(pool) => options.with_encode_pool(Arc::clone(pool)),
                    None => DuckLakeWriteOptions {
                        encode_parallelism: Some(4),
                        ..options
                    },
                };
                if let Some(memory) = memory {
                    options.encode_memory = Some(Arc::clone(memory)
                        as Arc<dyn datafusion::execution::memory_pool::MemoryPool>);
                }
                let writer = props_test_writer(&temp).await.with_options(&options);
                let mut session = writer
                    .begin_write("main", "t", schema.as_ref(), WriteMode::Append)
                    .unwrap();
                for i in 0..20 {
                    session.write_batch(&batch(i * 250)).unwrap();
                }
                assert_eq!(session.finish().await.unwrap().records_written, 20 * 250);
                written.push(data_files_of(temp.path()));
                labels.push(format!(
                    "{pool_name} with {}",
                    memory.as_ref().map_or("no budget".to_string(), |m| {
                        use datafusion::execution::memory_pool::MemoryPool;
                        format!("a budget ({})", m.name())
                    })
                ));
            }
            for memory in budgets.iter().flatten() {
                use datafusion::execution::memory_pool::MemoryPool;
                assert_eq!(memory.reserved(), 0, "{pool_name}: every byte given back");
                assert!(
                    memory.peak() > 0,
                    "{pool_name}: the row groups were counted"
                );
            }
        }
        assert!(!written[0].is_empty());
        for (label, files) in labels.iter().zip(&written).skip(1) {
            assert!(*files == written[0], "{label} changed the files written");
        }
        assert!(
            roomy.encoded_here() > 0,
            "a budget with no room encodes on the writing thread"
        );
        assert!(
            tight.encoded_here() > 0,
            "a pool with no room encodes on the writing thread though the budget has it"
        );
        assert_eq!(roomy.reserved(), 0);
        assert_eq!(tight.reserved(), 0);
    }

    /// A write's own pool asks the write's budget too: with room for no row
    /// group, it hands out one at a time (appending each before the next),
    /// rather than as many as its threads take, so the budget holds about one
    /// row group out and one assembling.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_writes_own_pool_asks_its_encode_memory_budget() {
        use datafusion::execution::memory_pool::MemoryPool;
        let temp = tempfile::TempDir::new().unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Utf8, false)]));
        // 100-row groups of about 100 KB each, slow enough to encode that
        // unchecked a 8-thread pool would hold many at once.
        let batch = |lo: usize| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow::array::StringArray::from_iter_values(
                    (lo..lo + 500).map(|i| format!("{i:0>1000}")),
                ))],
            )
            .unwrap()
        };
        let starved = PeakPool::new(1);
        let options = DuckLakeWriteOptions {
            max_row_group_rows: Some(100),
            encode_parallelism: Some(8),
            encode_memory: Some(Arc::clone(&starved) as Arc<dyn MemoryPool>),
            ..Default::default()
        }
        .with_data_inlining_row_limit(0);
        let writer = props_test_writer(&temp).await.with_options(&options);
        let mut session = writer
            .begin_write("main", "t", schema.as_ref(), WriteMode::Append)
            .unwrap();
        for i in 0..20 {
            session.write_batch(&batch(i * 500)).unwrap();
        }
        assert_eq!(session.finish().await.unwrap().records_written, 20 * 500);
        assert_eq!(starved.reserved(), 0);
        // One row group out (its charge and its true size) and one being
        // assembled, of about 100 KB each; and at least one row group's
        // charge, so a pool that counted nothing would fail too.
        let group = 100 * 1_000;
        assert!(
            starved.peak() >= 2 * group,
            "held {} bytes: the write's own pool did not count its row groups",
            starved.peak()
        );
        assert!(
            starved.peak() <= 2 * 2 * group + 2 * group,
            "held {} bytes: the write's own pool did not ask its budget",
            starved.peak()
        );
    }

    /// A write split into two lanes, under an encode budget with room for
    /// three row groups a lane, holds no more than it: each lane writes from
    /// its own share. Lane 0 hands out row groups, held at their encode,
    /// until its share is spent and it waits for them; lane 1 then writes a
    /// row group of its own from its share, rather than going past the
    /// budget the first lane holds because it has none of its own out. The
    /// files are the ones written without a budget. Guards against lanes
    /// sharing one budget, where a lane with none of its own out goes past
    /// what the others hold.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn each_lane_writes_from_its_share_of_the_encode_budget() {
        use datafusion::execution::memory_pool::MemoryPool;
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let ids = |lo: i64, hi: i64| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow::array::Int64Array::from_iter_values(lo..hi))],
            )
            .unwrap()
        };
        // A row group is 100 rows of 800 bytes, charged twice that.
        let group = crate::write_encoding::sliced_memory_size(&ids(0, 100));
        let limit = 2 * 3 * group;
        let write = |memory: Option<Arc<PeakPool>>| {
            let schema = Arc::clone(&schema);
            async move {
                let temp = tempfile::TempDir::new().unwrap();
                let url = format!("sqlite:{}?mode=rwc", temp.path().join("c.db").display());
                let metadata = crate::SqliteMetadataWriter::new_with_init(&url)
                    .await
                    .unwrap();
                metadata
                    .set_data_path(temp.path().to_str().unwrap())
                    .unwrap();
                metadata
                    .set_global_setting("per_thread_output", "true")
                    .unwrap();
                let pool = EncodePool::try_new(4, 1 << 30).unwrap();
                // Every row group waits at its encode until a lane waits for
                // one, or a while has passed.
                let open = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
                let gate = Arc::clone(&open);
                pool.set_before_encode(Arc::new(move |_| {
                    let (opened, condvar) = &*gate;
                    let mut opened = opened.lock().unwrap();
                    while !*opened {
                        opened = condvar.wait(opened).unwrap();
                    }
                }));
                let opener = {
                    let pool = Arc::clone(&pool);
                    let open = Arc::clone(&open);
                    std::thread::spawn(move || {
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_secs(5);
                        while pool.waits() == 0 && std::time::Instant::now() < deadline {
                            std::thread::yield_now();
                        }
                        *open.0.lock().unwrap() = true;
                        open.1.notify_all();
                    })
                };
                let mut options = DuckLakeWriteOptions {
                    max_row_group_rows: Some(100),
                    ..Default::default()
                }
                .with_data_inlining_row_limit(0)
                .with_encode_pool(Arc::clone(&pool));
                if let Some(memory) = &memory {
                    options.encode_memory = Some(Arc::clone(memory) as Arc<dyn MemoryPool>);
                }
                let writer = DuckLakeTableWriter::new(
                    Arc::new(metadata),
                    Arc::new(object_store::local::LocalFileSystem::new()),
                )
                .unwrap()
                .with_options(&options);
                let mut session = writer
                    .begin_write("main", "t", schema.as_ref(), WriteMode::Append)
                    .unwrap();
                let mut lanes = session.lanes(2).unwrap();
                assert_eq!(lanes.len(), 2);
                lanes[0].write_batch(&ids(0, 300)).unwrap();
                lanes[1].write_batch(&ids(300, 400)).unwrap();
                session.join_lanes(lanes).unwrap();
                assert_eq!(session.finish().await.unwrap().records_written, 400);
                opener.join().unwrap();
                data_files_of(temp.path())
            }
        };
        let memory = PeakPool::new(limit);
        let budgeted = write(Some(Arc::clone(&memory))).await;
        assert!(
            memory.peak() <= limit,
            "the lanes held {} bytes of a {limit}-byte budget",
            memory.peak()
        );
        assert!(memory.peak() > 0);
        assert_eq!(memory.reserved(), 0);
        assert!(
            budgeted == write(None).await,
            "the budget changed the files"
        );
    }

    /// Write `rows` of `(p, id)` to a table partitioned by `p` through a
    /// shared pool of 4 threads whose encodes wait until a queue waits for
    /// one (or a while has passed), with 10,000-row row groups and `memory` as
    /// the write's encode budget; return the data files and the most row
    /// groups the pool had out at once.
    #[cfg(feature = "write-sqlite")]
    async fn write_partitioned(
        rows: &RecordBatch,
        memory: Option<Arc<PeakPool>>,
    ) -> (Vec<Vec<u8>>, usize) {
        use crate::metadata_writer::{ColumnDef, MetadataWriter as _};
        use datafusion::execution::memory_pool::MemoryPool;
        let temp = tempfile::TempDir::new().unwrap();
        let url = format!("sqlite:{}?mode=rwc", temp.path().join("c.db").display());
        let metadata = crate::SqliteMetadataWriter::new_with_init(&url)
            .await
            .unwrap();
        metadata
            .set_data_path(temp.path().to_str().unwrap())
            .unwrap();
        let columns: Vec<ColumnDef> = [("p", DataType::Int64), ("id", DataType::Int64)]
            .iter()
            .map(|(name, data_type)| ColumnDef::from_arrow(*name, data_type, false).unwrap())
            .collect();
        let setup = metadata
            .begin_write_transaction("main", "t", &columns, WriteMode::Replace)
            .unwrap();
        metadata
            .publish_snapshot(
                setup.table_id,
                "main",
                "t",
                setup.snapshot_id,
                WriteMode::Replace,
                setup.base_snapshot_id,
                &columns,
                &setup.field_ids,
            )
            .unwrap();
        metadata
            .set_partition_spec(
                setup.table_id,
                &[(
                    "p".to_string(),
                    crate::partition::PartitionTransform::Identity,
                )],
            )
            .unwrap();
        let pool = EncodePool::try_new(4, 1 << 30).unwrap();
        let open = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let gate = Arc::clone(&open);
        pool.set_before_encode(Arc::new(move |_| {
            let (opened, condvar) = &*gate;
            let mut opened = opened.lock().unwrap();
            while !*opened {
                opened = condvar.wait(opened).unwrap();
            }
        }));
        let opener = {
            let pool = Arc::clone(&pool);
            let open = Arc::clone(&open);
            std::thread::spawn(move || {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while pool.waits() == 0 && std::time::Instant::now() < deadline {
                    std::thread::yield_now();
                }
                *open.0.lock().unwrap() = true;
                open.1.notify_all();
            })
        };
        let mut options = DuckLakeWriteOptions {
            max_row_group_rows: Some(10_000),
            ..Default::default()
        }
        .with_data_inlining_row_limit(0)
        .with_encode_pool(Arc::clone(&pool));
        if let Some(memory) = &memory {
            options.encode_memory = Some(Arc::clone(memory) as Arc<dyn MemoryPool>);
        }
        let writer = DuckLakeTableWriter::new(
            Arc::new(metadata),
            Arc::new(object_store::local::LocalFileSystem::new()),
        )
        .unwrap()
        .with_options(&options);
        let mut session = writer
            .begin_write("main", "t", rows.schema().as_ref(), WriteMode::Append)
            .unwrap();
        session.write_batch(rows).unwrap();
        session.finish().await.unwrap();
        opener.join().unwrap();
        (data_files_of(temp.path()), pool.peak_out())
    }

    /// `(p, id)` rows, `p` drawn from `partitions` values in turn.
    fn partitioned_rows(count: i64, partitions: i64) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("p", DataType::Int64, false),
                Field::new("id", DataType::Int64, false),
            ])),
            vec![
                Arc::new(arrow::array::Int64Array::from_iter_values(
                    (0..count).map(|id| id % partitions),
                )),
                Arc::new(arrow::array::Int64Array::from_iter_values(0..count)),
            ],
        )
        .unwrap()
    }

    /// A partitioned write with one partition open, under an encode budget
    /// with room for five row groups, has the whole budget to itself: it
    /// hands out a second row group while the first is encoding, as an
    /// unpartitioned write does, and stays within the budget. With several
    /// partitions open, they share it, within the documented bound. The
    /// files are those written without a budget. Guards against a partition's
    /// share being a fixed fraction of the budget however few are open,
    /// which encodes one row group at a time.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn open_partitions_share_the_encode_budget_between_them() {
        use datafusion::execution::memory_pool::MemoryPool;
        // Row groups of 10,000 rows, large enough that their encoded pages
        // take less than their charge.
        let one = partitioned_rows(60_000, 1);
        let group = crate::write_encoding::sliced_memory_size(&one.slice(0, 10_000));
        let memory = PeakPool::new(5 * group);
        let (files, out) = write_partitioned(&one, Some(Arc::clone(&memory))).await;
        assert!(out >= 2, "one partition had {out} row groups out at once");
        assert!(
            memory.peak() <= 5 * group,
            "one partition held {} bytes of a {}-byte budget",
            memory.peak(),
            5 * group
        );
        assert_eq!(memory.reserved(), 0);
        assert!(
            files == write_partitioned(&one, None).await.0,
            "the budget changed the files"
        );

        // Three partitions open: when each asks, and so what share it is
        // given, depends on when the pool's threads finish, so only the
        // documented bound holds whatever the timing: the budget, and about
        // three row groups for each partition that asks with none of its own
        // out (a partition that opened alone may still hold the whole budget
        // until it next asks). How the shares themselves rebalance is
        // checked on its own, in `parallel_encode`.
        let three = partitioned_rows(180_000, 3);
        let limit = 3 * 3 * group;
        let memory = PeakPool::new(limit);
        let (files, _) = write_partitioned(&three, Some(Arc::clone(&memory))).await;
        let bound = limit + 3 * 3 * group;
        assert!(
            memory.peak() <= bound,
            "three partitions held {} bytes of a {limit}-byte budget, past {bound}",
            memory.peak()
        );
        assert_eq!(memory.reserved(), 0);
        assert!(
            files == write_partitioned(&three, None).await.0,
            "the budget changed the files"
        );
    }

    /// The pool takes a row group only when the write's own encode budget
    /// has room for its charge; one it cannot take is encoded on the writing
    /// thread. What the budget refuses is admission: bytes already held (the
    /// row group being assembled, the one encoded on the writing thread, and
    /// an encoded row group's true size where it exceeds its charge) are
    /// counted, not refused. So it holds at most its limit plus, per write,
    /// those of its own row groups. Writes that commit, are dropped
    /// mid-write, or fail on a row group all give every byte back.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn an_encode_memory_budget_holds_its_limit_and_gives_it_back() {
        use datafusion::execution::memory_pool::MemoryPool;
        let temp = tempfile::TempDir::new().unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = |lo: i64| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow::array::Int64Array::from_iter_values(lo..lo + 250))],
            )
            .unwrap()
        };
        // 100-row groups of 800 bytes, each charged twice that; room for two.
        let group = 800;
        let limit = 2 * 2 * group;
        let pool = EncodePool::try_new(4, 1 << 30).unwrap();
        let memory = PeakPool::new(limit);
        let options = DuckLakeWriteOptions {
            max_row_group_rows: Some(100),
            encode_memory: Some(Arc::clone(&memory) as Arc<dyn MemoryPool>),
            ..Default::default()
        }
        .with_data_inlining_row_limit(0)
        .with_encode_pool(Arc::clone(&pool));
        let writer = props_test_writer(&temp).await.with_options(&options);

        let mut committed = writer
            .begin_write("main", "committed", schema.as_ref(), WriteMode::Append)
            .unwrap();
        let mut dropped = writer
            .begin_write("main", "dropped", schema.as_ref(), WriteMode::Append)
            .unwrap();
        for i in 0..20 {
            committed.write_batch(&batch(i * 250)).unwrap();
            dropped.write_batch(&batch(i * 250)).unwrap();
        }
        assert_eq!(committed.finish().await.unwrap().records_written, 20 * 250);
        drop(dropped);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while memory.reserved() != 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "{} bytes were never given back",
                memory.reserved()
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        // Two writes, each with its assembling and its own encoded row group
        // over the limit, at up to twice their charge.
        assert!(
            memory.peak() <= limit + 2 * 2 * (2 * group),
            "held {} of a {limit}-byte budget",
            memory.peak()
        );
        assert!(memory.peak() > 0);

        // A budget with room for nothing sends nothing to the pool.
        let fresh = EncodePool::try_new(4, 1 << 30).unwrap();
        let starved = PeakPool::new(1);
        let options = DuckLakeWriteOptions {
            max_row_group_rows: Some(100),
            encode_memory: Some(Arc::clone(&starved) as Arc<dyn MemoryPool>),
            ..Default::default()
        }
        .with_data_inlining_row_limit(0)
        .with_encode_pool(Arc::clone(&fresh));
        let mut alone = props_test_writer(&temp)
            .await
            .with_options(&options)
            .begin_write("main", "alone", schema.as_ref(), WriteMode::Append)
            .unwrap();
        for i in 0..4 {
            alone.write_batch(&batch(i * 250)).unwrap();
        }
        alone.finish().await.unwrap();
        assert_eq!(
            fresh.peak_out(),
            0,
            "the pool took a row group the budget refused"
        );
        assert!(fresh.encoded_here() > 0);
        assert_eq!(starved.reserved(), 0);

        pool.set_before_encode(Arc::new(|sequence| {
            if sequence == 3 {
                panic!("row group {sequence} failed");
            }
        }));
        let mut failed = writer
            .begin_write("main", "failed", schema.as_ref(), WriteMode::Append)
            .unwrap();
        let mut writes = 0;
        while failed.write_batch(&batch(writes * 250)).is_ok() {
            writes += 1;
            assert!(writes < 100, "no write saw the failed row group");
        }
        failed
            .finish()
            .await
            .expect_err("a write missing a row group must not commit");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while memory.reserved() != 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "{} bytes of the failed write were never given back",
                memory.reserved()
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    /// A partition file that fails while it is evicted fails the whole
    /// partitioned write. With one partition file open, the switch to a second
    /// partition evicts the first, and finishing it is where its failed row
    /// group surfaces; that roller has already left the open set, so only the
    /// sink remembers the failure. Every later write and the finish then fail,
    /// and nothing commits, rather than the other partitions' rows without the
    /// evicted one's.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_partition_file_failed_on_eviction_fails_the_finish_and_commits_nothing() {
        let temp = tempfile::TempDir::new().unwrap();
        let url = format!("sqlite:{}?mode=rwc", temp.path().join("c.db").display());
        let metadata = Arc::new(
            crate::SqliteMetadataWriter::new_with_init(&url)
                .await
                .unwrap(),
        );
        metadata
            .set_data_path(temp.path().to_str().unwrap())
            .unwrap();
        let cols = vec![
            ColumnDef::from_arrow("id", &DataType::Int64, false).unwrap(),
            ColumnDef::from_arrow("region", &DataType::Utf8, false).unwrap(),
        ];
        let begun = metadata
            .begin_write_transaction("main", "events", &cols, WriteMode::Replace)
            .unwrap();
        metadata
            .publish_snapshot(
                begun.table_id,
                "main",
                "events",
                begun.snapshot_id,
                WriteMode::Replace,
                begun.base_snapshot_id,
                &cols,
                &begun.column_ids,
            )
            .unwrap();
        metadata
            .set_partition_spec(
                begun.table_id,
                &[(
                    "region".to_string(),
                    crate::partition::PartitionTransform::Identity,
                )],
            )
            .unwrap();
        let options = DuckLakeWriteOptions {
            max_row_group_rows: Some(100),
            ..Default::default()
        }
        .with_data_inlining_row_limit(0);
        let writer = DuckLakeTableWriter::new(
            metadata,
            Arc::new(object_store::local::LocalFileSystem::new()),
        )
        .unwrap()
        .with_options(&options)
        .with_max_open_partitions(1)
        .with_encode_parallelism(2);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("region", DataType::Utf8, false),
        ]));
        let batch = |region: &str| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(arrow::array::Int64Array::from_iter_values(0..100)),
                    Arc::new(arrow::array::StringArray::from(vec![region; 100])),
                ],
            )
            .unwrap()
        };
        let mut session = writer
            .begin_write("main", "events", schema.as_ref(), WriteMode::Append)
            .unwrap();
        session
            .partition_sink
            .as_ref()
            .and_then(|sink| sink.props.pool.as_ref())
            .expect("a partitioned session with an encode pool")
            .set_before_encode({
                // Sequences are per queue, so fail only the first row group
                // encoded at all: the "us" file's. The "eu" file encodes
                // normally, and only the sink's memory of the failure can
                // fail what follows.
                let armed = Arc::new(std::sync::atomic::AtomicBool::new(true));
                Arc::new(move |sequence| {
                    if armed.swap(false, std::sync::atomic::Ordering::SeqCst) {
                        panic!("row group {sequence} failed");
                    }
                })
            });
        // The encode failure may already be reported by the time this write
        // looks, so either outcome is fine here.
        let _ = session.write_batch(&batch("us"));
        let _ = session.write_batch(&batch("eu"));
        session
            .write_batch(&batch("eu"))
            .expect_err("a write after the failure must fail");
        session
            .finish()
            .await
            .expect_err("a write missing a partition's rows must not commit");
        let pool = sqlx::SqlitePool::connect(&url).await.unwrap();
        let (files,): (i64,) = sqlx::query_as("SELECT count(*) FROM ducklake_data_file")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(files, 0);
        fn parquet_files(dir: &std::path::Path) -> usize {
            std::fs::read_dir(dir)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .map(|path| {
                    if path.is_dir() {
                        parquet_files(&path)
                    } else {
                        usize::from(path.extension().is_some_and(|ext| ext == "parquet"))
                    }
                })
                .sum()
        }
        assert_eq!(
            parquet_files(temp.path()),
            0,
            "the failed finish removes every file the write started"
        );
    }

    /// Staging a row mutation that fails validation removes the files the
    /// statement wrote for it; nothing references them.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn refused_row_mutation_stage_removes_its_files() {
        fn parquet_files(dir: &std::path::Path) -> usize {
            let mut count = 0;
            let mut pending = vec![dir.to_path_buf()];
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
        }
        let temp = tempfile::TempDir::new().unwrap();
        let url = format!("sqlite:{}?mode=rwc", temp.path().join("c.db").display());
        let data = temp.path().join("data");
        std::fs::create_dir_all(&data).unwrap();
        let metadata = Arc::new(
            crate::SqliteMetadataWriter::new_with_init(&url)
                .await
                .unwrap(),
        );
        metadata.set_data_path(data.to_str().unwrap()).unwrap();
        let metadata: Arc<dyn MetadataWriter> = metadata;
        let writer = DuckLakeTableWriter::new(
            metadata,
            Arc::new(object_store::local::LocalFileSystem::new()),
        )
        .unwrap()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(0));
        let schema = Schema::new(vec![Field::new("id", DataType::Int32, true)]);
        let batch = RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let written = writer.append_table("main", "t", &[batch]).await.unwrap();
        let delete = writer
            .write_delete_file("main", "t", "file.parquet", &[0])
            .await
            .unwrap();
        assert_eq!(parquet_files(&data), 2);
        let entry = DeleteFileEntry {
            data_file_id: 1,
            expected_prev_delete_file: None,
            delete,
        };
        let mut transaction = writer.transaction();
        let error = transaction
            .stage_row_mutation(
                "main",
                "t",
                written.table_id,
                vec![1],
                &schema,
                written.snapshot_id,
                StagedTableData::None,
                None,
                Vec::new(),
                vec![entry.clone(), entry],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(error, crate::DuckLakeError::InvalidConfig(_)),
            "{error}"
        );
        assert_eq!(parquet_files(&data), 1);
    }
    use arrow::array::{Decimal128Array, Int32Array, StringArray, StringViewArray, StructArray};
    use arrow::datatypes::DataType;
    use rstest::rstest;

    #[rstest]
    #[case("gzip", "22", Compression::GZIP(GzipLevel::default()))]
    #[case("brotli", "12", Compression::BROTLI(BrotliLevel::default()))]
    #[case("snappy", "-1", Compression::SNAPPY)]
    fn compression_level_only_applies_to_zstd(
        #[case] codec: &str,
        #[case] level: &str,
        #[case] expected: Compression,
    ) {
        let settings = HashMap::from([
            ("parquet_compression".to_string(), codec.to_string()),
            ("parquet_compression_level".to_string(), level.to_string()),
        ]);

        let options = DuckLakeWriteOptions::from_metadata_settings(&settings).unwrap();

        assert_eq!(options.compression, Some(expected));
    }

    #[rstest]
    fn zstd_zero_uses_the_parquet_default_level() {
        let settings = HashMap::from([
            ("parquet_compression".to_string(), "zstd".to_string()),
            ("parquet_compression_level".to_string(), "0".to_string()),
        ]);

        let options = DuckLakeWriteOptions::from_metadata_settings(&settings).unwrap();

        assert_eq!(
            options.compression,
            Some(Compression::ZSTD(ZstdLevel::default()))
        );
    }

    #[rstest]
    fn zstd_without_a_level_uses_the_ducklake_default() {
        let settings = HashMap::from([("parquet_compression".to_string(), "zstd".to_string())]);

        let options = DuckLakeWriteOptions::from_metadata_settings(&settings).unwrap();

        assert_eq!(
            options.compression,
            Some(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
        );
    }

    #[rstest]
    fn invalid_write_setting_is_deferred_until_validation() {
        let settings = HashMap::from([
            ("parquet_compression".to_string(), "zstd".to_string()),
            ("parquet_compression_level".to_string(), "23".to_string()),
        ]);

        let options = DuckLakeWriteOptions::from_metadata_settings_deferred(&settings);

        assert!(options.validate().is_err());
    }

    #[rstest]
    fn metadata_options_include_parquet_version_and_rewrite_threshold() {
        let settings = HashMap::from([
            ("parquet_version".to_string(), "V1".to_string()),
            ("rewrite_delete_threshold".to_string(), "0.75".to_string()),
        ]);

        let options = DuckLakeWriteOptions::from_metadata_settings(&settings).unwrap();

        assert_eq!(options.parquet_version, Some(WriterVersion::PARQUET_1_0));
        assert_eq!(options.rewrite_delete_threshold, Some(0.75));
    }

    #[test]
    fn metadata_write_options_apply_ducklake_defaults_and_units() {
        let settings = HashMap::from([
            ("parquet_compression".to_string(), "zstd".to_string()),
            ("parquet_compression_level".to_string(), "5".to_string()),
            (
                "parquet_row_group_size_bytes".to_string(),
                "2 MiB".to_string(),
            ),
            ("target_file_size".to_string(), "5MB".to_string()),
            ("sort_on_insert".to_string(), "false".to_string()),
            ("hive_file_pattern".to_string(), "false".to_string()),
            ("auto_compact".to_string(), "false".to_string()),
        ]);

        let options = DuckLakeWriteOptions::from_metadata_settings(&settings).unwrap();

        assert_eq!(
            options.compression,
            Some(Compression::ZSTD(ZstdLevel::try_new(5).unwrap()))
        );
        assert_eq!(
            options.data_inlining_row_limit,
            Some(DEFAULT_DATA_INLINING_ROW_LIMIT)
        );
        assert_eq!(options.max_row_group_rows, Some(122_880));
        assert_eq!(options.max_row_group_bytes, Some(2 * 1_048_576));
        assert_eq!(options.target_file_size, Some(5_000_000));
        assert_eq!(options.max_open_partitions, None);
        assert_eq!(options.sort_on_insert, Some(false));
        assert_eq!(options.hive_file_pattern, Some(false));
        assert_eq!(options.auto_compact, Some(false));
    }

    #[test]
    fn auto_compact_is_on_only_for_exactly_true() {
        for (value, on) in [("true", true), ("false", false), ("TRUE", false), ("1", false)] {
            let settings = HashMap::from([("auto_compact".to_string(), value.to_string())]);
            let options = DuckLakeWriteOptions::from_metadata_settings(&settings).unwrap();
            assert_eq!(options.auto_compact, Some(on), "{value}");
        }
        let options = DuckLakeWriteOptions::from_metadata_settings(&HashMap::new()).unwrap();
        assert_eq!(options.auto_compact, Some(true));
    }

    #[test]
    fn explicit_write_options_override_catalog_settings_per_field() {
        let stored = DuckLakeWriteOptions::from_metadata_settings(&HashMap::from([
            ("parquet_compression".to_string(), "zstd".to_string()),
            ("target_file_size".to_string(), "5MB".to_string()),
        ]))
        .unwrap();
        let explicit = DuckLakeWriteOptions {
            compression: Some(Compression::LZ4_RAW),
            sort_on_insert: Some(false),
            ..Default::default()
        };

        let options = stored.with_overrides(&explicit);

        assert_eq!(options.compression, Some(Compression::LZ4_RAW));
        assert_eq!(
            options.data_inlining_row_limit,
            Some(DEFAULT_DATA_INLINING_ROW_LIMIT)
        );
        assert_eq!(options.target_file_size, Some(5_000_000));
        assert_eq!(options.sort_on_insert, Some(false));
        assert_eq!(options.hive_file_pattern, Some(true));
    }

    /// A writer over a fresh SQLite catalog in `temp`.
    #[cfg(feature = "write-sqlite")]
    async fn props_test_writer(temp: &tempfile::TempDir) -> DuckLakeTableWriter {
        let url = format!("sqlite:{}?mode=rwc", temp.path().join("c.db").display());
        let metadata = crate::SqliteMetadataWriter::new_with_init(&url)
            .await
            .unwrap();
        metadata
            .set_data_path(temp.path().to_str().unwrap())
            .unwrap();
        DuckLakeTableWriter::new(
            Arc::new(metadata),
            Arc::new(object_store::local::LocalFileSystem::new()),
        )
        .unwrap()
    }

    /// The properties every data file writer built inline before they shared
    /// [`DuckLakeTableWriter::build_writer_props`]: version, codec and row-group
    /// caps, nothing else.
    #[cfg(feature = "write-sqlite")]
    fn legacy_writer_props(writer: &DuckLakeTableWriter) -> WriterProperties {
        let mut builder = WriterProperties::builder()
            .set_writer_version(writer.writer_version)
            .set_compression(writer.compression);
        if let Some(rows) = writer.max_row_group_rows {
            builder = builder.set_max_row_group_row_count(Some(rows));
        }
        if let Some(bytes) = writer.max_row_group_bytes {
            builder = builder.set_max_row_group_bytes(Some(bytes));
        }
        builder.build()
    }

    /// Without page or column settings, every data file writer (streaming
    /// session, partition sink, rolling writer, compacted file) gets exactly the
    /// properties it built for itself before, whatever the other write options:
    /// nothing changes for a write that sets none of the new options.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn writer_props_without_page_or_column_settings_are_unchanged() {
        let temp = tempfile::TempDir::new().unwrap();
        let base = props_test_writer(&temp).await;
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("v", DataType::Utf8, true),
        ]);
        let configured = DuckLakeWriteOptions {
            compression: Some(Compression::ZSTD(ZstdLevel::try_new(3).unwrap())),
            parquet_version: Some(WriterVersion::PARQUET_1_0),
            max_row_group_rows: Some(122_880),
            max_row_group_bytes: Some(1 << 20),
            target_file_size: Some(1 << 24),
            ..Default::default()
        };
        for writer in [base.clone(), base.with_options(&configured)] {
            let built = writer.build_writer_props(&schema).unwrap();
            assert_eq!(
                format!("{:?}", built.props),
                format!("{:?}", legacy_writer_props(&writer))
            );
            assert!(built.dictionary_set.is_empty());
        }
    }

    /// The writer hands the page settings to parquet, clamping the two a zero
    /// would stall the encoder on, and leaves parquet's defaults without them.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn writer_props_carry_page_settings() {
        use parquet::file::properties::{
            DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT, DEFAULT_PAGE_SIZE, DEFAULT_WRITE_BATCH_SIZE,
        };
        let temp = tempfile::TempDir::new().unwrap();
        let writer = props_test_writer(&temp).await;
        let column = parquet::schema::types::ColumnPath::from("c");

        let props = writer.base_writer_props();
        assert_eq!(
            props.data_page_row_count_limit(),
            DEFAULT_DATA_PAGE_ROW_COUNT_LIMIT
        );
        assert_eq!(props.data_page_size_limit(), DEFAULT_PAGE_SIZE);
        assert_eq!(props.write_batch_size(), DEFAULT_WRITE_BATCH_SIZE);
        assert!(!props.offset_index_disabled());
        assert_eq!(
            props.statistics_enabled(&column),
            parquet::file::properties::EnabledStatistics::Page
        );

        let options = DuckLakeWriteOptions {
            data_page_row_count_limit: Some(64),
            data_page_size_limit: Some(4_096),
            write_batch_size: Some(16),
            ..Default::default()
        };
        let props = writer.clone().with_options(&options).base_writer_props();
        assert_eq!(props.data_page_row_count_limit(), 64);
        assert_eq!(props.data_page_size_limit(), 4_096);
        assert_eq!(props.write_batch_size(), 16);
        assert!(!props.offset_index_disabled());

        let zero = DuckLakeWriteOptions {
            data_page_row_count_limit: Some(0),
            data_page_size_limit: Some(0),
            write_batch_size: Some(0),
            ..Default::default()
        };
        let props = writer.clone().with_options(&zero).base_writer_props();
        assert_eq!(props.data_page_row_count_limit(), 1);
        assert_eq!(props.data_page_size_limit(), 0);
        assert_eq!(props.write_batch_size(), 1);

        // No row cap: a limit parquet-rs can add to a row offset.
        let uncapped = DuckLakeWriteOptions {
            data_page_row_count_limit: Some(usize::MAX),
            ..Default::default()
        };
        let props = writer.with_options(&uncapped).base_writer_props();
        assert_eq!(
            props.data_page_row_count_limit(),
            MAX_DATA_PAGE_ROW_COUNT_LIMIT
        );
    }

    /// Column settings land on every leaf of the named column, a list's values
    /// included, and nowhere else; a column named in the settings but absent
    /// from the file is ignored, and a dictionary encoding is refused.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn writer_props_carry_column_settings_to_every_leaf() {
        use parquet::schema::types::ColumnPath;
        let temp = tempfile::TempDir::new().unwrap();
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new(
                "emb",
                DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                true,
            ),
        ]);
        let options = DuckLakeWriteOptions::default()
            .with_column_options(
                "emb",
                ColumnWriteOptions::new()
                    .with_page_size_limit(8_192)
                    .with_compression(Compression::SNAPPY)
                    .with_dictionary_enabled(false)
                    .with_encoding(Encoding::BYTE_STREAM_SPLIT),
            )
            .with_column_options("absent", ColumnWriteOptions::new().with_page_size_limit(1));
        let writer = props_test_writer(&temp).await.with_options(&options);
        let built = writer.build_writer_props(&schema).unwrap();
        let leaf = ColumnPath::new(vec!["emb".into(), "list".into(), "item".into()]);
        let id = ColumnPath::from("id");
        let props = &built.props;
        assert_eq!(props.column_data_page_size_limit(&leaf), 8_192);
        assert_eq!(props.compression(&leaf), Compression::SNAPPY);
        assert!(!props.dictionary_enabled(&leaf));
        assert_eq!(props.encoding(&leaf), Some(Encoding::BYTE_STREAM_SPLIT));
        assert_eq!(
            props.column_data_page_size_limit(&id),
            props.data_page_size_limit()
        );
        assert_eq!(props.compression(&id), writer.compression);
        assert!(props.dictionary_enabled(&id));
        assert_eq!(props.encoding(&id), None);
        assert_eq!(built.dictionary_set.iter().collect::<Vec<_>>(), vec!["emb"]);

        for encoding in [Encoding::RLE_DICTIONARY, Encoding::PLAIN_DICTIONARY] {
            let refused =
                writer
                    .clone()
                    .with_options(&DuckLakeWriteOptions::default().with_column_options(
                        "id",
                        ColumnWriteOptions::new().with_encoding(encoding),
                    ))
                    .build_writer_props(&schema)
                    .unwrap_err();
            assert!(
                matches!(&refused, crate::error::DuckLakeError::InvalidConfig(message)
                    if message.contains("dictionary encoding")),
                "{refused}"
            );
        }
    }

    /// A bloom filter choice reaches the file's properties with DuckDB's rate
    /// and no distinct count of its own, so the filter starts at a full row
    /// group, and the column is marked as the caller's for the per-file choice.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn writer_props_carry_a_bloom_filter_choice() {
        use parquet::schema::types::ColumnPath;
        let temp = tempfile::TempDir::new().unwrap();
        let schema = Schema::new(vec![
            Field::new("id", DataType::Utf8, true),
            Field::new("status", DataType::Utf8, true),
            Field::new("other", DataType::Utf8, true),
        ]);
        let mut options = DuckLakeWriteOptions::default()
            .with_column_options("id", ColumnWriteOptions::new().with_bloom_filter(true))
            .with_column_options("status", ColumnWriteOptions::new().with_bloom_filter(false));
        options.max_row_group_rows = Some(4_096);
        let writer = props_test_writer(&temp).await.with_options(&options);
        let built = writer.build_writer_props(&schema).unwrap();
        let bloom = built
            .props
            .bloom_filter_properties(&ColumnPath::from("id"))
            .expect("id gets a bloom filter");
        assert_eq!(bloom.fpp(), crate::write_encoding::BLOOM_FILTER_FPP);
        assert_eq!(bloom.ndv(), 4_096);
        for column in ["status", "other"] {
            assert!(
                built
                    .props
                    .bloom_filter_properties(&ColumnPath::from(column))
                    .is_none(),
                "{column}"
            );
        }
        let mut set: Vec<&String> = built.bloom_filter_set.iter().collect();
        set.sort();
        assert_eq!(set, ["id", "status"]);
        assert!(built.dictionary_set.is_empty());
    }

    #[test]
    fn column_options_override_per_column_and_field() {
        let configured = DuckLakeWriteOptions::default()
            .with_column_options(
                "a",
                ColumnWriteOptions::new()
                    .with_page_size_limit(1_024)
                    .with_dictionary_enabled(true),
            )
            .with_column_options("b", ColumnWriteOptions::new().with_page_size_limit(2_048));
        let explicit = DuckLakeWriteOptions::default().with_column_options(
            "a",
            ColumnWriteOptions::new()
                .with_encoding(Encoding::PLAIN)
                .with_bloom_filter(true),
        );
        let options = configured.with_overrides(&explicit);
        assert_eq!(
            options.column_options["a"],
            ColumnWriteOptions::new()
                .with_page_size_limit(1_024)
                .with_dictionary_enabled(true)
                .with_encoding(Encoding::PLAIN)
                .with_bloom_filter(true)
        );
        assert_eq!(
            options.column_options["b"],
            ColumnWriteOptions::new().with_page_size_limit(2_048)
        );
        assert!(
            DuckLakeWriteOptions::from_metadata_settings(&HashMap::new())
                .unwrap()
                .column_options
                .is_empty()
        );
    }

    #[test]
    fn page_options_are_never_stored_and_override_per_field() {
        // Official stores no data page settings, so none is read from the
        // catalog however its other options are set.
        let stored = DuckLakeWriteOptions::from_metadata_settings(&HashMap::from([(
            "parquet_row_group_size".to_string(),
            "1000".to_string(),
        )]))
        .unwrap();
        assert_eq!(stored.data_page_row_count_limit, None);
        assert_eq!(stored.data_page_size_limit, None);
        assert_eq!(stored.write_batch_size, None);

        let explicit = DuckLakeWriteOptions {
            data_page_row_count_limit: Some(64),
            data_page_size_limit: Some(8_192),
            write_batch_size: Some(32),
            ..Default::default()
        };
        let options = stored.clone().with_overrides(&explicit);
        assert_eq!(options.data_page_row_count_limit, Some(64));
        assert_eq!(options.data_page_size_limit, Some(8_192));
        assert_eq!(options.write_batch_size, Some(32));
        assert_eq!(options.max_row_group_rows, Some(1_000));
        // An unset override keeps what is configured.
        let kept = options.with_overrides(&DuckLakeWriteOptions::default());
        assert_eq!(kept.data_page_row_count_limit, Some(64));
        assert_eq!(kept.data_page_size_limit, Some(8_192));
        assert_eq!(kept.write_batch_size, Some(32));
    }

    #[test]
    fn metadata_lz4_uses_the_standard_parquet_codec() {
        let options = DuckLakeWriteOptions::from_metadata_settings(&HashMap::from([(
            "parquet_compression".to_string(),
            "lz4".to_string(),
        )]))
        .unwrap();

        assert_eq!(options.compression, Some(Compression::LZ4_RAW));
    }

    #[test]
    fn test_validate_not_null_batches_names_top_level_column() {
        let batch_schema = Arc::new(Schema::new(vec![Field::new(
            "required",
            DataType::Int32,
            true,
        )]));
        let batch = RecordBatch::try_new(
            batch_schema,
            vec![Arc::new(Int32Array::from(vec![Some(1), None]))],
        )
        .unwrap();
        let target_schema = Schema::new(vec![Field::new("required", DataType::Int32, false)]);

        let error = validate_not_null_batches(&target_schema, &[batch]).unwrap_err();

        assert_eq!(
            error.to_string(),
            "Invalid configuration: NOT NULL constraint failed: required"
        );
    }

    #[test]
    fn test_arrow_schema_to_column_defs() {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]);

        let columns = arrow_schema_to_column_defs(&schema).unwrap();
        assert_eq!(columns.len(), 2);
        assert_eq!(columns[0].name, "id");
        assert_eq!(columns[0].ducklake_type, "int32");
        assert!(!columns[0].is_nullable);
        assert_eq!(columns[1].name, "name");
        assert_eq!(columns[1].ducklake_type, "varchar");
        assert!(columns[1].is_nullable);
    }

    #[test]
    fn test_build_schema_with_field_ids() {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]);

        let column_ids = vec![1, 2];
        let schema_with_ids = build_schema_with_field_ids(&schema, &column_ids).unwrap();

        // Check that field_ids are embedded in metadata
        let field0_metadata = schema_with_ids.field(0).metadata();
        assert_eq!(
            field0_metadata.get("PARQUET:field_id"),
            Some(&"1".to_string())
        );

        let field1_metadata = schema_with_ids.field(1).metadata();
        assert_eq!(
            field1_metadata.get("PARQUET:field_id"),
            Some(&"2".to_string())
        );
    }

    #[test]
    fn test_build_schema_with_nested_field_ids() {
        let map = DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(
                    vec![
                        Arc::new(Field::new("key", DataType::Utf8, false)),
                        Arc::new(Field::new(
                            "value",
                            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                            true,
                        )),
                    ]
                    .into(),
                ),
                false,
            )),
            false,
        );
        let schema = Schema::new(vec![Field::new("attrs", map, true)]);

        let schema = build_schema_with_field_ids(&schema, &[10, 11, 12, 13]).unwrap();
        let root = schema.field(0);
        assert_eq!(root.metadata().get("PARQUET:field_id"), Some(&"10".into()));
        let DataType::Map(entries, false) = root.data_type() else {
            panic!("expected map");
        };
        assert!(!entries.metadata().contains_key("PARQUET:field_id"));
        let DataType::Struct(children) = entries.data_type() else {
            panic!("expected entries struct");
        };
        assert_eq!(
            children[0].metadata().get("PARQUET:field_id"),
            Some(&"11".into())
        );
        assert_eq!(
            children[1].metadata().get("PARQUET:field_id"),
            Some(&"12".into())
        );
        let DataType::List(element) = children[1].data_type() else {
            panic!("expected list value");
        };
        assert_eq!(
            element.metadata().get("PARQUET:field_id"),
            Some(&"13".into())
        );
    }

    #[test]
    fn test_apply_field_ids_rewrites_nested_field_metadata() {
        let fields = vec![
            Arc::new(Field::new("amount", DataType::Decimal128(38, 16), false)),
            Arc::new(Field::new("currency", DataType::Utf8View, false)),
        ];
        let values = StructArray::new(
            fields.clone().into(),
            vec![
                Arc::new(
                    Decimal128Array::from(vec![1, 2])
                        .with_precision_and_scale(38, 16)
                        .unwrap(),
                ),
                Arc::new(StringViewArray::from(vec!["USD", "EUR"])),
            ],
            None,
        );
        let schema = Arc::new(Schema::new(vec![Field::new(
            "money",
            DataType::Struct(fields.into()),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(values)]).unwrap();
        let schema_with_ids = Arc::new(build_schema_with_field_ids(&schema, &[1, 2, 3]).unwrap());

        let rewritten = apply_field_ids(&batch, schema_with_ids.clone()).unwrap();

        assert_eq!(rewritten.schema(), schema_with_ids);
        let DataType::Struct(fields) = rewritten.column(0).data_type() else {
            panic!("expected struct");
        };
        assert_eq!(
            fields[0].metadata().get("PARQUET:field_id"),
            Some(&"2".to_string())
        );
        assert_eq!(
            fields[1].metadata().get("PARQUET:field_id"),
            Some(&"3".to_string())
        );
        let mut writer = ArrowWriter::try_new(Vec::new(), schema_with_ids, None).unwrap();
        writer.write(&rewritten).unwrap();
    }

    #[test]
    fn build_schema_with_field_ids_rejects_missing_recursive_id() {
        let schema = Schema::new(vec![Field::new(
            "items",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        )]);

        let error = build_schema_with_field_ids(&schema, &[10]).unwrap_err();

        assert_eq!(
            error.to_string(),
            "Internal error: Missing field id for Arrow field 'item' at recursive position 1",
        );
    }

    #[test]
    fn test_write_parquet_to_buffer_with_field_ids() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["a", "b", "c"])),
            ],
        )
        .unwrap();

        let column_ids = vec![10, 20];
        let schema_with_ids = Arc::new(build_schema_with_field_ids(&schema, &column_ids).unwrap());

        let props = WriterProperties::builder()
            .set_writer_version(parquet::file::properties::WriterVersion::PARQUET_2_0)
            .build();
        let mut writer =
            ArrowWriter::try_new(Vec::new(), schema_with_ids.clone(), Some(props)).unwrap();

        let batch_with_ids = apply_field_ids(&batch, schema_with_ids).unwrap();
        writer.write(&batch_with_ids).unwrap();
        let buffer = writer.into_inner().unwrap();

        let file_size = buffer.len() as i64;
        let footer_size = calculate_footer_size_from_bytes(&buffer).unwrap();

        assert!(file_size > 0);
        assert!(footer_size > 0);
        assert!(footer_size < file_size);
    }

    #[test]
    fn test_calculate_footer_size_from_bytes() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));

        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![1, 2, 3]))]).unwrap();

        let props = WriterProperties::builder()
            .set_writer_version(parquet::file::properties::WriterVersion::PARQUET_2_0)
            .build();
        let schema_with_ids = Arc::new(build_schema_with_field_ids(&batch.schema(), &[1]).unwrap());
        let mut writer =
            ArrowWriter::try_new(Vec::new(), schema_with_ids.clone(), Some(props)).unwrap();

        let batch_with_ids = apply_field_ids(&batch, schema_with_ids).unwrap();
        writer.write(&batch_with_ids).unwrap();
        let buffer = writer.into_inner().unwrap();

        let footer_size = calculate_footer_size_from_bytes(&buffer).unwrap();
        let tail = &buffer[buffer.len() - 8..];
        let metadata_len = i64::from(u32::from_le_bytes(tail[..4].try_into().unwrap()));

        assert_eq!(&tail[4..], b"PAR1");
        assert_eq!(footer_size, metadata_len);
    }

    /// Holds every write for a while, so uploads stay in flight long enough for a
    /// writer to outrun them.
    #[cfg(feature = "write-sqlite")]
    #[derive(Debug)]
    struct SlowStore(Arc<dyn ObjectStore>);

    #[cfg(feature = "write-sqlite")]
    impl std::fmt::Display for SlowStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "SlowStore")
        }
    }

    #[cfg(feature = "write-sqlite")]
    #[async_trait::async_trait]
    impl ObjectStore for SlowStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            self.0.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            self.0.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.0.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectPath>> {
            self.0.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.0.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<object_store::ListResult> {
            self.0.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.0.copy_opts(from, to, options).await
        }
    }

    /// `write_batch_async` keeps the finished files on local disk to the ones
    /// uploading — at most `upload_concurrency` — however far the writer outruns
    /// the store, while `write_batch` lets them queue. Every finished file is
    /// either waiting or uploading until its upload ends and its local copy is
    /// removed, so these two sets are exactly the finished files on disk; with the
    /// file being written, a rolling session holds at most `upload_concurrency + 1`.
    #[cfg(feature = "write-sqlite")]
    #[tokio::test(flavor = "multi_thread")]
    async fn waiting_for_room_bounds_the_finished_files_on_disk() {
        use crate::metadata_writer_sqlite::SqliteMetadataWriter;
        const CONCURRENCY: usize = 2;

        let dir = tempfile::tempdir().unwrap();
        let conn = format!("sqlite:{}?mode=rwc", dir.path().join("t.db").display());
        let data = dir.path().join("data");
        std::fs::create_dir_all(&data).unwrap();
        let writer = SqliteMetadataWriter::new_with_init(&conn).await.unwrap();
        writer.set_data_path(data.to_str().unwrap()).unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(SlowStore(Arc::new(
            object_store::local::LocalFileSystem::new(),
        )));
        let table_writer = DuckLakeTableWriter::new(Arc::new(writer), store)
            .unwrap()
            .with_target_file_size(MINIMUM_TARGET_FILE_SIZE)
            .with_max_row_group_rows(64)
            .with_upload_concurrency(CONCURRENCY);
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let batch = |b: i32| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from_iter_values(b * 1000..(b + 1) * 1000))],
            )
            .unwrap()
        };

        // Waiting for room: nothing ever waits, and the uploads fill their slots.
        let mut session = table_writer
            .clone()
            .with_options(&v1_options())
            .begin_write("main", "bounded", schema.as_ref(), WriteMode::Append)
            .unwrap();
        let mut most_running = 0;
        for b in 0..60 {
            session.write_batch_async(&batch(b)).await.unwrap();
            assert!(
                session.rolled.waiting.is_empty(),
                "batch {b}: a finished file waits"
            );
            assert!(session.rolled.running.len() <= CONCURRENCY, "batch {b}");
            most_running = most_running.max(session.rolled.running.len());
        }
        assert_eq!(
            most_running, CONCURRENCY,
            "the writer must outrun the store"
        );
        let result = session.finish().await.unwrap();
        assert!(
            result.files_written > 2 * CONCURRENCY,
            "got {}",
            result.files_written
        );

        // Not waiting: the writer outruns the store and finished files queue.
        let mut session = table_writer
            .with_options(&v1_options())
            .begin_write("main", "queued", schema.as_ref(), WriteMode::Append)
            .unwrap();
        let mut most_waiting = 0;
        for b in 0..60 {
            session.write_batch(&batch(b)).unwrap();
            assert!(session.rolled.running.len() <= CONCURRENCY, "batch {b}");
            most_waiting = most_waiting.max(session.rolled.waiting.len());
        }
        assert!(most_waiting > 0, "write_batch must not wait for an upload");
        session.finish().await.unwrap();
    }

    /// Parquet V1, so a mostly-distinct column is not delta-encoded to almost
    /// nothing and a small write still rolls.
    #[cfg(feature = "write-sqlite")]
    fn v1_options() -> DuckLakeWriteOptions {
        DuckLakeWriteOptions {
            parquet_version: Some(WriterVersion::PARQUET_1_0),
            ..Default::default()
        }
    }
}
