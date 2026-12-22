//! DuckLake table provider implementation

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{
    Arc,
    atomic::{AtomicI64, AtomicUsize, Ordering},
};

use chrono::{DateTime, Utc};

use crate::Result;
use crate::column_rename::ColumnRenameExec;
use crate::delete_filter::DeleteFilterExec;
use crate::delete_memo::{DeletePositionMemo, DuckLakeReadOptions};
use crate::field_id_adapter::{DefaultFill, FieldIdExprAdapterFactory, RowLineageProbes};
use crate::inlined_filter::{
    InlinedDataScan, InlinedFilter, InlinedScanRead, translate_inlined_filters,
};
use crate::lazy_delete_filter::{
    FileDeletes, LazyDeleteFilterExec, read_delete_entries, read_delete_positions,
};
#[cfg(feature = "write")]
use crate::metadata_provider::INLINED_DATA_REMEDIATION;
use crate::metadata_provider::{
    DuckLakeFileColumnStatistics, DuckLakeFileData, DuckLakeFileMetadata, DuckLakeInlinedRows,
    DuckLakeNameMapping, DuckLakeStatistics, DuckLakeTableColumn, DuckLakeTableColumnStatistics,
    DuckLakeTableField, DuckLakeTableFile, FILE_METADATA_BATCH_SIZE, MetadataProvider,
};
use crate::nan_pruning_barrier::NanPruningBarrierExec;
use crate::open_time_filter_barrier::OpenTimeFilterBarrierExec;
use crate::partition::PartitionSpec;
use crate::path_resolver::resolve_path;
use crate::row_id::{
    ROW_ID_PARQUET_FIELD_ID, ROWID_COLUMN_NAME, SNAPSHOT_ID_PARQUET_FIELD_ID,
    positional_table_schema, positional_table_schema_reserving, row_pos_virtual_field, rowid_field,
    unique_row_pos_name,
};
use crate::row_lineage::{LineageColumns, RowLineageExec};
use crate::snapshot_consistency::SnapshotRebind;
use crate::snapshot_filter::SnapshotFilterExec;
use crate::stats_filter::{self, StatsFilter};
use crate::types::{
    DuckLakeDefaultExprAdapterFactory, INITIAL_DEFAULT_METADATA_KEY,
    build_arrow_schema_from_fields, build_read_schema_with_field_id_mapping,
    build_read_schema_with_name_mapping, ducklake_to_arrow_type, extract_parquet_field_ids,
    normalize_list_element_names, parse_ducklake_default_scalar, parse_ducklake_scalar,
};

#[cfg(feature = "write")]
use crate::delete_exec::DuckLakeDeleteExec;
#[cfg(feature = "write")]
use crate::insert_exec::DuckLakeInsertExec;
#[cfg(feature = "write")]
use crate::metadata_writer::{MetadataWriter, WriteMode};
#[cfg(feature = "write")]
use crate::update_exec::DuckLakeUpdateExec;
use datafusion::common::DFSchema;
use datafusion::common::config::TableParquetOptions;
use datafusion::common::pruning::{PrunableStatistics, PruningStatistics};
#[cfg(feature = "write")]
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
#[cfg(feature = "write")]
use datafusion::physical_expr::expressions::BinaryExpr;
use datafusion::physical_optimizer::pruning::{PruningPredicate, PruningPredicateBuilder};

#[cfg(feature = "encryption")]
use crate::encryption::DuckLakeEncryptionFactory;
use arrow::array::{Array, ArrayRef, BooleanArray, Int64Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::stats::Precision;
use datafusion::common::{Column, ColumnStatistics, ScalarValue, Statistics};
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::physical_plan::parquet::CachedParquetFileReaderFactory;
use datafusion::datasource::physical_plan::{
    FileGroup, FileScanConfigBuilder, FileSource, ParquetFileReaderFactory, ParquetSource,
};
use datafusion::datasource::source::DataSourceExec;
use datafusion::datasource::table_schema::TableSchema;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::object_store::ObjectStoreUrl;
#[cfg(feature = "write")]
use datafusion::logical_expr::dml::InsertOp;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown, TableType};
use datafusion::parquet::file::metadata::ParquetMetaData;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_datasource_parquet::metadata::DFParquetMetadata;
use object_store::ObjectMeta;
use object_store::ObjectStoreExt;
use object_store::path::Path as ObjectPath;
use percent_encoding::percent_decode_str;

#[cfg(feature = "encryption")]
use datafusion::execution::parquet_encryption::EncryptionFactory;

// Delete file schema constants (public for testing)
pub const DELETE_FILE_PATH_COL: &str = "file_path";
pub const DELETE_POS_COL: &str = "pos";
/// The per-deletion snapshot column official DuckLake writes into a delete file
/// that accumulates deletions across snapshots. Identified by name, as official
/// identifies it.
pub(crate) const DELETE_SNAPSHOT_COL: &str = "_ducklake_internal_snapshot_id";

/// Parquet field-id this crate stamps on the `file_path` column of the
/// positional delete files it WRITES: `i32::MAX - 1`. This is NOT the id
/// official DuckLake writes there, which is Iceberg's positional-delete id
/// `2147483546`.
pub const DELETE_FILE_PATH_FIELD_ID: i32 = 2_147_483_646;
/// Parquet field-id this crate stamps on a positional delete file's `pos`
/// column: `i32::MAX - 2`, NOT the id official DuckLake writes there, which
/// is Iceberg's `2147483545`. See [`DELETE_FILE_PATH_FIELD_ID`].
pub const DELETE_POS_FIELD_ID: i32 = 2_147_483_645;

/// How many times a scan reads its inlined rows and its files before it gives
/// up on a catalog where flushes keep moving the rows, as official DuckLake.
pub(crate) const SCAN_READ_ATTEMPTS: usize = 10;

/// The error of a scan whose inlined rows a flush moved to files on each of
/// its [`SCAN_READ_ATTEMPTS`] reads, as official DuckLake words it.
pub(crate) fn inlined_rows_kept_moving(table: impl std::fmt::Display) -> crate::DuckLakeError {
    crate::DuckLakeError::Conflict(format!(
        "Transaction conflict - the inlined data of table \"{table}\" kept moving to files \
         while it was read"
    ))
}

/// The inlined rows a scan reads before its files: without row ids, or with
/// them for a `rowid` scan.
enum ScanInlinedRows {
    Plain(InlinedScanRead),
    WithRowIds(Vec<DuckLakeInlinedRows>),
}

impl ScanInlinedRows {
    /// The catalog's next data file id, read no later than the rows, when the
    /// read returned rows and the provider reads it. Without rows, a flush has
    /// nothing to move into a file this scan lists.
    fn next_file_id(&self) -> Option<i64> {
        match self {
            Self::Plain(read) if read.scan.batches.iter().any(|b| b.num_rows() > 0) => {
                read.next_file_id
            },
            Self::Plain(_) => None,
            Self::WithRowIds(rows) => rows_next_file_id(rows),
        }
    }

    fn plain(self) -> InlinedDataScan {
        match self {
            Self::Plain(read) => read.scan,
            Self::WithRowIds(_) => InlinedDataScan::default(),
        }
    }

    fn with_row_ids(self) -> Vec<DuckLakeInlinedRows> {
        match self {
            Self::Plain(_) => Vec::new(),
            Self::WithRowIds(rows) => rows,
        }
    }
}

/// What [`DuckLakeTable::scan_catalog_reads`] reads for one scan.
struct ScanCatalogReads {
    inlined_deletes: HashMap<i64, HashSet<i64>>,
    inlined: ScanInlinedRows,
    pages: Vec<ScanPage>,
}

/// One page of a scan's listing, pruned: the files the scan keeps, with their
/// statistics.
struct ScanPage {
    files: Vec<DuckLakeTableFile>,
    file_statistics: HashMap<i64, Arc<Statistics>>,
    summary_statistics: HashMap<i64, Arc<Statistics>>,
}

/// The lowest next data file id read with those of `rows` that hold rows.
fn rows_next_file_id(rows: &[DuckLakeInlinedRows]) -> Option<i64> {
    rows.iter()
        .filter(|rows| rows.batch.num_rows() > 0)
        .filter_map(|rows| rows.next_file_id)
        .min()
}

/// Whether `page` lists a data file committed after the inlined rows read with
/// `next_file_id` ([`ScanInlinedRows::next_file_id`]).
pub(crate) fn written_since(page: &[DuckLakeFileMetadata], next_file_id: Option<i64>) -> bool {
    next_file_id.is_some_and(|next| page.iter().any(|file| file.file.data_file_id >= next))
}

struct FileMetadataPages<'a> {
    provider: &'a dyn MetadataProvider,
    table_id: i64,
    snapshot_id: i64,
    after_data_file_id: Option<i64>,
    /// Predicate the catalog may use to skip files whose statistics prove they
    /// cannot match, lowered by [`crate::stats_filter`].
    ///
    /// It has to be applied inside the provider's query, before its `LIMIT`.
    /// Filtering a page here instead would break the keyset cursor below: a
    /// page whose candidates all failed the filter would come back empty, the
    /// iteration would stop, and every matching file beyond it would never be
    /// visited. That is why this is threaded to the provider rather than
    /// applied to what the provider returns.
    filter: Option<&'a StatsFilter>,
    page_name: &'static str,
    finished: bool,
}

impl Iterator for FileMetadataPages<'_> {
    type Item = Result<Vec<DuckLakeFileMetadata>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        let metadata = match self.provider.get_table_file_metadata_page_filtered(
            self.table_id,
            self.snapshot_id,
            self.after_data_file_id,
            FILE_METADATA_BATCH_SIZE,
            self.filter,
        ) {
            Ok(metadata) => metadata,
            Err(error) => {
                self.finished = true;
                return Some(Err(error));
            },
        };
        if metadata.is_empty() {
            self.finished = true;
            return None;
        }
        if metadata.len() > FILE_METADATA_BATCH_SIZE {
            self.finished = true;
            return Some(Err(crate::DuckLakeError::InvalidConfig(format!(
                "metadata provider returned {} files for a {}-file {} page",
                metadata.len(),
                FILE_METADATA_BATCH_SIZE,
                self.page_name,
            ))));
        }

        let next_after = metadata.last().unwrap().file.data_file_id;
        if self
            .after_data_file_id
            .is_some_and(|after| next_after <= after)
        {
            self.finished = true;
            return Some(Err(crate::DuckLakeError::InvalidConfig(
                "metadata provider returned a non-advancing file page".to_string(),
            )));
        }
        self.after_data_file_id = Some(next_after);
        // A short page means the provider ran out of rows, not that its filter
        // rejected some: `filter` narrows the query ahead of its `LIMIT`, so a
        // full page's worth of matches is always returned when one exists.
        self.finished = metadata.len() < FILE_METADATA_BATCH_SIZE;
        Some(Ok(metadata))
    }
}

/// Build a `PARQUET:field_id` field-metadata map for the given reserved id.
fn parquet_field_id_metadata(field_id: i32) -> HashMap<String, String> {
    HashMap::from([("PARQUET:field_id".to_string(), field_id.to_string())])
}

/// Validate and convert file_size_bytes from i64 (as stored in DuckLake metadata) to u64.
///
/// DuckLake stores file sizes as signed integers in SQL. A negative value indicates
/// corrupt or invalid metadata. Without this check, a negative i64 cast to u64 would
/// wrap to a huge value (e.g., -1 becomes u64::MAX), causing confusing downstream errors.
pub(crate) fn validated_file_size(file_size_bytes: i64, file_path: &str) -> DataFusionResult<u64> {
    u64::try_from(file_size_bytes).map_err(|_| {
        DataFusionError::Execution(format!(
            "Invalid file_size_bytes ({}) for file '{}': value must be non-negative",
            file_size_bytes, file_path
        ))
    })
}

/// Validate and convert record_count from i64 (as stored in DuckLake metadata) to u64.
///
/// DuckLake stores record counts as signed integers in SQL. A negative value indicates
/// corrupt or invalid metadata. Without this check, a negative record_count would cause
/// incorrect behavior (e.g., empty ranges in full-file deletes, or incorrect row filtering).
pub(crate) fn validated_record_count(record_count: i64, file_path: &str) -> DataFusionResult<u64> {
    u64::try_from(record_count).map_err(|_| {
        DataFusionError::Execution(format!(
            "Invalid record_count ({}) for file '{}': value must be non-negative",
            record_count, file_path
        ))
    })
}

fn statistic_usize(value: i64, statistic: &str) -> Option<usize> {
    match usize::try_from(value) {
        Ok(value) => Some(value),
        Err(_) => {
            tracing::warn!(
                value,
                statistic,
                "Ignoring invalid negative DuckLake statistic"
            );
            None
        },
    }
}

/// Decode DuckLake's string representation for min/max statistics into a
/// scalar whose type exactly matches the Arrow field.
fn parse_statistic_scalar(
    value: &str,
    column: &DuckLakeTableColumn,
    data_type: &DataType,
) -> Option<ScalarValue> {
    let ducklake_type = column.column_type.trim().to_ascii_lowercase();

    // These types either have no scalar min/max in DuckLake or use
    // `extra_stats`, which DataFusion's ColumnStatistics cannot represent.
    if ducklake_type.starts_with("list")
        || ducklake_type.starts_with("array")
        || ducklake_type.starts_with("struct")
        || ducklake_type.starts_with("map")
        || matches!(
            ducklake_type.as_str(),
            "geometry"
                | "point"
                | "linestring"
                | "polygon"
                | "multipoint"
                | "multilinestring"
                | "multipolygon"
                | "geometrycollection"
                | "linestring z"
                | "timetz"
                | "time with time zone"
                | "interval"
        )
    {
        return None;
    }

    // Arrow has no representation for DuckDB's infinite date/timestamp
    // sentinels, so leave that bound unknown.
    if matches!(
        value.to_ascii_lowercase().as_str(),
        "infinity" | "-infinity"
    ) {
        return None;
    }

    // A zoned timestamp bound with no UTC offset was written while the column
    // had no zone: its instant depends on the time zone it is read in, so
    // official leaves it unknown.
    if matches!(data_type, DataType::Timestamp(_, Some(_))) && !zoned_bound_names_its_instant(value)
    {
        return None;
    }

    let parsed = parse_ducklake_scalar(value, data_type);

    if parsed.is_none() {
        tracing::debug!(
            column = %column.column_name,
            ducklake_type = %column.column_type,
            value,
            "Ignoring DuckLake statistic that could not be decoded"
        );
    }
    parsed
}

/// Whether `bound`, the text of a zoned timestamp bound, names one instant: an
/// integer count since the epoch, or a date and time with a UTC offset
/// (`+00`, `-05:30`, `Z`).
fn zoned_bound_names_its_instant(bound: &str) -> bool {
    let bound = bound.trim();
    if bound.parse::<i64>().is_ok() {
        return true;
    }
    // The time starts at the first space or `T` after the year.
    bound
        .char_indices()
        .skip(1)
        .find(|(_, c)| *c == ' ' || *c == 'T')
        .is_some_and(|(index, _)| {
            let time = bound[index + 1..].replace("(BC)", "");
            time.contains(['+', '-', 'Z'])
        })
}

fn validate_column_defaults(columns: &[DuckLakeTableColumn]) -> Result<HashMap<String, Expr>> {
    let mut defaults = HashMap::new();
    for column in columns {
        let data_type = ducklake_to_arrow_type(&column.column_type)?;
        if let Some(value) = &column.initial_default
            && parse_ducklake_default_scalar(value, &data_type).is_none()
        {
            return Err(crate::DuckLakeError::InvalidConfig(format!(
                "Cannot decode initial_default '{value}' for column '{}' as {}",
                column.column_name, data_type
            )));
        }

        let Some(value) = &column.default_value else {
            continue;
        };
        match column.default_value_type.as_deref() {
            None | Some("literal") => {
                let scalar = parse_ducklake_default_scalar(value, &data_type).ok_or_else(|| {
                    crate::DuckLakeError::InvalidConfig(format!(
                        "Cannot decode default_value '{value}' for column '{}' as {}",
                        column.column_name, data_type
                    ))
                })?;
                defaults.insert(column.column_name.clone(), Expr::Literal(scalar, None));
            },
            Some("expression") => {
                tracing::debug!(
                    column = %column.column_name,
                    dialect = column.default_value_dialect.as_deref().unwrap_or("unknown"),
                    "Ignoring unevaluated DuckLake expression default"
                );
            },
            Some(value_type) => {
                return Err(crate::DuckLakeError::Unsupported(format!(
                    "Default value type '{value_type}' for column '{}' is not supported",
                    column.column_name
                )));
            },
        }
    }
    Ok(defaults)
}

pub(crate) fn apply_initial_default_metadata(
    schema: &Schema,
    columns: &[DuckLakeTableColumn],
    name_mapping: &HashMap<String, String>,
) -> Schema {
    let fields = schema
        .fields()
        .iter()
        .map(|field| {
            let logical_name = name_mapping
                .get(field.name())
                .map_or(field.name().as_str(), String::as_str);
            let Some(initial_default) = columns
                .iter()
                .find(|column| column.column_name == logical_name)
                .and_then(|column| column.initial_default.as_deref())
                .filter(|value| !value.eq_ignore_ascii_case("NULL"))
            else {
                return Arc::clone(field);
            };
            let mut metadata = field.metadata().clone();
            metadata.insert(
                INITIAL_DEFAULT_METADATA_KEY.to_string(),
                initial_default.to_string(),
            );
            Arc::new(field.as_ref().clone().with_metadata(metadata))
        })
        .collect::<Vec<_>>();
    Schema::new_with_metadata(fields, schema.metadata().clone())
}

/// Whether a stored float `min_value` / `max_value` is a usable bound.
///
/// Catalog min/max exclude NaN, so a float column whose NaN state is unknown
/// (`None`, e.g. register-by-reference loads) or positive (`Some(true)`, e.g.
/// stats written by official DuckLake's INSERT) may hold values outside its
/// recorded bounds.
///
/// Official DuckLake gates only the max, which is right for DuckDB, where NaN
/// of either sign sorts above every value. DataFusion uses arrow's
/// sign-sensitive `total_cmp`, so a negative NaN sorts below every value, and
/// `contains_nan` does not record the sign: both bounds need the gate. The same
/// ordering difference shows in query results for `±NaN`, not only in pruning.
fn float_bound_is_usable(data_type: &DataType, contains_nan: Option<bool>) -> bool {
    !matches!(
        data_type,
        DataType::Float16 | DataType::Float32 | DataType::Float64
    ) || contains_nan == Some(false)
}

/// A bound read from catalog statistics, `Exact` when `exact` says so. A float
/// zero bound is never exact: `-0.0` and `0.0` compare equal, so a file of both
/// may record either as both bounds (DuckDB records the first it meets), and
/// an exact `min == max` would let DataFusion read the column as that one
/// constant, changing the sign of the other rows.
fn scalar_precision(
    value: Option<&str>,
    column: &DuckLakeTableColumn,
    data_type: &DataType,
    exact: bool,
) -> Precision<ScalarValue> {
    let signed_zero = |value: &ScalarValue| match value {
        ScalarValue::Float16(Some(v)) => v.to_f32() == 0.0,
        ScalarValue::Float32(Some(v)) => *v == 0.0,
        ScalarValue::Float64(Some(v)) => *v == 0.0,
        _ => false,
    };
    match value.and_then(|value| parse_statistic_scalar(value, column, data_type)) {
        Some(value) if exact && !signed_zero(&value) => Precision::Exact(value),
        Some(value) => Precision::Inexact(value),
        None => Precision::Absent,
    }
}

fn file_row_count(
    file: &DuckLakeTableFile,
    file_columns: Option<&HashMap<i64, DuckLakeFileColumnStatistics>>,
) -> Precision<usize> {
    let gross = file.max_row_count.or_else(|| {
        file_columns.and_then(|columns| columns.values().find_map(|stats| stats.value_count))
    });
    let Some(gross) = gross.and_then(|value| statistic_usize(value, "record_count")) else {
        return Precision::Absent;
    };

    if file.delete_file.is_some() {
        let Some(deleted) = file
            .delete_count
            .and_then(|value| statistic_usize(value, "delete_count"))
        else {
            return Precision::Absent;
        };
        gross
            .checked_sub(deleted)
            .map(Precision::Exact)
            .unwrap_or(Precision::Absent)
    } else {
        Precision::Exact(gross)
    }
}

/// This file's live row count taken from `record_count` alone, for the scan
/// summary rather than for pruning.
///
/// Unlike [`file_row_count`], this never falls back to a column's
/// `value_count`, which counts non-null values only. Published as a scan's
/// `num_rows` it answers `count(*)`, so `Absent` (the aggregate reads the data)
/// beats an undercount.
///
/// Delete-free files only: a file with a delete file or a non-zero
/// `delete_count` reports `Absent`. Do not generalize this by subtracting `delete_count`: an
/// inlined delete leaves `delete_file` and `delete_count` NULL, so this row
/// cannot see it. `scan()` routes every file in `inlined_deletes` to the
/// with-deletes exec; a new caller must exclude those files too, or take the
/// inlined-delete map.
fn file_summary_row_count(file: &DuckLakeTableFile) -> Precision<usize> {
    if file.delete_file.is_some() || file.delete_count.is_some_and(|count| count > 0) {
        return Precision::Absent;
    }
    file.max_row_count
        .and_then(|value| statistic_usize(value, "record_count"))
        .map(Precision::Exact)
        .unwrap_or(Precision::Absent)
}

/// Whether a catalog bound on this type may be a widened approximation rather
/// than the value actually present in the file.
///
/// The spec requires `min_value`/`max_value` only to bound the column. Parquet
/// writers truncate long BYTE_ARRAY bounds outward, and
/// `ducklake_add_data_files` ingests those footers verbatim, so answering
/// `max(v)` from such a bound can return a string the table does not contain.
/// These bounds are used for pruning only; official refuses string MIN/MAX from
/// statistics for the same reason (`min_max_optimization_basic`). Numeric and
/// temporal bounds, `Decimal` and `Float16` included, are never truncated.
///
/// The catalog has no `is_min_value_exact` / `is_max_value_exact` flags, so
/// this is a type allowlist. Re-check it whenever `types.rs` maps a new type
/// onto a variable-length physical type other than `Utf8View`/`BinaryView`.
fn bound_may_be_widened(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
    )
}

/// Whether the catalog *proves* this file holds no rows.
///
/// A file with no rows cannot hold a row matching any predicate, so it is safe to
/// drop from a pruning candidate set without consulting its statistics.
///
/// Only `Some(0)` is proof. `record_count` is optional in the catalog and some
/// providers do not surface it at all, so `None` means "unknown", never "zero":
/// treating it as zero would drop files full of live rows, silently losing them
/// from a scan and — through
/// [`files_matching`](DuckLakeTable::files_matching) — from a keyed mutation's
/// view of the table. Unknown keeps the file, in line with the fail-open contract
/// everywhere else in pruning.
fn file_is_known_empty(file: &DuckLakeTableFile) -> bool {
    file.max_row_count == Some(0)
}

fn build_datafusion_statistics(
    schema: &Schema,
    columns: &[DuckLakeTableColumn],
    table_files: &[DuckLakeTableFile],
    catalog: DuckLakeStatistics,
    use_current_table_statistics: bool,
    file_metadata_complete: bool,
) -> (Statistics, HashMap<i64, Arc<Statistics>>) {
    let table_column_rows: HashMap<i64, DuckLakeTableColumnStatistics> = catalog
        .columns
        .into_iter()
        .map(|stats| (stats.column_id, stats))
        .collect();
    let mut file_column_rows: HashMap<i64, HashMap<i64, DuckLakeFileColumnStatistics>> =
        HashMap::new();
    for stats in catalog.files {
        file_column_rows
            .entry(stats.data_file_id)
            .or_default()
            .insert(stats.column_id, stats);
    }

    let mut file_statistics = HashMap::with_capacity(table_files.len());
    for file in table_files {
        let raw_columns = file_column_rows.get(&file.data_file_id);
        let has_deletes = file.delete_file.is_some();
        let mut statistics = Statistics::new_unknown(schema);
        statistics.num_rows = file_row_count(file, raw_columns);
        statistics.total_byte_size =
            statistic_usize(file.file.file_size_bytes, "data_file.file_size_bytes")
                .map(Precision::Inexact)
                .unwrap_or(Precision::Absent);

        for (index, column) in columns.iter().enumerate() {
            let Some(raw) = raw_columns.and_then(|stats| stats.get(&column.column_id)) else {
                continue;
            };
            let field_type = schema.field(index).data_type();
            let exact = !has_deletes;
            let column_statistics = &mut statistics.column_statistics[index];
            column_statistics.null_count = raw
                .null_count
                .and_then(|value| statistic_usize(value, "file_column_stats.null_count"))
                .map(|value| {
                    if exact {
                        Precision::Exact(value)
                    } else {
                        Precision::Inexact(value)
                    }
                })
                .unwrap_or(Precision::Absent);
            let bounds_usable = float_bound_is_usable(field_type, raw.contains_nan);
            column_statistics.min_value = if bounds_usable {
                scalar_precision(raw.min_value.as_deref(), column, field_type, exact)
            } else {
                Precision::Absent
            };
            column_statistics.max_value = if bounds_usable {
                scalar_precision(raw.max_value.as_deref(), column, field_type, exact)
            } else {
                Precision::Absent
            };
            column_statistics.byte_size = raw
                .column_size_bytes
                .and_then(|value| statistic_usize(value, "file_column_stats.column_size_bytes"))
                .map(Precision::Inexact)
                .unwrap_or(Precision::Absent);
        }

        file_statistics.insert(file.data_file_id, Arc::new(statistics));
    }

    let mut table_statistics = Statistics::new_unknown(schema);

    // Per-file row counts are snapshot-aware and exact when all required
    // counts are present. Fall back to the current-table counter, an upper
    // bound: `ducklake_table_stats.record_count` still counts rows deleted from
    // files that stay live, and deleted inlined rows.
    let mut row_total = Some(0usize);
    for file in table_files {
        let value = file_row_count(file, file_column_rows.get(&file.data_file_id));
        row_total = match (row_total, value.get_value()) {
            (Some(total), Some(value)) => total.checked_add(*value),
            _ => None,
        };
    }
    table_statistics.num_rows = if file_metadata_complete && let Some(rows) = row_total {
        Precision::Exact(rows)
    } else if use_current_table_statistics {
        catalog
            .table
            .as_ref()
            .and_then(|stats| stats.record_count)
            .and_then(|value| statistic_usize(value, "table_stats.record_count"))
            .map(Precision::Inexact)
            .unwrap_or(Precision::Absent)
    } else {
        Precision::Absent
    };

    // DuckLake stores compressed file bytes while DataFusion describes Arrow
    // output bytes, so this value is necessarily an estimate.
    table_statistics.total_byte_size = if use_current_table_statistics {
        catalog
            .table
            .as_ref()
            .and_then(|stats| stats.file_size_bytes)
            .and_then(|value| statistic_usize(value, "table_stats.file_size_bytes"))
            .map(Precision::Inexact)
            .unwrap_or_else(|| fallback_table_byte_size(table_files))
    } else {
        fallback_table_byte_size(table_files)
    };

    let any_deletes = table_files.iter().any(|file| file.delete_file.is_some());
    for (index, column) in columns.iter().enumerate() {
        let field_type = schema.field(index).data_type();
        let output = &mut table_statistics.column_statistics[index];

        // Table-column rows are not snapshot-versioned. Only use them for the
        // current table generation, and mark bounds inexact: they only widen
        // while the table's files stay live, so deletes leave them wider than
        // the rows.
        if use_current_table_statistics && let Some(raw) = table_column_rows.get(&column.column_id)
        {
            if raw.contains_null == Some(false) {
                output.null_count = Precision::Exact(0);
            }
            let bounds_usable = float_bound_is_usable(field_type, raw.contains_nan);
            output.min_value = if bounds_usable {
                scalar_precision(raw.min_value.as_deref(), column, field_type, false)
            } else {
                Precision::Absent
            };
            output.max_value = if bounds_usable {
                scalar_precision(raw.max_value.as_deref(), column, field_type, false)
            } else {
                Precision::Absent
            };
            output.byte_size = raw
                .column_size_bytes
                .and_then(|value| statistic_usize(value, "file_column_stats.column_size_bytes"))
                .map(Precision::Inexact)
                .unwrap_or(Precision::Absent);
        }

        if !file_metadata_complete {
            continue;
        }

        if table_files.is_empty() {
            output.null_count = Precision::Exact(0);
            output.byte_size = Precision::Exact(0);
            continue;
        }

        let mut null_total = Some(0usize);
        let mut byte_total = Some(0usize);
        let mut min_value: Option<ScalarValue> = None;
        let mut max_value: Option<ScalarValue> = None;
        let mut min_complete = true;
        let mut max_complete = true;

        for file in table_files {
            let Some(raw) = file_column_rows
                .get(&file.data_file_id)
                .and_then(|stats| stats.get(&column.column_id))
            else {
                null_total = None;
                byte_total = None;
                min_complete = false;
                max_complete = false;
                continue;
            };

            null_total = match (
                null_total,
                raw.null_count
                    .and_then(|value| statistic_usize(value, "file_column_stats.null_count")),
            ) {
                (Some(total), Some(value)) => total.checked_add(value),
                _ => None,
            };
            byte_total = match (
                byte_total,
                raw.column_size_bytes.and_then(|value| {
                    statistic_usize(value, "file_column_stats.column_size_bytes")
                }),
            ) {
                (Some(total), Some(value)) => total.checked_add(value),
                _ => None,
            };

            let all_null =
                matches!((raw.value_count, raw.null_count), (Some(v), Some(n)) if v == n);
            // An unusable float min (NaN state unknown/positive) is treated the
            // same way as an unusable max below: negative NaN sorts beneath
            // every value, so the recorded min is not a lower bound.
            let usable_min = raw
                .min_value
                .as_deref()
                .filter(|_| float_bound_is_usable(field_type, raw.contains_nan));
            match usable_min.and_then(|value| parse_statistic_scalar(value, column, field_type)) {
                Some(value) => {
                    min_value = match min_value {
                        Some(current) => current.partial_cmp(&value).map(|ordering| {
                            if ordering.is_le() {
                                current
                            } else {
                                value
                            }
                        }),
                        None => Some(value),
                    };
                    min_complete &= min_value.is_some();
                },
                None if all_null => {},
                None => min_complete = false,
            }
            // An unusable float bound is treated as absent: with `all_null` it
            // contributes nothing, otherwise it poisons `max_complete` so the
            // aggregate degrades to unknown.
            let usable_max = raw
                .max_value
                .as_deref()
                .filter(|_| float_bound_is_usable(field_type, raw.contains_nan));
            match usable_max.and_then(|value| parse_statistic_scalar(value, column, field_type)) {
                Some(value) => {
                    max_value = match max_value {
                        Some(current) => current.partial_cmp(&value).map(|ordering| {
                            if ordering.is_ge() {
                                current
                            } else {
                                value
                            }
                        }),
                        None => Some(value),
                    };
                    max_complete &= max_value.is_some();
                },
                None if all_null => {},
                None => max_complete = false,
            }
        }

        if let Some(value) = null_total {
            output.null_count = if any_deletes {
                Precision::Inexact(value)
            } else {
                Precision::Exact(value)
            };
        }
        if let Some(value) = byte_total {
            output.byte_size = Precision::Inexact(value);
        }
        if min_complete && let Some(value) = min_value {
            output.min_value = if any_deletes {
                Precision::Inexact(value)
            } else {
                Precision::Exact(value)
            };
        }
        if max_complete && let Some(value) = max_value {
            output.max_value = if any_deletes {
                Precision::Inexact(value)
            } else {
                Precision::Exact(value)
            };
        }
    }

    (table_statistics, file_statistics)
}

fn fallback_table_byte_size(table_files: &[DuckLakeTableFile]) -> Precision<usize> {
    let data_bytes: i128 = table_files
        .iter()
        .map(|file| i128::from(file.file.file_size_bytes))
        .sum();
    let delete_bytes: i128 = table_files
        .iter()
        .filter_map(|file| file.delete_file.as_ref())
        .map(|file| i128::from(file.file_size_bytes))
        .sum();
    usize::try_from((data_bytes - delete_bytes).max(0))
        .map(Precision::Inexact)
        .unwrap_or(Precision::Absent)
}

/// Returns the expected schema for DuckLake delete files
///
/// Delete files have a standard schema: (file_path: VARCHAR, pos: INT64).
/// The file_path column records which data file the positions belong to (only
/// `pos` is consumed on read; the catalog already maps delete->data file). Both
/// fields carry DuckLake's reserved parquet field-ids
/// ([`DELETE_FILE_PATH_FIELD_ID`], [`DELETE_POS_FIELD_ID`]) so that delete files
/// WE write are readable by DuckDB's `ducklake` extension. Reads match by column
/// name, so the ids are inert on the read path (files without them still read).
pub fn delete_file_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(DELETE_FILE_PATH_COL, DataType::Utf8, false)
            .with_metadata(parquet_field_id_metadata(DELETE_FILE_PATH_FIELD_ID)),
        Field::new(DELETE_POS_COL, DataType::Int64, false)
            .with_metadata(parquet_field_id_metadata(DELETE_POS_FIELD_ID)),
    ]))
}

/// [`delete_file_schema`] with the per-deletion snapshot column a delete file may
/// carry; a file without it reads the column as NULL.
fn delete_file_read_schema() -> SchemaRef {
    let mut fields: Vec<Field> = delete_file_schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    fields.push(Field::new(DELETE_SNAPSHOT_COL, DataType::Int64, true));
    Arc::new(Schema::new(fields))
}

/// One catalog metadata page, resolved: its files, the per-file statistics that
/// drive PRUNING (partition-derived bounds folded in), and the narrower per-file
/// statistics that may be published as a scan SUMMARY. See
/// [`DuckLakeTable::page_files_with_both_statistics`] for why the last two differ.
type PagedFileStatistics = (
    Vec<DuckLakeTableFile>,
    HashMap<i64, Arc<Statistics>>,
    HashMap<i64, Arc<Statistics>>,
);

/// Cached schema mapping for renamed and path-derived columns.
type SchemaMapping = (
    SchemaRef,
    HashMap<String, String>,
    HashMap<String, ScalarValue>,
);

/// The files of one scan over files without deletes, and how it reads them.
struct ScanGroup {
    /// The read schema, renames and path-derived constants the group shares.
    mapping: SchemaMapping,
    files: Vec<PartitionedFile>,
    /// Summary statistics of `files`, kept positionally so the rollup can
    /// refuse a group where any file lacks one.
    summaries: Vec<Arc<Statistics>>,
    /// Whether the scan resolves each file by field id as it opens it, rather
    /// than reading every file under `mapping`.
    resolved_by_field_id: bool,
}

/// Per-file read configuration computed for the row-lineage scan path.
///
/// Encapsulates the decision made by `DuckLakeMultiFileReader::GetVirtualColumnExpression`
/// in the C++ extension: either the parquet file embeds a row-id column
/// (UPDATE/compaction case — surviving rowids preserved across file rewrite),
/// or it doesn't (INSERT-only case — synthesize from `row_id_start + position`).
#[derive(Debug, Clone)]
struct FileReadConfig {
    /// Schema we pass to [`session_parquet_source`] for this file. When
    /// `embedded_rowid_parquet_name` is `Some`, this schema has the embedded
    /// rowid column appended at the end (under its parquet name).
    read_schema: SchemaRef,
    /// Parquet-name → user-facing-name renames. Includes the rowid rename
    /// (parquet column → `"rowid"`) when the file has an embedded column with
    /// a different name.
    name_mapping: HashMap<String, String>,
    /// Number of row groups in the file. A scan cannot usefully be split into
    /// more partitions than this — see [`DuckLakeTable::split_across_partitions`].
    row_group_count: usize,
    /// Catalog column indices whose physical name in THIS file differs from the
    /// catalog name — a rename, or the placeholder given to a column the file
    /// predates.
    ///
    /// Indices rather than a flag, and derived positionally rather than from
    /// `name_mapping`, for two reasons. `name_mapping` also carries the
    /// synthetic `_ducklake_internal_row_id -> rowid` entry that every
    /// embedded-rowid file gets, so its emptiness says nothing about data
    /// columns. And a whole-file flag would refuse pushdown for every predicate
    /// on a file that has had any `ADD COLUMN`, however unrelated — see
    /// [`DuckLakeTable::predicate_is_prunable`], which rejects only a predicate
    /// that actually references one of these.
    renamed_column_indices: Arc<HashSet<usize>>,
    /// Logical column name -> value synthesized from this file's Hive path.
    constants: HashMap<String, ScalarValue>,
    /// `Some(parquet_column_name)` if the file embeds the rowid column
    /// (tagged with [`ROW_ID_PARQUET_FIELD_ID`]); `None` otherwise.
    embedded_rowid_parquet_name: Option<String>,
    /// `Some(parquet_column_name)` if the file embeds the per-row snapshot-id
    /// column (tagged with [`SNAPSHOT_ID_PARQUET_FIELD_ID`]) — i.e. it is a
    /// merged partial file; `None` otherwise. Not added to `read_schema` (that
    /// would shift the embedded-rowid column off the end, which several call
    /// sites rely on); the partial-file read path appends it explicitly.
    ///
    /// [`SNAPSHOT_ID_PARQUET_FIELD_ID`]: crate::row_id::SNAPSHOT_ID_PARQUET_FIELD_ID
    embedded_snapshot_parquet_name: Option<String>,
    /// True if the file carries a data column (parquet field-id) that is NOT in
    /// the table's CURRENT schema — i.e. a column dropped since the file was
    /// written. Reads null-drop it harmlessly, but compaction must NOT merge such
    /// a file: merged output is written at the current schema, so the dropped
    /// column's data would be lost (and its sources removed). `merge_adjacent_files`
    /// skips any group containing one.
    drops_current_columns: bool,
    /// Number of rows the file's footer records.
    row_count: i64,
    /// The smallest and largest embedded `rowid` the file's row-group
    /// statistics record, when the file embeds row ids and every row group
    /// records both bounds. A lookup of ids outside them skips the file
    /// without reading it.
    embedded_row_id_bounds: Option<(i64, i64)>,
}

/// What one file's parquet footer says: the field-id → physical-name map, the
/// arrow schema the reader derives from it, and the row-group boundaries.
///
/// This is the ONLY place the crate parses a data file's footer for read
/// planning, so field-id resolution cannot drift between the table scan and the
/// change feeds.
pub(crate) struct ParquetFooterFacts {
    /// `field_id → physical column name`, at every nesting depth.
    pub(crate) field_ids: HashMap<i32, String>,
    /// The arrow schema the parquet reader derives for this file.
    pub(crate) arrow_schema: SchemaRef,
    /// Number of row groups in the file. Bounds how far a scan of it can
    /// usefully be split across partitions.
    pub(crate) row_group_count: usize,
    /// Number of rows the footer records.
    pub(crate) row_count: i64,
    /// The smallest and largest embedded `rowid` the file's row-group
    /// statistics record ([`embedded_row_id_bounds`]).
    pub(crate) embedded_row_id_bounds: Option<(i64, i64)>,
}

/// A file's footer resolved against a table's CURRENT columns: the schema to
/// scan it with (each column under the physical name THIS file gives it, or a
/// guaranteed-absent name when the file predates the column), the renames back
/// to the catalog names, and the reserved embedded columns it carries.
#[derive(Debug, Clone)]
pub(crate) struct ParquetFileLayout {
    /// One field per current column, in catalog order, under its physical name.
    /// Carries no embedded columns — each read path appends the ones it wants.
    pub(crate) read_schema: SchemaRef,
    /// `physical name → catalog name`, for the columns whose names differ.
    pub(crate) name_mapping: HashMap<String, String>,
    /// Logical column values synthesized from Hive path segments.
    pub(crate) constants: HashMap<String, ScalarValue>,
    /// `Some(parquet_column_name)` if the file embeds the rowid column (tagged
    /// with [`ROW_ID_PARQUET_FIELD_ID`]).
    pub(crate) embedded_rowid_parquet_name: Option<String>,
    /// `Some(parquet_column_name)` if the file embeds the per-row snapshot-id
    /// column ([`SNAPSHOT_ID_PARQUET_FIELD_ID`]) — i.e. it is a merged partial
    /// file.
    pub(crate) embedded_snapshot_parquet_name: Option<String>,
    /// True if the file carries a data column that is NOT in the table's current
    /// schema — a column dropped since the file was written.
    pub(crate) drops_current_columns: bool,
    /// Number of row groups in the file.
    pub(crate) row_group_count: usize,
    /// Number of rows the footer records.
    pub(crate) row_count: i64,
    /// The smallest and largest embedded `rowid` the file's row-group
    /// statistics record ([`embedded_row_id_bounds`]).
    pub(crate) embedded_row_id_bounds: Option<(i64, i64)>,
}

/// The parquet reader's metadata size hint for a file whose catalog records
/// `footer_size`. DuckLake records the footer's thrift metadata length alone,
/// while the reader's suffix fetch must also cover the 8-byte tail (metadata
/// length plus `PAR1`), so the hint adds it and the footer arrives in one read.
/// A recorded value that already includes the tail over-fetches 8 bytes. A
/// missing, zero, or negative value gives no hint.
pub(crate) fn metadata_size_hint(footer_size: Option<i64>) -> Option<usize> {
    footer_size
        .filter(|&size| size > 0)
        .and_then(|size| usize::try_from(size).ok())
        .and_then(|size| size.checked_add(8))
}

/// The [`ObjectMeta`] DuckLake's own scan-time `PartitionedFile::new(path,
/// size)` builds (see [`DuckLakeTable::partitioned_file`]): epoch
/// `last_modified`, no e_tag or version. A plan-time footer probe that builds
/// this exact shape can share the `RuntimeEnv` `FileMetadataCache` entry with
/// the scan's own `CachedParquetFileReaderFactory` read —
/// `CachedFileMetadataEntry::is_valid_for` requires an exact `size` AND
/// `last_modified` match (the cache itself keys only by location), so any
/// other `last_modified` would silently miss the entry the scan populates,
/// and vice versa.
fn epoch_object_meta(location: ObjectPath, size: u64) -> ObjectMeta {
    ObjectMeta {
        location,
        last_modified: DateTime::<Utc>::from_timestamp_nanos(0),
        size,
        e_tag: None,
        version: None,
    }
}

/// Read `resolved_path`'s parquet footer through `state`'s shared `RuntimeEnv`
/// file-metadata cache, under the same key the scan's
/// `CachedParquetFileReaderFactory` uses (see [`epoch_object_meta`]).
///
/// - `file_size_bytes`: the catalog's recorded size, used to build the
///   `ObjectMeta` the cache validates against, so no `head()` call is needed.
///   `None` (a delete file with no recorded size) costs one `head()`.
/// - `footer_size`: the recorded footer size, when known. It becomes the
///   metadata size hint ([`metadata_size_hint`]), so a cold read is one ranged
///   read.
/// - `encryption_key`: required to open an encrypted file (`encryption`
///   feature). `DFParquetMetadata` never caches an encrypted footer.
/// - `page_index_policy`: overrides whether the page index is loaded with the
///   footer; `None` leaves it to `DFParquetMetadata`, which loads it when the
///   footer is cached.
pub(crate) async fn fetch_parquet_metadata(
    state: &dyn Session,
    object_store_url: &ObjectStoreUrl,
    resolved_path: &str,
    file_size_bytes: Option<i64>,
    footer_size: Option<i64>,
    encryption_key: Option<&str>,
    page_index_policy: Option<datafusion::parquet::file::metadata::PageIndexPolicy>,
) -> DataFusionResult<Arc<ParquetMetaData>> {
    let object_store = state.runtime_env().object_store(object_store_url)?;
    let object_path = ObjectPath::from(resolved_path);
    let size = match file_size_bytes {
        Some(size) => validated_file_size(size, resolved_path)?,
        // The catalog records no size for this file (a delete file whose
        // `file_size_bytes` is NULL). One `head()` — not a ranged read, so it
        // never shows up as a footer read — resolves the true size so the
        // `ObjectMeta` built below still matches what a scan's own
        // `PartitionedFile` would carry, and the cache entry is still shared
        // rather than silently keyed apart from it.
        None => object_store.head(&object_path).await?.size,
    };
    let object_meta = epoch_object_meta(object_path, size);

    #[cfg(feature = "encryption")]
    let decryption_properties = match encryption_key {
        Some(key) if !key.is_empty() => {
            let key_bytes = crate::encryption::DuckLakeEncryptionFactory::decode_key(key)?;
            let props = parquet::encryption::decrypt::FileDecryptionProperties::builder(key_bytes)
                .build()
                .map_err(|e| {
                    DataFusionError::Execution(format!(
                        "Failed to create decryption properties: {}",
                        e
                    ))
                })?;
            Some(props)
        },
        _ => None,
    };
    #[cfg(not(feature = "encryption"))]
    let decryption_properties = {
        // Without the feature there is no decryption to configure.
        let _ = encryption_key;
        None
    };

    let metadata = DFParquetMetadata::new(object_store.as_ref(), &object_meta)
        .with_metadata_size_hint(metadata_size_hint(footer_size))
        .with_file_metadata_cache(Some(
            state.runtime_env().cache_manager.get_file_metadata_cache(),
        ))
        .with_decryption_properties(decryption_properties)
        .with_page_index_policy(page_index_policy)
        .fetch_metadata()
        .await?;
    Ok(metadata)
}

/// `array` in buffers of its own size, when it holds less than half of the
/// buffers it shares: a filter that keeps every row of a reader's batch
/// returns it whole, buffers sized for a full batch included, so a few rows
/// kept of a short batch would otherwise hold a full batch's memory.
fn compact(array: ArrayRef) -> DataFusionResult<ArrayRef> {
    if array.to_data().get_slice_memory_size()? * 2 >= array.get_array_memory_size() {
        return Ok(array);
    }
    let data = array.to_data();
    let mut copy = arrow::array::MutableArrayData::new(vec![&data], false, data.len());
    copy.try_extend(0, 0, data.len())?;
    Ok(arrow::array::make_array(copy.freeze()))
}

/// The leaf column of `metadata` holding the embedded `rowid` (tagged with
/// [`ROW_ID_PARQUET_FIELD_ID`]), when it is a top-level `INT64`: the form
/// whose statistics order as the ids do.
fn embedded_row_id_leaf(metadata: &ParquetMetaData) -> Option<usize> {
    metadata
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|column| {
            let info = column.self_type().get_basic_info();
            column.path().parts().len() == 1
                && info.has_id()
                && info.id() == ROW_ID_PARQUET_FIELD_ID
                && column.physical_type() == datafusion::parquet::basic::Type::INT64
        })
}

/// The `[min, max]` an `INT64` column chunk's statistics record, or `None`
/// when they record no bounds.
fn int64_chunk_bounds(
    chunk: &datafusion::parquet::file::metadata::ColumnChunkMetaData,
) -> Option<(i64, i64)> {
    match chunk.statistics()? {
        datafusion::parquet::file::statistics::Statistics::Int64(stats) => {
            Some((*stats.min_opt()?, *stats.max_opt()?))
        },
        _ => None,
    }
}

/// The smallest and largest embedded `rowid` of `metadata`'s row groups, or
/// `None` when the file embeds none or a row group with rows records no
/// bounds for them.
pub(crate) fn embedded_row_id_bounds(metadata: &ParquetMetaData) -> Option<(i64, i64)> {
    let leaf = embedded_row_id_leaf(metadata)?;
    let mut bounds: Option<(i64, i64)> = None;
    for row_group in metadata.row_groups() {
        if row_group.num_rows() == 0 {
            continue;
        }
        let (min, max) = int64_chunk_bounds(row_group.column(leaf))?;
        bounds = Some(match bounds {
            Some((low, high)) => (low.min(min), high.max(max)),
            None => (min, max),
        });
    }
    bounds
}

/// Whether some id of `sorted` (ascending) lies in `[min, max]`.
pub(crate) fn any_id_within(sorted: &[i64], min: i64, max: i64) -> bool {
    let first = sorted.partition_point(|id| *id < min);
    sorted.get(first).is_some_and(|id| *id <= max)
}

/// The rows of a file that may hold an embedded `rowid` of `sorted`
/// (ascending, distinct), by the `rowid` column's row-group statistics and,
/// where the file has a page index for it, its page statistics. `None` when
/// the file has no `INT64` embedded `rowid` column to prune by, so every row
/// is a candidate.
///
/// A row group or page without bounds is a candidate, and a page of only
/// NULLs is not, since a NULL `rowid` names no row. The selection only skips:
/// the caller still compares each read id with `sorted`.
pub(crate) fn embedded_row_id_selection(
    metadata: &ParquetMetaData,
    sorted: &[i64],
) -> Option<datafusion::parquet::arrow::arrow_reader::RowSelection> {
    int64_leaf_selection(metadata, embedded_row_id_leaf(metadata)?, sorted)
}

/// For each id of `sorted` (ascending, distinct) that a page of the embedded
/// `rowid` column may hold, the position it has if that page numbers its rows
/// in `rowid` order without gaps: a page whose bounds span exactly as many ids
/// as it has rows, none NULL. An id in no such page has no guess.
///
/// Statistics cannot prove a page is in order (its ids may be permuted), so a
/// guess is only where to read ahead: the caller keeps what it read at a
/// guessed position only once the row located there carries that id.
pub(crate) fn embedded_row_id_guesses(
    metadata: &ParquetMetaData,
    sorted: &[i64],
) -> HashMap<i64, i64> {
    use datafusion::parquet::file::page_index::column_index::ColumnIndexMetaData;

    let mut guesses = HashMap::new();
    let Some(leaf) = embedded_row_id_leaf(metadata) else {
        return guesses;
    };
    let mut row_group_start = 0i64;
    for (index, row_group) in metadata.row_groups().iter().enumerate() {
        let rows = row_group.num_rows();
        let pages = metadata.page_index().and_then(|page_index| {
            page_index
                .column_index(index, leaf)
                .zip(page_index.offset_index(index, leaf))
        });
        if let Some((ColumnIndexMetaData::INT64(stats), offsets)) = pages {
            let locations = offsets.page_locations();
            for (page, location) in locations.iter().enumerate() {
                let start = location.first_row_index;
                let end = locations
                    .get(page + 1)
                    .map_or(rows, |next| next.first_row_index);
                let (Some(min), Some(max)) = (stats.min_value(page), stats.max_value(page)) else {
                    continue;
                };
                if stats.is_null_page(page)
                    || stats.null_count(page) != Some(0)
                    || max.checked_sub(*min).and_then(|span| span.checked_add(1))
                        != Some(end - start)
                {
                    continue;
                }
                let first = sorted.partition_point(|id| id < min);
                for id in sorted[first..].iter().take_while(|id| *id <= max) {
                    guesses.insert(*id, row_group_start + start + (id - min));
                }
            }
        }
        row_group_start += rows;
    }
    guesses
}

/// The leaf column of a delete file's metadata holding its positions: the
/// top-level `INT64` `pos` column, by its field id where the file records
/// one, else by name.
fn delete_pos_leaf(metadata: &ParquetMetaData) -> Option<usize> {
    metadata
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|column| {
            let info = column.self_type().get_basic_info();
            column.path().parts().len() == 1
                && column.physical_type() == datafusion::parquet::basic::Type::INT64
                && if info.has_id() {
                    info.id() == DELETE_POS_FIELD_ID
                } else {
                    column.name() == DELETE_POS_COL
                }
        })
}

/// The rows of a delete file that may delete one of the positions `sorted`
/// (ascending, distinct), by its `pos` column's statistics, as
/// [`embedded_row_id_selection`] selects by `rowid`. `None` when the file has
/// no `INT64` `pos` column to prune by.
pub(crate) fn delete_pos_selection(
    metadata: &ParquetMetaData,
    sorted: &[i64],
) -> Option<datafusion::parquet::arrow::arrow_reader::RowSelection> {
    int64_leaf_selection(metadata, delete_pos_leaf(metadata)?, sorted)
}

/// The rows of `metadata`'s file whose `INT64` column `leaf` may hold a value
/// of `sorted` (ascending, distinct), by the column's row-group statistics and,
/// where the file has a page index for it, its page statistics. A row group or
/// page without bounds is a candidate, a page of only NULLs is not. `None`
/// when the page index does not describe the row groups consistently.
fn int64_leaf_selection(
    metadata: &ParquetMetaData,
    leaf: usize,
    sorted: &[i64],
) -> Option<datafusion::parquet::arrow::arrow_reader::RowSelection> {
    use datafusion::parquet::arrow::arrow_reader::RowSelector;
    use datafusion::parquet::file::page_index::column_index::ColumnIndexMetaData;

    let mut selectors: Vec<RowSelector> = Vec::new();
    let mut push = |select: bool, rows: usize| {
        if rows == 0 {
            return;
        }
        match selectors.last_mut() {
            Some(last) if last.skip != select => last.row_count += rows,
            _ => selectors.push(if select {
                RowSelector::select(rows)
            } else {
                RowSelector::skip(rows)
            }),
        }
    };
    for (index, row_group) in metadata.row_groups().iter().enumerate() {
        let rows = usize::try_from(row_group.num_rows()).ok()?;
        if let Some((min, max)) = int64_chunk_bounds(row_group.column(leaf))
            && !any_id_within(sorted, min, max)
        {
            push(false, rows);
            continue;
        }
        let pages = metadata.page_index().and_then(|page_index| {
            page_index
                .column_index(index, leaf)
                .zip(page_index.offset_index(index, leaf))
        });
        let Some((ColumnIndexMetaData::INT64(stats), offsets)) = pages else {
            push(true, rows);
            continue;
        };
        let locations = offsets.page_locations();
        if locations.len() != stats.min_values().len() {
            push(true, rows);
            continue;
        }
        let starts: Vec<i64> = locations.iter().map(|page| page.first_row_index).collect();
        let mut at = 0usize;
        for (page, start) in starts.iter().enumerate() {
            let end = starts
                .get(page + 1)
                .copied()
                .unwrap_or_else(|| row_group.num_rows());
            let (Ok(start), Ok(end)) = (usize::try_from(*start), usize::try_from(end)) else {
                return None;
            };
            if start != at || end < start || end > rows {
                return None;
            }
            let candidate = if stats.is_null_page(page) {
                false
            } else {
                match (stats.min_value(page), stats.max_value(page)) {
                    (Some(min), Some(max)) => any_id_within(sorted, *min, *max),
                    _ => true,
                }
            };
            push(candidate, end - start);
            at = end;
        }
        if at != rows {
            return None;
        }
    }
    Some(selectors.into())
}

/// One file's footer facts, read through [`fetch_parquet_metadata`].
pub(crate) async fn read_parquet_footer_facts(
    state: &dyn Session,
    object_store_url: &ObjectStoreUrl,
    resolved_path: &str,
    file_size_bytes: Option<i64>,
    footer_size: Option<i64>,
    encryption_key: Option<&str>,
) -> DataFusionResult<ParquetFooterFacts> {
    let metadata = fetch_parquet_metadata(
        state,
        object_store_url,
        resolved_path,
        file_size_bytes,
        footer_size,
        encryption_key,
        None,
    )
    .await?;

    let field_ids = extract_parquet_field_ids(&metadata);
    let arrow_schema = Arc::new(
        parquet::arrow::parquet_to_arrow_schema(
            metadata.file_metadata().schema_descr(),
            metadata.file_metadata().key_value_metadata(),
        )
        .map_err(|e| DataFusionError::External(Box::new(e)))?,
    );

    Ok(ParquetFooterFacts {
        field_ids,
        arrow_schema,
        row_group_count: metadata.row_groups().len(),
        row_count: metadata.file_metadata().num_rows(),
        embedded_row_id_bounds: embedded_row_id_bounds(&metadata),
    })
}

/// Build a [`CachedParquetFileReaderFactory`] reading `object_store_url`'s
/// store through `state`'s shared file-metadata cache (the `RuntimeEnv`'s
/// `FileMetadataCache`, sized by `with_metadata_cache_limit`), rather than the
/// uncached `DefaultParquetFileReaderFactory` a bare `ParquetSource::new`
/// falls back to. Every query-time `ParquetSource` this crate builds
/// should attach one, so a footer fetched once (by this scan, another scan, or
/// the caller's own footer sampling) is never re-fetched for the life of the
/// cache.
pub(crate) fn cached_parquet_reader_factory(
    state: &dyn Session,
    object_store_url: &ObjectStoreUrl,
) -> DataFusionResult<Arc<dyn ParquetFileReaderFactory>> {
    let object_store = state.runtime_env().object_store(object_store_url)?;
    let metadata_cache = state.runtime_env().cache_manager.get_file_metadata_cache();
    Ok(Arc::new(CachedParquetFileReaderFactory::new(
        object_store,
        metadata_cache,
    )))
}

/// Build a [`ParquetSource`] over `schema` carrying the session's
/// `datafusion.execution.parquet.*` settings. Every query-time `ParquetSource`
/// this crate builds goes through here; `clippy.toml` disallows the
/// constructor everywhere else.
///
/// `ParquetSource::new` starts from `TableParquetOptions::default()` and never
/// consults the session, so a bare source ignores `pruning`,
/// `reorder_filters`, `enable_page_index`, `bloom_filter_on_read`,
/// `max_predicate_cache_size`, `max_in_list_size` and the `coerce_int96` pair.
/// `max_in_list_size` fails quietly: a longer `IN` list prunes no row group
/// while the scan still reports a pruning predicate. (`pushdown_filters` is
/// read from the session by the source itself.)
///
/// Only the `global` section is taken: the `crypto` and
/// `column_specific_options` sections come from the embedder's `TableOptions`,
/// and an explicit decryption property in `crypto` would override the
/// encryption factory this crate attaches per file.
#[allow(clippy::disallowed_methods)]
pub(crate) fn session_parquet_source(
    state: &dyn Session,
    schema: impl Into<TableSchema>,
) -> ParquetSource {
    let options = TableParquetOptions {
        global: state.config_options().execution.parquet.clone(),
        ..Default::default()
    };
    ParquetSource::new(schema).with_table_parquet_options(options)
}

/// Resolve one file's columns against `columns` by field id.
///
/// `fallback_schema` is used verbatim for a file that carries no field ids at
/// all (an external or pre-DuckLake parquet file), where names are the only
/// thing to match on. Verbatim includes un-normalized: it is the catalog schema,
/// which already spells a list's element
/// [`crate::types::LIST_ELEMENT_NAME`] and carries none of the storage metadata
/// [`normalize_list_element_names`] exists to strip.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn read_parquet_file_layout(
    state: &dyn Session,
    object_store_url: &ObjectStoreUrl,
    resolved_path: &str,
    file_size_bytes: Option<i64>,
    footer_size: Option<i64>,
    encryption_key: Option<&str>,
    columns: &[DuckLakeTableColumn],
    fallback_schema: &SchemaRef,
) -> DataFusionResult<Arc<ParquetFileLayout>> {
    let facts = read_parquet_footer_facts(
        state,
        object_store_url,
        resolved_path,
        file_size_bytes,
        footer_size,
        encryption_key,
    )
    .await?;

    let (read_schema, name_mapping) = if facts.field_ids.is_empty() {
        (fallback_schema.clone(), HashMap::new())
    } else {
        let (schema, mapping) = build_read_schema_with_field_id_mapping(
            columns,
            &facts.field_ids,
            Some(facts.arrow_schema.as_ref()),
        )
        .map_err(|e| DataFusionError::External(Box::new(e)))?;
        (Arc::new(normalize_list_element_names(&schema)), mapping)
    };

    // Does the file carry a data column no longer in the current schema? Any
    // parquet field-id that is neither a reserved embedded column nor one of the
    // current catalog `column_id`s is a since-dropped column. Compaction uses
    // this to refuse merging a file whose data would be lost.
    let current_column_ids: HashSet<i32> = columns
        .iter()
        .flat_map(|column| {
            std::iter::once(column.column_id).chain(column.nested_column_ids.iter().copied())
        })
        .map(|column_id| column_id as i32)
        .collect();
    let drops_current_columns = facts.field_ids.keys().any(|fid| {
        *fid != ROW_ID_PARQUET_FIELD_ID
            && *fid != SNAPSHOT_ID_PARQUET_FIELD_ID
            && !current_column_ids.contains(fid)
    });

    Ok(Arc::new(ParquetFileLayout {
        read_schema,
        name_mapping,
        constants: HashMap::new(),
        embedded_rowid_parquet_name: facts.field_ids.get(&ROW_ID_PARQUET_FIELD_ID).cloned(),
        embedded_snapshot_parquet_name: facts.field_ids.get(&SNAPSHOT_ID_PARQUET_FIELD_ID).cloned(),
        drops_current_columns,
        row_group_count: facts.row_group_count,
        row_count: facts.row_count,
        embedded_row_id_bounds: facts.embedded_row_id_bounds,
    }))
}

pub(crate) fn apply_name_mapping_to_layout(
    provider: &dyn MetadataProvider,
    table_id: i64,
    snapshot_id: i64,
    columns: &[DuckLakeTableColumn],
    resolved_path: &str,
    mapping_id: Option<i64>,
    layout: Arc<ParquetFileLayout>,
) -> DataFusionResult<Arc<ParquetFileLayout>> {
    let Some(mapping_id) = mapping_id else {
        return Ok(layout);
    };
    let mapping = provider
        .get_name_mapping(mapping_id)
        .map_err(|e| DataFusionError::External(Box::new(e)))?;
    if mapping.table_id != table_id {
        return Err(DataFusionError::Execution(format!(
            "DuckLake name mapping {mapping_id} belongs to table {}, not table {table_id}",
            mapping.table_id
        )));
    }
    let fields = provider
        .get_table_fields(table_id, snapshot_id)
        .map_err(|e| DataFusionError::External(Box::new(e)))?;
    let mapped = build_read_schema_with_name_mapping(&fields, &mapping)
        .map_err(|e| DataFusionError::External(Box::new(e)))?;
    let constants = mapped
        .partitions
        .into_iter()
        .map(|partition| {
            DuckLakeTable::hive_partition_value(
                resolved_path,
                &partition.source_name,
                &partition.data_type,
            )
            .map(|value| (partition.logical_name, value))
        })
        .collect::<DataFusionResult<HashMap<_, _>>>()?;
    let mut layout = layout.as_ref().clone();
    layout.read_schema = Arc::new(normalize_list_element_names(
        &apply_initial_default_metadata(&mapped.schema, columns, &mapped.names),
    ));
    layout.name_mapping = mapped.names;
    layout.constants = constants;
    Ok(Arc::new(layout))
}

/// DuckLake table provider
///
/// Represents a table within a DuckLake schema and provides access to data via Parquet files.
/// Caches snapshot_id and uses it to load all metadata atomically.
///
/// `Clone` shares the `file_read_config_cache` (it is `Arc`-wrapped): a clone is
/// a cheap handle over the same cached parquet metadata. `delete_from` clones the
/// table into the returned `DuckLakeDeleteExec` so the delete work runs at
/// `execute` time (never at plan/EXPLAIN time).
#[derive(Clone)]
pub struct DuckLakeTable {
    #[allow(dead_code)]
    table_id: i64,
    table_name: String,
    #[allow(dead_code)]
    provider: Arc<dyn MetadataProvider>,
    /// Snapshot this table was opened at. Threaded to the delete-commit path as
    /// the `base_snapshot` (the generation the resolved positions were read
    /// against) for conflict diagnostics.
    #[cfg_attr(not(feature = "write"), allow(dead_code))]
    snapshot_id: i64,
    /// Object store URL for resolving file paths (e.g., s3://bucket/ or file:///)
    object_store_url: Arc<ObjectStoreUrl>,
    /// Table path for resolving relative file paths
    table_path: String,
    /// Set when the table was looked up in a latest-snapshot catalog, so a statement can
    /// rebuild it at a common snapshot.
    snapshot_rebind: Option<Arc<SnapshotRebind>>,
    /// User-facing schema. Equals `physical_schema` when row lineage is off, or
    /// `physical_schema` with a `rowid` BIGINT appended at the end when on.
    schema: SchemaRef,
    /// Schema of the physical (parquet-backed) columns only — no rowid.
    physical_schema: SchemaRef,
    /// When true, `schema` includes a trailing `rowid` column and `scan()`
    /// resolves it per file via [`RowLineageExec`].
    row_lineage: bool,
    /// Column metadata from DuckLake (needed for field_id mapping)
    columns: Vec<DuckLakeTableColumn>,
    /// Literal defaults used by DataFusion when an INSERT omits a column
    column_defaults: HashMap<String, Expr>,
    /// Complete nested `ducklake_column` tree used by name mappings.
    fields: Vec<DuckLakeTableField>,
    /// Immutable name mappings cached by `mapping_id` across scans and clones.
    name_mapping_cache: Arc<std::sync::Mutex<HashMap<i64, Arc<DuckLakeNameMapping>>>>,
    /// Table-level statistics for the physical schema.
    table_statistics: Statistics,
    /// The table's active partition spec at `snapshot_id`, if any. Loaded once at
    /// construction and used by `scan()` to synthesize per-file min/max bounds
    /// (from each file's partition values) for partition pruning. `None` for an
    /// unpartitioned table, a catalog without partition support, or a table whose
    /// spec has changed (the provider returns `None` in that case to stay safe).
    partition_spec: Option<PartitionSpec>,
    /// Per-file row-lineage read config, populated lazily on the rowid scan
    /// path. Each file requires its own parquet metadata read to detect an
    /// embedded `_ducklake_internal_row_id` column; we memoize so repeated
    /// scans don't re-fetch. `Arc`-wrapped so a cloned table (see `delete_from`)
    /// shares the same memoized configs.
    file_read_config_cache: Arc<std::sync::Mutex<HashMap<String, Arc<FileReadConfig>>>>,
    /// Rows materialized by the most recent inlined scan before residual filters.
    inlined_materialized_row_count: Arc<AtomicUsize>,
    /// The latest snapshot through which the catalog was seen to hold no
    /// inlined rows for this table, `i64::MIN` until a scan sees that. The
    /// provider bounds it by the catalog's head (see
    /// [`MetadataProvider::scan_inlined_data_noting_absence`]). A scan at that
    /// snapshot or an earlier one skips the inlined-data read. Shared with
    /// every clone, as the other caches are, and keyed by snapshot so that a
    /// clone at a later snapshot reads again.
    inlined_absent_through: Arc<AtomicI64>,
    /// How this table reuses what its scans read. The delete memo is off by
    /// default.
    read_options: DuckLakeReadOptions,
    /// Delete-file positions this table's scans read, when `read_options` keep
    /// them. Shared with every clone.
    delete_memo: Option<Arc<DeletePositionMemo>>,
    /// Decryption keys for the encrypted files this table has listed, and the
    /// factory built from them. Shared with every clone of the table, so a key
    /// one of them installs is available to all of them.
    #[cfg(feature = "encryption")]
    encryption_keys: Arc<InstalledEncryptionKeys>,
    /// Schema name (needed for write operations)
    #[cfg(feature = "write")]
    schema_name: Option<String>,
    /// Metadata writer for write operations (when write feature is enabled)
    #[cfg(feature = "write")]
    writer: Option<Arc<dyn MetadataWriter>>,
    /// Write-layout options (compression, row-group caps, file-rollover target)
    /// applied to the writer built for an INSERT into this table.
    #[cfg(feature = "write")]
    pub(crate) write_options: crate::table_writer::DuckLakeWriteOptions,
}

impl std::fmt::Debug for DuckLakeTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DuckLakeTable")
            .field("table_id", &self.table_id)
            .field("table_name", &self.table_name)
            .field("table_path", &self.table_path)
            .field("schema", &self.schema)
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

/// The decryption keys installed on a table, and the factory every reader
/// clones from them ([`DuckLakeTable::create_parquet_source`]).
///
/// Keys only accumulate: [`DuckLakeTable::install_encryption_keys`] merges a
/// listing's keys into the set. No single listing sees every file (a scan
/// installs page by page, and [`DuckLakeTable::files_matching`] lists a pruned
/// subset), and the cell is shared by every clone of the table, so replacing
/// would drop the key of a file a caller still holds. Accumulating cannot serve
/// a wrong key: data files are immutable and every rewrite gets a fresh path.
/// The factory reads this same map, so installed and served keys cannot drift.
///
/// Deliberately not `Debug`: the keys are secrets, which is why
/// [`DuckLakeEncryptionFactory`] prints only its file count.
#[cfg(feature = "encryption")]
#[derive(Default)]
struct InstalledEncryptionKeys {
    /// Resolved file path -> decryption key, unioned over every listing. Only
    /// encrypted files get an entry, so an unencrypted table keeps this empty.
    ///
    /// Shared with `factory` instead of copied into it, so installing a
    /// listing's keys costs one insert per path however many the table has
    /// already collected: a scan of P pages installs O(total keys), not
    /// O(keys per page x P).
    keys: Arc<std::sync::RwLock<HashMap<String, String>>>,
    /// The factory a reader clones, reading through `keys`. Unset until an
    /// encrypted file is listed, so an unencrypted table never attaches one;
    /// set once and never replaced, because a factory over the shared map
    /// already resolves the keys of every later listing. A reader holds the
    /// `Arc` it cloned, so nothing here disturbs a read already planned.
    factory: std::sync::OnceLock<Arc<dyn EncryptionFactory>>,
}

/// Record `path`'s decryption key, ignoring the absent-or-empty key an
/// unencrypted file carries.
///
/// These are the entries
/// [`EncryptionFactoryBuilder::add_file`](crate::encryption::EncryptionFactoryBuilder::add_file)
/// would store; they are collected into a plain map so that successive listings
/// can be unioned before a factory is built from the result.
#[cfg(feature = "encryption")]
fn record_encryption_key(keys: &mut HashMap<String, String>, path: &str, key: Option<&str>) {
    if let Some(key) = key.filter(|key| !key.is_empty()) {
        keys.insert(path.to_string(), key.to_string());
    }
}

impl DuckLakeTable {
    /// Create a new DuckLake table
    pub fn new(
        table_id: i64,
        table_name: impl Into<String>,
        provider: Arc<dyn MetadataProvider>,
        snapshot_id: i64, // Received from schema
        object_store_url: Arc<ObjectStoreUrl>,
        table_path: String,
    ) -> Result<Self> {
        // File metadata is deliberately deferred until scan(), where it can be
        // consumed and pruned in bounded pages.
        let fields = provider.get_table_fields(table_id, snapshot_id)?;
        let columns = provider.get_table_structure(table_id, snapshot_id)?;
        let column_defaults = validate_column_defaults(&columns)?;
        // Active partition spec (if any) for pruning. Loaded once at the bound
        // snapshot; `None` for unpartitioned tables or catalogs without partitions.
        let partition_spec = provider.get_partition_spec(table_id, snapshot_id)?;
        let physical_schema = Arc::new(apply_initial_default_metadata(
            &build_arrow_schema_from_fields(&fields)?,
            &columns,
            &HashMap::new(),
        ));
        let schema = physical_schema.clone();
        let catalog_statistics = provider.get_table_summary_statistics(table_id, snapshot_id)?;
        // `ducklake_table_stats` and `ducklake_table_column_stats` describe the
        // current table generation. They must not be applied to an older
        // snapshot if a newer commit landed after the catalog was opened.
        let use_current_table_statistics = provider.get_current_snapshot()? == snapshot_id;
        let (table_statistics, _) = build_datafusion_statistics(
            physical_schema.as_ref(),
            &columns,
            &[],
            catalog_statistics,
            use_current_table_statistics,
            false,
        );

        // File metadata — and with it every encryption key — is deferred to the
        // first listing, so the table opens with no keys installed.
        #[cfg(feature = "encryption")]
        let encryption_keys = Arc::new(InstalledEncryptionKeys::default());

        Ok(Self {
            table_id,
            table_name: table_name.into(),
            provider,
            snapshot_id,
            object_store_url,
            table_path,
            snapshot_rebind: None,
            schema,
            physical_schema,
            row_lineage: false,
            columns,
            column_defaults,
            fields,
            name_mapping_cache: Arc::new(std::sync::Mutex::new(HashMap::new())),
            table_statistics,
            partition_spec,
            #[cfg(feature = "encryption")]
            encryption_keys,
            file_read_config_cache: Arc::new(std::sync::Mutex::new(HashMap::new())),
            inlined_materialized_row_count: Arc::new(AtomicUsize::new(0)),
            inlined_absent_through: Arc::new(AtomicI64::new(i64::MIN)),
            read_options: DuckLakeReadOptions::default(),
            delete_memo: None,
            #[cfg(feature = "write")]
            schema_name: None,
            #[cfg(feature = "write")]
            writer: None,
            #[cfg(feature = "write")]
            write_options: crate::table_writer::DuckLakeWriteOptions::default(),
        })
    }

    /// This table with its catalog reads going through `provider`, for one
    /// query.
    ///
    /// Only the provider changes. The clone shares every cache of this table:
    /// its schema, statistics, name mappings, file read configuration and
    /// decryption keys. `provider` must read the same catalog as the table's
    /// own, for example the table's provider bound to one query's read session
    /// with `MulticatalogProvider::with_read_session`, or bound to a
    /// [`crate::CatalogReadMemo`] for one query.
    #[must_use]
    pub fn with_metadata_provider(&self, provider: Arc<dyn MetadataProvider>) -> Self {
        let mut table = self.clone();
        table.provider = provider;
        table
    }

    /// Set how this table reuses what its scans read: by default every scan
    /// reads again each delete file it reaches. See [`DuckLakeReadOptions`].
    /// The table starts with an empty memo.
    pub fn with_read_options(mut self, options: DuckLakeReadOptions) -> Self {
        self.delete_memo = DeletePositionMemo::new(options.delete_memo_bytes);
        self.read_options = options;
        self
    }

    /// Enable / disable the row-lineage feature. When enabled, the table's
    /// public schema includes a trailing `rowid` BIGINT column synthesized
    /// from each row's catalog-recorded `row_id_start + position_in_file`.
    pub fn with_row_lineage(mut self, enabled: bool) -> Self {
        self.row_lineage = enabled;
        self.schema = if enabled {
            let mut fields: Vec<Arc<Field>> =
                self.physical_schema.fields().iter().cloned().collect();
            fields.push(Arc::new(rowid_field()));
            Arc::new(Schema::new(fields))
        } else {
            self.physical_schema.clone()
        };
        self
    }

    /// The inlined rows a scan reads, `filter` narrowing them in the catalog,
    /// with the catalog's next data file id read no later than them.
    ///
    /// Reads nothing when an earlier scan saw that the catalog holds no inlined
    /// rows for this table through this snapshot
    /// ([`Self::inlined_absent_through`]). That spares a warm table without
    /// inlined rows one catalog statement per scan.
    fn scan_inlined_rows(&self, filter: Option<&InlinedFilter>) -> Result<InlinedScanRead> {
        if self.snapshot_id <= self.inlined_absent_through.load(Ordering::Acquire) {
            return Ok(InlinedScanRead::default());
        }
        let read = self.provider.scan_inlined_data_noting_absence(
            self.table_id,
            self.snapshot_id,
            &self.columns,
            filter,
        )?;
        if let Some(absent_through) = read.absent_through {
            self.inlined_absent_through
                .fetch_max(absent_through, Ordering::AcqRel);
        }
        self.inlined_materialized_row_count
            .store(read.scan.materialized_row_count, Ordering::Relaxed);
        Ok(read)
    }

    /// Rows materialized by the most recent metadata-catalog inlined scan.
    #[must_use]
    pub fn inlined_materialized_row_count(&self) -> usize {
        self.inlined_materialized_row_count.load(Ordering::Relaxed)
    }

    /// Index of the synthetic `rowid` column in `self.schema`, when enabled.
    fn rowid_index(&self) -> Option<usize> {
        self.row_lineage
            .then(|| self.physical_schema.fields().len())
    }

    /// The table's live data files (each with its catalog `data_file_id`, any
    /// live delete file, and that delete file's `delete_file_id`) at the snapshot
    /// this table was opened at. The positional-delete flow iterates these: for
    /// each, [`Self::resolve_positions`] finds the rows to delete,
    /// [`Self::read_delete_file_positions`] reads the already-deleted set, and
    /// the union is written back via `set_delete_file` (CAS on `delete_file_id`).
    pub fn files(&self) -> Result<Vec<DuckLakeTableFile>> {
        let files = self
            .provider
            .get_table_files_for_select(self.table_id, self.snapshot_id)?;
        #[cfg(feature = "encryption")]
        self.configure_encryption_factory(&files)?;
        Ok(files)
    }

    /// The live row count of each of `values` of partition column `column`,
    /// at the snapshot this table was opened at, from catalog metadata alone.
    ///
    /// `values` are partition values as the catalog records them: the
    /// DuckDB-canonical text of the partition key, which for an identity key
    /// is the column value itself (`"-1"`, `"42"`, `"us"`). Duplicates are
    /// answered once. Every requested value has an entry.
    ///
    /// A count is [`PartitionRowCount::Exact`] only when the catalog's
    /// per-file counters account for every row a scan at this snapshot would
    /// return for that value, and [`PartitionRowCount::Unknown`] (with the
    /// reason) whenever they might not; unknown is never reported as zero, so
    /// a caller needing the number scans that partition instead. A value no
    /// visible file holds is exact at zero. The module documentation of
    /// [`crate::partition_counts`] lists the rules. Every value is unknown
    /// unless `column` is exactly one key of the table's partition spec at
    /// this snapshot, with the identity transform, and the metadata provider
    /// reads partition counts (the trait default does not). Any visible
    /// inlined row makes every value unknown, and so does a delete file on a
    /// file that also has inlined deletions for that file's value.
    ///
    /// The provider's catalog reads run in one consistent read. No data or
    /// delete file is listed to the caller or opened.
    ///
    /// [`PartitionRowCount::Exact`]: crate::PartitionRowCount::Exact
    /// [`PartitionRowCount::Unknown`]: crate::PartitionRowCount::Unknown
    pub fn partition_live_row_counts(
        &self,
        column: &str,
        values: &[String],
    ) -> Result<std::collections::BTreeMap<String, crate::PartitionRowCount>> {
        use crate::partition_counts::{CountRead, PartitionCountUnknown, resolve_partition_counts};

        let all = |reason| {
            values
                .iter()
                .map(|value| (value.clone(), crate::PartitionRowCount::Unknown(reason)))
                .collect()
        };
        let Some(spec) = self.partition_spec.as_ref() else {
            return Ok(all(PartitionCountUnknown::NotAPartitionKey));
        };
        let Some(key_column) = self
            .columns
            .iter()
            .find(|candidate| candidate.column_name == column)
        else {
            return Ok(all(PartitionCountUnknown::NotAPartitionKey));
        };
        let keys: Vec<_> = spec
            .columns
            .iter()
            .filter(|key| key.column_id == key_column.column_id)
            .collect();
        let key = match keys.as_slice() {
            [] => return Ok(all(PartitionCountUnknown::NotAPartitionKey)),
            [key] => *key,
            _ => return Ok(all(PartitionCountUnknown::AmbiguousKey)),
        };
        if key.transform != crate::PartitionTransform::Identity {
            return Ok(all(PartitionCountUnknown::NotIdentityKey));
        }
        let key_type = key_column.data_type()?;
        if matches!(
            key_type,
            DataType::Float16 | DataType::Float32 | DataType::Float64
        ) {
            return Ok(all(PartitionCountUnknown::FloatKey));
        }
        let (facts, inlined_deletes, head) =
            crate::metadata_provider::read_consistently(&self.provider, |provider| {
                let facts = provider.get_partition_count_facts(
                    self.table_id,
                    self.snapshot_id,
                    spec.partition_id,
                    key.partition_key_index,
                    values,
                )?;
                let (inlined_deletes, head) = match facts {
                    Some(_) => (
                        provider.get_inlined_deletes(self.table_id, self.snapshot_id)?,
                        Some(provider.get_current_snapshot()?),
                    ),
                    None => (Vec::new(), None),
                };
                Ok::<_, crate::DuckLakeError>((facts, inlined_deletes, head))
            })?;
        let read = CountRead {
            snapshot_id: self.snapshot_id,
            at_head: head == Some(self.snapshot_id),
            partition_id: spec.partition_id,
            key_type: &key_type,
        };
        Ok(resolve_partition_counts(
            values,
            &read,
            facts.as_ref(),
            &inlined_deletes,
        ))
    }

    /// The subset of [`Self::files`] whose own catalog statistics permit a match
    /// for `predicate` — every file that could hold a matching row, and none that
    /// is provably empty of them.
    ///
    /// This is the file-level pruning a `SELECT` with the same filter performs,
    /// exposed for callers that drive their own per-file work instead of a scan:
    /// a keyed update, an upsert, or a delete that resolves row positions file by
    /// file with [`Self::resolve_positions`]. It prunes *further* than a scan in
    /// one respect. A scan applies delete files, so it treats a delete-bearing
    /// file's recorded bounds as approximate and keeps the file; these callers do
    /// not apply them, so for them the bounds still hold and the file can be
    /// dropped (see `restate_in_physical_row_space`). Every file a scan would
    /// keep for any other reason is kept here too. Without it such a
    /// caller must open every data file to discover which ones contain a key,
    /// which costs the whole table on every mutation. `predicate` is the same
    /// [`PhysicalExpr`] those callers pass to [`Self::resolve_positions`], so one
    /// expression drives both the file list and the row match; it is resolved
    /// against the table's physical (parquet-backed) columns, without the
    /// synthetic `rowid`.
    ///
    /// Pruning is **fail-open**, and deliberately so: a file is dropped only when
    /// its own statistics *prove* it cannot match. A file with no recorded
    /// statistics, an undecodable partition value, a NULL partition value, or a
    /// bound the catalog only knows approximately is always kept, and any error
    /// building or evaluating the pruning predicate discards the pruning done so
    /// far and returns every file in the page — including files an earlier conjunct
    /// had already excluded, since a failure part-way through leaves no basis for
    /// trusting the exclusions that preceded it. Callers may therefore treat the
    /// result as "these files may match" and must still evaluate `predicate`
    /// against the rows themselves; a mutation that skipped that step could
    /// silently miss a row.
    ///
    /// The one file dropped without consulting statistics is one the catalog
    /// records as holding **no rows** (`record_count` of exactly 0): having no
    /// rows, it cannot hold a matching one. That is a proof rather than an
    /// estimate, so it is the one exclusion the error path above does *not* give
    /// back — such a file is absent from the result whether or not pruning ran, and
    /// whether or not it failed. A file whose row count the catalog leaves unset is
    /// *not* treated as empty; unknown keeps the file, like every other unknown
    /// here.
    ///
    /// How much it prunes depends on how completely the catalog describes the
    /// files. A file that carries no usable bound is kept, while usable bounds on
    /// other files can still prune them.
    ///
    /// It also depends on a cap this call reads from nowhere: an `IN` list longer
    /// than DataFusion's default `max_in_list_size` contributes no bound, because
    /// there is no `Session` here to read the session's value from. A scan passes
    /// its own, so a caller that has raised it gets a superset of the files the
    /// same predicate leaves a scan — fail-open, like everything else here.
    ///
    /// Partition values contribute bounds only on their own partition column, and
    /// only when the table has never been re-partitioned (after a re-partition a
    /// live file's values may belong to a retired spec generation whose key order
    /// differs, so they are ignored rather than risk mis-pruning). A predicate
    /// that does not reference a partition column is therefore never pruned by
    /// partition values.
    ///
    /// One limit on fail-open comes from the catalog rather than from here. A
    /// partition value whose recorded key index falls outside the range of a
    /// signed 32-bit integer is read as key index 0 by the SQLite, PostgreSQL
    /// and MySQL providers rather than skipped, so on such a catalog a bound can
    /// be attributed to the wrong partition column and a file that could match
    /// may be dropped. Nothing in this crate writes such a value; it would take a
    /// catalog produced by other means.
    ///
    /// Files are read from the catalog in bounded pages and pruned page by page,
    /// so peak memory tracks the size of the *result*, not the size of the table.
    ///
    /// One addition, on an encrypted table: the decryption key of every file
    /// this *lists* joins the table's installed set, one path/key pair each.
    /// That is a superset of what it returns — each page's keys are collected
    /// before the in-memory pruning runs over that page, so a file dropped
    /// there leaves its key behind, which is what keeps it openable for a
    /// caller holding it from an earlier listing. The set accumulates across
    /// listings rather than being replaced, so a file this call never listed
    /// keeps the key an earlier listing installed for it — see
    /// `InstalledEncryptionKeys` for why that matters and what bounds it.
    ///
    /// # Resolving positions on the returned files
    ///
    /// The returned list may include a file rewritten by an UPDATE or by
    /// compaction, and that is fine: [`Self::resolve_positions`] reads a file's
    /// true physical row positions and does not depend on a row's position
    /// matching `rowid - row_id_start`, so it is valid for rewritten files too.
    /// A rewritten file needs no special handling here.
    ///
    /// Sees only Parquet data and delete files, never inlined rows or inlined
    /// deletions. On a table with data inlining enabled, use
    /// `DuckLakeTable::keyed_mutation` (with the `write` feature), a scan, or
    /// [`DuckLakeTable::locate_rowids`](crate::DuckLakeTable::locate_rowids)
    /// instead.
    pub fn files_matching(
        &self,
        predicate: &Arc<dyn PhysicalExpr>,
    ) -> Result<Vec<DuckLakeTableFile>> {
        let conjuncts = datafusion::physical_expr::split_conjunction(predicate)
            .into_iter()
            .cloned();
        // Fail open: an un-prunable predicate means "keep everything", never an
        // error the caller could mistake for "no files match".
        let pruning = match self.pruning_predicates(conjuncts, None) {
            Ok(pruning) => pruning,
            Err(error) => {
                tracing::debug!(%error, "skipping predicate-based file pruning");
                Vec::new()
            },
        };
        // The same expression the pruning predicates above were built from,
        // lowered to catalog-statistics SQL so a provider that understands it
        // can stop listing files their statistics rule out — the cost of a
        // selective mutation then tracks the result rather than the table.
        // Fail open here too: `None` means "no SQL filter", and the in-memory
        // pruning still runs over every file that does come back.
        // Identity partition keys narrow the same listing without reading any
        // statistics at all; see `StatsFilter::with_partition_prefilters` for
        // the conditions, which include the same single-generation gate
        // `apply_partition_bounds` applies to the same values.
        let stats_filter =
            stats_filter::lower_predicate(predicate, &self.physical_schema, &self.columns)
                .map(|filter| filter.with_partition_prefilters(self.partition_spec.as_ref()));

        // Decryption keys for the files these pages carry, which is not every
        // file at the snapshot: the catalog filter above leaves files unlisted,
        // and a file that never reaches this loop cannot have its key collected
        // here. The keys that are collected are therefore MERGED into the
        // table's installed set (`install_encryption_keys`), never installed in
        // place of it, so the key of a file an earlier listing did see stays
        // available to whoever holds that file. Readers clone the factory whole
        // (`create_parquet_source`) out of a cell shared with every clone of
        // this table, so replacing it here would strand exactly those keys — a
        // `resolve_positions` on a file `files` returned, or a scan on a clone.
        //
        // Keeping the retained files' keys still costs one path/key pair per
        // encrypted file returned, on top of whatever the table already holds.
        #[cfg(feature = "encryption")]
        let mut encryption_keys = HashMap::new();

        let mut matching = Vec::new();
        // Every page in one consistent read of the catalog
        // (`Self::read_consistently`), so that a merge between two pages
        // cannot list its sources and its output both.
        self.read_consistently(|table| {
            for metadata in table.file_metadata_pages("file matching", stats_filter.as_ref()) {
                let (table_files, mut file_statistics) = self.page_files_with_statistics(metadata?);
                restate_in_physical_row_space(&mut file_statistics, &table_files);
                #[cfg(feature = "encryption")]
                self.collect_encryption_keys(&mut encryption_keys, &table_files)?;
                matching.extend(
                    self.prune_table_files_iteratively(&pruning, &table_files, &file_statistics)
                        .into_iter()
                        .cloned(),
                );
            }
            Ok::<_, crate::DuckLakeError>(())
        })?;
        #[cfg(feature = "encryption")]
        self.install_encryption_keys(encryption_keys);
        Ok(matching)
    }

    pub(crate) fn inlined_data_with_row_ids(
        &self,
    ) -> Result<Vec<crate::metadata_provider::DuckLakeInlinedData>> {
        self.inlined_data_with_row_ids_at(self.snapshot_id)
    }

    /// The inlined rows visible at `snapshot`, with their row ids, read in
    /// this table's columns: a column the rows predate reads as its
    /// `initial_default`, else NULL, and a widened one in its current type.
    pub(crate) fn inlined_data_with_row_ids_at(
        &self,
        snapshot: i64,
    ) -> Result<Vec<crate::metadata_provider::DuckLakeInlinedData>> {
        self.provider
            .get_inlined_data_with_row_ids(self.table_id, snapshot, &self.columns)
    }

    /// The visible inlined rows with their row ids, then the files `list`
    /// lists (each with its data file id, `data_file_id`), read so that a
    /// flush that commits between the two reads moves no row out of both or
    /// into both.
    ///
    /// A flush deletes the rows it moves from the inlined table and registers
    /// their new files from the rows' own snapshots, so files listed before
    /// the rows can miss the moved rows, and files listed after them can hold
    /// rows also read inlined. The rows are read first, with the catalog's next
    /// data file id, and both are read again when the listing holds a file at
    /// or above it ([`DuckLakeInlinedRows::next_file_id`]), as a scan reads
    /// them.
    pub(crate) fn inlined_rows_then_files<F>(
        &self,
        mut list: impl FnMut() -> Result<Vec<F>>,
        data_file_id: impl Fn(&F) -> i64,
    ) -> Result<(Vec<crate::metadata_provider::DuckLakeInlinedData>, Vec<F>)> {
        for _ in 0..SCAN_READ_ATTEMPTS {
            let rows = self.provider.read_inlined_rows(
                self.table_id,
                &self.columns,
                crate::metadata_provider::InlinedRowSelection::VisibleAt(self.snapshot_id),
                None,
            )?;
            let next_file_id = rows_next_file_id(&rows);
            let files = list()?;
            if next_file_id.is_some_and(|next| files.iter().any(|file| data_file_id(file) >= next))
            {
                continue;
            }
            return Ok((rows.into_iter().map(Into::into).collect(), files));
        }
        Err(inlined_rows_kept_moving(&self.table_name))
    }

    /// Run `read` against this table with every catalog read it makes seeing
    /// one state of the catalog: against this table bound to a consistent read
    /// of its provider ([`MetadataProvider::begin_consistent_read`]), or against
    /// this table itself when the provider cannot begin one.
    ///
    /// `read` is synchronous, so the read never spans object-store I/O. It must
    /// read the catalog through the table it is given, never through `self`.
    pub(crate) fn read_consistently<T, E>(
        &self,
        read: impl FnOnce(&DuckLakeTable) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E>
    where
        E: From<crate::DuckLakeError>,
    {
        crate::metadata_provider::read_consistently(&self.provider, |provider| {
            if Arc::ptr_eq(provider, &self.provider) {
                read(self)
            } else {
                read(&self.with_metadata_provider(Arc::clone(provider)))
            }
        })
    }

    /// The catalog reads of one scan: the inlined deletions, the inlined rows
    /// (with their row ids for a `rowid` scan, `with_row_ids`), and every page
    /// of the listing, `stats_filter` narrowing it in the catalog and `pruning`
    /// pruning each page.
    ///
    /// A flush moves inlined rows to files in one commit. Inside a consistent
    /// read the rows and the listing show one state of the catalog. A provider
    /// that cannot begin one reads them in separate statements, so the inlined
    /// rows are read first, with the catalog's next data file id, then the
    /// files: a listed file at or above that id was committed since, and may
    /// hold rows also read inlined, so both are read again. Official DuckLake
    /// reads a scan's inlined rows and files in this order where each of its
    /// statements commits on its own (`DuckLakeMultiFileList::ReadCommittedFiles`
    /// under `CommitsEachStatement`).
    fn scan_catalog_reads(
        &self,
        with_row_ids: bool,
        inlined_filter: Option<&InlinedFilter>,
        stats_filter: Option<&StatsFilter>,
        pruning: &[PruningPredicate],
        nested_pruning: Option<&NestedStatsPruning>,
    ) -> DataFusionResult<ScanCatalogReads> {
        let inlined_deletes = self.inlined_deletes_by_file()?;
        'read: for _ in 0..SCAN_READ_ATTEMPTS {
            let inlined = if with_row_ids {
                ScanInlinedRows::WithRowIds(self.read_inlined_rows_with_row_ids(inlined_filter)?)
            } else {
                ScanInlinedRows::Plain(self.scan_inlined_rows(inlined_filter)?)
            };
            let next_file_id = inlined.next_file_id();
            let mut pages = Vec::new();
            for metadata in self.file_metadata_pages("planning", stats_filter) {
                let metadata = metadata?;
                if written_since(&metadata, next_file_id) {
                    continue 'read;
                }
                let metadata = match nested_pruning {
                    Some(pruning) => pruning.retain_matching(metadata),
                    None => metadata,
                };
                let (table_files, mut file_statistics, mut summary_statistics) =
                    self.page_files_with_both_statistics(metadata);
                #[cfg(feature = "encryption")]
                self.configure_encryption_factory(&table_files)?;
                let kept: HashSet<i64> = self
                    .prune_table_files_iteratively(pruning, &table_files, &file_statistics)
                    .into_iter()
                    .map(|file| file.data_file_id)
                    .collect();
                // Only the kept files' statistics stay, so that a selective
                // scan of a large table holds no more than it plans.
                file_statistics.retain(|data_file_id, _| kept.contains(data_file_id));
                summary_statistics.retain(|data_file_id, _| kept.contains(data_file_id));
                pages.push(ScanPage {
                    files: table_files
                        .into_iter()
                        .filter(|file| kept.contains(&file.data_file_id))
                        .collect(),
                    file_statistics,
                    summary_statistics,
                });
            }
            return Ok(ScanCatalogReads {
                inlined_deletes,
                inlined,
                pages,
            });
        }
        Err(DataFusionError::External(Box::new(
            inlined_rows_kept_moving(&self.table_name),
        )))
    }

    /// Page the catalog's file metadata, optionally handing the provider a
    /// lowered predicate so it can leave provably non-matching files unlisted.
    ///
    /// `filter` is only ever a pre-filter. Every caller still runs the
    /// in-memory [`PruningPredicate`]s over what comes back, because a provider
    /// may ignore the filter entirely (the trait method defaults to doing so)
    /// and because the in-memory pass prunes on things the catalog cannot see —
    /// partition-derived bounds among them.
    fn file_metadata_pages<'a>(
        &'a self,
        page_name: &'static str,
        filter: Option<&'a StatsFilter>,
    ) -> FileMetadataPages<'a> {
        FileMetadataPages {
            provider: self.provider.as_ref(),
            table_id: self.table_id,
            snapshot_id: self.snapshot_id,
            after_data_file_id: None,
            filter,
            page_name,
            finished: false,
        }
    }
    /// Resolve a file path (data or delete file) to its absolute path
    fn resolve_file_path(&self, file: &DuckLakeFileData) -> DataFusionResult<String> {
        resolve_path(&self.table_path, &file.path, file.path_is_relative)
            .map_err(|e| DataFusionError::External(Box::new(e)))
    }

    fn hive_partition_raw_value<'a>(resolved_path: &'a str, source_name: &str) -> Option<&'a str> {
        // Match DuckDB v2.0.1 HivePartitioning::Parse: scan the raw object key,
        // compare raw keys, and leave URL decoding to the value conversion
        // https://github.com/duckdb/duckdb/blob/v2.0.1/src/common/hive_partitioning.cpp
        let mut partition_start = 0;
        let mut equality_sign = 0;
        let mut candidate_partition = true;
        for (index, byte) in resolved_path.bytes().enumerate() {
            if matches!(byte, b'?' | b'\n') {
                candidate_partition = false;
            }
            if matches!(byte, b'/' | b'\\') {
                if candidate_partition && equality_sign > partition_start {
                    let key = &resolved_path[partition_start..equality_sign];
                    if key == source_name {
                        return Some(&resolved_path[equality_sign + 1..index]);
                    }
                }
                partition_start = index + 1;
                candidate_partition = true;
            } else if byte == b'=' {
                if equality_sign > partition_start {
                    candidate_partition = false;
                }
                equality_sign = index;
            }
        }
        None
    }

    fn normalize_hive_hex_integer(value: &str, data_type: &DataType) -> Option<String> {
        if !matches!(
            data_type,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
        ) {
            return None;
        }
        let digits = value
            .strip_prefix("0x")
            .or_else(|| value.strip_prefix("0X"))?;
        if digits.is_empty()
            || digits
                .split('_')
                .any(|part| part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_hexdigit()))
        {
            return None;
        }
        let digits = digits.replace('_', "");
        u128::from_str_radix(&digits, 16)
            .ok()
            .map(|value| value.to_string())
    }

    fn normalize_hive_exponent_decimal(value: &str, data_type: &DataType) -> Option<String> {
        let (precision, scale) = match data_type {
            DataType::Decimal128(precision, scale) | DataType::Decimal256(precision, scale) => {
                (*precision, *scale)
            },
            _ => return None,
        };
        let exponent_index = value.find(['e', 'E'])?;
        if value[exponent_index + 1..].contains(['e', 'E']) {
            return None;
        }
        let exponent = value[exponent_index + 1..].parse::<i32>().ok()?;
        let mantissa = &value[..exponent_index];
        let (negative, mantissa) = if let Some(mantissa) = mantissa.strip_prefix('-') {
            (true, mantissa)
        } else if let Some(mantissa) = mantissa.strip_prefix('+') {
            (false, mantissa)
        } else {
            (false, mantissa)
        };
        let mut components = mantissa.split('.');
        let whole = components.next()?;
        let fraction = components.next().unwrap_or_default();
        if components.next().is_some()
            || (whole.is_empty() && fraction.is_empty())
            || !whole
                .bytes()
                .chain(fraction.bytes())
                .all(|byte| byte.is_ascii_digit())
        {
            return None;
        }
        let digits = format!("{whole}{fraction}");
        let decimal_index = i64::try_from(whole.len()).ok()? + i64::from(exponent);
        let max_expansion = usize::from(precision)
            .saturating_add(usize::from(scale.unsigned_abs()))
            .saturating_add(digits.len())
            .saturating_add(2);
        let leading_zeros = usize::try_from((-decimal_index).max(0)).ok()?;
        let trailing_zeros =
            usize::try_from((decimal_index - i64::try_from(digits.len()).ok()?).max(0)).ok()?;
        if leading_zeros > max_expansion || trailing_zeros > max_expansion {
            return None;
        }

        let mut normalized = String::with_capacity(digits.len() + max_expansion.min(32));
        if negative {
            normalized.push('-');
        }
        if decimal_index <= 0 {
            normalized.push_str("0.");
            normalized.extend(std::iter::repeat_n('0', leading_zeros));
            normalized.push_str(&digits);
        } else if usize::try_from(decimal_index).ok()? >= digits.len() {
            normalized.push_str(&digits);
            normalized.extend(std::iter::repeat_n('0', trailing_zeros));
        } else {
            let decimal_index = usize::try_from(decimal_index).ok()?;
            normalized.push_str(&digits[..decimal_index]);
            normalized.push('.');
            normalized.push_str(&digits[decimal_index..]);
        }
        Some(normalized)
    }

    pub(crate) fn hive_partition_value(
        resolved_path: &str,
        source_name: &str,
        data_type: &DataType,
    ) -> DataFusionResult<ScalarValue> {
        let raw_value = Self::hive_partition_raw_value(resolved_path, source_name).ok_or_else(|| {
            DataFusionError::Execution(format!(
                "column '{source_name}' uses a DuckLake Hive name mapping but is absent from file path '{resolved_path}'"
            ))
        })?;
        let value = percent_decode_str(raw_value).decode_utf8().map_err(|e| {
            DataFusionError::Execution(format!(
                "invalid percent encoding in Hive partition value '{raw_value}': {e}"
            ))
        })?;
        let value = value.into_owned();
        let is_varchar = matches!(
            data_type,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        );
        if value == "__HIVE_DEFAULT_PARTITION__"
            || value.eq_ignore_ascii_case("NULL")
            || (value.is_empty() && !is_varchar)
        {
            return ScalarValue::try_from(data_type);
        }
        let scalar_input = Self::normalize_hive_hex_integer(&value, data_type)
            .or_else(|| Self::normalize_hive_exponent_decimal(&value, data_type))
            .unwrap_or_else(|| value.clone());
        ScalarValue::try_from_string(scalar_input, data_type).map_err(|e| {
            DataFusionError::Execution(format!(
                "failed to parse Hive partition '{source_name}={value}' as {data_type}: {e}"
            ))
        })
    }

    fn mapped_schema(
        &self,
        mapping_id: i64,
        resolved_path: &str,
    ) -> DataFusionResult<SchemaMapping> {
        let mapping = {
            let cached = self.name_mapping_cache.lock().unwrap();
            cached.get(&mapping_id).cloned()
        };
        let mapping = match mapping {
            Some(mapping) => mapping,
            None => {
                let mapping = Arc::new(
                    self.provider
                        .get_name_mapping(mapping_id)
                        .map_err(|e| DataFusionError::External(Box::new(e)))?,
                );
                self.name_mapping_cache
                    .lock()
                    .unwrap()
                    .insert(mapping_id, Arc::clone(&mapping));
                mapping
            },
        };
        if mapping.table_id != self.table_id {
            return Err(DataFusionError::Execution(format!(
                "DuckLake name mapping {mapping_id} belongs to table {}, not table {}",
                mapping.table_id, self.table_id
            )));
        }
        let mapped = build_read_schema_with_name_mapping(&self.fields, mapping.as_ref())
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        let constants = mapped
            .partitions
            .into_iter()
            .map(|partition| {
                Self::hive_partition_value(
                    resolved_path,
                    &partition.source_name,
                    &partition.data_type,
                )
                .map(|value| (partition.logical_name, value))
            })
            .collect::<DataFusionResult<HashMap<_, _>>>()?;
        let schema = normalize_list_element_names(&apply_initial_default_metadata(
            &mapped.schema,
            &self.columns,
            &mapped.names,
        ));
        Ok((Arc::new(schema), mapped.names, constants))
    }

    /// Build a DataFusion file descriptor and attach the catalog's file-level
    /// statistics. `include_rowid` adds an unknown trailing statistic for an
    /// embedded rowid column so the vector still matches the scan schema.
    /// A [`PartitionedFile`] for `file`: its resolved path, validated size, and
    /// the catalog's footer-size hint when it has one.
    fn partitioned_file(&self, file: &DuckLakeFileData) -> DataFusionResult<PartitionedFile> {
        let resolved_path = self.resolve_file_path(file)?;
        let mut pf = PartitionedFile::new(
            &resolved_path,
            validated_file_size(file.file_size_bytes, &resolved_path)?,
        );
        if let Some(hint) = metadata_size_hint(file.footer_size) {
            pf = pf.with_metadata_size_hint(hint);
        }
        Ok(pf)
    }

    fn partitioned_data_file(
        &self,
        table_file: &DuckLakeTableFile,
        include_rowid: bool,
        file_statistics: &HashMap<i64, Arc<Statistics>>,
    ) -> DataFusionResult<PartitionedFile> {
        let mut file = self.partitioned_file(&table_file.file)?;
        if let Some(statistics) = file_statistics.get(&table_file.data_file_id) {
            let statistics = if include_rowid {
                let mut statistics = statistics.as_ref().clone();
                statistics
                    .column_statistics
                    .push(ColumnStatistics::new_unknown());
                Arc::new(statistics)
            } else {
                Arc::clone(statistics)
            };
            file = file.with_statistics(statistics);
        }
        Ok(file)
    }

    /// Split one catalog metadata page into its files and the per-file DataFusion
    /// statistics that drive pruning, with partition-derived bounds folded in.
    ///
    /// Every path that prunes files — planning a scan, and
    /// [`Self::files_matching`] — builds its statistics here, so they all prune
    /// against identical inputs.
    fn page_files_with_statistics(
        &self,
        metadata: Vec<DuckLakeFileMetadata>,
    ) -> (Vec<DuckLakeTableFile>, HashMap<i64, Arc<Statistics>>) {
        // Summary statistics are deliberately NOT built here. This is the
        // keyed-mutation path (`files_matching`), which pages over the whole
        // table; `summary_statistics_from` deep-clones every file's
        // `ColumnStatistics` including each `ScalarValue` bound, so building a
        // map this caller drops immediately would cost one wasted clone per file
        // per mutation.
        let (table_files, pruning, _) = self.page_files_resolved(metadata, false);
        (table_files, pruning)
    }

    /// As [`Self::page_files_with_statistics`], and additionally the per-file
    /// statistics that may be published as the SCAN SUMMARY.
    ///
    /// Two maps rather than one because `Precision` carries two meanings here
    /// that do not coincide. For pruning, `Exact` means "act on this bound"; a
    /// widened bound is still sound because pruning only ever drops a file that
    /// provably cannot match. For the summary, `Exact` means "this IS the
    /// answer", and `AggregateStatistics` returns it verbatim. Bounds that are
    /// safe to prune on are therefore not all safe to answer from, and the
    /// summary map drops the ones that are not:
    ///
    /// - **partition-derived bounds** are omitted, because the summary is built
    ///   before [`Self::apply_partition_bounds`] runs. Official never derives a
    ///   column bound from a partition value, and a bound synthesised from
    ///   whatever a writer stamped into `ducklake_file_partition_value` has no
    ///   business answering `max(col)`.
    /// - **bounds on types a writer may widen** are dropped — see
    ///   [`bound_may_be_widened`].
    /// - **every bound on a file carrying deletes** is dropped, because the
    ///   catalog's bounds are never tightened when rows are removed, so the
    ///   extreme may name a row that is gone. This mirrors official's
    ///   `min_max_exact` gate.
    /// - **`num_rows`** comes from [`file_summary_row_count`], which is
    ///   `Absent` for a file with deletes and refuses the `value_count`
    ///   fallback, so it is never an overcount after a DELETE.
    fn page_files_with_both_statistics(
        &self,
        metadata: Vec<DuckLakeFileMetadata>,
    ) -> PagedFileStatistics {
        self.page_files_resolved(metadata, true)
    }

    /// Shared body of the two page resolvers; `want_summary` decides whether the
    /// (cloning) summary map is built at all.
    fn page_files_resolved(
        &self,
        metadata: Vec<DuckLakeFileMetadata>,
        want_summary: bool,
    ) -> PagedFileStatistics {
        let mut catalog_file_statistics = Vec::new();
        let mut table_files = Vec::with_capacity(metadata.len());
        for DuckLakeFileMetadata {
            file,
            column_statistics,
        } in metadata
        {
            table_files.push(file);
            catalog_file_statistics.extend(column_statistics);
        }
        let (_, mut file_statistics) = build_datafusion_statistics(
            self.physical_schema.as_ref(),
            &self.columns,
            &table_files,
            DuckLakeStatistics {
                files: catalog_file_statistics,
                ..Default::default()
            },
            false,
            true,
        );
        // Derived from the PRISTINE per-file statistics, before partition bounds
        // are folded in below.
        let summary_statistics = if want_summary {
            self.summary_statistics_from(&table_files, &file_statistics)
        } else {
            HashMap::new()
        };
        // Synthesize per-file bounds from partition values so partition columns
        // prune even when a file carries no parquet-derived column statistics.
        self.apply_partition_bounds(&table_files, &mut file_statistics);
        (table_files, file_statistics, summary_statistics)
    }

    /// Narrow the pruning statistics of each file to what may be published as a
    /// scan summary. See [`Self::page_files_with_both_statistics`] for why the
    /// two differ.
    fn summary_statistics_from(
        &self,
        table_files: &[DuckLakeTableFile],
        file_statistics: &HashMap<i64, Arc<Statistics>>,
    ) -> HashMap<i64, Arc<Statistics>> {
        let mut summary = HashMap::with_capacity(table_files.len());
        for file in table_files {
            let Some(pruning) = file_statistics.get(&file.data_file_id) else {
                continue;
            };
            let mut statistics = pruning.as_ref().clone();
            statistics.num_rows = file_summary_row_count(file);
            let has_deletes = file.delete_file.is_some();
            for (index, column) in statistics.column_statistics.iter_mut().enumerate() {
                let widened = self
                    .physical_schema
                    .fields()
                    .get(index)
                    .is_none_or(|field| bound_may_be_widened(field.data_type()));
                if has_deletes || widened {
                    column.min_value = Precision::Absent;
                    column.max_value = Precision::Absent;
                }
            }
            summary.insert(file.data_file_id, Arc::new(statistics));
        }
        summary
    }

    /// Inject partition-derived min/max bounds into per-file statistics so the
    /// existing pruning path ([`Self::prune_table_files_iteratively`]) can drop
    /// partition files that cannot match a predicate on a partition column.
    ///
    /// For each file's `partition_values`, map the value through the active spec to
    /// a source-column min/max envelope ([`crate::partition::PartitionTransform::source_bounds`]
    /// — `identity` exact, `year` a range; other transforms contribute nothing and
    /// the file is kept). Only fills a column bound the catalog left `Absent`, so
    /// real parquet-derived statistics (tighter, and already prunable) are always
    /// preserved. A NULL partition value or an unmappable column is skipped. A bound
    /// is marked `Exact` only when `min == max` (a genuine single-value extreme);
    /// a widened envelope stays `Inexact` so it can never corrupt MIN/MAX-from-
    /// statistics. Either way the envelope satisfies `min <= every row <= max`, so a
    /// file is never wrongly dropped.
    fn apply_partition_bounds(
        &self,
        table_files: &[DuckLakeTableFile],
        file_statistics: &mut HashMap<i64, Arc<Statistics>>,
    ) {
        let Some(spec) = self.partition_spec.as_ref() else {
            return;
        };
        // Only prune when the spec's key→column mapping is known to apply to every
        // live file (a single spec generation ever). After a re-partition a file's
        // values could belong to a retired generation with a different key order,
        // so mapping them through the current spec could mis-prune — skip pruning
        // then (the write path still uses the live spec via `insert_into`).
        if !spec.prune_safe {
            return;
        }
        for file in table_files {
            if file.partition_values.is_empty() {
                continue;
            }
            let mut updates: Vec<(usize, ScalarValue, ScalarValue)> = Vec::new();
            for (key_index, value) in &file.partition_values {
                let Some(value) = value.as_deref() else {
                    continue; // NULL partition value: cannot bound, keep the file.
                };
                let Some(column) = spec
                    .columns
                    .iter()
                    .find(|c| c.partition_key_index == *key_index)
                else {
                    continue;
                };
                let Some(index) = self
                    .columns
                    .iter()
                    .position(|c| c.column_id == column.column_id)
                else {
                    continue;
                };
                let data_type = self.physical_schema.field(index).data_type();
                if let Some((min, max)) = column.transform.source_bounds(value, data_type) {
                    updates.push((index, min, max));
                }
            }
            if updates.is_empty() {
                continue;
            }
            let Some(stats) = file_statistics.get_mut(&file.data_file_id) else {
                continue;
            };
            let stats = Arc::make_mut(stats);
            for (index, min, max) in updates {
                let Some(column_statistics) = stats.column_statistics.get_mut(index) else {
                    continue;
                };
                // Mark the bound `Exact` ONLY when the file holds a single value for
                // the column (`min == max`, e.g. `identity` or an integer `year`
                // column) — then min/max ARE the true extremes, safe both for pruning
                // (`PrunableStatistics` prunes only on `Exact`) and for MIN/MAX-from-
                // statistics. A widened envelope (e.g. `year` on a timestamp) is
                // `Inexact`: it must never be treated as the exact extreme, or
                // `SELECT max(ts)` could be answered from the year boundary. `Inexact`
                // does not prune, so widened partition bounds rely on real column
                // statistics (which DuckLake writers produce) for pruning.
                let exact = min == max;
                if matches!(column_statistics.min_value, Precision::Absent) {
                    column_statistics.min_value = if exact {
                        Precision::Exact(min)
                    } else {
                        Precision::Inexact(min)
                    };
                }
                if matches!(column_statistics.max_value, Precision::Absent) {
                    column_statistics.max_value = if exact {
                        Precision::Exact(max)
                    } else {
                        Precision::Inexact(max)
                    };
                }
            }
        }
    }

    /// Return the files whose catalog column statistics prove they may contain
    /// rows matching every predicate.
    ///
    /// This complements the parquet opener's execution-time `FilePruner`, which
    /// uses the same statistics to skip reading non-matching files. Pruning here
    /// shrinks the physical plan itself, including its file count and aggregate
    /// estimates, so downstream planning sees only the relevant files.
    ///
    /// A file with a live delete file has `Inexact` statistics because its
    /// recorded min/max may cover deleted rows, and such a file is kept — unless
    /// the caller has already re-stated those bounds for a reader that does not
    /// apply deletes, which [`DuckLakeTable::files_matching`] does. A file is
    /// only removed when its own exact statistics prove it cannot match, and any
    /// pruning error abandons the whole attempt: it returns `candidates` — every
    /// input file bar the proven-empty ones — and so gives back files an earlier
    /// conjunct had already excluded, rather than trusting exclusions made before
    /// the failure.
    ///
    /// Files the catalog records as holding no rows are dropped up front by
    /// [`file_is_known_empty`], before any statistics are consulted. That
    /// exclusion rests on a proof rather than on statistics, which is why
    /// `candidates` (not `table_files`) is what both the no-predicates and the
    /// error path return: it is the one narrowing no return path here gives back.
    fn prune_table_files_iteratively<'a>(
        &self,
        predicates: &[PruningPredicate],
        table_files: &'a [DuckLakeTableFile],
        file_statistics: &HashMap<i64, Arc<Statistics>>,
    ) -> Vec<&'a DuckLakeTableFile> {
        // The candidate set every path below falls back to: the input minus the
        // files proven empty. Dropping those is not a pruning decision that can be
        // wrong, so it holds even when pruning is skipped entirely.
        let candidates: Vec<&'a DuckLakeTableFile> = table_files
            .iter()
            .filter(|file| !file_is_known_empty(file))
            .collect();
        let mut retained = candidates.clone();
        if predicates.is_empty() {
            return retained;
        }

        loop {
            let count_before = retained.len();
            for predicate in predicates {
                let mask = match self.file_pruning_mask_for(predicate, &retained, file_statistics) {
                    Ok(mask) => mask,
                    Err(e) => {
                        tracing::debug!(error = %e, "skipping plan-time file pruning");
                        return candidates;
                    },
                };
                debug_assert_eq!(mask.len(), retained.len());
                retained = retained
                    .into_iter()
                    .zip(mask)
                    .filter_map(|(file, keep)| keep.then_some(file))
                    .collect();
            }
            if retained.len() == count_before {
                return retained;
            }
        }
    }

    /// Convert scan filters into physical conjuncts against `physical_schema`.
    ///
    /// The single place `scan`'s logical filters become physical expressions.
    /// Both plan-time pruning paths read the result — the catalog-side
    /// statistics filter that narrows the listing query and the in-memory
    /// [`PruningPredicate`]s that run over what it returns — so building them
    /// once is what stops the two disagreeing about what the predicate is.
    fn physical_conjuncts(
        &self,
        state: &dyn Session,
        filters: &[Expr],
    ) -> DataFusionResult<Vec<Arc<dyn PhysicalExpr>>> {
        let df_schema = DFSchema::try_from(self.physical_schema.as_ref().clone())?;
        // Each conjunct converts on its own. One that cannot be expressed over
        // the parquet-backed columns (a predicate on the synthetic `rowid`) is
        // left out, which only weakens pruning: every remaining conjunct is still
        // implied by the whole filter, and the filter is re-applied above the scan.
        Ok(filters
            .iter()
            .flat_map(datafusion::logical_expr::utils::split_conjunction)
            .filter_map(
                |expr| match state.create_physical_expr(expr.clone(), &df_schema) {
                    Ok(physical) => Some(physical),
                    Err(error) => {
                        tracing::debug!(%error, %expr, "conjunct left out of plan-time pruning");
                        None
                    },
                },
            )
            .collect())
    }

    /// Build one [`PruningPredicate`] per conjunct against `physical_schema` (the
    /// parquet-backed columns, excluding the synthetic rowid) — the schema the
    /// per-file statistics are indexed by. The single place pruning predicates
    /// are constructed, whether the conjuncts came from scan filters or from a
    /// caller's own expression.
    ///
    /// `max_in_list_size` caps how long an `IN` list may be before it stops
    /// contributing a bound; a longer one prunes nothing. A scan passes the
    /// session's `datafusion.execution.parquet.max_in_list_size`, so file-level
    /// pruning here and row-group pruning in the reader answer to one setting.
    /// `None` keeps DataFusion's own default, for the callers that have no
    /// session to read it from.
    fn pruning_predicates(
        &self,
        conjuncts: impl IntoIterator<Item = Arc<dyn PhysicalExpr>>,
        max_in_list_size: Option<usize>,
    ) -> DataFusionResult<Vec<PruningPredicate>> {
        conjuncts
            .into_iter()
            .map(|conjunct| {
                let mut builder = PruningPredicateBuilder::new()
                    .with_file_schema(Arc::clone(&self.physical_schema));
                if let Some(max_in_list_size) = max_in_list_size {
                    builder = builder.with_max_in_list_size(max_in_list_size);
                }
                builder.try_build(conjunct)
            })
            .collect()
    }

    /// Build a `PruningPredicate` from `filters` and evaluate it against every
    /// file's catalog statistics, returning a keep/drop mask 1:1 with
    /// `self.table_files` (`true` = keep). Filters and statistics are both keyed
    /// to `physical_schema` (the parquet-backed columns, excluding the synthetic
    /// rowid), matching how `file_statistics` is indexed.
    fn file_pruning_mask_for(
        &self,
        pruning: &PruningPredicate,
        table_files: &[&DuckLakeTableFile],
        file_statistics: &HashMap<i64, Arc<Statistics>>,
    ) -> DataFusionResult<Vec<bool>> {
        // A file lacking recorded statistics (e.g. written before statistics
        // were produced) contributes `new_unknown`, which the predicate treats
        // as "cannot prune" — the file is kept.
        let per_file: Vec<Arc<Statistics>> = table_files
            .iter()
            .map(|tf| {
                file_statistics
                    .get(&tf.data_file_id)
                    .map(Arc::clone)
                    .unwrap_or_else(|| Arc::new(Statistics::new_unknown(&self.physical_schema)))
            })
            .collect();
        let stats = FilePruningStatistics::new(per_file, Arc::clone(&self.physical_schema));
        pruning.prune(&stats)
    }

    /// Create a ParquetSource with encryption support if enabled and needed
    /// Build the parquet source for a scan, with the table's encryption factory
    /// attached when one is installed, and a [`CachedParquetFileReaderFactory`]
    /// attached so the scan reads footers through `state`'s shared
    /// file-metadata cache instead of re-fetching them per file per query.
    ///
    /// Accepts either a plain file schema or a [`TableSchema`] — the latter is
    /// how a *positional* scan asks the reader for the physical-position virtual
    /// column (see [`positional_table_schema`]).
    fn create_parquet_source(
        &self,
        state: &dyn Session,
        schema: impl Into<TableSchema>,
    ) -> DataFusionResult<ParquetSource> {
        let reader_factory = cached_parquet_reader_factory(state, self.object_store_url.as_ref())?;
        #[cfg(feature = "encryption")]
        if let Some(factory) = self.encryption_keys.factory.get() {
            return Ok(session_parquet_source(state, schema)
                .with_encryption_factory(Arc::clone(factory))
                .with_parquet_file_reader_factory(reader_factory));
        }
        Ok(session_parquet_source(state, schema).with_parquet_file_reader_factory(reader_factory))
    }

    fn scan_config_builder(&self, source: Arc<dyn FileSource>) -> FileScanConfigBuilder {
        FileScanConfigBuilder::new(self.object_store_url.as_ref().clone(), source)
            .with_expr_adapter(Some(Arc::new(DuckLakeDefaultExprAdapterFactory)))
    }

    /// Add each file's decryption key — and that of its live delete file — to
    /// `keys`, resolving paths the same way the readers do. Separate from
    /// installation so a caller reading the catalog in pages can accumulate keys
    /// across every page and install the whole set once.
    #[cfg(feature = "encryption")]
    fn collect_encryption_keys(
        &self,
        keys: &mut HashMap<String, String>,
        table_files: &[DuckLakeTableFile],
    ) -> Result<()> {
        for table_file in table_files {
            let resolved_path = resolve_path(
                &self.table_path,
                &table_file.file.path,
                table_file.file.path_is_relative,
            )?;
            record_encryption_key(
                keys,
                &resolved_path,
                table_file.file.encryption_key.as_deref(),
            );
            if let Some(delete_file) = &table_file.delete_file {
                let path = resolve_path(
                    &self.table_path,
                    &delete_file.path,
                    delete_file.path_is_relative,
                )?;
                record_encryption_key(keys, &path, delete_file.encryption_key.as_deref());
            }
        }
        Ok(())
    }

    /// Merge one listing's keys into the table's installed set.
    ///
    /// Merging, not replacing: a listing covers only the files it was given —
    /// one page of a scan, or the files the catalog filter left in a
    /// [`Self::files_matching`] page — and a reader may still be holding a file
    /// from an earlier one. See [`InstalledEncryptionKeys`].
    ///
    /// Cost is one insert per path. The factory looks keys up in the same map,
    /// so it is attached once — on the first encrypted file the table lists —
    /// and never rebuilt. A factory owning a copy would instead have every page
    /// of a scan clone every key collected so far, which over P pages of k keys
    /// is k*P*(P+1)/2 entry clones: a 245-page listing of a 1M-file encrypted
    /// table would copy 1.2x10^8 path/key pairs to install 1x10^6.
    ///
    /// A listing that carries no keys does not even take the lock, which is
    /// every page of the unencrypted tables that make up the common case.
    #[cfg(feature = "encryption")]
    fn install_encryption_keys(&self, keys: HashMap<String, String>) {
        if keys.is_empty() {
            return;
        }
        self.encryption_keys.keys.write().unwrap().extend(keys);
        // The first encrypted file this table has listed. Every listing after
        // it reuses this factory, which resolves paths through the map just
        // extended — so the keys it serves and the keys installed are one set,
        // not two that could disagree.
        self.encryption_keys.factory.get_or_init(|| {
            Arc::new(DuckLakeEncryptionFactory::shared(Arc::clone(
                &self.encryption_keys.keys,
            ))) as Arc<dyn EncryptionFactory>
        });
    }

    /// Collect and install the decryption keys of the files in one listing.
    #[cfg(feature = "encryption")]
    fn configure_encryption_factory(&self, table_files: &[DuckLakeTableFile]) -> Result<()> {
        let mut keys = HashMap::new();
        self.collect_encryption_keys(&mut keys, table_files)?;
        self.install_encryption_keys(keys);
        Ok(())
    }

    /// Present a positional scan of one file under catalog names and types.
    ///
    /// `columns` are the catalog column indices `plan` reads, in the order it
    /// reads them; they become the leading output fields, and every field of
    /// `plan` after them (the position column) passes through as it is.
    fn present_file_read_config(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        file_cfg: &FileReadConfig,
        columns: &[usize],
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let defaults = self.mapped_nested_defaults(&file_cfg.read_schema, Some(columns))?;
        let mut output_fields: Vec<Arc<Field>> = columns
            .iter()
            .map(|&index| Arc::clone(&self.physical_schema.fields()[index]))
            .collect();
        output_fields.extend(plan.schema().fields().iter().skip(columns.len()).cloned());
        Ok(Arc::new(
            ColumnRenameExec::new_with_constants(
                plan,
                Arc::new(Schema::new(output_fields)),
                file_cfg.name_mapping.clone(),
                file_cfg.constants.clone(),
            )
            .with_defaults(defaults),
        ))
    }

    /// Scan `data_file` and return the physical positions of rows matching
    /// `predicate`, without applying delete files. These are the positions used
    /// by a delete file's `pos` column and
    /// [`crate::metadata_writer::MetadataWriter::set_delete_file`].
    ///
    /// `predicate` is pushed into the reader for row-group/bloom pruning only
    /// when `predicate_is_prunable` allows: never for a float predicate
    /// (footer bounds exclude NaN, and a hidden NaN row is one a DELETE fails to
    /// delete), and never for a file carrying a physical rename. Otherwise the
    /// whole file is scanned.
    ///
    /// Valid for every data file, including one rewritten by an UPDATE or by
    /// compaction. A delete file's `pos` is the row's **physical** index in the
    /// data file it targets, and that is the space this method returns and the
    /// space the delete filters (`LazyDeleteFilterExec`,
    /// [`crate::delete_filter::DeleteFilterExec`]) filter in — neither
    /// consults `row_id_start` nor a rowid. A rewritten file's rowids are
    /// therefore irrelevant here: they may be non-contiguous, or ordered
    /// differently from the rows they sit on, without affecting which physical
    /// row a resolved position names.
    ///
    /// Sees only Parquet data and delete files, never inlined rows or inlined
    /// deletions. On a table with data inlining enabled, use
    /// `DuckLakeTable::keyed_mutation` (with the `write` feature), a scan, or
    /// [`DuckLakeTable::locate_rowids`](crate::DuckLakeTable::locate_rowids)
    /// instead.
    pub async fn resolve_positions(
        &self,
        state: &dyn Session,
        data_file: &DuckLakeFileData,
        predicate: Arc<dyn datafusion::physical_expr::PhysicalExpr>,
    ) -> DataFusionResult<HashSet<i64>> {
        let PositionalMatch {
            mut batches,
            evaluated,
            data_columns,
            pos_idx,
            ..
        } = self
            .positional_match(state, data_file, &predicate, false)
            .await?;
        // Batch by batch: only the matching positions are kept, never the
        // file's key columns, so a file is matched in the memory of its
        // batches in flight and its matching positions, whatever its size.
        let mut positions = HashSet::new();
        while let Some(batch) = futures::StreamExt::next(&mut batches).await {
            let batch = batch?;
            let evaluated_batch = batch.project(&data_columns)?;
            let mask = evaluated
                .evaluate(&evaluated_batch)?
                .into_array(batch.num_rows())?;
            let mask = mask
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| {
                    DataFusionError::Execution(
                        "resolve_positions: predicate did not evaluate to a boolean".to_string(),
                    )
                })?;
            let pos = batch
                .column(pos_idx)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| {
                    DataFusionError::Internal("physical-position column is not Int64".to_string())
                })?;
            for i in 0..batch.num_rows() {
                // A NULL predicate result is treated as non-match (SQL semantics).
                if mask.is_valid(i) && mask.value(i) {
                    positions.insert(pos.value(i));
                }
            }
        }
        Ok(positions)
    }

    /// [`Self::resolve_positions`] as a stream: the positions of `data_file`
    /// whose rows match `predicate`, a scan batch's at a time, each scan
    /// batch's bytes taken from `reservation` while it is matched (a charge
    /// it refuses fails the stream). The positions are distinct, in no order.
    #[cfg(feature = "write")]
    pub(crate) async fn positions_matching(
        &self,
        state: &dyn Session,
        data_file: &DuckLakeFileData,
        predicate: Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        reservation: datafusion::execution::memory_pool::MemoryReservation,
    ) -> DataFusionResult<futures::stream::BoxStream<'static, DataFusionResult<Int64Array>>> {
        let PositionalMatch {
            batches,
            evaluated,
            data_columns,
            pos_idx,
            ..
        } = self
            .positional_match(state, data_file, &predicate, false)
            .await?;
        let matched = futures::StreamExt::filter_map(batches, move |batch| {
            let matched = (|| {
                let batch = batch?;
                let bytes = batch.get_array_memory_size();
                reservation.try_grow(bytes)?;
                let found = (|| {
                    let mask = evaluated
                        .evaluate(&batch.project(&data_columns)?)?
                        .into_array(batch.num_rows())?;
                    let mask = mask
                        .as_any()
                        .downcast_ref::<BooleanArray>()
                        .ok_or_else(|| {
                            DataFusionError::Execution(
                                "keyed match: predicate did not evaluate to a boolean".to_string(),
                            )
                        })?;
                    // A NULL predicate result is a non-match (SQL semantics).
                    let mask = match mask.null_count() {
                        0 => mask.clone(),
                        _ => arrow::compute::prep_null_mask_filter(mask),
                    };
                    if mask.true_count() == 0 {
                        return Ok(None);
                    }
                    let positions = arrow::compute::filter(batch.column(pos_idx), &mask)?;
                    let positions = positions
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .cloned()
                        .ok_or_else(|| {
                            DataFusionError::Internal(
                                "physical-position column is not Int64".to_string(),
                            )
                        })?;
                    Ok(Some(positions))
                })();
                reservation.shrink(bytes);
                found
            })();
            futures::future::ready(matched.transpose())
        });
        Ok(Box::pin(matched))
    }

    /// The positional scan [`Self::resolve_positions`] matches `predicate`
    /// over: `data_file`'s rows, delete files not applied, as the data columns
    /// the predicate needs, the embedded rowid when `with_row_ids` and the
    /// file embeds one, and the physical position.
    async fn positional_match(
        &self,
        state: &dyn Session,
        data_file: &DuckLakeFileData,
        predicate: &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        with_row_ids: bool,
    ) -> DataFusionResult<PositionalMatch> {
        // Positional scan of the data file: read the data columns `predicate`
        // needs and the reader-produced physical row position, WITHOUT applying
        // any delete files. The caller evaluates `predicate` per batch and
        // keeps the physical positions of matching rows — exactly the `pos`
        // values a positional delete file records.
        //
        // `predicate` is expressed against the table's logical column order
        // (column index i = the i-th logical/data field); `Column::evaluate` is
        // index-based, so it resolves against the read batch regardless of any
        // physical rename. `ROW_POS_COLUMN_NAME` is appended last and is never
        // referenced by the predicate.
        //
        // The projection is only the data columns the predicate references —
        // see `positional_read_columns` — then the position column. On a file
        // that embeds a rowid column that column sits last in `read_schema`,
        // past every data column, so it is never projected.
        let file_cfg = self.build_file_read_config(state, data_file).await?;

        let (table_schema, pos_table_idx, _pos_name) = positional_table_schema_reserving(
            file_cfg.read_schema.clone(),
            self.physical_schema
                .fields()
                .iter()
                .map(|field| field.name().as_str()),
        );
        let (columns, evaluated) = self.positional_read_columns(predicate, &file_cfg)?;
        let mut proj = columns.clone();
        // The embedded rowid sits last in `read_schema`; it is read between
        // the data columns and the position, where the presenting node passes
        // it through with the position.
        let row_id_idx =
            (with_row_ids && file_cfg.embedded_rowid_parquet_name.is_some()).then(|| {
                proj.push(file_cfg.read_schema.fields().len() - 1);
                proj.len() - 1
            });
        proj.push(pos_table_idx);
        let pos_idx = proj.len() - 1;

        // Hand the predicate to the reader when it is safe to prune on, so a
        // DELETE/UPDATE reads only the row groups that can contain matches
        // instead of every row of the file. Positions stay true under pruning
        // because the reader derives them from row-group offsets, and a row the
        // reader drops could not have matched anyway.
        //
        // The reader takes the ORIGINAL predicate, not `evaluated`: a pushed
        // predicate is bound against `table_schema` — every data column in
        // catalog order, whatever the projection — so its indices are the
        // catalog's. `evaluated` is bound against the narrower batch this plan
        // emits.
        let mut source = self.create_parquet_source(state, table_schema)?;
        if self.predicate_is_prunable(predicate, &file_cfg) {
            source = source.with_predicate(Arc::clone(predicate));
        }

        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
            self.scan_config_builder(Arc::new(source))
                .with_file_group(FileGroup::new(vec![self.partitioned_file(data_file)?]))
                .with_projection_indices(Some(proj))?
                .build(),
        );
        let plan = self.split_across_partitions(plan, state, &file_cfg)?;

        let plan = self.present_file_read_config(plan, &file_cfg, &columns)?;

        let batches = datafusion::physical_plan::execute_stream(plan, state.task_ctx())?;

        // The predicate is evaluated on its data columns alone, never on the
        // position column. Batch width is semantic here: the predicate was
        // planned against the N catalog columns, a `LambdaVariable`'s index is
        // its slot after those N, and a higher-order function takes any index
        // below the batch width for a captured outer column. A full-width scan
        // evaluates on exactly N columns; a narrowed one on M <= N, so every
        // lambda index (>= N >= M) falls past the batch either way. With the
        // position column appended, the full-width batch would be N + 1 wide and
        // the first lambda parameter — or a `Column` at index N — would bind to
        // the positions. `project` preserves the row count, which the
        // column-free (literal) case relies on.
        let data_columns: Vec<usize> = (0..columns.len()).collect();
        Ok(PositionalMatch {
            batches,
            evaluated,
            columns,
            data_columns,
            row_id_idx,
            pos_idx,
        })
    }

    /// The rows of `table_file` matching `predicate`, read as
    /// [`Self::resolve_positions`] reads them (delete files not applied, only
    /// the columns the predicate needs), each batch's matches with their
    /// physical positions and rowids: the embedded rowid where the file
    /// embeds one, else `row_id_start + position`.
    ///
    /// Errors, as [`Self::build_update_scan`] does, for a file with neither.
    #[cfg(feature = "write")]
    pub(crate) async fn match_rows_with_row_ids(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        predicate: &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        reservation: datafusion::execution::memory_pool::MemoryReservation,
    ) -> DataFusionResult<futures::stream::BoxStream<'static, DataFusionResult<MatchedFileRows>>>
    {
        let PositionalMatch {
            batches,
            evaluated,
            columns,
            data_columns,
            row_id_idx,
            pos_idx,
        } = self
            .positional_match(state, &table_file.file, predicate, true)
            .await?;
        let row_id_start = table_file.row_id_start;
        if row_id_idx.is_none() && row_id_start.is_none() {
            return Err(DataFusionError::Execution(format!(
                "File \"{}\" has no embedded `_ducklake_internal_row_id` column and no \
                 `row_id_start` in the catalog — cannot preserve row lineage through UPDATE",
                table_file.file.path
            )));
        }
        let columns: Arc<[usize]> = columns.into();
        let int64 = |column: &ArrayRef, what: &str| {
            column
                .as_any()
                .downcast_ref::<Int64Array>()
                .cloned()
                .ok_or_else(|| DataFusionError::Internal(format!("{what} column is not Int64")))
        };
        let matched = futures::StreamExt::filter_map(batches, move |batch| {
            let matched = (|| {
                let batch = batch?;
                // The scan batch is charged while it is matched.
                let bytes = batch.get_array_memory_size();
                reservation.try_grow(bytes)?;
                let _charged = scopeguard_shrink(&reservation, bytes);
                let data = batch.project(&data_columns)?;
                let mask = evaluated.evaluate(&data)?.into_array(batch.num_rows())?;
                let mask = mask
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .ok_or_else(|| {
                        DataFusionError::Execution(
                            "keyed match: predicate did not evaluate to a boolean".to_string(),
                        )
                    })?;
                // A NULL predicate result is a non-match (SQL semantics).
                let mask = match mask.null_count() {
                    0 => mask.clone(),
                    _ => arrow::compute::prep_null_mask_filter(mask),
                };
                if mask.true_count() == 0 {
                    return Ok(None);
                }
                let matched = arrow::compute::filter_record_batch(&batch, &mask)?;
                let positions = int64(matched.column(pos_idx), "physical-position")?;
                let row_ids = match (row_id_idx, row_id_start) {
                    (Some(index), _) => int64(matched.column(index), "embedded rowid")?,
                    (None, Some(start)) => positions
                        .values()
                        .iter()
                        .map(|position| {
                            start.checked_add(*position).ok_or_else(|| {
                                DataFusionError::Execution(format!(
                                    "row id of position {position} overflows from the file's \
                                     row_id_start {start}"
                                ))
                            })
                        })
                        .collect::<DataFusionResult<Vec<i64>>>()?
                        .into(),
                    (None, None) => unreachable!("checked before the scan"),
                };
                Ok(Some(MatchedFileRows {
                    columns: Arc::clone(&columns),
                    data: matched.project(&data_columns)?,
                    positions,
                    row_ids,
                }))
            })();
            futures::future::ready(matched.transpose())
        });
        Ok(Box::pin(matched))
    }

    /// Read a delete file and return EVERY physical row position it marks
    /// deleted (the `pos` column), whatever snapshot recorded each deletion.
    /// Callers use this to form the cumulative (prior ∪ new) position set when
    /// superseding a data file's live delete file via
    /// [`crate::metadata_writer::MetadataWriter::set_delete_file`]: a delete file
    /// official DuckLake wrote can hold deletions made after this table's
    /// snapshot, and a superseding file that left them out would restore those
    /// rows.
    ///
    /// The delete file is already associated with a specific data file via
    /// metadata; only `pos` is read (the `file_path` column is documentation).
    pub async fn read_delete_file_positions(
        &self,
        state: &dyn Session,
        delete_file: &DuckLakeFileData,
    ) -> DataFusionResult<HashSet<i64>> {
        self.read_delete_file_positions_at(state, delete_file, None)
            .await
    }

    /// Every position `delete_file` deletes, with the snapshot it records for
    /// the position, or `None` where it records none.
    pub(crate) async fn read_delete_file_entries(
        &self,
        state: &dyn Session,
        delete_file: &DuckLakeFileData,
    ) -> DataFusionResult<HashMap<i64, Option<i64>>> {
        let (scan, resolved_delete_path) = self.delete_file_scan(state, delete_file)?;
        let entries = read_delete_entries(
            &scan,
            &state.task_ctx(),
            self.object_store_url.as_ref(),
            &resolved_delete_path,
        )
        .await?;
        Ok(entries.into_iter().collect())
    }

    /// The number of rows data file `file` holds, from its Parquet footer: for
    /// a file whose catalog row records no `record_count`.
    pub(crate) async fn data_file_row_count(
        &self,
        state: &dyn Session,
        file: &DuckLakeFileData,
    ) -> DataFusionResult<i64> {
        let resolved = resolve_path(&self.table_path, &file.path, file.path_is_relative)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        let facts = read_parquet_footer_facts(
            state,
            self.object_store_url.as_ref(),
            &resolved,
            Some(file.file_size_bytes),
            file.footer_size,
            file.encryption_key.as_deref(),
        )
        .await
        .map_err(|e| e.context(format!("reading the row count of data file {resolved}")))?;
        Ok(facts.row_count)
    }

    /// The most bytes a row of data file `file` takes decoded, by its
    /// footer (kept in the session's file-metadata cache): of its row
    /// groups, the largest estimate per row, each column chunk taken at its
    /// physical type's width (a byte array at the bytes its values held
    /// before encoding, where the writer recorded them, else its
    /// uncompressed size, and a 4-byte offset each). 0 for a file of no
    /// rows.
    #[cfg(feature = "restore")]
    pub(crate) async fn data_file_widest_row(
        &self,
        state: &dyn Session,
        file: &DuckLakeFileData,
    ) -> DataFusionResult<usize> {
        use datafusion::parquet::basic::Type as PhysicalType;
        let resolved = resolve_path(&self.table_path, &file.path, file.path_is_relative)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        #[cfg(feature = "encryption")]
        let encryption_key = file.encryption_key.as_deref();
        #[cfg(not(feature = "encryption"))]
        let encryption_key = None;
        let metadata = fetch_parquet_metadata(
            state,
            self.object_store_url.as_ref(),
            &resolved,
            Some(file.file_size_bytes),
            file.footer_size,
            encryption_key,
            None,
        )
        .await?;
        Ok(metadata
            .row_groups()
            .iter()
            .filter(|group| group.num_rows() > 0)
            .map(|group| {
                let rows = u64::try_from(group.num_rows()).unwrap_or(1);
                let bytes: u64 = group
                    .columns()
                    .iter()
                    .map(|column| {
                        let width = match column.column_descr().physical_type() {
                            PhysicalType::BOOLEAN => return rows.div_ceil(8),
                            PhysicalType::INT32 | PhysicalType::FLOAT => 4,
                            PhysicalType::INT64 | PhysicalType::DOUBLE => 8,
                            PhysicalType::INT96 => 12,
                            PhysicalType::FIXED_LEN_BYTE_ARRAY => {
                                u64::try_from(column.column_descr().type_length()).unwrap_or(0)
                            },
                            PhysicalType::BYTE_ARRAY => {
                                let values = column
                                    .unencoded_byte_array_data_bytes()
                                    .unwrap_or_else(|| column.uncompressed_size());
                                return u64::try_from(values).unwrap_or(0) + 4 * rows;
                            },
                        };
                        width * rows
                    })
                    .sum();
                usize::try_from(bytes.div_ceil(rows)).unwrap_or(usize::MAX)
            })
            .max()
            .unwrap_or(0))
    }

    /// The `begin_snapshot` of delete file `delete_file_id`.
    pub(crate) fn delete_file_begin_snapshot(&self, delete_file_id: i64) -> DataFusionResult<i64> {
        self.provider
            .get_delete_file_begin_snapshot(delete_file_id)
            .map_err(|error| DataFusionError::External(Box::new(error)))?
            .ok_or_else(|| {
                DataFusionError::Execution(format!(
                    "delete file {delete_file_id} is not in the catalog"
                ))
            })
    }

    /// The positions a delete file removes from a read at this table's
    /// snapshot: those whose recorded deletion snapshot, where the file records
    /// one, is not after it. For read paths only; a write that supersedes the
    /// file takes [`Self::read_delete_file_positions`].
    async fn read_visible_delete_file_positions(
        &self,
        state: &dyn Session,
        delete_file: &DuckLakeFileData,
    ) -> DataFusionResult<HashSet<i64>> {
        self.read_delete_file_positions_at(state, delete_file, Some(self.snapshot_id))
            .await
    }

    async fn read_delete_file_positions_at(
        &self,
        state: &dyn Session,
        delete_file: &DuckLakeFileData,
        read_snapshot: Option<i64>,
    ) -> DataFusionResult<HashSet<i64>> {
        let (scan, resolved_delete_path) = self.delete_file_scan(state, delete_file)?;
        read_delete_positions(
            &scan,
            &state.task_ctx(),
            self.object_store_url.as_ref(),
            &resolved_delete_path,
            read_snapshot,
        )
        .await
    }

    /// The scan of `delete_file`'s `(file_path, pos)` rows, and its resolved
    /// path. Building it reads nothing.
    pub(crate) fn delete_file_scan(
        &self,
        state: &dyn Session,
        delete_file: &DuckLakeFileData,
    ) -> DataFusionResult<(Arc<dyn ExecutionPlan>, String)> {
        self.delete_file_scan_selecting(state, delete_file, None)
    }

    /// [`Self::delete_file_scan`] reading only the rows of `selection`, when
    /// given, and of them only the pages that hold them.
    fn delete_file_scan_selecting(
        &self,
        state: &dyn Session,
        delete_file: &DuckLakeFileData,
        selection: Option<datafusion::parquet::arrow::arrow_reader::RowSelection>,
    ) -> DataFusionResult<(Arc<dyn ExecutionPlan>, String)> {
        let resolved_delete_path = self.resolve_file_path(delete_file)?;
        let mut pf = PartitionedFile::new(
            &resolved_delete_path,
            validated_file_size(delete_file.file_size_bytes, &resolved_delete_path)?,
        );
        if let Some(hint) = metadata_size_hint(delete_file.footer_size) {
            pf = pf.with_metadata_size_hint(hint);
        }
        // DataSourceExec over our own ParquetSource, which carries the
        // encryption factory.
        let mut source = self.create_parquet_source(state, delete_file_read_schema())?;
        // A selective read takes only the positions and their snapshots: the
        // `file_path` column names the one data file every row deletes from.
        let projection = selection.as_ref().map(|_| vec![1, 2]);
        if let Some(selection) = selection {
            source = source.with_parquet_file_reader_factory(cached_parquet_reader_factory(
                state,
                self.object_store_url.as_ref(),
            )?);
            pf = pf.with_extension(
                datafusion::datasource::physical_plan::parquet::ParquetRowSelection::new(selection),
            );
        }
        let file_scan_config =
            FileScanConfigBuilder::new(self.object_store_url.as_ref().clone(), Arc::new(source))
                .with_file_group(FileGroup::new(vec![pf]))
                .with_projection_indices(projection)?
                .build();
        Ok((
            DataSourceExec::from_data_source(file_scan_config),
            resolved_delete_path,
        ))
    }

    pub(crate) fn inlined_deletes_by_file(&self) -> DataFusionResult<HashMap<i64, HashSet<i64>>> {
        let deletes = self
            .provider
            .get_inlined_deletes(self.table_id, self.snapshot_id)
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
        let mut by_file: HashMap<i64, HashSet<i64>> = HashMap::new();
        for delete in deletes {
            if delete.data_file_id < 0 || delete.row_id < 0 {
                return Err(DataFusionError::Execution(format!(
                    "inlined delete has invalid file_id {} and row_id {}",
                    delete.data_file_id, delete.row_id
                )));
            }
            by_file
                .entry(delete.data_file_id)
                .or_default()
                .insert(delete.row_id);
        }
        Ok(by_file)
    }

    async fn deleted_positions_for_file(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        inlined_positions: Option<&HashSet<i64>>,
    ) -> DataFusionResult<HashSet<i64>> {
        let mut positions = inlined_positions.cloned().unwrap_or_default();
        if let Some(delete_file) = &table_file.delete_file {
            positions.extend(
                self.read_visible_delete_file_positions(state, delete_file)
                    .await?,
            );
        }
        // Positions are NOT filtered against the file's recorded `record_count`,
        // for two reasons that point the same way.
        //
        // Dropping one would un-delete its row whenever `record_count`
        // under-states the file — the position disappears, nothing matches the
        // row, and a deleted row comes back. And dropping the only position
        // empties the set, which routes the file to the plain-scan branch below,
        // where no delete filtering happens at all.
        //
        // Official does not filter them either: its `SetMaxRowCount` clamp is
        // unreachable, since `DuckLakeFileListEntry::max_row_count` is never
        // assigned anywhere in its tree. It reads every physical row, applies
        // deletes, and lets `count(*)` disagree with its own scan on a corrupt
        // count.
        //
        // The statistics side handles the mismatch instead, without touching
        // execution — see `DeleteFilterExec::deleted_in_range`, the filter the
        // name-mapped partial-file read this serves builds from these positions.
        Ok(positions)
    }

    /// The number of rows `file`'s footer records, read once per table.
    pub(crate) async fn file_row_count(
        &self,
        state: &dyn Session,
        file: &DuckLakeFileData,
    ) -> DataFusionResult<i64> {
        Ok(self.build_file_read_config(state, file).await?.row_count)
    }

    /// Whether `file` was rewritten — by an UPDATE or by compaction — rather
    /// than only ever inserted. A rewritten file embeds its rows' original row
    /// ids as a reserved parquet column (tagged with
    /// [`ROW_ID_PARQUET_FIELD_ID`]); an insert-only file does not.
    ///
    /// This answers where a row's *rowid* comes from — the embedded column when
    /// there is one, `row_id_start + physical position` otherwise — and nothing
    /// more. It is **not** a precondition for [`Self::resolve_positions`] or for a
    /// keyed mutation. A delete file's `pos` is a row's physical index in the data
    /// file, and a rewrite leaves that meaningful: the rewritten file's rows sit
    /// at `0..n-1` exactly as any other file's do. What a rewrite does disturb is
    /// the rowid *sequence* — `rewrite_data_files` drops deleted rows, so the
    /// surviving rowids carry holes and no longer satisfy
    /// `rowid = row_id_start + position` (the catalog records no `row_id_start`
    /// for such a file at all). That is precisely why positions, not rowids, are
    /// what a delete file records.
    ///
    /// Reads the file's parquet footer once and memoizes the answer.
    pub async fn file_has_embedded_rowid(
        &self,
        state: &dyn Session,
        file: &DuckLakeFileData,
    ) -> DataFusionResult<bool> {
        let cfg = self.build_file_read_config(state, file).await?;
        Ok(cfg.embedded_rowid_parquet_name.is_some())
    }

    /// Where `table_file`'s rows take their `rowid` from: an embedded
    /// `_ducklake_internal_row_id` column, which official DuckLake's reader
    /// prefers whatever the catalog records, else the catalog's
    /// `row_id_start` plus the row's position. A file that embeds row ids may
    /// still record a `row_id_start` (a flush or merge records its smallest
    /// row id), so the catalog alone cannot tell; this reads the file's footer
    /// once and memoizes the answer. `None` when the file has neither.
    pub async fn file_row_id_layout(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
    ) -> DataFusionResult<Option<crate::rowid_lookup::RowIdLayout>> {
        if self
            .file_has_embedded_rowid(state, &table_file.file)
            .await?
        {
            return Ok(Some(crate::rowid_lookup::RowIdLayout::Embedded));
        }
        Ok(table_file.row_id_start.map(|row_id_start| {
            crate::rowid_lookup::RowIdLayout::Positional {
                row_id_start,
            }
        }))
    }

    /// The positions of `table_file` deleted at this table's snapshot: its
    /// live delete file's, as of the snapshot, and `inlined`, its deletions
    /// in `ducklake_inlined_delete_<table_id>`.
    pub(crate) async fn deleted_positions_at_snapshot(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        inlined: Option<&HashSet<i64>>,
    ) -> DataFusionResult<HashSet<i64>> {
        self.deleted_positions_for_file(state, table_file, inlined)
            .await
    }

    /// The positions of `candidates` that `table_file` has deleted at this
    /// table's snapshot: by its live delete file, as of the snapshot, or by
    /// `inlined`, its inlined deletions. The same positions as
    /// [`Self::deleted_positions_at_snapshot`] keeps of `candidates`.
    ///
    /// With the table's delete memo ([`DuckLakeReadOptions`]) the delete
    /// file's positions are taken from the memo, or read whole and kept in
    /// it, as a scan keeps them. Without it, only the row groups and pages of
    /// the delete file whose `pos` statistics may hold a candidate are read.
    /// The rows read are counted in `accounting`.
    pub(crate) async fn deleted_positions_among(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        inlined: Option<&HashSet<i64>>,
        candidates: &HashSet<i64>,
        accounting: &crate::rowid_lookup::RowIdReadAccounting<'_>,
    ) -> DataFusionResult<HashSet<i64>> {
        let mut deleted: HashSet<i64> = inlined
            .map(|inlined| {
                candidates
                    .iter()
                    .filter(|position| inlined.contains(position))
                    .copied()
                    .collect()
            })
            .unwrap_or_default();
        let Some(delete_file) = &table_file.delete_file else {
            return Ok(deleted);
        };
        let read_snapshot = Some(self.snapshot_id);
        let resolved_path = self.resolve_file_path(delete_file)?;
        let context = state.task_ctx();
        #[cfg(feature = "encryption")]
        let encryption_key = delete_file.encryption_key.as_deref();
        #[cfg(not(feature = "encryption"))]
        let encryption_key = None;
        let metadata = match fetch_parquet_metadata(
            state,
            self.object_store_url.as_ref(),
            &resolved_path,
            Some(delete_file.file_size_bytes),
            delete_file.footer_size,
            encryption_key,
            Some(datafusion::parquet::file::metadata::PageIndexPolicy::Optional),
        )
        .await
        {
            Ok(metadata) => metadata,
            Err(error) => {
                return Err(crate::lazy_delete_filter::classify_delete_file_read_error(
                    &context,
                    self.object_store_url.as_ref(),
                    &resolved_path,
                    error,
                )
                .await);
            },
        };
        let rows = usize::try_from(metadata.file_metadata().num_rows()).unwrap_or(0);

        // The memo serves a file it holds, and keeps one it can hold: such a
        // file is read whole once. One it cannot hold is read as without a
        // memo, so a memo over its budget costs no more than none.
        if let Some(memo) = &self.delete_memo {
            if let Some(positions) =
                memo.get(table_file.data_file_id, &resolved_path, read_snapshot)
            {
                deleted.extend(
                    candidates
                        .iter()
                        .filter(|position| positions.contains(position)),
                );
                return Ok(deleted);
            }
            if memo.fits(table_file.data_file_id, &resolved_path, rows) {
                let (scan, path) = self.delete_file_scan(state, delete_file)?;
                // What the read holds, charged before it starts: the entries
                // it collects, a batch at a time, and the set it builds. The
                // set is the memo's, within the memo's budget, once kept.
                let entry = std::mem::size_of::<(i64, Option<i64>)>();
                let batch = state.config().batch_size().saturating_mul(3 * entry);
                let charge = crate::delete_memo::set_bytes_for(rows)
                    .saturating_add(rows.saturating_mul(entry))
                    .saturating_add(batch);
                accounting.try_grow(charge)?;
                let read = read_delete_positions(
                    &scan,
                    &context,
                    self.object_store_url.as_ref(),
                    &path,
                    read_snapshot,
                )
                .await;
                accounting.shrink(charge);
                let mut positions = read?;
                positions.shrink_to_fit();
                let positions = Arc::new(positions);
                accounting.decoded(rows);
                memo.insert(table_file.data_file_id, &path, read_snapshot, &positions);
                deleted.extend(
                    candidates
                        .iter()
                        .filter(|position| positions.contains(position)),
                );
                return Ok(deleted);
            }
        }

        let mut sorted: Vec<i64> = candidates.iter().copied().collect();
        sorted.sort_unstable();
        let selection = delete_pos_selection(&metadata, &sorted);
        if selection
            .as_ref()
            .is_some_and(|selection| !selection.selects_any())
        {
            return Ok(deleted);
        }
        let (scan, path) = self.delete_file_scan_selecting(state, delete_file, selection)?;
        crate::lazy_delete_filter::for_each_delete_batch(
            &scan,
            &context,
            self.object_store_url.as_ref(),
            &path,
            |batch, entries| {
                accounting.decoded(batch.num_rows());
                // Charged while held; only the candidates' deletions are kept.
                let held = batch.get_array_memory_size()
                    + entries.capacity() * std::mem::size_of::<(i64, Option<i64>)>();
                accounting.try_grow(held)?;
                deleted.extend(
                    entries
                        .into_iter()
                        .filter(|(position, snapshot)| {
                            candidates.contains(position)
                                && snapshot.is_none_or(|snapshot| snapshot <= self.snapshot_id)
                        })
                        .map(|(position, _)| position),
                );
                accounting.shrink(held);
                Ok(())
            },
        )
        .await?;
        Ok(deleted)
    }

    /// The rows of `table_file` whose embedded rowid is one of `wanted`
    /// (`sorted` holds the same ids, ascending and distinct), as
    /// `(position, embedded rowid, embedded snapshot)`, or `None` when the
    /// file embeds no row ids. With `with_snapshot` (a partial file read at a
    /// snapshot before its last), the snapshot is read too, a NULL one as
    /// `None`; a file without the column fails, as official's reader does.
    /// Delete files are not applied.
    ///
    /// Reads only the row groups and pages whose `rowid` statistics may hold
    /// one of `wanted` ([`embedded_row_id_selection`]), as official's reader
    /// skips row groups by them, and keeps only the matching rows.
    pub(crate) async fn embedded_rows_matching(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        wanted: &HashSet<i64>,
        sorted: &[i64],
        with_snapshot: bool,
        accounting: &crate::rowid_lookup::RowIdReadAccounting<'_>,
    ) -> DataFusionResult<Option<Vec<(i64, i64, Option<i64>)>>> {
        let file_cfg = self.build_file_read_config(state, &table_file.file).await?;
        if file_cfg.embedded_rowid_parquet_name.is_none() {
            return Ok(None);
        }
        if with_snapshot && file_cfg.embedded_snapshot_parquet_name.is_none() {
            return Err(missing_snapshot_column(table_file, self.snapshot_id));
        }
        if let Some((min, max)) = file_cfg.embedded_row_id_bounds
            && !any_id_within(sorted, min, max)
        {
            return Ok(Some(Vec::new()));
        }
        let selection = self
            .embedded_row_id_candidates(state, &table_file.file, sorted)
            .await?;
        if selection
            .as_ref()
            .is_some_and(|selection| !selection.selects_any())
        {
            return Ok(Some(Vec::new()));
        }
        let snapshot_name = file_cfg
            .embedded_snapshot_parquet_name
            .clone()
            .filter(|_| with_snapshot);
        let read_schema = match &snapshot_name {
            Some(name) => {
                let mut fields: Vec<Arc<Field>> =
                    file_cfg.read_schema.fields().iter().cloned().collect();
                fields.push(Arc::new(Field::new(name, DataType::Int64, true)));
                Arc::new(Schema::new(fields))
            },
            None => Arc::clone(&file_cfg.read_schema),
        };
        let (table_schema, pos_table_idx, _pos_name) = positional_table_schema_reserving(
            read_schema.clone(),
            self.physical_schema
                .fields()
                .iter()
                .map(|field| field.name().as_str()),
        );
        let mut proj = vec![file_cfg.read_schema.fields().len() - 1];
        if snapshot_name.is_some() {
            proj.push(read_schema.fields().len() - 1);
        }
        proj.push(pos_table_idx);
        let mut file = self.partitioned_file(&table_file.file)?;
        let mut source = self.create_parquet_source(state, table_schema)?;
        if let Some(selection) = selection {
            // The offset index tells the reader which pages hold the selected
            // rows, so only those are fetched and decoded.
            source = source.with_parquet_file_reader_factory(cached_parquet_reader_factory(
                state,
                self.object_store_url.as_ref(),
            )?);
            file = file.with_extension(
                datafusion::datasource::physical_plan::parquet::ParquetRowSelection::new(selection),
            );
        }
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
            self.scan_config_builder(Arc::new(source))
                .with_file_group(FileGroup::new(vec![file]))
                .with_projection_indices(Some(proj))?
                .build(),
        );
        let int64 = |batch: &RecordBatch, index: usize| -> DataFusionResult<Int64Array> {
            let column = arrow::compute::cast(batch.column(index), &DataType::Int64)?;
            Ok(column
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("cast to Int64")
                .clone())
        };
        let mut rows = Vec::new();
        let mut stream = datafusion::physical_plan::execute_stream(plan, state.task_ctx())?;
        while let Some(batch) = futures::StreamExt::next(&mut stream).await {
            let batch = batch?;
            accounting.decoded(batch.num_rows());
            // Charged while held; the rows kept of it are charged below.
            let held = batch.get_array_memory_size();
            accounting.try_grow(held)?;
            let before = rows.len();
            let row_ids = int64(&batch, 0)?;
            let snapshots = snapshot_name
                .is_some()
                .then(|| int64(&batch, 1))
                .transpose()?;
            let positions = int64(&batch, batch.num_columns() - 1)?;
            for row in 0..batch.num_rows() {
                if row_ids.is_null(row) || !wanted.contains(&row_ids.value(row)) {
                    continue;
                }
                let snapshot = snapshots
                    .as_ref()
                    .and_then(|snapshots| snapshots.is_valid(row).then(|| snapshots.value(row)));
                rows.push((positions.value(row), row_ids.value(row), snapshot));
            }
            accounting.shrink(held);
            accounting
                .try_grow((rows.len() - before) * std::mem::size_of::<(i64, i64, Option<i64>)>())?;
        }
        Ok(Some(rows))
    }

    /// The rows of `file` whose embedded `rowid` statistics may hold one of
    /// `sorted` ([`embedded_row_id_selection`]), from its footer and page
    /// index, kept in the session's file-metadata cache. `None` when the
    /// file has nothing to prune by.
    async fn embedded_row_id_candidates(
        &self,
        state: &dyn Session,
        file: &DuckLakeFileData,
        sorted: &[i64],
    ) -> DataFusionResult<Option<datafusion::parquet::arrow::arrow_reader::RowSelection>> {
        let resolved_path = self.resolve_file_path(file)?;
        #[cfg(feature = "encryption")]
        let encryption_key = file.encryption_key.as_deref();
        #[cfg(not(feature = "encryption"))]
        let encryption_key = None;
        let metadata = fetch_parquet_metadata(
            state,
            self.object_store_url.as_ref(),
            &resolved_path,
            Some(file.file_size_bytes),
            file.footer_size,
            encryption_key,
            Some(datafusion::parquet::file::metadata::PageIndexPolicy::Optional),
        )
        .await?;
        Ok(embedded_row_id_selection(&metadata, sorted))
    }

    /// [`embedded_row_id_guesses`] of `file`, from its footer and page index,
    /// kept in the session's file-metadata cache.
    pub(crate) async fn embedded_row_id_guesses(
        &self,
        state: &dyn Session,
        file: &DuckLakeFileData,
        sorted: &[i64],
    ) -> DataFusionResult<HashMap<i64, i64>> {
        let resolved_path = self.resolve_file_path(file)?;
        #[cfg(feature = "encryption")]
        let encryption_key = file.encryption_key.as_deref();
        #[cfg(not(feature = "encryption"))]
        let encryption_key = None;
        let metadata = fetch_parquet_metadata(
            state,
            self.object_store_url.as_ref(),
            &resolved_path,
            Some(file.file_size_bytes),
            file.footer_size,
            encryption_key,
            Some(datafusion::parquet::file::metadata::PageIndexPolicy::Optional),
        )
        .await?;
        Ok(embedded_row_id_guesses(&metadata, sorted))
    }

    /// The positions of `table_file` holding a row not visible at this
    /// table's snapshot: for a partial file (one whose `partial_max` lies past
    /// the snapshot, as a merge of files from several snapshots writes it),
    /// the rows whose embedded `_ducklake_internal_snapshot_id` is past it or
    /// NULL, which official's `<=` snapshot filter leaves out too. Empty for
    /// any other file, whose rows all predate the snapshot.
    pub(crate) async fn positions_inserted_later(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
    ) -> DataFusionResult<HashSet<i64>> {
        self.positions_inserted_later_among(state, table_file, None, None)
            .await
    }

    /// [`Self::positions_inserted_later`] among `among` alone, when given:
    /// only the pages holding those positions are read. The rows read are
    /// counted in `accounting`.
    pub(crate) async fn positions_inserted_later_among(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        among: Option<&HashSet<i64>>,
        accounting: Option<&crate::rowid_lookup::RowIdReadAccounting<'_>>,
    ) -> DataFusionResult<HashSet<i64>> {
        if table_file
            .partial_max
            .is_none_or(|max| max <= self.snapshot_id)
        {
            return Ok(HashSet::new());
        }
        let file_cfg = self.build_file_read_config(state, &table_file.file).await?;
        let Some(snapshot_name) = file_cfg.embedded_snapshot_parquet_name.clone() else {
            return Err(missing_snapshot_column(table_file, self.snapshot_id));
        };
        let mut fields: Vec<Arc<Field>> = file_cfg.read_schema.fields().iter().cloned().collect();
        fields.push(Arc::new(Field::new(&snapshot_name, DataType::Int64, true)));
        let read_schema = Arc::new(Schema::new(fields));
        let (table_schema, pos_table_idx, _pos_name) = positional_table_schema_reserving(
            read_schema.clone(),
            self.physical_schema
                .fields()
                .iter()
                .map(|field| field.name().as_str()),
        );
        let mut source = self.create_parquet_source(state, table_schema)?;
        let mut file = self.partitioned_file(&table_file.file)?;
        if let Some(among) = among {
            // Sized from the footer, so the selection covers exactly the
            // file's physical rows.
            let rows = file_cfg.row_count;
            source = source.with_parquet_file_reader_factory(cached_parquet_reader_factory(
                state,
                self.object_store_url.as_ref(),
            )?);
            file = file.with_extension(
                datafusion::datasource::physical_plan::parquet::ParquetRowSelection::new(
                    crate::rowid_lookup::positions_selection(among, rows),
                ),
            );
        }
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
            self.scan_config_builder(Arc::new(source))
                .with_file_group(FileGroup::new(vec![file]))
                .with_projection_indices(Some(vec![read_schema.fields().len() - 1, pos_table_idx]))?
                .build(),
        );
        let mut later = HashSet::new();
        let mut stream = datafusion::physical_plan::execute_stream(plan, state.task_ctx())?;
        while let Some(batch) = futures::StreamExt::next(&mut stream).await {
            let batch = batch?;
            let held = batch.get_array_memory_size();
            if let Some(accounting) = accounting {
                accounting.decoded(batch.num_rows());
                // Charged while held.
                accounting.try_grow(held)?;
            }
            let batch = &batch;
            let snapshots = arrow::compute::cast(batch.column(0), &DataType::Int64)?;
            let snapshots = snapshots
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("cast to Int64");
            let positions = arrow::compute::cast(batch.column(1), &DataType::Int64)?;
            let positions = positions
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("cast to Int64");
            for row in 0..batch.num_rows() {
                if snapshots.is_null(row) || snapshots.value(row) > self.snapshot_id {
                    later.insert(positions.value(row));
                }
            }
            if let Some(accounting) = accounting {
                accounting.shrink(held);
            }
        }
        Ok(later)
    }

    /// The rows of `table_file` at `positions`, as `[physical columns...,
    /// rowid]`, each with its `rowid` as the table's scans read it. Rows its
    /// delete files or `inlined` deletions remove, and rows inserted after
    /// this table's snapshot, are left out.
    #[cfg(feature = "write")]
    pub(crate) async fn read_file_rows_at(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        positions: &HashSet<i64>,
        inlined: Option<&HashSet<i64>>,
    ) -> DataFusionResult<Vec<RecordBatch>> {
        let later = self
            .positions_inserted_later_among(state, table_file, Some(positions), None)
            .await?;
        // Read only the pages that hold `positions`: a lookup of a few rows
        // should not decode the whole file. The selection must cover exactly
        // the file's physical rows, so it is sized from the footer (cached
        // after the first read), not from the catalog's record count.
        let rows = self.file_row_count(state, &table_file.file).await?;
        let selection = crate::rowid_lookup::positions_selection(positions, rows);
        let scan = self
            .build_update_scan_selecting(state, table_file, false, inlined, None, Some(selection))
            .await?;
        let batches =
            datafusion::physical_plan::collect(Arc::clone(&scan.scan), state.task_ctx()).await?;
        let out_schema = rewrite_output_schema(&self.physical_schema);
        let mut out = Vec::new();
        for batch in &batches {
            let Some(rewritten) =
                rewrite_scanned_batch(&self.physical_schema, &out_schema, &scan, batch, None, &[])?
            else {
                continue;
            };
            let keep = BooleanArray::from(
                rewritten
                    .positions
                    .iter()
                    .map(|position| positions.contains(position) && !later.contains(position))
                    .collect::<Vec<_>>(),
            );
            let kept = arrow::compute::filter_record_batch(&rewritten.batch, &keep)?;
            if kept.num_rows() > 0 {
                out.push(kept);
            }
        }
        Ok(out)
    }

    /// The catalog columns `columns` (indices into the table's physical
    /// columns, each at most once) of `table_file`'s rows at `positions`, under
    /// the table's types, each batch paired with its rows' physical positions.
    ///
    /// Reads only the pages of `columns` that hold `positions`, and resolves
    /// each column as a scan does: a file with a name mapping through its
    /// mapping (Hive constants and nested defaults included), any other file by
    /// field id as the reader opens it, so a renamed column reads its old
    /// values, a column or struct child the file predates reads its initial
    /// default, and a narrower stored type is widened. Applies no deletion and
    /// no snapshot filter: the caller passes only positions of rows visible at
    /// this table's snapshot.
    pub(crate) async fn read_file_columns_at(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        positions: &HashSet<i64>,
        columns: &[usize],
        accounting: &crate::rowid_lookup::RowIdReadAccounting<'_>,
    ) -> DataFusionResult<Vec<(Vec<ArrayRef>, Int64Array)>> {
        // The selection must cover exactly the file's physical rows, so it is
        // sized from the footer (kept by the table after the first read), not
        // from the catalog's record count.
        let rows = self.file_row_count(state, &table_file.file).await?;
        let selection = crate::rowid_lookup::positions_selection(positions, rows);
        let (read_schema, name_mapping, constants, resolved_by_field_id) =
            match table_file.file.mapping_id {
                Some(mapping_id) => {
                    let resolved_path = self.resolve_file_path(&table_file.file)?;
                    let (read_schema, name_mapping, constants) =
                        self.mapped_schema(mapping_id, &resolved_path)?;
                    (read_schema, name_mapping, constants, false)
                },
                None => (
                    Arc::clone(&self.physical_schema),
                    HashMap::new(),
                    HashMap::new(),
                    true,
                ),
            };
        let (table_schema, pos_table_idx, _pos_name) = positional_table_schema_reserving(
            Arc::clone(&read_schema),
            self.physical_schema
                .fields()
                .iter()
                .map(|field| field.name().as_str()),
        );
        // Both read schemas are one field per physical column in catalog
        // order, so a catalog index is a read-schema index.
        let mut proj: Vec<usize> = columns.to_vec();
        proj.push(pos_table_idx);
        let source = self
            .create_parquet_source(state, table_schema)?
            .with_parquet_file_reader_factory(cached_parquet_reader_factory(
                state,
                self.object_store_url.as_ref(),
            )?);
        let file = self.partitioned_file(&table_file.file)?.with_extension(
            datafusion::datasource::physical_plan::parquet::ParquetRowSelection::new(selection),
        );
        let mut builder = self
            .scan_config_builder(Arc::new(source))
            .with_file_group(FileGroup::new(vec![file]))
            .with_projection_indices(Some(proj))?;
        if resolved_by_field_id {
            builder = builder.with_expr_adapter(Some(Arc::new(FieldIdExprAdapterFactory::new(
                &self.columns,
            ))));
        }
        let mut plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(builder.build());
        let mut output_fields: Vec<Arc<Field>> = columns
            .iter()
            .map(|&index| Arc::clone(&self.physical_schema.fields()[index]))
            .collect();
        output_fields.extend(plan.schema().fields().iter().skip(columns.len()).cloned());
        let output_schema = Arc::new(Schema::new(output_fields));
        if !name_mapping.is_empty() || !constants.is_empty() || plan.schema() != output_schema {
            let defaults = if resolved_by_field_id {
                HashMap::new()
            } else {
                self.mapped_nested_defaults(&read_schema, Some(columns))?
            };
            plan = Arc::new(
                ColumnRenameExec::new_with_constants(plan, output_schema, name_mapping, constants)
                    .with_defaults(defaults),
            );
        }
        let mut out = Vec::new();
        let mut stream = datafusion::physical_plan::execute_stream(plan, state.task_ctx())?;
        while let Some(batch) = futures::StreamExt::next(&mut stream).await {
            let batch = batch?;
            accounting.decoded(batch.num_rows());
            // Charged while the batch is held; what it keeps is charged
            // below, once filtered.
            let held = batch.get_array_memory_size();
            accounting.try_grow(held)?;
            let kept = self.keep_read_positions(&batch, positions, columns);
            accounting.shrink(held);
            if let Some((values, kept)) = kept? {
                accounting.try_grow(
                    values
                        .iter()
                        .map(|column| column.get_array_memory_size())
                        .sum::<usize>()
                        + kept.get_array_memory_size(),
                )?;
                out.push((values, kept));
            }
        }
        Ok(out)
    }

    /// The rows of `batch` (read columns `columns`, then the position) at one
    /// of `positions`, under the table's types, with their positions; `None`
    /// when it holds none.
    fn keep_read_positions(
        &self,
        batch: &RecordBatch,
        positions: &HashSet<i64>,
        columns: &[usize],
    ) -> DataFusionResult<Option<(Vec<ArrayRef>, Int64Array)>> {
        let read_positions = arrow::compute::cast(batch.column(columns.len()), &DataType::Int64)?;
        let read_positions = read_positions
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| {
                DataFusionError::Internal("physical-position column is not Int64".into())
            })?;
        // The selection names exactly `positions`; the filter keeps that
        // true whatever rows the reader returns around them.
        let keep = BooleanArray::from(
            read_positions
                .values()
                .iter()
                .map(|position| positions.contains(position))
                .collect::<Vec<_>>(),
        );
        if keep.true_count() == 0 {
            return Ok(None);
        }
        let mut values = Vec::with_capacity(columns.len());
        for (output, &index) in columns.iter().enumerate() {
            let column = arrow::compute::filter(batch.column(output), &keep)?;
            values.push(compact(crate::column_rename::coerce_column(
                &column,
                self.physical_schema.field(index).data_type(),
            )?)?);
        }
        let kept = compact(arrow::compute::filter(read_positions, &keep)?)?;
        let kept = kept
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| {
                DataFusionError::Internal("physical-position column is not Int64".into())
            })?
            .clone();
        Ok(Some((values, kept)))
    }

    /// Roll one scan group's per-file catalog statistics up into the group- and
    /// scan-level [`Statistics`] DataFusion's cost-based rules read.
    ///
    /// Without this a scan reports [`Statistics::new_unknown`], because
    /// `FileScanConfigBuilder` defaults to it and nothing here overrode it. The
    /// per-file statistics were already attached (`partitioned_data_file`), so
    /// pruning and row-group filtering always worked; what was missing is the
    /// summary, and `AggregateStatistics` reads only the summary. The visible
    /// cost was that an unfiltered `count(*)` / `min(col)` / `max(col)` read the
    /// data to recompute numbers the catalog already records — on a 1.4-billion-row
    /// table, two minutes to return one row.
    ///
    /// Official DuckLake answers the same aggregates from its catalog
    /// (`DuckLakeGetPartitionStats` publishes an exact row count, and exact column
    /// bounds when no row has ever been deleted), so this converges on it rather
    /// than adding behaviour of our own.
    ///
    /// The inputs are the SUMMARY statistics from
    /// [`Self::page_files_with_both_statistics`], never the pruning ones. That
    /// distinction is the whole safety argument: the summary map has already
    /// dropped partition-derived bounds, bounds on types a writer may widen, and
    /// every bound on a file carrying deletes, so whatever remains `Exact` here
    /// is a value the table actually holds.
    ///
    /// A *filtered* scan needs no special handling. `supports_filters_pushdown`
    /// declares our filters `Inexact`, so DataFusion keeps a `FilterExec` above
    /// the scan and the aggregate never sees the scan node directly. That coupling
    /// is load-bearing and not obvious: `AggregateStatistics` runs BEFORE
    /// `FilterPushdown` in DataFusion's pipeline, so `FileScanConfig`'s own
    /// filter-downgrade has not happened yet when the fold is decided, and the
    /// published count is post-prune but pre-filter. Declaring any filter class
    /// `Exact` would remove that `FilterExec` and let a filtered `count(*)` fold
    /// to the unfiltered count.
    ///
    /// One place we are deliberately AHEAD of official: official gates MIN/MAX on
    /// a table-wide accumulated `record_count == net_count`, so a TRUNCATE,
    /// overwrite or compaction disables its fold permanently. We compute from the
    /// live file set instead, so we keep folding after those — and correctly,
    /// because our bounds come from the visible files rather than from a global
    /// high-water mark that is never tightened.
    ///
    /// Returns `None` — leaving the scan reporting unknown statistics, exactly as
    /// it did before this existed — when the rollup cannot be trusted:
    ///
    /// - statistics collection is switched off;
    /// - any file's `num_rows` is not `Exact`. Merging a group where one file's
    ///   count is unknown would publish a total lower than the scan returns, and
    ///   `count(*)` would be answered with it. `Precision::Absent` does propagate
    ///   through the merge, so this is belt-and-braces rather than the only
    ///   defence — but it is checked explicitly because a wrong count is the worst
    ///   failure this code can produce.
    ///
    /// When this group's read schema is not IDENTICAL to the table's physical
    /// schema, the row count is still published and every column bound is
    /// suppressed — see the comment at the publish site. Bounds are positional
    /// against the physical schema; the count is not.
    fn roll_up_scan_statistics(
        &self,
        state: &dyn Session,
        file_group: FileGroup,
        read_schema: &SchemaRef,
        summary_statistics: &[Arc<Statistics>],
    ) -> (FileGroup, Option<Statistics>) {
        if !state.config_options().execution.collect_statistics {
            return (file_group, None);
        }
        if summary_statistics.is_empty() || summary_statistics.len() != file_group.len() {
            return (file_group, None);
        }
        if summary_statistics
            .iter()
            .any(|statistics| !matches!(statistics.num_rows, Precision::Exact(_)))
        {
            return (file_group, None);
        }
        let merged = Statistics::try_merge_iter(
            summary_statistics.iter().map(Arc::as_ref),
            self.physical_schema.as_ref(),
        );
        match merged {
            Ok(summary) => {
                // `num_rows` comes from `record_count` and has no relationship to
                // column positions, so it survives a schema this scan reads under a
                // different shape (a nested child field rebuilt by the read-schema
                // mapping is enough to make the two unequal). The BOUNDS do not:
                // they are positional against the table's physical schema. So when
                // the schemas are not identical, publish the count and suppress
                // every bound rather than publishing nothing — otherwise a table
                // with one struct or list column loses the `count(*)` fold it had
                // every right to.
                let summary = if read_schema.as_ref() == self.physical_schema.as_ref() {
                    summary
                } else {
                    let mut unknown = Statistics::new_unknown(read_schema);
                    unknown.num_rows = summary.num_rows;
                    unknown.total_byte_size = summary.total_byte_size;
                    unknown
                };
                let file_group = file_group.with_statistics(Arc::new(summary.clone()));
                (file_group, Some(summary))
            },
            // A merge failure is never a reason to fail the scan: unknown statistics
            // are what this path produced before, and they cost optimisation only,
            // never correctness.
            Err(error) => {
                tracing::debug!(%error, "skipping scan statistics rollup");
                (file_group, None)
            },
        }
    }

    /// Build a single execution plan for all files without delete files
    ///
    /// Groups multiple files into a single efficient execution plan since they don't
    /// need delete filtering.
    ///
    /// Reads no data file. A file with a name mapping resolves from that catalog
    /// row. Every other file shares one scan over the table's physical schema whose
    /// [`FieldIdExprAdapterFactory`] resolves the file's columns by field id as the
    /// reader opens it, which is when the file's schema is first known.
    fn build_exec_for_files_without_deletes(
        &self,
        state: &dyn Session,
        files: &[&DuckLakeTableFile],
        file_statistics: &HashMap<i64, Arc<Statistics>>,
        summary_statistics: &HashMap<i64, Arc<Statistics>>,
        projection: Option<&[usize]>,
        limit: Option<usize>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        // A name-mapped file reads under the schema its mapping describes, which
        // can differ from file to file. Files sharing a mapped schema share one
        // ParquetSource and the groups are unioned. Every file without a mapping
        // joins the one group resolved per file by field id, keyed apart from
        // any mapped schema so the two resolutions never share a scan.
        const FIELD_ID_GROUP_KEY: &str = "\u{0}field-id";
        let mut groups: Vec<ScanGroup> = Vec::new();
        let mut group_index: HashMap<String, usize> = HashMap::new();

        for table_file in files {
            let pf = self.partitioned_data_file(table_file, false, file_statistics)?;
            let (mapping, key, resolved_by_field_id) = match table_file.file.mapping_id {
                Some(mapping_id) => {
                    let resolved_path = self.resolve_file_path(&table_file.file)?;
                    let mapping = self.mapped_schema(mapping_id, &resolved_path)?;
                    let key = Self::mapped_group_key(&mapping);
                    (mapping, key, false)
                },
                None => (
                    (
                        Arc::clone(&self.physical_schema),
                        HashMap::new(),
                        HashMap::new(),
                    ),
                    FIELD_ID_GROUP_KEY.to_string(),
                    true,
                ),
            };

            // Kept positionally alongside the group's files so the rollup can
            // refuse a group where any file lacks a summary, rather than
            // silently merging a subset.
            let summary = summary_statistics.get(&table_file.data_file_id).cloned();
            match group_index.get(&key) {
                Some(&gi) => {
                    groups[gi].files.push(pf);
                    if let Some(summary) = summary {
                        groups[gi].summaries.push(summary);
                    }
                },
                None => {
                    group_index.insert(key, groups.len());
                    groups.push(ScanGroup {
                        mapping,
                        files: vec![pf],
                        summaries: summary.into_iter().collect(),
                        resolved_by_field_id,
                    });
                },
            }
        }

        let output_schema = match projection {
            Some(indices) => Arc::new(self.schema.project(indices)?),
            None => self.schema.clone(),
        };

        // Float columns whose NaN state isn't known false for every scanned
        // file: predicates on them must not reach the parquet reader's
        // row-group/page pruning (footer bounds exclude NaN).
        let nan_unsafe_columns = self.nan_unsafe_float_columns(files, file_statistics);

        // Build one scan per group. ColumnRenameExec coerces a mapped group to the
        // catalog schema; the field-id group already reads as the catalog schema.
        let mut execs: Vec<Arc<dyn ExecutionPlan>> = Vec::with_capacity(groups.len());
        for ScanGroup {
            mapping: (read_schema, name_mapping, constants),
            files: partitioned_files,
            summaries: group_summary,
            resolved_by_field_id,
        } in groups
        {
            let (file_group, summary) = self.roll_up_scan_statistics(
                state,
                FileGroup::new(partitioned_files),
                &read_schema,
                &group_summary,
            );
            let mut builder = self
                .scan_config_builder(Arc::new(
                    self.create_parquet_source(state, read_schema.clone())?,
                ))
                .with_limit(limit)
                .with_file_group(file_group);
            if let Some(summary) = summary {
                builder = builder.with_statistics(summary);
            }
            if resolved_by_field_id {
                builder = builder.with_expr_adapter(Some(Arc::new(
                    FieldIdExprAdapterFactory::new(&self.columns),
                )));
            }

            if let Some(proj) = projection {
                builder = builder.with_projection_indices(Some(proj.to_vec()))?;
            }

            let parquet_exec: Arc<dyn ExecutionPlan> =
                DataSourceExec::from_data_source(builder.build());

            let mut exec = if !name_mapping.is_empty() || parquet_exec.schema() != output_schema {
                let defaults = if resolved_by_field_id {
                    HashMap::new()
                } else {
                    self.mapped_nested_defaults(&read_schema, projection)?
                };
                Arc::new(
                    ColumnRenameExec::new_with_constants(
                        parquet_exec,
                        output_schema.clone(),
                        name_mapping,
                        constants,
                    )
                    .with_defaults(defaults),
                ) as Arc<dyn ExecutionPlan>
            } else {
                parquet_exec
            };
            if resolved_by_field_id && has_struct_or_map_column(&read_schema) {
                exec = Arc::new(OpenTimeFilterBarrierExec::new(exec));
            }
            if !nan_unsafe_columns.is_empty() {
                exec = Arc::new(NanPruningBarrierExec::new(
                    exec,
                    Arc::clone(&nan_unsafe_columns),
                ));
            }
            execs.push(exec);
        }

        combine_execution_plans(execs)
    }

    /// By output column name, the struct children a name-mapped file's
    /// `read_schema` marks absent that take a default: official DuckLake fills
    /// every child a file predates from its `initial_default`, whichever way the
    /// file's columns are mapped.
    fn mapped_nested_defaults(
        &self,
        read_schema: &Schema,
        projection: Option<&[usize]>,
    ) -> DataFusionResult<HashMap<String, Arc<DefaultFill>>> {
        let indices: Vec<usize> = match projection {
            Some(indices) => indices.to_vec(),
            None => (0..self.physical_schema.fields().len()).collect(),
        };
        let mut defaults = HashMap::new();
        for index in indices {
            let (Some(read_field), Some(column)) =
                (read_schema.fields().get(index), self.columns.get(index))
            else {
                continue;
            };
            let catalog_field = self.physical_schema.field(index);
            if let Some(fill) =
                DefaultFill::build(read_field.data_type(), catalog_field.data_type(), column)?
            {
                defaults.insert(self.schema.field(index).name().clone(), Arc::new(fill));
            }
        }
        Ok(defaults)
    }

    /// Group key for a name-mapped file: physical field names and types, then
    /// the rename mapping, then the path-derived constants.
    fn mapped_group_key((read_schema, name_mapping, constants): &SchemaMapping) -> String {
        let mut key = String::new();
        for f in read_schema.fields() {
            key.push_str(f.name());
            key.push('\u{1}');
            key.push_str(&format!("{:?}", f.data_type()));
            key.push('\u{2}');
        }
        let mut pairs: Vec<(&String, &String)> = name_mapping.iter().collect();
        pairs.sort();
        for (k, v) in pairs {
            key.push_str(k);
            key.push('\u{3}');
            key.push_str(v);
            key.push('\u{4}');
        }
        let mut constants: Vec<_> = constants.iter().collect();
        constants.sort_by_key(|(name, _)| *name);
        for (name, value) in constants {
            key.push_str(name);
            key.push('\u{5}');
            key.push_str(&format!("{value:?}"));
            key.push('\u{6}');
        }
        key
    }

    /// Float columns whose stored max is unusable for at least one of `files`
    /// — the NaN state is unknown or positive, so parquet footer bounds (which
    /// exclude NaN) must not drive row-group/page pruning for predicates on
    /// them. Detected via the already-gated per-file statistics: a float
    /// column with an `Absent` max is exactly one whose `contains_nan` isn't
    /// known false (see `float_bound_is_usable`); a file with no statistics entry
    /// is unknown across the board.
    fn nan_unsafe_float_columns(
        &self,
        files: &[&DuckLakeTableFile],
        file_statistics: &HashMap<i64, Arc<Statistics>>,
    ) -> Arc<HashSet<String>> {
        let mut unsafe_columns = HashSet::new();
        for (index, field) in self.physical_schema.fields().iter().enumerate() {
            if !matches!(
                field.data_type(),
                DataType::Float16 | DataType::Float32 | DataType::Float64
            ) {
                continue;
            }
            let any_unsafe = files.iter().any(|file| {
                file_statistics
                    .get(&file.data_file_id)
                    .is_none_or(|statistics| {
                        matches!(
                            statistics.column_statistics[index].max_value,
                            Precision::Absent
                        )
                    })
            });
            if any_unsafe {
                unsafe_columns.insert(field.name().clone());
            }
        }
        Arc::new(unsafe_columns)
    }

    /// Split a scan that feeds a per-row node (the delete filter, row lineage,
    /// snapshot filter) into file groups, as DataFusion's `repartition_file_scans`
    /// splits a scan whose parent can use the parallelism. Those nodes decline
    /// repartitioning below them, so the optimizer leaves this scan alone; the
    /// split honours the session's `target_partitions`,
    /// `repartition_file_scans` and `repartition_file_min_size`, and so leaves a
    /// small scan whole.
    fn split_scan(
        &self,
        scan: Arc<dyn ExecutionPlan>,
        state: &dyn Session,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let options = state.config_options();
        let target = state.config().target_partitions();
        if !options.optimizer.repartition_file_scans || target <= 1 {
            return Ok(scan);
        }
        Ok(scan.repartitioned(target, options)?.unwrap_or(scan))
    }

    /// Split a freshly built scan across `target_partitions` byte ranges.
    ///
    /// The read paths get this from the physical optimizer's
    /// `repartition_file_scans` rule. The paths that build a plan and run it
    /// themselves — `resolve_positions`, the UPDATE source scan, the compaction
    /// rewrite — never reach that rule (they go straight to
    /// `physical_plan::collect` / `execute`), so they ask for the split here.
    ///
    /// Safe because the physical row position comes from the reader, not from
    /// arrival order: every consumer on these paths reads positions out of the
    /// column, so a byte-range split cannot move a row's position. The scan this
    /// replaced did its own row-group-aligned splitting for the same reason, and
    /// dropping it without this would have made these paths single-threaded.
    ///
    /// Capped at the file's row-group count, because DataFusion splits purely by
    /// byte size and has no idea how many row groups a file has: asking for 8
    /// partitions of a 2-row-group file yields 6 that read nothing and 8 that
    /// each fetch the footer, since these scans install no shared metadata
    /// cache. The partitioning this replaced capped the same way.
    ///
    /// Skipped entirely when `optimizer.repartition_file_scans` is off, so these
    /// paths honour the setting the read paths get from the optimizer rule.
    ///
    /// Falls back to `plan` unchanged if the source declines to split.
    fn split_across_partitions(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        state: &dyn Session,
        file_cfg: &FileReadConfig,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let options = state.config_options();
        if !options.optimizer.repartition_file_scans {
            return Ok(plan);
        }
        let target = state
            .config()
            .target_partitions()
            .min(file_cfg.row_group_count.max(1));
        if target <= 1 {
            return Ok(plan);
        }
        Ok(plan.repartitioned(target, options)?.unwrap_or(plan))
    }

    /// The data columns a [`Self::resolve_positions`] scan of a file described
    /// by `file_cfg` must read to evaluate `predicate`, and `predicate` rebound
    /// against the batch that scan emits.
    ///
    /// The columns are the catalog indices `predicate` references, ascending,
    /// and the scan emits them in that order followed by the position column,
    /// so each `Column` is rewritten to its column's rank in the list. Every
    /// other column — a wide payload beside a narrow key is the common case —
    /// is never fetched or decoded. Official DuckLake reads only the columns a
    /// delete's filter needs, too.
    ///
    /// A predicate with no column reference (a literal) reads no data column:
    /// the scan emits only positions, one per row.
    ///
    /// Relies on `PhysicalExpr::children` reaching every column reference —
    /// the contract DataFusion's own projection pushdown relies on, and the
    /// one [`Self::predicate_is_prunable`] already walks by.
    ///
    /// Falls back to every data column, with `predicate` unchanged — the scan
    /// this path always did — when either check fails for any referenced
    /// column:
    ///
    /// - its index is inside the catalog schema. One outside it cannot be
    ///   rebound; the full scan evaluates it on the data columns alone, where
    ///   it fails to bind.
    /// - the presenting [`ColumnRenameExec`] finds it in the scan under the
    ///   file's own name for that position (or synthesizes it). That node binds
    ///   by name while this scan projects by position, and the two agree for
    ///   every file this crate knows how to lay out — but where they did not,
    ///   the full scan would bind some other column in the file and a narrow
    ///   one would not find it at all. Keeping the full scan keeps such a file's
    ///   behaviour exactly what it was.
    fn positional_read_columns(
        &self,
        predicate: &Arc<dyn PhysicalExpr>,
        file_cfg: &FileReadConfig,
    ) -> DataFusionResult<(Vec<usize>, Arc<dyn PhysicalExpr>)> {
        use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
        use datafusion::physical_expr::expressions::Column;

        let catalog_fields = self.physical_schema.fields();
        let every_column = || ((0..catalog_fields.len()).collect(), Arc::clone(predicate));

        let mut referenced = BTreeSet::new();
        let mut narrowable = true;
        predicate.apply(|expr| {
            let Some(column) = expr.downcast_ref::<Column>() else {
                return Ok(TreeNodeRecursion::Continue);
            };
            let index = column.index();
            if index >= catalog_fields.len() || !self.presented_by_read_name(index, file_cfg) {
                narrowable = false;
                return Ok(TreeNodeRecursion::Stop);
            }
            referenced.insert(index);
            Ok(TreeNodeRecursion::Continue)
        })?;
        if !narrowable {
            return Ok(every_column());
        }

        let columns: Vec<usize> = referenced.into_iter().collect();
        let rebound = Arc::clone(predicate)
            .transform_down(|expr| {
                let Some(column) = expr.downcast_ref::<Column>() else {
                    return Ok(Transformed::no(expr));
                };
                let rank = columns.binary_search(&column.index()).map_err(|_| {
                    DataFusionError::Internal(format!(
                        "resolve_positions: column {} was not collected from the predicate",
                        column.index()
                    ))
                })?;
                Ok(Transformed::yes(
                    Arc::new(Column::new(column.name(), rank)) as Arc<dyn PhysicalExpr>
                ))
            })?
            .data;
        Ok((columns, rebound))
    }

    /// Whether the [`ColumnRenameExec`] over a positional scan of this file
    /// presents catalog column `index` from the scan's field at that same
    /// position, or synthesizes it: the name it looks the column up under is
    /// the one the file's read schema gives that position, and no earlier
    /// position.
    fn presented_by_read_name(&self, index: usize, file_cfg: &FileReadConfig) -> bool {
        let catalog_name = self.physical_schema.field(index).name();
        if file_cfg.constants.contains_key(catalog_name) {
            return true;
        }
        let mut sources = file_cfg
            .name_mapping
            .iter()
            .filter(|(_, to)| *to == catalog_name)
            .map(|(from, _)| from.as_str());
        let looked_up = match (sources.next(), sources.next()) {
            (None, _) => catalog_name.as_str(),
            (Some(from), None) => from,
            // Two sources for one output name: which one the node picks is up
            // to its map, so no position can be said to be the one it reads.
            (Some(_), Some(_)) => return false,
        };
        // `index_of` is the first field of that name — the one the node's own
        // by-name lookup would find in a scan of every column.
        file_cfg.read_schema.index_of(looked_up).ok() == Some(index)
    }

    /// Whether `predicate` may be pushed into the parquet reader for a
    /// [`Self::resolve_positions`] scan of a file described by `file_cfg`.
    ///
    /// Deliberately stricter than the read path's `NanPruningBarrierExec`, on
    /// two counts:
    ///
    /// - **Any float reference disqualifies the predicate**, not just one whose
    ///   file is not known NaN-free. Parquet footer float bounds exclude NaN
    ///   while `NaN > C` evaluates true, so pruning on them can hide a matching
    ///   NaN row — and here a hidden row is not a missing result but a row a
    ///   DELETE silently fails to delete. The read path can afford the precise
    ///   test because it has the catalog's per-file statistics; this path is
    ///   handed a bare [`DuckLakeFileData`] and has none. Plumbing them through
    ///   would let float predicates prune here too.
    ///
    /// - **A predicate referencing a column this file names differently is
    ///   disqualified.** The predicate carries catalog column *names*, and the
    ///   reader resolves a pushed predicate by name against the file's schema,
    ///   which uses the physical names. There is no `ColumnRenameExec` on this
    ///   path to rewrite them (`resolve_positions` evaluates positionally
    ///   instead), so such a column would fail to bind — and an unbindable
    ///   column folds the predicate to false, which prunes every row group and
    ///   deletes nothing.
    ///
    ///   Only the columns the predicate actually references matter, hence
    ///   [`FileReadConfig::renamed_column_indices`] rather than a per-file flag:
    ///   a file older than any `ADD COLUMN` names that column with a
    ///   placeholder, and refusing every predicate on such a file would give up
    ///   pruning on the whole history of a table that has ever gained a column.
    ///
    /// Both rejections fall back to scanning the whole file, which is what this
    /// path always did — never to a wrong answer.
    fn predicate_is_prunable(
        &self,
        predicate: &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        file_cfg: &FileReadConfig,
    ) -> bool {
        use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
        use datafusion::physical_expr::expressions::Column;

        let mut prunable = true;
        predicate
            .apply(|expr| {
                let Some(column) = expr.downcast_ref::<Column>() else {
                    return Ok(TreeNodeRecursion::Continue);
                };
                // An index outside the physical schema cannot be resolved, so
                // treat it as unsafe rather than assuming it is fine.
                let Some(field) = self.physical_schema.fields().get(column.index()) else {
                    prunable = false;
                    return Ok(TreeNodeRecursion::Stop);
                };
                let is_float = matches!(
                    field.data_type(),
                    DataType::Float16 | DataType::Float32 | DataType::Float64
                );
                if is_float || file_cfg.renamed_column_indices.contains(&column.index()) {
                    prunable = false;
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })
            .expect("scanning a predicate for column references cannot fail");
        prunable
    }

    /// Configure this table for write operations.
    ///
    /// This method enables write support by attaching a metadata writer and data path.
    /// Once configured, the table can handle INSERT INTO operations.
    ///
    /// # Arguments
    /// * `schema_name` - Name of the schema this table belongs to
    /// * `writer` - Metadata writer for catalog operations
    #[cfg(feature = "write")]
    pub fn with_writer(mut self, schema_name: String, writer: Arc<dyn MetadataWriter>) -> Self {
        self.schema_name = Some(schema_name);
        self.writer = Some(writer);
        self
    }

    /// Set the write-layout options applied to this table's INSERT path
    /// (compression, row-group caps, file-rollover target). Propagated from the
    /// catalog's [`with_write_options`](crate::DuckLakeCatalog::with_write_options).
    #[cfg(feature = "write")]
    pub fn with_write_options(
        mut self,
        options: crate::table_writer::DuckLakeWriteOptions,
    ) -> Self {
        self.write_options = options;
        self
    }
    /// Build one scan per read layout over the files with deletes, each file's
    /// columns resolved as the reader opens it and its deletes read the first
    /// time the scan returns rows of it (see [`LazyDeleteFilterExec`]). Reads no
    /// file.
    ///
    /// Files are grouped the way [`Self::build_exec_for_files_without_deletes`]
    /// groups them: one scan resolved per file by field id, and one per distinct
    /// name-mapped layout. No scan takes a `LIMIT`, which would stop it before
    /// the rows that survive the deletes.
    fn build_exec_for_files_with_deletes(
        &self,
        state: &dyn Session,
        files: &[&DuckLakeTableFile],
        inlined_deletes: &HashMap<i64, HashSet<i64>>,
        file_statistics: &HashMap<i64, Arc<Statistics>>,
        projection: Option<&[usize]>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        const FIELD_ID_GROUP_KEY: &str = "\u{0}field-id";
        let mut groups: Vec<(SchemaMapping, Vec<&DuckLakeTableFile>, bool)> = Vec::new();
        let mut group_index: HashMap<String, usize> = HashMap::new();
        for table_file in files {
            let (mapping, key, resolved_by_field_id) = match table_file.file.mapping_id {
                Some(mapping_id) => {
                    let resolved_path = self.resolve_file_path(&table_file.file)?;
                    let mapping = self.mapped_schema(mapping_id, &resolved_path)?;
                    let key = Self::mapped_group_key(&mapping);
                    (mapping, key, false)
                },
                None => (
                    (
                        Arc::clone(&self.physical_schema),
                        HashMap::new(),
                        HashMap::new(),
                    ),
                    FIELD_ID_GROUP_KEY.to_string(),
                    true,
                ),
            };
            match group_index.get(&key) {
                Some(&index) => groups[index].1.push(table_file),
                None => {
                    group_index.insert(key, groups.len());
                    groups.push((mapping, vec![table_file], resolved_by_field_id));
                },
            }
        }

        let output_schema = match projection {
            Some(indices) => Arc::new(self.schema.project(indices)?),
            None => self.schema.clone(),
        };
        let physical_projection: Vec<usize> = match projection {
            Some(indices) => indices.to_vec(),
            None => (0..self.physical_schema.fields().len()).collect(),
        };
        let collect_statistics = state.config_options().execution.collect_statistics;
        // A delete file's `delete_count` counts every deletion it holds, and one
        // that records each deletion's snapshot can hold deletions made after a
        // historical read snapshot. Official answers `count(*)` from catalog counts
        // only at the current snapshot; so does this.
        let at_current_snapshot = !files.iter().any(|file| file.delete_file.is_some())
            || self
                .provider
                .get_current_snapshot()
                .is_ok_and(|current| current == self.snapshot_id);

        let mut execs: Vec<Arc<dyn ExecutionPlan>> = Vec::with_capacity(groups.len());
        for ((read_schema, name_mapping, constants), group_files, resolved_by_field_id) in groups {
            // The scan's table schema: the read columns, the data file's catalog
            // id as a per-file partition value, and the reader's row position.
            let file_id_name = unused_column_name(&read_schema, "__ducklake_data_file_id");
            let pos_name =
                unique_row_pos_name(read_schema.as_ref(), std::iter::once(file_id_name.as_str()));
            let table_schema = TableSchema::builder(Arc::clone(&read_schema))
                .with_table_partition_cols(vec![Arc::new(Field::new(
                    &file_id_name,
                    DataType::Int64,
                    false,
                ))])
                .with_virtual_columns(vec![row_pos_virtual_field(&pos_name)])
                .build();
            let file_id_index = read_schema.fields().len();
            let pos_index = file_id_index + 1;

            let mut partitioned_files = Vec::with_capacity(group_files.len());
            let mut deletes = HashMap::with_capacity(group_files.len());
            let mut gross_rows = Some(0usize);
            for table_file in &group_files {
                let mut pf = self.partitioned_data_file(table_file, false, file_statistics)?;
                pf.partition_values = vec![ScalarValue::Int64(Some(table_file.data_file_id))];
                if let Some(statistics) = pf.statistics.take() {
                    let mut statistics = statistics.as_ref().clone();
                    statistics
                        .column_statistics
                        .push(ColumnStatistics::new_unknown());
                    pf = pf.with_statistics(Arc::new(statistics));
                }
                partitioned_files.push(pf);
                gross_rows = gross_rows
                    .zip(
                        table_file
                            .max_row_count
                            .and_then(|value| statistic_usize(value, "record_count")),
                    )
                    .map(|(total, rows)| total + rows);

                let inlined = inlined_deletes
                    .get(&table_file.data_file_id)
                    .cloned()
                    .unwrap_or_default();
                let (delete_file, file_deleted) = match &table_file.delete_file {
                    Some(delete_file) => (
                        Some(self.delete_file_scan(state, delete_file)?),
                        table_file
                            .delete_count
                            .filter(|_| at_current_snapshot)
                            .and_then(|value| statistic_usize(value, "delete_count")),
                    ),
                    None => (None, Some(0)),
                };
                deletes.insert(
                    table_file.data_file_id,
                    FileDeletes {
                        delete_file,
                        catalog_deleted: file_deleted.map(|deleted| deleted + inlined.len()),
                        inlined,
                        read_snapshot: Some(self.snapshot_id),
                    },
                );
            }

            let mut scan_projection = physical_projection.clone();
            scan_projection.extend([file_id_index, pos_index]);
            let mut builder = self
                .scan_config_builder(Arc::new(
                    self.create_parquet_source(state, table_schema.clone())?,
                ))
                .with_file_group(FileGroup::new(partitioned_files))
                .with_projection_indices(Some(scan_projection))?;
            if resolved_by_field_id {
                builder = builder.with_expr_adapter(Some(Arc::new(
                    FieldIdExprAdapterFactory::new(&self.columns),
                )));
            }
            if collect_statistics && let Some(rows) = gross_rows {
                let mut gross = Statistics::new_unknown(table_schema.table_schema());
                gross.num_rows = Precision::Exact(rows);
                builder = builder.with_statistics(gross);
            }
            let scan = self.split_scan(DataSourceExec::from_data_source(builder.build()), state)?;
            let read_order = scan_read_order(&scan);
            let mut exec: Arc<dyn ExecutionPlan> = Arc::new(
                LazyDeleteFilterExec::try_new(
                    scan,
                    physical_projection.len(),
                    physical_projection.len() + 1,
                    deletes,
                    self.object_store_url.as_ref().clone(),
                )?
                .with_read_order(read_order)
                .with_position_memo(self.delete_memo.clone()),
            );
            if !name_mapping.is_empty() || !constants.is_empty() || exec.schema() != output_schema {
                let defaults = if resolved_by_field_id {
                    HashMap::new()
                } else {
                    self.mapped_nested_defaults(&read_schema, projection)?
                };
                exec = Arc::new(
                    ColumnRenameExec::new_with_constants(
                        exec,
                        Arc::clone(&output_schema),
                        name_mapping,
                        constants,
                    )
                    .with_defaults(defaults),
                );
            }
            if resolved_by_field_id && has_struct_or_map_column(&read_schema) {
                exec = Arc::new(OpenTimeFilterBarrierExec::new(exec));
            }
            let nan_unsafe_columns = self.nan_unsafe_float_columns(&group_files, file_statistics);
            if !nan_unsafe_columns.is_empty() {
                exec = Arc::new(NanPruningBarrierExec::new(exec, nan_unsafe_columns));
            }
            execs.push(exec);
        }
        combine_execution_plans(execs)
    }

    /// Inspect a single file's parquet metadata for the row-lineage scan
    /// path. Mirrors the per-file logic in `DuckLakeMultiFileReader::
    /// GetVirtualColumnExpression` (ducklake C++): if the file embeds a
    /// column tagged with [`ROW_ID_PARQUET_FIELD_ID`], project that column;
    /// otherwise synthesize rowid from `row_id_start + position`.
    async fn build_file_read_config(
        &self,
        state: &dyn Session,
        file: &DuckLakeFileData,
    ) -> DataFusionResult<Arc<FileReadConfig>> {
        let resolved_path = self.resolve_file_path(file)?;

        {
            let cache = self.file_read_config_cache.lock().unwrap();
            if let Some(cfg) = cache.get(&resolved_path) {
                return Ok(cfg.clone());
            }
        }

        #[cfg(feature = "encryption")]
        let encryption_key = file.encryption_key.as_deref();
        #[cfg(not(feature = "encryption"))]
        let encryption_key = None;

        let layout = read_parquet_file_layout(
            state,
            self.object_store_url.as_ref(),
            &resolved_path,
            Some(file.file_size_bytes),
            file.footer_size,
            encryption_key,
            &self.columns,
            &self.physical_schema,
        )
        .await?;

        let (physical_read_schema, mut name_mapping, constants) =
            if let Some(mapping_id) = file.mapping_id {
                self.mapped_schema(mapping_id, &resolved_path)?
            } else {
                (
                    layout.read_schema.clone(),
                    layout.name_mapping.clone(),
                    HashMap::new(),
                )
            };
        let read_schema = if let Some(ref parquet_name) = layout.embedded_rowid_parquet_name {
            // Append the embedded rowid column to read_schema under its
            // parquet name; ParquetExec will project it by name from the
            // file. We add a `parquet_name → "rowid"` rename so the user
            // sees the column as `rowid` (only needed if the names differ).
            let mut fields: Vec<Arc<Field>> =
                physical_read_schema.fields().iter().cloned().collect();
            fields.push(Arc::new(Field::new(
                parquet_name.clone(),
                DataType::Int64,
                true,
            )));
            if parquet_name != ROWID_COLUMN_NAME {
                name_mapping.insert(parquet_name.clone(), ROWID_COLUMN_NAME.to_string());
            }
            Arc::new(Schema::new(fields))
        } else {
            physical_read_schema.clone()
        };

        // A catalog column reads under a different physical name when the file
        // renamed it or predates it. `physical_read_schema` is one field per
        // current column in catalog order, so the comparison is positional.
        let renamed_column_indices: HashSet<usize> = self
            .physical_schema
            .fields()
            .iter()
            .zip(physical_read_schema.fields())
            .enumerate()
            .filter(|(_, (catalog, physical))| catalog.name() != physical.name())
            .map(|(index, _)| index)
            .collect();

        let cfg = Arc::new(FileReadConfig {
            read_schema,
            row_group_count: layout.row_group_count,
            renamed_column_indices: Arc::new(renamed_column_indices),
            name_mapping,
            constants,
            embedded_rowid_parquet_name: layout.embedded_rowid_parquet_name.clone(),
            embedded_snapshot_parquet_name: layout.embedded_snapshot_parquet_name.clone(),
            drops_current_columns: layout.drops_current_columns,
            row_count: layout.row_count,
            embedded_row_id_bounds: layout.embedded_row_id_bounds,
        });

        {
            let mut cache = self.file_read_config_cache.lock().unwrap();
            cache.entry(resolved_path).or_insert_with(|| cfg.clone());
        }

        Ok(cfg)
    }
    /// Build one scan per read layout over files read with `rowid`, each row's
    /// id resolved per file as the reader opens it (see [`RowLineageExec`]) and
    /// each file's deletes read the first time the scan reaches it (see
    /// [`LazyDeleteFilterExec`]). Reads no file.
    #[allow(clippy::too_many_arguments, reason = "row-lineage scan inputs stay explicit")]
    fn build_exec_for_files_with_rowid(
        &self,
        state: &dyn Session,
        files: &[&DuckLakeTableFile],
        inlined_deletes: &HashMap<i64, HashSet<i64>>,
        file_statistics: &HashMap<i64, Arc<Statistics>>,
        user_proj: &[usize],
        rowid_idx: usize,
        limit: Option<usize>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        const FIELD_ID_GROUP_KEY: &str = "\u{0}field-id";
        let mut groups: Vec<(SchemaMapping, Vec<&DuckLakeTableFile>, bool)> = Vec::new();
        let mut group_index: HashMap<String, usize> = HashMap::new();
        for table_file in files {
            let (mapping, key, resolved_by_field_id) = match table_file.file.mapping_id {
                Some(mapping_id) => {
                    let resolved_path = self.resolve_file_path(&table_file.file)?;
                    let mapping = self.mapped_schema(mapping_id, &resolved_path)?;
                    let key = Self::mapped_group_key(&mapping);
                    (mapping, key, false)
                },
                None => (
                    (
                        Arc::clone(&self.physical_schema),
                        HashMap::new(),
                        HashMap::new(),
                    ),
                    FIELD_ID_GROUP_KEY.to_string(),
                    true,
                ),
            };
            match group_index.get(&key) {
                Some(&index) => groups[index].1.push(table_file),
                None => {
                    group_index.insert(key, groups.len());
                    groups.push((mapping, vec![table_file], resolved_by_field_id));
                },
            }
        }

        let output_schema = self.output_schema_for_projection(user_proj, rowid_idx);
        let physical_projection: Vec<usize> = user_proj
            .iter()
            .filter(|&&index| index != rowid_idx)
            .copied()
            .collect();
        let collect_statistics = state.config_options().execution.collect_statistics;
        let at_current_snapshot = !files.iter().any(|file| file.delete_file.is_some())
            || self
                .provider
                .get_current_snapshot()
                .is_ok_and(|current| current == self.snapshot_id);

        let mut execs: Vec<Arc<dyn ExecutionPlan>> = Vec::with_capacity(groups.len());
        for ((read_schema, name_mapping, constants), group_files, resolved_by_field_id) in groups {
            // The scan's table schema: the read columns, the two row-lineage
            // probes the adapter resolves per file, the data file's id and
            // `row_id_start` as per-file partition values, and the row position.
            let embedded_name = unused_column_name(&read_schema, "__ducklake_embedded_row_id");
            let has_embedded_name =
                unused_column_name(&read_schema, "__ducklake_has_embedded_row_id");
            let file_id_name = unused_column_name(&read_schema, "__ducklake_data_file_id");
            let row_id_start_name = unused_column_name(&read_schema, "__ducklake_row_id_start");
            let pos_name = unique_row_pos_name(
                read_schema.as_ref(),
                [
                    embedded_name.as_str(),
                    has_embedded_name.as_str(),
                    file_id_name.as_str(),
                    row_id_start_name.as_str(),
                ]
                .into_iter(),
            );
            let mut file_fields: Vec<Arc<Field>> = read_schema.fields().iter().cloned().collect();
            file_fields.push(Arc::new(Field::new(&embedded_name, DataType::Int64, true)));
            file_fields.push(Arc::new(Field::new(
                &has_embedded_name,
                DataType::Boolean,
                true,
            )));
            let file_schema = Arc::new(Schema::new(file_fields));
            let table_schema = TableSchema::builder(Arc::clone(&file_schema))
                .with_table_partition_cols(vec![
                    Arc::new(Field::new(&file_id_name, DataType::Int64, false)),
                    Arc::new(Field::new(&row_id_start_name, DataType::Int64, true)),
                ])
                .with_virtual_columns(vec![row_pos_virtual_field(&pos_name)])
                .build();
            let read_len = read_schema.fields().len();
            let (embedded_index, has_embedded_index) = (read_len, read_len + 1);
            let (file_id_index, row_id_start_index, pos_index) =
                (read_len + 2, read_len + 3, read_len + 4);

            let mut partitioned_files = Vec::with_capacity(group_files.len());
            let mut deletes = HashMap::new();
            let mut paths = HashMap::with_capacity(group_files.len());
            let mut gross_rows = Some(0usize);
            for table_file in &group_files {
                let mut pf = self.partitioned_data_file(table_file, false, file_statistics)?;
                pf.partition_values = vec![
                    ScalarValue::Int64(Some(table_file.data_file_id)),
                    ScalarValue::Int64(table_file.row_id_start),
                ];
                if let Some(statistics) = pf.statistics.take() {
                    let mut statistics = statistics.as_ref().clone();
                    statistics
                        .column_statistics
                        .extend(std::iter::repeat_n(ColumnStatistics::new_unknown(), 4));
                    pf = pf.with_statistics(Arc::new(statistics));
                }
                partitioned_files.push(pf);
                paths.insert(table_file.data_file_id, table_file.file.path.clone());
                gross_rows = gross_rows
                    .zip(
                        table_file
                            .max_row_count
                            .and_then(|value| statistic_usize(value, "record_count")),
                    )
                    .map(|(total, rows)| total + rows);

                let inlined = inlined_deletes.get(&table_file.data_file_id).cloned();
                if table_file.delete_file.is_none() && inlined.is_none() {
                    continue;
                }
                let inlined = inlined.unwrap_or_default();
                let (delete_file, file_deleted) = match &table_file.delete_file {
                    Some(delete_file) => (
                        Some(self.delete_file_scan(state, delete_file)?),
                        table_file
                            .delete_count
                            .filter(|_| at_current_snapshot)
                            .and_then(|value| statistic_usize(value, "delete_count")),
                    ),
                    None => (None, Some(0)),
                };
                deletes.insert(
                    table_file.data_file_id,
                    FileDeletes {
                        delete_file,
                        catalog_deleted: file_deleted.map(|deleted| deleted + inlined.len()),
                        inlined,
                        read_snapshot: Some(self.snapshot_id),
                    },
                );
            }

            let mut scan_projection = physical_projection.clone();
            scan_projection.extend([
                embedded_index,
                has_embedded_index,
                file_id_index,
                row_id_start_index,
                pos_index,
            ]);
            let mut builder = self
                .scan_config_builder(Arc::new(
                    self.create_parquet_source(state, table_schema.clone())?,
                ))
                .with_file_group(FileGroup::new(partitioned_files))
                .with_projection_indices(Some(scan_projection))?;
            if deletes.is_empty() {
                // Every row reaches the output, so the scan may stop at the limit.
                builder = builder.with_limit(limit);
            }
            if resolved_by_field_id {
                builder = builder.with_expr_adapter(Some(Arc::new(
                    FieldIdExprAdapterFactory::new(&self.columns).with_row_lineage(
                        RowLineageProbes {
                            embedded: Some(embedded_name.clone()),
                            has_embedded: Some(has_embedded_name.clone()),
                            embedded_snapshot: None,
                        },
                    ),
                )));
            }
            if collect_statistics && let Some(rows) = gross_rows {
                let mut gross = Statistics::new_unknown(table_schema.table_schema());
                gross.num_rows = Precision::Exact(rows);
                builder = builder.with_statistics(gross);
            }
            let scan = self.split_scan(DataSourceExec::from_data_source(builder.build()), state)?;
            let read_order = scan_read_order(&scan);
            let data_columns = physical_projection.len();
            let lineage: Arc<dyn ExecutionPlan> = Arc::new(RowLineageExec::try_new(
                scan,
                LineageColumns {
                    embedded: data_columns,
                    has_embedded: data_columns + 1,
                    file_id: data_columns + 2,
                    row_id_start: data_columns + 3,
                    position: data_columns + 4,
                },
                data_columns,
                paths,
            )?);
            let mut exec: Arc<dyn ExecutionPlan> = Arc::new(
                LazyDeleteFilterExec::try_new(
                    lineage,
                    data_columns + 1,
                    data_columns + 2,
                    deletes,
                    self.object_store_url.as_ref().clone(),
                )?
                .with_read_order(read_order)
                .with_position_memo(self.delete_memo.clone()),
            );
            if !name_mapping.is_empty() || !constants.is_empty() || exec.schema() != output_schema {
                let defaults = if resolved_by_field_id {
                    HashMap::new()
                } else {
                    self.mapped_nested_defaults(&read_schema, Some(&physical_projection))?
                        .into_iter()
                        .collect()
                };
                exec = Arc::new(
                    ColumnRenameExec::new_with_constants(
                        exec,
                        Arc::clone(&output_schema),
                        name_mapping,
                        constants,
                    )
                    .with_defaults(defaults),
                );
            }
            if resolved_by_field_id && has_struct_or_map_column(&read_schema) {
                exec = Arc::new(OpenTimeFilterBarrierExec::new(exec));
            }
            let nan_unsafe_columns = self.nan_unsafe_float_columns(&group_files, file_statistics);
            if !nan_unsafe_columns.is_empty() {
                exec = Arc::new(NanPruningBarrierExec::new(exec, nan_unsafe_columns));
            }
            execs.push(exec);
        }
        combine_execution_plans(execs)
    }

    /// Build one scan over merged partial files read at a snapshot below their
    /// `partial_max`: each row's origin snapshot is read from the file's
    /// embedded `_ducklake_internal_snapshot_id` column, resolved per file as the
    /// reader opens it, and rows from later snapshots are dropped, as official's
    /// `snapshot_filter_max` drops them. With `rowid_idx`, each row's id is
    /// resolved as [`Self::build_exec_for_files_with_rowid`] resolves it. Reads
    /// no file.
    ///
    /// `files` are resolved by field id; a name-mapped merged file, which neither
    /// this crate nor official writes, keeps [`Self::build_exec_for_partial_file`].
    ///
    /// `inlined_deletes` carries each file's deletions, its delete file's
    /// included (see [`Self::absorb_partial_delete_files`]); a file still
    /// carrying a delete file fails the plan rather than go unapplied.
    fn build_exec_for_partial_files(
        &self,
        state: &dyn Session,
        files: &[&DuckLakeTableFile],
        inlined_deletes: &HashMap<i64, HashSet<i64>>,
        file_statistics: &HashMap<i64, Arc<Statistics>>,
        user_proj: &[usize],
        rowid_idx: Option<usize>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if let Some(table_file) = files.iter().find(|file| file.delete_file.is_some()) {
            return Err(DataFusionError::Internal(format!(
                "partial file \"{}\" has a live delete file at read snapshot {}, which the \
                 snapshot-filtered read path cannot apply",
                table_file.file.path, self.snapshot_id
            )));
        }
        let output_schema = match rowid_idx {
            Some(rowid_idx) => self.output_schema_for_projection(user_proj, rowid_idx),
            None => Arc::new(self.physical_schema.project(user_proj)?),
        };
        let physical_projection: Vec<usize> = user_proj
            .iter()
            .filter(|&&index| Some(index) != rowid_idx)
            .copied()
            .collect();

        let read_schema = Arc::clone(&self.physical_schema);
        let embedded_name = unused_column_name(&read_schema, "__ducklake_embedded_row_id");
        let has_embedded_name = unused_column_name(&read_schema, "__ducklake_has_embedded_row_id");
        let snapshot_name = unused_column_name(&read_schema, "__ducklake_embedded_snapshot_id");
        let file_id_name = unused_column_name(&read_schema, "__ducklake_data_file_id");
        let row_id_start_name = unused_column_name(&read_schema, "__ducklake_row_id_start");
        let pos_name = unique_row_pos_name(
            read_schema.as_ref(),
            [
                embedded_name.as_str(),
                has_embedded_name.as_str(),
                snapshot_name.as_str(),
                file_id_name.as_str(),
                row_id_start_name.as_str(),
            ]
            .into_iter(),
        );
        let mut file_fields: Vec<Arc<Field>> = read_schema.fields().iter().cloned().collect();
        file_fields.push(Arc::new(Field::new(&embedded_name, DataType::Int64, true)));
        file_fields.push(Arc::new(Field::new(
            &has_embedded_name,
            DataType::Boolean,
            true,
        )));
        file_fields.push(Arc::new(Field::new(&snapshot_name, DataType::Int64, true)));
        let table_schema = TableSchema::builder(Arc::new(Schema::new(file_fields)))
            .with_table_partition_cols(vec![
                Arc::new(Field::new(&file_id_name, DataType::Int64, false)),
                Arc::new(Field::new(&row_id_start_name, DataType::Int64, true)),
            ])
            .with_virtual_columns(vec![row_pos_virtual_field(&pos_name)])
            .build();
        let read_len = read_schema.fields().len();

        let mut partitioned_files = Vec::with_capacity(files.len());
        let mut deletes = HashMap::new();
        let mut paths = HashMap::with_capacity(files.len());
        for table_file in files {
            let mut pf = self.partitioned_file(&table_file.file)?;
            pf.partition_values = vec![
                ScalarValue::Int64(Some(table_file.data_file_id)),
                ScalarValue::Int64(table_file.row_id_start),
            ];
            partitioned_files.push(pf);
            paths.insert(table_file.data_file_id, table_file.file.path.clone());
            if let Some(inlined) = inlined_deletes.get(&table_file.data_file_id) {
                deletes.insert(
                    table_file.data_file_id,
                    FileDeletes {
                        delete_file: None,
                        catalog_deleted: None,
                        inlined: inlined.clone(),
                        read_snapshot: Some(self.snapshot_id),
                    },
                );
            }
        }

        let data_columns = physical_projection.len();
        let mut scan_projection = physical_projection.clone();
        scan_projection.extend([
            read_len,
            read_len + 1,
            read_len + 2,
            read_len + 3,
            read_len + 4,
            read_len + 5,
        ]);
        let builder = self
            .scan_config_builder(Arc::new(
                self.create_parquet_source(state, table_schema.clone())?,
            ))
            .with_file_group(FileGroup::new(partitioned_files))
            .with_projection_indices(Some(scan_projection))?
            .with_expr_adapter(Some(Arc::new(
                FieldIdExprAdapterFactory::new(&self.columns).with_row_lineage(RowLineageProbes {
                    embedded: Some(embedded_name.clone()),
                    has_embedded: Some(has_embedded_name.clone()),
                    embedded_snapshot: Some(snapshot_name.clone()),
                }),
            )));
        let scan = self.split_scan(DataSourceExec::from_data_source(builder.build()), state)?;
        let read_order = scan_read_order(&scan);
        // Scan output: data columns, then embedded row id, its flag, embedded
        // snapshot, file id, row_id_start, position.
        let filtered: Arc<dyn ExecutionPlan> = Arc::new(SnapshotFilterExec::try_new(
            scan,
            snapshot_name,
            self.snapshot_id,
        )?);
        let mut exec: Arc<dyn ExecutionPlan> = match rowid_idx {
            Some(_) => {
                let lineage: Arc<dyn ExecutionPlan> = Arc::new(RowLineageExec::try_new(
                    filtered,
                    LineageColumns {
                        embedded: data_columns,
                        has_embedded: data_columns + 1,
                        file_id: data_columns + 3,
                        row_id_start: data_columns + 4,
                        position: data_columns + 5,
                    },
                    data_columns,
                    paths,
                )?);
                Arc::new(
                    LazyDeleteFilterExec::try_new(
                        lineage,
                        data_columns + 1,
                        data_columns + 2,
                        deletes,
                        self.object_store_url.as_ref().clone(),
                    )?
                    .with_read_order(read_order)
                    .with_position_memo(self.delete_memo.clone()),
                )
            },
            None => Arc::new(
                LazyDeleteFilterExec::try_new(
                    filtered,
                    data_columns + 3,
                    data_columns + 5,
                    deletes,
                    self.object_store_url.as_ref().clone(),
                )?
                .with_read_order(read_order)
                .with_position_memo(self.delete_memo.clone()),
            ),
        };
        // Present the catalog columns (and `rowid`) in the requested order; the
        // probes are left behind.
        exec = Arc::new(ColumnRenameExec::new_with_constants(
            exec,
            Arc::clone(&output_schema),
            HashMap::new(),
            HashMap::new(),
        ));
        if has_struct_or_map_column(&read_schema) {
            exec = Arc::new(OpenTimeFilterBarrierExec::new(exec));
        }
        let nan_unsafe_columns = self.nan_unsafe_float_columns(files, file_statistics);
        if !nan_unsafe_columns.is_empty() {
            exec = Arc::new(NanPruningBarrierExec::new(exec, nan_unsafe_columns));
        }
        Ok(exec)
    }

    /// The visible inlined rows a `rowid` scan reads, with their stable row
    /// ids, `filter` narrowing them in the catalog.
    fn read_inlined_rows_with_row_ids(
        &self,
        filter: Option<&InlinedFilter>,
    ) -> Result<Vec<DuckLakeInlinedRows>> {
        let inlined = self.provider.read_inlined_rows(
            self.table_id,
            &self.columns,
            crate::metadata_provider::InlinedRowSelection::VisibleAt(self.snapshot_id),
            filter,
        )?;
        self.inlined_materialized_row_count.store(
            inlined.iter().map(|rows| rows.batch.num_rows()).sum(),
            Ordering::Relaxed,
        );
        Ok(inlined)
    }

    /// Output schema for a rowid-projected scan: physical fields
    /// (using their user-facing renamed names from `self.schema`) interleaved
    /// with the synthetic `rowid` field at `rowid_idx`.
    /// The inlined rows `inlined` under `user_proj`, with `rowid` at
    /// `rowid_idx` taken from each row's stable row id, or `None` when there
    /// are none.
    fn inlined_rowid_exec(
        &self,
        inlined: Vec<DuckLakeInlinedRows>,
        user_proj: &[usize],
        rowid_idx: usize,
    ) -> DataFusionResult<Option<Arc<dyn ExecutionPlan>>> {
        if inlined.is_empty() {
            return Ok(None);
        }
        // `rowid_idx` is the slot just past the physical columns, which is
        // where this schema carries it, so `user_proj` applies unchanged.
        debug_assert_eq!(rowid_idx, self.physical_schema.fields().len());
        let mut fields: Vec<Arc<Field>> = self.physical_schema.fields().iter().cloned().collect();
        fields.push(Arc::new(rowid_field()));
        let schema = Arc::new(Schema::new(fields));
        let batches = inlined
            .into_iter()
            .map(|rows| {
                let mut columns = rows.batch.columns().to_vec();
                columns.push(Arc::new(arrow::array::Int64Array::from(rows.row_ids)));
                RecordBatch::try_new(Arc::clone(&schema), columns)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let exec = MemorySourceConfig::try_new_exec(&[batches], schema, Some(user_proj.to_vec()))?;
        Ok(Some(exec))
    }

    fn output_schema_for_projection(&self, user_proj: &[usize], rowid_idx: usize) -> SchemaRef {
        let mut fields: Vec<Arc<Field>> = Vec::with_capacity(user_proj.len());
        for &i in user_proj {
            if i == rowid_idx {
                fields.push(Arc::new(rowid_field()));
            } else {
                fields.push(self.schema.fields()[i].clone());
            }
        }
        Arc::new(Schema::new(fields))
    }

    /// Whether `table_file` is a merged partial file being read at a snapshot
    /// BELOW its `partial_max` — i.e. some of its rows originate from snapshots
    /// newer than the read snapshot and must be dropped per-row. When false (the
    /// common case: an ordinary file, or a partial file read at or after
    /// `partial_max`), the file is read by the existing paths with no filtering.
    /// Partial files read below their `partial_max` keep only their inlined
    /// deletions on the snapshot-filtered path, so a live delete file of one —
    /// which a flush writes for the rows it moves that were deleted while
    /// inlined, each position with the snapshot that deleted it — is read here,
    /// at planning, and its positions visible at this snapshot join the file's
    /// inlined deletions. Returns the files without their delete file, and the
    /// deletions to apply to them.
    async fn absorb_partial_delete_files(
        &self,
        state: &dyn Session,
        files: Vec<&DuckLakeTableFile>,
        inlined_deletes: &HashMap<i64, HashSet<i64>>,
    ) -> DataFusionResult<(Vec<DuckLakeTableFile>, HashMap<i64, HashSet<i64>>)> {
        let mut deletes = HashMap::new();
        let mut out = Vec::with_capacity(files.len());
        for file in files {
            let mut file = file.clone();
            let mut positions = inlined_deletes
                .get(&file.data_file_id)
                .cloned()
                .unwrap_or_default();
            if let Some(delete_file) = file.delete_file.take() {
                positions.extend(
                    self.read_visible_delete_file_positions(state, &delete_file)
                        .await?,
                );
                file.delete_file_id = None;
                file.delete_count = None;
            }
            if !positions.is_empty() {
                deletes.insert(file.data_file_id, positions);
            }
            out.push(file);
        }
        Ok((out, deletes))
    }

    fn needs_snapshot_filter(&self, table_file: &DuckLakeTableFile) -> bool {
        table_file
            .partial_max
            .is_some_and(|partial_max| self.snapshot_id < partial_max)
    }

    /// Build a plan for a single merged **partial file** read at a snapshot below
    /// its `partial_max`. Reads every column (data + embedded rowid + embedded
    /// snapshot-id), drops rows whose embedded origin snapshot exceeds the read
    /// snapshot via [`SnapshotFilterExec`], then presents `output_schema` (which
    /// also projects away the embedded snapshot-id and any unrequested embedded
    /// rowid column). Used only on the cold time-travel path, so it reads all
    /// columns and lets `LIMIT` apply above rather than pushing it into the scan.
    async fn build_exec_for_partial_file(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        inlined_positions: Option<&HashSet<i64>>,
        output_schema: SchemaRef,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        // This path applies only `inlined_positions`: callers fold a live delete
        // file's visible positions into them first
        // (`absorb_partial_delete_files`), so a file still carrying one fails
        // loudly rather than return rows the delete file says are gone.
        if table_file.delete_file.is_some() {
            return Err(DataFusionError::Internal(format!(
                "partial file \"{}\" has a live delete file at read snapshot {}, which the \
                 snapshot-filtered read path cannot apply",
                table_file.file.path, self.snapshot_id
            )));
        }

        let file_cfg = self.build_file_read_config(state, &table_file.file).await?;

        let snap_name = file_cfg
            .embedded_snapshot_parquet_name
            .clone()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "partial file \"{}\" is missing its embedded snapshot-id column",
                    table_file.file.path
                ))
            })?;

        // Same contract as every other rowid path, and as the C++ extension: a
        // file with neither an embedded rowid nor a catalog `row_id_start` has no
        // reconstructable lineage. Gated on the output actually carrying `rowid`,
        // because this function serves two callers: the rowid-projected read and
        // an ordinary time-travel read, which projects the embedded column away
        // and needs no lineage at all. A merged partial file carries either the
        // embedded column or a `row_id_start` (a merge of rowid-adjacent files),
        // so this is a guard against a foreign catalog rather than a live case —
        // but without it the rowid caller's failure is a
        // confusing "no field named rowid" from the rename layer instead of a
        // statement of what is actually missing.
        if output_schema.field_with_name(ROWID_COLUMN_NAME).is_ok()
            && file_cfg.embedded_rowid_parquet_name.is_none()
            && table_file.row_id_start.is_none()
        {
            return Err(DataFusionError::Execution(format!(
                "File \"{}\" has no embedded `_ducklake_internal_row_id` column and no \
                 `row_id_start` set in the catalog — row lineage cannot be reconstructed",
                table_file.file.path
            )));
        }

        // Append the embedded snapshot-id column to the file's read schema so the
        // scan materializes it. It is deliberately absent from the cached
        // `read_schema` (that would shift the embedded-rowid column off the end,
        // which other read paths rely on), so we append it here.
        let mut fields: Vec<Arc<Field>> = file_cfg.read_schema.fields().iter().cloned().collect();
        fields.push(Arc::new(Field::new(&snap_name, DataType::Int64, true)));
        let read_schema = Arc::new(Schema::new(fields));
        let projection: Vec<usize> = (0..read_schema.fields().len()).collect();

        let deleted_positions = self
            .deleted_positions_for_file(state, table_file, inlined_positions)
            .await?;
        let scan: Arc<dyn ExecutionPlan> = if deleted_positions.is_empty() {
            let resolved_path = self.resolve_file_path(&table_file.file)?;
            let mut pf = PartitionedFile::new(
                &resolved_path,
                validated_file_size(table_file.file.file_size_bytes, &resolved_path)?,
            );
            if let Some(hint) = metadata_size_hint(table_file.file.footer_size) {
                pf = pf.with_metadata_size_hint(hint);
            }
            let builder = self
                .scan_config_builder(Arc::new(
                    self.create_parquet_source(state, read_schema.clone())?,
                ))
                .with_file_group(FileGroup::new(vec![pf]))
                .with_projection_indices(Some(projection))?;
            DataSourceExec::from_data_source(builder.build())
        } else {
            // Positional: the reader appends the physical row position, which the
            // delete filter matches the delete set against.
            let (table_schema, pos_table_idx, _pos_name) =
                positional_table_schema(read_schema.clone());
            let mut proj = projection;
            proj.push(pos_table_idx);
            let pos_index = proj.len() - 1;
            let builder = self
                .scan_config_builder(Arc::new(self.create_parquet_source(state, table_schema)?))
                .with_file_group(FileGroup::new(vec![
                    self.partitioned_file(&table_file.file)?,
                ]))
                .with_projection_indices(Some(proj))?;
            let scan = DataSourceExec::from_data_source(builder.build());
            Arc::new(DeleteFilterExec::try_new(
                scan,
                table_file.file.path.clone(),
                Arc::new(deleted_positions),
                pos_index,
            )?)
        };

        // No `NanPruningBarrierExec` here: `SnapshotFilterExec` implements neither
        // `gather_filters_for_pushdown` nor `try_pushdown_sort`, so DataFusion's
        // defaults bar every parent filter and every sort, and nothing can reach
        // the reader's float pruning. Give `SnapshotFilterExec` either one and
        // this path needs the barrier — see `build_exec_for_files_with_deletes`
        // for the shape. Sort pushdown needs it for the same reason filters do:
        // it reorders files and row groups from the same NaN-blind statistics
        // (see `NanPruningBarrierExec::try_pushdown_sort`).
        //
        // Drop rows newer than the read snapshot, then present the catalog schema.
        let filtered: Arc<dyn ExecutionPlan> = Arc::new(SnapshotFilterExec::try_new(
            scan,
            snap_name,
            self.snapshot_id,
        )?);
        Ok(Arc::new(ColumnRenameExec::new_with_constants(
            filtered,
            output_schema,
            file_cfg.name_mapping.clone(),
            file_cfg.constants.clone(),
        )))
    }

    /// A read-only clone of this table (no writer, no rowid projection, fresh
    /// per-file read-config cache) carrying exactly the metadata a scan needs.
    /// [`DuckLakeUpdateExec`] holds one so it can drive the per-file update
    /// scans ([`Self::apply_update_to_batches`]) at execute time — `update()` only
    /// has `&self`, so it cannot hand the exec an `Arc<Self>` directly.
    #[cfg(feature = "write")]
    fn read_only_clone(&self) -> DuckLakeTable {
        DuckLakeTable {
            table_id: self.table_id,
            table_name: self.table_name.clone(),
            provider: Arc::clone(&self.provider),
            snapshot_id: self.snapshot_id,
            object_store_url: self.object_store_url.clone(),
            table_path: self.table_path.clone(),
            snapshot_rebind: None,
            schema: self.physical_schema.clone(),
            physical_schema: self.physical_schema.clone(),
            row_lineage: false,
            columns: self.columns.clone(),
            column_defaults: self.column_defaults.clone(),
            fields: self.fields.clone(),
            name_mapping_cache: Arc::clone(&self.name_mapping_cache),
            table_statistics: self.table_statistics.clone(),
            partition_spec: self.partition_spec.clone(),
            // `snapshot_id`/cache match the post-#163 struct (Arc-wrapped cache,
            // pinned snapshot). A read-only clone starts with an empty cache.
            file_read_config_cache: Arc::new(std::sync::Mutex::new(HashMap::new())),
            inlined_materialized_row_count: Arc::clone(&self.inlined_materialized_row_count),
            inlined_absent_through: Arc::clone(&self.inlined_absent_through),
            read_options: self.read_options.clone(),
            delete_memo: self.delete_memo.clone(),
            #[cfg(feature = "encryption")]
            encryption_keys: Arc::clone(&self.encryption_keys),
            schema_name: None,
            writer: None,
            write_options: self.write_options.clone(),
        }
    }

    /// Physical (data-column) schema this table reads/writes, without the
    /// synthetic `rowid`. Used by `DuckLakeUpdateExec` to author the rewritten
    /// data file, and by the reads by `rowid`.
    pub(crate) fn physical_schema(&self) -> SchemaRef {
        self.physical_schema.clone()
    }

    /// This table opened again at the catalog's head, with the same writer and
    /// write options: after a maintenance step committed a snapshot this
    /// handle cannot see.
    #[cfg(feature = "write")]
    pub(crate) fn reopened_at_head(&self) -> crate::Result<Self> {
        let head = self.provider.get_current_snapshot()?;
        let mut table = Self::new(
            self.table_id,
            self.table_name.clone(),
            Arc::clone(&self.provider),
            head,
            Arc::clone(&self.object_store_url),
            self.table_path.clone(),
        )?
        .with_row_lineage(self.row_lineage);
        table.schema_name = self.schema_name.clone();
        table.writer = self.writer.clone();
        table.write_options = self.write_options.clone();
        Ok(table)
    }

    /// The metadata writer, when this table was opened writable
    /// (`DuckLakeCatalog::with_writer`). Used by the compaction ops.
    #[cfg(feature = "write")]
    pub(crate) fn writer(&self) -> Option<&Arc<dyn MetadataWriter>> {
        self.writer.as_ref()
    }

    /// Resolved catalog settings with explicit Rust overrides applied. Used by
    /// maintenance writes so their Parquet layout matches ordinary inserts.
    #[cfg(feature = "write")]
    pub(crate) fn write_options(&self) -> &crate::table_writer::DuckLakeWriteOptions {
        &self.write_options
    }

    /// The schema name, when this table was opened writable. Used by the
    /// compaction ops to author output file paths.
    #[cfg(feature = "write")]
    pub(crate) fn schema_name(&self) -> Option<&str> {
        self.schema_name.as_deref()
    }

    /// This table's name. Used by the compaction ops for output file paths, and
    /// in errors.
    pub(crate) fn table_name(&self) -> &str {
        &self.table_name
    }

    pub(crate) fn snapshot_id(&self) -> i64 {
        self.snapshot_id
    }

    pub(crate) fn snapshot_rebind(&self) -> Option<&Arc<SnapshotRebind>> {
        self.snapshot_rebind.as_ref()
    }

    pub(crate) fn with_snapshot_rebind(mut self, rebind: Arc<SnapshotRebind>) -> Self {
        self.snapshot_rebind = Some(rebind);
        self
    }

    /// This table's catalog `table_id`. Used by the compaction commit and the snapshot
    /// consistency rule.
    pub(crate) fn table_id(&self) -> i64 {
        self.table_id
    }

    /// The metadata provider this table reads through.
    #[cfg(feature = "write")]
    pub(crate) fn provider(&self) -> &Arc<dyn MetadataProvider> {
        &self.provider
    }

    /// The table's resolved data directory, which relative file paths resolve
    /// against.
    #[cfg(feature = "write")]
    pub(crate) fn table_path(&self) -> &str {
        &self.table_path
    }

    /// The snapshot this table was opened at — the base the compaction sources
    /// are read against, threaded to the commit as its conflict base.
    #[cfg(feature = "write")]
    pub(crate) fn base_snapshot(&self) -> i64 {
        self.snapshot_id
    }

    /// The object store URL for resolving this table's file paths.
    #[cfg(feature = "write")]
    pub(crate) fn object_store_url(&self) -> &Arc<ObjectStoreUrl> {
        &self.object_store_url
    }

    /// The table's live sort spec at the current catalog head, if any. The write
    /// and compaction paths use it to order rows before writing (tightening
    /// per-file min/max). Read at the head, not the pinned read snapshot, so a
    /// `SET SORTED BY` applied after this provider was opened is honored.
    #[cfg(feature = "write")]
    pub(crate) fn live_sort_spec(&self) -> crate::Result<Option<crate::sort::SortSpec>> {
        let head = self.provider.get_current_snapshot()?;
        self.provider.get_sort_spec(self.table_id, head)
    }

    /// The table's partition spec live at the CURRENT catalog head (not the
    /// snapshot this provider is pinned to) — the generation any write committing
    /// now must agree with. Mirrors [`Self::live_sort_spec`]; the pinned
    /// `self.partition_spec` remains the one used for read pruning, which is
    /// snapshot-bound.
    #[cfg(feature = "write")]
    pub(crate) fn live_partition_spec(&self) -> crate::Result<Option<PartitionSpec>> {
        let head = self.provider.get_current_snapshot()?;
        self.provider.get_partition_spec(self.table_id, head)
    }

    /// The live columns' catalog `column_id`s in `column_order` — the parquet
    /// field-ids a compaction output must bake in so its data columns map back
    /// to the catalog on read.
    #[cfg(feature = "write")]
    pub(crate) fn column_ids(&self) -> Vec<i64> {
        let mut ids = Vec::new();
        for column in &self.columns {
            ids.push(column.column_id);
            ids.extend_from_slice(&column.nested_column_ids);
        }
        ids
    }

    /// The live top-level columns, in `column_order`.
    #[cfg(feature = "write")]
    pub(crate) fn table_columns(&self) -> &[DuckLakeTableColumn] {
        &self.columns
    }

    #[cfg(feature = "write")]
    pub(crate) fn top_level_column_ids(&self) -> Vec<i64> {
        self.columns.iter().map(|column| column.column_id).collect()
    }

    /// What `merge_adjacent_files` needs from one candidate's PARQUET FOOTER.
    /// Both facts come from the same footer read (memoized in the per-file
    /// read-config cache), so asking for them together costs one lookup.
    #[cfg(feature = "write")]
    pub(crate) async fn merge_source_facts(
        &self,
        state: &dyn Session,
        file: &DuckLakeFileData,
    ) -> DataFusionResult<MergeSourceFacts> {
        let cfg = self.build_file_read_config(state, file).await?;
        Ok(MergeSourceFacts {
            drops_current_columns: cfg.drops_current_columns,
            has_embedded_snapshot: cfg.embedded_snapshot_parquet_name.is_some(),
        })
    }

    /// Build the positional read plan (and the metadata needed to interpret it)
    /// for one source file of an `UPDATE`. Runs at PLAN time: it reads the
    /// parquet footer (field-ids, row-group layout) and the file's live delete
    /// positions — the same plan-time reads `scan()` performs — but executes NO
    /// data scan and mutates nothing. The returned [`UpdateSourceScan::scan`]
    /// yields the physical data columns (logical order), the embedded rowid
    /// column when the file has one, and the internal physical-position column;
    /// [`Self::apply_update_to_batches`] turns its collected batches into the
    /// rewritten rows at execute time.
    ///
    /// Errors if the file has neither an embedded `_ducklake_internal_row_id`
    /// column nor a catalog `row_id_start`: its lineage cannot be reconstructed,
    /// so rewriting it would fabricate rowids.
    #[cfg(feature = "write")]
    pub(crate) async fn build_update_scan(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        inlined_positions: Option<&HashSet<i64>>,
    ) -> DataFusionResult<UpdateSourceScan> {
        self.build_update_scan_with_snapshot(state, table_file, false, inlined_positions, None)
            .await
    }

    /// [`Self::build_update_scan`] of every row of the file, and the deletes to
    /// mask it with, which are read only when a scan of the file asks for them
    /// ([`RewriteDeletes::positions`]): a rewrite packs many source files into one
    /// plan, and planning it holds none of their delete sets. `None` when the
    /// file has no deletes.
    #[cfg(feature = "write")]
    pub(crate) async fn build_rewrite_scan(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        inlined_positions: Option<HashSet<i64>>,
    ) -> DataFusionResult<(UpdateSourceScan, Option<Arc<RewriteDeletes>>)> {
        let mut unmasked = table_file.clone();
        let delete_file = unmasked
            .delete_file
            .take()
            .map(|delete_file| self.delete_file_scan(state, &delete_file))
            .transpose()?;
        let scan = self.build_update_scan(state, &unmasked, None).await?;
        let inlined = inlined_positions.unwrap_or_default();
        let deletes = (delete_file.is_some() || !inlined.is_empty()).then(|| {
            Arc::new(RewriteDeletes {
                delete_file,
                inlined,
                object_store_url: self.object_store_url.as_ref().clone(),
                read: Default::default(),
            })
        });
        Ok((scan, deletes))
    }

    /// [`Self::build_update_scan`] for an `UPDATE ... WHERE predicate`: the
    /// predicate is also handed to the Parquet reader, so row groups and pages
    /// whose statistics rule it out are never decoded. Without it, updating one
    /// row reads every row of every candidate file.
    ///
    /// This is the same pushdown [`Self::resolve_positions`] does for `DELETE`,
    /// under the same [`Self::predicate_is_prunable`] guard, and safe for the
    /// same reason: positions come from the reader's physical-position column
    /// (derived from row-group offsets), so skipping row groups never shifts
    /// them, and a skipped row could not have matched. The scan still yields
    /// candidate rows only; [`Self::apply_update_to_batches`] re-applies the
    /// predicate to choose the rows it rewrites.
    #[cfg(feature = "write")]
    pub(crate) async fn build_update_scan_filtered(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        inlined_positions: Option<&HashSet<i64>>,
        predicate: Option<&Arc<dyn PhysicalExpr>>,
    ) -> DataFusionResult<UpdateSourceScan> {
        self.build_update_scan_with_snapshot(state, table_file, false, inlined_positions, predicate)
            .await
    }

    /// [`Self::build_update_scan`], additionally projecting the file's embedded
    /// per-row `_ducklake_internal_snapshot_id` column when `want_snapshot_id`.
    ///
    /// Only a merge re-reading a source that PHYSICALLY carries that column sets
    /// it: such a source's rows each hold their own origin snapshot, so the
    /// merged output must copy the column through rather than stamp one origin
    /// on every row. Errors when the file carries no such column — the caller
    /// decides from the footer, so asking for a column that is not there is a
    /// bug, and inventing origins would silently re-attribute history.
    ///
    /// The column is appended to a LOCAL read schema rather than to the cached
    /// [`FileReadConfig::read_schema`], which ends with the embedded rowid that
    /// the other read paths index from the end.
    #[cfg(feature = "write")]
    pub(crate) async fn build_update_scan_with_snapshot(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        want_snapshot_id: bool,
        inlined_positions: Option<&HashSet<i64>>,
        predicate: Option<&Arc<dyn PhysicalExpr>>,
    ) -> DataFusionResult<UpdateSourceScan> {
        self.build_update_scan_selecting(
            state,
            table_file,
            want_snapshot_id,
            inlined_positions,
            predicate,
            None,
        )
        .await
    }

    /// [`Self::build_update_scan_with_snapshot`], reading only the rows of
    /// `selection` when one is given: with the session's `enable_page_index`
    /// on (the default), the scan loads the file's page index and fetches just
    /// the pages holding those rows.
    #[cfg(feature = "write")]
    pub(crate) async fn build_update_scan_selecting(
        &self,
        state: &dyn Session,
        table_file: &DuckLakeTableFile,
        want_snapshot_id: bool,
        inlined_positions: Option<&HashSet<i64>>,
        predicate: Option<&Arc<dyn PhysicalExpr>>,
        selection: Option<datafusion::parquet::arrow::arrow_reader::RowSelection>,
    ) -> DataFusionResult<UpdateSourceScan> {
        let file_cfg = self.build_file_read_config(state, &table_file.file).await?;
        let has_embedded = file_cfg.embedded_rowid_parquet_name.is_some();

        if !has_embedded && table_file.row_id_start.is_none() {
            return Err(DataFusionError::Execution(format!(
                "File \"{}\" has no embedded `_ducklake_internal_row_id` column and no \
                 `row_id_start` in the catalog — cannot preserve row lineage through UPDATE",
                table_file.file.path
            )));
        }

        // Both delete sources mask the scan, but only prior Parquet positions are
        // carried into the replacement Parquet delete file. Inlined positions
        // remain owned by their metadata table until an explicit flush.
        let existing_parquet_deletes = match &table_file.delete_file {
            Some(delete_file) => self.read_delete_file_entries(state, delete_file).await?,
            None => HashMap::new(),
        };
        let mut deleted_positions: HashSet<i64> =
            existing_parquet_deletes.keys().copied().collect();
        if let Some(inlined) = inlined_positions {
            deleted_positions.extend(inlined);
        }

        // The scan schema is the cached per-file one, plus the embedded
        // snapshot-id column when this caller asked for it. Appending here (and
        // not in `build_file_read_config`) keeps the cached schema's invariant
        // that the embedded rowid, when present, is its LAST field.
        let read_schema = if want_snapshot_id {
            let snap_name = file_cfg
                .embedded_snapshot_parquet_name
                .clone()
                .ok_or_else(|| {
                    DataFusionError::Internal(format!(
                        "File \"{}\" carries no embedded `_ducklake_internal_snapshot_id` \
                         column, so its rows' origin snapshots cannot be read",
                        table_file.file.path
                    ))
                })?;
            let mut fields: Vec<Arc<Field>> =
                file_cfg.read_schema.fields().iter().cloned().collect();
            fields.push(Arc::new(Field::new(&snap_name, DataType::Int64, true)));
            Arc::new(Schema::new(fields))
        } else {
            Arc::clone(&file_cfg.read_schema)
        };

        // Positional scan: the reader produces the physical position. Project the
        // physical columns (logical order), then for an embedded file the
        // embedded rowid column, then the position column.
        let physical_len = self.physical_schema.fields().len();
        let (table_schema, pos_table_idx, _pos_name) = positional_table_schema_reserving(
            read_schema.clone(),
            self.physical_schema
                .fields()
                .iter()
                .map(|field| field.name().as_str()),
        );
        // Built by pushing, so each appended column records the index it actually
        // landed at. Arithmetic off `physical_len` would silently misalign the
        // appended columns for a file that has one but not another, and all are
        // Int64 — nothing downstream would fail to downcast.
        let mut proj: Vec<usize> = (0..physical_len).collect();
        let embedded_batch_idx = has_embedded.then(|| {
            proj.push(file_cfg.read_schema.fields().len() - 1);
            proj.len() - 1
        });
        let embedded_snapshot_batch_idx = want_snapshot_id.then(|| {
            proj.push(read_schema.fields().len() - 1);
            proj.len() - 1
        });
        proj.push(pos_table_idx);
        let pos_index = proj.len() - 1;

        // Prune row groups and pages with the UPDATE's predicate when it is safe
        // to (see `build_update_scan_filtered`). Its column indices are the
        // table's logical order, which the first `physical_len` fields of the
        // read schema follow.
        let mut source = self.create_parquet_source(state, table_schema)?;
        if let Some(predicate) = predicate
            && self.predicate_is_prunable(predicate, &file_cfg)
        {
            source = source.with_predicate(Arc::clone(predicate));
        }
        let mut file = self.partitioned_file(&table_file.file)?;
        let selecting = selection.is_some();
        if let Some(selection) = selection {
            file = file.with_extension(
                datafusion::datasource::physical_plan::parquet::ParquetRowSelection::new(selection),
            );
            source = source.with_parquet_file_reader_factory(cached_parquet_reader_factory(
                state,
                self.object_store_url.as_ref(),
            )?);
        }
        let scan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
            self.scan_config_builder(Arc::new(source))
                .with_file_group(FileGroup::new(vec![file]))
                .with_projection_indices(Some(proj))?
                .build(),
        );
        // A selected read touches a few pages; splitting the file into byte
        // ranges would only add opens.
        let mut plan = if selecting {
            scan
        } else {
            self.split_across_partitions(scan, state, &file_cfg)?
        };
        // Mask with BOTH delete sources (#262): inlined positions and prior
        // Parquet ones. Only `existing_parquet_deletes` is carried forward into
        // the replacement delete file.
        if !deleted_positions.is_empty() {
            plan = Arc::new(DeleteFilterExec::try_new(
                plan,
                table_file.file.path.clone(),
                Arc::new(deleted_positions),
                pos_index,
            )?);
        }

        let every_column: Vec<usize> = (0..physical_len).collect();
        plan = self.present_file_read_config(plan, &file_cfg, &every_column)?;

        Ok(UpdateSourceScan {
            scan: plan,
            physical_len,
            embedded_batch_idx,
            embedded_snapshot_batch_idx,
            pos_index,
            row_id_start: table_file.row_id_start,
            existing_parquet_deletes,
            record_count: table_file.max_row_count,
            data_file_id: table_file.data_file_id,
            delete_file_id: table_file.delete_file_id,
            source_path: table_file.file.path.clone(),
        })
    }

    /// Turn the batches collected from an [`UpdateSourceScan`] into the rewritten
    /// row versions for one source file: select the rows matching `predicate`
    /// (or every live row when it is `None`), apply `assignments`, and RETAIN
    /// each row's original rowid so lineage survives the rewrite. Pure and
    /// synchronous — the exec runs it at execute time after `collect`ing the
    /// scan, so no [`Session`] is required.
    ///
    /// `assignments` are `(physical_column_index, new_value_expr)`; unlisted
    /// columns carry through unchanged. Returned batches are
    /// `[physical columns (catalog types)..., rowid]`, ready for
    /// [`DuckLakeTableWriter::begin_write_with_embedded_rowid`](crate::table_writer::DuckLakeTableWriter::begin_write_with_embedded_rowid).
    /// The original rowid is the embedded column when the file has one, else
    /// `row_id_start + physical_position`.
    ///
    /// The per-batch work lives in [`rewrite_scanned_batch`], which compaction
    /// applies inside its execution plan rather than after a `collect`, so both
    /// paths produce byte-identical rows.
    #[cfg(feature = "write")]
    pub(crate) fn apply_update_to_batches(
        &self,
        scan: &UpdateSourceScan,
        batches: &[RecordBatch],
        predicate: Option<&Arc<dyn PhysicalExpr>>,
        assignments: &[(usize, Arc<dyn PhysicalExpr>)],
    ) -> DataFusionResult<FileUpdateOutput> {
        // Assignment expressions may yield NULL even when the catalog field is
        // NOT NULL. Keep this intermediate batch permissive so DuckLake's shared
        // validator can report the catalog column path before any delete file is
        // authored; the writer still uses `physical_schema` as the target schema.
        let mut out_fields: Vec<Arc<Field>> = self
            .physical_schema
            .fields()
            .iter()
            .map(|field| Arc::new(field.as_ref().clone().with_nullable(true)))
            .collect();
        out_fields.push(Arc::new(rowid_field()));
        let out_schema = Arc::new(Schema::new(out_fields));

        let mut updated_batches: Vec<RecordBatch> = Vec::new();
        let mut new_positions: Vec<i64> = Vec::new();

        for batch in batches {
            let Some(rewritten) = rewrite_scanned_batch(
                &self.physical_schema,
                &out_schema,
                scan,
                batch,
                predicate,
                assignments,
            )?
            else {
                continue;
            };
            updated_batches.push(rewritten.batch);
            new_positions.extend(rewritten.positions);
        }

        let matched_count = new_positions.len();
        let mut matched_positions = new_positions;
        matched_positions.sort_unstable();
        let mut cumulative: HashSet<i64> = scan.existing_parquet_deletes.keys().copied().collect();
        cumulative.extend(matched_positions.iter().copied());
        let mut cumulative_positions: Vec<i64> = cumulative.into_iter().collect();
        cumulative_positions.sort_unstable();

        Ok(FileUpdateOutput {
            updated_batches,
            matched_count,
            matched_positions,
            cumulative_positions,
        })
    }

    /// Rewrite the visible inlined rows of `inlined` that `predicate` matches,
    /// as [`Self::apply_update_to_batches`] rewrites a Parquet file's rows: the
    /// result is `[physical columns..., rowid]`, each row keeping its row id,
    /// together with the row identities the new versions supersede.
    #[cfg(feature = "write")]
    pub(crate) fn apply_update_to_inlined(
        &self,
        inlined: &crate::metadata_provider::DuckLakeInlinedData,
        predicate: Option<&Arc<dyn PhysicalExpr>>,
        assignments: &[(usize, Arc<dyn PhysicalExpr>)],
    ) -> DataFusionResult<Option<(RecordBatch, Vec<crate::metadata_writer::InlinedRowRef>)>> {
        let batch = &inlined.batch;
        let n = batch.num_rows();
        if n == 0 {
            return Ok(None);
        }
        if batch.num_columns() != self.physical_schema.fields().len() {
            return Err(DataFusionError::Internal(format!(
                "inlined rows of '{}' have {} columns, the table has {}",
                inlined.table_name,
                batch.num_columns(),
                self.physical_schema.fields().len()
            )));
        }
        let mut phys_cols: Vec<ArrayRef> = Vec::with_capacity(batch.num_columns());
        for (i, column) in batch.columns().iter().enumerate() {
            phys_cols.push(crate::column_rename::coerce_column(
                column,
                self.physical_schema.field(i).data_type(),
            )?);
        }
        let permissive = Arc::new(Schema::new(
            self.physical_schema
                .fields()
                .iter()
                .map(|field| Arc::new(field.as_ref().clone().with_nullable(true)))
                .collect::<Vec<_>>(),
        ));
        let phys_batch = RecordBatch::try_new(Arc::clone(&permissive), phys_cols.clone())?;
        let mask: BooleanArray = match predicate {
            Some(p) => {
                let arr = p.evaluate(&phys_batch)?.into_array(n)?;
                let b = arr.as_any().downcast_ref::<BooleanArray>().ok_or_else(|| {
                    DataFusionError::Execution(
                        "UPDATE predicate did not evaluate to a boolean".to_string(),
                    )
                })?;
                BooleanArray::from(
                    (0..n)
                        .map(|i| b.is_valid(i) && b.value(i))
                        .collect::<Vec<bool>>(),
                )
            },
            None => BooleanArray::from(vec![true; n]),
        };
        if mask.true_count() == 0 {
            return Ok(None);
        }
        let matched = arrow::compute::filter_record_batch(&phys_batch, &mask)
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?;
        let rows = matched.num_rows();
        let mut out_cols: Vec<ArrayRef> = matched.columns().to_vec();
        for (col_idx, expr) in assignments {
            let val = expr.evaluate(&matched)?.into_array(rows)?;
            out_cols[*col_idx] = crate::column_rename::coerce_column(
                &val,
                self.physical_schema.field(*col_idx).data_type(),
            )?;
        }
        let mut superseded = Vec::with_capacity(rows);
        let mut row_ids = Vec::with_capacity(rows);
        for (row, row_id) in inlined.row_ids.iter().enumerate() {
            if mask.value(row) {
                row_ids.push(*row_id);
                superseded.push(crate::metadata_writer::InlinedRowRef {
                    table_name: inlined.table_name.clone(),
                    row_id: *row_id,
                });
            }
        }
        out_cols.push(Arc::new(Int64Array::from(row_ids)));
        let mut out_fields: Vec<Arc<Field>> = permissive.fields().iter().cloned().collect();
        out_fields.push(Arc::new(rowid_field()));
        let out = RecordBatch::try_new(Arc::new(Schema::new(out_fields)), out_cols)?;
        Ok(Some((out, superseded)))
    }
}

/// What one merge candidate's parquet footer says about it, from
/// [`DuckLakeTable::merge_source_facts`].
#[cfg(feature = "write")]
#[derive(Clone, Copy)]
pub(crate) struct MergeSourceFacts {
    /// The file carries a data column that is no longer in the table's current
    /// schema (dropped since it was written). Merged output is written at the
    /// current schema, so merging such a file would lose that column's data —
    /// and remove the file that still holds it.
    pub(crate) drops_current_columns: bool,
    /// The file physically embeds the per-row `_ducklake_internal_snapshot_id`
    /// column, so its rows' origin snapshots are read from it rather than taken
    /// as the file's single catalog `begin_snapshot`. This is the ONLY thing
    /// that decides where a merge source's origins come from — the catalog's
    /// `partial_max` can be NULL on a file that carries the column (providers
    /// that do not read the field, catalogs predating it), and keying off it
    /// would re-stamp every row with one origin and drop the column.
    pub(crate) has_embedded_snapshot: bool,
}

/// The error reading the partial file `table_file` at `snapshot_id` (before
/// its last snapshot) fails with when it carries no embedded
/// `_ducklake_internal_snapshot_id` column, as official's reader fails
/// ("Snapshot filter was specified but snapshot column was not present").
fn missing_snapshot_column(table_file: &DuckLakeTableFile, snapshot_id: i64) -> DataFusionError {
    DataFusionError::Execution(format!(
        "partial file \"{}\" carries no embedded `_ducklake_internal_snapshot_id` column, so \
         the rows it holds at snapshot {snapshot_id} cannot be told apart",
        table_file.file.path
    ))
}

/// Output schema of a rewritten source file: the table's physical columns (in
/// catalog types) followed by the preserved `rowid`. `UPDATE` and compaction
/// share it so both emit exactly the same shape.
#[cfg(feature = "write")]
pub(crate) fn rewrite_output_schema(physical_schema: &SchemaRef) -> SchemaRef {
    let mut fields: Vec<Arc<Field>> = physical_schema.fields().iter().cloned().collect();
    fields.push(Arc::new(rowid_field()));
    Arc::new(Schema::new(fields))
}

/// One batch of [`DuckLakeTable::apply_update_to_batches`] output.
#[cfg(feature = "write")]
pub(crate) struct RewrittenBatch {
    /// `[physical columns (catalog types)..., rowid]` for the matched rows.
    pub(crate) batch: RecordBatch,
    /// Physical positions of the matched rows within the source file, in batch
    /// order — the positions the source file's new cumulative delete must mask.
    pub(crate) positions: Vec<i64>,
    /// The matched rows' embedded per-row origin snapshots, present exactly when
    /// the scan projected them ([`UpdateSourceScan::embedded_snapshot_batch_idx`]).
    /// Filtered with the same mask as the data columns, so each value still
    /// travels with its own row.
    pub(crate) origin_snapshots: Option<ArrayRef>,
}

/// Rewrite ONE batch read from an [`UpdateSourceScan`] into its
/// `[physical columns..., rowid]` form, retaining each row's original rowid.
///
/// `Ok(None)` means the batch contributed nothing (it was empty, or `predicate`
/// matched no row); the caller skips it. `out_schema` must be
/// [`rewrite_output_schema`] of `physical_schema` — it is passed in so a
/// streaming caller builds it once rather than per batch.
///
/// Row-order independent: every value it reads (the physical columns, the
/// embedded rowid, the physical-position column) travels with its own row, so
/// the result is the same however the scan is partitioned or merged.
#[cfg(feature = "write")]
pub(crate) fn rewrite_scanned_batch(
    physical_schema: &SchemaRef,
    out_schema: &SchemaRef,
    scan: &UpdateSourceScan,
    batch: &RecordBatch,
    predicate: Option<&Arc<dyn PhysicalExpr>>,
    assignments: &[(usize, Arc<dyn PhysicalExpr>)],
) -> DataFusionResult<Option<RewrittenBatch>> {
    let physical_len = scan.physical_len;
    let n = batch.num_rows();
    if n == 0 {
        return Ok(None);
    }

    // Coerce physical columns to the catalog types the assignment /
    // predicate exprs (and the writer) expect.
    let mut phys_cols: Vec<ArrayRef> = Vec::with_capacity(physical_len);
    for i in 0..physical_len {
        phys_cols.push(crate::column_rename::coerce_column(
            batch.column(i),
            physical_schema.field(i).data_type(),
        )?);
    }
    let phys_batch = RecordBatch::try_new(Arc::clone(physical_schema), phys_cols.clone())?;

    let row_pos = batch
        .column(scan.pos_index)
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| {
            DataFusionError::Internal("physical-position column is not Int64".to_string())
        })?;

    // Predicate mask (all rows when there is no WHERE). A NULL predicate
    // result is a non-match (SQL semantics).
    let mask: BooleanArray = match predicate {
        Some(p) => {
            let arr = p.evaluate(&phys_batch)?.into_array(n)?;
            let b = arr.as_any().downcast_ref::<BooleanArray>().ok_or_else(|| {
                DataFusionError::Execution(
                    "UPDATE predicate did not evaluate to a boolean".to_string(),
                )
            })?;
            BooleanArray::from(
                (0..n)
                    .map(|i| b.is_valid(i) && b.value(i))
                    .collect::<Vec<bool>>(),
            )
        },
        None => BooleanArray::from(vec![true; n]),
    };
    if mask.true_count() == 0 {
        return Ok(None);
    }

    // Keep only matched rows, then apply the assignments to them.
    let matched_phys: Vec<ArrayRef> = phys_cols
        .iter()
        .enumerate()
        .map(|(i, column)| {
            let filtered = arrow::compute::filter(column.as_ref(), &mask)
                .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?;
            crate::column_rename::coerce_column(&filtered, physical_schema.field(i).data_type())
        })
        .collect::<DataFusionResult<_>>()?;
    let matched_batch = RecordBatch::try_new(Arc::clone(physical_schema), matched_phys.clone())?;
    let matched_rows = matched_batch.num_rows();

    let mut out_cols = matched_phys;
    for (col_idx, expr) in assignments {
        let val = expr.evaluate(&matched_batch)?.into_array(matched_rows)?;
        out_cols[*col_idx] =
            crate::column_rename::coerce_column(&val, physical_schema.field(*col_idx).data_type())?;
    }

    // Original rowids: embedded column when present, else synthesized.
    let matched_pos = arrow::compute::filter(row_pos, &mask)
        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?;
    let matched_pos = matched_pos
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("filtered Int64Array");
    let rowid_col: ArrayRef = if let Some(idx) = scan.embedded_batch_idx {
        let embedded = batch
            .column(idx)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| {
                DataFusionError::Internal("embedded rowid column is not Int64".to_string())
            })?;
        let embedded: ArrayRef = Arc::new(embedded.clone());
        arrow::compute::filter(embedded.as_ref(), &mask)
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?
    } else {
        let start = scan
            .row_id_start
            .expect("row_id_start checked in build_update_scan");
        Arc::new(Int64Array::from(
            matched_pos
                .values()
                .iter()
                .map(|p| start + p)
                .collect::<Vec<i64>>(),
        ))
    };
    out_cols.push(rowid_col);

    // Carried through under the SAME mask as the data columns: taking it from
    // the unfiltered batch would hand each surviving row a different row's
    // origin whenever a predicate selected a subset.
    let origin_snapshots = match scan.embedded_snapshot_batch_idx {
        Some(idx) => Some(
            arrow::compute::filter(batch.column(idx).as_ref(), &mask)
                .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?,
        ),
        None => None,
    };

    Ok(Some(RewrittenBatch {
        batch: RecordBatch::try_new(Arc::clone(out_schema), out_cols)?,
        positions: matched_pos.values().to_vec(),
        origin_snapshots,
    }))
}

/// A positional scan of one data file for a predicate
/// ([`DuckLakeTable::positional_match`]).
#[cfg_attr(not(feature = "write"), allow(dead_code))]
/// Gives `bytes` back to `reservation` when dropped.
#[cfg(feature = "write")]
struct Shrink<'a> {
    reservation: &'a datafusion::execution::memory_pool::MemoryReservation,
    bytes: usize,
}

#[cfg(feature = "write")]
impl Drop for Shrink<'_> {
    fn drop(&mut self) {
        self.reservation.shrink(self.bytes);
    }
}

/// A guard giving `bytes` back to `reservation` when dropped.
#[cfg(feature = "write")]
fn scopeguard_shrink(
    reservation: &datafusion::execution::memory_pool::MemoryReservation,
    bytes: usize,
) -> Shrink<'_> {
    Shrink {
        reservation,
        bytes,
    }
}

struct PositionalMatch {
    /// The scan's batches: the data columns, the embedded rowid when read,
    /// then the physical position.
    batches: datafusion::physical_plan::SendableRecordBatchStream,
    /// The predicate bound to the data columns of a batch.
    evaluated: Arc<dyn PhysicalExpr>,
    /// The catalog index of each data column.
    columns: Vec<usize>,
    /// The data columns of a batch, the leading ones.
    data_columns: Vec<usize>,
    /// The embedded rowid's column in a batch, when read.
    row_id_idx: Option<usize>,
    /// The physical position's column in a batch.
    pos_idx: usize,
}

/// The rows of one batch of a data file that match a predicate
/// ([`DuckLakeTable::match_rows_with_row_ids`]).
#[cfg(feature = "write")]
pub(crate) struct MatchedFileRows {
    /// The catalog index of each column of `data`.
    pub(crate) columns: Arc<[usize]>,
    /// The matched rows' columns the predicate reads, under catalog names.
    pub(crate) data: RecordBatch,
    /// The matched rows' physical positions in the file.
    pub(crate) positions: Int64Array,
    /// The matched rows' rowids.
    pub(crate) row_ids: Int64Array,
}

/// Per-source-file read plan + metadata for an `UPDATE`, produced by
/// [`DuckLakeTable::build_update_scan`] at plan time and consumed by
/// [`DuckLakeUpdateExec`] at execute time.
#[cfg(feature = "write")]
#[derive(Clone, Debug)]
pub(crate) struct UpdateSourceScan {
    /// Positional read plan yielding `[physical columns..., (embedded rowid),
    /// __ducklake_row_pos]` for the source file, already masking rows removed by
    /// its live delete file.
    pub(crate) scan: Arc<dyn ExecutionPlan>,
    /// Number of physical (data) columns at the front of each scanned batch.
    pub(crate) physical_len: usize,
    /// Column index of the embedded rowid in each scanned batch, or `None` when
    /// the file has no embedded rowid (rowids are synthesized from
    /// `row_id_start + position`).
    pub(crate) embedded_batch_idx: Option<usize>,
    /// Column index of the embedded per-row `_ducklake_internal_snapshot_id` in
    /// each scanned batch, or `None` when the scan did not project it. Set only
    /// by [`DuckLakeTable::build_update_scan_with_snapshot`], for a merge source
    /// whose per-row origins must survive into the merged output.
    pub(crate) embedded_snapshot_batch_idx: Option<usize>,
    /// Column index of the internal physical-position column in each batch.
    pub(crate) pos_index: usize,
    /// The source file's catalog `row_id_start` (used to synthesize rowids for a
    /// non-embedded file).
    pub(crate) row_id_start: Option<i64>,
    /// Positions already masked by the live Parquet delete file, each with the
    /// snapshot the file records for it (`None` where it records none),
    /// carried into the replacement Parquet delete file.
    pub(crate) existing_parquet_deletes: HashMap<i64, Option<i64>>,
    /// The source file's `record_count`.
    pub(crate) record_count: Option<i64>,
    /// Catalog id of the source data file (the positional delete's target).
    pub(crate) data_file_id: i64,
    /// Catalog id of the file's currently-live delete file (compare-and-swap
    /// guard when superseding it), or `None`.
    pub(crate) delete_file_id: Option<i64>,
    /// The source data file's catalog path (records the delete's provenance).
    pub(crate) source_path: String,
}

/// The deletes of one source file of a rewrite, read when a scan of the file
/// starts and dropped when its last scan ends.
#[cfg(feature = "write")]
#[derive(Debug)]
pub(crate) struct RewriteDeletes {
    /// The scan of the file's delete file, built without reading it, and the
    /// delete file's resolved path; `None` when its only deletes are inlined.
    delete_file: Option<(Arc<dyn ExecutionPlan>, String)>,
    /// Positions deleted by inlined deletions.
    inlined: HashSet<i64>,
    object_store_url: ObjectStoreUrl,
    /// The set the file's running scans share. A file can be split into byte
    /// ranges that partitions read at once; each holds the set while it runs.
    read: tokio::sync::Mutex<std::sync::Weak<DeletedPositions>>,
}

/// One source file's deleted positions, counted in the memory pool of the scan
/// that read them for as long as they are held.
#[cfg(feature = "write")]
#[derive(Debug)]
pub(crate) struct DeletedPositions {
    positions: HashSet<i64>,
    _reservation: datafusion::execution::memory_pool::MemoryReservation,
}

#[cfg(feature = "write")]
impl RewriteDeletes {
    /// The file's deleted positions: every one its delete file and its inlined
    /// deletions name, whatever snapshot made it, as the rewrite's output
    /// replaces both.
    pub(crate) async fn positions(
        &self,
        context: &Arc<datafusion::execution::TaskContext>,
    ) -> DataFusionResult<Arc<DeletedPositions>> {
        let mut read = self.read.lock().await;
        if let Some(positions) = read.upgrade() {
            return Ok(positions);
        }
        let reservation =
            datafusion::execution::memory_pool::MemoryConsumer::new("DuckLakeRewriteDeletes")
                .register(context.memory_pool());
        // A hash set holds 8 bytes and a control byte per bucket, and at least
        // 8 buckets for every 7 values.
        let bytes = |positions: &HashSet<i64>| positions.capacity() * 8 / 7 * 9;
        let mut positions = self.inlined.clone();
        reservation.resize(bytes(&positions));
        if let Some((scan, path)) = &self.delete_file {
            crate::lazy_delete_filter::for_each_delete_batch(
                scan,
                context,
                &self.object_store_url,
                path,
                |_, entries| {
                    positions.extend(entries.into_iter().map(|(position, _)| position));
                    reservation.resize(bytes(&positions));
                    Ok(())
                },
            )
            .await?;
        }
        let positions = Arc::new(DeletedPositions {
            positions,
            _reservation: reservation,
        });
        *read = Arc::downgrade(&positions);
        Ok(positions)
    }
}

#[cfg(feature = "write")]
impl DeletedPositions {
    /// The rows of `batch` that are not deleted, by the physical positions in
    /// its column `pos_index`.
    pub(crate) fn live_rows(
        &self,
        batch: RecordBatch,
        pos_index: usize,
    ) -> DataFusionResult<RecordBatch> {
        let row_positions = batch
            .column(pos_index)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| {
                DataFusionError::Internal("physical-position column is not Int64".to_string())
            })?;
        let live: BooleanArray = row_positions
            .values()
            .iter()
            .map(|position| Some(!self.positions.contains(position)))
            .collect();
        if live.true_count() == batch.num_rows() {
            return Ok(batch);
        }
        Ok(arrow::compute::filter_record_batch(&batch, &live)?)
    }
}

/// The rewrite produced for one source data file by
/// [`DuckLakeTable::apply_update_to_batches`].
#[cfg(feature = "write")]
pub(crate) struct FileUpdateOutput {
    /// Rewritten row versions, `[physical columns..., rowid]`, carrying each
    /// row's original rowid. Empty when no rows matched.
    pub(crate) updated_batches: Vec<RecordBatch>,
    /// Number of rows this update rewrote in the source file.
    pub(crate) matched_count: usize,
    /// Physical positions of the rewritten rows (sorted).
    pub(crate) matched_positions: Vec<i64>,
    /// Physical positions to mask on the source file afterwards: the rows this
    /// update supersedes unioned with any already-deleted rows (sorted).
    pub(crate) cumulative_positions: Vec<i64>,
}

#[async_trait]
impl TableProvider for DuckLakeTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        self.column_defaults.get(column)
    }

    fn statistics(&self) -> Option<Statistics> {
        let mut statistics = self.table_statistics.clone();
        if self.row_lineage {
            statistics
                .column_statistics
                .push(ColumnStatistics::new_unknown());
        }
        Some(statistics)
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DataFusionResult<Vec<TableProviderFilterPushDown>> {
        // Inexact here is ALSO what keeps a filtered `count(*)` correct: it is the
        // retained `FilterExec` that stops `AggregateStatistics` folding the scan's
        // published (post-prune, pre-filter) row count into the answer. That rule
        // runs before `FilterPushdown`, so nothing downstream would catch it.
        // Before declaring any filter class Exact, read `roll_up_scan_statistics`.
        //
        // Mark all filters as Inexact because we apply delete filters after the scan.
        // DataFusion will reapply these filters after the delete filter to ensure
        // correctness, but Parquet can still use them for:
        // - Row group pruning via statistics
        // - Page-level filtering with late materialization
        // - Bloom filter lookups (if available)
        Ok(filters
            .iter()
            .map(|_| TableProviderFilterPushDown::Inexact)
            .collect())
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        // Filters drive plan-time file pruning below: iterative conjunct pruning drops
        // files whose catalog statistics prove they cannot match. They are also
        // pushed down to the parquet scanner by DataFusion's optimizer for row
        // group / page-level filtering. We declare them Inexact in
        // `supports_filters_pushdown`, so DataFusion reapplies them after our
        // scan — pruning here only ever removes provably non-matching files.
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let inlined_filter = translate_inlined_filters(filters);

        // Row-lineage detour: when the synthetic `rowid` column is projected,
        // every file needs its own scan because each has a distinct
        // `row_id_start`. `projection == None` with row lineage on means "all
        // columns including rowid", which also routes through this path.
        let rowid_idx = self.rowid_index();
        let rowid_in_proj = match (rowid_idx, projection) {
            (Some(r), Some(p)) => p.contains(&r),
            (Some(_), None) => true,
            (None, _) => false,
        };

        // One physical form of the filters feeds both pruning paths; see
        // `physical_conjuncts`, which leaves out any conjunct it cannot convert.
        // A failure to build the schema they convert against means "prune
        // nothing", never an error — the filters are re-applied above this scan
        // regardless (`supports_filters_pushdown` declares them Inexact).
        let conjuncts = match self.physical_conjuncts(state, filters) {
            Ok(conjuncts) => conjuncts,
            Err(error) => {
                tracing::debug!(%error, "skipping plan-time file pruning");
                Vec::new()
            },
        };
        // Catalog-side pre-filter: the provider may leave files unlisted whose
        // statistics prove they cannot match, which is what stops planning cost
        // scaling with the table. Purely additive — `prune_table_files_iteratively`
        // still runs on every file that comes back, and a predicate that will
        // not lower simply yields no filter.
        let stats_filter = datafusion::physical_expr::conjunction_opt(conjuncts.iter().cloned())
            .and_then(|predicate| {
                stats_filter::lower_predicate(&predicate, &self.physical_schema, &self.columns)
            })
            .map(|filter| filter.with_partition_prefilters(self.partition_spec.as_ref()));
        // The same cap the reader applies to row-group pruning
        // (`session_parquet_source`), so an `IN` list that prunes row groups
        // prunes files too instead of the two layers disagreeing.
        let max_in_list_size = state.config_options().execution.parquet.max_in_list_size;
        let pruning = match self.pruning_predicates(conjuncts, Some(max_in_list_size)) {
            Ok(pruning) => pruning,
            Err(error) => {
                tracing::debug!(%error, "skipping plan-time file pruning");
                Vec::new()
            },
        };
        let nested_pruning = NestedStatsPruning::new(self, state, filters, max_in_list_size);
        // The inlined deletions, the inlined rows and every page of the
        // listing, read in one consistent read of the catalog and pruned page
        // by page (`Self::scan_catalog_reads`). Building the scans below reads
        // Parquet footers and delete files, so it waits until that read ends.
        let ScanCatalogReads {
            inlined_deletes,
            inlined,
            pages,
        } = self.read_consistently(|table| {
            table.scan_catalog_reads(
                rowid_in_proj,
                inlined_filter.as_ref(),
                stats_filter.as_ref(),
                &pruning,
                nested_pruning.as_ref(),
            )
        })?;
        let mut execs: Vec<Arc<dyn ExecutionPlan>> = Vec::new();
        for ScanPage {
            files,
            file_statistics,
            summary_statistics,
        } in &pages
        {
            let table_files: Vec<&DuckLakeTableFile> = files.iter().collect();

            if rowid_in_proj {
                let rowid_idx = rowid_idx.unwrap();
                let user_proj: Vec<usize> = projection
                    .map(<[usize]>::to_vec)
                    .unwrap_or_else(|| (0..self.schema.fields().len()).collect());
                let (needs_filter, rest): (Vec<_>, Vec<_>) = table_files
                    .into_iter()
                    .partition(|table_file| self.needs_snapshot_filter(table_file));
                if !rest.is_empty() {
                    execs.push(self.build_exec_for_files_with_rowid(
                        state,
                        &rest,
                        &inlined_deletes,
                        file_statistics,
                        &user_proj,
                        rowid_idx,
                        limit,
                    )?);
                }
                let (needs_filter, partial_deletes) = self
                    .absorb_partial_delete_files(state, needs_filter, &inlined_deletes)
                    .await?;
                let (mapped, field_id): (Vec<_>, Vec<_>) = needs_filter
                    .iter()
                    .partition(|table_file| table_file.file.mapping_id.is_some());
                if !field_id.is_empty() {
                    execs.push(self.build_exec_for_partial_files(
                        state,
                        &field_id,
                        &partial_deletes,
                        file_statistics,
                        &user_proj,
                        Some(rowid_idx),
                    )?);
                }
                for table_file in mapped {
                    let output_schema = self.output_schema_for_projection(&user_proj, rowid_idx);
                    execs.push(
                        self.build_exec_for_partial_file(
                            state,
                            table_file,
                            partial_deletes.get(&table_file.data_file_id),
                            output_schema,
                        )
                        .await?,
                    );
                }
                continue;
            }

            let (needs_filter, rest): (Vec<_>, Vec<_>) = table_files
                .into_iter()
                .partition(|table_file| self.needs_snapshot_filter(table_file));
            let (files_with_deletes, files_without_deletes): (Vec<_>, Vec<_>) =
                rest.into_iter().partition(|table_file| {
                    table_file.delete_file.is_some()
                        || inlined_deletes.contains_key(&table_file.data_file_id)
                });

            if !files_without_deletes.is_empty() {
                execs.push(self.build_exec_for_files_without_deletes(
                    state,
                    &files_without_deletes,
                    file_statistics,
                    summary_statistics,
                    projection,
                    limit,
                )?);
            }
            if !files_with_deletes.is_empty() {
                execs.push(self.build_exec_for_files_with_deletes(
                    state,
                    &files_with_deletes,
                    &inlined_deletes,
                    file_statistics,
                    projection,
                )?);
            }
            let (needs_filter, partial_deletes) = self
                .absorb_partial_delete_files(state, needs_filter, &inlined_deletes)
                .await?;
            let (mapped, field_id): (Vec<_>, Vec<_>) = needs_filter
                .iter()
                .partition(|table_file| table_file.file.mapping_id.is_some());
            if !field_id.is_empty() {
                let user_proj: Vec<usize> = projection
                    .map(<[usize]>::to_vec)
                    .unwrap_or_else(|| (0..self.physical_schema.fields().len()).collect());
                execs.push(self.build_exec_for_partial_files(
                    state,
                    &field_id,
                    &partial_deletes,
                    file_statistics,
                    &user_proj,
                    None,
                )?);
            }
            for table_file in mapped {
                let output_schema = match projection {
                    Some(indices) => Arc::new(self.schema.project(indices)?),
                    None => self.schema.clone(),
                };
                execs.push(
                    self.build_exec_for_partial_file(
                        state,
                        table_file,
                        partial_deletes.get(&table_file.data_file_id),
                        output_schema,
                    )
                    .await?,
                );
            }
        }

        if rowid_in_proj {
            let rowid_idx = rowid_idx.unwrap();
            let user_proj: Vec<usize> = projection
                .map(<[usize]>::to_vec)
                .unwrap_or_else(|| (0..self.schema.fields().len()).collect());
            // Inlined rows carry their stable row ids as data, so they join the
            // row-lineage plan as one more branch with `rowid` filled in.
            if let Some(exec) =
                self.inlined_rowid_exec(inlined.with_row_ids(), &user_proj, rowid_idx)?
            {
                execs.push(exec);
            }
            if execs.is_empty() {
                use datafusion::physical_plan::empty::EmptyExec;
                let schema = self.output_schema_for_projection(&user_proj, rowid_idx);
                return Ok(Arc::new(EmptyExec::new(schema)));
            }
            return combine_execution_plans(execs);
        }

        // Inlined data: rows DuckDB's data-inlining optimization stored directly
        // in the catalog (not in Parquet). Union them in so SELECT / COUNT(*)
        // include them. Providers without inlined data — or that don't implement
        // the read — return empty, so this is a no-op for ordinary catalogs.
        let inlined = inlined.plain();
        if inlined.batches.iter().any(|b| b.num_rows() > 0) {
            let exec = MemorySourceConfig::try_new_exec(
                &[inlined.batches],
                self.physical_schema.clone(),
                projection.map(<[usize]>::to_vec),
            )?;
            execs.push(exec);
        }

        // Handle empty tables (no data files)
        if execs.is_empty() {
            use datafusion::physical_plan::empty::EmptyExec;
            let projected_schema = match projection {
                Some(indices) => Arc::new(self.schema.project(indices)?),
                None => self.schema.clone(),
            };
            return Ok(Arc::new(EmptyExec::new(projected_schema)));
        }

        // Combine execution plans
        combine_execution_plans(execs)
    }

    #[cfg(feature = "write")]
    async fn insert_into(
        &self,
        state: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        insert_op: InsertOp,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let writer = self.writer.as_ref().ok_or_else(|| {
            DataFusionError::Plan(
                "Table is read-only. Use DuckLakeCatalog::with_writer() to enable writes."
                    .to_string(),
            )
        })?;

        let schema_name = self.schema_name.as_ref().ok_or_else(|| {
            DataFusionError::Internal("Schema name not set for writable table".to_string())
        })?;
        self.write_options
            .validate()
            .map_err(|e| DataFusionError::External(Box::new(e)))?;

        let write_mode = match insert_op {
            InsertOp::Append => WriteMode::Append,
            InsertOp::Overwrite | InsertOp::Replace => WriteMode::Replace,
        };

        // Resolve the partition spec at the CURRENT catalog head, NOT the snapshot
        // this table provider was pinned to when it was opened. A write always
        // commits at the head, so it must honor the spec live there; using the
        // pinned `self.partition_spec` would ignore a spec set/reset applied after
        // this provider was created (e.g. `execute_ducklake_sql(SET PARTITIONED BY)`
        // then `INSERT` in the same session) and could stamp a retired partition_id.
        // (`self.partition_spec`, pinned, is still used for read pruning, which is
        // snapshot-bound.)
        //
        // A transform we cannot PRODUCE (bucket/unknown) makes a partitioned INSERT
        // unsupported — reject rather than silently writing unpartitioned files that
        // would violate the spec.
        let head_snapshot = self
            .provider
            .get_current_snapshot()
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        let live_spec = self
            .provider
            .get_partition_spec(self.table_id, head_snapshot)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        let partition = match live_spec.as_ref() {
            None => None,
            Some(spec) => {
                let column_ids: Vec<i64> = self.columns.iter().map(|c| c.column_id).collect();
                Some(
                    crate::partition::PartitionWriteSpec::resolve(
                        spec,
                        &column_ids,
                        self.physical_schema.as_ref(),
                    )
                    .map_err(|e| DataFusionError::External(Box::new(e)))?,
                )
            },
        };

        // Plan the sort as official's `PlanInsert` does, under the live sort
        // spec (also at the head, for the same reason as the partition spec)
        // and the stored `sort_on_insert`, read once here and handed to the
        // writer, so the plan and the writer cannot each assume the other
        // sorts. With the option on, the plan sorts every row, as official's
        // sort below its inlining operator does, when every key is a bare
        // column; an expression key (which DataFusion may fail to evaluate,
        // leaving the rows in their order rather than failing the insert) is
        // left to the writer. With it off, the writer sorts the rows it writes
        // to Parquet while inlining is enabled. Official validates the keys'
        // columns whenever it plans a sort, however many rows the statement
        // holds, so a missing sort column fails here, before execution.
        let mut planned_sort_on_insert = None;
        let ordering = match self
            .provider
            .get_sort_spec(self.table_id, head_snapshot)
            .map_err(|e| DataFusionError::External(Box::new(e)))?
        {
            Some(spec) => {
                let stored = writer
                    .table_setting(schema_name, &self.table_name, "sort_on_insert")
                    .map_err(|e| DataFusionError::External(Box::new(e)))?;
                let fallback = self.write_options.sort_on_insert.unwrap_or(true);
                let sort_on_insert = crate::table_writer::resolve_sort_on_insert(stored, fallback);
                planned_sort_on_insert = Some(sort_on_insert);
                let inlining_enabled = !sort_on_insert && {
                    let object_store = state
                        .runtime_env()
                        .object_store(self.object_store_url.as_ref())?;
                    crate::table_writer::DuckLakeTableWriter::new(Arc::clone(writer), object_store)
                        .and_then(|table_writer| {
                            table_writer
                                .with_options(&self.write_options)
                                .inlining_enabled(
                                    schema_name,
                                    &self.table_name,
                                    self.physical_schema.as_ref(),
                                )
                        })
                        .map_err(|e| DataFusionError::External(Box::new(e)))?
                };
                if sort_on_insert || inlining_enabled {
                    crate::sort::validate_sort_columns(&spec, &input.schema())
                        .map_err(|e| DataFusionError::External(Box::new(e)))?;
                }
                let bare_columns = spec
                    .fields
                    .iter()
                    .filter(|field| field.is_duckdb_dialect())
                    .all(|field| field.column_candidate().is_some());
                if sort_on_insert && bare_columns {
                    sort_ordering_for(&input.schema(), Some(&spec))?
                } else {
                    None
                }
            },
            None => None,
        };
        // Wrap the input in a SortExec now AND declare the same requirement on
        // DuckLakeInsertExec, so DataFusion's EnforceSorting keeps the ordering
        // (a plain SortExec with no downstream ordering requirement would be
        // optimized away, silently dropping the sort).
        let input = match ordering.clone() {
            Some(ordering) => Arc::new(datafusion::physical_plan::sorts::sort::SortExec::new(
                ordering, input,
            )) as Arc<dyn ExecutionPlan>,
            None => input,
        };

        Ok(Arc::new(
            DuckLakeInsertExec::new(
                input,
                Arc::clone(writer),
                schema_name.clone(),
                self.table_name.clone(),
                self.schema(),
                write_mode,
                self.object_store_url.clone(),
                partition,
                self.write_options.clone(),
                ordering,
            )
            .with_planned_snapshot(self.snapshot_id)
            .with_planned_sort_on_insert(planned_sort_on_insert),
        ))
    }

    /// Plan an `UPDATE t SET col = expr [, ...] [WHERE ...]`.
    ///
    /// `assignments` are `(column_name, new_value_expr)` for each SET (identity
    /// `c = c` assignments are already dropped by the planner). `filters` are the
    /// unqualified, AND-conjunctive WHERE predicates; an empty `filters` updates
    /// every live row. The returned [`DuckLakeUpdateExec`] performs the update at
    /// execute time and yields a single `count: UInt64` row — planning here is
    /// side-effect-free (no scans, no writes), so `EXPLAIN` never mutates data.
    #[cfg(feature = "write")]
    async fn update(
        &self,
        state: &dyn Session,
        assignments: Vec<(String, Expr)>,
        filters: Vec<Expr>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let writer = self.writer.as_ref().ok_or_else(|| {
            DataFusionError::Plan(
                "Table is read-only. Use DuckLakeCatalog::with_writer() to enable writes."
                    .to_string(),
            )
        })?;
        let schema_name = self.schema_name.as_ref().ok_or_else(|| {
            DataFusionError::Internal("Schema name not set for writable table".to_string())
        })?;
        self.write_options
            .validate()
            .map_err(|e| DataFusionError::External(Box::new(e)))?;

        // DuckDB / MySQL metadata writers do not implement the atomic
        // append-with-deletes commit UPDATE needs. Reject up front rather than
        // rewriting files and only failing at commit.
        if !writer.supports_update() {
            return Err(DataFusionError::NotImplemented(
                "UPDATE not supported on this metadata backend".to_string(),
            ));
        }

        // A writer that cannot commit inlined row mutations updates Parquet rows
        // only, so visible inlined rows would be silently skipped: refuse them.
        if !writer.supports_inlined_row_mutations() {
            let inlined = self.provider.get_inlined_data(
                self.table_id,
                self.provider.get_current_snapshot()?,
                &self.columns,
            )?;
            if inlined.iter().any(|batch| batch.num_rows() > 0) {
                return Err(crate::DuckLakeError::Unsupported(format!(
                    "UPDATE on a table with inlined rows is not supported by this metadata \
                     writer; {INLINED_DATA_REMEDIATION}"
                ))
                .into());
            }
        }

        // Assignment / filter expressions reference the table's DATA columns
        // (unqualified), never the synthetic `rowid`. Plan them against the
        // physical schema so column indices line up with the scanned batches.
        let df_schema = DFSchema::try_from(self.physical_schema.as_ref().clone())
            .map_err(|e| DataFusionError::External(Box::new(e)))?;

        let mut phys_assignments: Vec<(usize, Arc<dyn PhysicalExpr>)> =
            Vec::with_capacity(assignments.len());
        for (col_name, expr) in assignments {
            let idx = self.physical_schema.index_of(&col_name).map_err(|_| {
                DataFusionError::Plan(format!(
                    "UPDATE assignment targets unknown column '{col_name}'"
                ))
            })?;
            let pexpr = state.create_physical_expr(expr, &df_schema)?;
            phys_assignments.push((idx, pexpr));
        }

        // AND the WHERE predicates into one physical expression; empty => update
        // all rows (represented as `None`).
        let mut predicate: Option<Arc<dyn PhysicalExpr>> = None;
        for f in filters {
            let pe = state.create_physical_expr(f, &df_schema)?;
            predicate = Some(match predicate {
                None => pe,
                Some(prev) => Arc::new(BinaryExpr::new(prev, Operator::And, pe)),
            });
        }

        // Build the per-file positional read plans now (plan time). This reads
        // parquet footers + live delete positions — the same plan-time reads
        // `scan()` does — but no data scan and no mutation happen here; the exec
        // collects each scan and performs the rewrite + atomic commit at execute
        // time.
        // The inlined deletions, the inlined rows and the files, read in one
        // consistent read of the catalog (`Self::read_consistently`); the rows
        // before the files, as `inlined_rows_then_files` reads them for a
        // provider that cannot begin one.
        let (inlined_deletes, (inlined, table_files)) = self.read_consistently(|table| {
            let inlined_deletes = table.inlined_deletes_by_file()?;
            let rows_and_files = if writer.supports_inlined_row_mutations() {
                table.inlined_rows_then_files(|| table.files(), |file| file.data_file_id)
            } else {
                table.files().map(|files| (Vec::new(), files))
            }
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
            Ok::<_, DataFusionError>((inlined_deletes, rows_and_files))
        })?;
        let mut scans = Vec::with_capacity(table_files.len());
        for tf in &table_files {
            scans.push(
                self.build_update_scan_filtered(
                    state,
                    tf,
                    inlined_deletes.get(&tf.data_file_id),
                    predicate.as_ref(),
                )
                .await?,
            );
        }

        Ok(Arc::new(DuckLakeUpdateExec::new(
            Arc::new(self.read_only_clone()),
            Arc::clone(writer),
            schema_name.clone(),
            self.table_name.clone(),
            self.snapshot_id,
            scans,
            inlined,
            phys_assignments,
            predicate,
            self.object_store_url.clone(),
        )))
    }

    /// Plan a `DELETE FROM <table> [WHERE ...]`.
    ///
    /// `filters` are the already-analyzed, unqualified, AND-conjunctive
    /// predicates over this table's own columns (DataFusion strips qualifiers and
    /// dedups them). An empty `filters` means no `WHERE` => delete ALL rows.
    ///
    /// Returns a [`DuckLakeDeleteExec`] that performs the delete when executed
    /// (positional-delete files + one atomic metadata commit, or a metadata-only
    /// truncate for delete-all) and yields a single `count: UInt64` row. All
    /// mutation happens at execute time, so planning (e.g. `EXPLAIN`) is
    /// side-effect free.
    ///
    /// A writable catalog reads the latest snapshot for each statement, so later
    /// statements in the session see this delete. See the
    /// [`delete_exec`](crate::delete_exec) module docs ("Session lifecycle").
    #[cfg(feature = "write")]
    async fn delete_from(
        &self,
        state: &dyn Session,
        filters: Vec<Expr>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        use datafusion::logical_expr::utils::conjunction;

        let writer = self.writer.as_ref().ok_or_else(|| {
            DataFusionError::Plan(
                "Table is read-only. Use DuckLakeCatalog::with_writer() to enable writes."
                    .to_string(),
            )
        })?;
        let schema_name = self.schema_name.as_ref().ok_or_else(|| {
            DataFusionError::Internal("Schema name not set for writable table".to_string())
        })?;

        self.write_options
            .validate()
            .map_err(|e| DataFusionError::External(Box::new(e)))?;

        // Build the physical predicate. Empty `filters` (no WHERE) => delete ALL,
        // signalled by `None` and handled as a metadata-only truncate. We resolve
        // column references against the PHYSICAL schema (no synthetic `rowid`):
        // `resolve_positions` evaluates the predicate index-based against the
        // physically-read columns in logical order, so the physical expression's
        // column indices must line up with `physical_schema`. A predicate that
        // references a column absent from `physical_schema` (e.g. the synthetic
        // `rowid`) fails here rather than mis-deleting.
        let predicate = match conjunction(filters) {
            None => None,
            Some(expr) => {
                let df_schema =
                    datafusion::common::DFSchema::try_from(self.physical_schema.as_ref().clone())?;
                Some(state.create_physical_expr(expr, &df_schema)?)
            },
        };

        // The delete work (positional reads, delete-file writes, atomic commit)
        // MUST run at execute time — planning a DELETE (e.g. `EXPLAIN`) must not
        // mutate. `DuckLakeDeleteExec` captures the concrete `SessionState` to
        // drive the positional reads at execute time (a bare `TaskContext` cannot
        // build physical exprs / sub-plans), plus a clone of this table for its
        // reader methods.
        let session_state = state
            .as_any()
            .downcast_ref::<datafusion::execution::SessionState>()
            .ok_or_else(|| {
                DataFusionError::NotImplemented(
                    "DELETE on a DuckLake table requires a DataFusion SessionState session"
                        .to_string(),
                )
            })?
            .clone();

        Ok(Arc::new(DuckLakeDeleteExec::new(
            Arc::new(self.clone()),
            session_state,
            predicate,
            Arc::clone(writer),
            schema_name.clone(),
            self.table_name.clone(),
            self.table_id,
            self.snapshot_id,
            self.object_store_url.clone(),
        )))
    }
}

/// Whether `schema` has a top-level struct or map column: the only columns a
/// predicate can reach in a form the reader's row filter may decline per file
/// (see [`crate::field_id_adapter::reader_keeps_predicate`]).
fn has_struct_or_map_column(schema: &Schema) -> bool {
    schema
        .fields()
        .iter()
        .any(|field| matches!(field.data_type(), DataType::Struct(_) | DataType::Map(_, _)))
}

/// Per partition of `scan`, the catalog ids of the data files it reads, in the
/// order it reads them: the first partition value of each file. Empty for a
/// plan that is not a file scan.
fn scan_read_order(scan: &Arc<dyn ExecutionPlan>) -> Vec<Vec<i64>> {
    let Some(config) = scan.downcast_ref::<DataSourceExec>().and_then(|exec| {
        exec.data_source()
            .downcast_ref::<datafusion::datasource::physical_plan::FileScanConfig>()
    }) else {
        return Vec::new();
    };
    config
        .file_groups
        .iter()
        .map(|group| {
            group
                .iter()
                .filter_map(|file| match file.partition_values.first() {
                    Some(ScalarValue::Int64(Some(id))) => Some(*id),
                    _ => None,
                })
                .collect()
        })
        .collect()
}

/// `base`, or `base` suffixed until no field of `schema` is named it.
fn unused_column_name(schema: &Schema, base: &str) -> String {
    let mut name = base.to_string();
    let mut suffix = 0;
    while schema.field_with_name(&name).is_ok() {
        suffix += 1;
        name = format!("{base}_{suffix}");
    }
    name
}

/// Combines multiple execution plans into a single plan
fn combine_execution_plans(
    execs: Vec<Arc<dyn ExecutionPlan>>,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    if execs.len() == 1 {
        Ok(execs.into_iter().next().unwrap())
    } else {
        use datafusion::physical_plan::union::UnionExec;
        UnionExec::try_new(execs)
    }
}

/// Check if a DataFusion error is caused by an object store NotFound error.
pub(crate) fn is_object_store_not_found(err: &DataFusionError) -> bool {
    if let DataFusionError::ObjectStore(os_err) = err {
        return matches!(&**os_err, object_store::Error::NotFound { .. });
    }
    let mut source = std::error::Error::source(err);
    while let Some(e) = source {
        if let Some(os_err) = e.downcast_ref::<object_store::Error>() {
            return matches!(os_err, object_store::Error::NotFound { .. });
        }
        source = e.source();
    }
    false
}

/// The `LexOrdering` for a table's live sort spec against `schema`, or `None` when
/// the table has no sort order or no key of the `duckdb` dialect
/// ([`crate::sort::sort_exprs`]). A missing sort column fails the write before
/// data is committed.
#[cfg(feature = "write")]
fn sort_ordering_for(
    schema: &arrow::datatypes::Schema,
    sort_spec: Option<&crate::sort::SortSpec>,
) -> datafusion::common::Result<Option<datafusion::physical_expr::LexOrdering>> {
    let Some(sort_spec) = sort_spec else {
        return Ok(None);
    };
    let keys = crate::sort::sort_exprs(sort_spec, schema)
        .map_err(|e| DataFusionError::External(Box::new(e)))?;
    Ok(datafusion::physical_expr::LexOrdering::new(keys))
}

/// Re-state a page's per-file statistics for a caller that reads a data file
/// **without applying its delete file**.
///
/// [`build_datafusion_statistics`] marks a delete-bearing file's bounds
/// [`Precision::Inexact`], and [`FilePruningStatistics`] prunes only on `Exact`
/// ones, so once a mutation writes a delete file, every later call would open
/// that file whatever its key range (compaction skips such files, so nothing
/// restores them). [`DuckLakeTable::resolve_positions`] scans physical rows and
/// ignores delete files, so the recorded bounds and the footer's `null_count`
/// still cover every row it sees. `Exact` is DataFusion's word for "usable";
/// the spec promises only a bound, and a bound over all rows bounds any subset.
///
/// This also promotes the widened envelopes from
/// [`DuckLakeTable::apply_partition_bounds`]. That is safe only because the
/// returned map stays inside [`DuckLakeTable::files_matching`]. It must never
/// reach scan or aggregate statistics, where an envelope could answer a MIN/MAX
/// query wrongly.
///
/// The live row count is left out. [`file_row_count`] subtracts
/// `delete_count`, and promoting it next to a physical `null_count` is unsound:
/// a file with one NULL row and one matching row, the NULL deleted, would show
/// `null_count == row_count` and be dropped as all-null.
fn restate_in_physical_row_space(
    statistics: &mut HashMap<i64, Arc<Statistics>>,
    files: &[DuckLakeTableFile],
) {
    fn physical<T: Clone + std::fmt::Debug + Eq + PartialOrd>(
        value: &Precision<T>,
    ) -> Precision<T> {
        match value {
            Precision::Inexact(value) => Precision::Exact(value.clone()),
            other => other.clone(),
        }
    }

    for file in files.iter().filter(|f| f.delete_file.is_some()) {
        let Some(current) = statistics.get(&file.data_file_id) else {
            continue;
        };
        let mut restated = current.as_ref().clone();
        // Not physical: this is live rows, deletes already subtracted.
        restated.num_rows = Precision::Absent;
        for column in &mut restated.column_statistics {
            column.min_value = physical(&column.min_value);
            column.max_value = physical(&column.max_value);
            column.null_count = physical(&column.null_count);
        }
        statistics.insert(file.data_file_id, Arc::new(restated));
    }
}

/// The ids of the data files of `files` (each with its catalog id) whose
/// catalog column statistics prove they hold no row matching every one of
/// `predicates`, built against `schema` (the catalog columns `columns`).
///
/// A change feed reads a data file's rows whatever was deleted from it since,
/// so each file's recorded bounds describe exactly the rows the feed reads
/// from it (a superset, for a merged partial file it reads a window of): the
/// statistics are built as for a file without deletes, by the table scan's own
/// [`build_datafusion_statistics`], and pruned on by its
/// [`FilePruningStatistics`]. The row count is left unknown rather than taken
/// from a column's `value_count`, so null-count pruning never rests on it. Any
/// pruning error prunes nothing.
pub(crate) fn feed_files_pruned_by_statistics(
    schema: &SchemaRef,
    columns: &[DuckLakeTableColumn],
    files: &[(i64, &crate::metadata_provider::DataFileChange)],
    statistics: Vec<DuckLakeFileColumnStatistics>,
    predicates: &[PruningPredicate],
) -> Vec<i64> {
    if files.is_empty() || predicates.is_empty() {
        return Vec::new();
    }
    let table_files: Vec<DuckLakeTableFile> = files
        .iter()
        .map(|(data_file_id, file)| {
            let mut table_file = DuckLakeTableFile::new(DuckLakeFileData::new(
                file.path.clone(),
                file.path_is_relative,
                file.file_size_bytes,
            ));
            table_file.data_file_id = *data_file_id;
            table_file
        })
        .collect();
    let (_, mut by_file) = build_datafusion_statistics(
        schema.as_ref(),
        columns,
        &table_files,
        DuckLakeStatistics {
            files: statistics,
            ..Default::default()
        },
        false,
        false,
    );
    let per_file: Vec<Arc<Statistics>> = table_files
        .iter()
        .map(|file| {
            let mut statistics = by_file
                .remove(&file.data_file_id)
                .unwrap_or_else(|| Arc::new(Statistics::new_unknown(schema)));
            Arc::make_mut(&mut statistics).num_rows = Precision::Absent;
            statistics
        })
        .collect();
    let pruning = FilePruningStatistics::new(per_file, Arc::clone(schema));
    let mut keep = vec![true; table_files.len()];
    for predicate in predicates {
        match predicate.prune(&pruning) {
            Ok(mask) => {
                for (keep, matches) in keep.iter_mut().zip(mask) {
                    *keep &= matches;
                }
            },
            Err(error) => {
                tracing::debug!(%error, "skipping change-feed file pruning");
                return Vec::new();
            },
        }
    }
    table_files
        .iter()
        .zip(keep)
        .filter_map(|(file, keep)| (!keep).then_some(file.data_file_id))
        .collect()
}

struct NestedStatsPruning {
    schema: SchemaRef,
    columns: Vec<DuckLakeTableColumn>,
    predicates: Vec<PruningPredicate>,
}

impl NestedStatsPruning {
    fn new(
        table: &DuckLakeTable,
        state: &dyn Session,
        filters: &[Expr],
        max_in_list_size: usize,
    ) -> Option<Self> {
        use datafusion::common::tree_node::{Transformed, TreeNode};

        let has_field_filter = filters.iter().any(|filter| {
            filter
                .exists(|expr| {
                    Ok(matches!(expr, Expr::ScalarFunction(function) if function.name() == "get_field"))
                })
                .unwrap_or(false)
        });
        if !has_field_filter {
            return None;
        }
        let fields_by_id: HashMap<_, _> = table
            .fields
            .iter()
            .map(|field| (field.column_id, field))
            .collect();
        let mut names = HashMap::new();
        let mut columns = Vec::new();
        let mut fields = Vec::new();
        'leaf: for field in &table.fields {
            if field.parent_column.is_none() {
                continue;
            }
            let Ok(data_type) = ducklake_to_arrow_type(&field.column_type) else {
                continue;
            };
            if data_type.is_nested() {
                continue;
            }
            let mut path = vec![field.column_name.clone()];
            let mut parent = field.parent_column;
            while let Some(parent_id) = parent {
                let parent_field = fields_by_id.get(&parent_id)?;
                if !parent_field.column_type.eq_ignore_ascii_case("struct") {
                    continue 'leaf;
                }
                path.push(parent_field.column_name.clone());
                parent = parent_field.parent_column;
            }
            path.reverse();
            let name = format!("_ducklake_stat_{}", field.column_id);
            if table.physical_schema.field_with_name(&name).is_ok() {
                continue;
            }
            names.insert(path, name.clone());
            columns.push(field.column());
            fields.push(Field::new(name, data_type, true));
        }
        if names.is_empty() {
            return None;
        }
        let schema = Arc::new(Schema::new(fields));
        let df_schema = DFSchema::try_from(schema.as_ref().clone()).ok()?;
        let predicates: Vec<_> = filters
            .iter()
            .flat_map(datafusion::logical_expr::utils::split_conjunction)
            .filter_map(|expr| {
                let rewritten = expr
                    .clone()
                    .transform_down(|expr| {
                        let name = match &expr {
                            Expr::ScalarFunction(function) if function.name() == "get_field" => {
                                struct_field_path(&expr).and_then(|path| names.get(&path))
                            },
                            _ => None,
                        };
                        Ok(match name {
                            Some(name) => {
                                Transformed::yes(Expr::Column(Column::new_unqualified(name)))
                            },
                            None => Transformed::no(expr),
                        })
                    })
                    .ok()?;
                if !rewritten.transformed {
                    return None;
                }
                let physical = state
                    .create_physical_expr(rewritten.data, &df_schema)
                    .ok()?;
                PruningPredicateBuilder::new()
                    .with_file_schema(Arc::clone(&schema))
                    .with_max_in_list_size(max_in_list_size)
                    .try_build(physical)
                    .ok()
            })
            .collect();
        (!predicates.is_empty()).then_some(Self {
            schema,
            columns,
            predicates,
        })
    }

    fn retain_matching(&self, metadata: Vec<DuckLakeFileMetadata>) -> Vec<DuckLakeFileMetadata> {
        let file_stats = metadata.iter().map(|entry| {
            let mut raw = HashMap::new();
            for stat in &entry.column_statistics {
                raw.entry(stat.column_id)
                    .and_modify(|entry| *entry = None)
                    .or_insert(Some(stat));
            }
            let mut stats = Statistics::new_unknown(&self.schema);
            for (index, column) in self.columns.iter().enumerate() {
                let Some(Some(bounds)) = raw.get(&column.column_id) else {
                    continue;
                };
                if let (Some(values), Some(nulls), Some(rows)) =
                    (bounds.value_count, bounds.null_count, entry.file.max_row_count)
                    && (values < 0 || nulls < 0 || values.checked_add(nulls) != Some(rows))
                {
                    continue;
                }
                let data_type = self.schema.field(index).data_type();
                if float_bound_is_usable(data_type, bounds.contains_nan) {
                    let min = scalar_precision(bounds.min_value.as_deref(), column, data_type, true);
                    let max = scalar_precision(bounds.max_value.as_deref(), column, data_type, true);
                    if matches!((min.get_value(), max.get_value()), (Some(lo), Some(hi)) if lo > hi) {
                        continue;
                    }
                    stats.column_statistics[index].min_value = min;
                    stats.column_statistics[index].max_value = max;
                }
            }
            Arc::new(stats)
        }).collect();
        let stats = FilePruningStatistics::new(file_stats, Arc::clone(&self.schema));
        let mut keep = vec![true; metadata.len()];
        for predicate in &self.predicates {
            let Ok(mask) = predicate.prune(&stats) else {
                continue;
            };
            for (kept, matches) in keep.iter_mut().zip(mask) {
                *kept &= matches;
            }
        }
        metadata
            .into_iter()
            .zip(keep)
            .filter_map(|(file, keep)| keep.then_some(file))
            .collect()
    }
}

fn struct_field_path(expr: &Expr) -> Option<Vec<String>> {
    match expr {
        Expr::Column(column) => Some(vec![column.name.clone()]),
        Expr::ScalarFunction(function) if function.name() == "get_field" => {
            let (base, fields) = function.args.split_first()?;
            let mut path = struct_field_path(base)?;
            for field in fields {
                let Expr::Literal(value, _) = field else {
                    return None;
                };
                path.push(value.try_as_str().flatten()?.to_string());
            }
            Some(path)
        },
        _ => None,
    }
}

struct FilePruningStatistics {
    base: PrunableStatistics,
    statistics: Vec<Arc<Statistics>>,
    schema: SchemaRef,
}

impl FilePruningStatistics {
    fn new(statistics: Vec<Arc<Statistics>>, schema: SchemaRef) -> Self {
        let base = PrunableStatistics::new(statistics.clone(), Arc::clone(&schema));
        Self {
            base,
            statistics,
            schema,
        }
    }

    fn exact_values(
        &self,
        column: &Column,
        get_statistic: impl Fn(&ColumnStatistics) -> &Precision<ScalarValue>,
    ) -> Option<ArrayRef> {
        let index = self.schema.index_of(column.name()).ok()?;
        // DataFusion 54 substitutes an untyped null for an unavailable bound,
        // which cannot share an Arrow array with typed scalar bounds.
        let typed_null = ScalarValue::try_new_null(self.schema.field(index).data_type()).ok()?;
        let mut has_value = false;
        let values = self.statistics.iter().map(|statistics| {
            statistics
                .column_statistics
                .get(index)
                .and_then(|statistics| match get_statistic(statistics) {
                    Precision::Exact(value) => {
                        has_value = true;
                        Some(value.clone())
                    },
                    _ => None,
                })
                .unwrap_or_else(|| typed_null.clone())
        });
        ScalarValue::iter_to_array(values)
            .ok()
            .filter(|_| has_value)
    }
}

impl PruningStatistics for FilePruningStatistics {
    fn min_values(&self, column: &Column) -> Option<ArrayRef> {
        self.exact_values(column, |statistics| &statistics.min_value)
    }

    fn max_values(&self, column: &Column) -> Option<ArrayRef> {
        self.exact_values(column, |statistics| &statistics.max_value)
    }

    fn num_containers(&self) -> usize {
        self.base.num_containers()
    }

    fn null_counts(&self, column: &Column) -> Option<ArrayRef> {
        self.base.null_counts(column)
    }

    fn row_counts(&self) -> Option<ArrayRef> {
        self.base.row_counts()
    }

    fn contained(&self, column: &Column, values: &HashSet<ScalarValue>) -> Option<BooleanArray> {
        self.base.contained(column, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata_provider::{
        ColumnWithTable, DataFileChange, DeleteFileChange, FileWithTable, SchemaMetadata,
        SnapshotMetadata, TableMetadata, TableWithSchema,
    };
    use crate::partition::{PartitionSpecColumn, PartitionTransform};
    use crate::types::build_arrow_schema;
    #[cfg(feature = "write")]
    use datafusion::datasource::physical_plan::FileScanConfig;
    use datafusion::prelude::{SessionContext, col, lit};
    #[cfg(feature = "write")]
    use object_store::ObjectStore;
    use rstest::rstest;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[rstest]
    #[case("NULL", DataType::Utf8, ScalarValue::Utf8(None))]
    #[case("null", DataType::Int32, ScalarValue::Int32(None))]
    #[case("", DataType::Int32, ScalarValue::Int32(None))]
    #[case("", DataType::Utf8, ScalarValue::Utf8(Some(String::new())))]
    #[case("__HIVE_DEFAULT_PARTITION__", DataType::Int32, ScalarValue::Int32(None))]
    #[case("0x10", DataType::Int32, ScalarValue::Int32(Some(16)))]
    #[case("1e2", DataType::Decimal128(10, 2), ScalarValue::Decimal128(Some(10_000), 10, 2))]
    #[case("1.25e-1", DataType::Decimal128(10, 3), ScalarValue::Decimal128(Some(125), 10, 3))]
    fn hive_partition_values_match_duckdb(
        #[case] encoded: &str,
        #[case] data_type: DataType,
        #[case] expected: ScalarValue,
    ) {
        let path = format!("file:///tmp/p={encoded}/data.parquet");

        let actual = DuckLakeTable::hive_partition_value(&path, "p", &data_type).unwrap();

        assert_eq!(actual, expected);
    }

    #[rstest]
    #[case(
        "s3://bucket/a=one/../p=7/file.parquet",
        "a",
        DataType::Utf8,
        ScalarValue::Utf8(Some("one".to_string()))
    )]
    #[case(
        "s3://bucket/p=a#b/file.parquet",
        "p",
        DataType::Utf8,
        ScalarValue::Utf8(Some("a#b".to_string()))
    )]
    #[case(
        "s3://bucket/not=a?b/p=7/file.parquet",
        "p",
        DataType::Int32,
        ScalarValue::Int32(Some(7))
    )]
    #[case(r"s3:\bucket\p=7\file.parquet", "p", DataType::Int32, ScalarValue::Int32(Some(7)))]
    #[case(
        "s3://bucket/p%20q=7/file.parquet",
        "p%20q",
        DataType::Int32,
        ScalarValue::Int32(Some(7))
    )]
    #[case(
        "s3://bucket/p=a%20b/file.parquet",
        "p",
        DataType::Utf8,
        ScalarValue::Utf8(Some("a b".to_string()))
    )]
    fn hive_partition_path_parsing_matches_duckdb(
        #[case] path: &str,
        #[case] source_name: &str,
        #[case] data_type: DataType,
        #[case] expected: ScalarValue,
    ) {
        let actual = DuckLakeTable::hive_partition_value(path, source_name, &data_type).unwrap();

        assert_eq!(actual, expected);
    }

    #[rstest]
    #[case("s3://bucket/p=7=8/file.parquet", "p")]
    #[case("s3://bucket/p%20q=7/file.parquet", "p q")]
    fn hive_partition_path_rejects_non_candidates(#[case] path: &str, #[case] source_name: &str) {
        let error =
            DuckLakeTable::hive_partition_value(path, source_name, &DataType::Int32).unwrap_err();

        assert!(error.to_string().contains("absent from file path"));
    }

    #[derive(Debug, Default)]
    struct LazyMillionFileProvider {
        eager_file_reads: AtomicUsize,
        max_page: AtomicUsize,
        page_calls: AtomicUsize,
    }

    impl MetadataProvider for LazyMillionFileProvider {
        fn get_current_snapshot(&self) -> Result<i64> {
            Ok(1)
        }

        fn get_data_path(&self) -> Result<String> {
            Ok("memory:///".to_string())
        }

        fn list_snapshots(&self) -> Result<Vec<SnapshotMetadata>> {
            unimplemented!()
        }

        fn list_schemas(&self, _snapshot_id: i64) -> Result<Vec<SchemaMetadata>> {
            unimplemented!()
        }

        fn list_tables(&self, _schema_id: i64, _snapshot_id: i64) -> Result<Vec<TableMetadata>> {
            unimplemented!()
        }

        fn get_table_structure(
            &self,
            table_id: i64,
            _snapshot_id: i64,
        ) -> Result<Vec<DuckLakeTableColumn>> {
            if table_id == 2 {
                return Ok(vec![
                    DuckLakeTableColumn::new(
                        1,
                        "range_value".to_string(),
                        "bigint".to_string(),
                        false,
                    ),
                    DuckLakeTableColumn::new(
                        2,
                        "partition_key".to_string(),
                        "bigint".to_string(),
                        false,
                    ),
                ]);
            }
            Ok(vec![DuckLakeTableColumn::new(
                1,
                "id".to_string(),
                "bigint".to_string(),
                false,
            )])
        }

        fn get_table_files_for_select(
            &self,
            _table_id: i64,
            _snapshot_id: i64,
        ) -> Result<Vec<DuckLakeTableFile>> {
            self.eager_file_reads.fetch_add(1, Ordering::Relaxed);
            panic!("the eager file API must not be used while planning a scan")
        }

        fn get_table_summary_statistics(
            &self,
            table_id: i64,
            _snapshot_id: i64,
        ) -> Result<DuckLakeStatistics> {
            if table_id == 2 {
                return Ok(DuckLakeStatistics::default());
            }
            Ok(DuckLakeStatistics {
                table: Some(crate::metadata_provider::DuckLakeTableStatistics {
                    record_count: Some(1_000_000),
                    file_size_bytes: Some(1_000_000),
                }),
                columns: vec![DuckLakeTableColumnStatistics {
                    column_id: 1,
                    contains_null: Some(false),
                    min_value: Some("1".to_string()),
                    max_value: Some("1000000".to_string()),
                    contains_nan: None,
                    column_size_bytes: Some(1_000_000),
                    bounds_are_exact: true,
                }],
                ..Default::default()
            })
        }

        fn get_table_file_metadata_page(
            &self,
            _table_id: i64,
            snapshot_id: i64,
            after_data_file_id: Option<i64>,
            limit: usize,
        ) -> Result<Vec<DuckLakeFileMetadata>> {
            self.page_calls.fetch_add(1, Ordering::Relaxed);
            let start = after_data_file_id.unwrap_or(0) + 1;
            let end = (start + i64::try_from(limit).unwrap()).min(1_000_001);
            let page: Vec<_> = (start..end)
                .map(|data_file_id| DuckLakeFileMetadata {
                    file: DuckLakeTableFile {
                        data_file_id,
                        file: DuckLakeFileData::new(
                            format!("file-{data_file_id}.parquet"),
                            true,
                            1,
                        ),
                        delete_file_id: None,
                        delete_file: None,
                        row_id_start: Some(data_file_id - 1),
                        snapshot_id: Some(snapshot_id),
                        begin_snapshot: Some(1),
                        schema_version: Some(0),
                        partial_max: None,
                        max_row_count: Some(1),
                        delete_count: None,
                        partition_id: None,
                        partition_values: Vec::new(),
                    },
                    column_statistics: vec![DuckLakeFileColumnStatistics {
                        data_file_id,
                        column_id: 1,
                        column_size_bytes: Some(1),
                        value_count: Some(1),
                        null_count: Some(0),
                        min_value: Some(data_file_id.to_string()),
                        max_value: Some(data_file_id.to_string()),
                        contains_nan: None,
                    }],
                })
                .collect();
            self.max_page.fetch_max(page.len(), Ordering::Relaxed);
            Ok(page)
        }

        fn get_schema_by_name(
            &self,
            _name: &str,
            _snapshot_id: i64,
        ) -> Result<Option<SchemaMetadata>> {
            unimplemented!()
        }

        fn get_table_by_name(
            &self,
            _schema_id: i64,
            _name: &str,
            _snapshot_id: i64,
        ) -> Result<Option<TableMetadata>> {
            unimplemented!()
        }

        fn table_exists(&self, _schema_id: i64, _name: &str, _snapshot_id: i64) -> Result<bool> {
            unimplemented!()
        }

        fn list_all_tables(&self, _snapshot_id: i64) -> Result<Vec<TableWithSchema>> {
            unimplemented!()
        }

        fn list_all_columns(&self, _snapshot_id: i64) -> Result<Vec<ColumnWithTable>> {
            unimplemented!()
        }

        fn list_all_files(&self, _snapshot_id: i64) -> Result<Vec<FileWithTable>> {
            unimplemented!()
        }

        fn get_data_files_added_between_snapshots(
            &self,
            _table_id: i64,
            _start_snapshot: i64,
            _end_snapshot: i64,
        ) -> Result<Vec<DataFileChange>> {
            unimplemented!()
        }

        fn get_delete_files_added_between_snapshots(
            &self,
            _table_id: i64,
            _start_snapshot: i64,
            _end_snapshot: i64,
        ) -> Result<Vec<DeleteFileChange>> {
            unimplemented!()
        }
    }

    #[test]
    fn planning_prunes_a_lazy_million_file_fixture_in_bounded_pages() -> Result<()> {
        let provider = Arc::new(LazyMillionFileProvider::default());
        let table = DuckLakeTable::new(
            1,
            "events",
            provider.clone(),
            1,
            Arc::new(ObjectStoreUrl::parse("memory://").unwrap()),
            String::new(),
        )?;
        assert_eq!(provider.eager_file_reads.load(Ordering::Relaxed), 0);
        let statistics = table.statistics().unwrap();
        // `record_count` still counts deleted rows of live files and the
        // table-wide bounds only widen while rows remain, so both are upper
        // bounds.
        assert_eq!(statistics.num_rows, Precision::Inexact(1_000_000));
        assert_eq!(
            statistics.column_statistics[0].min_value,
            Precision::Inexact(ScalarValue::Int64(Some(1)))
        );
        assert_eq!(
            statistics.column_statistics[0].max_value,
            Precision::Inexact(ScalarValue::Int64(Some(1_000_000)))
        );
        assert_eq!(
            statistics.column_statistics[0].byte_size,
            Precision::Inexact(1_000_000)
        );

        let state = SessionContext::new().state();
        let filters = [col("id").eq(lit(999_999_i64))];
        let conjuncts = table.physical_conjuncts(&state, &filters).unwrap();
        let pruning = table.pruning_predicates(conjuncts, None).unwrap();
        let mut after = None;
        let mut retained = Vec::new();
        loop {
            let metadata =
                provider.get_table_file_metadata_page(1, 1, after, FILE_METADATA_BATCH_SIZE)?;
            if metadata.is_empty() {
                break;
            }
            after = metadata.last().map(|entry| entry.file.data_file_id);
            let files: Vec<_> = metadata.iter().map(|entry| entry.file.clone()).collect();
            let catalog_statistics = metadata
                .into_iter()
                .flat_map(|entry| entry.column_statistics)
                .collect();
            let (_, file_statistics) = build_datafusion_statistics(
                table.physical_schema.as_ref(),
                &table.columns,
                &files,
                DuckLakeStatistics {
                    files: catalog_statistics,
                    ..Default::default()
                },
                false,
                true,
            );
            retained.extend(
                table
                    .prune_table_files_iteratively(&pruning, &files, &file_statistics)
                    .into_iter()
                    .map(|file| file.data_file_id),
            );
        }

        assert_eq!(provider.max_page.load(Ordering::Relaxed), 4_096);
        assert_eq!(provider.page_calls.load(Ordering::Relaxed), 246);
        assert_eq!(retained, vec![999_999]);
        assert_eq!(provider.eager_file_reads.load(Ordering::Relaxed), 0);
        Ok(())
    }

    #[test]
    fn iterative_pruning_revisits_range_conjunct_after_partition_conjunct() -> Result<()> {
        let table = DuckLakeTable::new(
            2,
            "events",
            Arc::new(LazyMillionFileProvider::default()),
            1,
            Arc::new(ObjectStoreUrl::parse("memory://").unwrap()),
            String::new(),
        )?;
        let state = SessionContext::new().state();
        let filters = [col("range_value").eq(lit(1_i64)), col("partition_key").eq(lit(1_i64))];
        let predicates =
            table.pruning_predicates(table.physical_conjuncts(&state, &filters)?, None)?;
        let file = |data_file_id| DuckLakeTableFile {
            data_file_id,
            file: DuckLakeFileData::new(format!("file-{data_file_id}.parquet"), true, 1),
            delete_file_id: None,
            delete_file: None,
            row_id_start: None,
            snapshot_id: Some(1),
            begin_snapshot: Some(1),
            schema_version: Some(0),
            partial_max: None,
            max_row_count: Some(1),
            delete_count: None,
            partition_id: None,
            partition_values: Vec::new(),
        };
        let files = vec![file(1), file(2), file(3)];
        let statistics = |range_value: Option<i64>, partition_key: i64| {
            let mut statistics = Statistics::new_unknown(table.physical_schema.as_ref());
            if let Some(value) = range_value {
                statistics.column_statistics[0].min_value =
                    Precision::Exact(ScalarValue::Int64(Some(value)));
                statistics.column_statistics[0].max_value =
                    Precision::Exact(ScalarValue::Int64(Some(value)));
            }
            statistics.column_statistics[1].min_value =
                Precision::Exact(ScalarValue::Int64(Some(partition_key)));
            statistics.column_statistics[1].max_value =
                Precision::Exact(ScalarValue::Int64(Some(partition_key)));
            Arc::new(statistics)
        };
        let file_statistics = HashMap::from([
            (1, statistics(Some(1), 1)),
            (2, statistics(Some(2), 1)),
            (3, statistics(None, 2)),
        ]);

        let retained = table
            .prune_table_files_iteratively(&predicates, &files, &file_statistics)
            .into_iter()
            .map(|file| file.data_file_id)
            .collect::<Vec<_>>();

        assert_eq!(retained, vec![1]);
        Ok(())
    }

    /// Plan-time file pruning caps an `IN` list at the value it is given, the
    /// same way the reader caps row-group pruning at the session's
    /// `max_in_list_size`. Past the cap the list contributes no bound and every
    /// file is kept, which is why a scan hands its own session value down rather
    /// than leaving the two layers to disagree.
    #[test]
    fn a_long_in_list_prunes_files_only_under_a_raised_cap() -> Result<()> {
        let table = DuckLakeTable::new(
            2,
            "events",
            Arc::new(LazyMillionFileProvider::default()),
            1,
            Arc::new(ObjectStoreUrl::parse("memory://").unwrap()),
            String::new(),
        )?;
        let state = SessionContext::new().state();
        // 30 entries, longer than DataFusion's default cap of 20.
        let listed: Vec<Expr> = (0..30).map(|i| lit(1_000 + i as i64)).collect();
        let filters = [col("range_value").in_list(listed, false)];
        let conjuncts = table.physical_conjuncts(&state, &filters)?;

        let file = |data_file_id| DuckLakeTableFile {
            data_file_id,
            file: DuckLakeFileData::new(format!("file-{data_file_id}.parquet"), true, 1),
            delete_file_id: None,
            delete_file: None,
            row_id_start: None,
            snapshot_id: Some(1),
            begin_snapshot: Some(1),
            schema_version: Some(0),
            partial_max: None,
            max_row_count: Some(1),
            delete_count: None,
            partition_id: None,
            partition_values: Vec::new(),
        };
        let files = vec![file(1), file(2)];
        // File 1 spans the listed values; file 2 is far above every one of them.
        let statistics = |min: i64, max: i64| {
            let mut statistics = Statistics::new_unknown(table.physical_schema.as_ref());
            statistics.column_statistics[0].min_value =
                Precision::Exact(ScalarValue::Int64(Some(min)));
            statistics.column_statistics[0].max_value =
                Precision::Exact(ScalarValue::Int64(Some(max)));
            Arc::new(statistics)
        };
        let file_statistics =
            HashMap::from([(1, statistics(1_000, 1_029)), (2, statistics(9_000, 9_100))]);

        let retain = |max_in_list_size| -> Result<Vec<i64>> {
            let predicates = table.pruning_predicates(conjuncts.clone(), max_in_list_size)?;
            Ok(table
                .prune_table_files_iteratively(&predicates, &files, &file_statistics)
                .into_iter()
                .map(|file| file.data_file_id)
                .collect())
        };

        assert_eq!(retain(Some(4_096))?, vec![1]);
        assert_eq!(retain(None)?, vec![1, 2]);
        Ok(())
    }

    // ==================== `files_matching` ====================
    //
    // Fixture shape: a two-column table `(id BIGINT, region BIGINT)` optionally
    // partitioned by `region` with the `identity` transform. `id` stands in for a
    // mutation's key column and `region` for the partition column, so a predicate
    // can name one without the other.

    const ID_COLUMN_ID: i64 = 1;
    const REGION_COLUMN_ID: i64 = 2;

    /// A catalog of exactly the files a test hands it, served through the paged
    /// metadata API the pruning paths read.
    #[derive(Debug)]
    struct FixedFileProvider {
        files: Vec<DuckLakeFileMetadata>,
        partition_spec: Option<PartitionSpec>,
        /// Which files a page carries once a caller pushes a filter down, by
        /// `data_file_id`. `None` ignores the filter and lists everything, which
        /// is what the trait's default method does and what every test that does
        /// not name this field exercises.
        ///
        /// A real catalog decides this by evaluating the lowered filter against
        /// `ducklake_file_column_stats`; naming the surviving files outright says
        /// the same thing without a second implementation of those semantics.
        /// What matters here is that the other files are never listed at all, so
        /// nothing downstream — including key collection — can see them.
        visible_when_filtered: Option<Vec<i64>>,
        /// Inlined-data reads that reached this catalog.
        inlined_reads: Arc<AtomicUsize>,
        /// What a read says about the registry: `Some(head)` registers no
        /// inlined-data table, at a catalog whose head is `head`. `None`
        /// registers one, which a read answers as the trait's default does,
        /// for a provider that cannot tell.
        inlined_head: Option<i64>,
        /// `Some(next)`: each inlined-data read returns one row, read with the
        /// catalog's next data file id `next`.
        inlined_row_next_file_id: Option<i64>,
    }

    impl MetadataProvider for FixedFileProvider {
        fn get_current_snapshot(&self) -> Result<i64> {
            Ok(1)
        }

        fn scan_inlined_data(
            &self,
            _table_id: i64,
            _snapshot_id: i64,
            _columns: &[DuckLakeTableColumn],
            _filter: Option<&InlinedFilter>,
        ) -> Result<InlinedDataScan> {
            self.inlined_reads.fetch_add(1, Ordering::SeqCst);
            Ok(InlinedDataScan::default())
        }

        fn scan_inlined_data_noting_absence(
            &self,
            table_id: i64,
            snapshot_id: i64,
            columns: &[DuckLakeTableColumn],
            filter: Option<&InlinedFilter>,
        ) -> Result<InlinedScanRead> {
            let mut scan = self.scan_inlined_data(table_id, snapshot_id, columns, filter)?;
            if self.inlined_row_next_file_id.is_some() {
                let schema = Arc::new(build_arrow_schema(columns)?);
                let values = schema
                    .fields()
                    .iter()
                    .map(|_| Arc::new(Int64Array::from(vec![1])) as ArrayRef)
                    .collect();
                scan = InlinedDataScan::from_batches(vec![RecordBatch::try_new(schema, values)?]);
            }
            Ok(InlinedScanRead {
                scan,
                absent_through: self.inlined_head.map(|head| snapshot_id.min(head)),
                next_file_id: self.inlined_row_next_file_id,
            })
        }

        fn get_data_path(&self) -> Result<String> {
            Ok("memory:///".to_string())
        }

        fn get_table_structure(
            &self,
            _table_id: i64,
            _snapshot_id: i64,
        ) -> Result<Vec<DuckLakeTableColumn>> {
            Ok(vec![
                DuckLakeTableColumn::new(
                    ID_COLUMN_ID,
                    "id".to_string(),
                    "bigint".to_string(),
                    false,
                ),
                DuckLakeTableColumn::new(
                    REGION_COLUMN_ID,
                    "region".to_string(),
                    "bigint".to_string(),
                    false,
                ),
            ])
        }

        fn get_partition_spec(
            &self,
            _table_id: i64,
            _snapshot_id: i64,
        ) -> Result<Option<PartitionSpec>> {
            Ok(self.partition_spec.clone())
        }

        fn get_table_files_for_select(
            &self,
            _table_id: i64,
            _snapshot_id: i64,
        ) -> Result<Vec<DuckLakeTableFile>> {
            Ok(self.files.iter().map(|entry| entry.file.clone()).collect())
        }

        fn get_table_file_metadata_page(
            &self,
            _table_id: i64,
            _snapshot_id: i64,
            after_data_file_id: Option<i64>,
            limit: usize,
        ) -> Result<Vec<DuckLakeFileMetadata>> {
            Ok(self
                .files
                .iter()
                .filter(|entry| {
                    after_data_file_id.is_none_or(|after| entry.file.data_file_id > after)
                })
                .take(limit)
                .cloned()
                .collect())
        }

        fn get_table_file_metadata_page_filtered(
            &self,
            table_id: i64,
            snapshot_id: i64,
            after_data_file_id: Option<i64>,
            limit: usize,
            filter: Option<&crate::stats_filter::StatsFilter>,
        ) -> Result<Vec<DuckLakeFileMetadata>> {
            let Some(visible) = self
                .visible_when_filtered
                .as_ref()
                .filter(|_| filter.is_some())
            else {
                return self.get_table_file_metadata_page(
                    table_id,
                    snapshot_id,
                    after_data_file_id,
                    limit,
                );
            };
            // Narrowed inside the "query", ahead of the "limit", exactly as the
            // real providers must: the keyset cursor still advances over the
            // surviving files only.
            Ok(self
                .files
                .iter()
                .filter(|entry| visible.contains(&entry.file.data_file_id))
                .filter(|entry| {
                    after_data_file_id.is_none_or(|after| entry.file.data_file_id > after)
                })
                .take(limit)
                .cloned()
                .collect())
        }

        fn get_table_summary_statistics(
            &self,
            _table_id: i64,
            _snapshot_id: i64,
        ) -> Result<DuckLakeStatistics> {
            Ok(DuckLakeStatistics::default())
        }

        fn list_snapshots(&self) -> Result<Vec<SnapshotMetadata>> {
            unimplemented!()
        }

        fn list_schemas(&self, _snapshot_id: i64) -> Result<Vec<SchemaMetadata>> {
            unimplemented!()
        }

        fn list_tables(&self, _schema_id: i64, _snapshot_id: i64) -> Result<Vec<TableMetadata>> {
            unimplemented!()
        }

        fn get_schema_by_name(
            &self,
            _name: &str,
            _snapshot_id: i64,
        ) -> Result<Option<SchemaMetadata>> {
            unimplemented!()
        }

        fn get_table_by_name(
            &self,
            _schema_id: i64,
            _name: &str,
            _snapshot_id: i64,
        ) -> Result<Option<TableMetadata>> {
            unimplemented!()
        }

        fn table_exists(&self, _schema_id: i64, _name: &str, _snapshot_id: i64) -> Result<bool> {
            unimplemented!()
        }

        fn list_all_tables(&self, _snapshot_id: i64) -> Result<Vec<TableWithSchema>> {
            unimplemented!()
        }

        fn list_all_columns(&self, _snapshot_id: i64) -> Result<Vec<ColumnWithTable>> {
            unimplemented!()
        }

        fn list_all_files(&self, _snapshot_id: i64) -> Result<Vec<FileWithTable>> {
            unimplemented!()
        }

        fn get_data_files_added_between_snapshots(
            &self,
            _table_id: i64,
            _start_snapshot: i64,
            _end_snapshot: i64,
        ) -> Result<Vec<DataFileChange>> {
            unimplemented!()
        }

        fn get_delete_files_added_between_snapshots(
            &self,
            _table_id: i64,
            _start_snapshot: i64,
            _end_snapshot: i64,
        ) -> Result<Vec<DeleteFileChange>> {
            unimplemented!()
        }
    }

    /// The partition value a file records for `region`: `None` = the file records
    /// no partition value at all, `Some(None)` = it records SQL NULL.
    type RegionValue = Option<Option<&'static str>>;

    /// One data file. `id_bounds` become exact catalog min/max statistics for
    /// `id`; `None` leaves the file without any statistics, the shape a file
    /// written before statistics collection has. `region` never carries column
    /// statistics, so anything that prunes it must come from the partition value.
    fn fixture_file(
        data_file_id: i64,
        region: RegionValue,
        id_bounds: Option<(i64, i64)>,
    ) -> DuckLakeFileMetadata {
        let mut file = DuckLakeTableFile::new(DuckLakeFileData::new(
            format!("file-{data_file_id}.parquet"),
            true,
            1,
        ));
        file.data_file_id = data_file_id;
        file.snapshot_id = Some(1);
        file.begin_snapshot = Some(1);
        file.max_row_count = Some(1);
        if let Some(value) = region {
            file.partition_id = Some(1);
            file.partition_values = vec![(0, value.map(str::to_string))];
        }
        let column_statistics = id_bounds
            .map(|(min, max)| DuckLakeFileColumnStatistics {
                data_file_id,
                column_id: ID_COLUMN_ID,
                column_size_bytes: Some(8),
                value_count: Some(1),
                null_count: Some(0),
                min_value: Some(min.to_string()),
                max_value: Some(max.to_string()),
                contains_nan: None,
            })
            .into_iter()
            .collect();
        DuckLakeFileMetadata {
            file,
            column_statistics,
        }
    }

    /// A spec partitioning by `region` with the `identity` transform.
    ///
    /// The partition key index (0) deliberately differs from `region`'s position
    /// in the schema (1): a bound written at the key index instead of the column
    /// index would land on `id`, the very column a keyed mutation filters on.
    fn region_spec(prune_safe: bool) -> PartitionSpec {
        PartitionSpec {
            partition_id: 1,
            columns: vec![PartitionSpecColumn {
                partition_key_index: 0,
                column_id: REGION_COLUMN_ID,
                transform: PartitionTransform::Identity,
            }],
            prune_safe,
        }
    }

    fn fixed_table(
        files: Vec<DuckLakeFileMetadata>,
        partition_spec: Option<PartitionSpec>,
    ) -> Result<DuckLakeTable> {
        DuckLakeTable::new(
            1,
            "events",
            Arc::new(FixedFileProvider {
                files,
                partition_spec,
                visible_when_filtered: None,
                inlined_reads: Arc::default(),
                inlined_head: None,
                inlined_row_next_file_id: None,
            }),
            1,
            Arc::new(ObjectStoreUrl::parse("memory://").unwrap()),
            String::new(),
        )
    }

    /// A table at snapshot 1 with no files, over a catalog that answers
    /// inlined-data reads with `inlined_head`, and the count of reads that
    /// reached the catalog.
    fn inlined_table(inlined_head: Option<i64>) -> Result<(DuckLakeTable, Arc<AtomicUsize>)> {
        let inlined_reads = Arc::new(AtomicUsize::new(0));
        let table = DuckLakeTable::new(
            1,
            "events",
            Arc::new(FixedFileProvider {
                files: Vec::new(),
                partition_spec: None,
                visible_when_filtered: None,
                inlined_reads: Arc::clone(&inlined_reads),
                inlined_head,
                inlined_row_next_file_id: None,
            }),
            1,
            Arc::new(ObjectStoreUrl::parse("memory://").unwrap()),
            String::new(),
        )?;
        Ok((table, inlined_reads))
    }

    async fn scan_times(table: &DuckLakeTable, times: usize) {
        let state = SessionContext::new().state();
        for _ in 0..times {
            table.scan(&state, None, &[], None).await.unwrap();
        }
    }

    #[tokio::test]
    async fn a_table_without_inlined_data_tables_reads_the_registry_once() -> Result<()> {
        let (table, reads) = inlined_table(Some(1))?;
        scan_times(&table, 3).await;
        assert_eq!(reads.load(Ordering::SeqCst), 1, "only the first scan reads");

        // A rebound copy shares the answer, as runtimedb rebinds a cached
        // table to each query's read session.
        let rebound = table.with_metadata_provider(Arc::clone(&table.provider));
        scan_times(&rebound, 2).await;
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        Ok(())
    }

    /// A scan reads its inlined rows, with the catalog's next data file id,
    /// before its files. A listed file at or above that id was committed since
    /// the rows were read: a flush may have moved them into it. The scan then
    /// reads both again, and gives up with a conflict after
    /// [`SCAN_READ_ATTEMPTS`] reads. A listing below it is read once.
    #[tokio::test]
    async fn a_scan_reads_again_when_a_file_was_written_since_its_inlined_rows() -> Result<()> {
        for (next_file_id, reads, fails) in [(3, 1, false), (2, SCAN_READ_ATTEMPTS, true)] {
            let inlined_reads = Arc::new(AtomicUsize::new(0));
            let table = DuckLakeTable::new(
                1,
                "events",
                Arc::new(FixedFileProvider {
                    files: vec![
                        fixture_file(1, None, Some((1, 10))),
                        fixture_file(2, None, Some((11, 20))),
                    ],
                    partition_spec: None,
                    visible_when_filtered: None,
                    inlined_reads: Arc::clone(&inlined_reads),
                    inlined_head: None,
                    inlined_row_next_file_id: Some(next_file_id),
                }),
                1,
                Arc::new(ObjectStoreUrl::parse("memory://").unwrap()),
                String::new(),
            )?;
            let ctx = SessionContext::new();
            ctx.runtime_env().register_object_store(
                &url::Url::parse("memory://").expect("valid url"),
                Arc::new(object_store::memory::InMemory::new()),
            );
            let scan = table.scan(&ctx.state(), None, &[], None).await;
            assert_eq!(
                inlined_reads.load(Ordering::SeqCst),
                reads,
                "next file id {next_file_id}"
            );
            match scan {
                Ok(_) => assert!(!fails, "next file id {next_file_id}"),
                Err(error) => {
                    assert!(fails, "next file id {next_file_id}: {error}");
                    assert!(
                        error.to_string().contains("kept moving to files"),
                        "{error}"
                    );
                },
            }
        }
        Ok(())
    }

    /// A registry that names a table and a provider that cannot tell give the
    /// same answer, `None`.
    #[tokio::test]
    async fn a_table_with_an_inlined_data_table_reads_on_every_scan() -> Result<()> {
        let (table, reads) = inlined_table(None)?;
        scan_times(&table, 3).await;
        assert_eq!(reads.load(Ordering::SeqCst), 3);
        Ok(())
    }

    #[tokio::test]
    async fn the_absence_holds_only_through_the_snapshot_it_was_seen_at() -> Result<()> {
        let (table, reads) = inlined_table(Some(2))?;
        scan_times(&table, 1).await;
        assert_eq!(reads.load(Ordering::SeqCst), 1);

        // A copy at an earlier snapshot can rely on it: no table registered
        // since holds a row that snapshot can see.
        let mut earlier = table.clone();
        earlier.snapshot_id = 0;
        scan_times(&earlier, 1).await;
        assert_eq!(reads.load(Ordering::SeqCst), 1);

        // A copy at a later snapshot cannot: a table registered in between can
        // hold rows it sees. It reads, and its answer then covers it.
        let mut later = table.clone();
        later.snapshot_id = 2;
        scan_times(&later, 2).await;
        assert_eq!(reads.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[tokio::test]
    async fn a_table_pinned_above_the_head_reads_on_every_scan() -> Result<()> {
        // `DuckLakeCatalog::with_snapshot` accepts a snapshot the catalog has
        // not reached. A later commit can inline rows at a snapshot at or
        // below it, so an empty registry says nothing about it.
        let (mut table, reads) = inlined_table(Some(1))?;
        table.snapshot_id = 5;
        scan_times(&table, 2).await;
        assert_eq!(reads.load(Ordering::SeqCst), 2);

        // The answer still covers the snapshots up to the head.
        let mut at_head = table.clone();
        at_head.snapshot_id = 1;
        scan_times(&at_head, 1).await;
        assert_eq!(reads.load(Ordering::SeqCst), 2);
        Ok(())
    }

    /// A table whose catalog honours a pushed-down filter, listing only
    /// `visible_when_filtered` for a page that carries one. An unfiltered
    /// listing — [`DuckLakeTable::files`] among them — still sees every file.
    fn catalog_filtering_table(
        files: Vec<DuckLakeFileMetadata>,
        visible_when_filtered: Vec<i64>,
    ) -> Result<DuckLakeTable> {
        DuckLakeTable::new(
            1,
            "events",
            Arc::new(FixedFileProvider {
                files,
                partition_spec: None,
                visible_when_filtered: Some(visible_when_filtered),
                inlined_reads: Arc::default(),
                inlined_head: None,
                inlined_row_next_file_id: None,
            }),
            1,
            Arc::new(ObjectStoreUrl::parse("memory://").unwrap()),
            String::new(),
        )
    }

    /// The physical expression a caller would build for a scan, and hand to both
    /// `files_matching` and `resolve_positions`.
    /// `predicate_is_prunable` must distinguish a REAL physical rename from the
    /// synthetic `_ducklake_internal_row_id -> rowid` entry that every file
    /// written by `UPDATE` or compaction carries.
    ///
    /// This is asserted here rather than end-to-end because the guard is read
    /// only inside `resolve_positions`, whose plan is built and executed by
    /// `DuckLakeDeleteExec` and never surfaces in `EXPLAIN ANALYZE`. An
    /// integration test can observe that a `DELETE` is correct, but not that it
    /// pruned.
    #[test]
    fn predicate_is_prunable_ignores_the_synthetic_rowid_rename() -> Result<()> {
        let table = DuckLakeTable::new(
            1,
            "events",
            Arc::new(LazyMillionFileProvider::default()),
            1,
            Arc::new(ObjectStoreUrl::parse("memory://").unwrap()),
            String::new(),
        )?;
        let predicate = physical_predicate(&table, col("id").eq(lit(5_i64)));

        let cfg = |renamed: Vec<usize>, mapping: Vec<(&str, &str)>| FileReadConfig {
            read_schema: table.physical_schema.clone(),
            name_mapping: mapping
                .into_iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect(),
            constants: HashMap::new(),
            row_group_count: 4,
            renamed_column_indices: Arc::new(renamed.into_iter().collect()),
            embedded_rowid_parquet_name: None,
            embedded_snapshot_parquet_name: None,
            drops_current_columns: false,
            row_count: 0,
            embedded_row_id_bounds: None,
        };
        let id_index = table.physical_schema.index_of("id").unwrap();

        // A file written by UPDATE / compaction: one mapping entry, but no data
        // column is renamed. Must still prune.
        assert!(
            table.predicate_is_prunable(
                &predicate,
                &cfg(
                    vec![],
                    vec![(
                        crate::row_id::EMBEDDED_ROW_ID_COLUMN_NAME,
                        ROWID_COLUMN_NAME
                    )]
                )
            ),
            "the synthetic rowid rename must not disable pruning"
        );

        // The predicate's own column reads under a different physical name, so
        // it cannot bind in the reader and must not be pushed.
        assert!(
            !table.predicate_is_prunable(&predicate, &cfg(vec![id_index], vec![])),
            "a predicate on a renamed column must disable pruning"
        );

        // A DIFFERENT column is renamed or absent — the shape a file older than
        // an `ADD COLUMN` has. The predicate never references it, so pruning
        // stands. (This fixture's table has one column, so the unrelated index
        // is synthetic; what matters is that it is not the one the predicate
        // references.)
        assert!(
            table.predicate_is_prunable(&predicate, &cfg(vec![id_index + 1], vec![])),
            "an unrelated renamed/absent column must not disable pruning"
        );

        // Nothing renamed: prunable.
        assert!(table.predicate_is_prunable(&predicate, &cfg(vec![], vec![])));
        Ok(())
    }

    fn physical_predicate(table: &DuckLakeTable, expr: Expr) -> Arc<dyn PhysicalExpr> {
        let df_schema = DFSchema::try_from(table.physical_schema.as_ref().clone()).unwrap();
        SessionContext::new()
            .state()
            .create_physical_expr(expr, &df_schema)
            .unwrap()
    }

    fn matching_ids(table: &DuckLakeTable, predicate: &Arc<dyn PhysicalExpr>) -> Result<Vec<i64>> {
        Ok(table
            .files_matching(predicate)?
            .into_iter()
            .map(|file| file.data_file_id)
            .collect())
    }

    #[test]
    fn files_matching_does_not_judge_a_delete_bearing_file_all_null() -> Result<()> {
        // The hazard the restatement is built around, and the one the simpler
        // test above cannot see because its files have no nulls.
        //
        // `null_count` is physical (parquet footer) while `file_row_count` is
        // live (deletes subtracted). Present both as usable and DataFusion's
        // `null_count != row_count` guard reads two physical rows -- one NULL,
        // one matching -- with the NULL deleted as "one null, one row, so
        // entirely null", and prunes a file that still physically holds the row
        // the caller has to find. Withholding the row count is what stops that,
        // so this fails if a future change promotes it.
        let mut entry = fixture_file(1, None, Some((5, 5)));
        entry.file.max_row_count = Some(2); // physical: [NULL, 5]
        entry.file.delete_count = Some(1); // the NULL is deleted -> 1 live row
        entry.file.delete_file_id = Some(1);
        entry.file.delete_file = Some(DuckLakeFileData::new(
            "delete-1.parquet".to_string(),
            true,
            1,
        ));
        for stats in &mut entry.column_statistics {
            stats.null_count = Some(1);
            stats.value_count = Some(2);
        }

        let table = fixed_table(vec![entry], None)?;
        let predicate = physical_predicate(&table, col("id").eq(lit(5_i64)));
        assert_eq!(
            matching_ids(&table, &predicate)?,
            vec![1],
            "a physical null_count equal to the LIVE row count must not make the \
             file look entirely null -- the matching physical row is still there"
        );
        Ok(())
    }

    #[test]
    fn files_matching_prunes_a_delete_bearing_file_by_its_partition_bound() -> Result<()> {
        // Same fixture and predicate as
        // `files_matching_prunes_a_partition_column_without_column_statistics`,
        // with one variable changed: the file that must be pruned carries a
        // delete file. Its only bound is the one `apply_partition_bounds`
        // synthesises, which the restatement also promotes -- so this pins that
        // a delete-bearing file is still prunable when partition values are all
        // it has, which is the shape a partitioned keyed mutation actually hits.
        let delete_bearing = |data_file_id: i64, value: &'static str| {
            let mut entry = fixture_file(data_file_id, Some(Some(value)), None);
            entry.file.max_row_count = Some(10);
            entry.file.delete_count = Some(1);
            entry.file.delete_file_id = Some(data_file_id);
            entry.file.delete_file = Some(DuckLakeFileData::new(
                format!("delete-{data_file_id}.parquet"),
                true,
                1,
            ));
            entry
        };

        let table = fixed_table(
            vec![fixture_file(1, Some(Some("10")), None), delete_bearing(2, "9999")],
            Some(region_spec(true)),
        )?;

        let predicate = physical_predicate(&table, col("region").eq(lit(10_i64)));
        assert_eq!(
            matching_ids(&table, &predicate)?,
            vec![1],
            "a delete-bearing file whose partition bound excludes the value must \
             still prune"
        );
        Ok(())
    }

    #[test]
    fn files_matching_still_prunes_a_file_that_carries_deletes() -> Result<()> {
        // `build_datafusion_statistics` marks a delete-bearing file's bounds
        // Inexact, and the pruning view surfaces only Exact ones. So without the
        // physical-space restatement, the first mutation that writes a delete
        // file makes that file unprunable for every mutation after it — and
        // permanently, because compaction skips delete-bearing files. Both
        // directions are asserted: the file must still be dropped when its
        // bounds exclude the value, and still kept when they do not.
        let carrying_deletes = |data_file_id: i64, id_bounds: (i64, i64)| {
            let mut entry = fixture_file(data_file_id, None, Some(id_bounds));
            // Leave live rows > 0, so the separate known-empty exclusion is not
            // what drops the file.
            entry.file.max_row_count = Some(10);
            entry.file.delete_count = Some(1);
            entry.file.delete_file_id = Some(data_file_id);
            entry.file.delete_file = Some(DuckLakeFileData::new(
                format!("delete-{data_file_id}.parquet"),
                true,
                1,
            ));
            entry
        };

        let table = fixed_table(
            vec![
                fixture_file(1, None, Some((1, 10))),
                carrying_deletes(2, (100, 110)),
                fixture_file(3, None, Some((200, 210))),
            ],
            None,
        )?;

        let inside = physical_predicate(&table, col("id").eq(lit(105_i64)));
        assert_eq!(
            matching_ids(&table, &inside)?,
            vec![2],
            "a delete-bearing file whose bounds admit the value must be kept"
        );

        let outside = physical_predicate(&table, col("id").eq(lit(5_i64)));
        assert_eq!(
            matching_ids(&table, &outside)?,
            vec![1],
            "a delete-bearing file whose bounds exclude the value must still prune"
        );
        Ok(())
    }

    #[test]
    fn files_matching_prunes_unpartitioned_files_by_column_statistics() -> Result<()> {
        let table = fixed_table(
            vec![
                fixture_file(1, None, Some((1, 10))),
                fixture_file(2, None, Some((100, 110))),
                fixture_file(3, None, Some((200, 210))),
            ],
            None,
        )?;

        let predicate = physical_predicate(&table, col("id").eq(lit(105_i64)));

        assert_eq!(matching_ids(&table, &predicate)?, vec![2]);
        Ok(())
    }

    /// Hex-encoded 16-byte AES key, standing in for a catalog-recorded one.
    #[cfg(feature = "encryption")]
    const FIXTURE_ENCRYPTION_KEY: &str = "0123456789abcdef0123456789abcdef";

    /// A file the catalog records an encryption key for.
    #[cfg(feature = "encryption")]
    fn encrypted_fixture_file(data_file_id: i64, id_bounds: (i64, i64)) -> DuckLakeFileMetadata {
        let mut entry = fixture_file(data_file_id, None, Some(id_bounds));
        entry.file.file.encryption_key = Some(FIXTURE_ENCRYPTION_KEY.to_string());
        entry
    }

    /// The key `path` resolves to through the table's installed factory, or
    /// `None` when the factory holds no key for it. `None` is also what an
    /// unencrypted file gets, so only ever ask this about an encrypted one.
    #[cfg(feature = "encryption")]
    async fn installed_decryption_properties(
        table: &DuckLakeTable,
        path: &str,
    ) -> Option<Arc<parquet::encryption::decrypt::FileDecryptionProperties>> {
        let factory = table
            .encryption_keys
            .factory
            .get()
            .cloned()
            .expect("an encrypted table installs a factory");
        factory
            .get_file_decryption_properties(&Default::default(), &ObjectPath::from(path))
            .await
            .expect("key lookup succeeds")
    }

    /// Pruning a file must not take its decryption key with it. This catalog
    /// lists every file — the filter reaches a provider that ignores it, as the
    /// trait's default method does — so the in-memory pass prunes files whose
    /// metadata, keys included, was collected on the way past.
    /// `files_matching_keeps_keys_the_catalog_filter_left_unlisted` covers the
    /// other half, where the file never reaches the loop at all.
    #[cfg(feature = "encryption")]
    #[tokio::test]
    async fn files_matching_keeps_decryption_keys_for_pruned_files() {
        let table = fixed_table(
            vec![encrypted_fixture_file(1, (1, 10)), encrypted_fixture_file(2, (100, 110))],
            None,
        )
        .expect("table opens");

        let predicate = physical_predicate(&table, col("id").eq(lit(105_i64)));
        let matching = table.files_matching(&predicate).expect("pruning succeeds");
        assert_eq!(
            matching.len(),
            1,
            "file 1's statistics exclude the key, so it is pruned"
        );

        assert!(
            installed_decryption_properties(&table, "file-1.parquet")
                .await
                .is_some(),
            "the pruned file's key must stay installed for other readers",
        );
    }

    /// A file the catalog filter leaves unlisted must keep the key an earlier
    /// listing installed for it.
    ///
    /// Catalog-side filtering is not the same as pruning: the file never reaches
    /// the page loop, so nothing there can collect its key. Installing the keys
    /// of the listed files *in place of* the table's set would therefore strand
    /// the key of every file the mutation did not touch — including the ones the
    /// caller is holding from its own `files()` listing and is about to read
    /// through `resolve_positions`, which opens them with whatever factory is
    /// installed. Merging is what keeps those readable.
    #[cfg(feature = "encryption")]
    #[tokio::test]
    async fn files_matching_keeps_keys_the_catalog_filter_left_unlisted() {
        let table = catalog_filtering_table(
            vec![encrypted_fixture_file(1, (1, 10)), encrypted_fixture_file(2, (100, 110))],
            // Only file 2 survives the filter this predicate lowers to.
            vec![2],
        )
        .expect("table opens");

        // How a keyed mutation gets its files: an unfiltered listing first, which
        // sees the whole snapshot and installs both keys.
        assert_eq!(table.files().expect("listing succeeds").len(), 2);

        let predicate = physical_predicate(&table, col("id").eq(lit(105_i64)));
        let matching = table.files_matching(&predicate).expect("pruning succeeds");
        assert_eq!(
            matching
                .iter()
                .map(|file| file.data_file_id)
                .collect::<Vec<_>>(),
            vec![2],
            "the catalog leaves file 1 out of the listing entirely"
        );

        assert!(
            installed_decryption_properties(&table, "file-1.parquet")
                .await
                .is_some(),
            "a file the catalog never listed must keep the key an earlier listing installed",
        );
        assert!(
            installed_decryption_properties(&table, "file-2.parquet")
                .await
                .is_some(),
            "the returned file's own key must be installed",
        );
    }

    /// A second install of the same path, carrying a different key, must be the
    /// key the factory then serves.
    ///
    /// Nothing in this crate produces one: every data and delete file is named
    /// by a fresh `Uuid::new_v4()`, compaction and partitioned and streaming
    /// writes included. The guarantee is still load-bearing, because the
    /// alternative is silent and permanent — a factory answering out of its own
    /// copy of the map would hand every reader the superseded key for the rest
    /// of the table's life, with the installed set and the served set
    /// disagreeing and no way to tell from either side.
    #[cfg(feature = "encryption")]
    #[tokio::test]
    async fn installing_a_second_key_for_a_path_supersedes_the_first() {
        /// A different valid key, so the two are told apart by what the factory
        /// returns rather than by one of them failing to decode.
        const SUPERSEDED_KEY: &str = "fedcba9876543210fedcba9876543210";

        let table = fixed_table(Vec::new(), None).expect("table opens");
        let install = |key: &str| {
            table.install_encryption_keys(HashMap::from([(
                "file-1.parquet".to_string(),
                key.to_string(),
            )]));
        };

        install(SUPERSEDED_KEY);
        // The same path with a new key: `HashMap::extend` overwrites the entry
        // and leaves the length alone, so "did the length change" is not a test
        // of whether anything was installed.
        install(FIXTURE_ENCRYPTION_KEY);

        let properties = installed_decryption_properties(&table, "file-1.parquet")
            .await
            .expect("the path has a key installed");
        assert_eq!(
            properties
                .footer_key(None)
                .expect("a footer key")
                .as_slice(),
            DuckLakeEncryptionFactory::decode_key(FIXTURE_ENCRYPTION_KEY)
                .expect("the fixture key decodes")
                .as_slice(),
            "the factory must serve the key installed last, not the superseded one",
        );
    }

    /// One factory serves every page of a listing, and serves keys installed
    /// after it was handed out.
    ///
    /// Both halves matter. A reader that cloned the factory while planning
    /// page 1 must be able to open a file listed on page 50 — that is the
    /// guarantee accumulation exists for. And because the factory reads the
    /// installed map rather than a copy of it, no page rebuilds it: rebuilding
    /// per page would clone every key collected so far and make a P-page
    /// listing quadratic in P.
    #[cfg(feature = "encryption")]
    #[tokio::test]
    async fn one_factory_serves_the_keys_of_every_page() {
        let table = fixed_table(Vec::new(), None).expect("table opens");
        let install = |path: &str| {
            table.install_encryption_keys(HashMap::from([(
                path.to_string(),
                FIXTURE_ENCRYPTION_KEY.to_string(),
            )]));
        };
        let installed_factory = || {
            table
                .encryption_keys
                .factory
                .get()
                .cloned()
                .expect("an encrypted table installs a factory")
        };

        install("file-1.parquet");
        let from_first_page = installed_factory();
        install("file-2.parquet");

        assert!(
            Arc::ptr_eq(&from_first_page, &installed_factory()),
            "a later page must reuse the installed factory, not rebuild it",
        );
        assert!(
            from_first_page
                .get_file_decryption_properties(
                    &Default::default(),
                    &ObjectPath::from("file-2.parquet"),
                )
                .await
                .expect("key lookup succeeds")
                .is_some(),
            "the factory handed out on page 1 must resolve a key installed on page 2",
        );
    }

    /// A file with no recorded statistics is always kept, while exact bounds can
    /// still prune the files beside it.
    #[test]
    fn files_matching_keeps_files_without_statistics() -> Result<()> {
        let table = fixed_table(
            vec![
                fixture_file(1, None, Some((1, 10))),
                fixture_file(2, None, None),
                fixture_file(3, None, Some((200, 210))),
            ],
            None,
        )?;

        let predicate = physical_predicate(&table, col("id").eq(lit(105_i64)));

        assert_eq!(matching_ids(&table, &predicate)?, vec![2]);
        Ok(())
    }

    /// A file the catalog records as holding no rows, and — the case that matters —
    /// carrying no per-column statistics row at all.
    ///
    /// A statistics harvest failure
    /// ([`crate::stats_collect::collect_column_stats`] yields no rows) and a column
    /// added by later DDL both produce this shape.
    fn empty_file_without_statistics(data_file_id: i64) -> DuckLakeFileMetadata {
        let mut entry = fixture_file(data_file_id, None, None);
        entry.file.max_row_count = Some(0);
        entry
    }

    /// A file whose `record_count` the catalog leaves unset — what a provider that
    /// does not surface one produces. Unknown, never empty.
    fn file_with_unknown_row_count(
        data_file_id: i64,
        id_bounds: (i64, i64),
    ) -> DuckLakeFileMetadata {
        let mut entry = fixture_file(data_file_id, None, Some(id_bounds));
        entry.file.max_row_count = None;
        entry
    }

    /// A 0-row file with no statistics row of its own, alongside files whose
    /// statistics are ideal.
    ///
    /// The control is
    /// `files_matching_prunes_unpartitioned_files_by_column_statistics`: the same
    /// three row-bearing files without the empty one, same predicate, same result.
    #[test]
    fn files_matching_prunes_around_an_empty_file_without_statistics() -> Result<()> {
        let table = fixed_table(
            vec![
                fixture_file(1, None, Some((1, 10))),
                fixture_file(2, None, Some((100, 110))),
                fixture_file(3, None, Some((200, 210))),
                empty_file_without_statistics(4),
            ],
            None,
        )?;

        let predicate = physical_predicate(&table, col("id").eq(lit(105_i64)));

        assert_eq!(matching_ids(&table, &predicate)?, vec![2]);
        Ok(())
    }

    /// Only a recorded row count of exactly 0 may drop a file. A catalog that
    /// leaves `record_count` unset must never be read as "empty": that would
    /// withhold a file holding live rows, and a keyed mutation that never sees the
    /// file holding its key inserts a duplicate instead of superseding it, with no
    /// error anywhere. Pinned because the mis-implementation is a one-token slip
    /// (`max_row_count.unwrap_or(0) == 0`) that nothing else here would catch.
    ///
    /// File 2 carries the unknown count and is the only file whose bounds admit the
    /// key, so reading unknown as empty collapses this result to nothing.
    #[test]
    fn files_matching_keeps_a_file_whose_row_count_is_unknown() -> Result<()> {
        let table = fixed_table(
            vec![
                fixture_file(1, None, Some((1, 10))),
                file_with_unknown_row_count(2, (100, 110)),
                empty_file_without_statistics(3),
            ],
            None,
        )?;

        let predicate = physical_predicate(&table, col("id").eq(lit(105_i64)));

        assert_eq!(matching_ids(&table, &predicate)?, vec![2]);
        Ok(())
    }

    /// A NULL partition value yields no bound, so that file must survive a
    /// predicate on its own partition column. Exact bounds can still prune the
    /// files beside it.
    ///
    /// The control is
    /// `files_matching_prunes_a_partition_column_without_column_statistics`:
    /// files 1 and 2 alone, same predicate, returns file 1.
    #[test]
    fn files_matching_keeps_a_file_with_a_null_partition_value() -> Result<()> {
        let table = fixed_table(
            vec![
                fixture_file(1, Some(Some("10")), None),
                fixture_file(2, Some(Some("9999")), None),
                fixture_file(3, Some(None), None),
            ],
            Some(region_spec(true)),
        )?;

        let predicate = physical_predicate(&table, col("region").eq(lit(10_i64)));

        assert_eq!(matching_ids(&table, &predicate)?, vec![1, 3]);
        Ok(())
    }

    /// A partition value that does not decode to the column type yields no
    /// bound, with the same consequences as a NULL one. Deliberately kept apart
    /// from the NULL case so either mistake fails independently.
    #[test]
    fn files_matching_keeps_a_file_with_an_undecodable_partition_value() -> Result<()> {
        let table = fixed_table(
            vec![
                fixture_file(1, Some(Some("10")), None),
                fixture_file(2, Some(Some("9999")), None),
                fixture_file(3, Some(Some("not-a-region")), None),
            ],
            Some(region_spec(true)),
        )?;

        let predicate = physical_predicate(&table, col("region").eq(lit(10_i64)));

        assert_eq!(matching_ids(&table, &predicate)?, vec![1, 3]);
        Ok(())
    }

    /// A predicate on a non-partition column must never be pruned by partition
    /// bounds. Getting this wrong would drop a file that holds the key, and a
    /// keyed mutation would then insert a second copy of that key instead of
    /// superseding it — silently, with no error anywhere.
    ///
    /// `files_matching_prunes_a_partition_column_without_column_statistics` is the
    /// counterpart that proves partition bounds really are live in this fixture,
    /// so this test cannot pass merely because nothing prunes.
    #[test]
    fn files_matching_never_prunes_a_non_partition_predicate_by_partition_bounds() -> Result<()> {
        let table = fixed_table(
            vec![
                // Partition value far outside the predicate's range and no `id`
                // statistics: only a partition bound leaking onto `id` could drop it.
                fixture_file(1, Some(Some("9999")), None),
                // Same distant partition value, but `id` statistics that admit the
                // key — the file genuinely holds a matching row.
                fixture_file(2, Some(Some("9999")), Some((100, 110))),
            ],
            Some(region_spec(true)),
        )?;

        let predicate = physical_predicate(&table, col("id").eq(lit(105_i64)));

        assert_eq!(matching_ids(&table, &predicate)?, vec![1, 2]);
        Ok(())
    }

    #[test]
    fn files_matching_prunes_a_partition_column_without_column_statistics() -> Result<()> {
        let table = fixed_table(
            vec![
                fixture_file(1, Some(Some("10")), None),
                fixture_file(2, Some(Some("9999")), None),
            ],
            Some(region_spec(true)),
        )?;

        let predicate = physical_predicate(&table, col("region").eq(lit(10_i64)));

        assert_eq!(matching_ids(&table, &predicate)?, vec![1]);
        Ok(())
    }

    /// Same fixture and predicate as
    /// `files_matching_prunes_a_partition_column_without_column_statistics`, with
    /// the single difference that the spec is not prune-safe — the table has been
    /// re-partitioned, so a file's values may belong to a retired generation whose
    /// key order differs. Nothing may be dropped.
    #[test]
    fn files_matching_ignores_partition_bounds_when_the_spec_is_not_prune_safe() -> Result<()> {
        let table = fixed_table(
            vec![
                fixture_file(1, Some(Some("10")), None),
                fixture_file(2, Some(Some("9999")), None),
            ],
            Some(region_spec(false)),
        )?;

        let predicate = physical_predicate(&table, col("region").eq(lit(10_i64)));

        assert_eq!(matching_ids(&table, &predicate)?, vec![1, 2]);
        Ok(())
    }

    #[test]
    fn files_matching_applies_every_conjunct() -> Result<()> {
        let table = fixed_table(
            vec![
                fixture_file(1, Some(Some("10")), Some((100, 110))),
                // Excluded by the partition conjunct alone.
                fixture_file(2, Some(Some("9999")), Some((100, 110))),
                // Excluded by the key conjunct alone.
                fixture_file(3, Some(Some("10")), Some((1, 10))),
            ],
            Some(region_spec(true)),
        )?;

        let predicate = physical_predicate(
            &table,
            col("id")
                .eq(lit(105_i64))
                .and(col("region").eq(lit(10_i64))),
        );

        assert_eq!(matching_ids(&table, &predicate)?, vec![1]);
        Ok(())
    }

    #[test]
    fn files_matching_returns_every_file_for_a_trivially_true_predicate() -> Result<()> {
        let table = fixed_table(
            vec![
                fixture_file(1, None, Some((1, 10))),
                fixture_file(2, None, Some((100, 110))),
                fixture_file(3, None, None),
            ],
            None,
        )?;

        let predicate = physical_predicate(&table, lit(true));

        assert_eq!(matching_ids(&table, &predicate)?, vec![1, 2, 3]);
        Ok(())
    }

    /// A million-file table read in bounded pages, with one match in the first
    /// page and one in the last: a result assembled from a single page, or from
    /// an eager whole-table file read, cannot produce both.
    #[test]
    fn files_matching_prunes_across_every_metadata_page() -> Result<()> {
        let provider = Arc::new(LazyMillionFileProvider::default());
        let table = DuckLakeTable::new(
            1,
            "events",
            provider.clone(),
            1,
            Arc::new(ObjectStoreUrl::parse("memory://").unwrap()),
            String::new(),
        )?;

        let predicate = physical_predicate(
            &table,
            col("id").eq(lit(5_i64)).or(col("id").eq(lit(999_999_i64))),
        );

        assert_eq!(matching_ids(&table, &predicate)?, vec![5, 999_999]);
        assert!(provider.page_calls.load(Ordering::Relaxed) > 1);
        assert_eq!(provider.eager_file_reads.load(Ordering::Relaxed), 0);
        Ok(())
    }

    #[test]
    fn summary_bounds_with_live_deletes_remain_inexact() -> Result<()> {
        let columns =
            vec![DuckLakeTableColumn::new(1, "id".to_string(), "integer".to_string(), false)];
        let schema = build_arrow_schema(&columns)?;
        let (statistics, _) = build_datafusion_statistics(
            &schema,
            &columns,
            &[],
            DuckLakeStatistics {
                columns: vec![DuckLakeTableColumnStatistics {
                    column_id: 1,
                    contains_null: Some(false),
                    min_value: Some("0".to_string()),
                    max_value: Some("9".to_string()),
                    contains_nan: None,
                    column_size_bytes: Some(40),
                    bounds_are_exact: false,
                }],
                ..Default::default()
            },
            true,
            false,
        );

        let column = &statistics.column_statistics[0];
        assert_eq!(
            column.min_value,
            Precision::Inexact(ScalarValue::Int32(Some(0)))
        );
        assert_eq!(
            column.max_value,
            Precision::Inexact(ScalarValue::Int32(Some(9)))
        );
        assert_eq!(column.byte_size, Precision::Inexact(40));
        Ok(())
    }

    #[test]
    fn float_file_max_gated_by_contains_nan() -> Result<()> {
        let columns =
            vec![DuckLakeTableColumn::new(1, "x".to_string(), "double".to_string(), false)];
        let schema = build_arrow_schema(&columns)?;
        let mut file =
            DuckLakeTableFile::new(DuckLakeFileData::new("f.parquet".to_string(), true, 1));
        file.data_file_id = 7;

        for (contains_nan, max_usable) in [(None, false), (Some(true), false), (Some(false), true)]
        {
            let (table_stats, file_stats) = build_datafusion_statistics(
                &schema,
                &columns,
                std::slice::from_ref(&file),
                DuckLakeStatistics {
                    files: vec![DuckLakeFileColumnStatistics {
                        data_file_id: 7,
                        column_id: 1,
                        column_size_bytes: Some(16),
                        value_count: Some(2),
                        null_count: Some(0),
                        min_value: Some("1.0".to_string()),
                        max_value: Some("2.0".to_string()),
                        contains_nan,
                    }],
                    ..Default::default()
                },
                false,
                true,
            );

            // Neither bound survives an unknown/positive NaN state: DataFusion
            // orders floats with `total_cmp`, under which negative NaN sits
            // below every value (below -Infinity included), so a recorded min is
            // no more trustworthy than a recorded max. `contains_nan` does not
            // record the sign, so both must go.
            let per_file = &file_stats[&7].column_statistics[0];
            let table_col = &table_stats.column_statistics[0];
            let expected_min = if contains_nan == Some(false) {
                Precision::Exact(ScalarValue::Float64(Some(1.0)))
            } else {
                Precision::Absent
            };
            assert_eq!(
                per_file.min_value, expected_min,
                "contains_nan={contains_nan:?}"
            );
            assert_eq!(
                table_col.min_value, expected_min,
                "contains_nan={contains_nan:?}"
            );

            let expected_max = if max_usable {
                Precision::Exact(ScalarValue::Float64(Some(2.0)))
            } else {
                Precision::Absent
            };
            assert_eq!(
                per_file.max_value, expected_max,
                "contains_nan={contains_nan:?}"
            );
            assert_eq!(
                table_col.max_value, expected_max,
                "contains_nan={contains_nan:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn float_rollup_max_gated_by_contains_nan() -> Result<()> {
        let columns =
            vec![DuckLakeTableColumn::new(1, "x".to_string(), "double".to_string(), false)];
        let schema = build_arrow_schema(&columns)?;

        for (contains_nan, max_usable) in [(None, false), (Some(true), false), (Some(false), true)]
        {
            let (statistics, _) = build_datafusion_statistics(
                &schema,
                &columns,
                &[],
                DuckLakeStatistics {
                    columns: vec![DuckLakeTableColumnStatistics {
                        column_id: 1,
                        contains_null: Some(false),
                        min_value: Some("1.0".to_string()),
                        max_value: Some("2.0".to_string()),
                        contains_nan,
                        column_size_bytes: Some(16),
                        bounds_are_exact: true,
                    }],
                    ..Default::default()
                },
                true,
                false,
            );

            let column = &statistics.column_statistics[0];
            // Both bounds are gated: negative NaN sits below a recorded min just
            // as positive NaN sits above a recorded max, and `contains_nan`
            // does not record the sign. Table-wide bounds only widen while the
            // table's files stay live, so a usable bound is inexact.
            let expected_min = if max_usable {
                Precision::Inexact(ScalarValue::Float64(Some(1.0)))
            } else {
                Precision::Absent
            };
            assert_eq!(
                column.min_value, expected_min,
                "contains_nan={contains_nan:?}"
            );
            let expected_max = if max_usable {
                Precision::Inexact(ScalarValue::Float64(Some(2.0)))
            } else {
                Precision::Absent
            };
            assert_eq!(
                column.max_value, expected_max,
                "contains_nan={contains_nan:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn float_table_aggregate_max_needs_all_files_nan_free() -> Result<()> {
        let columns =
            vec![DuckLakeTableColumn::new(1, "x".to_string(), "double".to_string(), false)];
        let schema = build_arrow_schema(&columns)?;
        let mut file_a =
            DuckLakeTableFile::new(DuckLakeFileData::new("a.parquet".to_string(), true, 1));
        file_a.data_file_id = 1;
        let mut file_b =
            DuckLakeTableFile::new(DuckLakeFileData::new("b.parquet".to_string(), true, 1));
        file_b.data_file_id = 2;
        let table_files = vec![file_a, file_b];

        let stat =
            |data_file_id, min: &str, max: &str, contains_nan| DuckLakeFileColumnStatistics {
                data_file_id,
                column_id: 1,
                column_size_bytes: Some(16),
                value_count: Some(2),
                null_count: Some(0),
                min_value: Some(min.to_string()),
                max_value: Some(max.to_string()),
                contains_nan,
            };
        let build = |nan_b| {
            build_datafusion_statistics(
                &schema,
                &columns,
                &table_files,
                DuckLakeStatistics {
                    files: vec![stat(1, "1.0", "2.0", Some(false)), stat(2, "0.5", "3.0", nan_b)],
                    ..Default::default()
                },
                false,
                true,
            )
            .0
        };

        // Both files known NaN-free: bounds fold across the files.
        let statistics = build(Some(false));
        assert_eq!(
            statistics.column_statistics[0].min_value,
            Precision::Exact(ScalarValue::Float64(Some(0.5)))
        );
        assert_eq!(
            statistics.column_statistics[0].max_value,
            Precision::Exact(ScalarValue::Float64(Some(3.0)))
        );

        // One file NaN-unknown: NEITHER of its bounds is trusted, so both
        // aggregates degrade to unknown. A negative NaN in that file would sit
        // below the folded min exactly as a positive one would sit above the
        // folded max.
        let statistics = build(None);
        assert_eq!(statistics.column_statistics[0].min_value, Precision::Absent);
        assert_eq!(statistics.column_statistics[0].max_value, Precision::Absent);
        Ok(())
    }

    #[test]
    fn test_validated_file_size_positive() {
        assert_eq!(validated_file_size(0, "test.parquet").unwrap(), 0);
        assert_eq!(validated_file_size(1024, "test.parquet").unwrap(), 1024);
        assert_eq!(
            validated_file_size(i64::MAX, "test.parquet").unwrap(),
            i64::MAX as u64
        );
    }

    #[test]
    fn test_validated_file_size_negative() {
        let err = validated_file_size(-1, "data/test.parquet").unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("-1"),
            "Error should contain the negative value: {}",
            msg
        );
        assert!(
            msg.contains("data/test.parquet"),
            "Error should contain the file path: {}",
            msg
        );
    }

    #[test]
    fn test_validated_file_size_large_negative() {
        let err = validated_file_size(i64::MIN, "bad.parquet").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("bad.parquet"));
        assert!(msg.contains(&i64::MIN.to_string()));
    }

    #[test]
    fn test_validated_record_count_positive() {
        assert_eq!(validated_record_count(0, "test.parquet").unwrap(), 0);
        assert_eq!(validated_record_count(100, "test.parquet").unwrap(), 100);
        assert_eq!(
            validated_record_count(i64::MAX, "test.parquet").unwrap(),
            i64::MAX as u64
        );
    }

    #[test]
    fn test_validated_record_count_negative() {
        let err = validated_record_count(-1, "data/test.parquet").unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("-1"),
            "Error should contain the negative value: {}",
            msg
        );
        assert!(
            msg.contains("data/test.parquet"),
            "Error should contain the file path: {}",
            msg
        );
        assert!(
            msg.contains("record_count"),
            "Error should mention record_count: {}",
            msg
        );
    }

    #[test]
    fn test_validated_record_count_large_negative() {
        let err = validated_record_count(i64::MIN, "bad.parquet").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("bad.parquet"));
        assert!(msg.contains(&i64::MIN.to_string()));
    }

    #[test]
    fn a_zoned_bound_without_an_offset_is_unknown() {
        for (bound, names) in [
            ("2020-06-15 12:00:00", false),
            ("2020-06-15T12:00:00.5", false),
            ("2020-06-15", false),
            ("0044-03-15 (BC) 00:00:00", false),
            ("2020-06-15 12:00:00+00", true),
            ("2020-06-15 12:00:00-05:30", true),
            ("2020-06-15T12:00:00Z", true),
            ("0044-03-15 (BC) 00:00:00+00", true),
            ("1592222400000000000", true),
        ] {
            assert_eq!(zoned_bound_names_its_instant(bound), names, "{bound}");
        }
    }

    #[test]
    fn test_parse_ducklake_statistic_encodings() {
        let boolean = DuckLakeTableColumn::new(1, "flag".to_string(), "boolean".to_string(), true);
        assert_eq!(
            parse_statistic_scalar("1", &boolean, &DataType::Boolean),
            Some(ScalarValue::Boolean(Some(true)))
        );
        assert_eq!(
            parse_statistic_scalar("FALSE", &boolean, &DataType::Boolean),
            Some(ScalarValue::Boolean(Some(false)))
        );

        let blob = DuckLakeTableColumn::new(2, "bytes".to_string(), "blob".to_string(), true);
        assert_eq!(
            parse_statistic_scalar("68656C6C6F", &blob, &DataType::BinaryView),
            Some(ScalarValue::BinaryView(Some(b"hello".to_vec())))
        );
        assert_eq!(
            parse_statistic_scalar("\\x68656C6C6F", &blob, &DataType::BinaryView),
            Some(ScalarValue::BinaryView(Some(b"hello".to_vec())))
        );

        let uuid = DuckLakeTableColumn::new(3, "id".to_string(), "uuid".to_string(), true);
        assert_eq!(
            parse_statistic_scalar(
                "550e8400-e29b-41d4-a716-446655440000",
                &uuid,
                &DataType::FixedSizeBinary(16),
            ),
            Some(ScalarValue::FixedSizeBinary(
                16,
                Some(vec![
                    0x55, 0x0e, 0x84, 0x00, 0xe2, 0x9b, 0x41, 0xd4, 0xa7, 0x16, 0x44, 0x66, 0x55,
                    0x44, 0x00, 0x00,
                ]),
            ))
        );

        let decimal =
            DuckLakeTableColumn::new(4, "amount".to_string(), "decimal(10,2)".to_string(), true);
        assert_eq!(
            parse_statistic_scalar("123.45", &decimal, &DataType::Decimal128(10, 2)),
            Some(ScalarValue::Decimal128(Some(12_345), 10, 2))
        );
    }

    #[test]
    fn expression_column_default_does_not_block_table_reads() {
        let column =
            DuckLakeTableColumn::new(1, "created_at".to_string(), "timestamp".to_string(), false)
                .with_defaults(
                    None,
                    Some("current_timestamp".to_string()),
                    Some("expression".to_string()),
                    Some("duckdb".to_string()),
                );

        assert!(validate_column_defaults(&[column]).unwrap().is_empty());
    }

    #[test]
    fn null_default_sentinel_does_not_create_an_operational_default() {
        let column = DuckLakeTableColumn::new(1, "id".to_string(), "int32".to_string(), false)
            .with_defaults(
                None,
                Some("NULL".to_string()),
                Some("literal".to_string()),
                Some("duckdb".to_string()),
            );

        assert!(column.default_value.is_none());
        assert!(validate_column_defaults(&[column]).unwrap().is_empty());
    }

    // `sort_ordering_for` is `#[cfg(feature = "write")]`, so the test that exercises
    // it needs the same gate — otherwise a read-only feature combination fails to
    // compile the test target.
    #[cfg(feature = "write")]
    #[test]
    fn sort_ordering_plans_expression_sort_key() {
        let schema = Schema::new(vec![Field::new("id", DataType::Int64, false)]);
        let spec = |expression: &str| crate::sort::SortSpec {
            sort_id: 9,
            fields: vec![crate::sort::SortField {
                sort_key_index: 0,
                expression: expression.to_string(),
                dialect: crate::sort::DUCKDB_DIALECT.to_string(),
                direction: crate::sort::SortDirection::Asc,
                null_order: crate::sort::NullOrder::NullsLast,
            }],
        };

        let ordering = sort_ordering_for(&schema, Some(&spec("id % 7")))
            .unwrap()
            .unwrap();
        assert_eq!(ordering.len(), 1);
        let err = sort_ordering_for(&schema, Some(&spec("missing + 1"))).unwrap_err();
        assert!(err.to_string().contains("missing"), "{err}");
    }

    // --- the DuckLake scan attaches the footer metadata cache ---

    /// Real parquet bytes for a single row group matching `fixed_table`'s
    /// `id`/`region` (Int64, Int64) schema, so a scan can actually read a
    /// footer instead of only exercising catalog-side planning.
    fn footer_cache_fixture_bytes() -> Vec<u8> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("region", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from((0..10).collect::<Vec<i64>>())) as ArrayRef,
                Arc::new(Int64Array::from(vec![1i64; 10])) as ArrayRef,
            ],
        )
        .expect("build fixture batch");
        let mut buf = Vec::new();
        {
            let mut writer =
                parquet::arrow::ArrowWriter::try_new(&mut buf, schema, None).expect("open writer");
            writer.write(&batch).expect("write batch");
            writer.close().expect("close writer");
        }
        buf
    }

    /// An `ObjectStore` wrapper that counts range reads whose end lands
    /// exactly on `file_len` — the footer/page-index suffix a cold
    /// `DFParquetMetadata::fetch_metadata_from_store` fetches
    /// (`datafusion-datasource-parquet`'s `metadata.rs`), which is the read a
    /// warm [`CachedParquetFileReaderFactory`] must not repeat. Covers every
    /// method a footer fetch could arrive through: `get_ranges` directly
    /// (`DFParquetMetadata`'s own call, and the only one this crate's footer
    /// reads use, since both the scan and `read_parquet_footer_facts` route
    /// through it), `get_opts` (a single bounded range there would
    /// also qualify), and `get_range`, whose `ObjectStoreExt` default
    /// implementation calls `get_opts` on `self` and so is covered by the
    /// same override. Delegates every other `ObjectStore` method to `inner`
    /// untouched.
    #[derive(Debug)]
    struct FooterCountingStore {
        inner: Arc<dyn object_store::ObjectStore>,
        file_len: u64,
        footer_reads: AtomicUsize,
        range_reads: AtomicUsize,
    }

    impl FooterCountingStore {
        fn new(inner: Arc<dyn object_store::ObjectStore>, file_len: u64) -> Self {
            Self {
                inner,
                file_len,
                footer_reads: AtomicUsize::new(0),
                range_reads: AtomicUsize::new(0),
            }
        }

        fn footer_reads(&self) -> usize {
            self.footer_reads.load(Ordering::SeqCst)
        }

        /// Every ranged read, wherever in the file it lands.
        fn range_reads(&self) -> usize {
            self.range_reads.load(Ordering::SeqCst)
        }

        fn count_footer_ranges(&self, ranges: &[std::ops::Range<u64>]) {
            self.range_reads.fetch_add(ranges.len(), Ordering::SeqCst);
            for range in ranges {
                if range.end == self.file_len {
                    self.footer_reads.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
    }

    impl std::fmt::Display for FooterCountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FooterCountingStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for FooterCountingStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            // Not exercised by `DFParquetMetadata` today (it always calls
            // `get_ranges` below, cold or warm, execution-time or plan-time —
            // see the struct doc), but counted for completeness: `get_range`
            // (built on this) and any future reader that fetches the footer
            // as a single `get_opts` range would otherwise go uncounted.
            if options.range.is_some() {
                self.range_reads.fetch_add(1, Ordering::SeqCst);
            }
            if let Some(range) = &options.range
                && let Ok(resolved) = range.as_range(self.file_len)
                && resolved.end == self.file_len
            {
                self.footer_reads.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &ObjectPath,
            ranges: &[std::ops::Range<u64>],
        ) -> object_store::Result<Vec<bytes::Bytes>> {
            self.count_footer_ranges(ranges);
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectPath>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    /// `create_parquet_source` must attach a [`CachedParquetFileReaderFactory`]
    /// — reading through `state`'s shared file-metadata cache — rather than
    /// leaving DataFusion to fall back to the uncached
    /// `DefaultParquetFileReaderFactory`. Builds a real
    /// `DataSourceExec`/`FileScanConfig` scan plan, exactly as a caller of
    /// `create_parquet_source` does, and downcasts down to the `ParquetSource`
    /// to inspect the attached factory.
    // Reads the table's object-store URL, which is only compiled with `write`.
    #[cfg(feature = "write")]
    #[tokio::test]
    async fn ducklake_scan_attaches_the_cached_parquet_reader_factory() -> Result<()> {
        let table = fixed_table(vec![], None)?;

        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let store_url = url::Url::parse(table.object_store_url().as_str()).expect("valid url");
        let ctx = SessionContext::new();
        ctx.runtime_env().register_object_store(&store_url, store);
        let state = ctx.state();

        let source = table.create_parquet_source(&state, Arc::clone(&table.physical_schema))?;
        let plan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
            table
                .scan_config_builder(Arc::new(source))
                .with_file_group(FileGroup::new(vec![]))
                .build(),
        );

        let found_source = plan
            .downcast_ref::<DataSourceExec>()
            .and_then(|exec| exec.data_source().downcast_ref::<FileScanConfig>())
            .and_then(|config| config.file_source().downcast_ref::<ParquetSource>())
            .expect("plan is a DataSourceExec wrapping a parquet FileScanConfig");

        let factory = found_source
            .parquet_file_reader_factory()
            .expect("a query-time ParquetSource must attach a reader factory");
        let debug = format!("{factory:?}");
        assert!(
            debug.contains("CachedParquetFileReaderFactory"),
            "expected the metadata-cache-backed reader factory, got: {debug}",
        );

        Ok(())
    }

    /// End-to-end: scanning the same file twice on one `SessionContext` must
    /// issue the footer/page-index read only on the cold run. The warm run's
    /// `ParquetSource` reads through the same `RuntimeEnv` file-metadata cache
    /// the cold run just populated, so it performs zero range reads
    /// whose end lands on the file's length.
    // Reads the table's object-store URL, which is only compiled with `write`.
    #[cfg(feature = "write")]
    #[tokio::test]
    async fn ducklake_parquet_source_reuses_cached_footer_metadata_across_scans() -> Result<()> {
        let table = fixed_table(vec![], None)?;

        let bytes = footer_cache_fixture_bytes();
        let file_len = bytes.len() as u64;

        let inner: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let object_path = ObjectPath::from("footer-cache.parquet");
        inner
            .put(&object_path, bytes.into())
            .await
            .expect("seed the fixture file");
        let counting = Arc::new(FooterCountingStore::new(inner, file_len));

        let store_url = url::Url::parse(table.object_store_url().as_str()).expect("valid url");
        let ctx = SessionContext::new();
        ctx.runtime_env()
            .register_object_store(&store_url, Arc::clone(&counting) as Arc<dyn ObjectStore>);
        let state = ctx.state();

        let build_plan = |state: &datafusion::execution::SessionState| -> DataFusionResult<Arc<dyn ExecutionPlan>> {
            let source = table.create_parquet_source(state, Arc::clone(&table.physical_schema))?;
            let pf = PartitionedFile::new("footer-cache.parquet", file_len);
            Ok(DataSourceExec::from_data_source(
                table
                    .scan_config_builder(Arc::new(source))
                    .with_file_group(FileGroup::new(vec![pf]))
                    .build(),
            ))
        };

        let plan1 = build_plan(&state)?;
        let batches1 = datafusion::physical_plan::collect(plan1, state.task_ctx())
            .await
            .expect("first scan executes");
        assert_eq!(
            batches1.iter().map(|b| b.num_rows()).sum::<usize>(),
            10,
            "sanity: the fixture file's rows come back"
        );
        let footer_reads_after_cold_scan = counting.footer_reads();
        assert!(
            footer_reads_after_cold_scan >= 1,
            "the cold scan must read the footer at least once"
        );

        let plan2 = build_plan(&state)?;
        let batches2 = datafusion::physical_plan::collect(plan2, state.task_ctx())
            .await
            .expect("second scan executes");
        assert_eq!(batches2.iter().map(|b| b.num_rows()).sum::<usize>(), 10);

        assert_eq!(
            counting.footer_reads(),
            footer_reads_after_cold_scan,
            "a warm scan must issue zero additional footer reads once the reader factory \
             shares the session's metadata cache",
        );

        Ok(())
    }

    /// A cold plan-time footer read given the catalog's `footer_size` fetches the
    /// footer in one ranged read, whether or not the recorded value counts the
    /// 8-byte tail. Without it the reader first probes the 8-byte
    /// length suffix, so the same read costs one extra round trip per file.
    #[tokio::test]
    async fn footer_facts_use_the_catalog_footer_size_as_the_size_hint() -> Result<()> {
        let bytes = footer_cache_fixture_bytes();
        let file_len = bytes.len() as u64;
        let len_bytes: [u8; 4] = bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap();
        // The footer size DuckLake records: the thrift metadata length alone.
        let footer_size = i64::from(u32::from_le_bytes(len_bytes));

        let cold_reads = |footer_size: Option<i64>| {
            let bytes = bytes.clone();
            async move {
                let inner: Arc<dyn object_store::ObjectStore> =
                    Arc::new(object_store::memory::InMemory::new());
                let path = ObjectPath::from("footer-hint.parquet");
                inner
                    .put(&path, bytes.into())
                    .await
                    .expect("seed the fixture file");
                let counting = Arc::new(FooterCountingStore::new(inner, file_len));
                let store_url = ObjectStoreUrl::parse("memory://").unwrap();
                // A fresh context each time, so the metadata cache starts cold.
                let ctx = SessionContext::new();
                ctx.runtime_env().register_object_store(
                    store_url.as_ref(),
                    Arc::clone(&counting) as Arc<dyn object_store::ObjectStore>,
                );
                let facts = read_parquet_footer_facts(
                    &ctx.state(),
                    &store_url,
                    "footer-hint.parquet",
                    Some(file_len as i64),
                    footer_size,
                    None,
                )
                .await
                .expect("footer read succeeds");
                assert_eq!(facts.row_group_count, 1);
                counting.range_reads()
            }
        };

        let unhinted = cold_reads(None).await;
        let hinted = cold_reads(Some(footer_size)).await;
        // A recorded value that already counts the 8-byte tail over-fetches
        // rather than falling back to a second read.
        let hinted_with_tail = cold_reads(Some(footer_size + 8)).await;
        assert_eq!(hinted_with_tail, hinted);
        assert_eq!(
            hinted + 1,
            unhinted,
            "the footer-size hint must save exactly the length probe \
             (hinted {hinted} reads, unhinted {unhinted})"
        );

        Ok(())
    }

    // --- embedded `rowid` position guesses ---

    /// Parquet metadata, page index included, of a file whose only column is
    /// the embedded `rowid`, written as `row_groups`, each `pages` of
    /// `PAGE` rows.
    fn embedded_row_id_metadata(row_groups: &[&[&[Option<i64>]]]) -> ParquetMetaData {
        use datafusion::parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};
        use datafusion::parquet::file::properties::WriterProperties;
        const PAGE: usize = 4;
        let schema = Arc::new(Schema::new(vec![
            Field::new("_ducklake_internal_row_id", DataType::Int64, true)
                .with_metadata(parquet_field_id_metadata(ROW_ID_PARQUET_FIELD_ID)),
        ]));
        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(PAGE)
            .set_write_batch_size(PAGE)
            .set_dictionary_enabled(false)
            .build();
        let mut buf = Vec::new();
        {
            let mut writer =
                parquet::arrow::ArrowWriter::try_new(&mut buf, Arc::clone(&schema), Some(props))
                    .expect("open writer");
            for pages in row_groups {
                for page in *pages {
                    assert_eq!(page.len(), PAGE);
                    let batch = RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![Arc::new(Int64Array::from(page.to_vec())) as ArrayRef],
                    )
                    .expect("build batch");
                    writer.write(&batch).expect("write batch");
                }
                writer.flush().expect("end row group");
            }
            writer.close().expect("close writer");
        }
        ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Required)
            .parse_and_finish(&bytes::Bytes::from(buf))
            .expect("read metadata")
    }

    /// A page guesses each id's position from its bounds only when they span
    /// exactly its rows and it holds no NULL, counting rows from the file's
    /// start across row groups. A page whose ids are permuted still guesses:
    /// its statistics cannot show the order, which is why a guess is only
    /// checked against where the row is found. Guards against a guess from a
    /// page with gaps or NULLs, and against positions counted from the row
    /// group's start.
    #[test]
    fn embedded_row_id_guesses_follow_gapless_pages() {
        let metadata = embedded_row_id_metadata(&[
            &[&[Some(10), Some(11), Some(12), Some(13)], &[Some(20), Some(22), Some(23), Some(24)]],
            &[&[Some(33), Some(32), Some(31), Some(30)], &[Some(40), None, Some(42), Some(43)]],
        ]);
        let pages = metadata.page_index().expect("a page index");
        assert_eq!(metadata.num_row_groups(), 2, "two row groups");
        assert!((0..2).all(|row_group| {
            pages
                .offset_index(row_group, 0)
                .expect("an offset index")
                .page_locations()
                .len()
                == 2
        }));

        let guesses = embedded_row_id_guesses(&metadata, &[9, 10, 13, 14, 20, 22, 30, 33, 42]);

        assert_eq!(
            guesses,
            HashMap::from([(10, 0), (13, 3), (30, 8), (33, 11)])
        );
    }

    /// A file without a page index, or without an embedded `rowid` column,
    /// guesses nothing.
    #[test]
    fn embedded_row_id_guesses_need_a_page_index() {
        use datafusion::parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};
        let bytes = bytes::Bytes::from(footer_cache_fixture_bytes());
        let no_rowid = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Required)
            .parse_and_finish(&bytes)
            .expect("read metadata");
        assert!(embedded_row_id_guesses(&no_rowid, &[0, 1, 2]).is_empty());

        let with_index = embedded_row_id_metadata(&[&[&[Some(0), Some(1), Some(2), Some(3)]]]);
        let without_index = ParquetMetaData::new(
            with_index.file_metadata().clone(),
            with_index.row_groups().to_vec(),
        );
        assert_eq!(
            embedded_row_id_guesses(&with_index, &[1]),
            HashMap::from([(1, 1)])
        );
        assert!(embedded_row_id_guesses(&without_index, &[1]).is_empty());
    }
}
