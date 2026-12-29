//! Metadata writer trait and common types for DuckLake catalog writes.
//!
//! This module provides the `MetadataWriter` trait for writing metadata to DuckLake catalogs,
//! along with helper types for column definitions and data file registration.

use crate::metadata_provider::{TagObjectType, TagTarget, snapshot_change_tokens};
use crate::path_resolver::resolve_path;
use crate::types::{arrow_to_ducklake_type, ducklake_to_arrow_type};
use crate::{DuckLakeError, Result};
use arrow::array::{Array, FixedSizeBinaryArray};
use arrow::datatypes::{DataType, Schema as ArrowSchema};
use arrow::record_batch::RecordBatch;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

/// Maximum allowed length for catalog entity names (schemas, tables, columns).
pub const MAX_NAME_LENGTH: usize = 1024;

/// A directory path as DuckLake stores it: `data_path`, schema paths, and table
/// paths end in `/` because readers concatenate the hierarchy without adding
/// separators.
pub(crate) fn directory_path(path: &str) -> String {
    if path.ends_with('/') {
        path.to_string()
    } else {
        format!("{path}/")
    }
}

/// A live schema's stored `path` and `path_is_relative`, and those of its
/// table of a name when one is live, as `get_table_directory` reads them.
pub(crate) type StoredTablePaths = (String, Option<bool>, Option<String>, Option<bool>);

/// The directory of a table's files, as readers resolve it: the table's stored
/// `path` under its schema's under `data_path`, each relative to the directory
/// above unless stored absolute.
pub(crate) fn table_directory(
    data_path: &str,
    (schema_path, schema_path_is_relative): (&str, bool),
    (table_path, table_path_is_relative): (&str, bool),
) -> Result<String> {
    let schema_directory = resolve_path(data_path, schema_path, schema_path_is_relative)?;
    resolve_path(&schema_directory, table_path, table_path_is_relative)
}

/// What a commit finds of the id `begin_write_transaction` reserved for a
/// table, when no live table has the table's name.
pub(crate) struct ReservedTableId {
    /// A row of the id has the table's name: the table existed at the setup,
    /// and another transaction dropped or renamed it since.
    pub(crate) renamed: bool,
    /// Another schema, table, view, partition, sort or macro has the id:
    /// official DuckDB, or a release before 0.10, allocated it since the setup.
    pub(crate) taken: bool,
    /// The snapshot the setup saw was expired since, so a table that existed
    /// then may have been dropped and expired, leaving no row of the id.
    pub(crate) base_expired: bool,
    /// The committing writer's setup reserved the id for a table that did not
    /// exist then ([`ReservedTables`]), so no table of the id was dropped
    /// since, expired base or not.
    pub(crate) reserved_at_setup: bool,
}

/// The table ids a writer's `begin_write_transaction` reserved for tables that
/// did not exist yet, until their commit takes them. Only the writer that made
/// a setup knows whether its table existed then, which an expired base hides
/// from the catalog.
#[derive(Debug, Clone, Default)]
pub(crate) struct ReservedTables(Arc<std::sync::Mutex<HashSet<i64>>>);

impl ReservedTables {
    /// Remember `table_id`, reserved for a table that does not exist yet.
    pub(crate) fn insert(&self, table_id: i64) {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(table_id);
    }

    /// Whether this writer reserved `table_id` for a new table, forgetting it:
    /// a commit takes a setup's id once, and a later write to the table finds
    /// it live.
    pub(crate) fn take(&self, table_id: i64) -> bool {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&table_id)
    }
}

/// The [`ReservedTableId`] of an id another transaction took for a table of
/// the same name, which a commit finds live under the name.
pub(crate) fn reserved_id_taken() -> ReservedTableId {
    ReservedTableId {
        renamed: false,
        taken: true,
        base_expired: false,
        reserved_at_setup: false,
    }
}

/// Refuse a commit that would insert the row of `schema_name.table_name` under
/// an id that changed hands since the setup, as official DuckLake refuses to
/// commit a create of a name or id another transaction took. An expired base
/// matters only to an `Append` of a table that existed at its setup, which
/// could bring back a table dropped meanwhile: a `Replace` that recreates a
/// dropped table is a create, and so is a write whose setup reserved the id.
pub(crate) fn refuse_changed_table_id(
    reserved: &ReservedTableId,
    mode: WriteMode,
    schema_name: &str,
    table_name: &str,
) -> Result<()> {
    let table = quote_snapshot_table(schema_name, table_name);
    let conflict = if reserved.renamed {
        format!("table {table} was dropped or renamed by another transaction")
    } else if reserved.taken {
        format!("the id reserved for table {table} was taken by another transaction")
    } else if reserved.base_expired && mode == WriteMode::Append && !reserved.reserved_at_setup {
        format!(
            "table {table} may have been dropped by another transaction: the snapshot this \
             write began on was expired"
        )
    } else {
        return Ok(());
    };
    Err(DuckLakeError::Conflict(format!(
        "{conflict}; retry the write"
    )))
}

/// The table or index a `CREATE ... IF NOT EXISTS <name>` statement creates.
#[cfg(feature = "write-postgres")]
pub(crate) fn created_name(ddl: &str) -> &str {
    ddl.split("IF NOT EXISTS")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .map_or("", |name| name.trim_end_matches('('))
}

/// Validate a catalog entity name (schema, table, or column).
///
/// Rejects names that are:
/// - Empty or whitespace-only
/// - Contain ASCII control characters (0x00-0x1F, 0x7F)
/// - Exceed [`MAX_NAME_LENGTH`] characters
pub fn validate_name(name: &str, kind: &str) -> Result<()> {
    if name.trim().is_empty() {
        return Err(DuckLakeError::InvalidConfig(format!(
            "{kind} name cannot be empty or whitespace-only"
        )));
    }
    if let Some(pos) = name.find(|c: char| c.is_ascii_control()) {
        let byte = name.as_bytes()[pos];
        return Err(DuckLakeError::InvalidConfig(format!(
            "{kind} name contains control character 0x{byte:02X} at position {pos}"
        )));
    }
    if name.len() > MAX_NAME_LENGTH {
        return Err(DuckLakeError::InvalidConfig(format!(
            "{kind} name exceeds maximum length of {MAX_NAME_LENGTH} characters (got {})",
            name.len()
        )));
    }
    Ok(())
}

/// Write mode for table operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteMode {
    /// Drop existing data and replace with new data
    Replace,
    /// Keep existing data and append new records
    Append,
}

/// `value` as official's `ducklake_set_option` stores option `key`
/// (`ducklake_set_option.cpp`), or official's error for a value it refuses.
/// Every value arrives as text and is cast as official casts the literal:
///
/// - `sort_on_insert`, `auto_compact`, `per_thread_output`,
///   `write_deletion_vectors`, `hive_file_pattern`, `require_commit_message`:
///   cast to `BOOLEAN` (`'T'`, `'yes'`, `'1'` are true; `'2'` fails), stored as
///   `true` or `false`.
/// - `parquet_compression`: checked against official's codecs, lowercased.
/// - `parquet_version`: stored as `V1` or `V2`.
/// - `parquet_compression_level`: cast to `BIGINT` (`'1.5'` is `2`), checked
///   against the ZSTD range `[-131072, 22]`.
/// - `parquet_row_group_size`, `data_inlining_row_limit`: cast to `UBIGINT`
///   (`'1.5'` is `2`; a negative value fails). `parquet_row_group_size` also
///   refuses `0`.
/// - `target_file_size`, `parquet_row_group_size_bytes`: parsed as DuckDB
///   memory limits (`'512MB'`; a bare number has no unit and fails), stored in
///   bytes. `parquet_row_group_size_bytes` also refuses `0` and an unlimited
///   size (`'-1'`, `'none'`).
/// - `rewrite_delete_threshold`: cast to `DOUBLE`, checked to lie in `[0, 1]`
///   (a NaN does not), stored as C++'s `std::to_string` prints it
///   (`0.500000`).
/// - `delete_older_than`, `expire_older_than`: checked to be empty or an
///   interval that does not reach back before the year 1.
///
/// A key official does not know is refused, as official refuses it
/// (`Unsupported option <key>`).
pub(crate) fn normalize_setting_value(key: &str, value: &str) -> Result<String> {
    use crate::duckdb_cast::{
        double_to_std_string, parse_memory_limit, varchar_to_bigint, varchar_to_boolean,
        varchar_to_double, varchar_to_ubigint,
    };
    let invalid = |message: String| DuckLakeError::InvalidConfig(message);
    let ubigint = || {
        varchar_to_ubigint(value).ok_or_else(|| {
            invalid(format!(
                "Failed to cast value: Could not convert string '{value}' to UINT64"
            ))
        })
    };
    let memory_limit = || parse_memory_limit(value).map_err(invalid);
    let key = key.to_ascii_lowercase();
    Ok(match key.as_str() {
        "parquet_compression" => {
            const CODECS: [&str; 7] =
                ["uncompressed", "snappy", "gzip", "zstd", "brotli", "lz4", "lz4_raw"];
            if !CODECS.iter().any(|codec| codec.eq_ignore_ascii_case(value)) {
                return Err(DuckLakeError::Unsupported(format!(
                    "Unsupported codec \"{value}\" for parquet, supported options are {}",
                    CODECS.join(", ")
                )));
            }
            value.to_ascii_lowercase()
        },
        "parquet_version" => match ubigint()? {
            version @ (1 | 2) => format!("V{version}"),
            _ => {
                return Err(DuckLakeError::Unsupported(
                    "Only Parquet version 1 and 2 are supported".to_string(),
                ));
            },
        },
        "parquet_compression_level" => {
            let level = varchar_to_bigint(value).ok_or_else(|| {
                invalid(format!(
                    "Failed to cast value: Could not convert string '{value}' to INT64"
                ))
            })?;
            if !(-131_072..=22).contains(&level) {
                return Err(invalid(
                    "Compression level must be between -131072 and 22".to_string(),
                ));
            }
            level.to_string()
        },
        "data_inlining_row_limit" => ubigint()?.to_string(),
        "parquet_row_group_size" => match ubigint()? {
            0 => {
                return Err(DuckLakeError::Unsupported(
                    "Row group size cannot be 0".to_string(),
                ));
            },
            size => size.to_string(),
        },
        "parquet_row_group_size_bytes" => match memory_limit()? {
            0 => {
                return Err(DuckLakeError::Unsupported(
                    "Row group size bytes cannot be 0".to_string(),
                ));
            },
            u64::MAX => {
                return Err(invalid(format!(
                    "Row group size bytes must be a finite size, not \"{value}\""
                )));
            },
            size => size.to_string(),
        },
        "target_file_size" => memory_limit()?.to_string(),
        "rewrite_delete_threshold" => {
            let threshold = varchar_to_double(value)
                .ok_or_else(|| invalid(format!("Could not convert string '{value}' to DOUBLE")))?;
            if !(0.0..=1.0).contains(&threshold) {
                return Err(invalid(
                    "The rewrite_delete_threshold must be between 0 and 1".to_string(),
                ));
            }
            double_to_std_string(threshold)
        },
        "require_commit_message"
        | "hive_file_pattern"
        | "auto_compact"
        | "per_thread_output"
        | "write_deletion_vectors"
        | "sort_on_insert" => match varchar_to_boolean(value) {
            Some(on) => on.to_string(),
            None => {
                return Err(invalid(format!(
                    "Failed to cast value: Could not convert string '{value}' to BOOL"
                )));
            },
        },
        "delete_older_than" | "expire_older_than" => {
            if !value.is_empty() {
                use chrono::Datelike;
                if crate::maintenance::parse_duckdb_interval(value).is_none() {
                    return Err(invalid(format!("{key} is not a valid interval value.")));
                }
                let cutoff = crate::maintenance::interval_before(value, chrono::Utc::now())
                    .map_err(|_| invalid("Date and time not in timestamp range".to_string()))?;
                if cutoff.year() < 1 {
                    return Err(invalid(format!(
                        "The {key} option '{value}' reaches back before the year 1"
                    )));
                }
            }
            value.to_string()
        },
        _ => {
            return Err(DuckLakeError::Unsupported(format!(
                "Unsupported option {key}"
            )));
        },
    })
}

/// [`normalize_setting_value`] for an option set on one schema or table.
/// `expire_older_than` and `delete_older_than` are catalog-wide only, as
/// official's `ducklake_set_option` refuses them at a narrower scope.
pub(crate) fn normalize_scoped_setting_value(key: &str, value: &str) -> Result<String> {
    let key = key.to_ascii_lowercase();
    if matches!(key.as_str(), "expire_older_than" | "delete_older_than") {
        return Err(DuckLakeError::InvalidConfig(format!(
            "The '{key}' option can only be set globally, not for a specific schema or table"
        )));
    }
    normalize_setting_value(&key, value)
}

/// The `ducklake_metadata` counters releases before 0.10 took partition and
/// sort ids from, where official DuckDB takes them from `next_catalog_id`, as a
/// SQL list. A writer that takes a catalog id takes it past them and raises
/// them to it, so a 0.9 writer on a catalog not yet migrated to official's
/// layout never takes the same id.
#[cfg_attr(
    not(any(feature = "write-sqlite", feature = "write-mysql", feature = "write-postgres")),
    allow(dead_code)
)]
pub(crate) const LEGACY_CATALOG_ID_COUNTERS: &str = "('next_partition_id', 'next_sort_id')";

/// The columns of a writer's `POSITIONAL_TABLES` entry, one definition per
/// line, each with its name, definition and whether it is the table's key.
#[cfg_attr(not(feature = "write"), allow(dead_code))]
pub(crate) fn positional_columns(columns: &str) -> Vec<(&str, &str, bool)> {
    columns
        .split(",\n")
        .map(|definition| {
            let definition = definition.trim();
            let name = definition.split_whitespace().next().unwrap_or_default();
            (name, definition, definition.contains("PRIMARY KEY"))
        })
        .collect()
}

/// The `inlined_insert` tokens of `changes_made`, one per table whose rows a
/// commit inlined. Official DuckDB advances `next_file_id` once for each, and
/// a running session reads that to tell its cached table statistics are stale.
#[cfg_attr(not(feature = "write"), allow(dead_code))]
pub(crate) fn inlined_inserts(changes_made: &str) -> usize {
    changes_made
        .split(',')
        .filter(|token| token.starts_with("inlined_insert:"))
        .count()
}

/// Rewrites a `sort_on_insert` or `hive_file_pattern` stored as a case
/// variant of `true` (`TRUE`, `True`) to `true`. Releases before this one
/// stored a setting's value as given and read these two options without
/// regard to case, so such a value turned them on; official, and this crate
/// now, turn them on only for exactly `true`. Writers run it when they
/// initialise a catalog's schema; any other value already reads as official
/// reads it. Idempotent.
#[cfg_attr(
    not(any(feature = "write-sqlite", feature = "write-duckdb", feature = "write-postgres")),
    allow(dead_code)
)]
pub(crate) const SQL_CANONICALIZE_LEGACY_BOOLEAN_SETTINGS: &str = "UPDATE ducklake_metadata \
     SET value = 'true' \
     WHERE key IN ('sort_on_insert', 'hive_file_pattern') \
       AND LOWER(value) = 'true' AND value <> 'true'";

/// [`SQL_CANONICALIZE_LEGACY_BOOLEAN_SETTINGS`] for MySQL, whose default
/// collation compares `'TRUE'` and `'trúe'` equal to `'true'`: both sides
/// compare as bytes.
#[cfg_attr(not(feature = "write-mysql"), allow(dead_code))]
pub(crate) const SQL_CANONICALIZE_LEGACY_BOOLEAN_SETTINGS_MYSQL: &str = "UPDATE ducklake_metadata \
     SET `value` = 'true' \
     WHERE `key` IN ('sort_on_insert', 'hive_file_pattern') \
       AND CAST(LOWER(`value`) AS BINARY) = 'true' AND CAST(`value` AS BINARY) <> 'true'";

/// A stored `data_inlining_row_limit`, read as official reads a stored
/// `UBIGINT` setting (DuckDB's `VARCHAR` cast), so a value another writer
/// stored uncanonically (`'1.5'`, `' 7 '`) reads as official's does.
pub(crate) fn stored_inlining_limit(value: &str) -> Result<usize> {
    crate::duckdb_cast::varchar_to_ubigint(value)
        .and_then(|limit| usize::try_from(limit).ok())
        .ok_or_else(|| {
            DuckLakeError::InvalidConfig(format!(
                "invalid data_inlining_row_limit '{value}': could not convert it to UBIGINT"
            ))
        })
}

/// Whether setting `key` to `value` enables data inlining: a positive
/// `data_inlining_row_limit`.
pub(crate) fn enables_inlining(key: &str, value: &str) -> bool {
    key.eq_ignore_ascii_case("data_inlining_row_limit")
        && value.trim().parse::<u64>().is_ok_and(|limit| limit > 0)
}

/// The stored value of one option in effect for `table_id` of `schema_id`,
/// from the `(scope, scope_id, value)` rows of `ducklake_metadata` setting
/// it: the table's, else its schema's, else the catalog-wide one, as
/// official's `TryGetConfigOption` searches them; `None` when none is stored.
pub(crate) fn scoped_setting(
    rows: &[(Option<String>, Option<i64>, String)],
    schema_id: i64,
    table_id: i64,
) -> Option<&str> {
    let find = |scope: Option<&str>, id: Option<i64>| {
        rows.iter().find(|(row_scope, row_id, _)| {
            row_scope.as_deref() == scope && (scope.is_none() || *row_id == id)
        })
    };
    find(Some("table"), Some(table_id))
        .or_else(|| find(Some("schema"), Some(schema_id)))
        .or_else(|| find(None, None))
        .map(|(_, _, value)| value.as_str())
}

/// [`scoped_setting`] for a table and schema that may not exist yet (`None`),
/// whose scopes then contribute nothing.
pub(crate) fn scoped_setting_of(
    rows: &[(Option<String>, Option<i64>, String)],
    schema_id: Option<i64>,
    table_id: Option<i64>,
) -> Option<String> {
    // `-1` names no schema or table: catalog ids are never negative.
    scoped_setting(rows, schema_id.unwrap_or(-1), table_id.unwrap_or(-1)).map(str::to_string)
}

/// The `data_inlining_row_limit` in effect for `table_id` of `schema_id`, from
/// the `(scope, scope_id, value)` rows of `ducklake_metadata` setting it: the
/// table's, else its schema's, else the catalog-wide one, else the limit
/// [`with_inlining_limit`] set for this call (a table writer's or the
/// metadata writer's own, [`MetadataWriter::data_inlining_row_limit`]), as
/// official's stored settings outrank its `DATA_INLINING_ROW_LIMIT` attach
/// option; else official's default (`10`).
///
/// `schema_id` or `table_id` may name nothing (a table or schema a write is
/// about to create): its scope then contributes nothing.
pub(crate) fn effective_inlining_limit(
    rows: &[(Option<String>, Option<i64>, String)],
    schema_id: i64,
    table_id: i64,
) -> Result<usize> {
    let Some(value) = scoped_setting(rows, schema_id, table_id) else {
        return Ok(inlining_limit_override()
            .unwrap_or(crate::table_writer::DEFAULT_DATA_INLINING_ROW_LIMIT));
    };
    stored_inlining_limit(value)
}

thread_local! {
    /// The `data_inlining_row_limit` configured in this process for the
    /// metadata call running on this thread; see [`with_inlining_limit`].
    static INLINING_LIMIT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Run `f`, a metadata call, with `limit` as the `data_inlining_row_limit` a
/// commit applies, when it creates a table's inlined data table for a new
/// table or schema version or checks reserved column names, where the catalog
/// stores no setting of it, as official's `DATA_INLINING_ROW_LIMIT` attach
/// option applies: a stored table, schema or catalog-wide setting outranks it
/// ([`effective_inlining_limit`]). `None` falls back to the metadata
/// writer's own limit ([`with_writer_inlining_limit`]), else official's
/// default. SQL `CREATE TABLE` and partitioning changes pass the limit
/// `DuckLakeCatalog::with_write_options` set, `None` when unset; a
/// `DuckLakeTableWriter` passes its own limit, else its metadata writer's, so a
/// SQL `INSERT`, which writes through one, passes the limit its table resolved.
pub(crate) fn with_inlining_limit<T>(limit: Option<usize>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            INLINING_LIMIT.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(INLINING_LIMIT.with(|cell| cell.replace(limit)));
    f()
}

/// The limit [`with_inlining_limit`] set for the metadata call running on
/// this thread.
pub(crate) fn inlining_limit_override() -> Option<usize> {
    INLINING_LIMIT.with(std::cell::Cell::get)
}

/// Run `f`, a call of a metadata writer configured with `configured` as its
/// [`MetadataWriter::data_inlining_row_limit`], with that limit as the one
/// [`effective_inlining_limit`] falls back on, unless a caller in this crate
/// already set one for the call ([`with_inlining_limit`]), which is the
/// writer's limit or a table writer's own.
#[cfg_attr(
    not(any(feature = "write-sqlite", feature = "write-mysql", feature = "write-postgres")),
    allow(dead_code)
)]
pub(crate) fn with_writer_inlining_limit<T>(configured: Option<usize>, f: impl FnOnce() -> T) -> T {
    let _scope = WriterInliningLimitScope::enter(configured);
    f()
}

/// [`with_writer_inlining_limit`] for as long as the value lives, for a
/// writer whose calls hold a guard (a locked connection) rather than run a
/// closure. Drop it on the thread that entered it.
pub(crate) struct WriterInliningLimitScope(Option<Option<usize>>);

impl WriterInliningLimitScope {
    pub(crate) fn enter(configured: Option<usize>) -> Self {
        match (inlining_limit_override(), configured) {
            (None, Some(limit)) => {
                Self(Some(INLINING_LIMIT.with(|cell| cell.replace(Some(limit)))))
            },
            _ => Self(None),
        }
    }
}

impl Drop for WriterInliningLimitScope {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            INLINING_LIMIT.with(|cell| cell.set(previous));
        }
    }
}

/// The scoped `data_inlining_row_limit` of `table_name` in `schema_name`,
/// resolved from `rows` (the `(scope, scope_id, value)` rows of
/// `ducklake_metadata` setting it) as [`effective_inlining_limit`] does, where
/// `ids` are the live schema's and table's ids when they exist.
pub(crate) fn effective_inlining_limit_of(
    rows: &[(Option<String>, Option<i64>, String)],
    schema_id: Option<i64>,
    table_id: Option<i64>,
) -> Result<usize> {
    // `-1` names no schema or table: catalog ids are never negative.
    effective_inlining_limit(rows, schema_id.unwrap_or(-1), table_id.unwrap_or(-1))
}

/// The columns DuckLake 1.1 adds to the tables of a 1.0 catalog, as
/// `(table, column, is a boolean)`, in the order official's migration adds
/// them. Each goes last in its table, so the tables match the ones official
/// creates.
pub(crate) const FORMAT_1_1_COLUMNS: [(&str, &str, bool); 7] = [
    ("ducklake_data_file", "row_group_count", false),
    ("ducklake_delete_file", "row_group_count", false),
    ("ducklake_file_column_stats", "min_is_exact", true),
    ("ducklake_file_column_stats", "max_is_exact", true),
    ("ducklake_table_column_stats", "min_is_exact", true),
    ("ducklake_table_column_stats", "max_is_exact", true),
    ("ducklake_schema", "parent_schema_id", false),
];

/// The DuckLake 1.0 names of an inlined data table's system columns and their
/// DuckLake 1.1 names, in table order.
pub(crate) const FORMAT_1_1_SYSTEM_COLUMN_RENAMES: [(&str, &str); 3] = {
    let from = crate::metadata_provider::InlinedSystemColumns::UNPREFIXED;
    let to = crate::metadata_provider::InlinedSystemColumns::PREFIXED;
    [
        (from.row_id, to.row_id),
        (from.begin_snapshot, to.begin_snapshot),
        (from.end_snapshot, to.end_snapshot),
    ]
};

/// The inlined data tables of a catalog with the name of the table each
/// holds rows of, for the errors of [`inlined_system_column_renames`].
pub(crate) const SQL_INLINED_TABLES_WITH_USER_TABLE: &str = "
SELECT idt.table_name, COALESCE(tbl.table_name, idt.table_name)
FROM ducklake_inlined_data_tables idt
LEFT JOIN ducklake_table tbl ON idt.table_id = tbl.table_id AND tbl.end_snapshot IS NULL";

/// The system columns of inlined data table `table` (holding rows of
/// `user_table`) still to rename, of `renames` as `(from, to)`: `columns` are
/// its columns in order, the system columns first. A table whose leading
/// columns are neither layout, or whose data columns already use a new name,
/// is refused, as official's `MigrateInlinedColumnNames` refuses it.
pub(crate) fn inlined_system_column_renames(
    table: &str,
    user_table: &str,
    columns: &[String],
    renames: &[(&'static str, &'static str); 3],
) -> Result<Vec<(&'static str, &'static str)>> {
    let unexpected = || {
        crate::DuckLakeError::InvalidConfig(format!(
            "Failed to rename inlined-data metadata columns of {table} while migrating to \
             v1.1: the table has an unexpected column layout"
        ))
    };
    if columns.len() < renames.len() {
        return Err(unexpected());
    }
    let mut pending = Vec::new();
    for (stored, (from, to)) in columns.iter().zip(renames) {
        if stored.eq_ignore_ascii_case(to) {
            continue;
        }
        if !stored.eq_ignore_ascii_case(from) {
            return Err(unexpected());
        }
        if columns[renames.len()..]
            .iter()
            .any(|column| column.eq_ignore_ascii_case(to))
        {
            return Err(crate::DuckLakeError::InvalidConfig(format!(
                "Failed to rename inlined-data metadata columns while migrating to v1.1: table \
                 {user_table} has a column {to} colliding with the renamed metadata column. \
                 Rename the column and flush the table's inlined data before migrating"
            )));
        }
        pending.push((*from, *to));
    }
    Ok(pending)
}

/// The live tables that have an inlined data table, by id.
pub(crate) const SQL_LIVE_TABLES_WITH_INLINED_DATA: &str = "
SELECT DISTINCT idt.table_id FROM ducklake_inlined_data_tables idt
JOIN ducklake_table tbl ON tbl.table_id = idt.table_id AND tbl.end_snapshot IS NULL
ORDER BY idt.table_id";

/// Whether `tables`, the inlined data tables of a table that hold rows, hold
/// every row the table was ever written: the table has no column statistics,
/// and one inlined data table holds as many rows as the table has given row
/// ids (`next_row_id`). The statistics of those rows are then the table's, as
/// a first write of them records them.
pub(crate) fn inlined_rows_are_whole_table(
    stored: &crate::stats_encode::StoredTableStats,
    next_row_id: Option<i64>,
    tables: &[crate::metadata_provider::DuckLakeInlinedFlushData],
) -> bool {
    let [table] = tables else {
        return false;
    };
    let row_ids: std::collections::BTreeSet<i64> = table.rows.row_ids.iter().copied().collect();
    stored.columns.is_empty()
        && i64::try_from(row_ids.len()).is_ok_and(|rows| Some(rows) == next_row_id)
}

/// What merging the rows of one inlined data table into its table's
/// statistics takes, for a catalog whose statistics a release before layout
/// version 3 gathered from data files alone: the fields the inlined data
/// table holds, each with its field id and DuckLake type, and the statistics
/// an inlined write of the rows records
/// ([`crate::stats_encode::inlined_column_stats`]), ended rows included, as
/// official's roll-up keeps the rows a delete ended.
///
/// A field the table has a statistics row for and the inlined data table does
/// not hold was added after these rows were written. They read its default
/// there, which the stored row does not cover, so the field merges as
/// [`crate::stats_encode::ColumnStats::unknown`]: no bounds and no NULL flag,
/// which official reads as unknown.
pub(crate) fn unrecorded_inlined_stats(
    stored: &crate::stats_encode::StoredTableStats,
    data: &crate::metadata_provider::DuckLakeInlinedFlushData,
) -> Result<(Vec<(i64, String)>, crate::stats_encode::NewColumnStats)> {
    let batch = &data.rows.batch;
    // The names are placeholders: statistics are keyed by field id.
    let columns = batch
        .schema()
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            ColumnDef::from_arrow(format!("c{index}"), field.data_type(), field.is_nullable())
        })
        .collect::<Result<Vec<_>>>()?;
    let mut field_ids = Vec::new();
    for column in &data.columns {
        field_ids.push(column.column_id);
        field_ids.extend_from_slice(&column.nested_column_ids);
    }
    let fields = catalog_fields(&columns, &field_ids)?;
    let inlined =
        crate::stats_encode::inlined_column_stats(std::slice::from_ref(batch), &fields, |_| None)?;
    let mut new = crate::stats_encode::new_inlined_column_stats(&inlined);
    for column in &stored.columns {
        if stored.initialized && !fields.iter().any(|(id, _)| *id == column.column_id) {
            new.push((
                column.column_id,
                crate::stats_encode::ColumnStats::unknown(),
            ));
        }
    }
    Ok((fields, new))
}

/// Make every column statistic of table `?` unknown: no bounds and no NULL or
/// NaN flag, which official reads as unknown and prunes nothing with. For a
/// table whose inlined rows `migrate` cannot merge into its statistics.
pub(crate) const SQL_FORGET_TABLE_COLUMN_STATS: &str = "
UPDATE ducklake_table_column_stats
SET contains_null = NULL, contains_nan = NULL, min_value = NULL, max_value = NULL
WHERE table_id = ?";

/// Report that `migrate` could not merge the inlined rows of table
/// `table_id` into its statistics (`error`), and made them unknown instead.
pub(crate) fn log_unmerged_inlined_stats(
    backend: &'static str,
    table_id: i64,
    error: &DuckLakeError,
) {
    tracing::warn!(
        backend,
        migration = "migrate",
        table_id,
        %error,
        "the inlined rows of a table could not be merged into its column statistics; \
         its column statistics are now unknown, so no reader prunes with them"
    );
}

/// The catalog columns that hold an instant: `(table, column)`. Official
/// declares both `TIMESTAMPTZ`.
pub(crate) const CATALOG_TIME_COLUMNS: [(&str, &str); 2] = [
    ("ducklake_snapshot", "snapshot_time"),
    ("ducklake_files_scheduled_for_deletion", "schedule_start"),
];

/// Official's `MigrateInlinedSchemaVersions` over `$commits`, the snapshots
/// each with the one committed before it (`previous_snapshot_id`,
/// `previous_schema_version`), for the inlined data tables `$tables` admits to
/// a commit.
macro_rules! format_1_1_inlined_schema_versions_sql {
    ($commits:literal, $tables:literal) => {
        concat!(
            "
INSERT INTO ducklake_schema_versions (begin_snapshot, schema_version, table_id)
SELECT DISTINCT commits.snapshot_id, idt.schema_version, idt.table_id
FROM (",
            $commits,
            ") commits
JOIN ducklake_inlined_data_tables idt
    ON idt.schema_version > commits.previous_schema_version
   AND idt.schema_version <= commits.schema_version",
            $tables,
            "
WHERE commits.previous_snapshot_id = commits.snapshot_id - 1
AND commits.previous_schema_version < commits.schema_version
AND NOT EXISTS (
    SELECT 1 FROM ducklake_schema_versions sv
    WHERE sv.table_id = idt.table_id AND sv.schema_version = idt.schema_version
) AND (
    SELECT COUNT(*) FROM ducklake_schema_versions sv
    WHERE sv.table_id = idt.table_id AND sv.begin_snapshot <= commits.snapshot_id
) > 1"
        )
    };
}

/// Official's `MigrateInlinedSchemaVersions`: record the schema version of
/// each inlined data table whose commit is still known, which a release before
/// DuckLake 1.1 did not record.
pub(crate) const SQL_FORMAT_1_1_INLINED_SCHEMA_VERSIONS: &str = format_1_1_inlined_schema_versions_sql!(
    "
    SELECT snapshot_id, schema_version,
        LAG(snapshot_id) OVER (ORDER BY snapshot_id ASC) AS previous_snapshot_id,
        LAG(schema_version) OVER (ORDER BY snapshot_id ASC) AS previous_schema_version
    FROM ducklake_snapshot
",
    ""
);

/// [`SQL_FORMAT_1_1_INLINED_SCHEMA_VERSIONS`] for a PostgreSQL multicatalog
/// store, whose catalogs commit in their own orders and count their own
/// schema versions while sharing `ducklake_snapshot`: a snapshot is compared
/// with the one its own catalog committed before it, and gives a schema
/// version only to the inlined data tables of that catalog's tables. A commit
/// is still known where its catalog also holds the snapshot one id below.
#[cfg_attr(not(feature = "write-postgres"), allow(dead_code))]
pub(crate) const SQL_FORMAT_1_1_INLINED_SCHEMA_VERSIONS_MULTICATALOG: &str = format_1_1_inlined_schema_versions_sql!(
    "
    SELECT snapshot.snapshot_id, snapshot.schema_version, map.catalog_id,
        LAG(snapshot.snapshot_id) OVER catalog_commits AS previous_snapshot_id,
        LAG(snapshot.schema_version) OVER catalog_commits AS previous_schema_version
    FROM ducklake_snapshot snapshot
    JOIN ducklake_catalog_snapshot_map map ON map.snapshot_id = snapshot.snapshot_id
    WINDOW catalog_commits AS (PARTITION BY map.catalog_id ORDER BY snapshot.snapshot_id ASC)
",
    "
   AND EXISTS (
       SELECT 1 FROM ducklake_table tbl
       JOIN ducklake_catalog_schema_map owner ON owner.schema_id = tbl.schema_id
       WHERE tbl.table_id = idt.table_id AND owner.catalog_id = commits.catalog_id
   )"
);

/// Each inlined data table whose schema version `ducklake_schema_versions` does
/// not record, of a table altered before that version, with the table's last
/// recorded snapshot below it and one top-level column the table had there:
/// `(table_name, table_id, schema_version, begin_snapshot, column_name)`.
pub(crate) const SQL_UNRECORDED_INLINED_VERSIONS: &str = "
SELECT inlined.table_name, inlined.table_id, inlined.schema_version, inlined.begin_snapshot,
       col.column_name
FROM (
    SELECT idt.table_name, idt.table_id, idt.schema_version,
           MAX(sv.begin_snapshot) AS begin_snapshot
    FROM ducklake_inlined_data_tables idt
    JOIN ducklake_schema_versions sv
        ON sv.table_id = idt.table_id AND sv.schema_version < idt.schema_version
    WHERE NOT EXISTS (
        SELECT 1 FROM ducklake_schema_versions recorded
        WHERE recorded.table_id = idt.table_id AND recorded.schema_version = idt.schema_version
    )
    GROUP BY idt.table_name, idt.table_id, idt.schema_version
) inlined
JOIN ducklake_column col
    ON col.table_id = inlined.table_id AND col.parent_column IS NULL
   AND col.begin_snapshot <= inlined.begin_snapshot
   AND (col.end_snapshot IS NULL OR col.end_snapshot > inlined.begin_snapshot)
WHERE inlined.begin_snapshot > (
    SELECT MIN(t.begin_snapshot) FROM ducklake_table t WHERE t.table_id = inlined.table_id
)";

/// One row of [`SQL_UNRECORDED_INLINED_VERSIONS`].
pub(crate) type UnrecordedInlinedVersion = (String, i64, i64, i64, String);

/// The migration step that records [`unrecorded_inlined_versions`].
pub(crate) const RECORD_INLINED_VERSIONS_STEP: &str =
    "record the schema versions of inlined tables whose commit expired";

/// The `ducklake_schema_versions` rows `(begin_snapshot, schema_version,
/// table_id)` to add for `unrecorded`: a table's columns do not change between
/// two rows it has there, so the version began with the columns of the last
/// one below it. `physical` lists the columns of the inlined data tables, as
/// `(table_name, column_name)`. A table that does not hold exactly those
/// columns gets no row, and a warning names it.
pub(crate) fn unrecorded_inlined_versions(
    backend: &'static str,
    unrecorded: Vec<UnrecordedInlinedVersion>,
    physical: Vec<(String, String)>,
) -> Vec<(i64, i64, i64)> {
    use crate::metadata_provider::InlinedSystemColumns;
    let mut held: HashMap<String, HashSet<String>> = HashMap::new();
    for (table, column) in physical {
        held.entry(table).or_default().insert(column);
    }
    let mut versions: BTreeMap<(String, i64, i64, i64), HashSet<String>> = BTreeMap::new();
    for (table, table_id, schema_version, begin_snapshot, column) in unrecorded {
        versions
            .entry((table, table_id, schema_version, begin_snapshot))
            .or_default()
            .insert(column);
    }
    let mut rows = Vec::new();
    for ((table, table_id, schema_version, begin_snapshot), columns) in versions {
        let matches = held.get(&table).is_some_and(|held| {
            [InlinedSystemColumns::PREFIXED, InlinedSystemColumns::UNPREFIXED]
                .iter()
                .any(|system| {
                    let system = [system.row_id, system.begin_snapshot, system.end_snapshot];
                    held.len() == columns.len() + system.len()
                        && system.iter().all(|name| held.contains(*name))
                        && columns.iter().all(|name| held.contains(name))
                })
        });
        if matches {
            rows.push((begin_snapshot, schema_version, table_id));
        } else {
            tracing::warn!(
                backend,
                table_id,
                inlined_table = table,
                schema_version,
                "the schema version of an inlined data table is not recorded, and its columns are \
                 not those of the table's last recorded version; it is left as it is"
            );
        }
    }
    rows
}

/// Official's `MigrateRenamedFieldDefaults`: give a renamed struct field the
/// defaults its row before the rename had, which a release before DuckLake 1.1
/// dropped. PostgreSQL, SQLite and DuckDB syntax.
pub(crate) const SQL_FORMAT_1_1_RENAMED_FIELD_DEFAULTS: &str = "
UPDATE ducklake_column AS renamed
SET initial_default = original.initial_default, default_value = original.default_value,
    default_value_type = original.default_value_type,
    default_value_dialect = original.default_value_dialect
FROM ducklake_column AS original
WHERE renamed.parent_column IS NOT NULL AND renamed.initial_default IS NULL
AND original.table_id = renamed.table_id AND original.column_id = renamed.column_id
AND original.initial_default IS NOT NULL AND original.begin_snapshot < renamed.begin_snapshot
AND NOT EXISTS (
    SELECT 1 FROM ducklake_column later
    WHERE later.table_id = original.table_id AND later.column_id = original.column_id
    AND later.initial_default IS NOT NULL AND later.begin_snapshot > original.begin_snapshot
    AND later.begin_snapshot < renamed.begin_snapshot
)";

/// The file bounds of `float64` columns official's `MigrateRetypedBounds`
/// may clear, as `(data_file_id, column_id, min_value, max_value)`: the column
/// had another type, or the file was added with a name mapping.
pub(crate) const SQL_FORMAT_1_1_FLOAT_BOUND_CANDIDATES: &str = "
SELECT stats.data_file_id, stats.column_id, stats.min_value, stats.max_value
FROM ducklake_file_column_stats stats
WHERE (stats.min_value IS NOT NULL OR stats.max_value IS NOT NULL)
AND EXISTS (SELECT 1 FROM ducklake_column col WHERE col.table_id = stats.table_id
            AND col.column_id = stats.column_id AND col.column_type = 'float64')
AND (EXISTS (SELECT 1 FROM ducklake_column col WHERE col.table_id = stats.table_id
             AND col.column_id = stats.column_id AND col.column_type <> 'float64')
     OR EXISTS (SELECT 1 FROM ducklake_data_file added
                WHERE added.data_file_id = stats.data_file_id AND added.mapping_id IS NOT NULL))";

/// The file bounds of timestamp columns official's `MigrateRetypedBounds` may
/// clear, as `(data_file_id, column_id, min_value, max_value, digits)`: the
/// file was added with a name mapping. `digits` are the fractional digits the
/// coarsest type the column had keeps, as one character: a number literal is
/// `INT4` on PostgreSQL and `BIGINT` on MySQL, and text is text on both.
pub(crate) const SQL_FORMAT_1_1_TIMESTAMP_BOUND_CANDIDATES: &str = "
SELECT stats.data_file_id, stats.column_id, stats.min_value, stats.max_value,
       (SELECT MIN(CASE col.column_type WHEN 'timestamp_s' THEN '0' WHEN 'timestamp_ms' THEN '3'
                   ELSE '6' END)
        FROM ducklake_column col
        WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id
        AND col.column_type IN ('timestamp', 'timestamp_ms', 'timestamp_s'))
FROM ducklake_file_column_stats stats
WHERE (stats.min_value IS NOT NULL OR stats.max_value IS NOT NULL)
AND EXISTS (SELECT 1 FROM ducklake_column col WHERE col.table_id = stats.table_id
            AND col.column_id = stats.column_id
            AND col.column_type IN ('timestamp', 'timestamp_ms', 'timestamp_s'))
AND EXISTS (SELECT 1 FROM ducklake_data_file added
            WHERE added.data_file_id = stats.data_file_id AND added.mapping_id IS NOT NULL)";

/// The rest of official's `MigrateRetypedBounds`, which needs no value read:
/// the bounds of `timestamptz` columns in files added with a name mapping, and
/// the table bounds merged from any of the files above.
pub(crate) const SQL_FORMAT_1_1_CLEAR_MERGED_BOUNDS: [&str; 2] = [
    "UPDATE ducklake_file_column_stats SET min_value = NULL, max_value = NULL
     WHERE (min_value IS NOT NULL OR max_value IS NOT NULL)
     AND EXISTS (SELECT 1 FROM ducklake_column col
                 WHERE col.table_id = ducklake_file_column_stats.table_id
                 AND col.column_id = ducklake_file_column_stats.column_id
                 AND col.column_type = 'timestamptz')
     AND EXISTS (SELECT 1 FROM ducklake_data_file added
                 WHERE added.data_file_id = ducklake_file_column_stats.data_file_id
                 AND added.mapping_id IS NOT NULL)",
    "UPDATE ducklake_table_column_stats SET min_value = NULL, max_value = NULL
     WHERE (min_value IS NOT NULL OR max_value IS NOT NULL)
     AND ((EXISTS (SELECT 1 FROM ducklake_column col
                   WHERE col.table_id = ducklake_table_column_stats.table_id
                   AND col.column_id = ducklake_table_column_stats.column_id
                   AND col.column_type = 'float64')
           AND (EXISTS (SELECT 1 FROM ducklake_column col
                        WHERE col.table_id = ducklake_table_column_stats.table_id
                        AND col.column_id = ducklake_table_column_stats.column_id
                        AND col.column_type <> 'float64')
                OR EXISTS (SELECT 1 FROM ducklake_data_file added
                           WHERE added.table_id = ducklake_table_column_stats.table_id
                           AND added.mapping_id IS NOT NULL)))
          OR (EXISTS (SELECT 1 FROM ducklake_column col
                      WHERE col.table_id = ducklake_table_column_stats.table_id
                      AND col.column_id = ducklake_table_column_stats.column_id
                      AND col.column_type IN ('timestamp', 'timestamp_ms', 'timestamp_s',
                                              'timestamptz'))
              AND EXISTS (SELECT 1 FROM ducklake_data_file added
                          WHERE added.table_id = ducklake_table_column_stats.table_id
                          AND added.mapping_id IS NOT NULL)))",
];

/// One row of [`SQL_FORMAT_1_1_FLOAT_BOUND_CANDIDATES`].
pub(crate) type FloatBoundCandidate = (i64, i64, Option<String>, Option<String>);

/// One row of [`SQL_FORMAT_1_1_TIMESTAMP_BOUND_CANDIDATES`].
pub(crate) type TimestampBoundCandidate =
    (i64, i64, Option<String>, Option<String>, Option<String>);

/// The statements that clear the candidate file bounds official's
/// `MigrateRetypedBounds` clears: a float bound that reads differently as a
/// double, and a timestamp bound finer than its column keeps.
pub(crate) fn format_1_1_stale_bound_updates(
    floats: &[FloatBoundCandidate],
    timestamps: &[TimestampBoundCandidate],
) -> Vec<String> {
    let clear = |file: i64, column: i64, min: bool, max: bool| {
        let set = match (min, max) {
            (true, true) => "min_value = NULL, max_value = NULL",
            (true, false) => "min_value = NULL",
            (false, true) => "max_value = NULL",
            (false, false) => return None,
        };
        Some(format!(
            "UPDATE ducklake_file_column_stats SET {set} \
             WHERE data_file_id = {file} AND column_id = {column}"
        ))
    };
    let stale_float = |bound: &Option<String>| {
        bound
            .as_deref()
            .is_some_and(crate::stats_encode::float_bound_reads_differently_as_double)
    };
    let mut updates = Vec::new();
    for (file, column, min, max) in floats {
        updates.extend(clear(*file, *column, stale_float(min), stale_float(max)));
    }
    for (file, column, min, max, digits) in timestamps {
        let digits = digits
            .as_deref()
            .and_then(|digits| digits.parse::<usize>().ok())
            .unwrap_or(6);
        let finer = |bound: &Option<String>| {
            bound
                .as_deref()
                .is_some_and(|bound| crate::stats_encode::timestamp_bound_is_finer(bound, digits))
        };
        updates.extend(clear(*file, *column, finer(min), finer(max)));
    }
    updates
}

/// The columns an inlined data table of a table with `columns` (its live
/// top-level columns) holds, as `(name, Arrow type, DuckLake type)`; `None`
/// when official's
/// `CanInlineColumns` refuses them: a column named like a `system` column,
/// a name longer than `max_identifier_length`, a column or nested field of a
/// type official does not inline (GEOMETRY), or a type `supported` refuses.
///
/// `rows` are the table's live column rows, nested fields included, with
/// their parent column ids; a set no Arrow schema can be built from holds
/// nothing that can be inlined.
pub(crate) fn inlinable_columns(
    rows: Vec<(crate::metadata_provider::DuckLakeTableColumn, Option<i64>)>,
    system: crate::metadata_provider::InlinedSystemColumns,
    max_identifier_length: Option<usize>,
    supported: impl Fn(&DataType) -> bool,
) -> Result<Option<Vec<(String, DataType, String)>>> {
    if rows
        .iter()
        .any(|(column, _)| crate::types::refuses_inlining(&column.column_type))
    {
        return Ok(None);
    }
    let Ok(columns) = crate::metadata_provider::reconstruct_columns(rows) else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(columns.len());
    for column in &columns {
        let Ok(data_type) = column.data_type() else {
            return Ok(None);
        };
        if system.conflicts_with(&column.column_name)
            || max_identifier_length.is_some_and(|max| column.column_name.len() > max)
            || !supported(&data_type)
        {
            return Ok(None);
        }
        out.push((
            column.column_name.clone(),
            data_type,
            column.column_type.clone(),
        ));
    }
    Ok(Some(out))
}

/// The `(table, column)` pairs of a catalog's own tables, the inlined data and
/// inlined delete tables left out, for reporting what a migration changed.
pub(crate) type CatalogShape = std::collections::BTreeSet<(String, String)>;

/// Whether `table` belongs in a [`CatalogShape`]: a catalog table, and none
/// that holds a user table's rows under the user's column names.
pub(crate) fn in_catalog_shape(table: &str) -> bool {
    table.starts_with("ducklake_") && !table.starts_with("ducklake_inlined_")
}

/// Report that `migration` (`migrate` or `migrate_to_ducklake_format`) of a
/// `backend` catalog starts, from the catalog state `from`.
#[cfg(any(
    feature = "metadata-sqlite",
    feature = "metadata-duckdb",
    feature = "metadata-mysql",
    feature = "metadata-postgres"
))]
pub(crate) fn log_migration_start(
    backend: &'static str,
    migration: &'static str,
    from: &crate::catalog_version::CatalogState,
) {
    tracing::info!(backend, migration, from = ?from, "DuckLake catalog migration started");
}

/// Report that `migration` found nothing to do in a catalog in state `state`.
#[cfg(any(
    feature = "metadata-sqlite",
    feature = "metadata-duckdb",
    feature = "metadata-mysql",
    feature = "metadata-postgres"
))]
pub(crate) fn log_migration_not_needed(
    backend: &'static str,
    migration: &'static str,
    state: &crate::catalog_version::CatalogState,
) {
    tracing::info!(
        backend,
        migration,
        state = ?state,
        "DuckLake catalog migration not needed; nothing was changed"
    );
}

/// Report a step of `migration` that changed `changed` things of kind `unit`
/// (`tables`, `columns`, `rows`). A step that changed nothing is not reported.
pub(crate) fn log_migration_step(
    backend: &'static str,
    migration: &'static str,
    step: &'static str,
    changed: u64,
    unit: &'static str,
) {
    if changed > 0 {
        tracing::info!(
            backend,
            migration,
            step,
            changed,
            unit,
            "DuckLake catalog migration step applied"
        );
    }
}

/// The snapshots whose `next_catalog_id` or `next_file_id` is unset, which a
/// release before the id watermarks wrote, oldest first.
#[cfg_attr(
    not(any(feature = "write-sqlite", feature = "write-mysql", feature = "write-postgres")),
    allow(dead_code)
)]
pub(crate) const SQL_SNAPSHOTS_WITHOUT_WATERMARKS: &str = "
SELECT snapshot_id FROM ducklake_snapshot
WHERE next_catalog_id IS NULL OR next_file_id IS NULL
ORDER BY snapshot_id";

/// The newest snapshot's `next_catalog_id` and `next_file_id`.
#[cfg_attr(
    not(any(feature = "write-sqlite", feature = "write-mysql", feature = "write-postgres")),
    allow(dead_code)
)]
pub(crate) const SQL_HEAD_WATERMARKS: &str = "
SELECT next_catalog_id, next_file_id FROM ducklake_snapshot
ORDER BY snapshot_id DESC LIMIT 1";

/// `(snapshot, lowest id, highest id)` of the schema, table, view, partition,
/// sort and macro ids, which official allocates from `next_catalog_id`, by
/// the snapshot that created them: the first `begin_snapshot` of an id's rows.
#[cfg_attr(
    not(any(feature = "write-sqlite", feature = "write-mysql", feature = "write-postgres")),
    allow(dead_code)
)]
pub(crate) const SQL_CATALOG_IDS_BY_SNAPSHOT: &str = "
SELECT created, MIN(id), MAX(id) FROM (
    SELECT kind, id, MIN(begin_snapshot) AS created FROM (
        SELECT 'schema' AS kind, schema_id AS id, begin_snapshot FROM ducklake_schema
        UNION ALL SELECT 'table', table_id, begin_snapshot FROM ducklake_table
        UNION ALL SELECT 'view', view_id, begin_snapshot FROM ducklake_view
        UNION ALL SELECT 'partition', partition_id, begin_snapshot FROM ducklake_partition_info
        UNION ALL SELECT 'sort', sort_id, begin_snapshot FROM ducklake_sort_info
        UNION ALL SELECT 'macro', macro_id, begin_snapshot FROM ducklake_macro
    ) AS ids
    WHERE id IS NOT NULL AND begin_snapshot IS NOT NULL
    GROUP BY kind, id
) AS created_ids
GROUP BY created";

/// `(snapshot, lowest id, highest id)` of the data and delete file ids,
/// which official allocates from `next_file_id`, by the snapshot that added
/// the file.
#[cfg_attr(
    not(any(feature = "write-sqlite", feature = "write-mysql", feature = "write-postgres")),
    allow(dead_code)
)]
pub(crate) const SQL_FILE_IDS_BY_SNAPSHOT: &str = "
SELECT begin_snapshot, MIN(id), MAX(id) FROM (
    SELECT data_file_id AS id, begin_snapshot FROM ducklake_data_file
    UNION ALL SELECT delete_file_id, begin_snapshot FROM ducklake_delete_file
) AS files
WHERE id IS NOT NULL AND begin_snapshot IS NOT NULL
GROUP BY begin_snapshot";

/// The id watermark of each of `snapshots` (ascending) for one id counter:
/// `created` holds `(snapshot, lowest id, highest id)` of the ids each
/// snapshot allocated from it, and `head` is the newest snapshot's watermark.
///
/// Official records at each snapshot the counter after that snapshot's
/// commit: one past the last id it allocated, which is the next id a later
/// commit takes. The value here is the larger of one past the highest id
/// created at or before the snapshot, and the lowest id created after it
/// (`head` when there is none). With ids allocated in commit order, as
/// official allocates them, the second is official's value exactly while the
/// next id's rows survive. When expiry has removed them it is the id of a
/// later allocation, so the value is never lower than official's: official
/// reads an earlier snapshot's watermarks only to tell whether name maps
/// past it are loaded and to key cached table statistics, so a higher value
/// loads more name maps and keeps the keys of snapshots whose files differ
/// apart. It is never past `head`, which is past every id in use.
#[cfg_attr(
    not(any(feature = "write-sqlite", feature = "write-mysql", feature = "write-postgres")),
    allow(dead_code)
)]
pub(crate) fn snapshot_watermarks(
    snapshots: &[i64],
    created: &[(i64, i64, i64)],
    head: i64,
) -> Vec<i64> {
    let mut created = created.to_vec();
    created.sort_unstable();
    let mut below = Vec::with_capacity(snapshots.len());
    let mut highest = -1;
    let mut next = 0;
    for snapshot in snapshots {
        while next < created.len() && created[next].0 <= *snapshot {
            highest = highest.max(created[next].2);
            next += 1;
        }
        below.push(highest + 1);
    }
    let mut values = vec![0; snapshots.len()];
    let mut lowest = head;
    let mut next = created.len();
    for (at, snapshot) in snapshots.iter().enumerate().rev() {
        while next > 0 && created[next - 1].0 > *snapshot {
            lowest = lowest.min(created[next - 1].1);
            next -= 1;
        }
        values[at] = below[at].max(lowest);
    }
    values
}

/// The statements that set the unset `next_catalog_id` and `next_file_id` of
/// `snapshots` to `catalog` and `file`, the values of
/// [`snapshot_watermarks`], in batches.
#[cfg_attr(
    not(any(feature = "write-sqlite", feature = "write-mysql", feature = "write-postgres")),
    allow(dead_code)
)]
pub(crate) fn snapshot_watermark_updates(
    snapshots: &[i64],
    catalog: &[i64],
    file: &[i64],
) -> Vec<String> {
    const BATCH: usize = 500;
    let rows = snapshots
        .iter()
        .zip(catalog)
        .zip(file)
        .map(|((snapshot, catalog), file)| (*snapshot, *catalog, *file))
        .collect::<Vec<_>>();
    rows.chunks(BATCH)
        .map(|batch| {
            let case = |value: fn(&(i64, i64, i64)) -> i64| {
                batch
                    .iter()
                    .map(|row| format!("WHEN {} THEN {}", row.0, value(row)))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let ids = batch
                .iter()
                .map(|row| row.0.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "UPDATE ducklake_snapshot
                 SET next_catalog_id = COALESCE(next_catalog_id, CASE snapshot_id {} END),
                     next_file_id = COALESCE(next_file_id, CASE snapshot_id {} END)
                 WHERE snapshot_id IN ({ids})",
                case(|row| row.1),
                case(|row| row.2),
            )
        })
        .collect()
}

/// Report what `migration` did to the catalog's tables, from their shape
/// `before` and `after` it, and that it finished.
pub(crate) fn log_migration_finished(
    backend: &'static str,
    migration: &'static str,
    before: &CatalogShape,
    after: &CatalogShape,
) {
    let tables = |shape: &CatalogShape| {
        shape
            .iter()
            .map(|(table, _)| table.clone())
            .collect::<std::collections::BTreeSet<_>>()
    };
    let (tables_before, tables_after) = (tables(before), tables(after));
    let created = tables_after
        .difference(&tables_before)
        .cloned()
        .collect::<Vec<_>>();
    let dropped = tables_before
        .difference(&tables_after)
        .cloned()
        .collect::<Vec<_>>();
    let column = |(table, column): &(String, String)| format!("{table}.{column}");
    let added = after
        .difference(before)
        .filter(|(table, _)| tables_before.contains(table))
        .map(column)
        .collect::<Vec<_>>();
    let removed = before
        .difference(after)
        .filter(|(table, _)| tables_after.contains(table))
        .map(column)
        .collect::<Vec<_>>();
    tracing::info!(
        backend,
        migration,
        tables_created = created.len(),
        tables_dropped = dropped.len(),
        columns_added = added.len(),
        columns_removed = removed.len(),
        created = ?created,
        dropped = ?dropped,
        added = ?added,
        removed = ?removed,
        "DuckLake catalog migration finished"
    );
}

/// Refuse a compaction of `table_id` unless every source is still a live data
/// file and its live delete file is still the one the caller read its rows
/// against, so a retired or deleted row can never be resurrected into an
/// output. `live` holds the sources that are live data files of the table, and
/// `live_deletes` the `(data_file_id, delete_file_id)` of their live delete
/// files: each read in one query for all sources, so that the statements a
/// commit runs do not grow with the files it compacts.
pub(crate) fn check_compaction_sources(
    table_id: i64,
    base_snapshot: i64,
    sources: &[CompactionSourceFile],
    live: &[i64],
    live_deletes: &[(i64, i64)],
) -> Result<()> {
    let live: std::collections::HashSet<i64> = live.iter().copied().collect();
    let live_deletes: std::collections::HashMap<i64, i64> = live_deletes.iter().copied().collect();
    for source in sources {
        if !live.contains(&source.data_file_id) {
            return Err(crate::DuckLakeError::Conflict(format!(
                "compaction of table {table_id} could not commit: source data file {} is no \
                 longer live (retired by a concurrent Replace/compaction since snapshot \
                 {base_snapshot}). Re-open the catalog at the latest snapshot and re-plan.",
                source.data_file_id
            )));
        }
        let current = live_deletes.get(&source.data_file_id).copied();
        if current != source.delete_file_id {
            return Err(crate::DuckLakeError::Conflict(format!(
                "compaction of table {table_id} could not commit: the live delete file of source \
                 data file {} changed from {:?} to {current:?} since snapshot {base_snapshot} (a \
                 concurrent DELETE/UPDATE). Re-open the catalog at the latest snapshot and \
                 re-plan.",
                source.data_file_id, source.delete_file_id
            )));
        }
    }
    Ok(())
}

/// The `changes_made` token official records for a compaction of `table_id`:
/// `merge_adjacent` for `merge_adjacent_files`, whose sources are removed,
/// `rewrite_delete` for `rewrite_data_files`, whose sources are retired.
pub(crate) fn compaction_change(retirement: SourceRetirement, table_id: i64) -> String {
    match retirement {
        SourceRetirement::Remove => format!("merge_adjacent:{table_id}"),
        SourceRetirement::Retire => format!("rewrite_delete:{table_id}"),
    }
}

/// The first top-level column of `proposed` that is new to the table (not one
/// of `existing`) and has a name official refuses to create, add or rename to
/// in a catalog of `system`'s format: any name starting with `_ducklake_` in
/// DuckLake 1.1, an inlined data table's system column name in 1.0. Official
/// checks no nested field name.
pub(crate) fn new_reserved_column(
    existing: &[ExistingCatalogColumn],
    proposed: &[CatalogColumnDef],
    system: crate::metadata_provider::InlinedSystemColumns,
) -> Option<String> {
    proposed
        .iter()
        .filter(|column| column.parent_index.is_none())
        .filter(|column| {
            !existing.iter().any(|old| {
                old.parent_column.is_none() && old.name.eq_ignore_ascii_case(&column.name)
            })
        })
        .find(|column| system.reserves(&column.name))
        .map(|column| column.name.clone())
}

/// [`new_reserved_column`] for a table whose live top-level columns are named
/// `live`, for a call that replaces the table's whole column generation.
pub(crate) fn new_reserved_name(
    live: &[String],
    proposed: &[CatalogColumnDef],
    system: crate::metadata_provider::InlinedSystemColumns,
) -> Option<String> {
    proposed
        .iter()
        .filter(|column| column.parent_index.is_none())
        .filter(|column| {
            !live
                .iter()
                .any(|old| old.eq_ignore_ascii_case(&column.name))
        })
        .find(|column| system.reserves(&column.name))
        .map(|column| column.name.clone())
}

/// The statement that deletes the rows of the inlined data table `quoted_table`
/// no snapshot can read: the ended ones whose `[begin, end)` holds no snapshot,
/// as official's snapshot expiry deletes them.
pub(crate) fn sql_delete_unreachable_inlined_rows(
    quoted_table: &str,
    system: &crate::metadata_provider::InlinedSystemColumns,
) -> String {
    format!(
        "DELETE FROM {quoted_table}
         WHERE {end} IS NOT NULL AND NOT EXISTS (
             SELECT 1 FROM ducklake_snapshot
             WHERE snapshot_id >= {quoted_table}.{begin}
               AND snapshot_id < {quoted_table}.{end})",
        begin = system.begin_snapshot,
        end = system.end_snapshot,
    )
}

/// A live schema nested in another, which only a DuckLake 1.1 catalog holds.
pub(crate) const SQL_LIVE_NESTED_SCHEMA: &str = "SELECT schema_id FROM ducklake_schema
     WHERE parent_schema_id IS NOT NULL AND end_snapshot IS NULL LIMIT 1";

/// The error of a commit to a catalog that holds a nested schema. The writers
/// find a schema by its name alone, which a nested schema shares with any
/// other of that name.
pub(crate) fn nested_schemas_unsupported() -> DuckLakeError {
    DuckLakeError::Unsupported(
        "this catalog holds a nested schema; this release reads nested schemas and does not \
         write to a catalog that has one"
            .to_string(),
    )
}

/// The DuckLake 1.1 feature a column of catalog type `column_type` needs, as
/// official's `CheckSupportedType` names it.
fn format_1_1_feature(column_type: &str) -> Option<&'static str> {
    match column_type.trim().to_ascii_lowercase().as_str() {
        "timestamptz_ns" => Some("the TIMESTAMPTZ_NS type"),
        // No writer path of this crate proposes a `null` column to a 1.0
        // catalog: a column's type is derived from its Arrow type, and an
        // Arrow `Null` column (also one `ColumnDef::new` makes from `null`)
        // is stored as `varchar`. Only copied catalog rows keep their type,
        // and the one copy that does not re-derive it, a fork, writes to the
        // multicatalog layout, which is always DuckLake 1.1. The arm stays
        // so that a path copying official's rows is refused as official
        // refuses the type.
        "null" => Some("the NULL type"),
        _ => None,
    }
}

/// Refuses a column of `proposed` that is new to the table (its id in
/// `column_ids` is none of `existing`) and has a type DuckLake holds only from
/// format 1.1 on, in a catalog whose format is older (`system` is the 1.0
/// layout). Official refuses the same columns and keeps the ones a table has.
pub(crate) fn require_format_holds_new_columns(
    existing: &[ExistingCatalogColumn],
    proposed: &[CatalogColumnDef],
    column_ids: &[i64],
    system: crate::metadata_provider::InlinedSystemColumns,
) -> Result<()> {
    if system == crate::metadata_provider::InlinedSystemColumns::PREFIXED {
        return Ok(());
    }
    let feature = proposed
        .iter()
        .zip(column_ids)
        .filter(|(_, id)| !existing.iter().any(|old| old.column_id == **id))
        .find_map(|(column, _)| format_1_1_feature(&column.ducklake_type));
    match feature {
        Some(feature) => Err(DuckLakeError::InvalidConfig(format!(
            "DuckLake 1.0 does not support {feature}; convert the catalog with \
             migrate_to_ducklake_format"
        ))),
        None => Ok(()),
    }
}

/// The error official's insert raises when a table's latest inlined data table
/// does not hold the columns of the rows written to it: `physical` has
/// `stored` columns (its three system columns included) for `supplied` values.
pub(crate) fn inlined_table_shape_error(
    physical: &str,
    stored: usize,
    supplied: usize,
) -> DuckLakeError {
    DuckLakeError::InvalidConfig(format!(
        "table {physical} has {stored} columns but {supplied} values were supplied"
    ))
}

/// What a commit reads before it picks the inlined data table for the rows it
/// writes to one table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InlinedInsertState {
    /// The table's registered inlined data table of the highest schema
    /// version, with that version.
    pub latest: Option<(String, i64)>,
    /// The lowest and the highest schema version `ducklake_schema_versions`
    /// records for the table, the commit's own rows included.
    pub creation: Option<i64>,
    pub last_change: Option<i64>,
    /// Whether the commit recorded a schema version for any table.
    pub schema_changes: bool,
    /// The schema version of the commit's snapshot so far.
    pub commit_schema_version: i64,
    /// The highest schema version of the catalog's other snapshots.
    pub previous_schema_version: i64,
}

/// The inlined data table a commit writes a table's rows to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InlinedInsertTable {
    /// The table's latest inlined data table.
    Latest(String),
    /// A new one registered under `schema_version`, in a commit whose snapshot
    /// takes `snapshot_schema_version`.
    New {
        schema_version: i64,
        snapshot_schema_version: i64,
    },
}

/// Official's choice of the inlined data table for an insert
/// (`WriteNewInlinedData`). The latest table takes the rows while no schema
/// version was recorded for the table after its own
/// (`IsCurrentInlinedDataTable`); a column default or a `NOT NULL` change
/// records one without creating a table, as does any change made while the
/// inlining limit is `0`. Otherwise the commit creates a table:
///
/// - registered under the table's last recorded schema version when that is
///   not the one it was created with, or under the version it was created with
///   when the commit records a schema version for another table;
/// - else under a schema version the commit takes for it alone.
///
/// The commit's snapshot takes a schema version above the previous snapshot's
/// in every case: one for each table of the last kind, and one for the rest
/// unless the commit already has one.
pub(crate) fn inlined_insert_table(state: &InlinedInsertState) -> InlinedInsertTable {
    if let Some((name, schema_version)) = &state.latest
        && state
            .last_change
            .is_none_or(|last_change| *schema_version >= last_change)
    {
        return InlinedInsertTable::Latest(name.clone());
    }
    let changed_since_creation = matches!(
        (state.creation, state.last_change),
        (Some(creation), Some(last_change)) if creation != last_change
    );
    let registered = if changed_since_creation {
        state.last_change
    } else if state.schema_changes {
        state.creation
    } else {
        None
    };
    let has_new_schema_version =
        state.schema_changes || state.commit_schema_version > state.previous_schema_version;
    let snapshot_schema_version = if registered.is_none() || !has_new_schema_version {
        state.commit_schema_version + 1
    } else {
        state.commit_schema_version
    };
    InlinedInsertTable::New {
        schema_version: registered.unwrap_or(snapshot_schema_version),
        snapshot_schema_version,
    }
}

/// The columns of [`InlinedInsertState`] after `latest`: `creation`,
/// `last_change`, the number of schema versions the commit recorded,
/// `commit_schema_version` and `previous_schema_version`. Binds the table id,
/// then the commit's snapshot id four times.
pub(crate) const SQL_INLINED_INSERT_VERSIONS: &str = "SELECT
       (SELECT MIN(schema_version) FROM ducklake_schema_versions
        WHERE table_id = ? AND begin_snapshot <= ?),
       (SELECT MAX(schema_version) FROM ducklake_schema_versions
        WHERE table_id = ? AND begin_snapshot <= ?),
       (SELECT COUNT(*) FROM ducklake_schema_versions WHERE begin_snapshot = ?),
       (SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = ?),
       (SELECT COALESCE(MAX(schema_version), 0) FROM ducklake_snapshot WHERE snapshot_id <> ?)";

/// A table's registered inlined data table of the highest schema version, as
/// official's `LatestInlinedTableQuery` picks it. Binds the table id.
pub(crate) const SQL_LATEST_INLINED_TABLE: &str =
    "SELECT table_name, schema_version FROM ducklake_inlined_data_tables
     WHERE table_id = ? ORDER BY schema_version DESC LIMIT 1";

/// `(table name, column name)` of the live top-level columns of the table
/// whose id binds the placeholder, in column order.
pub(crate) const SQL_TABLE_INLINING_COLUMNS: &str = "SELECT t.table_name, c.column_name
     FROM ducklake_table t
     JOIN ducklake_column c ON c.table_id = t.table_id
     WHERE t.table_id = ? AND t.end_snapshot IS NULL
       AND c.end_snapshot IS NULL AND c.parent_column IS NULL
     ORDER BY c.column_order";

/// `(table name, column name)` of the live top-level columns of every live
/// table a catalog-wide inlining limit applies to: those without a table- or
/// schema-scoped limit of `0`, as official's `ValidateTablesInSchema` skips.
pub(crate) const SQL_GLOBAL_INLINING_COLUMNS: &str = "SELECT t.table_name, c.column_name
     FROM ducklake_table t
     JOIN ducklake_column c ON c.table_id = t.table_id
     WHERE t.end_snapshot IS NULL AND c.end_snapshot IS NULL AND c.parent_column IS NULL
       AND NOT EXISTS (
           SELECT 1 FROM ducklake_metadata m
           WHERE m.key = 'data_inlining_row_limit' AND m.value = '0'
             AND ((m.scope = 'table' AND m.scope_id = t.table_id)
                  OR (m.scope = 'schema' AND m.scope_id = t.schema_id)))
     ORDER BY t.table_id, c.column_order";

/// `(table name, column name)` of the live top-level columns of every live
/// table of the schema whose id binds the placeholder that a schema-scoped
/// inlining limit applies to: those without a table-scoped limit of `0`, as
/// official's `ValidateTablesInSchema` skips for a schema-scoped option.
pub(crate) const SQL_SCHEMA_INLINING_COLUMNS: &str = "SELECT t.table_name, c.column_name
     FROM ducklake_table t
     JOIN ducklake_column c ON c.table_id = t.table_id
     WHERE t.schema_id = ? AND t.end_snapshot IS NULL
       AND c.end_snapshot IS NULL AND c.parent_column IS NULL
       AND NOT EXISTS (
           SELECT 1 FROM ducklake_metadata m
           WHERE m.key = 'data_inlining_row_limit' AND m.value = '0'
             AND m.scope = 'table' AND m.scope_id = t.table_id)
     ORDER BY t.table_id, c.column_order";

/// Refuse to enable data inlining over `columns` (`(table name, column name)`)
/// when one is named like a system column of an inlined data table in this
/// catalog (`system`), as official's `ValidateCanEnableInlining` does.
pub(crate) fn reject_reserved_inlining_columns(
    columns: &[(String, String)],
    system: crate::metadata_provider::InlinedSystemColumns,
) -> Result<()> {
    match columns
        .iter()
        .find(|(_, column)| system.conflicts_with(column))
    {
        Some((table, column)) => Err(DuckLakeError::InvalidConfig(format!(
            "Cannot enable data inlining for table \"{table}\". Column \"{column}\" conflicts \
             with a reserved DuckLake internal column name used for inlining. To enable inlining \
             for this table, rename or drop column \"{column}\"."
        ))),
        None => Ok(()),
    }
}

/// The error official raises for a new column with a reserved name
/// (`ThrowReservedInlinedColumn`): in a catalog that reserves the
/// `_ducklake_` prefix (`reserves_prefix`, DuckLake 1.1), and in one that
/// reserves the inlined system column names while inlining is enabled (1.0).
pub(crate) fn reserved_column_error(column: &str, reserves_prefix: bool) -> DuckLakeError {
    if reserves_prefix {
        return DuckLakeError::InvalidConfig(format!(
            "Column name \"{column}\" is reserved by DuckLake for internal use: column names \
             starting with \"{}\" are not allowed.",
            crate::metadata_provider::InlinedSystemColumns::RESERVED_PREFIX
        ));
    }
    DuckLakeError::InvalidConfig(format!(
        "Column name \"{column}\" is reserved by DuckLake for internal use when data inlining \
         is enabled. If you must use this column name, disable inlining by calling \
         ducklake_set_option('data_inlining_row_limit', 0)."
    ))
}

pub(crate) fn table_write_changes(
    table_id: i64,
    mode: WriteMode,
    has_deletes: bool,
    replaced_storage: (bool, bool),
) -> String {
    table_storage_changes(
        table_id,
        Some(false),
        has_deletes || (mode == WriteMode::Replace && replaced_storage.0),
        mode == WriteMode::Replace && replaced_storage.1,
    )
}

pub(crate) fn staged_table_write_changes(
    write: &StagedTableWrite,
    had_files: bool,
    had_inlined_rows: bool,
) -> String {
    if write.inlined_flush {
        return format!("inline_flush:{}", write.table_id);
    }
    let changes = TableChanges::of_staged(write);
    table_storage_tokens(
        write.table_id,
        changes.inserted_into,
        changes.inserted_inlined,
        !write.positional_deletes.is_empty()
            || !write.rewritten_deletes.is_empty()
            || !write.dropped_files.is_empty()
            || (write.mode == WriteMode::Replace && had_files),
        !write.inlined_deletes.is_empty()
            || !write.inlined_file_deletes.is_empty()
            || (write.mode == WriteMode::Replace && had_inlined_rows),
    )
}

/// One table's `changes_made` tokens, in official DuckLake's order
/// (`ducklake_transaction_state.cpp`, `WriteSnapshotChanges`):
/// `inserted_into_table`, `deleted_from_table`, `inlined_insert`,
/// `inlined_delete`.
pub(crate) fn table_storage_changes(
    table_id: i64,
    inlined_insert: Option<bool>,
    deleted_files: bool,
    deleted_inlined: bool,
) -> String {
    table_storage_tokens(
        table_id,
        inlined_insert == Some(false),
        inlined_insert == Some(true),
        deleted_files,
        deleted_inlined,
    )
}

/// [`table_storage_changes`] for a write that may insert both Parquet and
/// inlined rows, as a `MERGE` does.
fn table_storage_tokens(
    table_id: i64,
    inserted_files: bool,
    inserted_inlined: bool,
    deleted_files: bool,
    deleted_inlined: bool,
) -> String {
    let mut changes = Vec::new();
    if inserted_files {
        changes.push(format!("inserted_into_table:{table_id}"));
    }
    if deleted_files {
        changes.push(format!("deleted_from_table:{table_id}"));
    }
    if inserted_inlined {
        changes.push(format!("inlined_insert:{table_id}"));
    }
    if deleted_inlined {
        changes.push(format!("inlined_delete:{table_id}"));
    }
    changes.join(",")
}

pub(crate) fn snapshot_has_change(changes: &str, expected: &str) -> bool {
    snapshot_change_tokens(changes).any(|change| change == expected)
}

pub(crate) fn inlined_delete_groups(rows: &[InlinedRowRef]) -> BTreeMap<&str, BTreeSet<i64>> {
    let mut groups = BTreeMap::new();
    for row in rows {
        groups
            .entry(row.table_name.as_str())
            .or_insert_with(BTreeSet::new)
            .insert(row.row_id);
    }
    groups
}

pub(crate) fn quote_snapshot_name(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

pub(crate) fn quote_snapshot_table(schema_name: &str, table_name: &str) -> String {
    format!(
        "{}.{}",
        quote_snapshot_name(schema_name),
        quote_snapshot_name(table_name)
    )
}

/// Optional values stored in a DuckLake snapshot change row.
///
/// The fields map to `author`, `commit_message`, and `commit_extra_info` in
/// `ducklake_snapshot_changes`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SnapshotCommitMetadata {
    author: Option<String>,
    message: Option<String>,
    extra_info: Option<String>,
}

impl SnapshotCommitMetadata {
    /// Creates empty commit metadata.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            author: None,
            message: None,
            extra_info: None,
        }
    }

    /// Sets the snapshot author.
    #[must_use]
    pub fn with_author(mut self, author: impl Into<String>) -> Self {
        self.author = Some(author.into());
        self
    }

    /// Sets the snapshot commit message.
    #[must_use]
    pub fn with_message(mut self, message: impl Into<String>) -> Self {
        self.message = Some(message.into());
        self
    }

    /// Sets opaque extra information for the snapshot.
    #[must_use]
    pub fn with_extra_info(mut self, extra_info: impl Into<String>) -> Self {
        self.extra_info = Some(extra_info.into());
        self
    }

    /// Returns the snapshot author.
    #[must_use]
    pub fn author(&self) -> Option<&str> {
        self.author.as_deref()
    }

    /// Returns the snapshot commit message.
    #[must_use]
    pub fn message(&self) -> Option<&str> {
        self.message.as_deref()
    }

    /// Returns the snapshot extra information.
    #[must_use]
    pub fn extra_info(&self) -> Option<&str> {
        self.extra_info.as_deref()
    }

    fn ensure_supported_by_default(&self) -> Result<()> {
        if self.author.is_some() || self.message.is_some() || self.extra_info.is_some() {
            return Err(DuckLakeError::InvalidConfig(
                "commit metadata is not supported by this metadata writer".to_string(),
            ));
        }
        Ok(())
    }
}

pub(crate) fn inlined_text_value(array: &dyn Array, row: usize) -> Result<String> {
    if matches!(
        array.data_type(),
        DataType::List(_)
            | DataType::LargeList(_)
            | DataType::FixedSizeList(_, _)
            | DataType::Struct(_)
            | DataType::Map(_, _)
    ) {
        return crate::nested_inline::render_text(array, row);
    }
    if array.data_type() == &DataType::FixedSizeBinary(16) {
        let bytes = array
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .expect("Arrow data type and array implementation agree")
            .value(row);
        return uuid::Uuid::from_slice(bytes)
            .map(|value| value.to_string())
            .map_err(|error| DuckLakeError::InvalidConfig(format!("invalid UUID bytes: {error}")));
    }
    if matches!(
        array.data_type(),
        DataType::Date32 | DataType::Timestamp(_, _) | DataType::Time32(_) | DataType::Time64(_)
    ) {
        // DuckDB's text, as official stores an inlined date, time or
        // timestamp: `infinity` and `-infinity`, years before 1 spelled with
        // ` (BC)` and years past 9999 unsigned, a fraction without trailing
        // zeros. A value DuckDB has no such type for is refused rather than
        // stored as text no reader takes.
        let value = datafusion::common::ScalarValue::try_from_array(array, row)?;
        return crate::stats_encode::duckdb_temporal_text(&value).ok_or_else(|| {
            DuckLakeError::InvalidConfig(format!(
                "cannot inline {value:?}: DuckDB has no {} value for it",
                array.data_type()
            ))
        });
    }
    display_value(array, row)
}

/// Arrow's text of the value at `row`, failing where Arrow cannot format it
/// instead of writing its error message as the text.
pub(crate) fn display_value(array: &dyn Array, row: usize) -> Result<String> {
    let options = arrow::util::display::FormatOptions::default();
    let formatter = arrow::util::display::ArrayFormatter::try_new(array, &options)?;
    Ok(formatter.value(row).try_to_string()?)
}

/// Column definition for creating or updating a table's schema.
///
/// Unlike `DuckLakeTableColumn` (used for reading), this struct doesn't have a `column_id`
/// field since IDs are assigned by the catalog during write operations.
#[derive(Debug, Clone)]
pub struct ColumnDef {
    /// Column name
    pub(crate) name: String,
    /// DuckLake type string (e.g., "varchar", "int64", "decimal(10,2)")
    pub(crate) ducklake_type: String,
    /// Whether this column allows NULL values
    pub(crate) is_nullable: bool,
    /// Arrow type retained so nested child names and nullability survive catalog flattening.
    pub(crate) data_type: DataType,
    /// Literal used for files that predate a newly added column
    pub(crate) initial_default: Option<String>,
    /// Literal applied when a write omits this column
    pub(crate) default_value: Option<String>,
    /// Default encoding kind (`literal` when a default is set)
    pub(crate) default_value_type: Option<String>,
    /// SQL dialect recorded for interoperability
    pub(crate) default_value_dialect: Option<String>,
    /// The catalog rows this column and its nested fields copy, depth first,
    /// when it reproduces another table's column: their exact types (`json`,
    /// `geometry`, `timetz`, ... which the Arrow type cannot tell apart),
    /// nullability and defaults.
    pub(crate) catalog_nodes: Option<Vec<CatalogNode>>,
}

/// Tags a registration gives the table it registers
/// ([`MetadataWriter::register_existing_data_files_with_tags`]).
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CarriedTags {
    /// `(key, value)` of the table's tags.
    pub table: Vec<(String, Option<String>)>,
    /// `(column_id, key, value)` of its columns' tags.
    pub columns: Vec<(i64, String, Option<String>)>,
}

impl CarriedTags {
    /// Whether there is no tag to record.
    pub fn is_empty(&self) -> bool {
        self.table.is_empty() && self.columns.is_empty()
    }

    /// The tags in a canonical order, for comparing two sets of them.
    #[cfg_attr(not(feature = "write-postgres"), allow(dead_code))]
    pub(crate) fn sorted(&self) -> SortedTags {
        let mut table = self.table.clone();
        table.sort();
        let mut columns = self.columns.clone();
        columns.sort();
        (table, columns)
    }
}

/// A table's and its columns' tags in canonical order
/// ([`CarriedTags::sorted`]).
#[cfg_attr(not(feature = "write-postgres"), allow(dead_code))]
pub(crate) type SortedTags = (
    Vec<(String, Option<String>)>,
    Vec<(i64, String, Option<String>)>,
);

/// One catalog row a [`ColumnDef`] copies ([`ColumnDef::catalog_nodes`]).
#[derive(Debug, Clone)]
pub(crate) struct CatalogNode {
    pub ducklake_type: String,
    pub is_nullable: bool,
    pub initial_default: Option<String>,
    pub default_value: Option<String>,
    pub default_value_type: Option<String>,
    pub default_value_dialect: Option<String>,
}

impl ColumnDef {
    /// Returns the column name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the DuckLake type string.
    pub fn ducklake_type(&self) -> &str {
        &self.ducklake_type
    }

    /// Returns whether this column allows NULL values.
    pub fn is_nullable(&self) -> bool {
        self.is_nullable
    }

    /// Create a new column definition.
    ///
    /// Validates that `ducklake_type` is a recognized DuckLake type string by converting
    /// it to an Arrow DataType. Returns an error if the type is invalid or unsupported.
    pub fn new(
        name: impl Into<String>,
        ducklake_type: impl Into<String>,
        is_nullable: bool,
    ) -> Result<Self> {
        let name = name.into();
        validate_name(&name, "Column")?;
        let ducklake_type = ducklake_type.into();
        // Validate the type string by attempting to convert it to an Arrow type.
        // We discard the result; we only care that the conversion succeeds.
        let data_type = ducklake_to_arrow_type(&ducklake_type)?;
        Ok(Self {
            name,
            ducklake_type,
            is_nullable,
            data_type,
            initial_default: None,
            default_value: None,
            default_value_type: None,
            default_value_dialect: None,
            catalog_nodes: None,
        })
    }

    /// Create a column definition from an Arrow DataType.
    ///
    /// This is a convenience constructor that converts the Arrow type to a DuckLake type string.
    /// The resulting DuckLake type is guaranteed to be valid since it was derived from a known
    /// Arrow type.
    pub fn from_arrow(
        name: impl Into<String>,
        data_type: &DataType,
        is_nullable: bool,
    ) -> Result<Self> {
        let name = name.into();
        validate_name(&name, "Column")?;
        let ducklake_type = arrow_to_ducklake_type(data_type)?;
        // We use direct struct construction here since the ducklake_type was just
        // produced by arrow_to_ducklake_type, so it is guaranteed to be valid.
        Ok(Self {
            name,
            ducklake_type,
            is_nullable,
            data_type: data_type.clone(),
            initial_default: None,
            default_value: None,
            default_value_type: None,
            default_value_dialect: None,
            catalog_nodes: None,
        })
    }

    /// The column `data_type` named `name` copying the catalog rows `nodes`
    /// (the column's own, then its nested fields', depth first): their types,
    /// nullability and defaults are recorded as they are.
    pub(crate) fn copying(
        name: &str,
        data_type: &DataType,
        nodes: Vec<CatalogNode>,
    ) -> Result<Self> {
        let root = nodes.first().ok_or_else(|| {
            DuckLakeError::Internal(format!("column '{name}' copies no catalog row"))
        })?;
        let mut column = Self::from_arrow(name, data_type, root.is_nullable)?;
        column.initial_default.clone_from(&root.initial_default);
        column.default_value.clone_from(&root.default_value);
        column
            .default_value_type
            .clone_from(&root.default_value_type);
        column
            .default_value_dialect
            .clone_from(&root.default_value_dialect);
        column.catalog_nodes = Some(nodes);
        Ok(column)
    }

    /// Set a DuckLake literal default for this column.
    pub fn with_default(mut self, value: impl Into<String>) -> Result<Self> {
        let value = value.into();
        let data_type = ducklake_to_arrow_type(&self.ducklake_type)?;
        if crate::types::parse_ducklake_default_scalar(&value, &data_type).is_none() {
            return Err(DuckLakeError::InvalidConfig(format!(
                "Cannot decode default '{value}' for column '{}' as {data_type}",
                self.name
            )));
        }
        self.initial_default = Some(value.clone());
        self.default_value = Some(value);
        self.default_value_type = Some("literal".to_string());
        self.default_value_dialect = Some("duckdb".to_string());
        Ok(self)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CatalogColumnDef {
    pub name: String,
    pub ducklake_type: String,
    pub logical_type: String,
    pub is_nullable: bool,
    pub parent_index: Option<usize>,
    pub initial_default: Option<String>,
    pub default_value: Option<String>,
    pub default_value_type: Option<String>,
    pub default_value_dialect: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct ExistingCatalogColumn {
    pub column_id: i64,
    pub name: String,
    pub ducklake_type: String,
    pub parent_column: Option<i64>,
}

/// The names of `existing`'s top-level columns a write proposing
/// `column_ids` drops.
pub(crate) fn dropped_top_level_columns<'a>(
    existing: &'a [ExistingCatalogColumn],
    column_ids: &[i64],
) -> Vec<&'a str> {
    existing
        .iter()
        .filter(|column| column.parent_column.is_none() && !column_ids.contains(&column.column_id))
        .map(|column| column.name.as_str())
        .collect()
}

pub(crate) fn catalog_column_defs(columns: &[ColumnDef]) -> Result<Vec<CatalogColumnDef>> {
    let mut result = Vec::new();
    for column in columns {
        let root_index = result.len();
        append_column_def(
            &column.name,
            &column.data_type,
            column.is_nullable,
            None,
            &mut result,
        )?;
        let root = &mut result[root_index];
        root.initial_default.clone_from(&column.initial_default);
        root.default_value.clone_from(&column.default_value);
        root.default_value_type
            .clone_from(&column.default_value_type);
        root.default_value_dialect
            .clone_from(&column.default_value_dialect);
        if let Some(nodes) = &column.catalog_nodes {
            let defs = &mut result[root_index..];
            if defs.len() != nodes.len() {
                return Err(DuckLakeError::Internal(format!(
                    "column '{}' copies {} catalog rows for {} nodes",
                    column.name,
                    nodes.len(),
                    defs.len()
                )));
            }
            for (def, node) in defs.iter_mut().zip(nodes) {
                def.ducklake_type.clone_from(&node.ducklake_type);
                def.is_nullable = node.is_nullable;
                def.initial_default.clone_from(&node.initial_default);
                def.default_value.clone_from(&node.default_value);
                def.default_value_type.clone_from(&node.default_value_type);
                def.default_value_dialect
                    .clone_from(&node.default_value_dialect);
            }
        }
    }
    Ok(result)
}

fn append_column_def(
    name: &str,
    data_type: &DataType,
    is_nullable: bool,
    parent_index: Option<usize>,
    result: &mut Vec<CatalogColumnDef>,
) -> Result<()> {
    let index = result.len();
    result.push(CatalogColumnDef {
        name: name.to_string(),
        ducklake_type: catalog_type_name(data_type)?,
        logical_type: arrow_to_ducklake_type(data_type)?,
        is_nullable,
        parent_index,
        initial_default: None,
        default_value: None,
        default_value_type: None,
        default_value_dialect: None,
    });
    match data_type {
        DataType::List(field) | DataType::LargeList(field) | DataType::FixedSizeList(field, _) => {
            append_column_def(
                "element",
                field.data_type(),
                field.is_nullable(),
                Some(index),
                result,
            )
        },
        DataType::Struct(fields) => {
            for field in fields {
                append_column_def(
                    field.name(),
                    field.data_type(),
                    field.is_nullable(),
                    Some(index),
                    result,
                )?;
            }
            Ok(())
        },
        DataType::Map(entries, _) => {
            let DataType::Struct(fields) = entries.data_type() else {
                return Err(DuckLakeError::UnsupportedType(
                    "Arrow map entries must be a struct".to_string(),
                ));
            };
            let [key, value] = fields.as_ref() else {
                return Err(DuckLakeError::UnsupportedType(
                    "Arrow maps must have key and value fields".to_string(),
                ));
            };
            append_column_def("key", key.data_type(), false, Some(index), result)?;
            append_column_def(
                "value",
                value.data_type(),
                value.is_nullable(),
                Some(index),
                result,
            )
        },
        _ => Ok(()),
    }
}

pub(crate) fn catalog_column_type_equal(existing_type: &str, proposed: &CatalogColumnDef) -> bool {
    existing_type.eq_ignore_ascii_case(&proposed.ducklake_type)
        || crate::types::types_equal_canonical(existing_type, &proposed.ducklake_type)
        || catalog_column_type_requires_migration(existing_type, proposed)
}

pub(crate) fn catalog_column_type_requires_migration(
    existing_type: &str,
    proposed: &CatalogColumnDef,
) -> bool {
    proposed.ducklake_type == "list"
        && existing_type
            .trim()
            .to_ascii_lowercase()
            .starts_with("list<")
        && crate::types::types_equal_canonical(existing_type, &proposed.logical_type)
}

fn catalog_type_name(data_type: &DataType) -> Result<String> {
    match data_type {
        DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _) => {
            Ok("list".to_string())
        },
        DataType::Struct(_) => Ok("struct".to_string()),
        DataType::Map(_, _) => Ok("map".to_string()),
        _ => arrow_to_ducklake_type(data_type),
    }
}

/// Every catalog field of `columns` with its field id and DuckLake type, depth
/// first as [`catalog_column_defs`] lists them; `field_ids` is in that order.
pub(crate) fn catalog_fields(
    columns: &[ColumnDef],
    field_ids: &[i64],
) -> Result<Vec<(i64, String)>> {
    let defs = catalog_column_defs(columns)?;
    if defs.len() != field_ids.len() {
        return Err(DuckLakeError::Internal(format!(
            "catalog column count {} does not match field id count {}",
            defs.len(),
            field_ids.len()
        )));
    }
    Ok(field_ids
        .iter()
        .copied()
        .zip(defs.into_iter().map(|def| def.ducklake_type))
        .collect())
}

/// Refuse `column_stats` of one data file that describe a column more than
/// once: the catalog keeps one statistics row per column per file, as
/// official's per-file statistics hold one entry per column, and the
/// table-wide roll-up would otherwise merge rows that disagree.
pub(crate) fn reject_duplicate_column_stats(column_stats: &[ColumnStat]) -> Result<()> {
    let mut seen = std::collections::HashSet::with_capacity(column_stats.len());
    for stat in column_stats {
        if !seen.insert(stat.column_id) {
            return Err(DuckLakeError::InvalidConfig(format!(
                "a data file carries statistics for column_id {} more than once; \
                 one statistics row per column per file is allowed",
                stat.column_id
            )));
        }
    }
    Ok(())
}

/// The `ducklake_file_column_stats` rows of each of `files`, in commit order,
/// as the table-wide roll-up merges them
/// ([`crate::stats_encode::merge_file_column_stats`]).
pub(crate) fn file_column_stats<'a>(
    files: impl IntoIterator<Item = &'a DataFileInfo>,
) -> Vec<Vec<crate::stats_encode::FileColumnStat>> {
    files
        .into_iter()
        .map(|file| {
            file.column_stats
                .iter()
                .map(|stat| crate::stats_encode::FileColumnStat {
                    column_id: stat.column_id,
                    min_value: stat.min_value.clone(),
                    max_value: stat.max_value.clone(),
                    null_count: stat.null_count,
                    contains_nan: stat.contains_nan,
                    value_count: stat.value_count,
                })
                .collect()
        })
        .collect()
}

/// Whether the catalog is encrypted, from the values of its global
/// `encrypted` option in the order official loads them: the last decides, and
/// a value other than exactly `true` or `false` fails, as official's attach
/// does.
pub(crate) fn encrypted_option(values: &[String]) -> Result<bool> {
    match values.last().map(String::as_str) {
        None | Some("false") => Ok(false),
        Some("true") => Ok(true),
        Some(_) => Err(DuckLakeError::Unsupported(
            "Encrypted should be either true or false".to_string(),
        )),
    }
}

/// How the statistics of field `field_id` among `fields` compare.
pub(crate) fn stat_kind_of(
    fields: &[(i64, String)],
    field_id: i64,
) -> crate::stats_encode::StatKind {
    fields
        .iter()
        .find(|(id, _)| *id == field_id)
        .map_or(crate::stats_encode::StatKind::Text, |(_, ducklake_type)| {
            crate::stats_encode::StatKind::of_ducklake_type(ducklake_type)
        })
}

/// The `ducklake_table_column_stats` rows official inserts when fields are
/// added to a table that holds `count` rows (`GetAddedFieldStats`): the rows
/// written before a field read its initial default, so a top-level column
/// with a default other than NULL gets that value as both bounds, a field
/// that reads NULL is all NULL, and any other field's statistics are unknown.
/// `columns` are the table's columns flattened depth first with their field
/// ids in `column_ids`; `added` are the new fields' ids.
pub(crate) fn added_field_stats(
    columns: &[CatalogColumnDef],
    column_ids: &[i64],
    added: &std::collections::BTreeSet<i64>,
    count: u64,
) -> Vec<crate::stats_encode::GlobalColumnStat> {
    use crate::stats_encode::ColumnStats;

    /// Types whose bounds official keeps in `extra_stats`.
    fn has_extra_stats(column: &CatalogColumnDef) -> bool {
        matches!(
            column.ducklake_type.trim().to_ascii_lowercase().as_str(),
            "geometry" | "variant"
        )
    }
    /// Official's `DuckLakeMissingField::Collect` and `AddStats`: the leaf
    /// fields of a missing field, whose own value reads as NULL when
    /// `reads_null`; the fields of a missing parent read as NULL.
    fn collect(
        columns: &[CatalogColumnDef],
        column_ids: &[i64],
        index: usize,
        reads_null: bool,
        repeated: bool,
        count: u64,
        out: &mut Vec<crate::stats_encode::GlobalColumnStat>,
    ) {
        let children: Vec<usize> = (0..columns.len())
            .filter(|child| columns[*child].parent_index == Some(index))
            .collect();
        if !children.is_empty() {
            for child in children {
                collect(columns, column_ids, child, true, repeated, count, out);
            }
            return;
        }
        let stats = if reads_null {
            let mut stats = ColumnStats::from_constant(None, count);
            if repeated {
                stats.num_values = None;
                stats.null_count = None;
            }
            stats
        } else if has_extra_stats(&columns[index]) {
            return;
        } else {
            ColumnStats::unknown()
        };
        out.push(stats.to_global(column_ids[index]));
    }
    fn visit(
        columns: &[CatalogColumnDef],
        column_ids: &[i64],
        added: &std::collections::BTreeSet<i64>,
        index: usize,
        repeated: bool,
        count: u64,
        out: &mut Vec<crate::stats_encode::GlobalColumnStat>,
    ) {
        let column = &columns[index];
        let top_level = column.parent_index.is_none();
        if !added.contains(&column_ids[index]) {
            // The elements of a list or map do not have one value per row.
            let child_repeated =
                repeated || !column.ducklake_type.trim().eq_ignore_ascii_case("struct");
            for child in 0..columns.len() {
                if columns[child].parent_index == Some(index) {
                    visit(
                        columns,
                        column_ids,
                        added,
                        child,
                        child_repeated,
                        count,
                        out,
                    );
                }
            }
            return;
        }
        match &column.initial_default {
            Some(default) if top_level && !has_extra_stats(column) => out.push(
                ColumnStats::from_constant(Some(default), count).to_global(column_ids[index]),
            ),
            default => collect(
                columns,
                column_ids,
                index,
                default.is_none(),
                repeated,
                count,
                out,
            ),
        }
    }

    let mut out = Vec::new();
    for index in 0..columns.len().min(column_ids.len()) {
        if columns[index].parent_index.is_none() {
            visit(columns, column_ids, added, index, false, count, &mut out);
        }
    }
    out
}

/// The catalog's newest snapshot: inside a commit, the one being written.
const COMMIT_SNAPSHOT: &str = "(SELECT MAX(snapshot_id) FROM ducklake_snapshot)";

fn id_list(ids: &std::collections::BTreeSet<i64>) -> String {
    ids.iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// The data files of `f` that were live before the commit being written, as
/// official's `ResolveNullOnlyBounds` reads them before it applies its
/// changes: not the commit's new files, and still the ones it drops.
fn live_before_commit() -> String {
    format!(
        "(f.end_snapshot IS NULL OR f.end_snapshot = {COMMIT_SNAPSHOT}) \
         AND f.begin_snapshot < {COMMIT_SNAPSHOT}"
    )
}

/// Official's `GetColumnsWithRecordedValuesSql`: the columns among `columns` a
/// live file records a value of, or holds the default of because it was
/// written before the column was added with a default other than NULL. Each
/// row is the column id, twice.
pub(crate) fn columns_with_recorded_values_sql(
    table_id: i64,
    columns: &std::collections::BTreeSet<i64>,
) -> String {
    let ids = id_list(columns);
    let live = live_before_commit();
    format!(
        "SELECT s.column_id, s.column_id
         FROM ducklake_file_column_stats s
         JOIN ducklake_data_file f ON f.data_file_id = s.data_file_id AND {live}
         WHERE s.table_id = {table_id} AND s.column_id IN ({ids})
           AND (s.value_count IS NULL OR s.value_count > 0)
         UNION
         SELECT c.column_id, c.column_id
         FROM ducklake_column c
         JOIN ducklake_data_file f
             ON f.table_id = c.table_id AND {live}
             AND COALESCE(f.partial_max, f.begin_snapshot) < c.begin_snapshot
         WHERE c.table_id = {table_id} AND c.column_id IN ({ids})
           AND c.initial_default IS NOT NULL"
    )
}

/// Official's `GetColumnsWithFileValuesSql`, with the defaults of its
/// `GetColumnDefaultsSql` joined in: the columns among `columns` a live file
/// may hold a value of. A file without statistics of a column holds values of
/// it unless it was written before the column was added with a NULL default.
/// Each row is the column id, twice.
pub(crate) fn columns_with_file_values_sql(
    table_id: i64,
    columns: &std::collections::BTreeSet<i64>,
) -> String {
    let ids = id_list(columns);
    let live = live_before_commit();
    format!(
        "SELECT DISTINCT c.column_id, c.column_id
         FROM (SELECT column_id, MIN(begin_snapshot) AS added,
                      COUNT(initial_default) AS value_defaults
               FROM ducklake_column
               WHERE table_id = {table_id} AND column_id IN ({ids})
               GROUP BY column_id) c
         CROSS JOIN ducklake_data_file f
         LEFT JOIN ducklake_file_column_stats s
             ON s.data_file_id = f.data_file_id AND s.column_id = c.column_id
         WHERE f.table_id = {table_id} AND {live} AND CASE
             WHEN s.data_file_id IS NULL
                 THEN c.value_defaults > 0
                      OR COALESCE(f.partial_max, f.begin_snapshot) >= c.added
             ELSE s.value_count IS NULL OR s.value_count > 0
         END"
    )
}

/// The columns among `columns` some version of which has a default other than
/// NULL (`value_defaults`), or is a top-level column (`!value_defaults`), from
/// official's `GetColumnDefaultsSql`. Each row is the column id, twice.
pub(crate) fn column_defaults_sql(
    table_id: i64,
    columns: &std::collections::BTreeSet<i64>,
    value_defaults: bool,
) -> String {
    let ids = id_list(columns);
    let filter = if value_defaults {
        "initial_default IS NOT NULL"
    } else {
        "parent_column IS NULL"
    };
    format!(
        "SELECT DISTINCT column_id, column_id FROM ducklake_column
         WHERE table_id = {table_id} AND column_id IN ({ids}) AND {filter}"
    )
}

/// Official's `GetInlinedTableColumnsSql` for one table: each of its inlined
/// data tables with the name and id of every top-level column it holds, and
/// how far the snapshot that began its schema version lies before the commit
/// being written (zero for a table of a schema version this commit begins).
pub(crate) fn inlined_table_columns_sql(table_id: i64) -> String {
    format!(
        "WITH inlined AS (
             SELECT idt.table_id, idt.table_name, COALESCE(sv.begin_snapshot, (
                 SELECT MIN(t.begin_snapshot) FROM ducklake_table t
                 WHERE t.table_id = idt.table_id
             )) AS snapshot_id
             FROM ducklake_inlined_data_tables idt
             LEFT JOIN ducklake_schema_versions sv
                 ON sv.table_id = idt.table_id AND sv.schema_version = idt.schema_version
             WHERE idt.table_id = {table_id}
         )
         SELECT inlined.table_name, col.column_name, col.column_id,
                {COMMIT_SNAPSHOT} - inlined.snapshot_id
         FROM inlined
         JOIN ducklake_column col
             ON col.table_id = inlined.table_id AND col.parent_column IS NULL
         WHERE col.begin_snapshot <= inlined.snapshot_id
           AND (col.end_snapshot IS NULL OR col.end_snapshot > inlined.snapshot_id)"
    )
}

/// A count of the live rows of an inlined data table that may hold a value of
/// a column, as official's `GetInlinedValuesSql` counts them.
pub(crate) struct InlinedValueCheck {
    pub column_id: i64,
    /// The column of the inlined data table to count the values of; `None`
    /// counts its rows.
    pub column_name: Option<String>,
}

/// The checks official's `RemoveColumnsWithInlinedValues` runs on the inlined
/// data table `table_name` for `columns`: a top-level column the table holds
/// is counted by its values, one it does not hold reads its NULL default
/// there and is not checked, and a nested field, or a column with a default
/// other than NULL, by the table's rows. `held` are the rows of
/// [`inlined_table_columns_sql`]. A table of a schema version the commit
/// being written begins holds only that commit's rows, which official's check
/// runs before, so it is not checked.
pub(crate) fn inlined_value_checks(
    table_name: &str,
    columns: &std::collections::BTreeSet<i64>,
    top_level: &std::collections::BTreeSet<i64>,
    value_defaults: &std::collections::BTreeSet<i64>,
    held: &[(String, String, i64, i64)],
) -> Vec<InlinedValueCheck> {
    let mut checks = Vec::new();
    if held
        .iter()
        .any(|(table, _, _, before_commit)| table == table_name && *before_commit <= 0)
    {
        return checks;
    }
    for column_id in columns {
        let mut column_name = None;
        if top_level.contains(column_id) {
            let held_as = held
                .iter()
                .find(|(table, _, id, _)| table == table_name && id == column_id)
                .map(|(_, name, _, _)| name.clone());
            if held_as.is_none() && !value_defaults.contains(column_id) {
                continue;
            }
            column_name = held_as;
        }
        checks.push(InlinedValueCheck {
            column_id: *column_id,
            column_name,
        });
    }
    checks
}

/// The count [`InlinedValueCheck`] asks for, over the rows of `table` that
/// were live before the commit being written (see [`live_before_commit`]).
/// `table`, `column`, `begin` and `end` are quoted identifiers. Each row is
/// the count, twice.
pub(crate) fn inlined_value_count_sql(
    table: &str,
    column: Option<&str>,
    begin: &str,
    end: &str,
) -> String {
    let counted = column.unwrap_or("*");
    format!(
        "SELECT COUNT({counted}), COUNT({counted}) FROM {table}
         WHERE ({end} IS NULL OR {end} = {COMMIT_SNAPSHOT}) AND {begin} < {COMMIT_SNAPSHOT}"
    )
}

/// Official's `RefreshTableSizesSql`: set the table's `file_size_bytes` to the
/// size of its live data files, as a compaction does, whose outputs differ in
/// size from their sources.
pub(crate) fn refresh_table_size_sql(table_id: i64) -> String {
    format!(
        "UPDATE ducklake_table_stats SET file_size_bytes = (
             SELECT COALESCE(SUM(data.file_size_bytes), 0)
             FROM ducklake_data_file data
             WHERE data.table_id = {table_id} AND data.end_snapshot IS NULL
         ) WHERE table_id = {table_id}"
    )
}

/// `ducklake_table_stats` after a commit dropped data files holding
/// `dropped_rows` rows in `dropped_bytes` bytes, as official's
/// `ApplyDroppedFileStats` leaves it.
pub(crate) struct TableStatsAfterDrop {
    /// `None` while the count is unknown.
    pub record_count: Option<i64>,
    /// `None` when the stored size was smaller than the dropped files', so
    /// it is read back from the live data files.
    pub file_size_bytes: Option<i64>,
    /// Whether the table may still hold rows. Its column statistics are then
    /// removed, and reset otherwise (see
    /// [`crate::stats_encode::column_stats_after_dropped_files`]).
    pub live_rows_remain: bool,
}

pub(crate) fn table_stats_after_dropped_files(
    record_count: Option<i64>,
    file_size_bytes: i64,
    dropped_rows: i64,
    dropped_bytes: i64,
) -> Result<TableStatsAfterDrop> {
    let record_count = match record_count {
        Some(count) if dropped_rows > count => {
            return Err(DuckLakeError::Internal(
                "Dropped DuckLake file stats exceed current table stats".to_string(),
            ));
        },
        Some(count) => Some(count - dropped_rows),
        None => None,
    };
    let live_rows_remain = record_count.is_none_or(|count| count > 0);
    let file_size_bytes = if !live_rows_remain {
        Some(0)
    } else if dropped_bytes > file_size_bytes {
        None
    } else {
        Some(file_size_bytes - dropped_bytes)
    };
    Ok(TableStatsAfterDrop {
        record_count,
        file_size_bytes,
        live_rows_remain,
    })
}

pub(crate) fn top_level_column_ids(
    columns: &[CatalogColumnDef],
    field_ids: &[i64],
) -> Result<Vec<i64>> {
    if columns.len() != field_ids.len() {
        return Err(DuckLakeError::Internal(format!(
            "catalog column count {} does not match field id count {}",
            columns.len(),
            field_ids.len()
        )));
    }
    Ok(columns
        .iter()
        .zip(field_ids)
        .filter_map(|(column, field_id)| column.parent_index.is_none().then_some(*field_id))
        .collect())
}

pub(crate) fn assign_column_ids(
    proposed: &[CatalogColumnDef],
    existing: &[ExistingCatalogColumn],
    fresh_ids: &[i64],
) -> Result<Vec<i64>> {
    if proposed.len() != fresh_ids.len() {
        return Err(DuckLakeError::Internal(format!(
            "proposed column count {} does not match reserved id count {}",
            proposed.len(),
            fresh_ids.len()
        )));
    }
    let mut existing_paths: HashMap<i64, Vec<String>> = HashMap::new();
    let mut unresolved = existing.iter().collect::<Vec<_>>();
    while !unresolved.is_empty() {
        let before = unresolved.len();
        unresolved.retain(|column| {
            let parent_path = match column.parent_column {
                Some(parent_id) => match existing_paths.get(&parent_id) {
                    Some(path) => path.clone(),
                    None => return true,
                },
                None => Vec::new(),
            };
            let mut path = parent_path;
            path.push(column.name.clone());
            existing_paths.insert(column.column_id, path);
            false
        });
        if unresolved.len() == before {
            return Err(DuckLakeError::InvalidConfig(
                "Catalog contains an orphaned or cyclic nested column".to_string(),
            ));
        }
    }
    if existing_paths.len() != existing.len() {
        return Err(DuckLakeError::InvalidConfig(
            "Catalog contains duplicate column ids".to_string(),
        ));
    }
    let mut existing_by_path = HashMap::new();
    for column in existing {
        let path = existing_paths
            .get(&column.column_id)
            .expect("every existing column path was resolved")
            .clone();
        if existing_by_path.insert(path, column.column_id).is_some() {
            return Err(DuckLakeError::InvalidConfig(
                "Catalog contains duplicate nested column paths".to_string(),
            ));
        }
    }
    let mut proposed_paths: Vec<Vec<String>> = Vec::with_capacity(proposed.len());
    let mut proposed_path_set = HashSet::with_capacity(proposed.len());
    for column in proposed {
        let mut path = column
            .parent_index
            .map(|parent_index| proposed_paths[parent_index].clone())
            .unwrap_or_default();
        path.push(column.name.clone());
        if !proposed_path_set.insert(path.clone()) {
            return Err(DuckLakeError::InvalidConfig(
                "Proposed schema contains duplicate nested column paths".to_string(),
            ));
        }
        proposed_paths.push(path);
    }
    Ok(proposed_paths
        .iter()
        .zip(fresh_ids)
        .map(|(path, fresh_id)| existing_by_path.get(path).copied().unwrap_or(*fresh_id))
        .collect())
}

/// Whether `proposed` (depth first, with `field_ids`) changes the live
/// columns `existing` (ordered by `column_order`, with
/// `existing_nullability`): a commit carrying it is DDL.
///
/// Columns are matched by id, never by position: official DuckLake numbers
/// `column_order` by column id, so a struct field added after a later
/// top-level column sorts after it, where a depth-first listing puts it
/// before. A column differs in its name, type (beyond a widening a promote
/// already made), parent, top-level nullability, or its place among its
/// siblings. A nested field's nullability is not compared: the Arrow schema a
/// data write proposes reads nested fields as nullable whatever the catalog
/// says.
pub(crate) fn catalog_columns_differ(
    existing: &[ExistingCatalogColumn],
    existing_nullability: &[bool],
    proposed: &[CatalogColumnDef],
    field_ids: &[i64],
) -> bool {
    if existing.len() != proposed.len()
        || existing.len() != existing_nullability.len()
        || proposed.len() != field_ids.len()
    {
        return true;
    }
    let by_id: HashMap<i64, (&ExistingCatalogColumn, bool)> = existing
        .iter()
        .zip(existing_nullability)
        .map(|(column, nullable)| (column.column_id, (column, *nullable)))
        .collect();
    let column_differs = proposed.iter().zip(field_ids).any(|(proposed, field_id)| {
        let Some((existing, existing_nullable)) = by_id.get(field_id) else {
            return true;
        };
        let parent_id = proposed.parent_index.map(|index| field_ids[index]);
        let same_type = catalog_column_type_equal(&existing.ducklake_type, proposed)
            || crate::types::is_promotable(&proposed.ducklake_type, &existing.ducklake_type);
        existing.name != proposed.name
            || !same_type
            || (proposed.parent_index.is_none() && *existing_nullable != proposed.is_nullable)
            || existing.parent_column != parent_id
    });
    column_differs || !keeps_sibling_order(existing, proposed, field_ids)
}

/// Whether a staged write's columns (`proposed`, depth first, with
/// `field_ids`) are still the live ones (`existing`, with
/// `existing_nullability`), matched by id: the same columns, types and
/// parents, and the same top-level nullability. Order is not compared: a
/// staged batch binds its columns by id.
pub(crate) fn staged_columns_match(
    existing: &[ExistingCatalogColumn],
    existing_nullability: &[bool],
    proposed: &[CatalogColumnDef],
    field_ids: &[i64],
) -> bool {
    if existing.len() != proposed.len()
        || existing.len() != existing_nullability.len()
        || proposed.len() != field_ids.len()
    {
        return false;
    }
    let by_id: HashMap<i64, (&ExistingCatalogColumn, bool)> = existing
        .iter()
        .zip(existing_nullability)
        .map(|(column, nullable)| (column.column_id, (column, *nullable)))
        .collect();
    proposed.iter().zip(field_ids).all(|(proposed, field_id)| {
        let Some((existing, existing_nullable)) = by_id.get(field_id) else {
            return false;
        };
        catalog_column_type_equal(&existing.ducklake_type, proposed)
            && (proposed.parent_index.is_some() || *existing_nullable == proposed.is_nullable)
            && existing.parent_column == proposed.parent_index.map(|index| field_ids[index])
    })
}

/// Whether the proposed columns keep the live ones (`existing`, ordered by
/// `column_order`) in their order among their siblings.
fn keeps_sibling_order(
    existing: &[ExistingCatalogColumn],
    proposed: &[CatalogColumnDef],
    field_ids: &[i64],
) -> bool {
    let live: HashSet<i64> = existing.iter().map(|column| column.column_id).collect();
    let proposed_ids: HashSet<i64> = field_ids.iter().copied().collect();
    let mut existing_siblings: HashMap<Option<i64>, Vec<i64>> = HashMap::new();
    for column in existing
        .iter()
        .filter(|column| proposed_ids.contains(&column.column_id))
    {
        existing_siblings
            .entry(column.parent_column)
            .or_default()
            .push(column.column_id);
    }
    let mut proposed_siblings: HashMap<Option<i64>, Vec<i64>> = HashMap::new();
    for (column, field_id) in proposed.iter().zip(field_ids) {
        if live.contains(field_id) {
            proposed_siblings
                .entry(column.parent_index.map(|index| field_ids[index]))
                .or_default()
                .push(*field_id);
        }
    }
    proposed_siblings == existing_siblings
}

/// The `column_order` each proposed column (depth first, with `field_ids`)
/// takes, given the live columns `existing` (with `existing_orders`). A live
/// column keeps its order and a new one takes its column id, as official
/// numbers every column it creates (`column_order = column_id`), so a commit
/// renumbers no live column. Only when that would not order some column's
/// siblings as proposed (a live column moved among them, or a new one placed
/// before a live one numbered higher) does every column take its depth-first
/// position, an order official, which never reorders columns, has no rule
/// for.
pub(crate) fn proposed_column_orders(
    existing: &[ExistingCatalogColumn],
    existing_orders: &[i64],
    proposed: &[CatalogColumnDef],
    field_ids: &[i64],
) -> Vec<i64> {
    let current: HashMap<i64, i64> = existing
        .iter()
        .zip(existing_orders)
        .map(|(column, order)| (column.column_id, *order))
        .collect();
    let orders: Vec<i64> = field_ids
        .iter()
        .map(|field_id| current.get(field_id).copied().unwrap_or(*field_id))
        .collect();
    // The last order given among each parent's children, in proposed order.
    let mut last: HashMap<Option<usize>, i64> = HashMap::new();
    let ordered = proposed.iter().zip(&orders).all(|(column, order)| {
        let previous = last.insert(column.parent_index, *order);
        previous.is_none_or(|previous| previous < *order)
    });
    if ordered {
        orders
    } else {
        (0..proposed.len() as i64).collect()
    }
}

/// Whether `proposed` is a *schema change* relative to `existing` — i.e. whether a
/// commit carrying it is DDL (and must bump `schema_version`) rather than a pure
/// data write (which carries `schema_version` forward).
///
/// `existing` is the table's currently-live columns as `(name, ducklake_type,
/// nullable)`, ordered by `column_order`; `proposed` is the incoming schema. The
/// comparison is positional, mirroring upstream's per-column diff.
///
/// A same-name type difference is NOT treated as a change when it's the benign
/// Append-vs-promote race: a data write that PASSED the begin-time type reject (its
/// staged type matched the type AT BEGIN) but whose column a concurrent promote
/// widened before this commit. The staged (narrower) type losslessly widens to the
/// committed type and is served via cast-on-read, so it must NOT bump
/// `schema_version`. We accept canonical-equal OR staged-widens-to-committed;
/// anything else is real DDL. (Not `types_compatible`, which would also accept
/// committed-widens-to-staged and wrongly classify the race as DDL.)
///
#[cfg(test)]
pub(crate) fn columns_differ(existing: &[(String, String, bool)], proposed: &[ColumnDef]) -> bool {
    if existing.len() != proposed.len() {
        return true;
    }
    for ((ex_name, ex_type, ex_nullable), new_col) in existing.iter().zip(proposed.iter()) {
        if ex_name != &new_col.name {
            return true;
        }
        let same_type = crate::types::types_equal_canonical(ex_type, &new_col.ducklake_type)
            || crate::types::is_promotable(&new_col.ducklake_type, ex_type);
        if !same_type {
            return true;
        }
        if *ex_nullable != new_col.is_nullable {
            return true;
        }
    }
    false
}

/// Per-column statistics for one data file, persisted to
/// `ducklake_file_column_stats` and used for file-level pruning.
///
/// Mirrors the official DuckLake row shape. `min_value` / `max_value` are the
/// DuckDB-canonical `VARCHAR` encoding of the bounds (see
/// [`crate::stats_encode`]); `None` means SQL `NULL` — DuckLake keeps (never
/// prunes) a file whose bound is NULL, so `None` is always the safe value for a
/// type or value we cannot faithfully encode.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnStat {
    /// Catalog `column_id` (DuckLake field id) this stat describes.
    pub column_id: i64,
    /// Minimum value, DuckDB-canonical `VARCHAR`, or `None` for SQL `NULL`.
    pub min_value: Option<String>,
    /// Maximum value, DuckDB-canonical `VARCHAR`, or `None` for SQL `NULL`.
    pub max_value: Option<String>,
    /// Number of NULL values in this column across the file.
    pub null_count: Option<i64>,
    /// Number of non-NULL values in this column across the file.
    pub value_count: Option<i64>,
    /// For `FLOAT`/`DOUBLE` columns: whether any NaN is present. `None` for
    /// non-floating columns, and for float columns whose NaN state is unknown
    /// (footer-only harvests — the parquet footer carries no NaN signal). The
    /// bounds leave NaN out, as DuckLake's do, so readers may only trust a
    /// float bound when this is `false`, since NaN sorts above every value.
    pub contains_nan: Option<bool>,
    /// Total compressed size of the column in bytes, summed over the file's
    /// column chunks (parquet `total_compressed_size`).
    pub column_size_bytes: Option<i64>,
}

/// How a committed file's `ducklake_data_file.row_id_start` is decided.
///
/// A file's rowids come either from a catalog range (`row_id_start + position`,
/// what an INSERT records) or from an embedded parquet column tagged with
/// [`ROW_ID_PARQUET_FIELD_ID`](crate::row_id::ROW_ID_PARQUET_FIELD_ID), which
/// records `row_id_start = NULL`. The read path picks from the parquet footer
/// alone, so a range on an embedded-rowid file is never read back, and misleads
/// anything that resolves a rowid through catalog ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RowIdStart {
    /// Fresh range off `next_row_id`, advancing it by `record_count`.
    #[default]
    Assign,
    /// SQL `NULL`: the file carries its own rowids, so nothing is minted.
    Embedded,
    /// Store this value as-is, adopted from the catalog the file came from.
    /// Carries the SOURCE's id space — see the precondition on
    /// [`DataFileInfo::with_source_row_id_start`].
    Preserved(i64),
}

/// Information about a data file to register in the catalog.
///
/// This struct contains the metadata needed to register a Parquet file in the DuckLake catalog.
#[derive(Debug, Clone)]
pub struct DataFileInfo {
    /// Path to the file (relative to table path or absolute)
    pub path: String,
    /// Whether the path is relative to the table's path
    pub path_is_relative: bool,
    /// Size of the file in bytes
    pub file_size_bytes: i64,
    /// Size of the Parquet footer in bytes (optimization hint for reads)
    pub footer_size: Option<i64>,
    /// Number of records in the file
    pub record_count: i64,
    /// Per-column statistics (min/max/null counts) to persist to
    /// `ducklake_file_column_stats`. Empty when stats were not computed (e.g. a
    /// caller that predates stats support); backends must treat an empty vector
    /// as "no stats rows for this file", which is spec-safe. A promote
    /// ([`MetadataWriter::register_existing_data_files`]) stores them as given
    /// and requires each `column_id` to be one of the adopted ids.
    pub column_stats: Vec<ColumnStat>,
    /// The partition spec generation (`ducklake_partition_info.partition_id`) this
    /// file was written under, or `None` for a file of an unpartitioned table.
    /// When set, the backend stores it on the `ducklake_data_file` row.
    pub partition_id: Option<i64>,
    /// The file's partition values as `(partition_key_index, value)` — the single
    /// transformed value every row in the file shares for each partition key,
    /// DuckDB-canonical VARCHAR (`None` == SQL NULL). Persisted to
    /// `ducklake_file_partition_value`. Empty for an unpartitioned file.
    pub partition_values: Vec<(i32, Option<String>)>,
    /// Which catalog owns the physical object, on the multicatalog Postgres layout.
    ///
    /// `None` — the catalog this file is registered in owns it, and reclaims it
    /// through its own expire, compaction and cleanup. That covers every file this
    /// crate writes, whether the path is stored relative to the table (the usual
    /// shape) or absolute — a [`DuckLakeTableWriter::begin_write_to_path`] target
    /// is absolute and may sit outside `data_path` entirely, and is still owned.
    ///
    /// `Some(id)` — the row is a *reference* to a file catalog `id` owns, which a
    /// database fork registers instead of copying the object. The registering
    /// catalog then never schedules or deletes it, and the owner's cleanup holds
    /// its own reclaim back for as long as the reference stands.
    ///
    /// Read only by [`MetadataWriter::register_existing_data_file_with_delete`] on
    /// multicatalog Postgres; every other backend and write path ignores it.
    ///
    /// [`DuckLakeTableWriter::begin_write_to_path`]: crate::DuckLakeTableWriter::begin_write_to_path
    pub owner_catalog_id: Option<i64>,
    /// How this file's `row_id_start` is decided at commit.
    pub row_id_start: RowIdStart,
    /// Raise the destination's `next_row_id` to at least this before the range is
    /// drawn, as a max so the allocator stays monotonic. Needed with
    /// [`RowIdStart::Embedded`]/[`RowIdStart::Preserved`], whose real ids the row
    /// count does not reveal: pass the source table's `next_row_id`.
    pub row_id_floor: Option<i64>,
}

impl DataFileInfo {
    /// Create a new data file info with relative path.
    ///
    /// # Panics
    ///
    /// Panics if `record_count` is negative. Record counts originate from
    /// `RecordBatch::num_rows()` (always non-negative), so a negative value
    /// indicates a programming error.
    pub fn new(path: impl Into<String>, file_size_bytes: i64, record_count: i64) -> Self {
        assert!(
            record_count >= 0,
            "record_count must be non-negative, got {}",
            record_count
        );
        Self {
            path: path.into(),
            path_is_relative: true,
            file_size_bytes,
            footer_size: None,
            record_count,
            column_stats: Vec::new(),
            partition_id: None,
            partition_values: Vec::new(),
            owner_catalog_id: None,
            row_id_start: RowIdStart::Assign,
            row_id_floor: None,
        }
    }

    /// Set the footer size for read optimization.
    pub fn with_footer_size(mut self, footer_size: i64) -> Self {
        self.footer_size = Some(footer_size);
        self
    }

    /// Attach per-column statistics to persist to `ducklake_file_column_stats`.
    pub fn with_column_stats(mut self, column_stats: Vec<ColumnStat>) -> Self {
        self.column_stats = column_stats;
        self
    }

    /// Attach the partition spec generation and per-key partition values for this
    /// file (persisted to `ducklake_data_file.partition_id` and
    /// `ducklake_file_partition_value`). Values are `(partition_key_index, value)`.
    pub fn with_partition(
        mut self,
        partition_id: i64,
        partition_values: Vec<(i32, Option<String>)>,
    ) -> Self {
        self.partition_id = Some(partition_id);
        self.partition_values = partition_values;
        self
    }

    /// Attach per-key partition values WITHOUT a spec generation, for a file
    /// promoted by [`MetadataWriter::register_existing_data_files`] whose batch
    /// also establishes the partition spec ([`PromoteLayout::partition_by`]). The
    /// generation does not exist until that commit mints it, so the batch stamps
    /// the `partition_id` in; the caller supplies only the values.
    ///
    /// Use [`with_partition`](Self::with_partition) whenever the spec is already
    /// live and its `partition_id` is therefore knowable.
    pub fn with_partition_values(mut self, partition_values: Vec<(i32, Option<String>)>) -> Self {
        self.partition_values = partition_values;
        self
    }

    /// Mark this file as having an absolute path.
    ///
    /// This says only how the path is spelled, NOT who owns the object: a catalog's
    /// own file written through [`DuckLakeTableWriter::begin_write_to_path`] is
    /// absolute and still owned. Use
    /// [`with_owner_catalog`](Self::with_owner_catalog) to register a reference to
    /// another catalog's file.
    ///
    /// [`DuckLakeTableWriter::begin_write_to_path`]: crate::DuckLakeTableWriter::begin_write_to_path
    pub fn with_absolute_path(mut self) -> Self {
        self.path_is_relative = false;
        self
    }

    /// Mark this row as a reference to a file catalog `owner_catalog_id` owns,
    /// rather than a file of the catalog it is registered in. See
    /// [`owner_catalog_id`](Self::owner_catalog_id).
    ///
    /// A reference should also carry
    /// [`with_absolute_path`](Self::with_absolute_path): a relative path resolves
    /// through the REFERRING catalog's schema and table rows, which is not where
    /// the owner's object lives.
    pub fn with_owner_catalog(mut self, owner_catalog_id: i64) -> Self {
        self.owner_catalog_id = Some(owner_catalog_id);
        self
    }

    /// Record `row_id_start = NULL`: the file carries its own rowids.
    pub fn with_embedded_row_ids(mut self) -> Self {
        self.row_id_start = RowIdStart::Embedded;
        self
    }

    /// Carry the source catalog's `row_id_start` over verbatim: `None` (the
    /// source stored SQL `NULL`) maps to [`RowIdStart::Embedded`], `Some(start)`
    /// to [`RowIdStart::Preserved`].
    ///
    /// # Precondition
    ///
    /// A carried range belongs to the source's id space, and nothing here can
    /// check it against the destination's: carrying `Some(1)` for a 5-row file
    /// into a table whose allocator is at 3 claims `[1, 6)` over an already
    /// issued `[0, 3)`. Use it only when every file of the destination table
    /// comes from the one source (a fork), and pass the source's `next_row_id`
    /// to [`with_row_id_floor`](Self::with_row_id_floor). Not enforced: the only
    /// available check, `start >= next_row_id`, would reject a fork registering
    /// the source's files in any order but ascending.
    ///
    /// # Panics
    ///
    /// Panics on a negative `start`.
    pub fn with_source_row_id_start(mut self, start: Option<i64>) -> Self {
        self.row_id_start = match start {
            None => RowIdStart::Embedded,
            Some(start) => {
                assert!(start >= 0, "row_id_start must be non-negative, got {start}");
                RowIdStart::Preserved(start)
            },
        };
        self
    }

    /// See [`row_id_floor`](Self::row_id_floor).
    ///
    /// # Panics
    ///
    /// Panics on a negative `floor`.
    pub fn with_row_id_floor(mut self, floor: i64) -> Self {
        assert!(floor >= 0, "row_id_floor must be non-negative, got {floor}");
        self.row_id_floor = Some(floor);
        self
    }
}

/// Resolved by [`allocate_row_id_start`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowIdAllocation {
    /// Value to bind for `ducklake_data_file.row_id_start` (`None` == SQL NULL).
    pub(crate) stored: Option<i64>,
    /// How far `ducklake_table_stats.next_row_id` moves. Never negative.
    pub(crate) advance: i64,
}

/// Resolve `file`'s `row_id_start` and allocator advance against `next_row_id`.
/// Every commit path that inserts a `ducklake_data_file` row goes through this,
/// so the policy means the same thing on every backend.
#[cfg_attr(not(feature = "write"), allow(dead_code))]
pub(crate) fn allocate_row_id_start(next_row_id: i64, file: &DataFileInfo) -> RowIdAllocation {
    let base = next_row_id.max(file.row_id_floor.unwrap_or(i64::MIN));
    let advance_to = |target: i64| target.saturating_sub(next_row_id).max(0);
    match file.row_id_start {
        RowIdStart::Assign => RowIdAllocation {
            stored: Some(base),
            advance: advance_to(base.saturating_add(file.record_count)),
        },
        RowIdStart::Embedded => RowIdAllocation {
            stored: None,
            advance: advance_to(base),
        },
        // Push the allocator past the adopted range's end, not just the floor.
        RowIdStart::Preserved(start) => RowIdAllocation {
            stored: Some(start),
            advance: advance_to(base.max(start.saturating_add(file.record_count))),
        },
    }
}

/// The `row_id_start` a compaction or inlined-flush output is registered with.
///
/// A merge of rowid-adjacent sources carries the first source's range over as
/// [`RowIdStart::Preserved`]; a flush carries the range of the inlined rows it
/// writes. Every other output records `NULL`. Each of these outputs also
/// embeds its rows' rowids, which a read takes over the range. The range was issued already, so nothing is minted and
/// `next_row_id` does not move.
#[cfg_attr(not(feature = "write"), allow(dead_code))]
pub(crate) fn carried_row_id_start(file: &DataFileInfo) -> Option<i64> {
    match file.row_id_start {
        RowIdStart::Preserved(start) => Some(start),
        RowIdStart::Assign | RowIdStart::Embedded => None,
    }
}

/// Enforce the partition-spec invariant for one file being committed, given the
/// table's currently-live partition generation (`live_partition_id`, `None` when
/// the table has no live spec). Every backend's `register_data_file` /
/// `register_data_files` commit path calls this to fence the partition DDL race in
/// BOTH directions:
///
/// - a file carrying a `partition_id` must reference the generation live *now* — a
///   concurrent `RESET`/`SET PARTITIONED BY` that retired it (or replaced it with a
///   new generation) since the write was planned makes the stamped id stale; and
/// - a *non-empty* file WITHOUT a `partition_id` must not land in a table that now
///   has a live spec (an unpartitioned write planned before a concurrent
///   `SET PARTITIONED BY`).
///
/// A 0-row file is exempt: an empty `Replace`/`Overwrite` truncate marker carries
/// no partitioned data, so it violates neither direction. Returns
/// [`DuckLakeError::Conflict`] on a violation so the caller aborts (rolls back) the
/// commit and the write is retried against the current spec.
pub(crate) fn enforce_partition_fence(
    table_id: i64,
    live_partition_id: Option<i64>,
    file: &DataFileInfo,
) -> Result<()> {
    match file.partition_id {
        Some(pid) if live_partition_id != Some(pid) => Err(DuckLakeError::Conflict(format!(
            "partition spec (partition_id {pid}) for table {table_id} was changed by a concurrent \
             SET/RESET PARTITIONED BY during this commit; re-open the catalog and retry"
        ))),
        None if file.record_count > 0 && live_partition_id.is_some() => {
            Err(DuckLakeError::Conflict(format!(
                "table {table_id} gained a partition spec (concurrent SET PARTITIONED BY) after this \
                 unpartitioned write was planned; re-open the catalog and retry"
            )))
        },
        _ => Ok(()),
    }
}

/// Validate the partition values a caller attached to a file it is *promoting*
/// (registering an already-written parquet, rather than one this crate wrote)
/// against the live spec's `transforms`, in key order.
///
/// A promoted file is registered byte-for-byte, so whether its rows really do all
/// share these values cannot be established from the catalog — that is the caller's
/// assertion. Official DuckLake makes the same assumption, taking the values from
/// the file's Hive path and validating only their shape
/// (`IsValidTransformedHivePartitionValue` checks bucket range; `MapHiveColumn`
/// checks castability). This mirrors that, checking what the catalog can prove:
///
/// - one value per partition key, no more and no fewer;
/// - key indices exactly `0..n-1`, each once (a duplicated or out-of-range index
///   would silently drop or mis-assign a key on read);
/// - for `identity`, a value that casts to the key column's type
///   (`key_column_types[i]` for key `i`), as `MapHiveColumn` requires; a key whose
///   column type has no Arrow mapping (`None`) is checked as a string;
/// - for `year`/`month`/`day`/`hour`, a value that parses as an integer;
/// - for `bucket(N)`, a value that parses as an integer in `0..N`.
///
/// SQL NULL is legal for every transform — a NULL input yields a NULL partition
/// value, which is a partition in its own right (DuckDB's
/// `__HIVE_DEFAULT_PARTITION__`). Official agrees:
/// `IsValidTransformedHivePartitionValue` returns early for a NULL hive value
/// before its bucket-range check.
///
/// None of this proves the file's rows hold these values. A caller that cannot
/// vouch for the file's contents should verify against the parquet footer's
/// per-column min/max before promoting — for `identity`, `min == max == value`
/// proves the file is single-partition.
pub(crate) fn validate_promoted_partition_values(
    table_id: i64,
    transforms: &[String],
    key_column_types: &[Option<DataType>],
    file: &DataFileInfo,
) -> Result<()> {
    use crate::partition::PartitionTransform;

    if file.partition_values.len() != transforms.len() {
        return Err(DuckLakeError::InvalidConfig(format!(
            "promoted file for table {table_id} carries {} partition value(s) but the table's \
             live partition spec has {} key(s)",
            file.partition_values.len(),
            transforms.len()
        )));
    }
    let mut seen = vec![false; transforms.len()];
    for (key_index, value) in &file.partition_values {
        let index = usize::try_from(*key_index).ok().filter(|i| *i < seen.len());
        let Some(index) = index else {
            return Err(DuckLakeError::InvalidConfig(format!(
                "promoted file for table {table_id} has partition_key_index {key_index}, outside \
                 the live spec's 0..{} keys",
                transforms.len()
            )));
        };
        if seen[index] {
            return Err(DuckLakeError::InvalidConfig(format!(
                "promoted file for table {table_id} repeats partition_key_index {key_index}"
            )));
        }
        seen[index] = true;

        // Check the value is well-formed for the transform and, for `identity`, that
        // it casts to the key column's type — official does the same
        // (`MapHiveColumn` errors when the Hive value will not cast). A NULL value is
        // legitimate under any transform and always passes. A column type with no
        // Arrow mapping is checked as a string rather than guessed; the caller
        // refuses a key whose column the promoted schema lacks before this runs.
        let transform = PartitionTransform::parse(&transforms[index]);
        let column_type = key_column_types
            .get(index)
            .and_then(|t| t.clone())
            .unwrap_or(DataType::Utf8);
        if !transform.value_is_well_formed(value.as_deref(), &column_type) {
            return Err(DuckLakeError::InvalidConfig(format!(
                "promoted file for table {table_id} has partition value {value:?} for key \
                 {key_index} with transform '{}' on a {column_type} column; the value is not \
                 valid for that key",
                transform.to_catalog_string()
            )));
        }
    }
    Ok(())
}

/// A positional delete file to register via [`MetadataWriter::set_delete_file`].
/// Mirrors [`DataFileInfo`]; the parquet has the standard `(file_path, pos)`
/// schema. Must be cumulative for its data file (all still-deleted positions),
/// since at most one delete file is live per data file at a time.
///
/// Build it with [`DeleteFileInfo::new`].
#[derive(Clone)]
pub struct DeleteFileInfo {
    /// Path to the delete file (relative to the table path, or absolute).
    pub path: String,
    /// Whether the path is relative to the table's path.
    pub path_is_relative: bool,
    /// Size of the delete file in bytes.
    pub file_size_bytes: i64,
    /// Size of the Parquet footer in bytes (read optimization hint).
    pub footer_size: Option<i64>,
    /// Number of deleted positions in this file.
    pub delete_count: i64,
    /// Which catalog owns the physical object. Mirrors
    /// [`DataFileInfo::owner_catalog_id`] exactly: `None` means the registering
    /// catalog owns and reclaims it, `Some(id)` that the row references a file
    /// catalog `id` owns.
    pub owner_catalog_id: Option<i64>,
    /// The positions the file holds, when known (see
    /// [`DeleteFileInfo::with_deleted_positions`]).
    deleted_positions: Option<Arc<[i64]>>,
}

impl std::fmt::Debug for DeleteFileInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeleteFileInfo")
            .field("path", &self.path)
            .field("path_is_relative", &self.path_is_relative)
            .field("file_size_bytes", &self.file_size_bytes)
            .field("footer_size", &self.footer_size)
            .field("delete_count", &self.delete_count)
            .field("owner_catalog_id", &self.owner_catalog_id)
            .field(
                "deleted_positions",
                &self
                    .deleted_positions
                    .as_ref()
                    .map(|positions| positions.len()),
            )
            .finish()
    }
}

impl DeleteFileInfo {
    /// Create a new delete-file info with a relative path.
    ///
    /// # Panics
    /// Panics if `delete_count` is negative.
    pub fn new(path: impl Into<String>, file_size_bytes: i64, delete_count: i64) -> Self {
        assert!(
            delete_count >= 0,
            "delete_count must be non-negative, got {delete_count}"
        );
        Self {
            path: path.into(),
            path_is_relative: true,
            file_size_bytes,
            footer_size: None,
            delete_count,
            owner_catalog_id: None,
            deleted_positions: None,
        }
    }

    /// Record the positions the file holds. A commit does not read them: a
    /// `DELETE` conflicts with any other transaction's deletion from the same
    /// data file, whichever rows each deletes, as official DuckLake's does.
    #[deprecated(
        note = "nothing reads the positions, and DuckLakeTableWriter::write_delete_file no longer \
                records them"
    )]
    #[must_use]
    pub fn with_deleted_positions(mut self, positions: impl Into<Arc<[i64]>>) -> Self {
        self.deleted_positions = Some(positions.into());
        self
    }

    /// Set the footer size for read optimization.
    pub fn with_footer_size(mut self, footer_size: i64) -> Self {
        self.footer_size = Some(footer_size);
        self
    }

    /// Mark this delete file as having an absolute path. Says how the path is
    /// spelled, not who owns the object — see [`DataFileInfo::with_absolute_path`].
    pub fn with_absolute_path(mut self) -> Self {
        self.path_is_relative = false;
        self
    }

    /// Mark this row as a reference to a delete file catalog `owner_catalog_id`
    /// owns. See [`DataFileInfo::with_owner_catalog`].
    pub fn with_owner_catalog(mut self, owner_catalog_id: i64) -> Self {
        self.owner_catalog_id = Some(owner_catalog_id);
        self
    }
}

/// One file of a [`MetadataWriter::register_existing_data_files`] batch: an
/// already-written data file to adopt, plus the positional delete file that
/// travels with it. Build it with [`PromotedFile::new`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PromotedFile {
    /// The data file to register.
    pub file: DataFileInfo,
    /// Its existing positional delete file, registered in the same commit and
    /// hanging off the `data_file_id` this call assigns. `None` when the source
    /// file has no live deletes.
    pub delete: Option<DeleteFileInfo>,
    /// The file's `partial_max`: the largest insert snapshot of the rows it
    /// embeds (a flushed or merged file), whose readers then take each row's
    /// snapshot from its embedded column. `None` registers `NULL`. Only
    /// multi-catalog PostgreSQL registers it; the other writers refuse it.
    pub partial_max: Option<i64>,
    /// The catalog rows this reference copies, which the commit re-checks
    /// under their catalog's lock.
    pub(crate) source_rows: Option<SourceFileRows>,
}

/// The rows of another catalog a promoted reference copies: a fork's source
/// data file and the delete file it references with it. A multi-catalog
/// PostgreSQL commit locks that catalog and refuses with
/// [`DuckLakeError::Conflict`] when one of them is gone (expired, compacted
/// or dropped since the fork read it), since its object may then be reclaimed
/// before the reference that would keep it is committed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SourceFileRows {
    pub(crate) catalog_id: i64,
    pub(crate) data_file_id: i64,
    pub(crate) delete_file_id: Option<i64>,
}

impl PromotedFile {
    /// Promote `file` with no delete file.
    pub fn new(file: DataFileInfo) -> Self {
        Self {
            file,
            delete: None,
            partial_max: None,
            source_rows: None,
        }
    }

    /// Name the source catalog rows this reference copies
    /// ([`SourceFileRows`]).
    pub(crate) fn with_source_rows(mut self, rows: SourceFileRows) -> Self {
        self.source_rows = Some(rows);
        self
    }

    /// Attach the file's existing positional delete file.
    pub fn with_delete(mut self, delete: DeleteFileInfo) -> Self {
        self.delete = Some(delete);
        self
    }

    /// Register the file's `partial_max` ([`Self::partial_max`]).
    pub fn with_partial_max(mut self, partial_max: Option<i64>) -> Self {
        self.partial_max = partial_max;
        self
    }
}

/// The table layout a [`MetadataWriter::register_existing_data_files`] batch
/// establishes on its own snapshot, before its files are fenced against it.
///
/// A partition spec names its key columns by NAME, so it can only be set once a
/// commit has created those columns — and for a promote, the only commit that
/// creates them under the *source's* `column_ids` is the promote itself. Setting
/// the spec here closes that gap: the columns are inserted, the spec is written
/// against them, and the batch's files are fenced against it, all in one snapshot.
///
/// An empty field leaves that spec alone; it does not reset one. Use
/// [`MetadataWriter::reset_partition_spec`] / [`MetadataWriter::reset_sort_spec`]
/// to remove a spec.
#[derive(Debug, Clone, Default)]
pub struct PromoteLayout {
    /// Partition keys in key order, as for
    /// [`MetadataWriter::set_partition_spec`]. When non-empty, the batch mints a
    /// fresh partition generation and stamps its `partition_id` onto every file,
    /// so each file supplies only its
    /// [`partition_values`](DataFileInfo::partition_values) — see
    /// [`DataFileInfo::with_partition_values`].
    pub partition_by: Vec<(String, crate::partition::PartitionTransform)>,
    /// Sort keys in key order, as for [`MetadataWriter::set_sort_spec`].
    pub sorted_by: Vec<crate::sort::SortField>,
}

impl PromoteLayout {
    /// True when neither spec is set, i.e. the batch establishes no layout.
    pub fn is_empty(&self) -> bool {
        self.partition_by.is_empty() && self.sorted_by.is_empty()
    }
}

/// One data file's positional delete, applied as part of a combined
/// [`MetadataWriter::register_data_file_with_deletes`] commit. Supersedes the
/// live delete file for `data_file_id` with `delete` (which must be cumulative),
/// guarded by the same compare-and-swap as
/// [`MetadataWriter::set_delete_file`].
#[derive(Debug, Clone)]
pub struct DeleteFileEntry {
    /// The existing data file whose rows are being (partly) deleted.
    pub data_file_id: i64,
    /// The live delete file the caller resolved against for `data_file_id`
    /// (compare-and-swap guard), or `None` if none was live.
    pub expected_prev_delete_file: Option<i64>,
    /// The new cumulative delete file (all still-deleted positions for the file).
    pub delete: DeleteFileInfo,
}

/// Validate the `deletes` of a
/// [`MetadataWriter::register_data_file_with_deletes`] call before any work.
///
/// Positional deletes require [`WriteMode::Append`]: a `Replace` retires the
/// very data files the deletes target, so the fence could never find them and
/// the commit would abort with a misleading "retired by a concurrent write"
/// error. Each entry must also target a distinct data file — positions are
/// cumulative per file, so the caller unions them into one entry per file;
/// duplicates would otherwise abort on the second entry's compare-and-swap.
pub(crate) fn validate_delete_entries(mode: WriteMode, deletes: &[DeleteFileEntry]) -> Result<()> {
    if deletes.is_empty() {
        return Ok(());
    }
    if mode == WriteMode::Replace {
        return Err(DuckLakeError::InvalidConfig(
            "register_data_file_with_deletes: positional deletes require WriteMode::Append; \
             Replace retires the data files the deletes target"
                .to_string(),
        ));
    }
    let mut seen = std::collections::HashSet::with_capacity(deletes.len());
    for entry in deletes {
        if !seen.insert(entry.data_file_id) {
            return Err(DuckLakeError::InvalidConfig(format!(
                "register_data_file_with_deletes: duplicate delete entry for data file {}; \
                 each entry must target a distinct data file",
                entry.data_file_id
            )));
        }
    }
    Ok(())
}

/// One source (data) file being retired by a compaction commit
/// ([`MetadataWriter::commit_compaction`]).
///
/// Its rows have been rewritten into a [`CompactionOutputFile`]; the commit
/// retires this data file (sets `end_snapshot`) and its live delete file (if
/// any) and schedules BOTH for physical deletion. `delete_file_id` is a
/// compare-and-swap guard: the commit aborts if the live delete file for
/// `data_file_id` no longer matches it (a concurrent DELETE/UPDATE moved the
/// file's live rows since they were read, which would otherwise resurrect
/// deleted rows into the rewritten output).
#[derive(Debug, Clone)]
pub struct CompactionSourceFile {
    /// The data file being retired + scheduled for deletion.
    pub data_file_id: i64,
    /// The live delete file the caller resolved the source's live rows against
    /// (retired + scheduled with the data file), or `None` if none was live.
    pub delete_file_id: Option<i64>,
}

/// How a compaction commit retires its source files
/// ([`MetadataWriter::commit_compaction`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceRetirement {
    /// The outputs fully represent the sources for EVERY snapshot (a merged
    /// partial file, visible from its min origin snapshot with per-row
    /// filtering), so the source catalog rows are removed and their physical
    /// files scheduled for deletion — `cleanup_old_files` may reclaim them at
    /// once. Used by `merge_adjacent_files`.
    Remove,
    /// The outputs only hold currently-live rows (a `rewrite_data_files`
    /// output), so the sources still serve time travel to pre-compaction
    /// snapshots: retire them (set `end_snapshot`) but do NOT schedule them.
    /// `expire_snapshots` schedules them once their snapshots are expired, so
    /// disk reclamation is deferred but time travel stays correct.
    Retire,
}

/// One new file to register in a compaction commit
/// ([`MetadataWriter::commit_compaction`]).
///
/// The parquet has already been written (with each row's original rowid, and
/// for a merged partial file the per-row `_ducklake_internal_snapshot_id`
/// column); this is the catalog registration, with `row_id_start` NULL. A
/// merge of rowid-adjacent sources sets [`DataFileInfo::row_id_start`] to
/// [`RowIdStart::Preserved`] with the first source's start, as official's
/// does; its rowids still come from the embedded column.
#[derive(Debug, Clone)]
pub struct CompactionOutputFile {
    /// The written parquet's location / size / record count.
    pub file: DataFileInfo,
    /// `partial_max` for a merged partial file: the maximum origin snapshot id
    /// among its rows (so a reader knows the file is partial and, below this
    /// snapshot, filters its rows per-origin). `None` for a rewrite output or a
    /// merge whose rows all share one origin snapshot.
    pub partial_max: Option<i64>,
    /// `begin_snapshot` for this output. For a merged partial file, the MINIMUM
    /// origin snapshot among its rows, so historical reads back to that point
    /// see it (row-filtered by origin). `None` means "use the new compaction
    /// snapshot" — the correct choice for a rewrite output, whose rows are all
    /// currently-live and whose pre-compaction history is served by the retained
    /// sources.
    pub begin_snapshot: Option<i64>,
}

/// A delete file written by an inlined-data flush
/// ([`MetadataWriter::commit_inlined_flush`]). Its parquet carries each deleted
/// position's snapshot (`_ducklake_internal_snapshot_id`).
#[derive(Debug, Clone)]
pub struct InlinedFlushDeleteFile {
    /// The written delete file.
    pub delete: DeleteFileInfo,
    /// `begin_snapshot` to register: the smallest snapshot among its positions,
    /// so time travel sees each deletion from the snapshot that made it.
    pub begin_snapshot: i64,
    /// `partial_max` to register, or `None` to leave it NULL.
    pub partial_max: Option<i64>,
    /// `end_snapshot` to register: `None` for a delete file that stays live,
    /// or the end of the ended delete file it replaces.
    pub end_snapshot: Option<i64>,
}

/// One Parquet file an inlined-data flush wrote from a physical inlined table.
///
/// The file embeds each row's row id and the snapshot that inserted it, so it
/// is registered with `begin_snapshot` = the smallest of those snapshots and
/// `partial_max` = the largest, and its `row_id_start` is the smallest row id
/// (the row id range is otherwise served from the embedded column). Rows the
/// inlined table had already deleted are in the file too, masked by `delete`.
#[derive(Debug, Clone)]
pub struct InlinedFlushFile {
    /// The written data file: path, size, record count, column stats, partition,
    /// and `row_id_start` as [`RowIdStart::Preserved`].
    pub file: DataFileInfo,
    /// Smallest embedded snapshot id.
    pub begin_snapshot: i64,
    /// Largest embedded snapshot id.
    pub partial_max: i64,
    /// Delete file for the rows deleted while they were inlined.
    pub delete: Option<InlinedFlushDeleteFile>,
}

/// A data file's inlined deletions (`ducklake_inlined_delete_<table_id>`) moved
/// into one delete file by an inlined-data flush.
#[derive(Debug, Clone)]
pub struct InlinedFlushFileDelete {
    /// The data file the deletions target.
    pub data_file_id: i64,
    /// The data file's `end_snapshot`: `None` for a live file, or the snapshot
    /// that retired it. The commit aborts if the file no longer has this end.
    pub data_file_end: Option<i64>,
    /// The delete file the new one was merged with, or `None`: the file's live
    /// delete file, or for a retired file its latest one. The commit aborts if
    /// that delete file is no longer this one; when set, its catalog row is
    /// removed and its object scheduled for deletion, since the new file
    /// carries all of its positions with their snapshots.
    pub expected_prev_delete_file: Option<i64>,
    /// The merged delete file.
    pub delete: InlinedFlushDeleteFile,
}

/// One table's part of an inlined-data flush
/// ([`MetadataWriter::commit_inlined_flush`]).
#[derive(Debug, Clone, Default)]
pub struct InlinedFlushTable {
    /// The table being flushed.
    pub table_id: i64,
    /// Physical inlined-data tables whose rows were flushed. The commit deletes
    /// their rows with `begin_snapshot` at or before the flush's base snapshot.
    pub inlined_tables: Vec<String>,
    /// Files written from those rows.
    pub files: Vec<InlinedFlushFile>,
    /// Inlined deletions of Parquet rows moved into delete files. The commit
    /// deletes the moved rows (those of these data files with `begin_snapshot`
    /// at or before the base snapshot) from `ducklake_inlined_delete_<table_id>`.
    pub file_deletes: Vec<InlinedFlushFileDelete>,
}

/// The `changes_made` ledger of an inlined-data flush, in official DuckLake's
/// order: every `deleted_from_table` entry (inlined file deletions moved to
/// delete files) before every `inline_flush` entry, each group by table id.
pub(crate) fn inlined_flush_changes(tables: &[InlinedFlushTable]) -> String {
    let mut deleted: Vec<i64> = tables
        .iter()
        .filter(|table| !table.file_deletes.is_empty())
        .map(|table| table.table_id)
        .collect();
    let mut flushed: Vec<i64> = tables
        .iter()
        .filter(|table| !table.files.is_empty())
        .map(|table| table.table_id)
        .collect();
    deleted.sort_unstable();
    flushed.sort_unstable();
    deleted
        .iter()
        .map(|id| format!("deleted_from_table:{id}"))
        .chain(flushed.iter().map(|id| format!("inline_flush:{id}")))
        .collect::<Vec<_>>()
        .join(",")
}

/// The error an inlined-flush commit returns when the table is no longer live
/// or a flushed data file's delete file changed since its base snapshot. The
/// changes official's check refuses are [`commit_conflict`]'s.
pub(crate) fn inlined_flush_conflict(table_id: i64, base_snapshot: i64) -> DuckLakeError {
    DuckLakeError::Conflict(format!(
        "flushing the inlined data of table {table_id} could not commit: the table was \
         dropped, or a flushed data file's delete file changed, since snapshot \
         {base_snapshot}. Re-open the catalog and flush again."
    ))
}

/// Validate an inlined-flush request before any catalog work.
pub(crate) fn validate_inlined_flush(tables: &[InlinedFlushTable]) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for table in tables {
        if !seen.insert(table.table_id) {
            return Err(DuckLakeError::InvalidConfig(format!(
                "commit_inlined_flush: table {} appears more than once",
                table.table_id
            )));
        }
        if table.inlined_tables.iter().any(|name| {
            !crate::metadata_provider::is_inlined_data_table(name)
                || !name.starts_with(&format!("ducklake_inlined_data_{}_", table.table_id))
        }) {
            return Err(DuckLakeError::InvalidConfig(format!(
                "commit_inlined_flush: table {} names an inlined table it does not own",
                table.table_id
            )));
        }
    }
    Ok(())
}

/// Result of a write operation.
#[derive(Debug)]
pub struct WriteResult {
    /// Snapshot ID of the write operation
    pub snapshot_id: i64,
    /// Table ID (may be newly created)
    pub table_id: i64,
    /// Schema ID (may be newly created)
    pub schema_id: i64,
    /// Number of files written
    pub files_written: usize,
    /// Total records written
    pub records_written: i64,
}

/// The ids actually committed by `register_data_file` / `publish_snapshot`.
///
/// On multicatalog Postgres all metadata is written at the commit point, so the
/// committed `snapshot_id` is assigned there and the `schema_id`/`table_id` are
/// the real committed ids (which may differ from the begin-time reservations in
/// [`WriteSetupResult`] if a concurrent writer created the schema/table first).
/// Callers should use these for the authoritative result rather than the
/// begin-time reservations.
#[derive(Debug, Clone, Copy)]
pub struct CommitIds {
    /// Snapshot id assigned at commit (the new catalog head for this write).
    pub snapshot_id: i64,
    /// Committed schema id.
    pub schema_id: i64,
    /// Committed table id.
    pub table_id: i64,
}

/// Stable identity of one visible inlined row selected for deletion.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct InlinedRowRef {
    /// Physical `ducklake_inlined_data_*` table registered for the table.
    pub table_name: String,
    /// Stable DuckLake row id within that table.
    pub row_id: i64,
}

/// Rows of one Parquet data file deleted by recording their positions in
/// `ducklake_inlined_delete_<table_id>` instead of writing a delete file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InlinedFileDelete {
    /// The live data file the rows belong to.
    pub(crate) data_file_id: i64,
    /// Physical row positions within the file, sorted and distinct.
    pub(crate) positions: Vec<i64>,
    /// The file's live delete file when the statement read it. The commit
    /// conflicts when the file has another one: another transaction deleted
    /// from the file ([`commit_conflict`]).
    pub(crate) expected_delete_file: Option<i64>,
}

/// A live data file whose rows a `DELETE` or `UPDATE` deletes all of. The
/// commit ends the data file only; its live delete file stays as it is, as
/// official DuckLake's `DropFile` leaves it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DroppedDataFile {
    /// The data file to end.
    pub(crate) data_file_id: i64,
    /// The live delete file the statement read the file's rows against; the
    /// commit aborts when it changed.
    pub(crate) expected_delete_file: Option<i64>,
}

/// Validate the row-mutation parts of a staged write before any catalog work:
/// preserved row ids number at most the inlined rows, and every data file is
/// named once across positional deletes, inlined file deletes and drops.
pub(crate) fn validate_row_mutation_stage(write: &StagedTableWrite) -> Result<()> {
    if let Some(row_ids) = &write.inlined_row_ids {
        let rows = match &write.data {
            StagedTableData::Inlined(batches) => {
                batches.iter().map(RecordBatch::num_rows).sum::<usize>()
            },
            _ => 0,
        };
        if rows < row_ids.len() {
            return Err(DuckLakeError::InvalidConfig(format!(
                "staged write has {} preserved row ids for {rows} inlined rows",
                row_ids.len()
            )));
        }
    }
    let mut files = std::collections::HashSet::new();
    let named = write
        .positional_deletes
        .iter()
        .map(|entry| entry.data_file_id)
        .chain(write.rewritten_deletes.iter().map(|d| d.data_file_id))
        .chain(write.inlined_file_deletes.iter().map(|d| d.data_file_id))
        .chain(write.dropped_files.iter().map(|d| d.data_file_id));
    for data_file_id in named {
        if !files.insert(data_file_id) {
            return Err(DuckLakeError::InvalidConfig(format!(
                "staged write names data file {data_file_id} more than once"
            )));
        }
    }
    if write
        .inlined_file_deletes
        .iter()
        .any(|delete| delete.positions.is_empty())
    {
        return Err(DuckLakeError::InvalidConfig(
            "an inlined file delete must name at least one position".to_string(),
        ));
    }
    if write
        .rewritten_deletes
        .iter()
        .any(|delete| delete.expected_prev_delete_file.is_none())
    {
        return Err(DuckLakeError::InvalidConfig(
            "a rewritten delete file must name the delete file it replaces".to_string(),
        ));
    }
    Ok(())
}

/// The snapshot a staged write dates its deletions to inside the delete files
/// it rewrites (each rewritten file's `partial_max`), or `None` when it rewrites
/// none. The commit requires that no snapshot of the catalog lie between that
/// snapshot and the commit snapshot, so time travel sees the deletions exactly
/// from the commit on.
pub(crate) fn rewritten_deletes_snapshot(write: &StagedTableWrite) -> Option<i64> {
    write
        .rewritten_deletes
        .iter()
        .filter_map(|entry| entry.delete.partial_max)
        .max()
}

/// What [`rewritten_delete_conflict`] says, after the table id.
const REWRITTEN_DELETE_CONFLICT: &str = ": the catalog committed a snapshot at or after snapshot";

/// The conflict a write that expects the catalog at `base_snapshot` raises
/// when its table was created after that snapshot: the writer found the name
/// free, so another transaction created the table since, and official DuckLake
/// refuses the create.
pub(crate) fn created_table_conflict(table_id: i64, base_snapshot: i64) -> DuckLakeError {
    DuckLakeError::Conflict(format!(
        "table {table_id} was created by another transaction after snapshot {base_snapshot}; \
         retry the write"
    ))
}

/// The conflict a staged write that dates deletions in a rewritten delete file
/// raises when the catalog committed a snapshot at or after that date. The
/// staged transaction re-dates the deletions to the next snapshot and retries
/// (see `DuckLakeWriteTransaction::commit`).
pub(crate) fn rewritten_delete_conflict(table_id: i64, dated: i64) -> DuckLakeError {
    DuckLakeError::Conflict(format!(
        "table {table_id}{REWRITTEN_DELETE_CONFLICT} {dated}, the snapshot the rewritten delete \
         file dates its deletions to"
    ))
}

/// Whether `error` is a [`rewritten_delete_conflict`], the only conflict a
/// staged commit retries.
pub(crate) fn is_rewritten_delete_conflict(error: &DuckLakeError) -> bool {
    matches!(error, DuckLakeError::Conflict(message) if message.contains(REWRITTEN_DELETE_CONFLICT))
}

/// What one commit changes in a table, as official DuckLake's conflict check
/// (`CheckForConflicts` in `ducklake_transaction_state.cpp`) classifies it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TableChanges {
    /// Adds Parquet files of new rows (`inserted_into_table`).
    pub(crate) inserted_into: bool,
    /// Adds inlined rows (`inlined_insert`).
    pub(crate) inserted_inlined: bool,
    /// Deletes from Parquet files: new or rewritten delete files, or dropped
    /// files (`deleted_from_table`).
    pub(crate) deleted_from: bool,
    /// Ends inlined rows (`inlined_delete`).
    pub(crate) deleted_inlined: bool,
    /// Records inlined deletions of Parquet rows (`inlined_delete` too).
    /// Official checks these against other transactions' deletions per data
    /// file ([`file_conflict`]), not per table.
    pub(crate) deleted_inlined_file_rows: bool,
    /// Flushes inlined rows to Parquet (`inline_flush`).
    pub(crate) flushed_inlined: bool,
    /// Merges or rewrites data files (`merge_adjacent`, `rewrite_delete`).
    pub(crate) compacted: bool,
}

impl TableChanges {
    /// An append: Parquet files or inlined rows of new rows, whose conflicts
    /// with another transaction's changes are the same either way.
    pub(crate) fn append() -> Self {
        Self {
            inserted_into: true,
            ..Self::default()
        }
    }

    /// The changes one table's part of an inlined-data flush makes, as
    /// official's flush records them: moving inlined deletions of Parquet rows
    /// into delete files deletes from the table (`AddDeletes`), and moving
    /// inlined rows to Parquet flushes it. The flush checks both, deletions
    /// first.
    pub(crate) fn of_flush(table: &InlinedFlushTable) -> Self {
        Self {
            deleted_from: !table.file_deletes.is_empty(),
            flushed_inlined: !table.files.is_empty() || !table.inlined_tables.is_empty(),
            ..Self::default()
        }
    }

    /// The changes a staged write makes.
    pub(crate) fn of_staged(write: &StagedTableWrite) -> Self {
        Self {
            inserted_into: matches!(write.data, StagedTableData::Files(_))
                || !write.inserted_files.is_empty(),
            inserted_inlined: matches!(write.data, StagedTableData::Inlined(_)),
            deleted_from: !write.positional_deletes.is_empty()
                || !write.rewritten_deletes.is_empty()
                || !write.dropped_files.is_empty(),
            deleted_inlined: !write.inlined_deletes.is_empty(),
            deleted_inlined_file_rows: !write.inlined_file_deletes.is_empty(),
            flushed_inlined: false,
            compacted: false,
        }
    }

    /// A merge or rewrite of data files.
    pub(crate) fn compaction() -> Self {
        Self {
            compacted: true,
            ..Self::default()
        }
    }
}

/// Official DuckLake's conflict check (`CheckForConflicts` in
/// `ducklake_transaction_state.cpp`) for a commit making `ours` to table
/// `table_id`, against `changes`, the `changes_made` of every snapshot
/// committed since the commit's base snapshot. Each change conflicts with
/// these changes another transaction made to the same table, checked in
/// official's order — inserts, deletions from Parquet files, the data files
/// themselves, deletions of inlined data, flushes, then compaction — and, for
/// each, the other changes in its order:
///
/// - inserting (`inserted_into_table`, `inlined_insert`): dropping or altering
///   it, or deleting from it, from Parquet files or inlined data;
/// - deleting from Parquet files (`deleted_from_table`): dropping or altering
///   it, or inserting into it, inlined or not;
/// - deleting from, dropping or compacting a data file: see [`file_conflict`],
///   checked when `files` gives the commit's data files and what other
///   transactions did to them;
/// - ending inlined rows or recording inlined deletions (`inlined_delete`):
///   dropping or altering it, flushing its inlined data, or inserting into it;
///   and, for a commit that ends inlined rows, any inlined delete;
/// - flushing its inlined data (`inline_flush`): dropping it, deleting inlined
///   rows from it, or flushing it;
/// - compacting it: dropping it.
///
/// Earlier releases of this crate recorded their compaction as
/// `compacted_table`, which counts as compaction here. Returns the conflict,
/// worded as official words it.
pub(crate) fn commit_conflict(
    table_id: i64,
    ours: TableChanges,
    files: Option<(&FileChanges, &OtherFileChanges)>,
    changes: &[Option<String>],
) -> Option<DuckLakeError> {
    let other: HashSet<String> = changes
        .iter()
        .flatten()
        .flat_map(|changes| snapshot_change_tokens(changes))
        .filter_map(|token| {
            let (kind, id) = token.split_once(':')?;
            (id.parse::<i64>().ok() == Some(table_id)).then(|| kind.to_ascii_lowercase())
        })
        .collect();
    let check = |action: &str, rules: &[(&[&str], &str)]| {
        rules.iter().find_map(|(kinds, described)| {
            kinds.iter().any(|kind| other.contains(*kind)).then(|| {
                DuckLakeError::Conflict(format!(
                    "Transaction conflict - attempting to {action} with index \"{table_id}\" - \
                     but another transaction has {described}"
                ))
            })
        })
    };
    const INSERT: &[(&[&str], &str)] = &[
        (&["dropped_table"], "dropped it"),
        (&["altered_table"], "altered it"),
        (&["deleted_from_table"], "deleted from it"),
        (&["inlined_delete"], "deleted inlined data from it"),
    ];
    const DELETE_FROM: &[(&[&str], &str)] = &[
        (&["dropped_table"], "dropped it"),
        (&["altered_table"], "altered it"),
        (&["inserted_into_table"], "inserted into it"),
        (&["inlined_insert"], "inserted into it"),
    ];
    const DELETE_INLINED_BEFORE: &[(&[&str], &str)] =
        &[(&["dropped_table"], "dropped it"), (&["altered_table"], "altered it")];
    const DELETE_INLINED_ROWS: &[(&[&str], &str)] = &[(&["inlined_delete"], "deleted from it")];
    const DELETE_INLINED_AFTER: &[(&[&str], &str)] = &[
        (
            &["flushed_inlined", "inline_flush"],
            "flushed the inlined data",
        ),
        (&["inserted_into_table"], "inserted into it"),
        (&["inlined_insert"], "inserted into it"),
    ];
    const FLUSH: &[(&[&str], &str)] = &[
        (&["dropped_table"], "dropped it"),
        (&["inlined_delete"], "deleted from it"),
        (&["flushed_inlined", "inline_flush"], "flushed it"),
    ];
    const COMPACT: &[(&[&str], &str)] = &[(&["dropped_table"], "dropped it")];
    let mut conflict = None;
    if ours.inserted_into || ours.inserted_inlined {
        conflict = conflict.or_else(|| check("insert into table", INSERT));
    }
    if ours.deleted_from {
        conflict = conflict.or_else(|| check("delete from table", DELETE_FROM));
    }
    if let Some((files, other_files)) = files {
        conflict = conflict.or_else(|| file_conflict(table_id, files, other_files, &other));
        if files.whole_table {
            const WHOLE_TABLE: &[(&[&str], &str)] = &[
                (&["deleted_from_table"], "deleted from it"),
                (&["merge_adjacent"], "compacted it"),
            ];
            conflict = conflict.or_else(|| check("delete from table", WHOLE_TABLE));
        }
    }
    if ours.deleted_inlined || ours.deleted_inlined_file_rows {
        conflict = conflict.or_else(|| check("delete from table", DELETE_INLINED_BEFORE));
        if ours.deleted_inlined {
            conflict = conflict.or_else(|| check("delete from table", DELETE_INLINED_ROWS));
        }
        conflict = conflict.or_else(|| check("delete from table", DELETE_INLINED_AFTER));
    }
    if ours.flushed_inlined {
        conflict = conflict.or_else(|| check("flush inline data", FLUSH));
    }
    if ours.compacted {
        conflict = conflict.or_else(|| check("compact table", COMPACT));
    }
    // Official finds a delete file its transaction did not read through the
    // other transaction's recorded change. Whatever the ledger records, a data
    // file whose live delete file is not the one the statement read was
    // deleted from since, so no commit writes over one.
    if let Some((files, other_files)) = files {
        conflict = conflict.or_else(|| {
            files
                .files
                .iter()
                .filter(|file| file.has_unread_delete_file(other_files))
                .map(|file| (file.kind == FileChangeKind::Compact, file.data_file_id))
                .min()
                .map(|(compacts, id)| {
                    let action = if compacts {
                        "compact file"
                    } else {
                        "delete from file"
                    };
                    file_conflict_error(action, id, "deleted from it")
                })
        });
    }
    conflict
}

/// What one commit does to a data file, as official DuckLake's
/// `CheckFileConflicts` classifies it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FileChangeKind {
    /// Deletes rows of it, through a delete file or inlined deletions, or
    /// drops it.
    Delete,
    /// An inlined-data flush moves its inlined deletions into a delete file.
    /// A flush moves only the deletions committed before it, so an inlined
    /// deletion another transaction recorded since does not conflict.
    FlushedDelete,
    /// A merge or a rewrite compacts it.
    Compact,
}

/// One data file a commit deletes from, drops or compacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FileChange {
    pub(crate) data_file_id: i64,
    pub(crate) kind: FileChangeKind,
    /// The file's live delete file when the commit's statement read the file
    /// (`Some(None)`: it had none), or `None` when the commit did not read it.
    /// Another live delete file at the commit is one another transaction
    /// wrote, whatever snapshot it begins at: a flush or a rewrite dates a
    /// delete file to its earliest deletion.
    pub(crate) read_delete_file: Option<Option<i64>>,
}

impl FileChange {
    /// Whether the file, still in the catalog, has a live delete file other
    /// than the one the commit's statement read.
    fn has_unread_delete_file(&self, other: &OtherFileChanges) -> bool {
        self.read_delete_file.is_some_and(|read| {
            other.existing.contains(&self.data_file_id)
                && other.live_delete_files.get(&self.data_file_id).copied() != read
        })
    }
}

/// The data files a commit deletes from, drops or compacts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FileChanges {
    pub(crate) files: Vec<FileChange>,
    /// Set by a truncate, which drops every data file its table had at the
    /// base snapshot without reading them: `files` are those the catalog
    /// still lists. One a merge removed, or whose delete file another
    /// transaction replaced, is not told apart by id, so either change to the
    /// table conflicts ([`commit_conflict`]).
    pub(crate) whole_table: bool,
}

impl From<Vec<FileChange>> for FileChanges {
    fn from(files: Vec<FileChange>) -> Self {
        Self {
            files,
            whole_table: false,
        }
    }
}

impl FileChanges {
    /// The files `entries` register a delete file for.
    pub(crate) fn of_delete_entries(entries: &[DeleteFileEntry]) -> Self {
        entries
            .iter()
            .map(|entry| FileChange {
                data_file_id: entry.data_file_id,
                kind: FileChangeKind::Delete,
                read_delete_file: Some(entry.expected_prev_delete_file),
            })
            .collect::<Vec<_>>()
            .into()
    }

    /// The file one delete file is registered for, read with
    /// `read_delete_file` live.
    pub(crate) fn of_delete(data_file_id: i64, read_delete_file: Option<i64>) -> Self {
        vec![FileChange {
            data_file_id,
            kind: FileChangeKind::Delete,
            read_delete_file: Some(read_delete_file),
        }]
        .into()
    }

    /// The files a staged write deletes from or drops: those it writes or
    /// rewrites a delete file for, records inlined deletions of, or drops.
    pub(crate) fn of_staged(write: &StagedTableWrite) -> Self {
        let delete = |data_file_id, read| FileChange {
            data_file_id,
            kind: FileChangeKind::Delete,
            read_delete_file: Some(read),
        };
        write
            .positional_deletes
            .iter()
            .map(|entry| delete(entry.data_file_id, entry.expected_prev_delete_file))
            .chain(
                write
                    .rewritten_deletes
                    .iter()
                    .map(|entry| delete(entry.data_file_id, entry.expected_prev_delete_file)),
            )
            .chain(
                write
                    .inlined_file_deletes
                    .iter()
                    .map(|entry| delete(entry.data_file_id, entry.expected_delete_file)),
            )
            .chain(
                write
                    .dropped_files
                    .iter()
                    .map(|entry| delete(entry.data_file_id, entry.expected_delete_file)),
            )
            .collect::<Vec<_>>()
            .into()
    }

    /// The files an inlined-data flush of `tables` moves inlined deletions of
    /// into delete files.
    pub(crate) fn of_flush(tables: &[InlinedFlushTable]) -> Self {
        tables
            .iter()
            .flat_map(|table| &table.file_deletes)
            .map(|entry| FileChange {
                data_file_id: entry.data_file_id,
                kind: FileChangeKind::FlushedDelete,
                // A retired file's delete file is its latest one, not a live
                // one.
                read_delete_file: entry
                    .data_file_end
                    .is_none()
                    .then_some(entry.expected_prev_delete_file),
            })
            .collect::<Vec<_>>()
            .into()
    }

    /// The files a merge or rewrite compacts.
    pub(crate) fn of_compaction(sources: &[CompactionSourceFile]) -> Self {
        sources
            .iter()
            .map(|source| FileChange {
                data_file_id: source.data_file_id,
                kind: FileChangeKind::Compact,
                read_delete_file: Some(source.delete_file_id),
            })
            .collect::<Vec<_>>()
            .into()
    }

    /// A truncate of a table whose data files at the truncate's base snapshot
    /// the catalog still lists as `data_file_ids`
    /// ([`FileChanges::truncated_sql`]).
    pub(crate) fn truncated(data_file_ids: impl IntoIterator<Item = i64>) -> Self {
        Self {
            files: data_file_ids
                .into_iter()
                .map(|data_file_id| FileChange {
                    data_file_id,
                    kind: FileChangeKind::Delete,
                    read_delete_file: None,
                })
                .collect(),
            whole_table: true,
        }
    }

    /// SQL for the `data_file_id` of every data file of `table_id` visible at
    /// `base_snapshot` that the catalog still lists.
    pub(crate) fn truncated_sql(table_id: i64, base_snapshot: i64) -> String {
        format!(
            "SELECT data_file_id FROM ducklake_data_file
             WHERE table_id = {table_id} AND begin_snapshot <= {base_snapshot}
               AND (end_snapshot IS NULL OR end_snapshot > {base_snapshot})"
        )
    }

    /// Whether the commit names no data file to compare.
    pub(crate) fn is_empty(&self) -> bool {
        self.files.is_empty() && !self.whole_table
    }

    /// The comma-separated ids of the files, for an `IN (...)` list: `NULL`,
    /// which matches no id, when there is none.
    pub(crate) fn id_list(&self) -> String {
        if self.files.is_empty() {
            return "NULL".to_string();
        }
        self.files
            .iter()
            .map(|file| file.data_file_id.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The files of `kinds`, in id order, as official visits them.
    fn of_kinds(&self, kinds: &[FileChangeKind]) -> BTreeSet<i64> {
        self.files
            .iter()
            .filter(|file| kinds.contains(&file.kind))
            .map(|file| file.data_file_id)
            .collect()
    }
}

/// What the catalog holds, at a commit, about the data files of its
/// [`FileChanges`]: the other side of [`file_conflict`]. Each backend reads it
/// with [`FileChanges::deleted_from_sql`] and its sibling queries, inside the
/// commit's transaction and before the commit writes anything.
#[derive(Debug, Clone, Default)]
pub(crate) struct OtherFileChanges {
    /// Files with a delete file begun, or themselves ended, after the commit's
    /// base snapshot (official's `GetFilesDeletedOrDroppedAfterSnapshot`).
    pub(crate) deleted_from: HashSet<i64>,
    /// Files that still have a `ducklake_data_file` row; a merge removes its
    /// sources' rows (official's `GetMergedDataFiles`).
    pub(crate) existing: HashSet<i64>,
    /// Each file's live delete file.
    pub(crate) live_delete_files: HashMap<i64, i64>,
    /// Files with an inlined deletion recorded after the base snapshot
    /// (official's `GetFilesWithInlinedDeletesAfterSnapshot`).
    pub(crate) inlined_deleted: HashSet<i64>,
    /// The base snapshot's `next_file_id`, which every data file the catalog
    /// held at that snapshot is below, or `None` when the catalog records
    /// none (a snapshot an older release wrote).
    /// A merge or a flush writes a file that begins at its earliest row, so a
    /// statement reading at the base snapshot after one committed reads a
    /// file the catalog did not hold at that snapshot.
    pub(crate) base_next_file_id: Option<i64>,
}

impl FileChanges {
    /// SQL for [`OtherFileChanges::deleted_from`]: one `data_file_id` column.
    pub(crate) fn deleted_from_sql(&self, base_snapshot: i64) -> String {
        let ids = self.id_list();
        format!(
            "SELECT data_file_id FROM ducklake_delete_file
             WHERE data_file_id IN ({ids}) AND begin_snapshot > {base_snapshot}
             UNION ALL
             SELECT data_file_id FROM ducklake_data_file
             WHERE data_file_id IN ({ids})
               AND end_snapshot IS NOT NULL AND end_snapshot > {base_snapshot}"
        )
    }

    /// SQL for [`OtherFileChanges::existing`]: one `data_file_id` column.
    pub(crate) fn existing_sql(&self) -> String {
        format!(
            "SELECT data_file_id FROM ducklake_data_file WHERE data_file_id IN ({})",
            self.id_list()
        )
    }

    /// SQL for [`OtherFileChanges::live_delete_files`]: `data_file_id`, then
    /// `delete_file_id`.
    pub(crate) fn live_delete_files_sql(&self) -> String {
        format!(
            "SELECT data_file_id, delete_file_id FROM ducklake_delete_file
             WHERE data_file_id IN ({}) AND end_snapshot IS NULL",
            self.id_list()
        )
    }

    /// SQL for [`OtherFileChanges::base_next_file_id`]: one nullable column, in
    /// at most one row. Only for a catalog whose `ducklake_snapshot` has the
    /// column.
    pub(crate) fn base_next_file_id_sql(base_snapshot: i64) -> String {
        format!("SELECT next_file_id FROM ducklake_snapshot WHERE snapshot_id = {base_snapshot}")
    }

    /// SQL for [`OtherFileChanges::inlined_deleted`], over the table's inlined
    /// deletion table, named `quoted_table` as the backend quotes it: one
    /// `file_id` column.
    pub(crate) fn inlined_deleted_sql(&self, quoted_table: &str, base_snapshot: i64) -> String {
        format!(
            "SELECT DISTINCT file_id FROM {quoted_table}
             WHERE file_id IN ({}) AND begin_snapshot > {base_snapshot}",
            self.id_list()
        )
    }
}

/// The conflict official words for the data file or table `index`.
fn file_conflict_error(action: &str, index: i64, described: &str) -> DuckLakeError {
    DuckLakeError::Conflict(format!(
        "Transaction conflict - attempting to {action} with index \"{index}\" - but \
         another transaction has {described}"
    ))
}

/// Official DuckLake's per-file conflict check (`CheckFileConflicts`) for a
/// commit changing the data files `ours` of one table, against `other`, what
/// the catalog holds about those files, and `kinds`, the kinds of change other
/// transactions made to the table since the commit's base snapshot:
///
/// - deletes of the same data file conflict, whether each is written to a
///   delete file or inlined, and so does dropping the file;
/// - a compaction conflicts with another transaction's delete or compaction of
///   a file it rewrites, and a delete with a compaction of its file, a merge
///   that removed the file from the catalog included;
/// - the delete file a flush writes for a data file does not conflict with an
///   inlined deletion of that file recorded since.
///
/// Changes to other data files of the table do not conflict. Files are
/// visited in id order, deleted files before compacted ones.
///
/// Official's transaction reads the catalog as it was at its snapshot. A
/// statement of this crate reads its table's files at its base snapshot when
/// it runs, which may be after another transaction's merge or flush wrote a
/// file holding the base snapshot's rows. Deleting from such a file is the
/// conflict official reports for the file or the inlined rows it replaced:
/// a file the catalog did not hold at the base snapshot
/// ([`OtherFileChanges::base_next_file_id`]). Where the catalog does not
/// record that, such a statement commits against the file it read, which
/// holds the rows the base snapshot had.
pub(crate) fn file_conflict(
    table_id: i64,
    ours: &FileChanges,
    other: &OtherFileChanges,
    kinds: &HashSet<String>,
) -> Option<DuckLakeError> {
    use FileChangeKind::{Compact, Delete, FlushedDelete};
    let deleted = ours.of_kinds(&[Delete, FlushedDelete]);
    let against_inlined = ours.of_kinds(&[Delete]);
    let compacted = ours.of_kinds(&[Compact]);
    if deleted.is_empty() && compacted.is_empty() {
        return None;
    }
    let deleted_by_other = kinds.contains("deleted_from_table");
    let compacted_by_other = ["merge_adjacent", "rewrite_delete", "compacted_table"]
        .iter()
        .any(|kind| kinds.contains(*kind));
    let found = |files: &BTreeSet<i64>, hit: &dyn Fn(i64) -> bool, action: &str, described| {
        files
            .iter()
            .find(|file| hit(**file))
            .map(|file| file_conflict_error(action, *file, described))
    };
    if deleted_by_other || compacted_by_other {
        let described = if deleted_by_other {
            "deleted from it"
        } else {
            "compacted it"
        };
        let unread_delete_file = |file: i64| {
            ours.files
                .iter()
                .any(|change| change.data_file_id == file && change.has_unread_delete_file(other))
        };
        let hit = |file: i64| other.deleted_from.contains(&file) || unread_delete_file(file);
        if let Some(conflict) = found(&deleted, &hit, "delete from file", described)
            .or_else(|| found(&compacted, &hit, "compact file", described))
        {
            return Some(conflict);
        }
    }
    let written_since = |file: i64| other.base_next_file_id.is_some_and(|next| file >= next);
    if compacted_by_other {
        let merged = |file: i64| !other.existing.contains(&file) || written_since(file);
        if let Some(conflict) = found(&deleted, &merged, "delete from file", "compacted it")
            .or_else(|| found(&compacted, &merged, "compact file", "compacted it"))
        {
            return Some(conflict);
        }
    }
    if (kinds.contains("inline_flush") || kinds.contains("flushed_inlined"))
        && deleted.iter().any(|file| written_since(*file))
    {
        return Some(file_conflict_error(
            "delete from table",
            table_id,
            "flushed the inlined data",
        ));
    }
    // Official reads the inlined deletions only when another transaction
    // recorded `inlined_delete` for the table. Every commit that records one
    // writes that change, so the rows decide here, which also holds for a
    // catalog whose ledger lacks the entry.
    let inlined = |file: i64| other.inlined_deleted.contains(&file);
    found(
        &against_inlined,
        &inlined,
        "delete from file",
        "deleted from it",
    )
    .or_else(|| found(&compacted, &inlined, "compact file", "deleted from it"))
}

/// [`commit_conflict`] for an inlined-data flush of `tables`, checked in
/// official's order: the deletions from every table by table id, each with
/// the data files it writes delete files for (`other`, read for
/// [`FileChanges::of_flush`] of `tables`), then the flush of every table by
/// table id.
pub(crate) fn inlined_flush_table_conflict(
    tables: &[InlinedFlushTable],
    changes: &[Option<String>],
    other: &OtherFileChanges,
) -> Option<DuckLakeError> {
    let mut ordered: Vec<&InlinedFlushTable> = tables.iter().collect();
    ordered.sort_by_key(|table| table.table_id);
    let only = |table: &InlinedFlushTable, deletes: bool| {
        let changes = TableChanges::of_flush(table);
        if deletes {
            TableChanges {
                flushed_inlined: false,
                ..changes
            }
        } else {
            TableChanges {
                deleted_from: false,
                ..changes
            }
        }
    };
    [true, false].into_iter().find_map(|deletes| {
        ordered.iter().find_map(|table| {
            let files = FileChanges::of_flush(std::slice::from_ref(*table));
            let files = (deletes && !files.is_empty()).then_some((&files, other));
            commit_conflict(table.table_id, only(table, deletes), files, changes)
        })
    })
}

/// Whether any of `changes` names table `table_id`: a token with its id, of
/// any kind but those naming a schema, view or macro, so a kind this crate
/// does not know counts.
fn changes_name_table(changes: &[Option<String>], table_id: i64) -> bool {
    changes
        .iter()
        .flatten()
        .flat_map(|changes| snapshot_change_tokens(changes))
        .any(|token| {
            token.trim().split_once(':').is_some_and(|(kind, id)| {
                !crate::metadata_provider::change_kind_names_other_object(kind)
                    && id.trim().parse::<i64>().ok() == Some(table_id)
            })
        })
}

/// [`commit_conflict`] for a staged write: an insert, a `DELETE` or an
/// `UPDATE`, with the data files it deletes from or drops (`other`, read for
/// [`FileChanges::of_staged`] of `write`). The insert of a `Replace` is not
/// checked here: the Replace conflict detection checks its retirement of the
/// prior generation. A deprecated flush stage is checked only as the inlined
/// delete that ends the rows it moves; its expected-base check covers the rest
/// ([`ConflictScope::InlinedFlush`]).
pub(crate) fn staged_conflict(
    write: &StagedTableWrite,
    changes: &[Option<String>],
    other: &OtherFileChanges,
) -> Option<DuckLakeError> {
    if write.exclusive {
        let changed = changes_name_table(changes, write.table_id);
        if changed {
            return Some(DuckLakeError::Conflict(format!(
                "Transaction conflict - attempting to restore rows of table with index \
                 \"{}\" - but another transaction has changed it",
                write.table_id
            )));
        }
    }
    if write.inlined_flush {
        let ours = TableChanges {
            deleted_inlined: !write.inlined_deletes.is_empty(),
            ..TableChanges::default()
        };
        let files = FileChanges::of_staged(write);
        let files = (!files.is_empty()).then_some((&files, other));
        return commit_conflict(write.table_id, ours, files, changes);
    }
    let mut ours = TableChanges::of_staged(write);
    if write.mode == WriteMode::Replace {
        ours.inserted_into = false;
        ours.inserted_inlined = false;
    }
    let files = FileChanges::of_staged(write);
    let files = (!files.is_empty()).then_some((&files, other));
    commit_conflict(write.table_id, ours, files, changes)
}

/// Row storage staged for one table in a multi-table write.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum StagedTableData {
    /// Parquet data files already uploaded to object storage.
    Files(Vec<DataFileInfo>),
    /// Record batches to store in DuckLake's metadata catalog.
    Inlined(Vec<RecordBatch>),
    /// No inserted rows; the stage contains only deletes.
    None,
}

/// One table's staged changes in a multi-table write.
#[derive(Debug, Clone)]
pub struct StagedTableWrite {
    pub(crate) table_id: i64,
    pub(crate) schema_name: String,
    pub(crate) table_name: String,
    pub(crate) base_snapshot_id: i64,
    pub(crate) mode: WriteMode,
    pub(crate) columns: Vec<ColumnDef>,
    pub(crate) column_ids: Vec<i64>,
    pub(crate) data: StagedTableData,
    pub(crate) snapshot_id_columns: Vec<String>,
    pub(crate) positional_deletes: Vec<DeleteFileEntry>,
    /// Delete files that replace a data file's live delete file, carrying every
    /// position of it with its snapshot and the statement's new deletions at
    /// `base_snapshot_id + 1`. The commit removes the replaced row and
    /// schedules its object, as official's `DeleteOverwrittenDeleteFiles` does.
    pub(crate) rewritten_deletes: Vec<InlinedFlushFileDelete>,
    pub(crate) inlined_deletes: Vec<InlinedRowRef>,
    /// Row ids of the first [`StagedTableData::Inlined`] rows, in row order:
    /// each keeps its id, as an `UPDATE` keeps each updated row's. The rows
    /// after them, every row when `None`, draw theirs from the table's
    /// `next_row_id`, as inserted rows do.
    pub(crate) inlined_row_ids: Option<Vec<i64>>,
    /// Parquet files a `MERGE` writes besides `data`: the rows its `INSERT`
    /// actions do not inline and, when `data` is inlined, the new row
    /// versions that are not. They commit after [`StagedTableData::Files`]
    /// and before [`StagedTableData::Inlined`], so inlined rows draw their row
    /// ids after every file's, as official's commit assigns them
    /// (`DuckLakeTransactionState::GetNewDataFiles`).
    pub(crate) inserted_files: Vec<DataFileInfo>,
    /// Deletions of Parquet rows recorded in `ducklake_inlined_delete_<table_id>`.
    pub(crate) inlined_file_deletes: Vec<InlinedFileDelete>,
    /// Live data files whose rows are all deleted: each is ended, its live
    /// delete file left as it is.
    pub(crate) dropped_files: Vec<DroppedDataFile>,
    /// Set by the deprecated `DuckLakeTableWriter::flush_inlined_data`: the
    /// stage moves inlined rows into Parquet without changing logical rows.
    pub(crate) inlined_flush: bool,
    /// Set by a row restore, which must leave exactly the rows it compared
    /// against: any commit to the table since `base_snapshot_id` conflicts.
    pub(crate) exclusive: bool,
}

/// `batches` with each top-level Arrow `Null` column (one with no type of its
/// own, every value NULL) given its catalog column's type (`columns`, in
/// order), so a backend stores NULLs of the column's type, as official stores a
/// NULL in a typed column. Other columns are unchanged.
pub(crate) fn materialize_null_columns(
    batches: &[RecordBatch],
    columns: &[ColumnDef],
) -> Result<Vec<RecordBatch>> {
    let Some(first) = batches.first() else {
        return Ok(Vec::new());
    };
    let schema = first.schema();
    if !schema
        .fields()
        .iter()
        .any(|field| field.data_type() == &DataType::Null)
    {
        return Ok(batches.to_vec());
    }
    let mut fields = Vec::with_capacity(schema.fields().len());
    let mut targets = Vec::with_capacity(schema.fields().len());
    for (index, field) in schema.fields().iter().enumerate() {
        if field.data_type() != &DataType::Null {
            fields.push(field.as_ref().clone());
            targets.push(None);
            continue;
        }
        let column = columns.get(index).ok_or_else(|| {
            DuckLakeError::InvalidConfig(format!(
                "column '{}' has no catalog column to take its type from",
                field.name()
            ))
        })?;
        let target = crate::types::ducklake_to_arrow_type(column.ducklake_type())?;
        fields.push(
            arrow::datatypes::Field::new(field.name(), target.clone(), true)
                .with_metadata(field.metadata().clone()),
        );
        targets.push(Some(target));
    }
    let materialized = Arc::new(ArrowSchema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    ));
    batches
        .iter()
        .map(|batch| {
            let columns = batch
                .columns()
                .iter()
                .zip(&targets)
                .map(|(column, target)| match target {
                    Some(target) => arrow::array::new_null_array(target, batch.num_rows()),
                    None => Arc::clone(column),
                })
                .collect();
            Ok(RecordBatch::try_new(Arc::clone(&materialized), columns)?)
        })
        .collect()
}

impl StagedTableWrite {
    /// Whether the stage inserts rows: `data`, or a `MERGE`'s files besides it.
    pub(crate) fn inserts_rows(&self) -> bool {
        !matches!(self.data, StagedTableData::None) || !self.inserted_files.is_empty()
    }

    /// The row id the inlined row `row` (in row order) keeps, or `None` when
    /// it draws one from the table's `next_row_id` (`inlined_row_ids`).
    pub(crate) fn kept_inlined_row_id(&self, row: usize) -> Option<i64> {
        self.inlined_row_ids
            .as_ref()
            .and_then(|row_ids| row_ids.get(row).copied())
    }

    /// How many of `rows` inlined rows draw their row id from the table's
    /// `next_row_id`: those after the ones that keep theirs.
    pub(crate) fn drawn_inlined_row_ids(&self, rows: i64) -> i64 {
        let kept = self.inlined_row_ids.as_ref().map_or(0, Vec::len);
        rows - i64::try_from(kept).unwrap_or(i64::MAX).min(rows)
    }

    /// Returns the target table id reserved during write setup.
    #[must_use]
    pub const fn table_id(&self) -> i64 {
        self.table_id
    }

    /// Returns the target schema name.
    #[must_use]
    pub fn schema_name(&self) -> &str {
        &self.schema_name
    }

    /// Returns the target table name.
    #[must_use]
    pub fn table_name(&self) -> &str {
        &self.table_name
    }

    /// Returns the table snapshot observed during write setup.
    #[must_use]
    pub const fn base_snapshot_id(&self) -> i64 {
        self.base_snapshot_id
    }

    /// Returns the staged write mode.
    #[must_use]
    pub const fn mode(&self) -> WriteMode {
        self.mode
    }

    /// Returns the staged catalog columns.
    #[must_use]
    pub fn columns(&self) -> &[ColumnDef] {
        &self.columns
    }

    /// This write with its inlined rows' Arrow `Null` columns given their
    /// catalog types ([`materialize_null_columns`]).
    pub(crate) fn with_materialized_nulls(mut self) -> Result<Self> {
        if let StagedTableData::Inlined(batches) = &self.data {
            self.data = StagedTableData::Inlined(materialize_null_columns(batches, &self.columns)?);
        }
        Ok(self)
    }

    /// Returns the catalog column ids paired with the staged columns.
    #[must_use]
    pub fn column_ids(&self) -> &[i64] {
        &self.column_ids
    }

    /// Returns the staged row storage.
    #[must_use]
    pub const fn data(&self) -> &StagedTableData {
        &self.data
    }

    /// Returns the staged positional deletes.
    #[must_use]
    pub fn positional_deletes(&self) -> &[DeleteFileEntry] {
        &self.positional_deletes
    }

    /// Returns the staged inlined-row deletes.
    #[must_use]
    pub fn inlined_deletes(&self) -> &[InlinedRowRef] {
        &self.inlined_deletes
    }

    /// Returns whether this stage moves inlined rows into Parquet without changing logical rows.
    #[deprecated(note = "use DuckLakeCatalog::flush_inlined_data, which matches DuckLake's flush")]
    #[must_use]
    pub const fn inlined_flush(&self) -> bool {
        self.inlined_flush
    }
}

/// What a table-level conflict check counts as a change since its base snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConflictScope {
    /// Any change to the table, including a commit that only wrote or ended a
    /// delete file: official DuckLake fails an insert into a table another
    /// transaction deleted from.
    Table,
    /// An inlined-data flush. Official DuckLake fails a flush on a dropped
    /// table, an inlined delete or another flush, but not on a delete file:
    /// the flush moves only inlined rows, which a delete file cannot name.
    InlinedFlush,
}

impl ConflictScope {
    /// The scope for one staged table write.
    pub(crate) const fn of(write: &StagedTableWrite) -> Self {
        if write.inlined_flush {
            Self::InlinedFlush
        } else {
            Self::Table
        }
    }

    /// Whether a delete file begun or ended after the base is a conflict.
    pub(crate) const fn counts_delete_files(self) -> bool {
        matches!(self, Self::Table)
    }
}

/// Result of one atomic multi-table write.
#[derive(Debug, Clone)]
pub struct MultiTableCommit {
    /// Snapshot shared by every committed table change.
    pub snapshot_id: i64,
    /// Authoritative schema and table ids for each staged table.
    pub tables: Vec<CommitIds>,
}

/// A snapshot id drawn for one commit while the catalog is locked against
/// every other commit to it, from
/// [`MetadataWriter::reserve_commit_snapshot`]. The commit it makes is
/// guaranteed that id, so a staged `DELETE` or `UPDATE` can date the deletions
/// of the delete files it rewrites to it before committing.
///
/// Dropping it without committing rolls the reservation back and releases the
/// lock; the drawn id is then skipped.
pub trait ReservedCommitSnapshot: Send {
    /// The id the commit takes.
    fn snapshot_id(&self) -> i64;

    /// [`MetadataWriter::commit_multi_table`] at [`Self::snapshot_id`], in the
    /// transaction that holds the lock.
    fn commit(
        self: Box<Self>,
        writes: &[StagedTableWrite],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<MultiTableCommit>;
}

/// Result of a transactional write setup operation.
#[derive(Debug)]
pub struct WriteSetupResult {
    /// Snapshot ID created for this write
    pub snapshot_id: i64,
    /// The catalog head observed at `begin_write_transaction` (the base for
    /// `Replace` conflict detection), threaded back to the commit step. If a
    /// concurrent writer committed a newer generation of the table since this base
    /// — i.e. any data file or column with `begin_snapshot`/`end_snapshot > base`
    /// — the commit aborts with [`crate::DuckLakeError::Conflict`]. Every
    /// backend assigns snapshot ids at *commit* (`MAX(snapshot_id)+1` or a
    /// counter on a single catalog, a plain `IDENTITY` insert on a multicatalog
    /// store), so per-catalog id order == commit order and the scalar `> base`
    /// test is exact.
    pub base_snapshot_id: i64,
    /// Schema ID (may be newly created)
    pub schema_id: i64,
    /// Table ID (may be newly created)
    pub table_id: i64,
    /// Top-level column IDs in Arrow schema order.
    pub column_ids: Vec<i64>,
    /// Every typed field ID in DuckLake depth-first preorder.
    pub field_ids: Vec<i64>,
}

pub(crate) const INLINED_INDEX_COLUMNS_SETTING: &str = "inlined_index_columns";

pub(crate) fn encode_inlined_index_columns(columns: &[String]) -> Result<String> {
    let mut seen = std::collections::HashSet::with_capacity(columns.len());
    let mut normalized = Vec::with_capacity(columns.len());
    for column in columns {
        let column = column.trim();
        validate_name(column, "Inlined index column")?;
        if column.contains(',') {
            return Err(DuckLakeError::InvalidConfig(format!(
                "inlined index column '{column}' contains a comma"
            )));
        }
        if !seen.insert(column.to_string()) {
            return Err(DuckLakeError::InvalidConfig(format!(
                "duplicate inlined index column '{column}'"
            )));
        }
        normalized.push(column.to_string());
    }
    Ok(normalized.join(","))
}

pub(crate) fn parse_inlined_index_columns(value: &str) -> Result<Vec<String>> {
    if value.trim().is_empty() {
        return Ok(Vec::new());
    }
    let columns = value
        .split(',')
        .map(str::trim)
        .map(str::to_string)
        .collect::<Vec<_>>();
    encode_inlined_index_columns(&columns)?;
    Ok(columns)
}

/// Write paths tolerate a declaration whose columns were removed or renamed by
/// a later schema migration: unknown columns are skipped so an inlined commit
/// never fails on a stale declaration. `set_inlined_index_columns` still
/// validates strictly at declaration time.
pub(crate) fn live_inlined_index_columns(
    declared: Vec<String>,
    available: &std::collections::HashSet<String>,
) -> Vec<String> {
    declared
        .into_iter()
        .filter(|column| available.contains(column))
        .collect()
}

pub(crate) fn validate_inlined_index_columns(
    declared: &[String],
    available: &std::collections::HashSet<String>,
) -> Result<()> {
    for column in declared {
        if !available.contains(column) {
            return Err(DuckLakeError::InvalidConfig(format!(
                "inlined index column '{column}' is not a live top-level table column"
            )));
        }
    }
    Ok(())
}

/// The `changes_made` token for a tag write, after the checks official applies: DuckLake
/// has no schema comments, and a column carries only a `comment` tag (any other key makes
/// DuckDB fail while loading the table). Official records a comment as an alteration of
/// the table or view.
pub(crate) fn tag_change(target: TagTarget, key: &str) -> Result<String> {
    match target {
        TagTarget::Object {
            object_type: TagObjectType::Schema,
            ..
        } => Err(DuckLakeError::InvalidConfig(
            "schema comments and tags are not supported: DuckLake has none".to_string(),
        )),
        TagTarget::Object {
            object_type: TagObjectType::Table,
            object_id,
        } => Ok(format!("altered_table:{object_id}")),
        TagTarget::Object {
            object_type: TagObjectType::View,
            object_id,
        } => Ok(format!("altered_view:{object_id}")),
        TagTarget::Column {
            table_id,
            ..
        } if key == "comment" => Ok(format!("altered_table:{table_id}")),
        TagTarget::Column {
            ..
        } => Err(DuckLakeError::InvalidConfig(format!(
            "column tag '{key}' is not supported: official DuckLake supports only 'comment' on a column"
        ))),
    }
}

/// Commit `tx` on a networked catalog, reporting a failure as
/// [`DuckLakeError::CommitOutcomeUnknown`]: the server may have applied the
/// `COMMIT` before the error reached us, so the caller cannot tell whether it
/// took effect.
#[cfg(any(feature = "write-postgres", feature = "write-mysql"))]
pub(crate) async fn commit_networked<DB: sqlx::Database>(
    tx: sqlx::Transaction<'_, DB>,
) -> Result<()> {
    tx.commit()
        .await
        .map_err(DuckLakeError::CommitOutcomeUnknown)
}

/// Trait for writing metadata to DuckLake catalogs.
///
/// Implementations must be thread-safe (`Send + Sync`).
///
/// A write session removes the data and delete files it wrote when the commit
/// that would register them fails with nothing committed, and keeps them when the
/// outcome is unknown. It tells the two apart by the error alone, so the commits
/// it calls (`register_data_file`, `register_data_files`, their
/// `_with_commit_metadata`, `_with_deletes` and `_with_deletes_and_commit_metadata`
/// forms, and `commit_multi_table`) must keep this contract, as must
/// `commit_deletes`, `commit_inlined_flush` and
/// `register_existing_data_files_with_tags`, whose callers remove the delete
/// files, flushed files and forked files they wrote the same way: return
/// `DuckLakeError::CommitOutcomeUnknown` when the transaction's `COMMIT` itself
/// fails and the catalog may have applied it, and any other error only when
/// nothing was committed. In particular, an implementation must not return any
/// other error once its transaction has committed, or the session removes files a
/// committed snapshot names. An embedded catalog whose failed `COMMIT` is known to
/// have rolled back returns that failure as an ordinary error.
pub trait MetadataWriter: Send + Sync + std::fmt::Debug {
    /// Create a new snapshot and return its ID.
    fn create_snapshot(&self) -> Result<i64>;

    /// Whether the catalog's `encrypted` option is `true`. Official DuckLake
    /// writes such a catalog's Parquet files with Parquet Modular Encryption;
    /// this crate refuses to write Parquet there.
    fn catalog_encrypted(&self) -> Result<bool> {
        Ok(false)
    }

    /// The catalog's latest snapshot, or `None` when the backend does not say.
    fn head_snapshot(&self) -> Result<Option<i64>> {
        Ok(None)
    }

    /// The id the catalog's next snapshot is expected to take, or `None` when
    /// the backend does not say. A staged `DELETE` or `UPDATE` that rewrites a
    /// delete file dates its deletions to it when it retries its commit, which
    /// succeeds only when its snapshot takes that id.
    ///
    /// Default: the snapshot after [`Self::head_snapshot`].
    fn next_snapshot_id(&self) -> Result<Option<i64>> {
        Ok(self.head_snapshot()?.map(|head| head + 1))
    }

    /// Replace a global-scoped catalog setting.
    fn set_global_setting(&self, _key: &str, _value: &str) -> Result<()> {
        Err(DuckLakeError::Unsupported(
            "global-scoped settings are not supported by this metadata backend".to_string(),
        ))
    }

    /// Replace a catalog option on a live table, as official's
    /// `ducklake_set_option(..., table_name => ...)` does. Every option
    /// official knows is accepted, cast as official casts it; an unknown one
    /// fails with official's "Unsupported option" error.
    ///
    /// A table-scoped `data_inlining_row_limit` outranks the schema's, the
    /// catalog-wide one and [`Self::data_inlining_row_limit`]. Setting it to
    /// `0` is how a table whose column is named like an inlined data table's
    /// system column (`row_id`, `begin_snapshot`, ...) keeps writing while the
    /// rest of the catalog inlines; enabling inlining over such a table is
    /// refused, as official refuses it.
    fn set_table_setting(&self, _table_id: i64, _key: &str, _value: &str) -> Result<()> {
        Err(DuckLakeError::Unsupported(
            "table-scoped settings are not supported by this metadata backend".to_string(),
        ))
    }

    /// Replace a catalog option on a live schema, as official's
    /// `ducklake_set_option(..., schema => ...)` does: it applies to every table
    /// of the schema without a table-scoped value of its own. Every option
    /// official knows is accepted, as at table scope.
    ///
    /// Enabling inlining (a positive `data_inlining_row_limit`) is refused when
    /// a table of the schema without a table-scoped limit of `0` has a column
    /// named like an inlined data table's system column, as official refuses it.
    fn set_schema_setting(&self, _schema_id: i64, _key: &str, _value: &str) -> Result<()> {
        Err(DuckLakeError::Unsupported(
            "schema-scoped settings are not supported by this metadata backend".to_string(),
        ))
    }

    /// The `data_inlining_row_limit` this writer applies where the catalog
    /// stores none at table, schema or catalog scope, as official's
    /// `DATA_INLINING_ROW_LIMIT` attach option applies; `None` when unset, in
    /// which case official's default ([`DEFAULT_DATA_INLINING_ROW_LIMIT`],
    /// `10`) applies.
    ///
    /// Every write through this writer resolves its limit the same way: SQL
    /// writes through a catalog built on it, every [`DuckLakeTableWriter`]
    /// write and streaming session, and direct calls of this trait (creating
    /// a table's inlined data table for a new schema version, refusing
    /// reserved column names, [`Self::register_existing_data_files`],
    /// [`Self::promote_column_type`], [`Self::set_partition_spec`] and the
    /// rest). Concrete writers set it with their `with_data_inlining_row_limit`
    /// builder.
    ///
    /// Default: `None`. A writer wrapping another must forward it.
    ///
    /// A [`DuckLakeTableWriter`] whose own limit differs passes it to the
    /// metadata calls it makes on the calling thread, for the duration of
    /// each call. A writer wrapping another must therefore call the inner
    /// writer on that same thread: a call moved to another thread (a spawned
    /// task, `spawn_blocking`) resolves its limit without the table writer's,
    /// from the catalog's stored settings and the inner writer's own limit.
    ///
    /// [`DEFAULT_DATA_INLINING_ROW_LIMIT`]: crate::table_writer::DEFAULT_DATA_INLINING_ROW_LIMIT
    /// [`DuckLakeTableWriter`]: crate::DuckLakeTableWriter
    fn data_inlining_row_limit(&self) -> Option<usize> {
        None
    }

    /// The `data_inlining_row_limit` in effect for `table_name` in
    /// `schema_name`: the table's stored setting, else its schema's, else the
    /// catalog-wide one, else [`Self::data_inlining_row_limit`], else `10`, as
    /// official's `DataInliningRowLimit` resolves it. A table or schema that
    /// does not exist yet contributes no setting.
    ///
    /// Default: [`Self::data_inlining_row_limit`], else `10`, reading no
    /// stored setting.
    fn table_data_inlining_row_limit(
        &self,
        _schema_name: &str,
        _table_name: &str,
    ) -> Result<usize> {
        Ok(inlining_limit_override()
            .or(self.data_inlining_row_limit())
            .unwrap_or(crate::table_writer::DEFAULT_DATA_INLINING_ROW_LIMIT))
    }

    /// The stored value of option `key` (lowercase, as official stores it)
    /// in effect for `table_name` in `schema_name`: the table's setting, else
    /// its schema's, else the catalog-wide one (on multi-catalog PostgreSQL,
    /// the catalog-scoped one), as official's `TryGetConfigOption` searches
    /// them; `None` when none is stored. A table or schema that does not
    /// exist yet contributes no setting.
    ///
    /// Every [`DuckLakeTableWriter`] write reads `sort_on_insert` through it,
    /// so a setting stored with [`Self::set_table_setting`],
    /// [`Self::set_schema_setting`] or [`Self::set_global_setting`] (or by
    /// official's `set_option`) decides whether an insert sorts.
    ///
    /// Default: `None`, reading no stored setting; every writer in this crate
    /// implements it.
    ///
    /// [`DuckLakeTableWriter`]: crate::DuckLakeTableWriter
    fn table_setting(
        &self,
        _schema_name: &str,
        _table_name: &str,
        _key: &str,
    ) -> Result<Option<String>> {
        Ok(None)
    }

    /// Declare table columns that every physical inlined-data table should
    /// index. An empty declaration retains only the mandatory `row_id` index.
    fn set_inlined_index_columns(&self, table_id: i64, columns: &[String]) -> Result<()> {
        let value = encode_inlined_index_columns(columns)?;
        self.set_table_setting(table_id, INLINED_INDEX_COLUMNS_SETTING, &value)
    }

    /// Backfill the declared indexes on every existing physical inlined-data
    /// table. Implementations also apply any backend-specific legacy migration.
    fn ensure_inlined_indexes(&self, _table_id: i64) -> Result<()> {
        Err(DuckLakeError::Unsupported(
            "inlined index maintenance is not supported by this metadata backend".to_string(),
        ))
    }

    /// Run an operation while holding a backend-appropriate commit lock.
    ///
    /// A coordination utility for callers that want to serialize a multi-step
    /// commit workflow (e.g. read staged state, dedup, commit) under one
    /// `identity` across processes. PostgreSQL and MySQL scope the lock by identity;
    /// SQLite and DuckDB serialize all identities in the same catalog file.
    /// Correctness does not depend on it: the
    /// optimistic `expected_base_snapshot_id` fence remains the conflict
    /// mechanism, and this lock only avoids duplicate concurrent work.
    ///
    /// Contract: the lock is held for the duration of `operation` and released
    /// on both success and error before this returns; an `operation` error
    /// propagates and takes precedence over a release error. A crashed holder
    /// must not leave the lock held (backends use self-releasing mechanisms:
    /// an advisory transaction lock, a file lock released on close). Keep
    /// critical sections short — implementations may pin a connection while
    /// the lock is held.
    fn with_commit_lock(
        &self,
        _identity: &str,
        _operation: Box<dyn FnOnce() -> Result<()> + '_>,
    ) -> Result<()> {
        Err(DuckLakeError::Unsupported(
            "commit locking is not supported by this metadata backend".to_string(),
        ))
    }

    /// Set or replace a snapshot-versioned tag on an object or column.
    ///
    /// A `None` value remains a live tag with SQL `NULL`, matching DuckLake's
    /// representation of `COMMENT ON ... IS NULL`. Implementations create one
    /// metadata-only snapshot that bumps `schema_version` without a
    /// `ducklake_schema_versions` row and records `altered_table:<id>` or
    /// `altered_view:<id>`, as official does for a comment.
    ///
    /// As in official, schemas take no tags and a column takes only the `comment` key; any
    /// other target or key is refused.
    fn set_tag(&self, _target: TagTarget, _key: &str, _value: Option<&str>) -> Result<i64> {
        Err(DuckLakeError::InvalidConfig(
            "tags are not supported on this metadata backend".to_string(),
        ))
    }

    /// Get or create a schema, returning `(schema_id, was_created)`.
    fn get_or_create_schema(
        &self,
        name: &str,
        path: Option<&str>,
        snapshot_id: i64,
    ) -> Result<(i64, bool)>;

    /// Get or create a table, returning `(table_id, was_created)`.
    fn get_or_create_table(
        &self,
        schema_id: i64,
        name: &str,
        path: Option<&str>,
        snapshot_id: i64,
    ) -> Result<(i64, bool)>;

    /// Set columns for a table, returning assigned column IDs.
    /// Ends existing columns using end_snapshot pattern for time travel.
    fn set_columns(
        &self,
        table_id: i64,
        columns: &[ColumnDef],
        snapshot_id: i64,
    ) -> Result<Vec<i64>>;

    /// Promote (widen) an existing column's type in place — DuckLake schema
    /// evolution, distinct from a data write (which *rejects* type changes; see
    /// [`MetadataWriter::begin_write_transaction`]).
    ///
    /// In a single transaction: validate the change is a lossless widening
    /// ([`crate::types::is_promotable`]), create a new snapshot, retire the live
    /// `ducklake_column` row (set its `end_snapshot`), and insert a new row with
    /// the **same `column_id`**, the new `column_type`, and `begin_snapshot` = the
    /// new snapshot. The stable `column_id` keeps Parquet field-ids valid, so
    /// files written before and after both resolve to their snapshot's version
    /// (the read path casts old narrow values up to the widened type). Returns the
    /// new snapshot id.
    ///
    /// Default impl errors — backends that don't support promotion yet return
    /// [`crate::DuckLakeError::InvalidConfig`].
    fn promote_column_type(
        &self,
        _table_id: i64,
        _column_name: &str,
        _new_ducklake_type: &str,
    ) -> Result<i64> {
        Err(DuckLakeError::InvalidConfig(
            "promote_column_type is not supported on this metadata backend".to_string(),
        ))
    }

    /// Set (or replace) the table's partition spec — DuckLake partitioning DDL,
    /// the commit behind `ALTER TABLE … SET PARTITIONED BY (…)`.
    ///
    /// In one transaction: create a new snapshot; end the currently-live
    /// `ducklake_partition_info` row (and its `ducklake_partition_column` rows) if
    /// one exists; insert a new generation with a fresh `partition_id` and one
    /// `ducklake_partition_column` row per `(column_name, transform)` in order
    /// (each column NAME resolved to the table's live `column_id`); and
    /// bump/record `schema_version` (setting a spec is DDL). Existing data files
    /// are left untouched. `columns` must be non-empty (use
    /// [`reset_partition_spec`](MetadataWriter::reset_partition_spec) to remove a
    /// spec) and each column must exist; otherwise
    /// [`crate::DuckLakeError::InvalidConfig`]. Returns the new snapshot id.
    ///
    /// Default: unsupported; writable backends override it.
    fn set_partition_spec(
        &self,
        _table_id: i64,
        _columns: &[(String, crate::partition::PartitionTransform)],
    ) -> Result<i64> {
        Err(DuckLakeError::InvalidConfig(
            "SET PARTITIONED BY is not supported on this metadata backend".to_string(),
        ))
    }

    /// The table's currently-live partition spec (`ducklake_partition_info` with
    /// `end_snapshot IS NULL`, joined to its key columns), or `None` when the table
    /// is unpartitioned.
    ///
    /// The write paths need this from the *writer* side: a caller reaching
    /// [`crate::table_writer::DuckLakeTableWriter`] directly (rather than through SQL
    /// `INSERT`) has no [`crate::metadata_provider::MetadataProvider`] to ask, but
    /// still must lay its files out per the spec and stamp the right `partition_id` —
    /// otherwise `enforce_partition_fence` rejects the commit. Resolved against the
    /// write schema by [`crate::partition::PartitionWriteSpec::resolve`].
    ///
    /// The returned spec is for WRITING only: `prune_safe` is always `false`, since
    /// deciding whether a mapping may prune arbitrary live files needs the full
    /// generation history that the read path loads.
    ///
    /// Reading it at write-planning time is inherently racy against a concurrent
    /// `SET`/`RESET PARTITIONED BY` — `enforce_partition_fence` is what makes the
    /// commit safe, by re-checking the live generation inside the commit transaction.
    ///
    /// Default: `None` (backends without partition support are never partitioned).
    fn live_partition_spec(
        &self,
        _table_id: i64,
    ) -> Result<Option<crate::partition::PartitionSpec>> {
        Ok(None)
    }

    /// Remove the table's partition spec — the commit behind `ALTER TABLE …
    /// RESET PARTITIONED BY`.
    ///
    /// In one transaction: create a new snapshot, end the currently-live
    /// `ducklake_partition_info` row (a no-op if none is live), and bump/record
    /// `schema_version`. Existing partitioned data files keep their `partition_id`
    /// and values (they stay readable); only subsequent writes are unpartitioned.
    /// Returns the new snapshot id (or the current head if there was nothing to
    /// reset).
    ///
    /// Default: unsupported; writable backends override it.
    fn reset_partition_spec(&self, _table_id: i64) -> Result<i64> {
        Err(DuckLakeError::InvalidConfig(
            "RESET PARTITIONED BY is not supported on this metadata backend".to_string(),
        ))
    }

    /// The table's currently-live sort spec (`ducklake_sort_info` with
    /// `end_snapshot IS NULL`, joined to its expressions), or `None` when the table
    /// has no sort order.
    ///
    /// The counterpart of `live_partition_spec` for sort: a caller reaching
    /// [`crate::table_writer::DuckLakeTableWriter`] directly has no
    /// [`crate::metadata_provider::MetadataProvider`] to ask, but a bulk write should
    /// still lay its rows out in the table's sort order so successive files cover
    /// contiguous, non-overlapping ranges.
    ///
    /// Unlike partitioning, getting this wrong is not a correctness problem — an
    /// unsorted file reads back fine, it just prunes less well — so there is no
    /// commit-time fence for sort.
    ///
    /// Default: `None` (backends without sort support are never sorted).
    fn live_sort_spec(&self, _table_id: i64) -> Result<Option<crate::sort::SortSpec>> {
        Ok(None)
    }

    /// Set the table's sort spec — the commit behind `ALTER TABLE … SET SORTED BY
    /// (…)`.
    ///
    /// In one transaction: create a new snapshot; end the currently-live
    /// `ducklake_sort_info` row if one exists; insert a new generation with a fresh
    /// `sort_id` and one `ducklake_sort_expression` row per `SortField` in order.
    /// `fields` must be non-empty (use
    /// [`reset_sort_spec`](MetadataWriter::reset_sort_spec) to remove a spec).
    ///
    /// As official's `SET SORTED BY`, the snapshot bumps `schema_version` and
    /// records `altered_table`, but adds no `ducklake_schema_versions` row: the
    /// table's columns are unchanged, so its inlined data table stays the one
    /// it has. Existing data files are left untouched. Returns the new snapshot
    /// id.
    ///
    /// Default: unsupported; writable backends override it.
    fn set_sort_spec(&self, _table_id: i64, _fields: &[crate::sort::SortField]) -> Result<i64> {
        Err(DuckLakeError::InvalidConfig(
            "SET SORTED BY is not supported on this metadata backend".to_string(),
        ))
    }

    /// Remove the table's sort spec — the commit behind `ALTER TABLE … RESET SORTED
    /// BY`.
    ///
    /// In one transaction: create a new snapshot and end the currently-live
    /// `ducklake_sort_info` row, if one is live. As official's `RESET SORTED BY`,
    /// the snapshot bumps `schema_version` and records `altered_table` even when
    /// no order was set (see [`set_sort_spec`](MetadataWriter::set_sort_spec)).
    /// Existing data files keep whatever order they were written in; only
    /// subsequent writes are unsorted. Returns the new snapshot id.
    ///
    /// Default: unsupported; writable backends override it.
    fn reset_sort_spec(&self, _table_id: i64) -> Result<i64> {
        Err(DuckLakeError::InvalidConfig(
            "RESET SORTED BY is not supported on this metadata backend".to_string(),
        ))
    }

    /// Register a new data file and publish its snapshot as the catalog head,
    /// atomically. For `Replace`, retires the prior generation in the same
    /// transaction. Returns the committed snapshot id: assigned at this commit
    /// for SQLite (so it may differ from `WriteSetupResult::snapshot_id` under
    /// concurrency), reserved at begin for Postgres.
    ///
    /// `columns` carries the top-level Arrow schema. `column_ids` carries every
    /// typed node ID in depth-first `column_order`, matching
    /// `WriteSetupResult::field_ids`. Backends
    /// that finalize columns in `begin_write_transaction` (multicatalog
    /// Postgres) ignore them; single-catalog backends (SQLite) defer the
    /// column generation to this commit and use them to insert the column rows.
    ///
    /// `base_snapshot` is the catalog head observed at `begin_write_transaction`
    /// ([`WriteSetupResult::base_snapshot_id`]). For `Replace`, the commit aborts
    /// with [`crate::DuckLakeError::Conflict`] if any data file of the table has
    /// `begin_snapshot` or `end_snapshot` greater than `base_snapshot` — i.e.
    /// another writer published a newer generation since this write began — so
    /// concurrent replaces never silently union or clobber each other. For
    /// `Append`, the commit aborts as official's insert does if the table was
    /// dropped, altered or deleted from (its files or its inlined rows) after
    /// `base_snapshot`; concurrent appends do not conflict.
    ///
    /// `schema_name` / `table_name` identify the target. Multicatalog Postgres
    /// writes ALL metadata at this commit (the schema/table get-or-create happens
    /// here, keyed by these names) so it needs them; single-catalog SQLite already
    /// created the schema/table at begin and ignores them.
    /// Returns the [`CommitIds`] actually committed (the snapshot id assigned at
    /// commit, and the real schema/table ids — which may differ from the
    /// begin-time reservations if a concurrent writer created them first).
    #[allow(clippy::too_many_arguments)]
    fn register_data_file(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        snapshot_id: i64,
        file: &DataFileInfo,
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
    ) -> Result<CommitIds>;

    /// Register MULTIPLE new data files in ONE snapshot — the atomic commit behind
    /// a partitioned INSERT / CTAS, which writes one file per partition. Like
    /// [`register_data_file`](MetadataWriter::register_data_file) but commits all
    /// `files` together: `Replace` retires the prior generation once, then every
    /// file is added; `Append` just adds them. Each file is assigned a distinct
    /// `row_id_start` from the advancing row-lineage counter, and its
    /// `partition_id` / `partition_values` (when set) are persisted. `files` must
    /// be non-empty. Returns the committed ids.
    ///
    /// Default: falls back to a single [`register_data_file`](MetadataWriter::register_data_file) when exactly one file
    /// is given (so a non-partitioned write works everywhere), and otherwise errors
    /// — backends that support partitioned writes override this to commit N files
    /// atomically in one snapshot.
    #[allow(clippy::too_many_arguments)]
    fn register_data_files(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        snapshot_id: i64,
        files: &[DataFileInfo],
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
    ) -> Result<CommitIds> {
        match files {
            [file] => self.register_data_file(
                table_id,
                schema_name,
                table_name,
                snapshot_id,
                file,
                mode,
                base_snapshot,
                columns,
                column_ids,
            ),
            _ => Err(DuckLakeError::InvalidConfig(
                "register_data_files (atomic multi-file / partitioned write) is not \
                 supported on this metadata backend"
                    .to_string(),
            )),
        }
    }

    /// Registers one data file and attaches commit metadata.
    ///
    /// The default implementation accepts empty metadata and otherwise returns
    /// an error. Metadata backends that support these fields override it.
    #[allow(clippy::too_many_arguments)]
    fn register_data_file_with_commit_metadata(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        snapshot_id: i64,
        file: &DataFileInfo,
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<CommitIds> {
        if expected_base_snapshot_id.is_some() {
            return Err(DuckLakeError::InvalidConfig(
                "conditional writes are not supported by this metadata writer".to_string(),
            ));
        }
        commit_metadata.ensure_supported_by_default()?;
        self.register_data_file(
            table_id,
            schema_name,
            table_name,
            snapshot_id,
            file,
            mode,
            base_snapshot,
            columns,
            column_ids,
        )
    }

    /// Registers multiple data files and attaches commit metadata.
    ///
    /// The default implementation accepts empty metadata and otherwise returns
    /// an error. Metadata backends that support these fields override it.
    #[allow(clippy::too_many_arguments)]
    fn register_data_files_with_commit_metadata(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        snapshot_id: i64,
        files: &[DataFileInfo],
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<CommitIds> {
        if expected_base_snapshot_id.is_some() {
            return Err(DuckLakeError::InvalidConfig(
                "conditional multi-file writes are not supported by this metadata writer"
                    .to_string(),
            ));
        }
        commit_metadata.ensure_supported_by_default()?;
        self.register_data_files(
            table_id,
            schema_name,
            table_name,
            snapshot_id,
            files,
            mode,
            base_snapshot,
            columns,
            column_ids,
        )
    }

    /// Whether this writer can store a small insert with `schema`'s column
    /// types inlined in the catalog ([`Self::register_inlined_data`]) such that
    /// its own inline read path decodes them back exactly. The write path
    /// consults this before routing a row-bearing write at or below the scoped
    /// `data_inlining_row_limit`: a writer that returns `false` keeps the
    /// Parquet path instead of failing the write (or corrupting a round trip),
    /// since when to inline is writer policy under the DuckLake specification.
    fn supports_data_inlining(&self, _schema: &ArrowSchema) -> bool {
        false
    }

    /// Whether values in an otherwise supported schema can be inlined losslessly.
    fn supports_data_inlining_values(&self, _batches: &[RecordBatch]) -> bool {
        true
    }

    /// Whether rows of the live table `schema_name.table_name` may be inlined
    /// by its column types: `false` when one of its live columns, a nested
    /// field included, is a GEOMETRY, which official DuckLake never inlines
    /// (`SupportsInliningColumns`). `true` for a table that does not exist.
    ///
    /// Default: `false`, inlining nothing.
    fn table_types_support_inlining(&self, _schema_name: &str, _table_name: &str) -> Result<bool> {
        Ok(false)
    }

    /// The first of `columns` with a name official reserves in this catalog's
    /// DuckLake format and refuses to give a new top-level column: in 1.0,
    /// `row_id`, `begin_snapshot`, `end_snapshot` and DuckDB's two internal
    /// names, while inlining is enabled; in 1.1, any name starting with
    /// `_ducklake_`, at any inlining limit (see
    /// [`reserves_ducklake_prefix`](Self::reserves_ducklake_prefix)). Names
    /// compare without regard to ASCII case. Writes call it before creating
    /// the table or uploading.
    ///
    /// Default: `None`, reserving no name.
    fn reserved_inlining_column(&self, _columns: &[String]) -> Result<Option<String>> {
        Ok(None)
    }

    /// Whether this catalog's DuckLake format (1.1 on) reserves the
    /// `_ducklake_` column-name prefix, so that a name
    /// [`reserved_inlining_column`](Self::reserved_inlining_column) returns
    /// is refused with inlining enabled or not.
    ///
    /// Default: `false`, the DuckLake 1.0 rule.
    fn reserves_ducklake_prefix(&self) -> Result<bool> {
        Ok(false)
    }

    /// Store a small insert in the catalog instead of writing a Parquet file.
    ///
    /// Implementations create or reuse the per-`(table_id, schema_version)`
    /// physical table, register it in `ducklake_inlined_data_tables`, insert the
    /// rows with their stable row ids and snapshot bounds, update table stats,
    /// record `commit_metadata` and the snapshot change ledger (appending to any
    /// DDL entries already recorded for the snapshot), and — when
    /// `expected_base_snapshot_id` is set and `mode` is not Replace — abort with
    /// [`crate::DuckLakeError::Conflict`] if the table's data-file generation
    /// changed since that snapshot, all in the same transaction as the snapshot
    /// commit.
    #[allow(clippy::too_many_arguments)]
    fn register_inlined_data(
        &self,
        _table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        _snapshot_id: i64,
        _batches: &[RecordBatch],
        _mode: WriteMode,
        _base_snapshot: i64,
        _columns: &[ColumnDef],
        _column_ids: &[i64],
        _commit_metadata: &SnapshotCommitMetadata,
        _expected_base_snapshot_id: Option<i64>,
    ) -> Result<CommitIds> {
        Err(DuckLakeError::InvalidConfig(
            "data inlining is not supported by this metadata writer".to_string(),
        ))
    }

    /// Commit staged changes for multiple tables in one metadata transaction.
    ///
    /// Implementations allocate one snapshot, evaluate the optional table-state
    /// fence once for the complete write, and make every table change visible
    /// together. A returned error must leave no staged metadata visible.
    fn commit_multi_table(
        &self,
        _writes: &[StagedTableWrite],
        _commit_metadata: &SnapshotCommitMetadata,
        _expected_base_snapshot_id: Option<i64>,
    ) -> Result<MultiTableCommit> {
        Err(DuckLakeError::InvalidConfig(
            "multi-table writes are not supported by this metadata writer".to_string(),
        ))
    }

    /// Lock the catalog against other commits and draw the id the next commit
    /// takes, for a staged commit whose rewritten delete files were refused
    /// because another snapshot took the id they were dated to. The caller
    /// writes them again dated to the reserved id and commits through the
    /// reservation, so the retry cannot lose the id again. The lock is held
    /// while the caller writes the files, so the caller reads no catalog
    /// metadata through this writer in the meantime.
    ///
    /// Other commits to the catalog wait for the lock meanwhile, up to the
    /// writer's lock timeout. A commit that waits for it blocks its thread. On
    /// a multi-threaded runtime the worker is handed off first, so the uploads
    /// go on; on a `current_thread` runtime one made by another task of the
    /// same runtime also stops the uploads it waits for, until its lock
    /// timeout fails it.
    ///
    /// This is not DuckLake behaviour: official retries without a lock (see
    /// `PostgresMetadataWriter::with_reserved_retry_snapshots`, the only
    /// writer that implements it, and only when opted in).
    ///
    /// Default: `None`. The commit then retries as official does: it waits,
    /// then re-dates to [`Self::next_snapshot_id`], which another commit can
    /// still take first.
    fn reserve_commit_snapshot(&self) -> Result<Option<Box<dyn ReservedCommitSnapshot + '_>>> {
        Ok(None)
    }

    /// Register a positional delete file for a single data file, superseding any
    /// prior live delete file for it (at most one is live per data file).
    ///
    /// In one transaction, abort with [`crate::DuckLakeError::Conflict`] if either
    /// the target `data_file_id` is no longer the live data file (a concurrent
    /// Replace/compaction retired it since `base_snapshot`, invalidating the
    /// resolved positions) or the currently-live delete file for it no longer
    /// matches `expected_prev_delete_file` (a concurrent delete on the same file
    /// won the race), or if the table was dropped, altered, compacted or inserted
    /// into since `base_snapshot`, as official DuckLake's delete refuses those
    /// (`CheckForConflicts`). Otherwise end the prior delete file and insert
    /// `delete`, which must carry the cumulative position set.
    ///
    /// Sees only Parquet data and delete files, never inlined rows or inlined
    /// deletions. On a table with data inlining enabled, use
    /// [`DuckLakeTable::keyed_mutation`](crate::DuckLakeTable::keyed_mutation), a
    /// scan, or [`DuckLakeTable::locate_rowids`](crate::DuckLakeTable::locate_rowids)
    /// instead.
    ///
    /// Default: unsupported; backends override it.
    #[allow(clippy::too_many_arguments)]
    fn set_delete_file(
        &self,
        _table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        _snapshot_id: i64,
        _data_file_id: i64,
        _expected_prev_delete_file: Option<i64>,
        _base_snapshot: i64,
        _delete: &DeleteFileInfo,
    ) -> Result<CommitIds> {
        Err(DuckLakeError::InvalidConfig(
            "set_delete_file is not supported by this metadata writer".to_string(),
        ))
    }

    /// Atomically register one new data file AND apply positional deletes to
    /// existing data files, in a SINGLE snapshot — the primitive behind an
    /// update/upsert (supersede rows and insert their new versions in one commit).
    ///
    /// In one transaction: allocate one snapshot; insert `file` and advance the
    /// stats/row-lineage counter exactly as
    /// [`register_data_file`](MetadataWriter::register_data_file); then, for each
    /// [`DeleteFileEntry`], apply the same target-file fence + compare-and-swap +
    /// retire-prior + insert-cumulative as
    /// [`set_delete_file`](MetadataWriter::set_delete_file), all stamped with that
    /// one snapshot. Advance the catalog head LAST, so the append and every delete
    /// become visible together — never a half-applied intermediate state. Aborts
    /// with [`crate::DuckLakeError::Conflict`] on the first entry whose target
    /// data file was retired since `base_snapshot`, or whose live delete file no
    /// longer matches `expected_prev_delete_file`.
    ///
    /// `deletes` may be empty (equivalent to
    /// [`register_data_file`](MetadataWriter::register_data_file)); each entry
    /// must target a distinct `data_file_id`.
    ///
    /// Default: unsupported; backends override it.
    #[allow(clippy::too_many_arguments)]
    fn register_data_file_with_deletes(
        &self,
        _table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        _snapshot_id: i64,
        _file: &DataFileInfo,
        _deletes: &[DeleteFileEntry],
        _mode: WriteMode,
        _base_snapshot: i64,
        _columns: &[ColumnDef],
        _column_ids: &[i64],
    ) -> Result<CommitIds> {
        Err(DuckLakeError::InvalidConfig(
            "register_data_file_with_deletes is not supported by this metadata writer".to_string(),
        ))
    }

    /// Registers a data file with positional deletes and commit metadata.
    ///
    /// The default implementation accepts empty metadata and otherwise returns
    /// an error. Metadata backends that support these fields override it.
    #[allow(clippy::too_many_arguments)]
    fn register_data_file_with_deletes_and_commit_metadata(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        snapshot_id: i64,
        file: &DataFileInfo,
        deletes: &[DeleteFileEntry],
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<CommitIds> {
        if expected_base_snapshot_id.is_some() {
            return Err(DuckLakeError::InvalidConfig(
                "conditional combined writes are not supported by this metadata writer".to_string(),
            ));
        }
        commit_metadata.ensure_supported_by_default()?;
        self.register_data_file_with_deletes(
            table_id,
            schema_name,
            table_name,
            snapshot_id,
            file,
            deletes,
            mode,
            base_snapshot,
            columns,
            column_ids,
        )
    }

    /// Atomically register N new data files AND apply positional deletes to
    /// existing data files, in a SINGLE snapshot — the multi-file form of
    /// [`register_data_file_with_deletes`], for a keyed mutation whose appended
    /// side spans several files (one per partition, or a rolled sequence).
    ///
    /// [`register_data_file_with_deletes`]: MetadataWriter::register_data_file_with_deletes
    ///
    /// In one transaction: allocate one snapshot; insert every file in `files`,
    /// each drawing a distinct `row_id_start` from the advancing row-lineage
    /// counter and carrying its own per-column stats and partition assignment,
    /// exactly as [`register_data_files`](MetadataWriter::register_data_files);
    /// then, for each [`DeleteFileEntry`], apply the same target-file fence +
    /// compare-and-swap + retire-prior + insert-cumulative as
    /// [`set_delete_file`](MetadataWriter::set_delete_file), all stamped with
    /// that one snapshot. Advance the catalog head LAST, so every appended file
    /// and every delete become visible together — never a half-applied
    /// intermediate state. Aborts with [`crate::DuckLakeError::Conflict`] on the
    /// first entry whose target data file was retired since `base_snapshot`, or
    /// whose live delete file no longer matches `expected_prev_delete_file`.
    ///
    /// `files` must be non-empty; `deletes` may be empty (equivalent to
    /// [`register_data_files`](MetadataWriter::register_data_files)) and each
    /// entry must target a distinct `data_file_id`.
    ///
    /// Default: unsupported; backends override it.
    #[allow(clippy::too_many_arguments)]
    fn register_data_files_with_deletes(
        &self,
        _table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        _snapshot_id: i64,
        _files: &[DataFileInfo],
        _deletes: &[DeleteFileEntry],
        _mode: WriteMode,
        _base_snapshot: i64,
        _columns: &[ColumnDef],
        _column_ids: &[i64],
    ) -> Result<CommitIds> {
        Err(DuckLakeError::InvalidConfig(
            "register_data_files_with_deletes is not supported by this metadata writer".to_string(),
        ))
    }

    /// Registers multiple data files with positional deletes and commit metadata.
    ///
    /// The default implementation accepts empty metadata and otherwise returns
    /// an error. Metadata backends that support these fields override it.
    #[allow(clippy::too_many_arguments)]
    fn register_data_files_with_deletes_and_commit_metadata(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        snapshot_id: i64,
        files: &[DataFileInfo],
        deletes: &[DeleteFileEntry],
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<CommitIds> {
        if expected_base_snapshot_id.is_some() {
            return Err(DuckLakeError::InvalidConfig(
                "conditional combined multi-file writes are not supported by this metadata writer"
                    .to_string(),
            ));
        }
        commit_metadata.ensure_supported_by_default()?;
        self.register_data_files_with_deletes(
            table_id,
            schema_name,
            table_name,
            snapshot_id,
            files,
            deletes,
            mode,
            base_snapshot,
            columns,
            column_ids,
        )
    }

    /// Apply positional deletes to one or more existing data files in a SINGLE
    /// new snapshot, WITHOUT appending any data file — the commit behind a SQL
    /// `DELETE ... WHERE`. This is [`register_data_file_with_deletes`] minus the
    /// append: it does not require (and never writes) a new data file, so a pure
    /// delete does not create a spurious empty data file.
    ///
    /// [`register_data_file_with_deletes`]: MetadataWriter::register_data_file_with_deletes
    ///
    /// In one transaction: allocate one snapshot (carrying `schema_version`
    /// forward — a delete is not DDL); then for each [`DeleteFileEntry`] apply the
    /// same target-file fence + compare-and-swap + retire-prior + insert-cumulative
    /// as [`set_delete_file`](MetadataWriter::set_delete_file), all stamped with
    /// that one snapshot; advance the catalog head LAST, so every file's delete
    /// becomes visible together (atomic multi-file DELETE) — never a half-applied
    /// state. Aborts with [`crate::DuckLakeError::Conflict`] when another
    /// transaction deleted from, dropped or compacted one of the target data
    /// files since `base_snapshot`, whether its deletion was written to a
    /// delete file or inlined, as official DuckLake's commit does; deletions
    /// from other data files of the table do not conflict.
    ///
    /// `deletes` must be non-empty (an empty delete is a caller-side no-op that
    /// must NOT reach here — it would create an empty snapshot); each entry must
    /// target a distinct `data_file_id`.
    ///
    /// Default: unsupported; backends override it.
    fn commit_positional_deletes(
        &self,
        _table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        _base_snapshot: i64,
        _deletes: &[DeleteFileEntry],
    ) -> Result<CommitIds> {
        Err(DuckLakeError::InvalidConfig(
            "positional DELETE is not supported on this metadata backend".to_string(),
        ))
    }

    /// End visible inlined rows in one new snapshot. Implementations must fence
    /// every row against `base_snapshot`, set `end_snapshot` only while it is
    /// still live, and decrement the current table row count atomically.
    fn commit_inlined_deletes(
        &self,
        _table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        _base_snapshot: i64,
        _rows: &[InlinedRowRef],
    ) -> Result<CommitIds> {
        Err(DuckLakeError::InvalidConfig(
            "inlined-row DELETE is not supported on this metadata backend".to_string(),
        ))
    }

    /// This backend's snapshot expiry and file cleanup, which
    /// [`DuckLakeCatalog::checkpoint`](crate::DuckLakeCatalog::checkpoint) runs.
    /// `None` when the backend implements neither.
    fn maintenance(&self) -> Option<&dyn crate::maintenance::CatalogMaintenance> {
        None
    }

    /// Unregister and drop every empty superseded inlined data table: one whose
    /// schema version is below the newest version registered for its table and
    /// which holds no rows. Ports official's `DropEmptySupersededInlinedTables`,
    /// which runs after a flush commits, across the whole catalog (on the
    /// multicatalog layout, across the writer's catalog).
    ///
    /// A superseded table that still holds rows is kept. A catalog without the
    /// registry has nothing to drop.
    ///
    /// Default: no inlined storage, nothing to drop.
    fn drop_empty_superseded_inlined_tables(&self) -> Result<()> {
        Ok(())
    }

    /// Apply positional and inlined-row deletes in one snapshot. The default
    /// dispatches when only one storage form is present; backends supporting a
    /// table that mixes both forms override this for an atomic combined commit.
    fn commit_deletes(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        base_snapshot: i64,
        positional: &[DeleteFileEntry],
        inlined: &[InlinedRowRef],
    ) -> Result<CommitIds> {
        match (positional.is_empty(), inlined.is_empty()) {
            (false, true) => self.commit_positional_deletes(
                table_id,
                schema_name,
                table_name,
                base_snapshot,
                positional,
            ),
            (true, false) => self.commit_inlined_deletes(
                table_id,
                schema_name,
                table_name,
                base_snapshot,
                inlined,
            ),
            (false, false) => Err(DuckLakeError::InvalidConfig(
                "combined positional and inlined-row DELETE is not supported on this metadata backend"
                    .to_string(),
            )),
            (true, true) => Err(DuckLakeError::InvalidConfig(
                "commit_deletes requires at least one delete".to_string(),
            )),
        }
    }

    /// Commit a compaction (`merge_adjacent_files` / `rewrite_data_files`) in
    /// ONE new snapshot: register the rewritten `outputs`, retire every `source`
    /// data file AND its live delete file, and record official's
    /// `merge_adjacent:<id>` (for [`SourceRetirement::Remove`]) or
    /// `rewrite_delete:<id>` (for [`SourceRetirement::Retire`]) in
    /// `ducklake_snapshot_changes`. `record_count` is left as it is, as
    /// official's compaction leaves it, and `file_size_bytes` is read back from
    /// the live data files, as official's is.
    ///
    /// `retirement` decides how the sources are retired:
    /// [`SourceRetirement::Remove`] (merge — the partial output covers every
    /// snapshot, so remove the source rows AND schedule their files for
    /// deletion) or [`SourceRetirement::Retire`] (rewrite — the sources still
    /// serve time travel, so set `end_snapshot` but do NOT schedule them).
    /// Either way, no file is physically deleted here.
    ///
    /// Compaction changes the physical file layout, not the logical rows, so
    /// the commit does not conflict with a concurrent append, nor with a
    /// change to a data file that is not one of `sources`. As official
    /// DuckLake's commit does, it aborts with
    /// [`crate::DuckLakeError::Conflict`] when the table was dropped, or
    /// another transaction deleted from (through a delete file or inlined),
    /// dropped or compacted a source file, since `base_snapshot`; each source
    /// must also still be live with the live delete file
    /// [`CompactionSourceFile::delete_file_id`], so retired rows can never be
    /// resurrected into an output. The new snapshot carries `schema_version`
    /// forward (compaction is not DDL). `base_snapshot` is the catalog head the
    /// sources were read at.
    ///
    /// Each output is registered with `end_snapshot` NULL, `row_id_start` from
    /// [`CompactionOutputFile::file`] when it is [`RowIdStart::Preserved`] (a
    /// merge of rowid-adjacent files) and NULL otherwise (rowids come from the
    /// embedded column either way), its
    /// [`CompactionOutputFile::partial_max`], and `begin_snapshot` =
    /// [`CompactionOutputFile::begin_snapshot`] (or the new snapshot when that is
    /// `None`).
    ///
    /// Default: unsupported; the SQLite and Postgres backends override it.
    fn commit_compaction(
        &self,
        _table_id: i64,
        _base_snapshot: i64,
        _sources: &[CompactionSourceFile],
        _outputs: &[CompactionOutputFile],
        _retirement: SourceRetirement,
    ) -> Result<CommitIds> {
        Err(DuckLakeError::InvalidConfig(
            "compaction is not supported on this metadata backend".to_string(),
        ))
    }

    /// Commit an inlined-data flush (`ducklake_flush_inlined_data`) of one or
    /// more tables in ONE new snapshot, mirroring official DuckLake's flush.
    ///
    /// `base_snapshot` is the snapshot the inlined rows were read at. In one
    /// transaction the implementation:
    ///
    /// - aborts with [`crate::DuckLakeError::Conflict`] when a table was dropped,
    ///   or had inlined rows deleted or flushed, after `base_snapshot`; when
    ///   a table whose inlined file deletions it moves was inserted into or
    ///   altered since; and when another transaction wrote a delete file for,
    ///   dropped or compacted a data file whose inlined deletions it moves, as
    ///   official's check refuses those. An inlined deletion of such a file
    ///   recorded since does not conflict: the flush moves only those at or
    ///   before `base_snapshot`
    ///   ([`InlinedFlushFileDelete::expected_prev_delete_file`] and the data
    ///   file's liveness are compare-and-swap guards as well);
    /// - registers each [`InlinedFlushFile`] with its own `begin_snapshot`,
    ///   `partial_max` and `row_id_start`, its column stats and partition values,
    ///   and its delete file;
    /// - registers each [`InlinedFlushFileDelete`], removing and scheduling the
    ///   delete file it replaces;
    /// - deletes the flushed rows (`begin_snapshot <= base_snapshot`) from the
    ///   inlined-data tables and the moved rows from the inlined-delete table;
    /// - adds the files' sizes to `ducklake_table_stats.file_size_bytes` and
    ///   refreshes the column stats, leaving `record_count` and `next_row_id`
    ///   alone (the rows were counted when they were inlined);
    /// - records `changes_made` as official does — `deleted_from_table:<id>` for
    ///   moved file deletions, then `inline_flush:<id>` for flushed rows — and
    ///   carries `schema_version` forward.
    ///
    /// Returns the new snapshot id. Dropping the superseded inlined tables the
    /// commit empties is a separate step,
    /// [`Self::drop_empty_superseded_inlined_tables`], which every flush runs after
    /// this commit when it flushed rows.
    ///
    /// Default: unsupported.
    fn commit_inlined_flush(
        &self,
        _base_snapshot: i64,
        _tables: &[InlinedFlushTable],
    ) -> Result<i64> {
        Err(DuckLakeError::Unsupported(
            "flushing inlined data is not supported by this metadata writer".to_string(),
        ))
    }

    /// Truncate a table: end EVERY live data file (and its live delete file) in
    /// one new snapshot, WITHOUT rewriting any data — the commit behind a SQL
    /// `DELETE FROM t` with no `WHERE`. Mirrors the file-ending drop_table
    /// performs, but leaves the table's schema live. The ended files leave the
    /// statistics as official's dropped files do: `record_count` falls by their
    /// rows, and the column statistics are reset once it reaches zero and
    /// removed while rows remain (ended inlined rows change neither).
    /// `next_row_id` is preserved (rowids stay monotonic).
    ///
    /// Returns the number of rows removed (the table's live row count immediately
    /// before the truncate: gross `record_count` minus still-live delete counts),
    /// which the SQL `DELETE` reports as rows affected. The count is computed
    /// inside the same transaction that ends the files, so it is consistent with
    /// what was removed.
    ///
    /// Default: unsupported; backends override it.
    fn commit_truncate(
        &self,
        _table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        _base_snapshot: i64,
    ) -> Result<u64> {
        Err(DuckLakeError::InvalidConfig(
            "DELETE (truncate) is not supported on this metadata backend".to_string(),
        ))
    }

    /// Roll back a *pure-append* delta committed after `base_snapshot`: end
    /// (retire) every live data file whose `begin_snapshot > base_snapshot` — the
    /// files an append added on top of `base_snapshot` — in ONE new snapshot,
    /// WITHOUT rewriting data, returning the table's live content to exactly what
    /// it was at `base_snapshot`. This is the commit behind undoing an append that
    /// committed its DuckLake snapshot but whose post-commit step (e.g. a search
    /// index build) failed before the higher layer published it: the appended rows
    /// sit at the catalog head, unreferenced by any published generation, and a
    /// blind retry would stack a second copy on them. Retiring them here leaves a
    /// clean base so the retry appends exactly once.
    ///
    /// The appended rows are the table's live data files with `begin_snapshot >
    /// base_snapshot` and its live inlined rows (in its
    /// `ducklake_inlined_data_<table_id>_<version>` tables) inserted after
    /// `base_snapshot`; the files and the rows are ended at the new snapshot.
    ///
    /// Refuses with [`crate::DuckLakeError::Conflict`] if the delta since
    /// `base_snapshot` is NOT a pure append — specifically if any of these exist
    /// for the table: a delete file with `begin_snapshot` or `partial_max` after
    /// `base_snapshot` (a delete file rewritten by a later statement begins at its
    /// earliest deletion, which may precede `base_snapshot`), a data file present
    /// at/before `base_snapshot` that was ended after it (`begin_snapshot <=
    /// base_snapshot AND end_snapshot > base_snapshot`) or that holds rows from
    /// after it (`partial_max > base_snapshot`, as a flush writes), an inlined row
    /// ended after `base_snapshot`, a row of `ducklake_inlined_delete_<table_id>`
    /// with `begin_snapshot > base_snapshot`, a column version changed after it
    /// (`begin_snapshot > base_snapshot OR end_snapshot > base_snapshot`), or a
    /// partition-spec change after it where the backend checks one (SQLite, DuckDB
    /// and MySQL). Forward-only retirement cannot faithfully revert a delete /
    /// replace / update / flush / schema-promotion, so in those cases the caller
    /// must keep its read freeze and surface the state rather than expose a
    /// half-reverted table. The purity checks run BEFORE the no-op return, so a
    /// delete-only orphan (nothing appended) still yields `Conflict`, not a silent
    /// no-op.
    ///
    /// The guard covers the snapshot-visible change tables that can make a delta
    /// non-append: data files, delete files, inlined rows and inlined deletions,
    /// and columns. Per-file partition values need no check — they hang off
    /// `data_file_id`, so retiring a file leaves its values attached exactly as
    /// any other retired file's are.
    ///
    /// Not covered on multi-catalog PostgreSQL: a `SET`/`RESET PARTITIONED BY`
    /// committed after `base_snapshot`. It changes no column, so the delta still
    /// reads as a pure append and the
    /// appended files are retired — leaving the new spec in place with no data under
    /// it. That is a consistent state (the retry re-appends under the live spec), but
    /// it is not a *revert* to `base_snapshot`; a caller needing exact reversion must
    /// serialize partition DDL against this, as the contract below already requires
    /// for writes.
    ///
    /// The retired files leave the statistics as the files official's `DELETE`
    /// drops do: `record_count` falls by their rows, and the column statistics
    /// are reset once it reaches zero and removed while rows remain. Retired
    /// inlined rows change neither, and `next_row_id` is preserved (rowids stay
    /// monotonic — retired ranges are never reused).
    /// The snapshot records `deleted_from_table` for retired files and
    /// `inlined_delete` for retired inlined rows. Advances the catalog head LAST.
    /// Returns the new snapshot id, or `None` if nothing was appended (a no-op —
    /// no snapshot is created).
    ///
    /// # Caller contract
    /// `base_snapshot` MUST be a real `ducklake_snapshot.snapshot_id` — the table's
    /// current published generation — because `begin_snapshot > base_snapshot` is
    /// what distinguishes the orphaned append from published data. The caller MUST
    /// serialize writes to the table (e.g. a per-table write lock) so no concurrent
    /// legitimate append has a live file with `begin_snapshot > base_snapshot` that
    /// this would wrongly retire.
    ///
    /// Default: unsupported; the SQLite, DuckDB, MySQL and multi-catalog
    /// PostgreSQL backends override it.
    fn retire_appends_since(&self, _table_id: i64, _base_snapshot: i64) -> Result<Option<i64>> {
        Err(DuckLakeError::InvalidConfig(
            "retire_appends_since is not supported on this metadata backend".to_string(),
        ))
    }

    /// Register a data file that already carries DuckLake field-ids — e.g. a
    /// parquet copied verbatim from another catalog — adopting `column_ids` as
    /// the destination table's column ids so the file's embedded field-ids
    /// resolve on read. Self-contained (no `begin_write_transaction`): creates
    /// the table/columns on first write, appends after.
    ///
    /// `column_ids` must be non-empty and 1:1 with the recursive catalog nodes
    /// flattened from `columns`, in depth-first preorder. A mismatch is rejected
    /// with [`crate::DuckLakeError::InvalidConfig`].
    ///
    /// # Row lineage
    ///
    /// The file gets a fresh range off the destination's `next_row_id` by
    /// default, so the source's rowids do not carry over. That is wrong for a
    /// file the source recorded with `row_id_start IS NULL`, which carries its
    /// rowids inline: a number here advertises ids the file does not hold.
    /// Carry the source's value with [`DataFileInfo::with_source_row_id_start`]
    /// and its table's `next_row_id` with [`DataFileInfo::with_row_id_floor`].
    ///
    /// # Partitioning
    ///
    /// Nothing is rewritten here, so a partition assignment can only be *carried*,
    /// not derived: set it with [`DataFileInfo::with_partition`] and it is persisted
    /// (`ducklake_data_file.partition_id` + `ducklake_file_partition_value`).
    /// Promoting into a partitioned table without it is refused by the partition
    /// fence — an unpartitioned file cannot satisfy a live spec.
    ///
    /// The caller asserts the file holds rows of exactly ONE partition; only that
    /// caller can know, since the values are not checked against the file's contents.
    /// Official DuckLake's `ducklake_add_data_files` works the same way, reading the
    /// values from the file's Hive path and validating only their shape. What IS
    /// checked here is the shape against the live spec (see
    /// `validate_promoted_partition_values`).
    ///
    /// Two ways to satisfy the contract safely: copy the values from the source
    /// catalog when promoting files that a partitioned DuckLake table already wrote
    /// (they are single-partition by construction), or, for a file of unknown
    /// provenance, check the parquet footer's per-column min/max first — for an
    /// `identity` key, `min == max == value` proves the file is single-partition
    /// without reading a row.
    ///
    /// Promoting into a partitioned table WITHOUT an assignment is refused with a
    /// message naming the fix — not the partition fence's concurrency wording, which
    /// would misdescribe what went wrong.
    ///
    /// # Column statistics
    ///
    /// Nothing is read here either, so statistics can only be *carried*:
    /// [`DataFileInfo::column_stats`] is persisted as given to
    /// `ducklake_file_column_stats` under the assigned `data_file_id`, and the
    /// files' statistics are merged into the table's `ducklake_table_column_stats`
    /// roll-up in the same commit, as every other register path does. A promoted file is the same
    /// bytes the source catalog described, so the source's rows for it are
    /// exactly right for the copy — `contains_nan` included, which a footer
    /// re-read could not recover, and without which a float `max_value` is
    /// never trusted. Copy them rather than re-harvesting.
    ///
    /// Each stat names a column by `column_id`, and that id must be one of the
    /// adopted `column_ids`: the rows are stored verbatim and the roll-up groups
    /// by id, so a stat for any other column would put a table-wide bound on a
    /// column the table does not have. One naming another id, or naming one id
    /// twice for one file, is refused with [`crate::DuckLakeError::InvalidConfig`].
    /// A source that recorded no statistics for a file yields an empty vector,
    /// which persists nothing; the roll-up then reports that file's columns as
    /// unknown, which is what the source reported too.
    ///
    /// # Sort order
    ///
    /// A table's sort order is NOT enforced here: promoting an unsorted file into a
    /// sorted table is allowed, not an error. Sort order only affects how tight a
    /// file's min/max statistics are — an unsorted file reads back correctly, it just
    /// prunes less well, and a later compaction re-sorts it. Contrast partitioning,
    /// where a wrong value makes the read path prune away live rows, which is why
    /// that IS enforced. Official DuckLake's `ducklake_add_data_files` likewise
    /// ignores sort order entirely.
    ///
    /// Default: unsupported; only multicatalog Postgres, whose column ids are
    /// reusable across catalogs, implements it.
    ///
    /// Shorthand for [`register_existing_data_file_with_delete`] with no delete file.
    ///
    /// [`register_existing_data_file_with_delete`]: MetadataWriter::register_existing_data_file_with_delete
    #[allow(clippy::too_many_arguments)]
    fn register_existing_data_file(
        &self,
        schema_name: &str,
        table_name: &str,
        columns: &[ColumnDef],
        column_ids: &[i64],
        file: &DataFileInfo,
        mode: WriteMode,
    ) -> Result<CommitIds> {
        self.register_existing_data_file_with_delete(
            schema_name,
            table_name,
            columns,
            column_ids,
            file,
            None,
            mode,
        )
    }

    /// [`register_existing_data_file`] that also attaches `delete`, an existing
    /// positional delete file for `file`, in the same commit.
    ///
    /// Positional deletes address rows by their position inside the data file, so a
    /// delete file stays valid for any byte-identical copy — or reference — of that
    /// file. A database fork uses this to carry the source table's row-level deletes
    /// across without rewriting either file: both `file` and `delete` are registered
    /// with the source's paths marked absolute (`with_absolute_path`) and with the
    /// source's catalog named as their owner (`with_owner_catalog`), and the
    /// destination reads exactly what the source read at that snapshot.
    ///
    /// # Ownership
    ///
    /// `with_owner_catalog` is what makes a row a reference, not the absolute path.
    /// Omit it and the row says "my own file, spelled absolutely" — which is the
    /// right answer for promoting a file this catalog wrote outside its own layout,
    /// and the wrong one for a fork, whose reclaim paths would then delete the
    /// source's object. Naming the registering catalog as the owner is rejected:
    /// a row cannot reference itself, and such a row would never be reclaimed by
    /// anyone.
    ///
    /// The delete row is inserted with the freshly assigned `data_file_id`, the
    /// commit's snapshot, and `delete`'s own path, relativity, sizes and count, none
    /// of which are checked against the file's contents (the caller copied them from
    /// the source catalog).
    ///
    /// Default: unsupported, like [`register_existing_data_file`].
    ///
    /// [`register_existing_data_file`]: MetadataWriter::register_existing_data_file
    #[allow(clippy::too_many_arguments)]
    fn register_existing_data_file_with_delete(
        &self,
        _schema_name: &str,
        _table_name: &str,
        _columns: &[ColumnDef],
        _column_ids: &[i64],
        _file: &DataFileInfo,
        _delete: Option<&DeleteFileInfo>,
        _mode: WriteMode,
    ) -> Result<CommitIds> {
        Err(DuckLakeError::InvalidConfig(
            "register_existing_data_file is not supported by this metadata writer".to_string(),
        ))
    }

    /// Promote MANY existing files — and, optionally, establish the table's
    /// partition and sort specs — in ONE commit.
    ///
    /// The plural sibling of [`register_existing_data_file_with_delete`], with the
    /// same per-file contract: every rule that method documents about column ids,
    /// ownership, row lineage, partition assignments, column statistics and sort
    /// order holds here, per entry. What changes is the commit boundary. A caller adopting a whole
    /// table — a database fork, registering every file of a source generation by
    /// reference — lands ONE snapshot rather than N, and either the whole batch is
    /// visible or none of it is.
    ///
    /// `mode` applies to the batch as a whole: `Replace` retires the prior
    /// generation once, before any of `files` is inserted, so the batch reads as a
    /// single new generation rather than N successive replaces (which would leave
    /// only the last file live). `files` may be empty, which creates the table (and
    /// its layout) with no data.
    ///
    /// A path may appear at most once. Each entry becomes its own
    /// `ducklake_data_file` row, so a repeat would double the table's record count
    /// and give one object two row-id ranges. Official's plural entry point
    /// deduplicates rather than refusing, which is right for it: its entries are
    /// bare paths from glob expansion, so two for one path are identical and
    /// dropping one loses nothing. An entry here carries the caller's own record
    /// count, sizes, row-id policy, partition values, ownership and delete file, so
    /// two entries for one path can disagree — and silently keeping the first would
    /// drop a delete file the second carried, making the destination read rows the
    /// source had deleted.
    ///
    /// # Layout
    ///
    /// `layout` writes the partition and/or sort spec on this commit's snapshot,
    /// after the columns are inserted and before the files are fenced. That
    /// ordering is the point: a partition spec names its key columns by NAME, and
    /// a column is only resolvable once a commit has created it — but the only
    /// commit that creates the destination's columns under the SOURCE's
    /// `column_ids` (which the promoted parquet's embedded field-ids resolve
    /// against) is this one. Without it, a partitioned promote has to register a
    /// throwaway file first just to mint the columns, then set the spec, then
    /// register the real batch.
    ///
    /// When `layout` sets a partition spec, its `partition_id` does not exist
    /// until this commit mints it, so each file carries values only (
    /// [`DataFileInfo::with_partition_values`]) and the batch stamps the new
    /// generation onto every one. A file that already carries a `partition_id` is
    /// rejected: it can only name a generation this call is about to supersede.
    /// With no partition spec in `layout`, files carry their own `partition_id` as
    /// usual ([`DataFileInfo::with_partition`]) and are fenced against the live
    /// generation.
    ///
    /// The mirror case is rejected too: partition values on a file that names no
    /// generation, promoted into a table with no live spec. There is nothing for
    /// such values to mean, and persisting them would leave
    /// `ducklake_file_partition_value` rows hanging off a `NULL partition_id`.
    ///
    /// # Default
    ///
    /// Unsupported, except that a single file with no layout falls through to
    /// [`register_existing_data_file_with_delete`] — so a backend implementing only
    /// the singular still serves the degenerate batch. Only multicatalog Postgres,
    /// whose column ids are reusable across catalogs, implements the rest.
    ///
    /// [`register_existing_data_file_with_delete`]: MetadataWriter::register_existing_data_file_with_delete
    #[allow(clippy::too_many_arguments)]
    fn register_existing_data_files(
        &self,
        schema_name: &str,
        table_name: &str,
        columns: &[ColumnDef],
        column_ids: &[i64],
        files: &[PromotedFile],
        layout: Option<&PromoteLayout>,
        mode: WriteMode,
    ) -> Result<CommitIds> {
        let no_layout = layout.is_none_or(PromoteLayout::is_empty);
        match files {
            [only] if only.partial_max.is_some() => Err(DuckLakeError::Unsupported(
                "this metadata writer cannot register a promoted file's partial_max".to_string(),
            )),
            [only] if no_layout => self.register_existing_data_file_with_delete(
                schema_name,
                table_name,
                columns,
                column_ids,
                &only.file,
                only.delete.as_ref(),
                mode,
            ),
            _ => Err(DuckLakeError::InvalidConfig(
                "register_existing_data_files (batched promote / layout) is not supported by                  this metadata writer"
                    .to_string(),
            )),
        }
    }

    /// [`register_existing_data_files`](MetadataWriter::register_existing_data_files)
    /// that also gives the registered table exactly `tags` (its comment among
    /// them) in the same commit, ending any other tag it had: a table fork
    /// carries its source's tags.
    ///
    /// Default: with no tags, `register_existing_data_files`; otherwise
    /// unsupported. Multi-catalog PostgreSQL implements it.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn register_existing_data_files_with_tags(
        &self,
        schema_name: &str,
        table_name: &str,
        columns: &[ColumnDef],
        column_ids: &[i64],
        files: &[PromotedFile],
        layout: Option<&PromoteLayout>,
        mode: WriteMode,
        tags: &CarriedTags,
    ) -> Result<CommitIds> {
        if !tags.is_empty() {
            return Err(DuckLakeError::Unsupported(
                "this metadata writer cannot record tags with a registration".to_string(),
            ));
        }
        self.register_existing_data_files(
            schema_name,
            table_name,
            columns,
            column_ids,
            files,
            layout,
            mode,
        )
    }

    /// Publish a write's snapshot as the catalog head with no data file (CREATE
    /// TABLE, zero-row Replace). For `Replace`, retires the prior generation.
    /// See [`MetadataWriter::register_data_file`] for the parameters.
    ///
    /// Default no-op. Backends that advance the head in
    /// `begin_write_transaction` could rely on it, but both shipped backends
    /// override: multicatalog Postgres writes the snapshot/schema/table/column
    /// metadata and inserts the `ducklake_catalog_snapshot_map` head row, and
    /// SQLite (which defers the `ducklake_snapshot` row insert out of
    /// `begin_write_transaction`) inserts the snapshot row + column generation here.
    #[allow(clippy::too_many_arguments)]
    fn publish_snapshot(
        &self,
        _table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        _snapshot_id: i64,
        _mode: WriteMode,
        _base_snapshot: i64,
        _columns: &[ColumnDef],
        _column_ids: &[i64],
    ) -> Result<CommitIds> {
        Ok(CommitIds {
            snapshot_id: _snapshot_id,
            schema_id: 0,
            table_id: _table_id,
        })
    }

    /// End all existing data files for a table. Returns count of files ended.
    fn end_table_files(&self, table_id: i64, snapshot_id: i64) -> Result<u64>;

    /// Get the data path from catalog metadata.
    fn get_data_path(&self) -> Result<String>;

    /// The directory the files of `schema_name.table_name` go to, as readers
    /// resolve it from the stored paths: a live table's own, or, for a table
    /// not created yet, the directory under its live schema's path that the
    /// table's row will name. `None` when the schema does not exist either.
    /// A table official DuckDB renamed keeps its directory, and a schema it
    /// created may store a path other than its name, so files must not go
    /// where the names point. The default, `None`, leaves the directory to the
    /// names, as the multi-catalog layout lays files out.
    fn get_table_directory(&self, schema_name: &str, table_name: &str) -> Result<Option<String>> {
        let _ = (schema_name, table_name);
        Ok(None)
    }

    /// Return the live top-level column nullability for an existing table.
    ///
    /// `None` means the table does not exist. Writers use this read-only lookup
    /// before opening a write transaction so an incoming nullable Arrow field
    /// cannot weaken a catalog `nulls_allowed = false` constraint.
    fn get_table_column_nullability(
        &self,
        schema_name: &str,
        table_name: &str,
    ) -> Result<Option<Vec<(String, bool)>>>;

    /// Set the data path in catalog metadata.
    ///
    /// Returns without writing when the stored path already matches, so
    /// reopening a catalog leaves the metadata database untouched.
    fn set_data_path(&self, path: &str) -> Result<()>;

    /// Create the DuckLake catalog tables of a new catalog and record its
    /// layout version. A current catalog is left as it is; one that needs
    /// migrating is refused, as when the writer opened it, since this never
    /// migrates; each writer's `migrate` function does.
    fn initialize_schema(&self) -> Result<()>;

    /// Atomically set up catalog metadata for a write operation.
    /// Creates snapshot, schema, table, columns in a single transaction.
    /// If mode is `WriteMode::Replace`, ends existing data files.
    fn begin_write_transaction(
        &self,
        schema_name: &str,
        table_name: &str,
        columns: &[ColumnDef],
        mode: WriteMode,
    ) -> Result<WriteSetupResult>;

    /// The catalog id this writer is scoped to, when the backend has a notion
    /// of catalogs (multicatalog Postgres). Single-catalog backends (SQLite)
    /// return `None`, which keeps `DuckLakeTableWriter` from inserting a
    /// per-catalog directory segment into newly-written file paths and so
    /// preserves today's `{data_path}/{schema}/{table}/…` layout.
    fn catalog_id(&self) -> Option<i64> {
        None
    }

    /// Whether this backend supports row-level `UPDATE` (append the rewritten
    /// rows + apply positional deletes in one snapshot via
    /// [`register_data_file_with_deletes`](MetadataWriter::register_data_file_with_deletes)).
    ///
    /// Default `false`. Backends that implement the atomic append-with-deletes
    /// commit (SQLite, multicatalog Postgres) override it to `true`. The `UPDATE`
    /// planner path (`DuckLakeTable::update`) checks this up front and returns a
    /// clean "not supported" error for backends that don't (DuckDB, MySQL),
    /// rather than doing the file rewrites and only failing at commit.
    fn supports_update(&self) -> bool {
        false
    }

    /// Whether [`commit_multi_table`](MetadataWriter::commit_multi_table)
    /// commits the row mutations SQL `UPDATE` and `DELETE` stage on tables that
    /// use data inlining: inlined rows that keep the row ids of the rows they
    /// update, deletions of Parquet rows recorded in
    /// `ducklake_inlined_delete_<table_id>`, and data files dropped whole.
    ///
    /// Default `false`: those statements then write delete files and Parquet
    /// files only, and refuse to update inlined rows.
    fn supports_inlined_row_mutations(&self) -> bool {
        false
    }
}

/// Captures the `tracing` events a closure emits on its own thread, for tests
/// of what a migration reports.
///
/// The subscriber is the process's global default, not a scoped one. While a
/// single scoped dispatcher is registered, tracing evaluates a callsite that
/// another thread registers first against that thread's default alone, and
/// caches `never` for it: a migration test of another backend running in
/// parallel would silence a shared log line for good.
#[cfg(test)]
pub(crate) mod captured_log {
    use std::cell::RefCell;
    use std::fmt::Write as _;
    use std::sync::Once;

    thread_local! {
        /// The events of this thread, while it is inside [`capture`].
        static EVENTS: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
    }

    struct Capture;

    struct Fields(String);

    impl tracing::field::Visit for Fields {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            let _ = write!(self.0, " {}={value:?}", field.name());
        }
    }

    impl tracing::Subscriber for Capture {
        /// Decided per event, by the thread that emits it.
        fn register_callsite(
            &self,
            _: &'static tracing::Metadata<'static>,
        ) -> tracing::subscriber::Interest {
            tracing::subscriber::Interest::sometimes()
        }

        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            EVENTS.with(|events| events.borrow().is_some())
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut fields = Fields(event.metadata().level().to_string());
            event.record(&mut fields);
            EVENTS.with(|events| {
                if let Some(events) = events.borrow_mut().as_mut() {
                    events.push(fields.0);
                }
            });
        }

        fn enter(&self, _: &tracing::span::Id) {}

        fn exit(&self, _: &tracing::span::Id) {}
    }

    /// Run `run` and return its result with one line per event it emitted:
    /// the level, then each field as ` name=value`.
    pub(crate) fn capture<T>(run: impl FnOnce() -> T) -> (T, Vec<String>) {
        static INSTALL: Once = Once::new();
        INSTALL.call_once(|| {
            tracing::subscriber::set_global_default(Capture)
                .expect("no other global subscriber in this crate's unit tests");
        });
        // A callsite registered before the subscriber was installed cached
        // `never`; recompute every callsite with it.
        tracing::callsite::rebuild_interest_cache();
        EVENTS.with(|events| *events.borrow_mut() = Some(Vec::new()));
        let result = run();
        let events = EVENTS.with(|events| events.borrow_mut().take().unwrap_or_default());
        (result, events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DuckLakeError;
    use arrow::datatypes::Field;
    use std::sync::Arc;

    /// Each snapshot's watermark is the next id a later snapshot allocated,
    /// the head's past the last one, and never below an id in use at it.
    #[test]
    fn snapshot_watermarks_are_the_next_id_allocated() {
        // Snapshot 1 allocates 0..=1, 2 none, 3 allocates 2, 5 allocates
        // 3..=4; the head (6) is at 5.
        let created = [(5, 3, 4), (1, 0, 1), (3, 2, 2)];
        assert_eq!(
            snapshot_watermarks(&[0, 1, 2, 3, 4, 5], &created, 5),
            [0, 2, 2, 3, 3, 5]
        );
        // The rows of the ids snapshot 3 allocated are gone: snapshot 2
        // takes the next id that survives, which official's value is not
        // above.
        assert_eq!(
            snapshot_watermarks(&[1, 2, 4], &[(1, 0, 1), (5, 3, 4)], 5),
            [3, 3, 3]
        );
        // Ids not allocated in commit order: a snapshot is never below one
        // past the ids in use at it.
        assert_eq!(
            snapshot_watermarks(&[1, 2], &[(1, 7, 7), (2, 5, 5)], 8),
            [8, 8]
        );
        assert_eq!(snapshot_watermarks(&[], &created, 5), Vec::<i64>::new());
        assert_eq!(snapshot_watermarks(&[0, 1], &[], 4), [4, 4]);
    }

    #[test]
    fn snapshot_watermark_updates_set_only_unset_values_in_batches() {
        let snapshots = (0..501).collect::<Vec<i64>>();
        let catalog = snapshots.iter().map(|id| id + 1).collect::<Vec<_>>();
        let file = snapshots.iter().map(|id| id + 2).collect::<Vec<_>>();
        let updates = snapshot_watermark_updates(&snapshots, &catalog, &file);
        assert_eq!(updates.len(), 2);
        assert!(updates[0].contains("COALESCE(next_catalog_id, CASE snapshot_id WHEN 0 THEN 1"));
        assert!(updates[0].contains("COALESCE(next_file_id, CASE snapshot_id WHEN 0 THEN 2"));
        assert!(updates[1].contains("WHEN 500 THEN 501"));
        assert!(updates[1].contains("WHERE snapshot_id IN (500)"));
    }

    /// Each case names a commit whose catalog official leaves this way, read
    /// with its CLI; the two without a recorded schema version follow
    /// `WriteNewInlinedData` alone.
    #[test]
    fn inlined_insert_table_follows_official() {
        let state = |latest: Option<(&str, i64)>,
                     creation: Option<i64>,
                     last_change: Option<i64>,
                     schema_changes: bool,
                     commit_schema_version: i64,
                     previous_schema_version: i64| InlinedInsertState {
            latest: latest.map(|(name, version)| (name.to_string(), version)),
            creation,
            last_change,
            schema_changes,
            commit_schema_version,
            previous_schema_version,
        };
        let new = |schema_version, snapshot_schema_version| InlinedInsertTable::New {
            schema_version,
            snapshot_schema_version,
        };
        let latest = |name: &str| InlinedInsertTable::Latest(name.to_string());

        // An unchanged table with its eager table.
        assert_eq!(
            inlined_insert_table(&state(Some(("t_1_1", 1)), Some(1), Some(1), false, 1, 1)),
            latest("t_1_1")
        );
        // No recorded schema version: the latest table is current.
        assert_eq!(
            inlined_insert_table(&state(Some(("t_1_1", 1)), None, None, false, 4, 4)),
            latest("t_1_1")
        );
        // A column added at limit 0 (version 2), then an insert: `_1_2`, and
        // the snapshot takes version 3.
        assert_eq!(
            inlined_insert_table(&state(Some(("t_1_1", 1)), Some(1), Some(2), false, 2, 2)),
            new(2, 3)
        );
        // The next insert finds that table.
        assert_eq!(
            inlined_insert_table(&state(Some(("t_1_2", 2)), Some(1), Some(2), false, 3, 3)),
            latest("t_1_2")
        );
        // Created and altered at limit 0, no inlined table.
        assert_eq!(
            inlined_insert_table(&state(None, Some(1), Some(2), false, 3, 3)),
            new(2, 4)
        );
        // Created at limit 0 and unchanged: a version of its own.
        assert_eq!(
            inlined_insert_table(&state(None, Some(3), Some(3), false, 4, 4)),
            new(5, 5)
        );
        // A second changed table in a commit that took a version for the
        // first: no further version.
        assert_eq!(
            inlined_insert_table(&state(None, Some(3), Some(4), false, 7, 6)),
            new(4, 7)
        );
        // A second unchanged table in such a commit: another version.
        assert_eq!(
            inlined_insert_table(&state(None, Some(6), Some(6), false, 8, 7)),
            new(9, 9)
        );
        // An unchanged table in a commit that records a schema version for
        // another table: its creation version, and no further version.
        assert_eq!(
            inlined_insert_table(&state(None, Some(3), Some(3), true, 5, 4)),
            new(3, 5)
        );
        // The commit itself changed the table's columns.
        assert_eq!(
            inlined_insert_table(&state(Some(("t_1_1", 1)), Some(1), Some(5), true, 5, 4)),
            new(5, 5)
        );
        // No recorded schema version and no inlined table.
        assert_eq!(
            inlined_insert_table(&state(None, None, None, true, 5, 4)),
            new(6, 6)
        );
    }

    fn proposed_def(name: &str, parent_index: Option<usize>) -> CatalogColumnDef {
        CatalogColumnDef {
            name: name.to_string(),
            ducklake_type: "int32".to_string(),
            logical_type: "int32".to_string(),
            is_nullable: true,
            parent_index,
            initial_default: None,
            default_value: None,
            default_value_type: None,
            default_value_dialect: None,
        }
    }

    /// The rows DuckDB 2.0.1 inserts for fields added to a table of two rows:
    /// `ADD COLUMN s STRUCT(x INT, y VARCHAR)`, `ADD COLUMN l INT[]` and
    /// `ADD COLUMN d DOUBLE DEFAULT 1.5`.
    #[test]
    fn added_field_stats_match_official() {
        let column =
            |name: &str, ty: &str, parent: Option<usize>, default: Option<&str>| CatalogColumnDef {
                ducklake_type: ty.to_string(),
                initial_default: default.map(str::to_string),
                ..proposed_def(name, parent)
            };
        let columns = [
            column("a", "int32", None, None),
            column("s", "struct", None, None),
            column("x", "int32", Some(1), None),
            column("y", "varchar", Some(1), None),
            column("l", "list", None, None),
            column("element", "int32", Some(4), None),
            column("d", "float64", None, Some("1.5")),
        ];
        let ids = [1, 2, 3, 4, 5, 6, 7];
        let rows = added_field_stats(&columns, &ids, &[2, 3, 4, 5, 6, 7].into(), 2);
        let row = |id: i64| rows.iter().find(|row| row.column_id == id);
        // Containers get no row; their leaves read NULL in the older rows.
        assert!(row(2).is_none() && row(5).is_none());
        for id in [3, 4, 6] {
            let leaf = row(id).unwrap();
            assert_eq!(leaf.contains_null, Some(true));
            assert_eq!((&leaf.min_value, &leaf.max_value), (&None, &None));
        }
        let defaulted = row(7).unwrap();
        assert_eq!(defaulted.contains_null, Some(false));
        assert_eq!(defaulted.contains_nan, None);
        assert_eq!(defaulted.min_value.as_deref(), Some("1.5"));
        assert_eq!(defaulted.max_value.as_deref(), Some("1.5"));
        // A column that was there before gets none.
        assert!(row(1).is_none());
        // An empty table holds no value of the default.
        let rows = added_field_stats(&columns, &ids, &[7].into(), 0);
        assert_eq!(rows[0].min_value, None);
        assert_eq!(rows[0].contains_null, Some(false));
    }

    /// Official's `ApplyDroppedFileStats` arithmetic.
    #[test]
    fn dropped_files_lower_table_stats() {
        let after = table_stats_after_dropped_files(Some(3), 625, 2, 300).unwrap();
        assert_eq!(after.record_count, Some(1));
        assert_eq!(after.file_size_bytes, Some(325));
        assert!(after.live_rows_remain);
        // No row left: the size is zero whatever was stored.
        let after = table_stats_after_dropped_files(Some(2), 10, 2, 300).unwrap();
        assert_eq!(
            (after.record_count, after.file_size_bytes),
            (Some(0), Some(0))
        );
        assert!(!after.live_rows_remain);
        // A stale stored size is read back from the live files.
        let after = table_stats_after_dropped_files(Some(5), 10, 2, 300).unwrap();
        assert_eq!(after.file_size_bytes, None);
        // An unknown count stays unknown, and may hold rows.
        let after = table_stats_after_dropped_files(None, 500, 2, 300).unwrap();
        assert_eq!(after.record_count, None);
        assert!(after.live_rows_remain);
        assert!(table_stats_after_dropped_files(Some(1), 500, 2, 300).is_err());
    }

    fn live_column(
        column_id: i64,
        name: &str,
        parent_column: Option<i64>,
    ) -> ExistingCatalogColumn {
        ExistingCatalogColumn {
            column_id,
            name: name.to_string(),
            ducklake_type: "int32".to_string(),
            parent_column,
        }
    }

    /// A new column, top-level or nested, takes its column id as its order,
    /// as official numbers every column; live columns keep theirs, also when
    /// an earlier writer numbered them otherwise.
    #[test]
    fn new_columns_take_their_id_as_order() {
        // `a`, `s STRUCT(x)` as official numbered them; `c` (4) was dropped.
        let existing =
            [live_column(1, "a", None), live_column(2, "s", None), live_column(3, "x", Some(2))];
        let proposed = [
            proposed_def("a", None),
            proposed_def("s", None),
            proposed_def("x", Some(1)),
            proposed_def("y", Some(1)),
            proposed_def("d", None),
        ];
        assert_eq!(
            proposed_column_orders(&existing, &[1, 2, 3], &proposed, &[1, 2, 3, 5, 6]),
            vec![1, 2, 3, 5, 6]
        );
        // Orders numbered from 0 by an earlier writer stay as they are.
        assert_eq!(
            proposed_column_orders(&existing, &[0, 1, 2], &proposed, &[1, 2, 3, 5, 6]),
            vec![0, 1, 2, 5, 6]
        );
        // A table's first columns.
        assert_eq!(
            proposed_column_orders(&[], &[], &proposed[..3], &[1, 2, 3]),
            vec![1, 2, 3]
        );
    }

    /// A live column moved among its siblings changes the table; one kept in
    /// place beside a dropped or added sibling does not.
    #[test]
    fn keeps_sibling_order_compares_live_siblings_only() {
        let existing = [
            live_column(1, "a", None),
            live_column(2, "s", None),
            live_column(3, "x", Some(2)),
            live_column(4, "z", None),
        ];
        let kept = [
            proposed_def("a", None),
            proposed_def("s", None),
            proposed_def("x", Some(1)),
            proposed_def("c", Some(1)),
            proposed_def("z", None),
        ];
        assert!(keeps_sibling_order(&existing, &kept, &[1, 2, 3, 5, 4]));
        let dropped = [proposed_def("a", None), proposed_def("z", None)];
        assert!(keeps_sibling_order(&existing, &dropped, &[1, 4]));
        let moved = [
            proposed_def("z", None),
            proposed_def("a", None),
            proposed_def("s", None),
            proposed_def("x", Some(2)),
        ];
        assert!(!keeps_sibling_order(&existing, &moved, &[4, 1, 2, 3]));
    }

    /// Siblings must keep the proposed order: a live column moved among them,
    /// or a new one before a live sibling numbered higher, renumbers every
    /// column by depth-first position; siblings under different parents are
    /// ordered apart.
    #[test]
    fn sibling_order_decides_between_ids_and_positions() {
        let existing = [live_column(1, "a", None), live_column(5, "b", None)];
        let orders = [1, 5];
        // A new column between two live ones with ids around its own.
        let between = [proposed_def("a", None), proposed_def("n", None), proposed_def("b", None)];
        assert_eq!(
            proposed_column_orders(&existing, &orders, &between, &[1, 3, 5]),
            vec![1, 3, 5]
        );
        // A new column numbered after a live one it precedes.
        assert_eq!(
            proposed_column_orders(&existing, &orders, &between, &[1, 9, 5]),
            vec![0, 1, 2]
        );
        // Two live columns swapped.
        let swapped = [proposed_def("b", None), proposed_def("a", None)];
        assert_eq!(
            proposed_column_orders(&existing, &orders, &swapped, &[5, 1]),
            vec![0, 1]
        );
        // A struct field added after a later top-level column is numbered
        // after it, and in order among its own siblings.
        let live = [
            live_column(1, "a", None),
            live_column(2, "s", None),
            live_column(3, "x", Some(2)),
            live_column(4, "z", None),
        ];
        let nested = [
            proposed_def("a", None),
            proposed_def("s", None),
            proposed_def("x", Some(1)),
            proposed_def("c", Some(1)),
            proposed_def("z", None),
        ];
        assert_eq!(
            proposed_column_orders(&live, &[1, 2, 3, 4], &nested, &[1, 2, 3, 5, 4]),
            vec![1, 2, 3, 5, 4]
        );
    }

    /// A restore's conflict check counts a token with the table's id of
    /// any kind, a kind it does not know included, but one naming a schema,
    /// view or macro by an id that happens to equal it.
    #[test]
    fn only_tokens_naming_a_table_name_it() {
        let changes = |list: &[&str]| -> Vec<Option<String>> {
            list.iter().map(|c| Some((*c).to_string())).collect()
        };
        for kind in [
            "inserted_into_table",
            "deleted_from_table",
            "inlined_insert",
            "inlined_delete",
            "flushed_inlined",
            "inline_flush",
            "merge_adjacent",
            "rewrite_delete",
            "compacted_table",
            "altered_table",
            "dropped_table",
            "Inserted_Into_Table",
            "a_kind_added_later",
        ] {
            assert!(
                changes_name_table(&changes(&[&format!("{kind}:7")]), 7),
                "{kind}"
            );
        }
        assert!(changes_name_table(
            &changes(&["created_schema:\"s\",altered_table:7"]),
            7
        ));
        for other in [
            "dropped_schema:7",
            "dropped_view:7",
            "altered_view:7",
            "Altered_View:7",
            "dropped_scalar_macro:7",
            "dropped_table_macro:7",
            "created_table:\"main\".\"t\"",
            "inserted_into_table:8",
        ] {
            assert!(!changes_name_table(&changes(&[other]), 7), "{other}");
        }
        assert!(!changes_name_table(&[None], 7));
    }

    /// Official's table-level conflict check: inserts before deletions, each
    /// against the other changes in official's order, across every snapshot
    /// since the base, worded as official words it.
    #[test]
    fn table_conflicts_follow_official_order_and_wording() {
        let changes = |list: &[&str]| -> Vec<Option<String>> {
            list.iter().map(|c| Some((*c).to_string())).collect()
        };
        let message = |ours: TableChanges, list: &[&str]| {
            commit_conflict(7, ours, None, &changes(list)).map(|e| e.to_string())
        };
        let update = TableChanges {
            inserted_into: true,
            deleted_from: true,
            ..TableChanges::default()
        };
        assert!(message(update, &["dropped_table:7"]).unwrap().contains(
            "Transaction conflict - attempting to insert into table with index \"7\" - but \
                 another transaction has dropped it"
        ));
        let inlined_update = TableChanges {
            inserted_inlined: true,
            deleted_inlined: true,
            ..TableChanges::default()
        };
        assert!(
            message(inlined_update, &["inlined_delete:7"])
                .unwrap()
                .contains(
                    "attempting to insert into table with index \"7\" - but another \
                           transaction has deleted inlined data from it"
                )
        );
        // The rule's order decides, not the order the changes were made in,
        // and every snapshot since the base counts.
        let delete = TableChanges {
            deleted_from: true,
            ..TableChanges::default()
        };
        assert!(
            message(delete, &["inserted_into_table:7", "altered_table:7"])
                .unwrap()
                .contains(
                    "attempting to delete from table with index \"7\" - but another \
                           transaction has altered it"
                )
        );
        // Changes to other tables, and another transaction's deletions of
        // Parquet rows or compaction (both checked per file), do not conflict
        // at table level.
        assert_eq!(
            message(
                delete,
                &[
                    "inserted_into_table:8",
                    "deleted_from_table:7",
                    "merge_adjacent:7",
                    "rewrite_delete:7"
                ]
            ),
            None
        );
        // Inlined deletions of Parquet rows conflict per file too, so another
        // inlined delete of the table is no table-level conflict; a flush or
        // an insert is.
        let inlined_file_delete = TableChanges {
            deleted_inlined_file_rows: true,
            ..TableChanges::default()
        };
        assert_eq!(message(inlined_file_delete, &["inlined_delete:7"]), None);
        assert!(
            message(inlined_file_delete, &["inlined_delete:7,inline_flush:7"])
                .unwrap()
                .contains(
                    "delete from table with index \"7\" - but another transaction has \
                           flushed the inlined data"
                )
        );
        assert!(
            message(inlined_file_delete, &["inlined_insert:7"])
                .unwrap()
                .contains("has inserted into it")
        );
        // A compaction conflicts at table level only with a drop.
        assert!(
            message(TableChanges::compaction(), &["dropped_table:7"])
                .unwrap()
                .contains(
                    "attempting to compact table with index \"7\" - but another transaction \
                     has dropped it"
                )
        );
        assert_eq!(
            message(
                TableChanges::compaction(),
                &["inserted_into_table:7,altered_table:7,inline_flush:7"]
            ),
            None
        );
        let inlined_delete = TableChanges {
            deleted_inlined: true,
            ..TableChanges::default()
        };
        assert!(
            message(inlined_delete, &["inline_flush:7"])
                .unwrap()
                .contains("has flushed the inlined data")
        );
        assert!(
            message(inlined_delete, &["inlined_delete:7"])
                .unwrap()
                .contains(
                    "delete from table with index \"7\" - but another transaction has \
                           deleted from it"
                )
        );
        // A flush of inlined rows conflicts with a drop, an inlined delete or
        // another flush, not with an insert, an alter or a delete file.
        let rows_flush = InlinedFlushTable {
            table_id: 7,
            inlined_tables: vec!["ducklake_inlined_data_7_1".to_string()],
            ..InlinedFlushTable::default()
        };
        let flush = TableChanges::of_flush(&rows_flush);
        assert!(
            message(flush, &["inlined_delete:7"])
                .unwrap()
                .contains("attempting to flush inline data with index \"7\" - but another transaction has deleted from it")
        );
        assert!(
            message(flush, &["inline_flush:7"])
                .unwrap()
                .contains("has flushed it")
        );
        assert_eq!(
            message(
                flush,
                &["inserted_into_table:7,deleted_from_table:7,inlined_insert:7,altered_table:7"]
            ),
            None
        );
        // A flush moving inlined deletions of Parquet rows into delete files
        // deletes from the table (official's `AddDeletes`): an insert or an
        // alter conflicts, checked before the flush's own rules.
        let file_delete = InlinedFlushFileDelete {
            data_file_id: 3,
            data_file_end: None,
            expected_prev_delete_file: None,
            delete: InlinedFlushDeleteFile {
                delete: DeleteFileInfo::new("d.parquet", 1, 1),
                begin_snapshot: 2,
                partial_max: None,
                end_snapshot: None,
            },
        };
        let deletes_only = InlinedFlushTable {
            table_id: 7,
            file_deletes: vec![file_delete.clone()],
            ..InlinedFlushTable::default()
        };
        let both = InlinedFlushTable {
            file_deletes: vec![file_delete],
            ..rows_flush.clone()
        };
        for (changes, described) in [
            ("inserted_into_table:7", "inserted into it"),
            ("inlined_insert:7", "inserted into it"),
            ("altered_table:7", "altered it"),
            ("inline_flush:7,altered_table:7", "altered it"),
        ] {
            for table in [&deletes_only, &both] {
                let error = message(TableChanges::of_flush(table), &[changes]).unwrap();
                assert!(
                    error.contains(&format!(
                        "attempting to delete from table with index \"7\" - but another \
                         transaction has {described}"
                    )),
                    "{changes}: {error}"
                );
            }
        }
        // Moving only deletions is no flush: another flush does not conflict.
        assert_eq!(
            message(TableChanges::of_flush(&deletes_only), &["inline_flush:7"]),
            None
        );
        // Across tables, every table's deletions are checked before any flush.
        let rows_8 = InlinedFlushTable {
            table_id: 8,
            ..rows_flush.clone()
        };
        let error = inlined_flush_table_conflict(
            &[rows_8.clone(), deletes_only.clone()],
            &changes(&["inline_flush:8,inserted_into_table:7"]),
            &OtherFileChanges::default(),
        )
        .unwrap()
        .to_string();
        assert!(
            error.contains("attempting to delete from table with index \"7\""),
            "{error}"
        );
        // The data file a flush writes a delete file for is checked before
        // any table's flush: another transaction's delete file for it
        // conflicts, an inlined deletion of it recorded since does not.
        let untouched = OtherFileChanges {
            existing: HashSet::from([3]),
            ..OtherFileChanges::default()
        };
        let flush_files = |other: &OtherFileChanges, list: &[&str]| {
            inlined_flush_table_conflict(
                &[rows_8.clone(), deletes_only.clone()],
                &changes(list),
                other,
            )
            .map(|e| e.to_string())
        };
        let error = flush_files(
            &OtherFileChanges {
                deleted_from: HashSet::from([3]),
                ..untouched.clone()
            },
            &["inline_flush:8,deleted_from_table:7"],
        )
        .unwrap();
        assert!(
            error.contains(
                "attempting to delete from file with index \"3\" - but another transaction has \
                 deleted from it"
            ),
            "{error}"
        );
        assert_eq!(
            flush_files(
                &OtherFileChanges {
                    inlined_deleted: HashSet::from([3]),
                    ..untouched
                },
                &["inlined_delete:7"],
            ),
            None
        );
    }

    /// Official's per-file check (`CheckFileConflicts`): deletes of one data
    /// file conflict whether written to a delete file or inlined, a compaction
    /// conflicts with a delete of a file it rewrites and a delete with a
    /// compaction of its file, and other files of the table do not conflict.
    #[test]
    fn file_conflicts_follow_official_rules_and_wording() {
        let kinds = |list: &[&str]| -> HashSet<String> {
            list.iter().map(|kind| (*kind).to_string()).collect()
        };
        let change = |data_file_id, kind, read| FileChange {
            data_file_id,
            kind,
            read_delete_file: read,
        };
        let existing = |ids: &[i64]| OtherFileChanges {
            existing: ids.iter().copied().collect(),
            base_next_file_id: Some(100),
            ..OtherFileChanges::default()
        };
        let message = |ours: &FileChanges, other: &OtherFileChanges, list: &[&str]| {
            file_conflict(7, ours, other, &kinds(list)).map(|e| e.to_string())
        };
        let conflict = |action: &str, file: i64, described: &str| {
            Some(
                DuckLakeError::Conflict(format!(
                    "Transaction conflict - attempting to {action} with index \"{file}\" - but \
                     another transaction has {described}"
                ))
                .to_string(),
            )
        };
        let delete = FileChanges::from(vec![
            change(9, FileChangeKind::Delete, Some(None)),
            change(4, FileChangeKind::Delete, Some(None)),
        ]);
        // Another transaction's delete file or drop of the same file.
        let deleted = OtherFileChanges {
            deleted_from: HashSet::from([9]),
            ..existing(&[4, 9])
        };
        assert_eq!(
            message(&delete, &deleted, &["deleted_from_table"]),
            conflict("delete from file", 9, "deleted from it")
        );
        // Its inlined deletion of the same file.
        let inlined = OtherFileChanges {
            inlined_deleted: HashSet::from([4, 9]),
            ..existing(&[4, 9])
        };
        assert_eq!(
            message(&delete, &inlined, &["inlined_delete"]),
            conflict("delete from file", 4, "deleted from it")
        );
        // Deletions of other files of the table.
        let elsewhere = OtherFileChanges {
            deleted_from: HashSet::from([5]),
            inlined_deleted: HashSet::from([6]),
            ..existing(&[4, 9])
        };
        assert_eq!(
            message(
                &delete,
                &elsewhere,
                &["deleted_from_table", "inlined_delete"]
            ),
            None
        );
        // A rewrite ended the file; a merge removed its row.
        assert_eq!(
            message(&delete, &deleted, &["rewrite_delete"]),
            conflict("delete from file", 9, "compacted it")
        );
        assert_eq!(
            message(&delete, &existing(&[9]), &["merge_adjacent"]),
            conflict("delete from file", 4, "compacted it")
        );
        // A delete file the statement did not read, begun at or before the
        // base snapshot: a flush or a rewrite dates it to its first deletion.
        let replaced = OtherFileChanges {
            live_delete_files: HashMap::from([(4, 77)]),
            ..existing(&[4, 9])
        };
        assert_eq!(
            message(&delete, &replaced, &["deleted_from_table"]),
            conflict("delete from file", 4, "deleted from it")
        );
        let read = FileChanges::of_delete(4, Some(77));
        assert_eq!(message(&read, &replaced, &["deleted_from_table"]), None);
        // A truncate reads no delete file, so it cannot name such a file; the
        // change to its table conflicts instead, as a merge of it does.
        let truncate = FileChanges::truncated([4]);
        assert_eq!(message(&truncate, &replaced, &["deleted_from_table"]), None);
        let delete_from = TableChanges {
            deleted_from: true,
            ..TableChanges::default()
        };
        for (change, described) in
            [("deleted_from_table:7", "deleted from it"), ("merge_adjacent:7", "compacted it")]
        {
            let error = commit_conflict(
                7,
                delete_from,
                Some((&truncate, &replaced)),
                &[Some(change.to_string())],
            )
            .unwrap()
            .to_string();
            assert!(
                error.contains(&format!(
                    "attempting to delete from table with index \"7\" - but another \
                     transaction has {described}"
                )),
                "{error}"
            );
        }
        // A compaction against a delete, an inlined delete and a compaction.
        let compact = FileChanges::from(vec![change(9, FileChangeKind::Compact, Some(None))]);
        assert_eq!(
            message(&compact, &deleted, &["deleted_from_table"]),
            conflict("compact file", 9, "deleted from it")
        );
        assert_eq!(
            message(&compact, &inlined, &["inlined_delete"]),
            conflict("compact file", 9, "deleted from it")
        );
        assert_eq!(
            message(&compact, &existing(&[]), &["merge_adjacent"]),
            conflict("compact file", 9, "compacted it")
        );
        assert_eq!(message(&compact, &elsewhere, &["deleted_from_table"]), None);
        // The delete file a flush writes: another delete file conflicts, an
        // inlined deletion recorded since does not.
        let flush = FileChanges::from(vec![change(9, FileChangeKind::FlushedDelete, Some(None))]);
        assert_eq!(
            message(&flush, &deleted, &["deleted_from_table"]),
            conflict("delete from file", 9, "deleted from it")
        );
        assert_eq!(message(&flush, &inlined, &["inlined_delete"]), None);
        // A file the catalog did not hold at the base snapshot: a merge or a
        // flush wrote it since.
        let later = FileChanges::of_delete(100, None);
        assert_eq!(
            message(&later, &existing(&[100]), &["merge_adjacent"]),
            conflict("delete from file", 100, "compacted it")
        );
        assert_eq!(
            message(&later, &existing(&[100]), &["inline_flush"]),
            conflict("delete from table", 7, "flushed the inlined data")
        );
        assert_eq!(
            message(&later, &existing(&[100]), &["deleted_from_table"]),
            None
        );
        // A delete file the statement did not read conflicts whatever the
        // ledger records, after every table rule.
        let delete_from = TableChanges {
            deleted_from: true,
            ..TableChanges::default()
        };
        assert_eq!(
            commit_conflict(7, delete_from, Some((&delete, &replaced)), &[]).map(|e| e.to_string()),
            conflict("delete from file", 4, "deleted from it")
        );
        assert!(
            commit_conflict(
                7,
                delete_from,
                Some((&delete, &replaced)),
                &[Some("inserted_into_table:7".to_string())]
            )
            .unwrap()
            .to_string()
            .contains("delete from table with index \"7\"")
        );
        // A catalog that does not record the base snapshot's file ids
        // cannot tell such a file apart.
        let unrecorded = OtherFileChanges {
            base_next_file_id: None,
            ..existing(&[100])
        };
        assert_eq!(message(&later, &unrecorded, &["merge_adjacent"]), None);
        // Delete files and ended files are compared only when another
        // transaction deleted from or compacted the table; inlined deletions
        // are compared whatever the ledger records.
        assert_eq!(message(&delete, &deleted, &["inserted_into_table"]), None);
        assert_eq!(
            message(&delete, &inlined, &[]),
            conflict("delete from file", 4, "deleted from it")
        );
    }

    #[test]
    fn directory_path_appends_one_trailing_slash() {
        assert_eq!(directory_path("main"), "main/");
        assert_eq!(directory_path("main/"), "main/");
        assert_eq!(directory_path("s3://bucket/data"), "s3://bucket/data/");
    }

    #[test]
    fn assign_draws_the_next_range_and_advances() {
        let file = DataFileInfo::new("a.parquet", 100, 4);
        let allocation = allocate_row_id_start(7, &file);
        assert_eq!(allocation.stored, Some(7));
        assert_eq!(allocation.advance, 4);
    }

    #[test]
    fn embedded_records_null_and_mints_nothing() {
        let file = DataFileInfo::new("a.parquet", 100, 4).with_embedded_row_ids();
        let allocation = allocate_row_id_start(7, &file);
        assert_eq!(allocation.stored, None);
        assert_eq!(allocation.advance, 0);
    }

    #[test]
    fn source_row_id_start_maps_null_to_embedded() {
        let embedded = DataFileInfo::new("a.parquet", 100, 4).with_source_row_id_start(None);
        assert_eq!(embedded.row_id_start, RowIdStart::Embedded);
        let carried = DataFileInfo::new("a.parquet", 100, 4).with_source_row_id_start(Some(40));
        assert_eq!(carried.row_id_start, RowIdStart::Preserved(40));
    }

    #[test]
    fn compaction_output_stores_only_a_carried_range() {
        let file = DataFileInfo::new("a.parquet", 100, 4);
        assert_eq!(carried_row_id_start(&file), None);
        assert_eq!(
            carried_row_id_start(&file.clone().with_embedded_row_ids()),
            None
        );
        let carried = file.with_source_row_id_start(Some(40));
        assert_eq!(carried_row_id_start(&carried), Some(40));
    }

    #[test]
    fn preserved_stores_the_source_range_and_clears_it() {
        let file = DataFileInfo::new("a.parquet", 100, 4).with_source_row_id_start(Some(40));
        let allocation = allocate_row_id_start(7, &file);
        assert_eq!(allocation.stored, Some(40));
        assert_eq!(allocation.advance, 37, "7 + 37 == 44 == 40 + 4");
    }

    #[test]
    fn preserved_below_the_allocator_does_not_rewind_it() {
        let file = DataFileInfo::new("a.parquet", 100, 4).with_source_row_id_start(Some(2));
        let allocation = allocate_row_id_start(100, &file);
        assert_eq!(allocation.stored, Some(2));
        assert_eq!(allocation.advance, 0);
    }

    /// Pins the precondition on `with_source_row_id_start`: a carried range is
    /// not checked against ids the destination already issued.
    #[test]
    fn preserved_range_is_not_checked_against_ids_the_destination_issued() {
        let file = DataFileInfo::new("f.parquet", 1024, 5).with_source_row_id_start(Some(1));
        let allocation = allocate_row_id_start(3, &file);
        assert_eq!(allocation.stored, Some(1), "claims [1, 6)");
        assert_eq!(allocation.advance, 3, "allocator moves 3 -> 6");
    }

    #[test]
    fn floor_raises_the_allocator_before_the_range_is_drawn() {
        let file = DataFileInfo::new("a.parquet", 100, 4).with_row_id_floor(500);
        let allocation = allocate_row_id_start(7, &file);
        assert_eq!(allocation.stored, Some(500));
        assert_eq!(allocation.advance, 497, "7 + 497 == 504 == 500 + 4");
    }

    #[test]
    fn floor_applies_without_drawing_a_range() {
        let file = DataFileInfo::new("a.parquet", 100, 4)
            .with_source_row_id_start(None)
            .with_row_id_floor(500);
        let allocation = allocate_row_id_start(7, &file);
        assert_eq!(allocation.stored, None);
        assert_eq!(allocation.advance, 493, "7 + 493 == 500");
    }

    #[test]
    fn stale_floor_is_a_no_op() {
        let file = DataFileInfo::new("a.parquet", 100, 4).with_row_id_floor(5);
        let allocation = allocate_row_id_start(100, &file);
        assert_eq!(allocation.stored, Some(100));
        assert_eq!(allocation.advance, 4);
    }

    #[test]
    fn inlined_index_columns_normalize_and_reject_ambiguous_values() {
        assert_eq!(
            encode_inlined_index_columns(&[" identifier ".to_string(), "timestamp".to_string()])
                .unwrap(),
            "identifier,timestamp"
        );
        assert_eq!(
            parse_inlined_index_columns("identifier, timestamp").unwrap(),
            vec!["identifier".to_string(), "timestamp".to_string()]
        );
        assert!(
            encode_inlined_index_columns(&["identifier".to_string(), "identifier".to_string()])
                .is_err()
        );
        assert!(encode_inlined_index_columns(&["bad,name".to_string()]).is_err());
    }

    #[test]
    fn inlined_index_columns_must_name_live_top_level_columns() {
        let available = std::collections::HashSet::from(["identifier".to_string()]);
        validate_inlined_index_columns(&["identifier".to_string()], &available).unwrap();
        assert!(validate_inlined_index_columns(&["nested.value".to_string()], &available).is_err());
    }

    #[test]
    fn stale_inlined_index_columns_are_skipped_not_fatal() {
        let available = std::collections::HashSet::from(["identifier".to_string()]);
        assert_eq!(
            live_inlined_index_columns(
                vec!["identifier".to_string(), "removed_column".to_string()],
                &available,
            ),
            vec!["identifier".to_string()]
        );
    }

    fn promoted(values: Vec<(i32, Option<String>)>) -> DataFileInfo {
        DataFileInfo::new("f.parquet", 1024, 10).with_partition(7, values)
    }

    /// Key column types for a spec whose keys are all string-typed — the permissive
    /// case, so these tests exercise arity/index/transform rules in isolation.
    fn utf8_types(n: usize) -> Vec<Option<DataType>> {
        vec![Some(DataType::Utf8); n]
    }

    #[test]
    fn scalar_inlining_support_matches_round_trip_contract() {
        for data_type in [
            DataType::Int8,
            DataType::Float64,
            DataType::Decimal128(38, 16),
            DataType::Date32,
            DataType::Time64(arrow::datatypes::TimeUnit::Microsecond),
            DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, Some("UTC".into())),
            DataType::Interval(arrow::datatypes::IntervalUnit::MonthDayNano),
            DataType::LargeUtf8,
            DataType::LargeBinary,
            DataType::FixedSizeBinary(16),
        ] {
            assert!(
                crate::nested_inline::scalar_type_supports_inlining(&data_type),
                "{data_type}"
            );
        }
        assert!(!crate::nested_inline::scalar_type_supports_inlining(
            &DataType::Time64(arrow::datatypes::TimeUnit::Nanosecond,),
        ));
        assert!(!crate::nested_inline::scalar_type_supports_inlining(
            &DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
        ));
    }

    #[test]
    fn promoted_values_must_match_the_live_key_count() {
        let transforms = vec!["identity".to_string(), "year".to_string()];
        // One value for a two-key spec: the second key would silently have none.
        let err = validate_promoted_partition_values(
            1,
            &transforms,
            &utf8_types(transforms.len()),
            &promoted(vec![(0, Some("us".into()))]),
        )
        .unwrap_err();
        assert!(matches!(err, DuckLakeError::InvalidConfig(_)), "got {err}");
        // Correct count passes.
        assert!(
            validate_promoted_partition_values(
                1,
                &transforms,
                &utf8_types(transforms.len()),
                &promoted(vec![(0, Some("us".into())), (1, Some("2024".into()))]),
            )
            .is_ok()
        );
    }

    #[test]
    fn promoted_values_reject_duplicate_or_out_of_range_key_index() {
        let transforms = vec!["identity".to_string(), "year".to_string()];
        // Same key twice: one spec key ends up unassigned.
        assert!(
            validate_promoted_partition_values(
                1,
                &transforms,
                &utf8_types(transforms.len()),
                &promoted(vec![(0, Some("us".into())), (0, Some("eu".into()))]),
            )
            .is_err()
        );
        // Index past the end of the spec.
        assert!(
            validate_promoted_partition_values(
                1,
                &transforms,
                &utf8_types(transforms.len()),
                &promoted(vec![(0, Some("us".into())), (5, Some("2024".into()))]),
            )
            .is_err()
        );
    }

    #[test]
    fn promoted_bucket_values_must_be_in_range() {
        let transforms = vec!["bucket(8)".to_string()];
        assert!(
            validate_promoted_partition_values(
                1,
                &transforms,
                &utf8_types(transforms.len()),
                &promoted(vec![(0, Some("3".into()))])
            )
            .is_ok()
        );
        for bad in ["8", "-1", "abc"] {
            assert!(
                validate_promoted_partition_values(
                    1,
                    &transforms,
                    &utf8_types(transforms.len()),
                    &promoted(vec![(0, Some(bad.to_string()))]),
                )
                .is_err(),
                "bucket value {bad} must be rejected"
            );
        }
        // NULL IS valid for a bucket key: a NULL input yields a NULL partition
        // value, which official accepts too (IsValidTransformedHivePartitionValue
        // returns early on a NULL hive value, before its range check).
        assert!(
            validate_promoted_partition_values(
                1,
                &transforms,
                &utf8_types(transforms.len()),
                &promoted(vec![(0, None)])
            )
            .is_ok()
        );
    }

    #[test]
    fn promoted_identity_value_must_cast_to_the_key_column_type() {
        let transforms = vec!["identity".to_string()];
        let int_key = vec![Some(DataType::Int32)];
        // A value that cannot be an Int32 partition key is impossible for the file to
        // hold, and would be persisted then used as an EXACT pruning bound.
        let err = validate_promoted_partition_values(
            1,
            &transforms,
            &int_key,
            &promoted(vec![(0, Some("abc".into()))]),
        )
        .unwrap_err();
        assert!(matches!(err, DuckLakeError::InvalidConfig(_)), "got {err}");
        // A well-formed integer passes, as does NULL.
        for value in [Some("42".to_string()), None] {
            assert!(
                validate_promoted_partition_values(
                    1,
                    &transforms,
                    &int_key,
                    &promoted(vec![(0, value.clone())]),
                )
                .is_ok(),
                "value {value:?} must be accepted for an Int32 identity key"
            );
        }
    }

    #[test]
    fn promoted_temporal_value_must_parse_as_an_integer_and_no_more() {
        // Official types a temporal partition key as BIGINT and only casts
        // (GetPartitionKeyType / MapPartitionColumns) — it does NOT range-check the
        // calendar component. So a non-integer is rejected, but an out-of-range
        // month like 13 must be ACCEPTED, or we would refuse a value official takes.
        let transforms = vec!["month".to_string()];
        let date_key = vec![Some(DataType::Date32)];
        assert!(
            validate_promoted_partition_values(
                1,
                &transforms,
                &date_key,
                &promoted(vec![(0, Some("2024-06".into()))]),
            )
            .is_err(),
            "a non-integer month value must be rejected"
        );
        for accepted in ["6", "13", "0"] {
            assert!(
                validate_promoted_partition_values(
                    1,
                    &transforms,
                    &date_key,
                    &promoted(vec![(0, Some(accepted.to_string()))]),
                )
                .is_ok(),
                "month value {accepted} must be accepted (official does not range-check)"
            );
        }
    }

    #[test]
    fn promoted_null_value_is_legal_for_identity() {
        // A NULL partition value is a legitimate partition (DuckDB's
        // __HIVE_DEFAULT_PARTITION__), so it must pass for a non-bucket key.
        let transforms = vec!["identity".to_string()];
        assert!(
            validate_promoted_partition_values(
                1,
                &transforms,
                &utf8_types(transforms.len()),
                &promoted(vec![(0, None)])
            )
            .is_ok()
        );
    }

    #[test]
    fn fence_exempts_empty_file_but_rejects_rows_without_partition() {
        // A 0-row Replace truncate marker carries no partitioned data.
        let empty = DataFileInfo::new("empty.parquet", 0, 0);
        assert!(enforce_partition_fence(1, Some(7), &empty).is_ok());
        // A row-bearing file with no partition cannot live in a partitioned table.
        let rows = DataFileInfo::new("f.parquet", 1024, 10);
        assert!(matches!(
            enforce_partition_fence(1, Some(7), &rows),
            Err(DuckLakeError::Conflict(_))
        ));
        // ...but is fine when the table has no live spec.
        assert!(enforce_partition_fence(1, None, &rows).is_ok());
        // A file stamped with a retired generation is rejected.
        assert!(matches!(
            enforce_partition_fence(1, Some(9), &promoted(vec![(0, Some("us".into()))])),
            Err(DuckLakeError::Conflict(_))
        ));
    }

    #[test]
    fn test_column_def_new() {
        let col = ColumnDef::new("test_col", "int32", true).unwrap();
        assert_eq!(col.name, "test_col");
        assert_eq!(col.ducklake_type, "int32");
        assert!(col.is_nullable);
    }

    #[test]
    fn test_column_def_new_valid_types() {
        // Various valid type strings should be accepted
        assert!(ColumnDef::new("a", "int32", true).is_ok());
        assert!(ColumnDef::new("b", "varchar", false).is_ok());
        assert!(ColumnDef::new("c", "boolean", true).is_ok());
        assert!(ColumnDef::new("d", "float64", true).is_ok());
        assert!(ColumnDef::new("e", "decimal(10,2)", true).is_ok());
        assert!(ColumnDef::new("f", "timestamp", true).is_ok());
        assert!(ColumnDef::new("g", "date", true).is_ok());
        assert!(ColumnDef::new("h", "bigint", true).is_ok());
        assert!(ColumnDef::new("i", "text", true).is_ok());
    }

    #[test]
    fn test_column_def_new_invalid_type_rejected() {
        let result = ColumnDef::new("col", "not_a_type", true);
        assert!(result.is_err());
        match result {
            Err(DuckLakeError::UnsupportedType(msg)) => {
                assert_eq!(msg, "not_a_type");
            },
            other => panic!("Expected UnsupportedType error, got {:?}", other),
        }
    }

    #[test]
    fn test_column_def_new_empty_type_rejected() {
        let result = ColumnDef::new("col", "", true);
        assert!(result.is_err());
        match result {
            Err(DuckLakeError::UnsupportedType(_)) => {},
            other => panic!("Expected UnsupportedType error, got {:?}", other),
        }
    }

    #[test]
    fn test_column_def_from_arrow() {
        let col = ColumnDef::from_arrow("id", &DataType::Int64, false).unwrap();
        assert_eq!(col.name, "id");
        assert_eq!(col.ducklake_type, "int64");
        assert!(!col.is_nullable);
    }

    #[test]
    fn test_catalog_column_defs_use_depth_first_preorder() {
        let levels = DataType::List(Arc::new(Field::new(
            "item",
            DataType::Struct(
                vec![
                    Arc::new(Field::new("price", DataType::Decimal128(38, 16), false)),
                    Arc::new(Field::new(
                        "tags",
                        DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                        true,
                    )),
                ]
                .into(),
            ),
            false,
        )));
        let attrs = DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(
                    vec![
                        Arc::new(Field::new("key", DataType::Utf8, false)),
                        Arc::new(Field::new(
                            "value",
                            DataType::Struct(
                                vec![Arc::new(Field::new("active", DataType::Boolean, false))]
                                    .into(),
                            ),
                            true,
                        )),
                    ]
                    .into(),
                ),
                false,
            )),
            false,
        );
        let columns = vec![
            ColumnDef::from_arrow("id", &DataType::Int32, false)
                .unwrap()
                .with_default("7")
                .unwrap(),
            ColumnDef::from_arrow("levels", &levels, false).unwrap(),
            ColumnDef::from_arrow("attrs", &attrs, true).unwrap(),
        ];

        let definitions = catalog_column_defs(&columns).unwrap();
        let actual = definitions
            .iter()
            .map(|column| {
                (
                    column.name.as_str(),
                    column.ducklake_type.as_str(),
                    column.is_nullable,
                    column.parent_index,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            actual,
            vec![
                ("id", "int32", false, None),
                ("levels", "list", false, None),
                ("element", "struct", false, Some(1)),
                ("price", "decimal(38, 16)", false, Some(2)),
                ("tags", "list", true, Some(2)),
                ("element", "varchar", true, Some(4)),
                ("attrs", "map", true, None),
                ("key", "varchar", false, Some(6)),
                ("value", "struct", true, Some(6)),
                ("active", "boolean", false, Some(8)),
            ]
        );
        assert_eq!(
            top_level_column_ids(&definitions, &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]).unwrap(),
            vec![10, 11, 16]
        );
        let defaults = definitions
            .iter()
            .enumerate()
            .filter_map(|(index, column)| {
                column.default_value.as_deref().map(|value| (index, value))
            })
            .collect::<Vec<_>>();
        assert_eq!(defaults, vec![(0, "7")]);
    }

    #[test]
    fn test_assign_column_ids_rejects_duplicate_paths() {
        let columns = vec![
            ColumnDef::from_arrow("value", &DataType::Int32, false).unwrap(),
            ColumnDef::from_arrow("value", &DataType::Int64, false).unwrap(),
        ];
        let definitions = catalog_column_defs(&columns).unwrap();

        assert!(assign_column_ids(&definitions, &[], &[10, 11]).is_err());
    }

    #[test]
    fn catalog_type_name_returns_unsupported_scalar_error() {
        let error =
            catalog_type_name(&DataType::Duration(arrow::datatypes::TimeUnit::Second)).unwrap_err();

        assert!(matches!(error, DuckLakeError::UnsupportedType(_)));
    }

    #[test]
    fn test_catalog_columns_differ_accepts_nested_type_alias() {
        let columns = vec![
            ColumnDef::from_arrow(
                "values",
                &DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
                false,
            )
            .unwrap(),
        ];
        let definitions = catalog_column_defs(&columns).unwrap();
        let existing = vec![
            ExistingCatalogColumn {
                column_id: 10,
                name: "values".into(),
                ducklake_type: "list".into(),
                parent_column: None,
            },
            ExistingCatalogColumn {
                column_id: 11,
                name: "element".into(),
                ducklake_type: "bigint".into(),
                parent_column: Some(10),
            },
        ];

        assert!(!catalog_columns_differ(
            &existing,
            &[false, true],
            &definitions,
            &[10, 11],
        ));
    }

    #[test]
    fn legacy_list_type_matches_only_the_same_recursive_type() {
        let columns = vec![
            ColumnDef::from_arrow(
                "values",
                &DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                true,
            )
            .unwrap(),
        ];
        let definitions = catalog_column_defs(&columns).unwrap();

        assert!(catalog_column_type_equal("list<float32>", &definitions[0]));
        assert!(catalog_column_type_requires_migration(
            "list<float32>",
            &definitions[0]
        ));
        assert!(!catalog_column_type_equal("list<int32>", &definitions[0]));
    }

    #[test]
    fn test_data_file_info_new() {
        let file = DataFileInfo::new("test.parquet", 1024, 100);
        assert_eq!(file.path, "test.parquet");
        assert!(file.path_is_relative);
        assert_eq!(file.file_size_bytes, 1024);
        assert_eq!(file.record_count, 100);
        assert!(file.footer_size.is_none());
    }

    #[test]
    fn test_data_file_info_with_footer_size() {
        let file = DataFileInfo::new("test.parquet", 1024, 100).with_footer_size(256);
        assert_eq!(file.footer_size, Some(256));
    }

    #[test]
    fn test_data_file_info_with_absolute_path() {
        let file = DataFileInfo::new("/absolute/path.parquet", 1024, 100).with_absolute_path();
        assert!(!file.path_is_relative);
    }

    #[test]
    fn test_column_def_empty_name_rejected() {
        let result = ColumnDef::new("", "int32", true);
        assert!(result.is_err());
        match result {
            Err(DuckLakeError::InvalidConfig(msg)) => {
                assert!(msg.contains("empty"), "Expected 'empty' in: {msg}");
            },
            other => panic!("Expected InvalidConfig, got {:?}", other),
        }
    }

    #[test]
    fn test_column_def_control_char_name_rejected() {
        let result = ColumnDef::new("col\0name", "int32", true);
        assert!(result.is_err());
        match result {
            Err(DuckLakeError::InvalidConfig(msg)) => {
                assert!(
                    msg.contains("control character"),
                    "Expected 'control character' in: {msg}"
                );
            },
            other => panic!("Expected InvalidConfig, got {:?}", other),
        }
    }

    #[test]
    fn test_column_def_from_arrow_empty_name_rejected() {
        let result = ColumnDef::from_arrow("", &DataType::Int64, false);
        assert!(result.is_err());
        match result {
            Err(DuckLakeError::InvalidConfig(msg)) => {
                assert!(msg.contains("empty"), "Expected 'empty' in: {msg}");
            },
            other => panic!("Expected InvalidConfig, got {:?}", other),
        }
    }

    #[test]
    fn test_column_def_from_arrow_control_char_rejected() {
        let result = ColumnDef::from_arrow("col\nnewline", &DataType::Int64, false);
        assert!(result.is_err());
        match result {
            Err(DuckLakeError::InvalidConfig(msg)) => {
                assert!(
                    msg.contains("control character"),
                    "Expected 'control character' in: {msg}"
                );
            },
            other => panic!("Expected InvalidConfig, got {:?}", other),
        }
    }

    #[test]
    fn test_validate_name_valid() {
        assert!(validate_name("users", "Table").is_ok());
        assert!(validate_name("my_column", "Column").is_ok());
        assert!(validate_name("Schema123", "Schema").is_ok());
        assert!(validate_name("a", "Column").is_ok());
    }

    #[test]
    fn test_validate_name_empty() {
        let result = validate_name("", "Table");
        assert!(result.is_err());
        let result = validate_name("   ", "Table");
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_name_control_chars() {
        // Null byte
        assert!(validate_name("col\0", "Column").is_err());
        // Newline
        assert!(validate_name("col\n", "Column").is_err());
        // Tab
        assert!(validate_name("col\t", "Column").is_err());
        // DEL (0x7F)
        assert!(validate_name("col\x7F", "Column").is_err());
    }

    #[test]
    fn test_validate_name_length_limit() {
        // Exactly at limit should succeed
        let at_limit = "a".repeat(MAX_NAME_LENGTH);
        assert!(validate_name(&at_limit, "Table").is_ok());

        // One over should fail
        let over_limit = "a".repeat(MAX_NAME_LENGTH + 1);
        assert!(validate_name(&over_limit, "Table").is_err());
    }

    #[test]
    fn test_column_def_long_name_rejected() {
        let long_name = "x".repeat(MAX_NAME_LENGTH + 1);
        let result = ColumnDef::new(long_name, "int32", true);
        assert!(result.is_err());
        match result {
            Err(DuckLakeError::InvalidConfig(msg)) => {
                assert!(
                    msg.contains("exceeds maximum length"),
                    "Expected 'exceeds maximum length' in: {msg}"
                );
            },
            other => panic!("Expected InvalidConfig, got {:?}", other),
        }
    }

    #[test]
    fn test_data_file_info_zero_record_count() {
        let file = DataFileInfo::new("empty.parquet", 0, 0);
        assert_eq!(file.record_count, 0);
    }

    #[test]
    #[should_panic(expected = "record_count must be non-negative")]
    fn test_data_file_info_negative_record_count_panics() {
        DataFileInfo::new("test.parquet", 1024, -1);
    }
}
