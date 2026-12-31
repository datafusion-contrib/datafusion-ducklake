use crate::inlined_filter::{InlinedDataScan, InlinedFilter, InlinedScanRead};
use crate::types::{arrow_to_ducklake_type, ducklake_to_arrow_type};
use crate::{DuckLakeError, Result};
use arrow::datatypes::{DataType, Field, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion::common::ScalarValue;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Report a narrowed file listing that failed and fell back to listing every
/// live file.
///
/// Shared by every provider, because the fallback is one decision spelled five
/// times: the filter is advisory, so any error retries unfiltered and the
/// answer is still correct — only slower, sometimes by orders of magnitude on a
/// table with many files.
///
/// The first occurrence in a process is a WARN and the rest are DEBUG. A
/// listing is paged, so a per-page WARN would bury the first one; but at DEBUG
/// alone the failure is invisible in production and shows up only as a plan
/// that got slow, which is the hardest shape to diagnose. The causes are all
/// environmental rather than per-query — a catalog predating
/// `ducklake_file_column_stats`, a server or library too old for SQL the
/// dialect emitted — so one line per process says everything the next one
/// would.
pub(crate) fn log_stats_filter_fallback(error: &dyn std::fmt::Display, table_id: i64) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static REPORTED: AtomicBool = AtomicBool::new(false);

    if REPORTED.swap(true, Ordering::Relaxed) {
        tracing::debug!(
            %error,
            table_id,
            "statistics-filtered file listing failed; listing every file"
        );
    } else {
        tracing::warn!(
            %error,
            table_id,
            "statistics-filtered file listing failed; listing every file. \
             Catalog-side file pruning is not in effect here; later \
             occurrences are logged at debug level"
        );
    }
}

// SQL queries for DuckLake catalog tables
// These queries are database-agnostic and work with DuckDB, SQLite, PostgreSQL, MySQL
pub const SQL_GET_LATEST_SNAPSHOT: &str =
    "SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_snapshot";

pub const SQL_LIST_SNAPSHOTS: &str = r#"
SELECT s.snapshot_id, CAST(s.snapshot_time AS VARCHAR) AS timestamp, s.schema_version
FROM ducklake_snapshot s
ORDER BY s.snapshot_id
"#;

pub const SQL_LIST_SCHEMAS: &str =
    "SELECT schema_id, schema_name, path, path_is_relative FROM ducklake_schema
     WHERE ? >= begin_snapshot AND (? < end_snapshot OR end_snapshot IS NULL)";

pub const SQL_LIST_TABLES: &str =
    "SELECT table_id, table_name, path, path_is_relative FROM ducklake_table
     WHERE schema_id = ?
       AND ? >= begin_snapshot
       AND (? < end_snapshot OR end_snapshot IS NULL)";

pub const SQL_LIST_VIEWS: &str =
    "SELECT view_id, schema_id, begin_snapshot, view_name, dialect, sql, column_aliases FROM ducklake_view
     WHERE schema_id = ?
       AND ? >= begin_snapshot
       AND (? < end_snapshot OR end_snapshot IS NULL)";

pub const SQL_GET_VIEW_BY_NAME: &str =
    "SELECT view_id, schema_id, begin_snapshot, view_name, dialect, sql, column_aliases FROM ducklake_view
     WHERE schema_id = ?
       AND view_name = ?
       AND ? >= begin_snapshot
       AND (? < end_snapshot OR end_snapshot IS NULL)";

pub const SQL_GET_TABLE_COLUMNS: &str =
    "SELECT column_id, column_name, column_type, nulls_allowed, parent_column,
            initial_default, default_value, default_value_type, default_value_dialect
     FROM ducklake_column
     WHERE table_id = ?
       AND ? >= begin_snapshot
       AND (? < end_snapshot OR end_snapshot IS NULL)
     ORDER BY column_order";

#[cfg(any(feature = "metadata-duckdb", feature = "metadata-sqlite", feature = "metadata-mysql"))]
pub(crate) const SQL_FILE_SCHEMA_VERSION: &str = "(SELECT sv.schema_version
                  FROM ducklake_schema_versions sv
                  WHERE sv.table_id = data.table_id
                    AND sv.begin_snapshot <= data.begin_snapshot
                  ORDER BY sv.begin_snapshot DESC
                  LIMIT 1)";

pub const SQL_GET_DATA_FILES: &str = "
    SELECT
        data.data_file_id,
        data.path AS data_file_path,
        data.path_is_relative AS data_path_is_relative,
        data.file_size_bytes AS data_file_size,
        data.footer_size AS data_footer_size,
        data.encryption_key AS data_encryption_key,
        data.row_id_start AS data_row_id_start,
        data.record_count AS data_record_count,
        del.delete_file_id,
        del.path AS delete_file_path,
        del.path_is_relative AS delete_path_is_relative,
        del.file_size_bytes AS delete_file_size,
        del.footer_size AS delete_footer_size,
        del.encryption_key AS delete_encryption_key,
        del.delete_count,
        data.mapping_id
    FROM ducklake_data_file AS data
    LEFT JOIN ducklake_delete_file AS del
        ON data.data_file_id = del.data_file_id
        AND del.table_id = ?
        AND ? >= del.begin_snapshot
        AND (? < del.end_snapshot OR del.end_snapshot IS NULL)
    WHERE data.table_id = ?
      AND ? >= data.begin_snapshot
      AND (? < data.end_snapshot OR data.end_snapshot IS NULL)";

/// Read one name mapping and its recursively-linked entries. The mapping id is
/// globally unique within a DuckLake catalog.
pub const SQL_GET_NAME_MAPPING: &str = "
    SELECT mapping.mapping_id, mapping.table_id, mapping.type,
           name.column_id, name.source_name, name.target_field_id,
           name.parent_column, name.is_partition
    FROM ducklake_column_mapping AS mapping
    JOIN ducklake_name_mapping AS name
      ON name.mapping_id = mapping.mapping_id
    WHERE mapping.mapping_id = ?
    ORDER BY name.parent_column NULLS FIRST, name.column_id";

/// Read a table's active partition spec (partition_info joined to its key
/// columns) visible at a snapshot. `?` placeholders (duckdb/sqlite/mysql style):
/// `table_id, snapshot_id, snapshot_id`. Postgres builds a `$N` variant inline.
pub const SQL_GET_PARTITION_SPEC: &str = "
    SELECT pi.partition_id, pc.partition_key_index, pc.column_id, pc.transform
    FROM ducklake_partition_info AS pi
    JOIN ducklake_partition_column AS pc
        ON pc.partition_id = pi.partition_id AND pc.table_id = pi.table_id
    WHERE pi.table_id = ?
      AND ? >= pi.begin_snapshot
      AND (? < pi.end_snapshot OR pi.end_snapshot IS NULL)
    ORDER BY pc.partition_key_index";

/// Read a table's active sort spec (sort_info joined to its expressions) visible at
/// a snapshot. `?` placeholders (duckdb/sqlite/mysql style): `table_id, snapshot_id,
/// snapshot_id`. Postgres builds a `$N` variant inline.
pub const SQL_GET_SORT_SPEC: &str = "
    SELECT si.sort_id, se.sort_key_index, se.expression, se.dialect,
           se.sort_direction, se.null_order
    FROM ducklake_sort_info AS si
    JOIN ducklake_sort_expression AS se
        ON se.sort_id = si.sort_id AND se.table_id = si.table_id
    WHERE si.table_id = ?
      AND ? >= si.begin_snapshot
      AND (? < si.end_snapshot OR si.end_snapshot IS NULL)
    ORDER BY se.sort_key_index";

/// Read per-file partition values for a `data_file_id` range (the planning page
/// window). `?` placeholders: `table_id, after_data_file_id (exclusive),
/// last_data_file_id (inclusive)`. Rows for files outside the page are harmless
/// (grouped by id and matched only to files actually in the page).
pub const SQL_GET_FILE_PARTITION_VALUES: &str = "
    SELECT data_file_id, partition_key_index, partition_value
    FROM ducklake_file_partition_value
    WHERE table_id = ?
      AND data_file_id > ?
      AND data_file_id <= ?";

pub const SQL_GET_TABLE_STATS: &str =
    "SELECT record_count, file_size_bytes FROM ducklake_table_stats WHERE table_id = ?";

pub const SQL_GET_TABLE_COLUMN_STATS: &str = "
    SELECT column_id, contains_null, min_value, max_value, contains_nan
    FROM ducklake_table_column_stats
    WHERE table_id = ?";

pub const SQL_GET_FILE_COLUMN_STATS: &str = "
    SELECT
        stats.data_file_id,
        stats.column_id,
        stats.column_size_bytes,
        stats.value_count,
        stats.null_count,
        stats.min_value,
        stats.max_value,
        stats.contains_nan
    FROM ducklake_file_column_stats AS stats
    INNER JOIN ducklake_data_file AS data
        ON data.data_file_id = stats.data_file_id
        AND data.table_id = stats.table_id
    WHERE stats.table_id = ?
      AND ? >= data.begin_snapshot
      AND (? < data.end_snapshot OR data.end_snapshot IS NULL)";

pub const SQL_GET_DATA_PATH: &str =
    "SELECT value FROM ducklake_metadata WHERE key = 'data_path' AND scope IS NULL";

pub const SQL_GET_SCHEMA_BY_NAME: &str =
    "SELECT schema_id, schema_name, path, path_is_relative FROM ducklake_schema
     WHERE schema_name = ?
       AND ? >= begin_snapshot
       AND (? < end_snapshot OR end_snapshot IS NULL)";

pub const SQL_GET_TABLE_BY_NAME: &str =
    "SELECT table_id, table_name, path, path_is_relative FROM ducklake_table
     WHERE schema_id = ?
       AND table_name = ?
       AND ? >= begin_snapshot
       AND (? < end_snapshot OR end_snapshot IS NULL)";

pub const SQL_TABLE_EXISTS: &str = "SELECT EXISTS(
       SELECT 1 FROM ducklake_table
       WHERE schema_id = ?
         AND table_name = ?
         AND ? >= begin_snapshot
         AND (? < end_snapshot OR end_snapshot IS NULL)
     )";

pub const SQL_GET_OBJECT_TAGS: &str = "SELECT begin_snapshot, end_snapshot, \"key\", \"value\"
     FROM ducklake_tag
     WHERE object_id = ?
       AND ? >= begin_snapshot
       AND (? < end_snapshot OR end_snapshot IS NULL)
     ORDER BY \"key\"";

pub const SQL_GET_COLUMN_TAGS: &str = "SELECT begin_snapshot, end_snapshot, \"key\", \"value\"
     FROM ducklake_column_tag
     WHERE table_id = ? AND column_id = ?
       AND ? >= begin_snapshot
       AND (? < end_snapshot OR end_snapshot IS NULL)
     ORDER BY \"key\"";

pub const SQL_LIST_OBJECT_TAGS: &str =
    "SELECT object_id, begin_snapshot, end_snapshot, \"key\", \"value\"
     FROM ducklake_tag
     WHERE ? >= begin_snapshot
       AND (? < end_snapshot OR end_snapshot IS NULL)
     ORDER BY object_id, \"key\"";

pub const SQL_LIST_COLUMN_TAGS: &str =
    "SELECT table_id, column_id, begin_snapshot, end_snapshot, \"key\", \"value\"
     FROM ducklake_column_tag
     WHERE ? >= begin_snapshot
       AND (? < end_snapshot OR end_snapshot IS NULL)
     ORDER BY table_id, column_id, \"key\"";

// Queries for table_changes (CDC) - files added/removed between snapshots

pub const SQL_GET_DATA_FILES_ADDED_BETWEEN_SNAPSHOTS: &str = "
    SELECT
        data.begin_snapshot,
        data.path,
        data.path_is_relative,
        data.file_size_bytes,
        data.footer_size,
        data.encryption_key,
        data.row_id_start,
        data.partial_max,
        data.mapping_id
    FROM ducklake_data_file AS data
    WHERE data.table_id = $1
      AND data.begin_snapshot <= $3
      AND (data.begin_snapshot >= $2
           OR (data.partial_max IS NOT NULL AND data.partial_max >= $2))
    ORDER BY data.begin_snapshot";

pub const SQL_GET_DELETE_FILES_ADDED_BETWEEN_SNAPSHOTS: &str = "
WITH params AS (
    SELECT
        ? AS table_identifier,
        ? AS start_snapshot,
        ? AS finish_snapshot
),

current_delete AS (
    SELECT
        df.data_file_id,
        df.begin_snapshot,
        df.path,
        df.path_is_relative,
        df.file_size_bytes,
        df.footer_size,
        df.encryption_key
    FROM ducklake_delete_file df
    CROSS JOIN params p
    WHERE df.table_id = p.table_identifier
      AND df.begin_snapshot <= p.finish_snapshot
),

all_deletes AS (
    SELECT
        df.data_file_id,
        df.begin_snapshot,
        df.path,
        df.path_is_relative,
        df.file_size_bytes,
        df.footer_size,
        df.encryption_key
    FROM ducklake_delete_file df
    CROSS JOIN params p
    WHERE df.table_id = p.table_identifier
)

SELECT
    data.path,
    data.path_is_relative,
    data.file_size_bytes,
    data.footer_size,
    data.row_id_start,
    data.record_count,
    data.mapping_id,

    cd.path AS current_delete_path,
    cd.path_is_relative AS current_delete_path_is_relative,
    cd.file_size_bytes AS current_delete_file_size_bytes,
    cd.footer_size AS current_delete_footer_size,

    pd.path AS previous_delete_path,
    pd.path_is_relative AS previous_delete_path_is_relative,
    pd.file_size_bytes AS previous_delete_file_size_bytes,
    pd.footer_size AS previous_delete_footer_size,

    cd.begin_snapshot,
    data.data_file_id
FROM current_delete cd
JOIN ducklake_data_file data
  ON data.data_file_id = cd.data_file_id
LEFT JOIN LATERAL (
    SELECT path, path_is_relative, file_size_bytes, footer_size
    FROM all_deletes ad
    WHERE ad.data_file_id = cd.data_file_id
      AND ad.begin_snapshot < cd.begin_snapshot
    ORDER BY ad.begin_snapshot DESC
    LIMIT 1
) pd ON true
CROSS JOIN params p
WHERE data.table_id = p.table_identifier

UNION ALL

SELECT
    data.path,
    data.path_is_relative,
    data.file_size_bytes,
    data.footer_size,
    data.row_id_start,
    data.record_count,
    data.mapping_id,

    NULL,
    NULL,
    NULL,
    NULL,

    pd.path,
    pd.path_is_relative,
    pd.file_size_bytes,
    pd.footer_size,

    data.end_snapshot,
    data.data_file_id
FROM ducklake_data_file data
LEFT JOIN LATERAL (
    SELECT path, path_is_relative, file_size_bytes, footer_size
    FROM all_deletes ad
    WHERE ad.data_file_id = data.data_file_id
      AND ad.begin_snapshot <= data.end_snapshot
    ORDER BY ad.begin_snapshot DESC
    LIMIT 1
) pd ON true
CROSS JOIN params p
WHERE data.table_id = p.table_identifier
  AND data.end_snapshot >= p.start_snapshot
  AND data.end_snapshot <= p.finish_snapshot;
";

// Bulk queries for information_schema (avoids N+1 query problem)

pub const SQL_LIST_ALL_TABLES: &str = "
    SELECT
        s.schema_name,
        t.table_id,
        t.table_name,
        t.path,
        t.path_is_relative
    FROM ducklake_schema s
    JOIN ducklake_table t ON s.schema_id = t.schema_id
    WHERE ? >= s.begin_snapshot
      AND (? < s.end_snapshot OR s.end_snapshot IS NULL)
      AND ? >= t.begin_snapshot
      AND (? < t.end_snapshot OR t.end_snapshot IS NULL)
    ORDER BY s.schema_name, t.table_name";

pub const SQL_LIST_ALL_VIEWS: &str = "
    SELECT s.schema_name, v.view_id, v.schema_id, v.begin_snapshot, v.view_name, v.dialect, v.sql,
           v.column_aliases
    FROM ducklake_schema s
    JOIN ducklake_view v ON s.schema_id = v.schema_id
    WHERE ? >= s.begin_snapshot
      AND (? < s.end_snapshot OR s.end_snapshot IS NULL)
      AND ? >= v.begin_snapshot
      AND (? < v.end_snapshot OR v.end_snapshot IS NULL)
    ORDER BY s.schema_name, v.view_name";

pub const SQL_LIST_ALL_COLUMNS: &str = "
    SELECT
        s.schema_name,
        t.table_name,
        t.table_id,
        c.column_id,
        c.column_name,
        c.column_type,
        c.nulls_allowed,
        c.parent_column,
        c.initial_default,
        c.default_value,
        c.default_value_type,
        c.default_value_dialect
    FROM ducklake_schema s
    JOIN ducklake_table t ON s.schema_id = t.schema_id
    JOIN ducklake_column c ON t.table_id = c.table_id
    WHERE ? >= s.begin_snapshot
      AND (? < s.end_snapshot OR s.end_snapshot IS NULL)
      AND ? >= t.begin_snapshot
      AND (? < t.end_snapshot OR t.end_snapshot IS NULL)
      AND ? >= c.begin_snapshot
      AND (? < c.end_snapshot OR c.end_snapshot IS NULL)
    ORDER BY s.schema_name, t.table_name, c.column_order";

pub const SQL_LIST_ALL_FILES: &str = "
    SELECT
        s.schema_name,
        t.table_name,
        data.data_file_id,
        data.path AS data_file_path,
        data.path_is_relative AS data_path_is_relative,
        data.file_size_bytes AS data_file_size,
        data.footer_size AS data_footer_size,
        data.encryption_key AS data_encryption_key,
        del.delete_file_id,
        del.path AS delete_file_path,
        del.path_is_relative AS delete_path_is_relative,
        del.file_size_bytes AS delete_file_size,
        del.footer_size AS delete_footer_size,
        del.encryption_key AS delete_encryption_key,
        del.delete_count
    FROM ducklake_schema s
    JOIN ducklake_table t ON s.schema_id = t.schema_id
    JOIN ducklake_data_file data ON t.table_id = data.table_id
    LEFT JOIN ducklake_delete_file del
        ON data.data_file_id = del.data_file_id
        AND del.table_id = t.table_id
        AND ? >= del.begin_snapshot
        AND (? < del.end_snapshot OR del.end_snapshot IS NULL)
    WHERE ? >= s.begin_snapshot
      AND (? < s.end_snapshot OR s.end_snapshot IS NULL)
      AND ? >= t.begin_snapshot
      AND (? < t.end_snapshot OR t.end_snapshot IS NULL)
      AND ? >= data.begin_snapshot
      AND (? < data.end_snapshot OR data.end_snapshot IS NULL)
    ORDER BY s.schema_name, t.table_name, data.path";

/// Metadata for a snapshot in the DuckLake catalog
#[derive(Debug, Clone)]
pub struct SnapshotMetadata {
    /// Unique identifier for this snapshot
    pub snapshot_id: i64,
    /// When the snapshot was created: its UTC time as
    /// `YYYY-MM-DD HH:MM:SS.ffffff`, as the built-in providers list it.
    pub timestamp: Option<String>,
    /// Catalog schema version in effect for this snapshot
    pub schema_version: Option<i64>,
}

/// Change ledger entry associated with a DuckLake snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotChangeMetadata {
    /// Unique identifier for the snapshot.
    pub snapshot_id: i64,
    /// When the snapshot was created, as [`SnapshotMetadata::timestamp`].
    pub timestamp: Option<String>,
    /// Comma-separated DuckLake change tokens.
    pub changes_made: Option<String>,
    /// Optional commit author.
    pub author: Option<String>,
    /// Optional commit message.
    pub commit_message: Option<String>,
    /// Optional application-defined commit metadata.
    pub commit_extra_info: Option<String>,
}

/// A snapshot time, or a time given to resolve a snapshot by, as a UTC
/// instant: `YYYY-MM-DD`, or a date and a time (` ` or `T` between them, an
/// optional fraction) followed by an optional UTC offset (`Z`, ` UTC`, or
/// `±HH`, `±HHMM`, `±HH:MM`, `±HH:MM:SS`), which is how the backends print a
/// snapshot's `snapshot_time` (PostgreSQL's and DuckDB's `TIMESTAMPTZ` in the
/// session's time zone, e.g. `2026-07-16 14:00:00.5+05:30`). A time without
/// an offset is UTC.
pub(crate) fn parse_snapshot_timestamp(raw: &str) -> Option<chrono::NaiveDateTime> {
    let raw = raw.trim();
    let (local, offset_seconds) = split_utc_offset(raw)?;
    let local = local.trim();
    let parsed = ["%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M:%S%.f"]
        .iter()
        .find_map(|format| chrono::NaiveDateTime::parse_from_str(local, format).ok())
        .or_else(|| {
            chrono::NaiveDate::parse_from_str(local, "%Y-%m-%d")
                .ok()
                .and_then(|date| date.and_hms_opt(0, 0, 0))
        })?;
    parsed.checked_sub_signed(chrono::TimeDelta::seconds(offset_seconds))
}

/// `raw`, a snapshot time as a backend prints it, as the providers list it:
/// its UTC time as `YYYY-MM-DD HH:MM:SS.ffffff`, without an offset. Text that
/// is not a time is listed as it is.
pub(crate) fn listed_snapshot_time(raw: String) -> String {
    match parse_snapshot_timestamp(&raw) {
        Some(instant) => instant.format("%Y-%m-%d %H:%M:%S%.6f").to_string(),
        None => raw,
    }
}

/// `raw`, a stored catalog time ([`parse_snapshot_timestamp`]), as the text of
/// its UTC instant with the offset: `YYYY-MM-DD HH:MM:SS.ffffff+00`, which is
/// how a SQLite catalog holds a `TIMESTAMPTZ`. `None` for text that is not a
/// time.
pub(crate) fn utc_offset_text(raw: &str) -> Option<String> {
    parse_snapshot_timestamp(raw)
        .map(|instant| format!("{}+00", instant.format("%Y-%m-%d %H:%M:%S%.6f")))
}

/// `raw` split into its local date and time and its UTC offset in seconds
/// (`0` when it has none); `None` for a malformed offset.
fn split_utc_offset(raw: &str) -> Option<(&str, i64)> {
    for suffix in ["Z", " UTC"] {
        if let Some(local) = raw.strip_suffix(suffix) {
            return Some((local, 0));
        }
    }
    // An offset's sign follows the time: past the date's `YYYY-MM-DD`.
    let Some(sign_at) = raw
        .char_indices()
        .skip(10)
        .find(|(_, c)| matches!(c, '+' | '-'))
        .map(|(at, _)| at)
    else {
        return Some((raw, 0));
    };
    let (local, offset) = raw.split_at(sign_at);
    let negative = offset.starts_with('-');
    let digits = &offset[1..];
    // Only ASCII digits make an offset; checking first keeps the slices
    // below on character boundaries.
    if !digits.is_ascii() {
        return None;
    }
    let parts: Vec<&str> = if digits.contains(':') {
        digits.split(':').collect()
    } else if digits.len() == 4 {
        vec![&digits[..2], &digits[2..]]
    } else {
        vec![digits]
    };
    if parts.is_empty()
        || parts.len() > 3
        || parts
            .iter()
            .any(|part| part.len() != 2 || !part.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let seconds = parts
        .iter()
        .zip([3600, 60, 1])
        .map(|(part, unit)| part.parse::<i64>().unwrap_or(0) * unit)
        .sum::<i64>();
    Some((
        local,
        if negative {
            -seconds
        } else {
            seconds
        },
    ))
}

pub(crate) fn resolve_snapshot_at_or_before(
    provider: &dyn MetadataProvider,
    timestamp: chrono::NaiveDateTime,
) -> Result<i64> {
    resolve_snapshot_at(provider, timestamp, false)
}

pub(crate) fn resolve_snapshot_at_or_after(
    provider: &dyn MetadataProvider,
    timestamp: chrono::NaiveDateTime,
) -> Result<i64> {
    resolve_snapshot_at(provider, timestamp, true)
}

/// The snapshot a timestamp bound selects, as official DuckLake's
/// `DuckLakeMetadataManager::GetSnapshot` resolves an `AT (TIMESTAMP => …)`
/// clause: a timestamp later than the current time is refused, and a lower
/// bound later than every snapshot selects the id after the newest one, so a
/// window starting there holds no change.
fn resolve_snapshot_at(
    provider: &dyn MetadataProvider,
    timestamp: chrono::NaiveDateTime,
    at_or_after: bool,
) -> Result<i64> {
    if timestamp > chrono::Utc::now().naive_utc() {
        return Err(crate::error::DuckLakeError::InvalidSnapshot(format!(
            "Cannot time travel to a future timestamp: {timestamp}"
        )));
    }
    let snapshots = provider.list_snapshots()?;
    let mut best: Option<(chrono::NaiveDateTime, i64)> = None;
    for snapshot in &snapshots {
        let Some(candidate_time) = snapshot
            .timestamp
            .as_deref()
            .and_then(parse_snapshot_timestamp)
        else {
            continue;
        };
        if (at_or_after && candidate_time < timestamp)
            || (!at_or_after && candidate_time > timestamp)
        {
            continue;
        }
        let replace = match best {
            None => true,
            Some((best_time, best_id)) if at_or_after => {
                candidate_time < best_time
                    || (candidate_time == best_time && snapshot.snapshot_id < best_id)
            },
            Some((best_time, best_id)) => {
                candidate_time > best_time
                    || (candidate_time == best_time && snapshot.snapshot_id > best_id)
            },
        };
        if replace {
            best = Some((candidate_time, snapshot.snapshot_id));
        }
    }
    if let Some((_, snapshot_id)) = best {
        return Ok(snapshot_id);
    }
    let newest = snapshots.iter().map(|snapshot| snapshot.snapshot_id).max();
    match newest {
        Some(newest) if at_or_after => Ok(newest + 1),
        _ => Err(crate::error::DuckLakeError::InvalidSnapshot(format!(
            "No snapshot found {} timestamp {timestamp}",
            if at_or_after {
                "at or after"
            } else {
                "at or before"
            }
        ))),
    }
}

/// `snapshot_id` when the catalog holds a snapshot of that version, else the
/// error official raises for a version past the head, expired, or negative.
pub(crate) fn require_snapshot(provider: &dyn MetadataProvider, snapshot_id: i64) -> Result<i64> {
    refuse_negative_snapshot(snapshot_id)?;
    if provider
        .snapshot_ids_between(snapshot_id, snapshot_id)?
        .contains(&snapshot_id)
    {
        Ok(snapshot_id)
    } else {
        Err(no_snapshot_at_version(snapshot_id))
    }
}

/// `snapshot_id` when it lies inside the id sequence of a catalog whose
/// snapshot ids are not consecutive (a multi-catalog store): from `0` through
/// [`MetadataProvider::newest_snapshot_id`]. An id inside that range that is
/// none of this catalog's snapshots is still a point in its history. A
/// negative id or one past the newest fails with official's messages, as
/// [`require_snapshot`] does.
pub(crate) fn require_snapshot_in_sequence(
    provider: &dyn MetadataProvider,
    snapshot_id: i64,
) -> Result<i64> {
    refuse_negative_snapshot(snapshot_id)?;
    if snapshot_id > provider.newest_snapshot_id()? {
        return Err(no_snapshot_at_version(snapshot_id));
    }
    Ok(snapshot_id)
}

/// Official's error for a negative version, which its `UBIGINT` parameter
/// cannot hold.
fn refuse_negative_snapshot(snapshot_id: i64) -> Result<()> {
    if snapshot_id < 0 {
        return Err(crate::error::DuckLakeError::InvalidSnapshot(format!(
            "Failed to cast value: Type INT64 with value {snapshot_id} can't be cast because \
             the value is out of range for the destination type UINT64"
        )));
    }
    Ok(())
}

fn no_snapshot_at_version(snapshot_id: i64) -> crate::error::DuckLakeError {
    crate::error::DuckLakeError::InvalidSnapshot(format!(
        "No snapshot found at version {snapshot_id}"
    ))
}

/// Metadata for a schema in the DuckLake catalog
#[derive(Debug, Clone)]
pub struct SchemaMetadata {
    /// Unique identifier for this schema in the catalog
    pub schema_id: i64,
    /// Name of the schema as it appears in SQL queries
    pub schema_name: String,
    /// Path to the schema's data directory (may be relative or absolute)
    pub path: String,
    /// Whether the path is relative to the catalog's data_path
    pub path_is_relative: bool,
}

/// A `ducklake_schema` row visible at a snapshot, with the parent schema a
/// DuckLake 1.1 catalog records for a nested schema.
#[derive(Debug, Clone)]
pub(crate) struct SchemaRow {
    pub(crate) schema: SchemaMetadata,
    pub(crate) parent_schema_id: Option<i64>,
}

/// The schemas of `rows`, each named by its path: a schema `b` nested in `a`
/// is `a.b`, as official DuckDB names it in a snapshot's changes. A schema
/// whose parent is not among `rows` is left out.
pub(crate) fn schemas_by_path(rows: Vec<SchemaRow>) -> Vec<SchemaMetadata> {
    let by_id: std::collections::HashMap<i64, (String, Option<i64>)> = rows
        .iter()
        .map(|row| {
            (
                row.schema.schema_id,
                (row.schema.schema_name.clone(), row.parent_schema_id),
            )
        })
        .collect();
    rows.into_iter()
        .filter_map(|row| {
            let mut names = vec![row.schema.schema_name.clone()];
            let mut parent = row.parent_schema_id;
            while let Some(parent_id) = parent {
                // A chain longer than the schema count is a cycle.
                if names.len() > by_id.len() {
                    return None;
                }
                let (name, grandparent) = by_id.get(&parent_id)?;
                names.push(name.clone());
                parent = *grandparent;
            }
            names.reverse();
            Some(SchemaMetadata {
                schema_name: names.join("."),
                ..row.schema
            })
        })
        .collect()
}

/// The top-level schema among `rows`, which all carry the name looked up.
pub(crate) fn top_level_schema(rows: Vec<SchemaRow>) -> Option<SchemaMetadata> {
    rows.into_iter()
        .find(|row| row.parent_schema_id.is_none())
        .map(|row| row.schema)
}

/// The nested schema at the dotted path `name` among `rows`, a snapshot's
/// schemas.
pub(crate) fn nested_schema_at(rows: Vec<SchemaRow>, name: &str) -> Option<SchemaMetadata> {
    let nested: std::collections::HashSet<i64> = rows
        .iter()
        .filter(|row| row.parent_schema_id.is_some())
        .map(|row| row.schema.schema_id)
        .collect();
    schemas_by_path(rows)
        .into_iter()
        .find(|schema| nested.contains(&schema.schema_id) && schema.schema_name == name)
}

/// Metadata for a table in the DuckLake catalog
#[derive(Debug, Clone)]
pub struct TableMetadata {
    /// Unique identifier for this table in the catalog
    pub table_id: i64,
    /// Name of the table as it appears in SQL queries
    pub table_name: String,
    /// Path to the table's data directory (may be relative or absolute)
    pub path: String,
    /// Whether the path is relative to the schema's path
    pub path_is_relative: bool,
}

/// The kind of catalog object carrying a tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TagObjectType {
    Schema,
    Table,
    View,
}

impl TagObjectType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Schema => "schema",
            Self::Table => "table",
            Self::View => "view",
        }
    }
}

/// A tag target resolved to its stable DuckLake object ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TagTarget {
    Object {
        object_type: TagObjectType,
        object_id: i64,
    },
    Column {
        table_id: i64,
        column_id: i64,
    },
}

/// One snapshot-visible DuckLake tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuckLakeTag {
    pub begin_snapshot: i64,
    pub end_snapshot: Option<i64>,
    pub key: String,
    pub value: Option<String>,
}

/// One snapshot-visible object tag used by bulk metadata queries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectTag {
    pub object_type: Option<TagObjectType>,
    pub object_id: i64,
    pub tag: DuckLakeTag,
}

/// One snapshot-visible column tag used by bulk metadata queries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnTag {
    pub table_id: i64,
    pub column_id: i64,
    pub tag: DuckLakeTag,
}

/// Table metadata with its schema name (for bulk queries)
#[derive(Debug, Clone)]
pub struct TableWithSchema {
    /// Name of the schema this table belongs to
    pub schema_name: String,
    /// Table metadata
    pub table: TableMetadata,
}

/// Metadata for a view in the DuckLake catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewMetadata {
    /// Unique identifier for this view in the catalog.
    pub view_id: i64,
    /// Schema containing the view.
    pub schema_id: i64,
    /// Snapshot that created this view generation.
    pub begin_snapshot: i64,
    /// Name of the view as it appears in SQL queries.
    pub view_name: String,
    /// SQL dialect used by the stored definition.
    pub dialect: String,
    /// Query defining the view.
    pub sql: String,
    /// DuckLake's quoted, comma-separated output aliases.
    pub column_aliases: Option<String>,
}

/// View metadata with its schema name for information-schema queries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewWithSchema {
    /// Name of the schema this view belongs to.
    pub schema_name: String,
    /// View metadata.
    pub view: ViewMetadata,
}

/// One parameter of a DuckLake macro implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroParameterMetadata {
    /// Zero-based position in the implementation signature.
    pub column_id: i64,
    /// Parameter name used by the stored SQL.
    pub parameter_name: String,
    /// DuckLake type name, or `unknown` when the parameter is untyped.
    pub parameter_type: String,
    /// Stored SQL expression used when the argument is omitted.
    pub default_value: Option<String>,
    /// DuckLake type of the default expression, or `unknown` when absent.
    pub default_value_type: String,
}

/// One scalar or table implementation of a DuckLake macro.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroImplementationMetadata {
    /// Numeric implementation identifier within the macro.
    pub impl_id: i64,
    /// SQL dialect used by the stored definition.
    pub dialect: String,
    /// Stored expression for scalar macros or query for table macros.
    pub sql: String,
    /// `scalar` or `table`.
    pub macro_type: String,
    /// Ordered implementation parameters.
    pub parameters: Vec<MacroParameterMetadata>,
}

/// Snapshot-visible macro from the DuckLake catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroMetadata {
    /// Unique identifier for this macro in the catalog.
    pub macro_id: i64,
    /// Schema containing the macro.
    pub schema_id: i64,
    /// Name used in SQL calls.
    pub macro_name: String,
    /// Overloaded implementations ordered by implementation identifier.
    pub implementations: Vec<MacroImplementationMetadata>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MacroRow {
    pub macro_id: i64,
    pub schema_id: i64,
    pub macro_name: String,
    pub impl_id: i64,
    pub dialect: String,
    pub sql: String,
    pub macro_type: String,
    pub column_id: Option<i64>,
    pub parameter_name: Option<String>,
    pub parameter_type: Option<String>,
    pub default_value: Option<String>,
    pub default_value_type: Option<String>,
}

pub(crate) fn assemble_macros(rows: Vec<MacroRow>) -> Vec<MacroMetadata> {
    let mut macros: Vec<MacroMetadata> = Vec::new();
    for row in rows {
        if macros
            .last()
            .is_none_or(|item| item.macro_id != row.macro_id)
        {
            macros.push(MacroMetadata {
                macro_id: row.macro_id,
                schema_id: row.schema_id,
                macro_name: row.macro_name.clone(),
                implementations: Vec::new(),
            });
        }
        let macro_metadata = macros.last_mut().expect("macro was inserted");
        if macro_metadata
            .implementations
            .last()
            .is_none_or(|item| item.impl_id != row.impl_id)
        {
            macro_metadata
                .implementations
                .push(MacroImplementationMetadata {
                    impl_id: row.impl_id,
                    dialect: row.dialect,
                    sql: row.sql,
                    macro_type: row.macro_type,
                    parameters: Vec::new(),
                });
        }
        if let Some(column_id) = row.column_id {
            let default_value = match (
                row.default_value.as_deref(),
                row.default_value_type.as_deref(),
            ) {
                (Some("NULL"), Some("unknown")) => None,
                _ => row.default_value,
            };
            macro_metadata
                .implementations
                .last_mut()
                .expect("implementation was inserted")
                .parameters
                .push(MacroParameterMetadata {
                    column_id,
                    parameter_name: row.parameter_name.unwrap_or_default(),
                    parameter_type: row.parameter_type.unwrap_or_else(|| "unknown".to_string()),
                    default_value,
                    default_value_type: row
                        .default_value_type
                        .unwrap_or_else(|| "unknown".to_string()),
                });
        }
    }
    macros
}

/// Column metadata with its schema and table names (for bulk queries)
#[derive(Debug, Clone)]
pub struct ColumnWithTable {
    /// Name of the schema this column's table belongs to
    pub schema_name: String,
    /// Name of the table this column belongs to
    pub table_name: String,
    /// Stable identifier of the containing table.
    pub table_id: i64,
    /// Column metadata
    pub column: DuckLakeTableColumn,
}

/// File metadata with its schema and table names (for bulk queries)
#[derive(Debug, Clone)]
pub struct FileWithTable {
    /// Name of the schema this file's table belongs to
    pub schema_name: String,
    /// Name of the table this file belongs to
    pub table_name: String,
    /// File metadata
    pub file: DuckLakeTableFile,
}

/// Column definition for a DuckLake table.
///
/// Built-in providers retain the reconstructed nested Arrow type and descendant
/// IDs so reads and rewrites preserve the recursive catalog representation.
#[derive(Debug, Clone, PartialEq)]
pub struct DuckLakeTableColumn {
    /// Unique identifier for this column in the catalog
    pub column_id: i64,
    /// Name of the column
    pub column_name: String,
    /// DuckLake type string (e.g., "varchar", "int64", "decimal(10,2)")
    pub column_type: String,
    /// Whether this column allows NULL values
    pub is_nullable: bool,
    pub(crate) data_type: Option<DataType>,
    pub(crate) nested_column_ids: Vec<i64>,
    /// `initial_default` of each nested node that has one, by its column id:
    /// the value a struct child takes in files written before it was added.
    pub(crate) nested_initial_defaults: HashMap<i64, String>,
    /// Value substituted for this column in files that predate it
    pub initial_default: Option<String>,
    /// Value applied when a new write omits this column
    pub default_value: Option<String>,
    /// How to interpret the stored defaults (`literal` or `expression`)
    pub default_value_type: Option<String>,
    /// SQL dialect used to encode the stored defaults
    pub default_value_dialect: Option<String>,
}

/// A positional deletion stored directly in a DuckLake metadata catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DuckLakeInlinedDelete {
    /// Catalog id of the Parquet data file containing the deleted row.
    pub data_file_id: i64,
    /// Zero-based physical row position within the Parquet data file.
    pub row_id: i64,
}

/// Every row one physical inlined-data table holds at a flush snapshot, as
/// `ducklake_flush_inlined_data` moves it to Parquet.
///
/// Official DuckLake's flush scan (`ReadAllInlinedDataForFlush`) reads every
/// row whose `begin_snapshot` is at or before the flush snapshot, deleted ones
/// included, so the written file keeps each row's history: deleted rows become
/// positions of a delete file stamped with the snapshot that deleted them.
#[derive(Debug, Clone)]
pub struct DuckLakeInlinedFlushData {
    /// The rows, ordered by `(row_id, begin_snapshot)` and decoded at
    /// [`Self::columns`]. `snapshots` holds each row's `begin_snapshot` and
    /// `end_snapshots` the snapshot that deleted it, `None` while it is live.
    pub rows: DuckLakeInlinedRows,
    /// The table's columns at the snapshot its inlined table's registered
    /// schema version began (`ducklake_inlined_data_tables.schema_version`
    /// looked up in `ducklake_schema_versions`, else the table's creation).
    /// These are the columns its Parquet file is written with, the way
    /// official DuckLake binds the table entry of the inlined table's schema
    /// version (`GetBeginSnapshotForSchemaVersion`).
    pub columns: Vec<DuckLakeTableColumn>,
    /// The snapshot `columns` were read at.
    pub columns_snapshot: i64,
}

/// One row of `ducklake_inlined_delete_<table_id>` joined to its data file and
/// that file's live delete file, as `ducklake_flush_inlined_data` reads it
/// (`FlushInlinedFileDeletions`).
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct DuckLakeInlinedFileDeleteForFlush {
    /// The Parquet data file the deleted row belongs to.
    pub data_file_id: i64,
    /// Physical row position within that data file.
    pub row_id: i64,
    /// Snapshot that recorded the deletion.
    pub begin_snapshot: i64,
    /// The data file (path relative to its table when `path_is_relative`).
    pub data_file: DuckLakeFileData,
    /// The delete file the deletions merge with, if any: its id, file and
    /// `begin_snapshot`. For a live data file, its live delete file; for a
    /// retired one, its latest delete file, ended or not.
    pub existing_delete: Option<(i64, DuckLakeFileData, i64)>,
    /// The data file's `end_snapshot`, set when the file is retired.
    pub data_file_end: Option<i64>,
    /// `existing_delete`'s `end_snapshot`.
    pub existing_delete_end: Option<i64>,
    /// The latest `end_snapshot` among the data file's other delete files.
    pub earlier_delete_end: Option<i64>,
}

/// The query behind [`MetadataProvider::get_inlined_file_deletes_for_flush`],
/// over the quoted inlined-delete table `table`. `param(n)` renders the `n`th
/// (1-based) placeholder; all [`INLINED_FILE_DELETES_FOR_FLUSH_PARAMS`] bind the
/// flush snapshot.
///
/// Columns: `file_id, row_id, begin_snapshot`, the data file's
/// `path, path_is_relative, file_size_bytes, encryption_key`, its delete file's
/// `delete_file_id, path, path_is_relative, file_size_bytes, footer_size,
/// encryption_key, begin_snapshot`, the data file's `end_snapshot`, the delete
/// file's `end_snapshot`, and the latest `end_snapshot` of the data file's other
/// delete files.
///
/// As in official, deletions of a data file retired since are read too. A live
/// data file joins its live delete file, as official does; a retired one joins
/// its latest delete file, ended or not, which official's join misses.
pub(crate) fn inlined_file_deletes_for_flush_sql(
    table: &str,
    param: impl Fn(usize) -> String,
) -> String {
    format!(
        "SELECT del.file_id, del.row_id, del.begin_snapshot,
                data.path, data.path_is_relative, data.file_size_bytes, data.encryption_key,
                ex.delete_file_id, ex.path, ex.path_is_relative, ex.file_size_bytes,
                ex.footer_size, ex.encryption_key, ex.begin_snapshot,
                data.end_snapshot, ex.end_snapshot,
                (SELECT MAX(other.end_snapshot) FROM ducklake_delete_file other
                 WHERE other.data_file_id = del.file_id
                   AND other.begin_snapshot < ex.begin_snapshot)
         FROM {table} del
         JOIN ducklake_data_file data ON data.data_file_id = del.file_id
          AND data.begin_snapshot <= {p1}
         LEFT JOIN (
           SELECT data_file_id, MAX(begin_snapshot) AS begin_snapshot
           FROM ducklake_delete_file WHERE begin_snapshot <= {p2}
           GROUP BY data_file_id
         ) latest ON latest.data_file_id = del.file_id
         LEFT JOIN ducklake_delete_file ex ON ex.data_file_id = del.file_id
          AND ex.begin_snapshot <= {p3}
          AND (
            ((data.end_snapshot IS NULL OR data.end_snapshot > {p4})
              AND (ex.end_snapshot IS NULL OR ex.end_snapshot > {p5}))
            OR (data.end_snapshot IS NOT NULL AND data.end_snapshot <= {p6}
              AND ex.begin_snapshot = latest.begin_snapshot))
         WHERE del.begin_snapshot <= {p7}",
        p1 = param(1),
        p2 = param(2),
        p3 = param(3),
        p4 = param(4),
        p5 = param(5),
        p6 = param(6),
        p7 = param(7),
    )
}

/// The placeholders of [`inlined_file_deletes_for_flush_sql`].
pub(crate) const INLINED_FILE_DELETES_FOR_FLUSH_PARAMS: usize = 7;

pub(crate) fn is_inlined_data_table(name: &str) -> bool {
    name.starts_with("ducklake_inlined_data_")
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Names of the system columns of one `ducklake_inlined_data_<table>_<version>`
/// table, which come before the table's data columns.
///
/// DuckLake 1.0 names them `row_id`, `begin_snapshot`, `end_snapshot`. DuckLake
/// 1.1 prefixes them with `_ducklake_` so data columns may use the bare names.
///
/// A new table takes the layout of the catalog version, as in DuckDB. An existing
/// table is read with its own layout, because a `1.1-dev1` catalog can hold both:
/// DuckDB renames the columns of older tables when it migrates a catalog with
/// `AUTOMATIC_MIGRATION`, and on a plain read-write attach only best-effort (a
/// read-only attach renames nothing), and a catalog can carry tables that a
/// pre-rename `1.1-dev1` writer created.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InlinedSystemColumns {
    pub(crate) row_id: &'static str,
    pub(crate) begin_snapshot: &'static str,
    pub(crate) end_snapshot: &'static str,
}

impl InlinedSystemColumns {
    /// The DuckLake 1.0 layout.
    pub(crate) const UNPREFIXED: Self = Self {
        row_id: "row_id",
        begin_snapshot: "begin_snapshot",
        end_snapshot: "end_snapshot",
    };

    /// The DuckLake 1.1 layout.
    pub(crate) const PREFIXED: Self = Self {
        row_id: "_ducklake_row_id",
        begin_snapshot: "_ducklake_begin_snapshot",
        end_snapshot: "_ducklake_end_snapshot",
    };

    /// The column-name prefix DuckLake 1.1 reserves for its own use.
    pub(crate) const RESERVED_PREFIX: &'static str = "_ducklake_";

    /// The layout of a new table in a catalog whose `ducklake_metadata` `version` is
    /// `version`: prefixed from DuckLake 1.1 on. A catalog without a version
    /// entry, as this crate initializes one, is not a 1.1 catalog.
    pub(crate) fn for_catalog_version(version: Option<&str>) -> Self {
        let release = version
            .map(|version| version.split('-').next().unwrap_or(version))
            .and_then(|release| {
                let mut parts = release.split('.').map(str::parse::<u32>);
                Some((parts.next()?.ok()?, parts.next()?.ok()?))
            });
        match release {
            Some(release) if release >= (1, 1) => Self::PREFIXED,
            _ => Self::UNPREFIXED,
        }
    }

    /// Whether a data column named `name` collides with this layout's system
    /// columns or with the internal names DuckDB uses while inlining, in which
    /// case the table's rows are not inlined.
    pub(crate) fn conflicts_with(&self, name: &str) -> bool {
        [
            self.row_id,
            self.begin_snapshot,
            self.end_snapshot,
            "_ducklake_internal_row_id",
            "_ducklake_internal_snapshot_id",
        ]
        .iter()
        .any(|reserved| name.eq_ignore_ascii_case(reserved))
    }

    /// Whether this layout's format reserves every top-level column name that
    /// starts with `_ducklake_`, at any inlining limit, as DuckLake 1.1 does.
    /// DuckLake 1.0 reserves the names of [`Self::conflicts_with`] and only
    /// while inlining is enabled.
    pub(crate) fn reserves_prefix(&self) -> bool {
        *self == Self::PREFIXED
    }

    /// Whether `name` is one official refuses to give a new top-level column
    /// in a catalog of this layout's format (`IsInlinedSystemColumn`).
    pub(crate) fn reserves(&self, name: &str) -> bool {
        if self.reserves_prefix() {
            name.get(..Self::RESERVED_PREFIX.len())
                .is_some_and(|start| start.eq_ignore_ascii_case(Self::RESERVED_PREFIX))
        } else {
            self.conflicts_with(name)
        }
    }

    /// Read the layout from an inlined data table's columns, in table order.
    ///
    /// DuckLake always creates the system columns first, so only the first three
    /// columns are compared; a data column may carry the other layout's names.
    pub(crate) fn from_columns<S: AsRef<str>>(table_name: &str, columns: &[S]) -> Result<Self> {
        let leading = columns
            .iter()
            .take(3)
            .map(AsRef::as_ref)
            .collect::<Vec<_>>();
        [Self::PREFIXED, Self::UNPREFIXED]
            .into_iter()
            .find(|layout| {
                leading.len() == 3
                    && leading[0].eq_ignore_ascii_case(layout.row_id)
                    && leading[1].eq_ignore_ascii_case(layout.begin_snapshot)
                    && leading[2].eq_ignore_ascii_case(layout.end_snapshot)
            })
            .ok_or_else(|| {
                DuckLakeError::Unsupported(format!(
                    "inlined data table '{table_name}' does not start with the DuckLake system \
                     columns (found {leading:?})"
                ))
            })
    }
}

/// The physical columns of one inlined data table.
#[derive(Debug)]
pub(crate) struct InlinedTableLayout {
    pub(crate) system: InlinedSystemColumns,
    /// Data column names, which excludes the system columns.
    pub(crate) present: HashSet<String>,
    /// Declared type of each data column, keyed by name.
    pub(crate) physical_types: HashMap<String, String>,
}

impl InlinedTableLayout {
    /// Build the layout from `(name, declared type)` pairs in table order.
    pub(crate) fn from_columns(table_name: &str, columns: Vec<(String, String)>) -> Result<Self> {
        let names = columns
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>();
        let system = InlinedSystemColumns::from_columns(table_name, &names)?;
        let physical_types = columns.into_iter().skip(3).collect::<HashMap<_, _>>();
        Ok(Self {
            system,
            present: physical_types.keys().cloned().collect(),
            physical_types,
        })
    }
}

pub(crate) const INLINED_DATA_REMEDIATION: &str =
    "flush inlined data to Parquet (or disable data inlining at write time)";

/// Return the specification-defined physical table name for a table's inlined
/// Parquet-row deletions.
///
/// External metadata providers can use this helper to implement
/// [`MetadataProvider::get_inlined_deletes`] without duplicating identifier
/// validation.
pub fn inlined_delete_table_name(table_id: i64) -> Result<String> {
    if table_id < 0 {
        return Err(crate::DuckLakeError::InvalidConfig(format!(
            "DuckLake table id must be non-negative, was {table_id}"
        )));
    }
    Ok(format!("ducklake_inlined_delete_{table_id}"))
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum InlinedDataBackend {
    #[cfg_attr(not(feature = "metadata-postgres"), allow(dead_code))]
    Postgres,
    #[cfg_attr(not(feature = "metadata-mysql"), allow(dead_code))]
    MySql,
}

/// The SQL that reads the inlined column `ident` as text: `physical_type` is
/// its declared type in the inlined data table, when known.
pub(crate) fn inlined_text_projection(
    backend: InlinedDataBackend,
    column: &DuckLakeTableColumn,
    data_type: &arrow::datatypes::DataType,
    ident: &str,
    physical_type: Option<&str>,
) -> String {
    use arrow::datatypes::DataType;

    match backend {
        InlinedDataBackend::Postgres => match data_type {
            DataType::FixedSizeBinary(_)
                if column.column_type.trim().eq_ignore_ascii_case("uuid") =>
            {
                format!("CAST({ident} AS TEXT)")
            },
            DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_) => format!("encode({ident}, 'hex')"),
            // Strings are stored as `BYTEA` (PostgreSQL text holds no NUL);
            // a `TIMETZ` is a native `TIME WITH TIME ZONE`, or `BYTEA` in a
            // table an earlier release created.
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                if physical_type.map_or_else(
                    || {
                        matches!(
                            column.column_type.trim().to_ascii_lowercase().as_str(),
                            "varchar" | "text" | "string" | "json"
                        )
                    },
                    |physical| physical.trim().eq_ignore_ascii_case("bytea"),
                ) =>
            {
                format!("convert_from({ident}, 'UTF8')")
            },
            _ => format!("CAST({ident} AS TEXT)"),
        },
        InlinedDataBackend::MySql => match data_type {
            // MySQL's text of a `FLOAT` keeps six significant digits; through
            // `DOUBLE` it keeps every digit of the stored value.
            DataType::Float32 => {
                format!("CAST(CAST({ident} AS DOUBLE) AS CHAR CHARACTER SET utf8mb4)")
            },
            DataType::FixedSizeBinary(_)
                if column.column_type.trim().eq_ignore_ascii_case("uuid") =>
            {
                format!("CAST({ident} AS CHAR CHARACTER SET utf8mb4)")
            },
            DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_) => format!("HEX({ident})"),
            _ => format!("CAST({ident} AS CHAR CHARACTER SET utf8mb4)"),
        },
    }
}

pub(crate) fn build_inlined_batch(
    schema: SchemaRef,
    columns: &[DuckLakeTableColumn],
    rows: &[Vec<ScalarValue>],
) -> Result<RecordBatch> {
    if rows.iter().any(|row| row.len() != columns.len()) {
        return Err(crate::DuckLakeError::Internal(
            "inlined data row does not match the catalog column count".to_string(),
        ));
    }
    let arrays = (0..columns.len())
        .map(|index| ScalarValue::iter_to_array(rows.iter().map(|row| row[index].clone())))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(RecordBatch::try_new(schema, arrays)?)
}

/// Whether a `changes_made` token of `kind` names a schema, view or macro by
/// its id rather than a table: official draws those ids from the table id
/// sequence, but not every catalog this crate writes does, so such a token
/// may carry a table's id.
pub(crate) fn change_kind_names_other_object(kind: &str) -> bool {
    [
        "dropped_schema",
        "dropped_view",
        "altered_view",
        "dropped_scalar_macro",
        "dropped_table_macro",
    ]
    .iter()
    .any(|other| kind.trim().eq_ignore_ascii_case(other))
}

pub(crate) fn snapshot_change_tokens(changes: &str) -> impl Iterator<Item = &str> {
    let mut quoted = false;
    changes.split(move |character| {
        if character == '"' {
            quoted = !quoted;
        }
        character == ',' && !quoted
    })
}

#[cfg(test)]
pub(crate) fn parse_inlined_rows(
    schema: SchemaRef,
    columns: &[DuckLakeTableColumn],
    rows: Vec<Vec<Option<String>>>,
) -> Result<RecordBatch> {
    parse_inlined_rows_with_present(schema, columns, rows, None)
}

pub(crate) fn parse_inlined_rows_with_present(
    schema: SchemaRef,
    columns: &[DuckLakeTableColumn],
    rows: Vec<Vec<Option<String>>>,
    present: Option<&HashSet<String>>,
) -> Result<RecordBatch> {
    let rows = rows
        .into_iter()
        .map(|row| {
            if row.len() != columns.len() {
                return Err(crate::DuckLakeError::Internal(
                    "inlined data row does not match the catalog column count".to_string(),
                ));
            }
            row.into_iter()
                .enumerate()
                .map(|(index, value)| {
                    let field = schema.field(index);
                    if present.is_some_and(|present| {
                        !present.contains(columns[index].column_name.as_str())
                    }) {
                        return inlined_missing_scalar(&columns[index], field.data_type());
                    }
                    match value {
                        Some(value) => crate::types::parse_ducklake_scalar(
                            &value,
                            field.data_type(),
                        )
                        .ok_or_else(|| {
                            crate::DuckLakeError::Unsupported(format!(
                                "inlined data for column '{}' cannot decode value '{}' as {}; \
                                 {INLINED_DATA_REMEDIATION}",
                                columns[index].column_name,
                                value,
                                field.data_type()
                            ))
                        }),
                        None => Ok(ScalarValue::try_from(field.data_type())?),
                    }
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    build_inlined_batch(schema, columns, &rows)
}

pub(crate) fn inlined_missing_scalar(
    column: &DuckLakeTableColumn,
    data_type: &DataType,
) -> Result<ScalarValue> {
    let Some(value) = column
        .initial_default
        .as_deref()
        .filter(|value| !value.eq_ignore_ascii_case("NULL"))
    else {
        return Ok(ScalarValue::try_from(data_type)?);
    };
    crate::types::parse_ducklake_default_scalar(value, data_type).ok_or_else(|| {
        crate::DuckLakeError::InvalidConfig(format!(
            "Cannot decode initial_default '{value}' for inlined column '{}' as {data_type}",
            column.column_name,
        ))
    })
}

/// One row from `ducklake_column`, including its place in the nested field tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuckLakeTableField {
    pub column_id: i64,
    pub column_name: String,
    pub column_type: String,
    pub is_nullable: bool,
    pub parent_column: Option<i64>,
}

impl DuckLakeTableField {
    pub fn top_level(column: DuckLakeTableColumn) -> Self {
        Self {
            column_id: column.column_id,
            column_name: column.column_name,
            column_type: column.column_type,
            is_nullable: column.is_nullable,
            parent_column: None,
        }
    }

    pub fn column(&self) -> DuckLakeTableColumn {
        DuckLakeTableColumn::new(
            self.column_id,
            self.column_name.clone(),
            self.column_type.clone(),
            self.is_nullable,
        )
    }
}

/// A flattened row from `ducklake_name_mapping`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuckLakeNameMappingEntry {
    pub column_id: i64,
    pub source_name: String,
    pub target_field_id: i64,
    pub parent_column: Option<i64>,
    pub is_partition: bool,
}

/// One `ducklake_column_mapping` and all of its name-mapping rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuckLakeNameMapping {
    pub mapping_id: i64,
    pub table_id: i64,
    pub mapping_type: String,
    pub entries: Vec<DuckLakeNameMappingEntry>,
}

/// One physical inlined-data table's visible rows with their stable row ids.
#[derive(Debug, Clone)]
pub struct DuckLakeInlinedData {
    /// Catalog physical table that owns the rows.
    pub table_name: String,
    /// Stable DuckLake row ids, aligned with `batch` rows.
    pub row_ids: Vec<i64>,
    /// Snapshot that introduced each row, aligned with `batch` rows.
    pub begin_snapshots: Vec<i64>,
    /// Physical table columns in catalog order.
    pub batch: arrow::record_batch::RecordBatch,
}

/// Which row versions [`MetadataProvider::read_inlined_rows`] selects from a
/// table's `ducklake_inlined_data_<table_id>_<schema_version>` tables.
///
/// Every inlined row version carries `begin_snapshot` (the snapshot that wrote
/// it) and `end_snapshot` (the snapshot that deleted or superseded it, NULL while
/// live), so one predicate per variant selects a scan, the insert side of a change
/// feed, its delete side, or what a flush moves. A DuckLake 1.1 table names these
/// columns `_ducklake_begin_snapshot` / `_ducklake_end_snapshot`; the predicate
/// uses each table's own names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InlinedRowSelection {
    /// Row versions visible at the snapshot: `begin_snapshot <= s` and
    /// (`end_snapshot` NULL or `s < end_snapshot`). Each row reports its
    /// `begin_snapshot`.
    VisibleAt(i64),
    /// Row versions written in the inclusive window: `start <= begin_snapshot <=
    /// end`, whether or not they were deleted later. Each row reports its
    /// `begin_snapshot`.
    InsertedBetween {
        start: i64,
        end: i64,
    },
    /// Row versions deleted or superseded in the inclusive window: `start <=
    /// end_snapshot <= end`. Each row reports its `end_snapshot`.
    DeletedBetween {
        start: i64,
        end: i64,
    },
    /// Every row version written at or before the snapshot, deleted ones
    /// included: `begin_snapshot <= s`, the rows official DuckLake's flush scan
    /// (`ReadAllInlinedDataForFlush`) moves to Parquet. Each row reports its
    /// `begin_snapshot`.
    WrittenUpTo(i64),
}

impl InlinedRowSelection {
    /// The physical column each selected row reports as its snapshot.
    pub(crate) fn snapshot_column(&self, system: &InlinedSystemColumns) -> &'static str {
        match self {
            Self::DeletedBetween {
                ..
            } => system.end_snapshot,
            Self::VisibleAt(_)
            | Self::InsertedBetween {
                ..
            }
            | Self::WrittenUpTo(_) => system.begin_snapshot,
        }
    }

    /// The selection as a predicate over two placeholders, bound to
    /// [`Self::bounds`] in order.
    pub(crate) fn predicate(
        &self,
        system: &InlinedSystemColumns,
        first: &str,
        second: &str,
    ) -> String {
        let begin = system.begin_snapshot;
        let end = system.end_snapshot;
        match self {
            Self::VisibleAt(_) => {
                format!("{first} >= {begin} AND ({second} < {end} OR {end} IS NULL)")
            },
            Self::InsertedBetween {
                ..
            } => format!("{begin} >= {first} AND {begin} <= {second}"),
            Self::DeletedBetween {
                ..
            } => format!("{end} >= {first} AND {end} <= {second}"),
            // The second placeholder repeats the bound so every variant binds two.
            Self::WrittenUpTo(_) => format!("{begin} <= {first} AND {begin} <= {second}"),
        }
    }

    /// The two values the placeholders of [`Self::predicate`] bind to.
    pub(crate) fn bounds(&self) -> (i64, i64) {
        match *self {
            Self::VisibleAt(snapshot) | Self::WrittenUpTo(snapshot) => (snapshot, snapshot),
            Self::InsertedBetween {
                start,
                end,
            }
            | Self::DeletedBetween {
                start,
                end,
            } => (start, end),
        }
    }

    /// The system columns every backend selects before the data columns, in
    /// order: row id, the reported snapshot, and `end_snapshot`.
    pub(crate) fn system_select(&self, system: &InlinedSystemColumns) -> [&'static str; 3] {
        [system.row_id, self.snapshot_column(system), system.end_snapshot]
    }
}

/// Where a paged read of inlined row versions
/// ([`MetadataProvider::read_inlined_rows_page`]) resumes: after the row
/// version `(snapshot_id, row_id)` of the physical inlined-data table
/// `table_name`, in the order such a read returns them.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct InlinedRowsAfter {
    /// The physical inlined-data table of the last row version read.
    pub table_name: String,
    /// That version's reported snapshot (see [`DuckLakeInlinedRows::snapshots`]).
    pub snapshot_id: i64,
    /// That version's row id.
    pub row_id: i64,
}

impl InlinedRowsAfter {
    pub fn new(table_name: impl Into<String>, snapshot_id: i64, row_id: i64) -> Self {
        Self {
            table_name: table_name.into(),
            snapshot_id,
            row_id,
        }
    }

    /// The position after the last row version of `rows`, the last entry of a
    /// page; `None` when it holds none.
    pub fn after_last(rows: &[DuckLakeInlinedRows]) -> Option<Self> {
        let last = rows.iter().rev().find(|rows| !rows.row_ids.is_empty())?;
        Some(Self::new(
            last.table_name.clone(),
            *last.snapshots.last()?,
            *last.row_ids.last()?,
        ))
    }
}

/// One page of a paged inlined-row read in one physical table: the versions
/// after `after` (`(reported snapshot, row id)`), at most `limit` of them (all
/// of them when `None`), in that order. See
/// [`MetadataProvider::read_inlined_rows_page`].
#[cfg(any(feature = "metadata-postgres", feature = "metadata-sqlite"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct InlinedPageBound {
    pub(crate) after: Option<(i64, i64)>,
    pub(crate) limit: Option<usize>,
}

#[cfg(any(feature = "metadata-postgres", feature = "metadata-sqlite"))]
impl InlinedPageBound {
    /// The keyset conjunct, ` AND (snapshot, row_id) > (first, second)`, or
    /// nothing on the first page.
    pub(crate) fn predicate(
        &self,
        system: &InlinedSystemColumns,
        selection: InlinedRowSelection,
        first: &str,
        second: &str,
    ) -> String {
        match self.after {
            Some(_) => format!(
                " AND ({}, {}) > ({first}, {second})",
                selection.snapshot_column(system),
                system.row_id
            ),
            None => String::new(),
        }
    }

    /// The order a page is read in: the keyset's.
    pub(crate) fn order_by(
        &self,
        system: &InlinedSystemColumns,
        selection: InlinedRowSelection,
    ) -> String {
        format!("{}, {}", selection.snapshot_column(system), system.row_id)
    }

    /// The limit, as a SQL bind value; `None` when the read has none.
    pub(crate) fn limit_value(&self) -> Option<i64> {
        self.limit
            .map(|limit| i64::try_from(limit).unwrap_or(i64::MAX))
    }

    /// The bound of a page of at most `limit` versions, `remaining` of which
    /// are left to read; no limit when `limit` is `usize::MAX`, which reads
    /// the rest of the selection in one statement.
    pub(crate) fn new(after: Option<(i64, i64)>, limit: usize, remaining: usize) -> Self {
        Self {
            after,
            limit: (limit != usize::MAX).then_some(remaining),
        }
    }
}

/// A physical table of a paged inlined-row read: its name, what the caller
/// carries with it, and the keyset it is read after.
#[cfg(any(feature = "metadata-postgres", feature = "metadata-sqlite"))]
pub(crate) type InlinedPageTable<T> = (String, T, Option<(i64, i64)>);

/// Split a paged inlined-row read over `tables` (each a physical table's name
/// and whatever the caller carries with it): the tables in name order, each
/// with the page bound to read it with, from the table `after` names on. The
/// caller reads them in turn, lowering `limit` by what each returned, and stops
/// at zero.
#[cfg(any(feature = "metadata-postgres", feature = "metadata-sqlite"))]
pub(crate) fn inlined_page_tables<T>(
    mut tables: Vec<(String, T)>,
    after: Option<&InlinedRowsAfter>,
) -> Vec<InlinedPageTable<T>> {
    tables.sort_by(|a, b| a.0.cmp(&b.0));
    tables
        .into_iter()
        .filter_map(|(name, extra)| match after {
            None => Some((name, extra, None)),
            Some(after) => match name.as_str().cmp(after.table_name.as_str()) {
                std::cmp::Ordering::Less => None,
                std::cmp::Ordering::Equal => {
                    Some((name, extra, Some((after.snapshot_id, after.row_id))))
                },
                std::cmp::Ordering::Greater => Some((name, extra, None)),
            },
        })
        .collect()
}

/// How many data file ids one statement of
/// [`MetadataProvider::get_data_file_column_statistics`] binds.
pub(crate) const FILE_STATISTICS_ID_CHUNK: usize = 500;

/// Number of columns [`InlinedRowSelection::system_select`] puts before the
/// data columns of an inlined-row query.
pub(crate) const INLINED_SYSTEM_SELECT_WIDTH: usize = 3;

/// What a backend's inlined-row read serves, which fixes its row order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InlinedReadShape {
    /// A table scan: rows in row-id order.
    Scan,
    /// Mutation planning: rows in write order.
    Mutation,
    /// A `rowid` scan or change feed: rows by snapshot.
    Changes,
    /// A flush: rows by `(row_id, begin_snapshot)` as official's flush scan
    /// orders them.
    Flush,
}

impl InlinedReadShape {
    pub(crate) fn order_by(
        &self,
        system: &InlinedSystemColumns,
        selection: InlinedRowSelection,
    ) -> String {
        let row_id = system.row_id;
        let begin = system.begin_snapshot;
        match self {
            Self::Scan => row_id.to_string(),
            Self::Mutation => format!("{begin}, {row_id}"),
            Self::Changes => format!("{}, {row_id}", selection.snapshot_column(system)),
            Self::Flush => format!("{row_id}, {begin}"),
        }
    }
}

impl From<DuckLakeInlinedRows> for DuckLakeInlinedData {
    fn from(rows: DuckLakeInlinedRows) -> Self {
        Self {
            table_name: rows.table_name,
            row_ids: rows.row_ids,
            begin_snapshots: rows.snapshots,
            batch: rows.batch,
        }
    }
}

/// Row versions read from one physical inlined-data table by
/// [`MetadataProvider::read_inlined_rows`].
#[derive(Debug, Clone)]
pub struct DuckLakeInlinedRows {
    /// Catalog physical table that owns the rows.
    pub table_name: String,
    /// Stable DuckLake row ids, aligned with `batch` rows.
    pub row_ids: Vec<i64>,
    /// Each row's snapshot, aligned with `batch` rows: its `end_snapshot` for
    /// [`InlinedRowSelection::DeletedBetween`], else its `begin_snapshot`.
    pub snapshots: Vec<i64>,
    /// Each row's `end_snapshot`, aligned with `batch` rows; `None` while the
    /// row is live.
    pub end_snapshots: Vec<Option<i64>>,
    /// The rows under the requested columns, resolved by column id against the
    /// schema version the physical table was written with.
    pub batch: RecordBatch,
    /// The catalog's next data file id, read no later than these rows: a data
    /// file committed after the read has an id at least this. `None` when the
    /// provider does not read it.
    ///
    /// A flush deletes the rows it moves from the inlined table and registers
    /// the files that now hold them from the rows' own snapshots, so a scan
    /// that reads the inlined rows and the file listing in separate statements
    /// can see the moved rows in both. Read the rows first, then list the
    /// files: a listed file at or above this id was committed since, and the
    /// scan reads both again, as official DuckLake does. The built-in
    /// providers read it in the statement that lists the inlined-data tables.
    pub next_file_id: Option<i64>,
}

/// The catalog's next data file id, as a scalar subquery: one past the largest
/// committed data file id (see [`DuckLakeInlinedRows::next_file_id`]).
///
/// A data file committed after this read has an id at least this, because
/// every writer allocates its file ids inside the commit that registers them,
/// from an allocator past every committed id, while holding the lock that
/// orders its catalog's commits: SQLite's write lock, the counter row lock of
/// MySQL and of PostgreSQL's snapshot id, the catalog row lock of the
/// multicatalog layout, the DuckDB writer's connection, and for official
/// DuckLake the snapshot row a commit inserts. No id is reserved below a
/// committed one, so the ids commit in order.
///
/// Official DuckLake reads its snapshot's `next_file_id` counter instead. The
/// largest committed id is never above that counter, so a scan that compares
/// against it misses nothing the counter would catch, and it is also correct
/// where a writer allocates from a sequence or from a `ducklake_metadata`
/// counter. A sequence's current value would not do: it counts reservations
/// not yet committed, which can then commit below it.
///
/// A catalog that holds several catalogs with their own commit order (the
/// multicatalog layout) reads it per table instead
/// ([`next_table_file_id_sql`]).
pub(crate) const SQL_NEXT_FILE_ID: &str =
    "(SELECT COALESCE(MAX(data_file_id), -1) + 1 FROM ducklake_data_file)";

/// [`SQL_NEXT_FILE_ID`] over the data files of the table `table_id` names, a
/// placeholder or a column: a data file of that table committed after this
/// read has an id at least this.
pub(crate) fn next_table_file_id_sql(table_id: &str) -> String {
    format!(
        "(SELECT COALESCE(MAX(data_file_id), -1) + 1 FROM ducklake_data_file \
         WHERE table_id = {table_id})"
    )
}

/// One inlined deletion of a Parquet-resident row
/// (`ducklake_inlined_delete_<table_id>`), with the data file it applies to.
/// Returned by [`MetadataProvider::get_inlined_file_deletes_between`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct InlinedFileDeleteChange {
    /// Catalog id of the data file holding the deleted row.
    pub data_file_id: i64,
    pub data_file_path: String,
    pub data_file_path_is_relative: bool,
    pub data_file_size_bytes: i64,
    pub data_file_footer_size: Option<i64>,
    /// NULL for files that embed their row ids.
    pub data_row_id_start: Option<i64>,
    pub data_record_count: i64,
    pub data_mapping_id: Option<i64>,
    /// Zero-based physical position of the deleted row in the data file.
    pub position: i64,
    /// The snapshot that deleted the row.
    pub snapshot_id: i64,
}

/// SQL listing the inlined deletions of Parquet-resident rows made in a
/// change-feed window, each with its data file. Three placeholders, bound in
/// order to `table_id, start, end`. `file_ids`, when given, restricts them to
/// some data files: a condition on `file_id`, such as `IN (1, 2)` (see
/// [`sql_id_list`]) or `= ANY($4::bigint[])`.
pub(crate) fn inlined_file_deletes_between_sql(
    inlined_delete_table: &str,
    placeholders: [&str; 3],
    file_ids: Option<&str>,
) -> String {
    let [table_id, start, end] = placeholders;
    let file_ids = file_ids.map_or_else(String::new, |ids| format!(" AND i.file_id {ids}"));
    format!(
        "SELECT d.data_file_id, d.path, d.path_is_relative, d.file_size_bytes, d.footer_size, \
                d.row_id_start, d.record_count, d.mapping_id, i.row_id, i.begin_snapshot \
         FROM {inlined_delete_table} i \
         JOIN ducklake_data_file d ON d.data_file_id = i.file_id \
         WHERE d.table_id = {table_id} \
           AND i.begin_snapshot >= {start} \
           AND i.begin_snapshot <= {end}{file_ids} \
         ORDER BY d.data_file_id, i.row_id"
    )
}

/// `ids` as the list of an SQL `IN`: `(1, 2)`. Ids are `i64`, so writing
/// them into the SQL adds no bind parameter and needs no quoting.
pub(crate) fn sql_id_list(ids: &[i64]) -> String {
    let ids: Vec<String> = ids.iter().map(i64::to_string).collect();
    format!("IN ({})", ids.join(", "))
}

/// What a catalog's `ducklake_schema_versions` ledger records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(any(feature = "metadata-duckdb", feature = "metadata-postgres")), allow(dead_code))]
pub(crate) enum SchemaVersionLedger {
    /// One row per table and schema version (`table_id`, DuckLake 0.4 on).
    PerTable,
    /// One row per catalog-wide schema version (before `table_id`).
    Global,
    /// No ledger table.
    Absent,
}

/// How [`inlined_version_snapshot_sql`] finds the schema version an inlined
/// data table was registered for: from the catalog's ledger, and, in a
/// multi-catalog PostgreSQL store (`catalog_scoped`), among its own catalog's
/// snapshots only, since each catalog numbers its schema versions itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InlinedVersionLookup {
    pub(crate) ledger: SchemaVersionLedger,
    pub(crate) catalog_scoped: bool,
    /// Whether the catalog's SQL reads `\` in a quoted string as an escape
    /// (MySQL), so a table name is written as a [`text_literal`] that means
    /// the same in either mode.
    pub(crate) backslash_escapes: bool,
}

impl From<SchemaVersionLedger> for InlinedVersionLookup {
    fn from(ledger: SchemaVersionLedger) -> Self {
        Self {
            ledger,
            catalog_scoped: false,
            backslash_escapes: false,
        }
    }
}

/// `text` as an SQL string literal: quoted, its quotes doubled. Where the
/// catalog's SQL reads `\` as an escape (`backslash_escapes`, MySQL unless
/// `NO_BACKSLASH_ESCAPES` is set), text holding one is written as a
/// hexadecimal `utf8mb4` literal instead, which means the same in either
/// mode.
pub(crate) fn text_literal(text: &str, backslash_escapes: bool) -> String {
    if backslash_escapes && text.contains('\\') {
        let hex: String = text.bytes().map(|byte| format!("{byte:02X}")).collect();
        return format!("_utf8mb4 X'{hex}'");
    }
    format!("'{}'", text.replace('\'', "''"))
}

/// SQL scalar expression for the snapshot at which the schema version the
/// inlined data table `inlined_data_table` was registered for began, as
/// official's `GetBeginSnapshotForSchemaVersion` finds it: the table's
/// `ducklake_inlined_data_tables.schema_version` looked up in
/// `ducklake_schema_versions`.
///
/// When the ledger has no row for it (a table never altered, a catalog
/// upgraded from before `ducklake_schema_versions.table_id`, or one without
/// the ledger), official falls back to the table's own `begin_snapshot`
/// (`GetBeginSnapshotForTable`), but binds through its schema cache, keyed by
/// schema version: a scan of a snapshot of that version reads the version's
/// columns, and only an uncached older version reads the table's first
/// columns, which its inlined table may not hold. This reads the version's
/// columns always: the first snapshot of the table's life with that
/// `schema_version`, else the table's `begin_snapshot`.
pub(crate) fn inlined_version_snapshot_sql(
    inlined_data_table: &str,
    lookup: impl Into<InlinedVersionLookup>,
) -> String {
    let InlinedVersionLookup {
        ledger,
        catalog_scoped,
        backslash_escapes,
    } = lookup.into();
    let name = text_literal(inlined_data_table, backslash_escapes);
    // The snapshots a schema version of the table's catalog is looked up
    // among, when other catalogs' snapshots share the store.
    let catalog_snapshots = |column: &str| {
        if catalog_scoped {
            format!(
                " AND {column} IN (\
                   SELECT m.snapshot_id FROM ducklake_catalog_snapshot_map m \
                   JOIN ducklake_catalog_schema_map cs ON cs.catalog_id = m.catalog_id \
                   JOIN ducklake_table ct ON ct.schema_id = cs.schema_id \
                   JOIN ducklake_inlined_data_tables cr ON cr.table_id = ct.table_id \
                   WHERE cr.table_name = {name})"
            )
        } else {
            String::new()
        }
    };
    let table_begin = format!(
        "(SELECT MIN(t.begin_snapshot) \
          FROM ducklake_table t \
          JOIN ducklake_inlined_data_tables r ON r.table_id = t.table_id \
          WHERE r.table_name = {name})"
    );
    let version_begin = format!(
        "(SELECT MIN(s.snapshot_id) \
          FROM ducklake_snapshot s \
          JOIN ducklake_inlined_data_tables r ON s.schema_version = r.schema_version \
          WHERE r.table_name = {name} AND s.snapshot_id >= {table_begin}{scope})",
        scope = catalog_snapshots("s.snapshot_id"),
    );
    let ledger_join = match ledger {
        SchemaVersionLedger::PerTable => {
            "sv.table_id = r.table_id AND sv.schema_version = r.schema_version".to_string()
        },
        SchemaVersionLedger::Global => format!(
            "sv.schema_version = r.schema_version{}",
            catalog_snapshots("sv.begin_snapshot")
        ),
        SchemaVersionLedger::Absent => {
            return format!("COALESCE({version_begin}, {table_begin})");
        },
    };
    format!(
        "COALESCE(\
           (SELECT MIN(sv.begin_snapshot) \
            FROM ducklake_inlined_data_tables r \
            JOIN ducklake_schema_versions sv ON {ledger_join} \
            WHERE r.table_name = {name}), \
           {version_begin}, \
           {table_begin})"
    )
}

/// SQL listing the columns (`column_id`, `column_name`, `column_type`,
/// `parent_column`) of the schema version the physical inlined data table
/// `inlined_data_table` was registered for, at the snapshot
/// [`inlined_version_snapshot_sql`] finds, as official binds the table entry
/// of that version. One placeholder: the table id.
pub(crate) fn inlined_version_columns_sql(
    inlined_data_table: &str,
    ledger: impl Into<InlinedVersionLookup>,
    table_id: &str,
) -> String {
    format!(
        "SELECT c.column_id, c.column_name, c.column_type, c.parent_column \
         FROM ducklake_column c \
         CROSS JOIN (SELECT {version} AS version_snapshot) v \
         WHERE c.table_id = {table_id} \
           AND v.version_snapshot >= c.begin_snapshot \
           AND (c.end_snapshot IS NULL OR v.version_snapshot < c.end_snapshot) \
         ORDER BY c.column_order",
        version = inlined_version_snapshot_sql(inlined_data_table, ledger),
    )
}

/// One row of [`inlined_version_columns_sql`]: `(column_id, column_name,
/// column_type, parent_column)` of a column, nested ones included, as the
/// schema version an inlined-data table was written with had it.
pub(crate) type InlinedVersionColumn = (i64, String, String, Option<i64>);

/// Where each requested column lives in one physical inlined-data table.
///
/// The table's columns carry the names of the schema version it was written
/// with, so a column renamed since then is found under its old name, and one
/// dropped and re-added under the same name is a different column there — it
/// resolves by column id, never by name. A column the version did not have is
/// absent and reads as its `initial_default`.
///
/// A nested column holds values of the shape it had in that version, so a
/// struct field added, renamed or dropped since then (at any depth) differs
/// from the current shape: such a column is decoded with its version's type
/// ([`Self::decode_columns`]) and rebuilt in the current one by nested column
/// id ([`Self::adapt`]), as official DuckLake reads each inlined table with its
/// own schema version's types.
#[derive(Debug, Clone)]
pub(crate) struct InlinedColumnMapping {
    physical: Vec<Option<String>>,
    /// Per requested column, the column as its table's schema version had it,
    /// when it is nested and its shape differs from the current one.
    version: Vec<Option<DuckLakeTableColumn>>,
}

impl InlinedColumnMapping {
    /// Resolve `columns` against a table whose physical columns are
    /// `physical_names`, written under `version_columns` (`column_id`,
    /// `column_name`). An empty `version_columns` — a table with no rows to
    /// read — falls back to matching by name.
    pub(crate) fn resolve(
        columns: &[DuckLakeTableColumn],
        version_columns: &[InlinedVersionColumn],
        physical_names: &HashSet<String>,
    ) -> Result<Self> {
        let by_id: HashMap<i64, &str> = version_columns
            .iter()
            .filter(|(_, _, _, parent)| parent.is_none())
            .map(|(id, name, _, _)| (*id, name.as_str()))
            .collect();
        let physical = columns
            .iter()
            .map(|column| {
                let name = if version_columns.is_empty() {
                    Some(column.column_name.as_str())
                } else {
                    by_id.get(&column.column_id).copied()
                };
                name.filter(|name| physical_names.contains(*name))
                    .map(str::to_string)
            })
            .collect::<Vec<_>>();
        let nested = |column: &DuckLakeTableColumn| {
            column
                .data_type()
                .is_ok_and(|data_type| data_type.is_nested())
        };
        let mut version = vec![None; columns.len()];
        if columns
            .iter()
            .zip(&physical)
            .any(|(column, physical)| physical.is_some() && nested(column))
        {
            let shapes: HashMap<i64, DuckLakeTableColumn> = reconstruct_columns(
                version_columns
                    .iter()
                    .map(|(id, name, column_type, parent)| {
                        (
                            DuckLakeTableColumn::new(*id, name.clone(), column_type.clone(), true),
                            *parent,
                        )
                    })
                    .collect(),
            )?
            .into_iter()
            .map(|column| (column.column_id, column))
            .collect();
            for (index, column) in columns.iter().enumerate() {
                if physical[index].is_none()
                    || !nested(column)
                    || column.nested_column_ids.is_empty()
                {
                    continue;
                }
                let Some(shape) = shapes.get(&column.column_id).cloned() else {
                    continue;
                };
                let (read, target) = (shape.data_type()?, column.data_type()?);
                if read.is_nested()
                    && !crate::nested_inline::same_nested_shape(
                        &read,
                        &shape.nested_column_ids,
                        &target,
                        &column.nested_column_ids,
                    )
                {
                    version[index] = Some(shape);
                }
            }
        }
        Ok(Self {
            physical,
            version,
        })
    }

    /// `columns` as the inlined table holds them: each nested column whose
    /// shape changed since takes its version's type, so the backend decodes
    /// the stored values against the fields they were written with.
    pub(crate) fn decode_columns(
        &self,
        columns: &[DuckLakeTableColumn],
    ) -> Vec<DuckLakeTableColumn> {
        columns
            .iter()
            .zip(&self.version)
            .map(|(column, version)| {
                let mut column = column.clone();
                if let Some(version) = version {
                    column.column_type = version.column_type.clone();
                    column.data_type = version.data_type.clone();
                    column.nested_column_ids = version.nested_column_ids.clone();
                }
                column
            })
            .collect()
    }

    /// `batch`, decoded under [`Self::decode_columns`], rebuilt as `schema`,
    /// the current shape of `columns`.
    pub(crate) fn adapt(
        &self,
        batch: RecordBatch,
        schema: SchemaRef,
        columns: &[DuckLakeTableColumn],
    ) -> Result<RecordBatch> {
        if self.version.iter().all(Option::is_none) {
            return Ok(batch);
        }
        let read_schema = batch.schema();
        let arrays = batch
            .columns()
            .iter()
            .enumerate()
            .map(|(index, array)| match &self.version[index] {
                None => Ok(Arc::clone(array)),
                Some(version) => crate::nested_inline::adapt_nested_array(
                    array,
                    read_schema.field(index).data_type(),
                    &version.nested_column_ids,
                    schema.field(index).data_type(),
                    &columns[index].nested_column_ids,
                    &columns[index].nested_initial_defaults,
                ),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(RecordBatch::try_new(schema, arrays)?)
    }

    /// The physical column holding `columns[index]`, if the table has it.
    pub(crate) fn physical(&self, index: usize) -> Option<&str> {
        self.physical[index].as_deref()
    }

    /// The catalog names of the columns the table holds — the set the inlined
    /// decoders treat as present when each physical column is selected under its
    /// catalog name.
    pub(crate) fn present(&self, columns: &[DuckLakeTableColumn]) -> HashSet<String> {
        columns
            .iter()
            .zip(&self.physical)
            .filter(|(_, physical)| physical.is_some())
            .map(|(column, _)| column.column_name.clone())
            .collect()
    }

    /// `filter` over the table's physical column names, and the schema to
    /// render it against. Terms on a column the table does not hold are dropped
    /// (an `OR` containing one is dropped whole), so the pushed filter never
    /// excludes a row the original could keep.
    pub(crate) fn physical_filter(
        &self,
        columns: &[DuckLakeTableColumn],
        schema: &arrow::datatypes::Schema,
        filter: &InlinedFilter,
    ) -> Option<(InlinedFilter, arrow::datatypes::Schema)> {
        let renames: HashMap<&str, &str> = columns
            .iter()
            .zip(&self.physical)
            .filter_map(|(column, physical)| {
                physical
                    .as_deref()
                    .map(|physical| (column.column_name.as_str(), physical))
            })
            .collect();
        let filter =
            filter.rename_columns(&|name| renames.get(name).map(|name| (*name).to_string()))?;
        let fields: Vec<Field> = schema
            .fields()
            .iter()
            .filter_map(|field| {
                renames
                    .get(field.name().as_str())
                    .map(|physical| field.as_ref().clone().with_name(*physical))
            })
            .collect();
        Some((filter, arrow::datatypes::Schema::new(fields)))
    }
}

/// Decode the rows of [`inlined_file_deletes_between_sql`] already read into
/// `(data_file_id, path, path_is_relative, file_size_bytes, footer_size,
/// row_id_start, record_count, mapping_id, row_id, begin_snapshot)` tuples.
pub(crate) type InlinedFileDeleteRow = (
    i64,
    String,
    bool,
    i64,
    Option<i64>,
    Option<i64>,
    i64,
    Option<i64>,
    i64,
    i64,
);

pub(crate) fn inlined_file_delete_change(row: InlinedFileDeleteRow) -> InlinedFileDeleteChange {
    let (
        data_file_id,
        data_file_path,
        data_file_path_is_relative,
        data_file_size_bytes,
        data_file_footer_size,
        data_row_id_start,
        data_record_count,
        data_mapping_id,
        position,
        snapshot_id,
    ) = row;
    InlinedFileDeleteChange {
        data_file_id,
        data_file_path,
        data_file_path_is_relative,
        data_file_size_bytes,
        data_file_footer_size,
        data_row_id_start,
        data_record_count,
        data_mapping_id,
        position,
        snapshot_id,
    }
}

/// Whether the snapshot ledger records an inlined change of `table_id` in the
/// inclusive window. Providers that cannot list snapshot changes report none.
fn ledger_records_inlined_change(
    provider: &(impl MetadataProvider + ?Sized),
    table_id: i64,
    start_snapshot: i64,
    end_snapshot: i64,
    kinds: &[&str],
) -> Result<bool> {
    let changes = match provider.list_snapshot_changes() {
        Ok(changes) => changes,
        Err(DuckLakeError::Unsupported(_)) => return Ok(false),
        Err(e) => return Err(e),
    };
    let tokens = kinds
        .iter()
        .map(|kind| format!("{kind}:{table_id}"))
        .collect::<Vec<_>>();
    Ok(changes.iter().any(|change| {
        change.snapshot_id >= start_snapshot
            && change.snapshot_id <= end_snapshot
            && change.changes_made.as_deref().is_some_and(|changes| {
                snapshot_change_tokens(changes)
                    .any(|token| tokens.iter().any(|expected| token == expected))
            })
    }))
}

fn unsupported_inlined_changes() -> DuckLakeError {
    DuckLakeError::Unsupported(
        "this metadata provider does not read inlined rows for change feeds; \
         use Parquet writes for change-feed tables"
            .to_string(),
    )
}

impl DuckLakeTableColumn {
    pub fn new(
        column_id: i64,
        column_name: String,
        column_type: String,
        is_nullable: bool,
    ) -> Self {
        Self {
            column_id,
            column_name,
            column_type,
            is_nullable,
            data_type: None,
            nested_column_ids: Vec::new(),
            nested_initial_defaults: HashMap::new(),
            initial_default: None,
            default_value: None,
            default_value_type: None,
            default_value_dialect: None,
        }
    }

    pub(crate) fn data_type(&self) -> Result<DataType> {
        match &self.data_type {
            Some(data_type) => Ok(data_type.clone()),
            None => ducklake_to_arrow_type(&self.column_type),
        }
    }

    /// Attach the default metadata stored in `ducklake_column`.
    pub(crate) fn with_defaults(
        mut self,
        initial_default: Option<String>,
        default_value: Option<String>,
        default_value_type: Option<String>,
        default_value_dialect: Option<String>,
    ) -> Self {
        self.initial_default = initial_default;
        // DuckLake stores a missing operational default as the string sentinel `NULL`
        self.default_value = default_value.filter(|value| value != "NULL");
        self.default_value_type = default_value_type;
        self.default_value_dialect = default_value_dialect;
        self
    }
}

/// Reconstruct nested Arrow types from DuckLake's recursive column rows.
pub fn reconstruct_columns(
    rows: Vec<(DuckLakeTableColumn, Option<i64>)>,
) -> Result<Vec<DuckLakeTableColumn>> {
    let id_to_index: HashMap<i64, usize> = rows
        .iter()
        .enumerate()
        .map(|(index, (column, _))| (column.column_id, index))
        .collect();
    if id_to_index.len() != rows.len() {
        return Err(crate::DuckLakeError::InvalidConfig(
            "DuckLake column metadata contains duplicate column ids".into(),
        ));
    }
    let mut children: HashMap<i64, Vec<usize>> = HashMap::new();
    for (index, (_, parent_id)) in rows.iter().enumerate() {
        if let Some(parent_id) = parent_id {
            if !id_to_index.contains_key(parent_id) {
                return Err(crate::DuckLakeError::InvalidConfig(format!(
                    "Nested column {} references missing parent column {parent_id}",
                    rows[index].0.column_id
                )));
            }
            children.entry(*parent_id).or_default().push(index);
        }
    }

    fn build_type(
        index: usize,
        rows: &[(DuckLakeTableColumn, Option<i64>)],
        children: &HashMap<i64, Vec<usize>>,
        visiting: &mut HashSet<i64>,
    ) -> Result<DataType> {
        let column = &rows[index].0;
        if visiting.len() >= crate::types::MAX_NESTED_TYPE_DEPTH {
            return Err(crate::DuckLakeError::InvalidConfig(format!(
                "Nested column metadata exceeds maximum depth {}",
                crate::types::MAX_NESTED_TYPE_DEPTH
            )));
        }
        if !visiting.insert(column.column_id) {
            return Err(crate::DuckLakeError::InvalidConfig(format!(
                "Nested column cycle includes column {}",
                column.column_id
            )));
        }
        let child_indices = children
            .get(&column.column_id)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let data_type = match column.column_type.to_ascii_lowercase().as_str() {
            "list" => {
                let [child_index] = child_indices else {
                    return Err(crate::DuckLakeError::InvalidConfig(format!(
                        "List column '{}' must have exactly one child",
                        column.column_name
                    )));
                };
                let child = &rows[*child_index].0;
                DataType::List(Arc::new(Field::new(
                    "item",
                    build_type(*child_index, rows, children, visiting)?,
                    child.is_nullable,
                )))
            },
            "struct" => {
                let fields = child_indices
                    .iter()
                    .map(|child_index| {
                        let child = &rows[*child_index].0;
                        Ok(Arc::new(Field::new(
                            &child.column_name,
                            build_type(*child_index, rows, children, visiting)?,
                            child.is_nullable,
                        )))
                    })
                    .collect::<Result<Vec<_>>>()?;
                DataType::Struct(fields.into())
            },
            "map" => {
                let [key_index, value_index] = child_indices else {
                    return Err(crate::DuckLakeError::InvalidConfig(format!(
                        "Map column '{}' must have key and value children",
                        column.column_name
                    )));
                };
                let key = &rows[*key_index].0;
                let value = &rows[*value_index].0;
                if key.column_name != "key" || value.column_name != "value" {
                    return Err(crate::DuckLakeError::InvalidConfig(format!(
                        "Map column '{}' children must be named key then value",
                        column.column_name
                    )));
                }
                let entries = DataType::Struct(
                    vec![
                        Arc::new(Field::new(
                            "key",
                            build_type(*key_index, rows, children, visiting)?,
                            false,
                        )),
                        Arc::new(Field::new(
                            "value",
                            build_type(*value_index, rows, children, visiting)?,
                            value.is_nullable,
                        )),
                    ]
                    .into(),
                );
                DataType::Map(Arc::new(Field::new("entries", entries, false)), false)
            },
            _ if child_indices.is_empty() => ducklake_to_arrow_type(&column.column_type)?,
            _ => {
                return Err(crate::DuckLakeError::InvalidConfig(format!(
                    "Non-nested column '{}' has child columns",
                    column.column_name
                )));
            },
        };
        visiting.remove(&column.column_id);
        Ok(data_type)
    }

    let mut result = Vec::new();
    for (index, (column, parent_id)) in rows.iter().enumerate() {
        if parent_id.is_some() {
            continue;
        }
        let mut column = column.clone();
        let data_type = build_type(index, &rows, &children, &mut HashSet::new())?;
        column.column_type = reconstructed_column_type(&column.column_type, &data_type)?;
        column.data_type = Some(data_type);
        fn collect_ids(
            column_id: i64,
            rows: &[(DuckLakeTableColumn, Option<i64>)],
            children: &HashMap<i64, Vec<usize>>,
            ids: &mut Vec<i64>,
            initial_defaults: &mut HashMap<i64, String>,
        ) {
            if let Some(child_indices) = children.get(&column_id) {
                for child_index in child_indices {
                    let child = &rows[*child_index].0;
                    ids.push(child.column_id);
                    if let Some(initial_default) = &child.initial_default {
                        initial_defaults.insert(child.column_id, initial_default.clone());
                    }
                    collect_ids(child.column_id, rows, children, ids, initial_defaults);
                }
            }
        }
        collect_ids(
            column.column_id,
            &rows,
            &children,
            &mut column.nested_column_ids,
            &mut column.nested_initial_defaults,
        );
        result.push(column);
    }
    let reconstructed_count = result
        .iter()
        .map(|column| 1 + column.nested_column_ids.len())
        .sum::<usize>();
    if reconstructed_count != rows.len() {
        return Err(crate::DuckLakeError::InvalidConfig(
            "DuckLake column metadata contains a parent cycle or unreachable nested column".into(),
        ));
    }
    Ok(result)
}

fn reconstructed_column_type(catalog_type: &str, data_type: &DataType) -> Result<String> {
    let normalized = catalog_type.trim().to_ascii_lowercase();
    let preserves_logical_name = matches!(data_type, DataType::Binary)
        || matches!(data_type, DataType::Utf8View)
            && !matches!(normalized.as_str(), "varchar" | "text" | "string");
    if preserves_logical_name {
        Ok(catalog_type.to_string())
    } else {
        arrow_to_ducklake_type(data_type)
    }
}

/// Same as [`reconstruct_columns`] but for [`ColumnWithTable`] rows.
pub fn reconstruct_columns_with_table(
    rows: Vec<(ColumnWithTable, Option<i64>)>,
) -> Result<Vec<ColumnWithTable>> {
    type ColumnRowsByTable = HashMap<(String, String), Vec<(DuckLakeTableColumn, Option<i64>)>>;
    let mut grouped = ColumnRowsByTable::new();
    let mut order = Vec::new();
    for (entry, parent_id) in rows {
        let key = (entry.schema_name, entry.table_name);
        if !grouped.contains_key(&key) {
            order.push((key.clone(), entry.table_id));
        }
        grouped
            .entry(key)
            .or_default()
            .push((entry.column, parent_id));
    }

    let mut result = Vec::new();
    for ((schema_name, table_name), table_id) in order {
        let columns = reconstruct_columns(
            grouped
                .remove(&(schema_name.clone(), table_name.clone()))
                .unwrap_or_default(),
        )?;
        result.extend(columns.into_iter().map(|column| ColumnWithTable {
            schema_name: schema_name.clone(),
            table_name: table_name.clone(),
            table_id,
            column,
        }));
    }
    Ok(result)
}

/// Metadata for a data file or delete file in DuckLake
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct DuckLakeFileData {
    /// Path to the file (may be relative or absolute)
    pub path: String,
    /// Whether the path is relative to the table's path
    pub path_is_relative: bool,
    /// Encryption key for the file (used for Parquet Modular Encryption)
    pub encryption_key: Option<String>,
    /// Size of the file in bytes
    pub file_size_bytes: i64,
    /// Size of the Parquet footer in bytes (optional optimization hint)
    pub footer_size: Option<i64>,
    /// Name mapping used to adapt this data file's physical columns.
    /// Delete files do not use column mappings.
    pub mapping_id: Option<i64>,
}

impl DuckLakeFileData {
    pub fn new(path: String, path_is_relative: bool, file_size_bytes: i64) -> Self {
        Self {
            path,
            path_is_relative,
            encryption_key: None,
            file_size_bytes,
            footer_size: None,
            mapping_id: None,
        }
    }
}

/// Represents a data file and its associated delete file (if any) for a DuckLake table
#[derive(Debug, Clone)]
pub struct DuckLakeTableFile {
    /// Catalog `data_file_id` — the identity a positional-delete write targets
    /// (`MetadataWriter::set_delete_file`). Needed by the mutation path; the read
    /// path ignores it.
    pub data_file_id: i64,
    /// Metadata for the data file
    pub file: DuckLakeFileData,
    /// Catalog `delete_file_id` of the currently-live delete file for this data
    /// file, or `None` if none is live. The compare-and-swap `expected_prev`
    /// when superseding it with a cumulative delete file.
    pub delete_file_id: Option<i64>,
    /// Optional associated delete file containing deleted row positions
    pub delete_file: Option<DuckLakeFileData>,
    /// Starting row ID for this file. Combined with each row's position in the
    /// file, this gives a globally unique `rowid` (DuckLake row lineage).
    /// `None` for files where the metadata column is unset (e.g. older catalogs).
    pub row_id_start: Option<i64>,
    /// Snapshot ID when this file was created (reserved for future use)
    pub snapshot_id: Option<i64>,
    /// The file's own `begin_snapshot` (origin snapshot). Distinct from
    /// `snapshot_id` (the QUERIED snapshot). Compaction uses it as each row's
    /// origin for the merged partial file's per-row `_ducklake_internal_snapshot_id`
    /// column and `partial_max`. `None` when the provider does not surface it.
    pub begin_snapshot: Option<i64>,
    /// The catalog `schema_version` in effect at `begin_snapshot`. Compaction
    /// merges only files sharing one schema version (never across a DDL
    /// boundary). `None` when the provider does not surface it.
    pub schema_version: Option<i64>,
    /// `partial_max` from `ducklake_data_file`: for a merged **partial data
    /// file**, the maximum origin snapshot id among its rows (their per-row
    /// origin is embedded in the `_ducklake_internal_snapshot_id` column).
    /// `None` for ordinary files. When reading at a snapshot below this, the
    /// read path drops the file's rows whose embedded origin exceeds the read
    /// snapshot (per-row time-travel visibility).
    pub partial_max: Option<i64>,
    /// Total rows in this file (`record_count` from the catalog), before any
    /// delete files are applied. Used for synthetic `rowid` generation.
    pub max_row_count: Option<i64>,
    /// Number of rows removed by the associated `delete_file` visible at the
    /// queried snapshot (`delete_count` from `ducklake_delete_file`). `None`
    /// when there is no visible delete file. Net live rows for this file are
    /// `max_row_count - delete_count`.
    pub delete_count: Option<i64>,
    /// `partition_id` from `ducklake_data_file`: the partition spec generation
    /// this file was written under, or `None` for a file of an unpartitioned
    /// table (or a catalog without partition support). Used to associate the
    /// file with a [`crate::partition::PartitionSpec`] and by the write path's
    /// GC / conflict checks.
    pub partition_id: Option<i64>,
    /// The file's partition values, one per partition key, as `(partition_key_index,
    /// value)` where `value` is the DuckDB-canonical VARCHAR every row in the file
    /// shares for that key (`None` == SQL NULL). Populated only on the read/planning
    /// path (`get_table_file_metadata_page`); left empty by `get_table_files_for_select`
    /// (the write/delete path does not need it). Drives partition pruning.
    pub partition_values: Vec<(i32, Option<String>)>,
}

/// Statistics cached for a table in the DuckLake catalog.
///
/// `table` and `columns` describe the current table generation. Per-file
/// statistics are filtered to the data files visible at the requested
/// snapshot so callers can also use them for time-travel scans.
#[derive(Debug, Clone, Default)]
pub struct DuckLakeStatistics {
    pub table: Option<DuckLakeTableStatistics>,
    pub columns: Vec<DuckLakeTableColumnStatistics>,
    pub files: Vec<DuckLakeFileColumnStatistics>,
}

/// A row from `ducklake_table_stats`.
#[derive(Debug, Clone)]
pub struct DuckLakeTableStatistics {
    pub record_count: Option<i64>,
    pub file_size_bytes: Option<i64>,
}

/// A row from `ducklake_table_column_stats` containing the fields DataFusion
/// can represent in [`datafusion::common::ColumnStatistics`].
#[derive(Debug, Clone)]
pub struct DuckLakeTableColumnStatistics {
    pub column_id: i64,
    pub contains_null: Option<bool>,
    pub min_value: Option<String>,
    pub max_value: Option<String>,
    /// Tri-state NaN flag for float columns: `Some(false)` = known NaN-free,
    /// `Some(true)` = contains NaN, `None` = unknown (e.g. register-by-reference
    /// loads, where the parquet footer carries no NaN signal). Stored min/max
    /// exclude NaN, and DataFusion orders floats with `total_cmp`, which is
    /// signed on NaN: positive NaN sorts above every value and negative NaN
    /// below every value, `-Infinity` included. Since this flag does not record
    /// the sign, **neither** bound is trustworthy unless it is `Some(false)` —
    /// see `float_bound_is_usable` in `table.rs`.
    pub contains_nan: Option<bool>,
    /// Sum of compressed bytes reported by every visible file for this column.
    /// Built-in providers leave it `None`: summing it reads every file's
    /// statistics.
    pub column_size_bytes: Option<i64>,
    /// Whether no delete file of the table is live at the requested snapshot.
    ///
    /// This does not make the table-wide bounds exact: they only widen while
    /// the table's files stay live, so an inlined deletion can leave them wider
    /// than the live rows. [`DuckLakeTable`](crate::DuckLakeTable) reports them as
    /// inexact.
    pub bounds_are_exact: bool,
}

/// A row from `ducklake_file_column_stats` containing the fields DataFusion
/// can represent in [`datafusion::common::ColumnStatistics`].
#[derive(Debug, Clone)]
pub struct DuckLakeFileColumnStatistics {
    pub data_file_id: i64,
    pub column_id: i64,
    pub column_size_bytes: Option<i64>,
    pub value_count: Option<i64>,
    pub null_count: Option<i64>,
    pub min_value: Option<String>,
    pub max_value: Option<String>,
    /// Tri-state NaN flag; see [`DuckLakeTableColumnStatistics::contains_nan`].
    pub contains_nan: Option<bool>,
}

/// One visible data file and its catalog column statistics.
///
/// Table scans consume these records in bounded pages so selective predicates
/// can discard files without first materializing the table's full file set.
#[derive(Debug, Clone)]
pub struct DuckLakeFileMetadata {
    pub file: DuckLakeTableFile,
    pub column_statistics: Vec<DuckLakeFileColumnStatistics>,
}

/// Maximum number of file metadata records retained by the planning iterator.
///
/// This keeps planning memory bounded while avoiding tens of thousands of
/// catalog round trips for million-file tables.
pub const FILE_METADATA_BATCH_SIZE: usize = 4_096;

impl DuckLakeTableFile {
    pub fn new(file: DuckLakeFileData) -> Self {
        Self {
            // A bare file with no catalog context: `data_file_id` is unset (0)
            // and there is no associated delete file. Not for the mutation path,
            // which reads files (with real ids) via `get_table_files_for_select`.
            data_file_id: 0,
            file,
            delete_file_id: None,
            delete_file: None,
            row_id_start: None,
            snapshot_id: None,
            begin_snapshot: None,
            schema_version: None,
            partial_max: None,
            max_row_count: None,
            delete_count: None,
            partition_id: None,
            partition_values: Vec::new(),
        }
    }
}

// Change tracking structures for table_changes (CDC) functionality

#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct DataFileChange {
    pub begin_snapshot: i64,
    pub path: String,
    pub path_is_relative: bool,
    pub file_size_bytes: i64,
    pub footer_size: Option<i64>,
    pub encryption_key: Option<String>,
    /// Name mapping used to adapt the data file's physical columns.
    pub mapping_id: Option<i64>,
    /// First rowid assigned to this file (`row_id_start` in the catalog), or
    /// `None` when the catalog does not carry one (e.g. an embedded-rowid
    /// compaction/rewrite output, or an older catalog). Required only to
    /// synthesize a plain insert's rowid (`row_id_start + physical_position`);
    /// files with an embedded rowid do not need it.
    pub row_id_start: Option<i64>,
    /// For a compaction-merged partial file: the maximum origin snapshot id of
    /// its rows (`partial_max` in the catalog). `Some` means the file spans
    /// snapshots `begin_snapshot..=partial_max` and each row's snapshot must be
    /// read from the embedded `_ducklake_internal_snapshot_id` column, with
    /// rows outside the query window filtered out. `None` for ordinary files
    /// (all rows belong to `begin_snapshot`).
    pub partial_max: Option<i64>,
    /// The file's catalog id (`data_file_id`), or `None` when the provider
    /// does not report it. A change feed looks up the file's column
    /// statistics by it ([`MetadataProvider::get_data_file_column_statistics`])
    /// to skip files a filter cannot match; without it every file is read.
    pub data_file_id: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct DeleteFileChange {
    /* -------- Data file being affected -------- */
    /// Catalog id of the data file.
    pub data_file_id: i64,
    pub data_file_path: String,
    pub data_file_path_is_relative: bool,
    pub data_file_size_bytes: i64,
    // Nullable in `ducklake_data_file` (mirrors `DataFileChange::footer_size`);
    // a data file registered without a footer-size hint has NULL here.
    pub data_file_footer_size: Option<i64>,
    // Nullable (mirrors `DataFileChange::row_id_start`): NULL for embedded-rowid
    // rewrite/compaction outputs. Required only when a deleted row's rowid must
    // be synthesized as `row_id_start + position` (i.e. the source file has no
    // embedded rowid).
    pub data_row_id_start: Option<i64>,
    pub data_record_count: i64,
    pub data_mapping_id: Option<i64>,

    /* -------- Delete file added at this snapshot (None for full file deletes) -------- */
    pub current_delete_path: Option<String>,
    pub current_delete_path_is_relative: Option<bool>,
    pub current_delete_file_size_bytes: Option<i64>,
    pub current_delete_footer_size: Option<i64>,

    /* -------- Delete file replaced (if any) -------- */
    pub previous_delete_path: Option<String>,
    pub previous_delete_path_is_relative: Option<bool>,
    pub previous_delete_file_size_bytes: Option<i64>,
    pub previous_delete_footer_size: Option<i64>,

    /* -------- Snapshot where change occurred -------- */
    pub snapshot_id: i64,
}

#[derive(Debug)]
pub(crate) struct MetadataSetting {
    pub key: String,
    pub value: String,
    pub scope: Option<String>,
    pub scope_id: Option<i64>,
}

pub(crate) fn resolve_metadata_settings(
    rows: Vec<MetadataSetting>,
    schema_id: Option<i64>,
    table_id: Option<i64>,
) -> Result<HashMap<String, String>> {
    let mut global = HashMap::new();
    let mut schema = HashMap::new();
    let mut table = HashMap::new();

    for row in rows {
        match row.scope.as_deref() {
            None => {
                global.insert(row.key, row.value);
            },
            Some("schema") if row.scope_id.is_none() => {
                return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                    "ducklake_metadata schema setting '{}' has no scope_id",
                    row.key
                )));
            },
            Some("schema") if row.scope_id == schema_id => {
                schema.insert(row.key, row.value);
            },
            Some("table") if row.scope_id.is_none() => {
                return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                    "ducklake_metadata table setting '{}' has no scope_id",
                    row.key
                )));
            },
            Some("table") if row.scope_id == table_id => {
                table.insert(row.key, row.value);
            },
            Some("schema") | Some("table") => {},
            Some(scope) => {
                return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                    "Unsupported ducklake_metadata scope '{scope}'; expected schema or table"
                )));
            },
        }
    }

    global.extend(schema);
    global.extend(table);
    Ok(global)
}

pub trait MetadataProvider: Send + Sync + std::fmt::Debug {
    /// Get the current snapshot ID (dynamic, not cached)
    fn get_current_snapshot(&self) -> Result<i64>;

    /// Get the data path from catalog metadata (not snapshot-dependent)
    fn get_data_path(&self) -> Result<String>;

    /// Resolve catalog settings for an optional schema and table. Implementations
    /// apply DuckLake's per-key precedence: Table, then Schema, then Global.
    /// External providers default to no stored settings.
    fn get_metadata_settings(
        &self,
        _schema_id: Option<i64>,
        _table_id: Option<i64>,
    ) -> Result<HashMap<String, String>> {
        Ok(HashMap::new())
    }

    /// List all snapshots in the catalog
    fn list_snapshots(&self) -> Result<Vec<SnapshotMetadata>>;

    /// List snapshot change-ledger entries in snapshot order.
    fn list_snapshot_changes(&self) -> Result<Vec<SnapshotChangeMetadata>> {
        Err(DuckLakeError::Unsupported(
            "snapshot change metadata is not supported by this backend".to_string(),
        ))
    }

    /// `(snapshot_id, changes_made)` of the snapshots after `after_snapshot`,
    /// through `through_snapshot`, whose `changes_made` may name table
    /// `table_id` (a token ending in `:<table_id>`, or a longer id sharing that
    /// prefix) or is not recorded, in snapshot order. Read by
    /// [`crate::change_detection::table_data_changes`].
    ///
    /// Default: [`Self::list_snapshot_changes`], filtered here. The built-in
    /// providers filter in the catalog query instead.
    fn list_table_snapshot_changes(
        &self,
        table_id: i64,
        after_snapshot: i64,
        through_snapshot: i64,
    ) -> Result<Vec<(i64, Option<String>)>> {
        let needle = format!(":{table_id}");
        Ok(self
            .list_snapshot_changes()?
            .into_iter()
            .filter(|row| row.snapshot_id > after_snapshot && row.snapshot_id <= through_snapshot)
            .filter(|row| {
                row.changes_made
                    .as_deref()
                    .is_none_or(|changes| changes.contains(&needle))
            })
            .map(|row| (row.snapshot_id, row.changes_made))
            .collect())
    }

    /// The ids of this catalog's snapshots from `from_snapshot` through
    /// `through_snapshot`, ascending. Change detection reads them to find
    /// snapshots expired from a window, whose ledger rows are gone.
    ///
    /// Default: [`Self::list_snapshots`], filtered here. The built-in
    /// providers read only the range.
    fn snapshot_ids_between(&self, from_snapshot: i64, through_snapshot: i64) -> Result<Vec<i64>> {
        Ok(self
            .list_snapshots()?
            .into_iter()
            .map(|snapshot| snapshot.snapshot_id)
            .filter(|id| *id >= from_snapshot && *id <= through_snapshot)
            .collect())
    }

    /// Whether this catalog numbers its snapshots consecutively from `0`, as
    /// official DuckLake and the single-catalog writers do, so a missing id
    /// is an expired snapshot. A multi-catalog store shares one id sequence
    /// among its catalogs and answers `false`.
    ///
    /// A provider that wraps another must forward this. The default `true` is
    /// the conservative answer: a shared sequence read as consecutive shows
    /// gaps that are not expirations, so change detection reports a change it
    /// cannot rule out, never misses one.
    fn snapshot_ids_are_consecutive(&self) -> bool {
        true
    }

    /// The newest snapshot id of this catalog's id sequence. On a catalog
    /// whose ids are consecutive that is its current snapshot, the default. A
    /// multi-catalog store, whose catalogs share one sequence, returns the
    /// newest snapshot of any of its catalogs. A change feed on such a store
    /// refuses a version past it.
    ///
    /// A provider that wraps another must forward this.
    fn newest_snapshot_id(&self) -> Result<i64> {
        self.get_current_snapshot()
    }

    /// The first snapshot of table `table_id`: the earliest `begin_snapshot`
    /// of its `ducklake_table` rows, or `None` when it has none. Change
    /// detection reads it on a catalog whose snapshot ids are not consecutive
    /// ([`Self::snapshot_ids_are_consecutive`]), where a gap in the ids is
    /// not an expiration: a table created at a snapshot since expired lost
    /// the history before the first snapshot that survives it.
    ///
    /// Default: `None`. A provider answering `false` to
    /// [`Self::snapshot_ids_are_consecutive`] implements it, and one that
    /// wraps another forwards it.
    fn table_first_snapshot(&self, _table_id: i64) -> Result<Option<i64>> {
        Ok(None)
    }

    /// Find the first snapshot with live data files whose `commit_extra_info`
    /// equals or contains `needle`.
    ///
    /// `commit_extra_info` is opaque to DuckLake; the caller owns its format
    /// and supplies the exact needle to match (including any delimiters its
    /// own convention uses to make substring matches unambiguous).
    fn find_snapshot_by_commit_extra_info(&self, _needle: &str) -> Result<Option<i64>> {
        Err(DuckLakeError::Unsupported(
            "commit metadata lookup is not supported by this backend".to_string(),
        ))
    }

    /// List schemas for a specific snapshot
    fn list_schemas(&self, snapshot_id: i64) -> Result<Vec<SchemaMetadata>>;

    /// List tables for a specific snapshot
    fn list_tables(&self, schema_id: i64, snapshot_id: i64) -> Result<Vec<TableMetadata>>;

    /// List views visible in a schema at a specific snapshot.
    fn list_views(&self, _schema_id: i64, _snapshot_id: i64) -> Result<Vec<ViewMetadata>> {
        Ok(Vec::new())
    }

    /// List macros visible in a schema at a specific snapshot.
    fn list_macros(&self, _schema_id: i64, _snapshot_id: i64) -> Result<Vec<MacroMetadata>> {
        Ok(Vec::new())
    }

    /// Get table structure (columns) visible at `snapshot_id`. Columns are
    /// snapshot-scoped (`snapshot_id >= begin_snapshot AND (snapshot_id <
    /// end_snapshot OR end_snapshot IS NULL)`), matching upstream DuckLake and
    /// the catalog's own snapshot-scoped `list_tables`/`list_schemas`. This is
    /// required for correct reads under schema evolution and to hide
    /// uncommitted/dormant column generations on the multicatalog write path.
    fn get_table_structure(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeTableColumn>>;

    /// Get the complete nested field tree visible at `snapshot_id`.
    ///
    /// External providers that only expose top-level fields retain their
    /// existing behavior through this default. Built-in providers override it
    /// with the raw `ducklake_column.parent_column` rows.
    fn get_table_fields(&self, table_id: i64, snapshot_id: i64) -> Result<Vec<DuckLakeTableField>> {
        self.get_table_structure(table_id, snapshot_id)
            .map(|columns| {
                columns
                    .into_iter()
                    .map(DuckLakeTableField::top_level)
                    .collect()
            })
    }

    /// Load a data file's `map_by_name` mapping.
    fn get_name_mapping(&self, mapping_id: i64) -> Result<DuckLakeNameMapping> {
        Err(crate::DuckLakeError::Unsupported(format!(
            "metadata provider does not support DuckLake name mapping {mapping_id}"
        )))
    }

    /// Get table files for a specific snapshot
    ///
    /// Sees only Parquet data and delete files, never inlined rows or inlined
    /// deletions. On a table with data inlining enabled, use
    /// `DuckLakeTable::keyed_mutation` (with the `write` feature), a scan, or
    /// [`DuckLakeTable::locate_rowids`](crate::DuckLakeTable::locate_rowids)
    /// instead.
    fn get_table_files_for_select(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeTableFile>>;
    //     todo: support select with file pruning

    /// Read the table's active partition spec visible at `snapshot_id`
    /// (`ducklake_partition_info` + `ducklake_partition_column`), or `None` if
    /// the table is unpartitioned or the catalog has no partition tables. Drives
    /// partition pruning together with each file's `partition_values`.
    ///
    /// The default returns `None`, so external providers and catalogs without
    /// partition support are unaffected. Built-in providers override this.
    fn get_partition_spec(
        &self,
        _table_id: i64,
        _snapshot_id: i64,
    ) -> Result<Option<crate::partition::PartitionSpec>> {
        Ok(None)
    }

    /// Read the table's active sort spec visible at `snapshot_id`
    /// (`ducklake_sort_info` + `ducklake_sort_expression`), or `None` if the table
    /// is unsorted or the catalog has no sort tables. The write path uses this to
    /// order rows within each data file; it does not affect read correctness.
    ///
    /// The default returns `None`, so external providers and catalogs without sort
    /// support are unaffected. Built-in providers override this.
    fn get_sort_spec(
        &self,
        _table_id: i64,
        _snapshot_id: i64,
    ) -> Result<Option<crate::sort::SortSpec>> {
        Ok(None)
    }

    /// Load table-, column-, and file-level statistics from the DuckLake
    /// catalog. Implementations should return unknown statistics when the
    /// optional statistics tables do not exist (for compatibility with older
    /// catalogs) rather than making the table unreadable.
    fn get_table_statistics(
        &self,
        _table_id: i64,
        _snapshot_id: i64,
    ) -> Result<DuckLakeStatistics> {
        Ok(DuckLakeStatistics::default())
    }

    /// Load only table- and table-column statistics.
    ///
    /// Built-in providers override this to avoid touching per-file statistics
    /// while constructing a [`crate::DuckLakeTable`]. The default preserves
    /// compatibility for external providers.
    fn get_table_summary_statistics(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<DuckLakeStatistics> {
        let mut statistics = self.get_table_statistics(table_id, snapshot_id)?;
        statistics.files.clear();
        Ok(statistics)
    }

    /// Load one keyset-paginated batch of visible files and their statistics.
    ///
    /// `after_data_file_id` is exclusive. Implementations must return records
    /// ordered by `data_file_id` and no more than `limit` records. Built-in SQL
    /// providers override this with bounded catalog queries; the default keeps
    /// external providers source-compatible, although it is not memory-bounded.
    fn get_table_file_metadata_page(
        &self,
        table_id: i64,
        snapshot_id: i64,
        after_data_file_id: Option<i64>,
        limit: usize,
    ) -> Result<Vec<DuckLakeFileMetadata>> {
        let mut files = self.get_table_files_for_select(table_id, snapshot_id)?;
        files.sort_by_key(|file| file.data_file_id);
        let statistics = self.get_table_statistics(table_id, snapshot_id)?.files;
        let mut by_file: HashMap<i64, Vec<DuckLakeFileColumnStatistics>> = HashMap::new();
        for statistic in statistics {
            by_file
                .entry(statistic.data_file_id)
                .or_default()
                .push(statistic);
        }
        Ok(files
            .into_iter()
            .filter(|file| after_data_file_id.is_none_or(|after| file.data_file_id > after))
            .take(limit)
            .map(|file| DuckLakeFileMetadata {
                column_statistics: by_file.remove(&file.data_file_id).unwrap_or_default(),
                file,
            })
            .collect())
    }

    /// Load one page of visible files, letting the catalog discard files whose
    /// statistics prove they cannot match `filter`.
    ///
    /// This is the DuckLake filter-pushdown mechanism: official narrows its
    /// data-file query with per-column CTEs over `ducklake_file_column_stats`
    /// rather than listing every file and pruning afterwards, so the cost of
    /// planning a selective query stops scaling with the table. See
    /// [`crate::stats_filter`], which owns the whole rewrite.
    ///
    /// `filter` is advisory in both directions. An implementation may ignore it
    /// entirely — the default does, which keeps external providers working
    /// unchanged — and one that honours it must still only ever discard files
    /// the statistics *prove* cannot match. Returning extra files is always
    /// correct; returning too few silently loses rows.
    ///
    /// Implementations must apply the filter inside the query, before `LIMIT`,
    /// keeping the `ORDER BY data_file_id` ordering and `after_data_file_id`
    /// contract of [`Self::get_table_file_metadata_page`] intact. Filtering a
    /// page *after* fetching it breaks the keyset cursor: a page whose rows all
    /// fail the filter comes back empty, which
    /// `FileMetadataPages` reads as "no files left", and every
    /// matching file beyond it is never visited.
    fn get_table_file_metadata_page_filtered(
        &self,
        table_id: i64,
        snapshot_id: i64,
        after_data_file_id: Option<i64>,
        limit: usize,
        filter: Option<&crate::stats_filter::StatsFilter>,
    ) -> Result<Vec<DuckLakeFileMetadata>> {
        let _ = filter;
        self.get_table_file_metadata_page(table_id, snapshot_id, after_data_file_id, limit)
    }

    /// The catalog column statistics (`ducklake_file_column_stats`) of the data
    /// files `data_file_ids` of `table_id`, whatever snapshots they are visible
    /// at: a change feed reads files that have since been deleted or merged
    /// away. Rows of ids that name no file, or no file of the table, are not
    /// returned; neither is any order promised.
    ///
    /// The change feeds prune the data files of their window with them: a file
    /// whose statistics prove it holds no row a filter can match is not read.
    /// Returning fewer rows (or none) only prunes less. Rows that misstate a
    /// file lose rows silently, as they would for a table scan, which prunes
    /// with the same statistics.
    ///
    /// The default returns none, which keeps external providers working
    /// unchanged and makes their feeds read every file.
    fn get_data_file_column_statistics(
        &self,
        _table_id: i64,
        _data_file_ids: &[i64],
    ) -> Result<Vec<DuckLakeFileColumnStatistics>> {
        Ok(Vec::new())
    }

    /// Read rows that DuckDB's *data-inlining* optimization stored directly in
    /// the catalog database (not in Parquet), for `table_id` visible at
    /// `snapshot_id`, materialized as Arrow batches in `columns`' physical
    /// schema (same column order as [`get_table_structure`](Self::get_table_structure)).
    ///
    /// DuckLake inlines small INSERTs into per-`(table, schema_version)` catalog
    /// tables `ducklake_inlined_data_<id>_<sv>(row_id, begin_snapshot,
    /// end_snapshot, <data cols>)`, registered in `ducklake_inlined_data_tables`.
    /// DuckLake 1.1 names the three system columns `_ducklake_row_id`,
    /// `_ducklake_begin_snapshot` and `_ducklake_end_snapshot`; an implementation
    /// reads each table by the names it has. A row is visible when `snapshot_id >= begin_snapshot AND (end_snapshot IS
    /// NULL OR snapshot_id < end_snapshot)`; a deleted inlined row simply carries
    /// `end_snapshot`, so the predicate handles inlined-row deletes.
    ///
    /// The default returns empty, so catalogs without inlined data (no
    /// `ducklake_inlined_data_tables`) and backends that don't implement this are
    /// unaffected. Implementations that return empty when the registry is absent
    /// keep older catalogs readable.
    ///
    /// NOTE: this surfaces inlined INSERT rows only. Inlined deletions of rows
    /// that live in Parquet data files (`ducklake_inlined_delete_<id>`) are a
    /// separate mechanism and are not yet applied here.
    fn get_inlined_data(
        &self,
        _table_id: i64,
        _snapshot_id: i64,
        _columns: &[DuckLakeTableColumn],
    ) -> Result<Vec<arrow::record_batch::RecordBatch>> {
        Ok(Vec::new())
    }

    /// Read visible inlined rows for a table scan with an optional conservative
    /// metadata-catalog filter.
    ///
    /// The default preserves source compatibility for external providers by
    /// delegating to [`Self::get_inlined_data`] and reporting the rows it
    /// materialized. Implementations may omit unsupported filter nodes but must
    /// never exclude a row which could satisfy the original DataFusion filter.
    fn scan_inlined_data(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
        _filter: Option<&InlinedFilter>,
    ) -> Result<InlinedDataScan> {
        Ok(InlinedDataScan::from_batches(self.get_inlined_data(
            table_id,
            snapshot_id,
            columns,
        )?))
    }

    /// [`Self::scan_inlined_data`], and the latest snapshot through which the
    /// catalog holds no inlined rows for `table_id`, if the read can tell.
    ///
    /// `Some(through)` means no inlined-data table registered for `table_id` in
    /// `ducklake_inlined_data_tables` holds a row begun at or below `through`,
    /// the lower of `snapshot_id` and the catalog's head, read in the same
    /// statement as the registry. A writer inserts inlined rows, into a table
    /// registered earlier (`CREATE TABLE` registers one before it holds a row)
    /// or in the transaction that registers it, at its commit's snapshot, and
    /// that snapshot lies above the head. So no read at `through` or an earlier
    /// snapshot can find inlined rows, and [`crate::DuckLakeTable`] skips the
    /// read on its later scans at those snapshots. Official DuckLake likewise
    /// keeps the registry with the catalog it loads once per `schema_version`.
    ///
    /// `through` never exceeds the head: `snapshot_id` can lie above it (for
    /// example from [`crate::DuckLakeCatalog::with_snapshot`]), and a later
    /// commit can then inline rows at a snapshot that such a read sees.
    ///
    /// `None` means a registered table holds such a row, the catalog has no
    /// registry yet, or the provider cannot tell.
    ///
    /// The read also reports the catalog's next data file id, read no later
    /// than the rows ([`InlinedScanRead::next_file_id`]), which a scan that
    /// lists its files after the rows checks them against (see
    /// [`DuckLakeInlinedRows::next_file_id`]).
    ///
    /// The default delegates to [`Self::scan_inlined_data`] and answers `None`
    /// to both, so a provider that does not override this one reads on every
    /// scan, and its scans do not check their listing against a flush.
    fn scan_inlined_data_noting_absence(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
        filter: Option<&InlinedFilter>,
    ) -> Result<InlinedScanRead> {
        Ok(InlinedScanRead {
            scan: self.scan_inlined_data(table_id, snapshot_id, columns, filter)?,
            ..InlinedScanRead::default()
        })
    }

    /// Read positional deletions stored in `ducklake_inlined_delete_<table_id>`
    /// that are visible at `snapshot_id`.
    ///
    /// The default keeps legacy catalogs and providers without deletion inlining
    /// source-compatible. Implementations return an empty vector when the
    /// physical table does not exist.
    fn get_inlined_deletes(
        &self,
        _table_id: i64,
        _snapshot_id: i64,
    ) -> Result<Vec<DuckLakeInlinedDelete>> {
        Ok(Vec::new())
    }

    /// The `begin_snapshot` of delete file `delete_file_id`, or `None` when the
    /// catalog has no such row. A `DELETE` or `UPDATE` that rewrites a delete
    /// file recording no per-position snapshot takes it as the snapshot of each
    /// position it carries over. The default reports the lookup as unsupported.
    fn get_delete_file_begin_snapshot(&self, _delete_file_id: i64) -> Result<Option<i64>> {
        Err(crate::DuckLakeError::Unsupported(
            "this metadata provider cannot look up a delete file's begin_snapshot".to_string(),
        ))
    }

    /// Read visible inlined rows together with their physical table and stable
    /// row ids for mutation planning. Backends that only support read-only
    /// inlined scans may keep the empty default.
    fn get_inlined_data_with_row_ids(
        &self,
        _table_id: i64,
        _snapshot_id: i64,
        _columns: &[DuckLakeTableColumn],
    ) -> Result<Vec<DuckLakeInlinedData>> {
        Ok(Vec::new())
    }

    /// Read every inlined-data table of `table_id` for a flush at
    /// `snapshot_id`: all rows with `begin_snapshot <= snapshot_id`, deleted
    /// ones included, each table decoded at the columns its rows were written
    /// with. Tables holding no such row are omitted.
    ///
    /// The default reports nothing to flush for a table without inlined rows
    /// visible at `snapshot_id` ([`Self::get_inlined_data`]), and refuses with
    /// `Unsupported` rather than skip one that has them.
    fn get_inlined_data_for_flush(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeInlinedFlushData>> {
        let columns = self.get_table_structure(table_id, snapshot_id)?;
        if self
            .get_inlined_data(table_id, snapshot_id, &columns)?
            .iter()
            .any(|batch| batch.num_rows() > 0)
        {
            return Err(DuckLakeError::Unsupported(
                "this metadata provider does not read inlined rows for a flush".to_string(),
            ));
        }
        Ok(Vec::new())
    }

    /// The smallest `begin_snapshot` among the rows of `table_id`'s
    /// inlined-data tables with `begin_snapshot <= snapshot_id`, deleted ones
    /// included: the oldest row a flush at `snapshot_id` moves. `None` when
    /// there is none.
    ///
    /// The default reads [`Self::get_inlined_data_for_flush`] (and so refuses
    /// as it does); the built-in providers ask the catalog for the minimum.
    fn oldest_inlined_row_snapshot(&self, table_id: i64, snapshot_id: i64) -> Result<Option<i64>> {
        Ok(self
            .get_inlined_data_for_flush(table_id, snapshot_id)?
            .into_iter()
            .flat_map(|data| data.rows.snapshots)
            .min())
    }

    /// Read the rows of `ducklake_inlined_delete_<table_id>` with
    /// `begin_snapshot <= snapshot_id`, each joined to its data file and the
    /// delete file its deletions merge with (see
    /// [`DuckLakeInlinedFileDeleteForFlush::existing_delete`]).
    ///
    /// The default reports nothing to flush for a table without inlined
    /// deletions of Parquet rows visible at `snapshot_id`
    /// ([`Self::get_inlined_deletes`]), and refuses with `Unsupported` rather
    /// than skip one that has them.
    fn get_inlined_file_deletes_for_flush(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeInlinedFileDeleteForFlush>> {
        if !self.get_inlined_deletes(table_id, snapshot_id)?.is_empty() {
            return Err(DuckLakeError::Unsupported(
                "this metadata provider does not read inlined deletions for a flush".to_string(),
            ));
        }
        Ok(Vec::new())
    }

    /// Read inlined row versions of `table_id` — every physical inlined-data
    /// table, one entry per table with rows — as `columns`, with each row's
    /// stable row id and snapshot. `selection` picks the versions visible at a
    /// snapshot (a `rowid` scan), those written or deleted in a window (the
    /// change feeds), or every version a flush moves.
    ///
    /// Columns resolve by column id against the schema version each physical
    /// table was written with, so a renamed column reads its old values and a
    /// column dropped and re-added under one name does not. `filter` may be
    /// applied conservatively: an implementation must never exclude a row that
    /// could satisfy it. Each entry carries the catalog's next data file id,
    /// read no later than its rows, when the provider reads it
    /// ([`DuckLakeInlinedRows::next_file_id`]).
    ///
    /// The default serves [`InlinedRowSelection::VisibleAt`] from
    /// [`Self::get_inlined_data_with_row_ids`], and refuses rather than reports
    /// nothing when the provider holds inlined rows it cannot return with row
    /// ids, or when the snapshot ledger records inlined changes in a window.
    fn read_inlined_rows(
        &self,
        table_id: i64,
        columns: &[DuckLakeTableColumn],
        selection: InlinedRowSelection,
        _filter: Option<&InlinedFilter>,
    ) -> Result<Vec<DuckLakeInlinedRows>> {
        match selection {
            InlinedRowSelection::VisibleAt(snapshot_id) => {
                let rows = self.get_inlined_data_with_row_ids(table_id, snapshot_id, columns)?;
                if rows.is_empty()
                    && self
                        .get_inlined_data(table_id, snapshot_id, columns)?
                        .iter()
                        .any(|batch| batch.num_rows() > 0)
                {
                    return Err(DuckLakeError::Unsupported(
                        "this metadata provider does not read inlined rows with their row ids"
                            .to_string(),
                    ));
                }
                Ok(rows
                    .into_iter()
                    .map(|rows| DuckLakeInlinedRows {
                        end_snapshots: vec![None; rows.row_ids.len()],
                        table_name: rows.table_name,
                        row_ids: rows.row_ids,
                        snapshots: rows.begin_snapshots,
                        batch: rows.batch,
                        next_file_id: None,
                    })
                    .collect())
            },
            InlinedRowSelection::WrittenUpTo(snapshot_id) => {
                if self
                    .get_inlined_data(table_id, snapshot_id, columns)?
                    .iter()
                    .any(|batch| batch.num_rows() > 0)
                {
                    return Err(DuckLakeError::Unsupported(
                        "this metadata provider does not read inlined rows for a flush".to_string(),
                    ));
                }
                Ok(Vec::new())
            },
            InlinedRowSelection::InsertedBetween {
                start,
                end,
            }
            | InlinedRowSelection::DeletedBetween {
                start,
                end,
            } => {
                if ledger_records_inlined_change(
                    self,
                    table_id,
                    start,
                    end,
                    &["inlined_insert", "inlined_delete"],
                )? {
                    return Err(unsupported_inlined_changes());
                }
                Ok(Vec::new())
            },
        }
    }

    /// One page of [`Self::read_inlined_rows`] for a change feed's
    /// [`InlinedRowSelection::InsertedBetween`] or
    /// [`InlinedRowSelection::DeletedBetween`]: at most `limit` row versions,
    /// those after `after` (from the start when `None`).
    ///
    /// The versions come in one total order: physical inlined-data tables by
    /// name, and each table's versions by `(reported snapshot, row id)`, a pair
    /// that names one version (a version ends only where the one superseding
    /// it begins, and a version that begins and ends in one snapshot is never
    /// written). [`InlinedRowsAfter::after_last`] of a page is where the next
    /// one starts; a page shorter than `limit` is the last.
    ///
    /// Consecutive pages are separate reads. What keeps them one state of the
    /// catalog is the caller's: the change feeds read every page of a
    /// selection inside one consistent read, the plan's or one pinned to its
    /// state ([`Self::pin_consistent_read`]), since a flush committed between
    /// two pages moves the window's row versions out of the inlined tables.
    /// Each call is a query of its own, and the inlined-data tables have no
    /// index on the order: a page scans the tables it reads whole. The change
    /// feeds read their first page with this, and the rest with one call of
    /// `limit` `usize::MAX` (no limit), or, through a read pinned by a
    /// built-in provider, from one statement per inlined table.
    ///
    /// The default reads the whole selection as the first page, ignoring
    /// `limit`, and returns nothing after it: correct, but not bounded. The
    /// built-in SQLite and PostgreSQL providers page in the catalog query.
    fn read_inlined_rows_page(
        &self,
        table_id: i64,
        columns: &[DuckLakeTableColumn],
        selection: InlinedRowSelection,
        filter: Option<&InlinedFilter>,
        after: Option<&InlinedRowsAfter>,
        limit: usize,
    ) -> Result<Vec<DuckLakeInlinedRows>> {
        let _ = limit;
        match after {
            None => self.read_inlined_rows(table_id, columns, selection, filter),
            Some(_) => Ok(Vec::new()),
        }
    }

    /// Inlined deletions of Parquet-resident rows of `table_id`
    /// (`ducklake_inlined_delete_<table_id>`) made in the inclusive window, each
    /// with the data file it applies to, ordered by data file and position.
    ///
    /// The default reports none unless the snapshot ledger records an inlined
    /// deletion in the window, which it refuses.
    fn get_inlined_file_deletes_between(
        &self,
        table_id: i64,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<InlinedFileDeleteChange>> {
        if ledger_records_inlined_change(
            self,
            table_id,
            start_snapshot,
            end_snapshot,
            &["inlined_delete"],
        )? {
            return Err(unsupported_inlined_changes());
        }
        Ok(Vec::new())
    }

    /// [`Self::get_inlined_file_deletes_between`], of the data files
    /// `data_file_ids` only: what official DuckLake reads for the data files a
    /// change feed's window retires (`file_id IN (...)`).
    ///
    /// The default filters [`Self::get_inlined_file_deletes_between`]; the
    /// crate's providers select by file in the catalog instead.
    fn get_inlined_file_deletes_of_files_between(
        &self,
        table_id: i64,
        data_file_ids: &[i64],
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<InlinedFileDeleteChange>> {
        if data_file_ids.is_empty() {
            return Ok(Vec::new());
        }
        let ids: HashSet<i64> = data_file_ids.iter().copied().collect();
        let mut changes =
            self.get_inlined_file_deletes_between(table_id, start_snapshot, end_snapshot)?;
        changes.retain(|change| ids.contains(&change.data_file_id));
        Ok(changes)
    }

    /// Net number of live rows in a table at a snapshot, accounting for delete
    /// files and inlined positions: `SUM(record_count) - SUM(delete_count) -
    /// distinct inlined positions` over the files visible at `snapshot_id`.
    /// This matches a `SELECT COUNT(*)` against the table at that snapshot
    /// without scanning any data — the counts come from catalog metadata.
    ///
    /// The default implementation derives the count from
    /// [`get_table_files_for_select`](Self::get_table_files_for_select), so it
    /// is computed from exactly the file set a scan would read and stays correct
    /// across deletes, replacements, and compaction. A file whose
    /// `max_row_count` is unset (foreign catalogs that omit `record_count`)
    /// contributes 0 and cannot be counted from metadata alone.
    fn get_table_row_count(&self, table_id: i64, snapshot_id: i64) -> Result<u64> {
        let files = self.get_table_files_for_select(table_id, snapshot_id)?;
        let visible_file_ids = files
            .iter()
            .map(|file| file.data_file_id)
            .collect::<std::collections::HashSet<_>>();
        let inlined_count = self
            .get_inlined_deletes(table_id, snapshot_id)?
            .into_iter()
            .filter(|delete| visible_file_ids.contains(&delete.data_file_id))
            .map(|delete| (delete.data_file_id, delete.row_id))
            .collect::<std::collections::HashSet<_>>()
            .len() as i64;
        let net: i64 = files
            .iter()
            .map(|f| f.max_row_count.unwrap_or(0) - f.delete_count.unwrap_or(0))
            .sum::<i64>()
            - inlined_count;
        let columns = self.get_table_structure(table_id, snapshot_id)?;
        let inlined_rows = self
            .get_inlined_data(table_id, snapshot_id, &columns)?
            .iter()
            .map(|batch| batch.num_rows() as u64)
            .sum::<u64>();
        Ok(net.max(0) as u64 + inlined_rows)
    }

    /// Read the catalog facts that
    /// [`DuckLakeTable::partition_live_row_counts`](crate::DuckLakeTable::partition_live_row_counts)
    /// counts from, at `snapshot_id`, for key `partition_key_index` of
    /// partition spec `partition_id` of `table_id` and the requested `values`.
    /// See
    /// [`PartitionCountFacts`](crate::partition_counts::PartitionCountFacts)
    /// for which files to return. Opens no data file.
    ///
    /// The facts and [`Self::get_inlined_deletes`] describe one state of the
    /// catalog only when read together inside one
    /// [`Self::begin_consistent_read`], as the table reads them; read apart, a
    /// flush committed between the two can move deletions from one to the other.
    ///
    /// The default returns `None`, which makes every value unknown, so an
    /// external provider stays source-compatible and never reports a count it
    /// did not read. A provider wrapping another delegates to it.
    fn get_partition_count_facts(
        &self,
        _table_id: i64,
        _snapshot_id: i64,
        _partition_id: i64,
        _partition_key_index: i32,
        _values: &[String],
    ) -> Result<Option<crate::partition_counts::PartitionCountFacts>> {
        Ok(None)
    }

    // Dynamic lookup methods for on-demand metadata retrieval

    /// Get schema by name for a specific snapshot
    fn get_schema_by_name(&self, name: &str, snapshot_id: i64) -> Result<Option<SchemaMetadata>>;

    /// Get table by name for a specific snapshot
    fn get_table_by_name(
        &self,
        schema_id: i64,
        name: &str,
        snapshot_id: i64,
    ) -> Result<Option<TableMetadata>>;

    /// Get a visible view by name.
    fn get_view_by_name(
        &self,
        _schema_id: i64,
        _name: &str,
        _snapshot_id: i64,
    ) -> Result<Option<ViewMetadata>> {
        Ok(None)
    }

    /// Check if table exists for a specific snapshot
    fn table_exists(&self, schema_id: i64, name: &str, snapshot_id: i64) -> Result<bool>;

    /// Return tags visible on one schema, table, view, or column.
    fn get_tags(&self, _target: TagTarget, _snapshot_id: i64) -> Result<Vec<DuckLakeTag>> {
        Ok(Vec::new())
    }

    /// Resolve a visible view ID without requiring view query support.
    fn get_view_id_by_name(
        &self,
        _schema_id: i64,
        _name: &str,
        _snapshot_id: i64,
    ) -> Result<Option<i64>> {
        Ok(None)
    }

    // Bulk query methods for information_schema

    /// List all tables across all schemas for a snapshot
    fn list_all_tables(&self, snapshot_id: i64) -> Result<Vec<TableWithSchema>>;

    /// List all views across all visible schemas for a snapshot.
    fn list_all_views(&self, snapshot_id: i64) -> Result<Vec<ViewWithSchema>> {
        let mut views = Vec::new();
        for schema in self.list_schemas(snapshot_id)? {
            views.extend(
                self.list_views(schema.schema_id, snapshot_id)?
                    .into_iter()
                    .map(|view| ViewWithSchema {
                        schema_name: schema.schema_name.clone(),
                        view,
                    }),
            );
        }
        Ok(views)
    }

    /// List all columns across all tables for a snapshot
    fn list_all_columns(&self, snapshot_id: i64) -> Result<Vec<ColumnWithTable>>;

    /// List all object tags visible at a snapshot.
    fn list_all_object_tags(&self, _snapshot_id: i64) -> Result<Vec<ObjectTag>> {
        Ok(Vec::new())
    }

    /// List all column tags visible at a snapshot.
    fn list_all_column_tags(&self, _snapshot_id: i64) -> Result<Vec<ColumnTag>> {
        Ok(Vec::new())
    }

    /// List all files across all tables for a snapshot
    fn list_all_files(&self, snapshot_id: i64) -> Result<Vec<FileWithTable>>;

    // Change tracking methods for table_changes (CDC) functionality

    /// Get data files added between two snapshots (inclusive on both ends, matching official DuckLake)
    /// Returns files where begin_snapshot >= start_snapshot AND begin_snapshot <= end_snapshot
    /// These represent INSERT changes - new rows added to the table
    fn get_data_files_added_between_snapshots(
        &self,
        table_id: i64,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<DataFileChange>>;

    /// The deletions a change feed over `start_snapshot..=end_snapshot` reads,
    /// selected as official DuckLake selects them: every delete file with
    /// `begin_snapshot <= end_snapshot` (with the latest delete file of its data
    /// file that begins before it), and every data file retired in the window
    /// (with the latest delete file of the data file that begins at or before
    /// its retirement, so a delete file the retiring snapshot wrote is
    /// subtracted from it too). The feeds leave out the retirements by a
    /// rewrite themselves.
    /// A delete file recording each row's deleting snapshot can begin before
    /// the window and still hold deletions in it; the feed windows those per
    /// row, and a delete file without them adds nothing before it begins.
    fn get_delete_files_added_between_snapshots(
        &self,
        table_id: i64,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<DeleteFileChange>>;

    /// Begin reading the catalog at one state of it: every read through the
    /// provider of the returned [`ConsistentRead`] sees the catalog as one
    /// transaction sees it, until [`ConsistentRead::end`].
    ///
    /// A scan reads its inlined deletions, its inlined rows and every page of
    /// its file listing through one, and so do the reads a mutation, a change
    /// feed or a fork plans from. Official DuckLake likewise reads all of a
    /// transaction's metadata on one connection, in one metadata transaction
    /// (`DuckLakeTransaction::GetConnection`). Separate statements can each see
    /// another commit: a merge between two listing pages lists its sources and
    /// its output both, and a flush between two reads moves rows or deletions
    /// out of both.
    ///
    /// A provider already bound to an open consistent read returns
    /// [`ConsistentRead::within`] itself, so a caller inside a read shares it.
    /// A provider bound to a read that has ended begins a new one.
    ///
    /// This API may change as the crate moves to one catalog transaction per
    /// query (#394).
    ///
    /// The default returns `None`: each read sees the catalog as of its own
    /// statement. A scan then checks its listing against the next data file id
    /// read with its inlined rows ([`DuckLakeInlinedRows::next_file_id`]) and
    /// reads both again when a flush wrote a file since, as official DuckLake
    /// does where each statement commits on its own
    /// (`DuckLakeMultiFileList::ReadCommittedFiles` under
    /// `CommitsEachStatement`). That check does not see a merge between two
    /// listing pages, nor a flush that moves only inlined deletions.
    ///
    /// # Wrapping providers
    ///
    /// A provider that wraps another (to cache reads, or to check access)
    /// keeps the default unless it forwards this call. Not forwarding keeps
    /// the default's per-statement reads. A wrapper that forwards must wrap the
    /// provider of the read it gets back, and return that, so that the reads
    /// inside the transaction still go through the wrapper; returning the
    /// inner provider's read bypasses its caching and its checks.
    /// [`MemoizedMetadataProvider`](crate::MemoizedMetadataProvider) is the
    /// model: its read's provider serves the memo and passes the rest to the
    /// wrapped provider's read.
    ///
    /// A clone of the read's provider keeps the read's transaction open (on
    /// SQLite, with its shared lock) until the last clone drops, even after
    /// [`ConsistentRead::end`]: through it, reads after `end` see the catalog
    /// as of their own statement.
    fn begin_consistent_read(&self) -> Result<Option<ConsistentRead>> {
        Ok(None)
    }

    /// Begin a consistent read, on a catalog connection of its own, that sees
    /// the catalog exactly as the open consistent read this provider is bound
    /// to sees it, and that outlives that read: it stays open until the
    /// returned read ends or its last handle drops.
    ///
    /// A change feed reads the pages of its inlined row versions after the
    /// first through one while its plan executes, so a flush that commits
    /// after planning moves no row out from under the pages, as official
    /// DuckLake reads a whole feed in one transaction.
    ///
    /// The read holds one catalog connection, inside an open transaction,
    /// from the feed's planning until its plan has executed to its last page,
    /// failed, or been dropped: a plan built and executed later, or a feed
    /// read slowly, holds it all that time. That connection counts against the
    /// pool the caller sized for its queries, and the database keeps the row
    /// versions the read shows until it ends. A server timeout on idle
    /// transactions (PostgreSQL's `idle_in_transaction_session_timeout`) that
    /// is shorter than the gap between planning and execution, or between two
    /// pages, ends the read, and the feed fails with the error.
    ///
    /// Returns `None` when this provider is not bound to an open consistent
    /// read, or cannot begin one at that state with only a read snapshot,
    /// holding nothing a writer waits on. Returns `None` as well when no
    /// catalog connection is free: the read is an optimisation, so when every
    /// connection the pool may hold is taken it does not wait for an idle
    /// one, and a busy pool never fails the query that asked. It can still
    /// wait briefly when it races another task for the pool's last free
    /// place and loses, as any acquire would. The caller then
    /// reads what it needs inside the open read. The default returns `None`.
    ///
    /// A wrapping provider forwards this as it forwards
    /// [`Self::begin_consistent_read`], wrapping the read it gets back.
    fn pin_consistent_read(&self) -> Result<Option<ConsistentRead>> {
        Ok(None)
    }
}

/// The catalog reads [`MetadataProvider::begin_consistent_read`] began: a
/// provider whose every read sees one state of the catalog, until
/// [`Self::end`].
///
/// Keep one for the catalog reads of one scan or one plan, not for execution:
/// on a backend that holds the state with a transaction, a writer can wait on
/// it (a SQLite catalog in rollback-journal mode), and the database keeps the
/// rows it shows until it ends. See
/// [`MetadataProvider::begin_consistent_read`] for wrapping providers.
///
/// This API may change as the crate moves to one catalog transaction per query
/// (#394).
#[must_use = "a consistent read holds a transaction until it ends or drops"]
pub struct ConsistentRead {
    provider: Arc<dyn MetadataProvider>,
    end: Option<Box<dyn FnOnce() -> Result<()> + Send + Sync>>,
    // How a change feed streams its inlined row versions through this read,
    // when its provider can do better than one keyset query per page.
    inlined_cursor: Option<OpenInlinedRowsCursor>,
}

/// What a change feed reads through an [`InlinedRowsCursor`]: the inlined
/// row versions of `table_id` that `selection` picks (narrowed by `filter`),
/// after `after` in the order of [`MetadataProvider::read_inlined_rows_page`],
/// `page_rows` at a time.
#[derive(Debug, Clone)]
pub(crate) struct InlinedCursorRequest {
    pub(crate) table_id: i64,
    pub(crate) columns: Arc<Vec<DuckLakeTableColumn>>,
    pub(crate) selection: InlinedRowSelection,
    pub(crate) filter: Option<InlinedFilter>,
    pub(crate) after: InlinedRowsAfter,
    pub(crate) page_rows: usize,
}

/// The pages of an [`InlinedCursorRequest`], in order.
pub(crate) trait InlinedRowsCursor: Send {
    /// The next page: `page_rows` versions, fewer only for the last page
    /// (none once every version has been read).
    fn next_page(&mut self) -> Result<Vec<DuckLakeInlinedRows>>;
}

/// Opens an [`InlinedRowsCursor`] inside a [`ConsistentRead`].
pub(crate) type OpenInlinedRowsCursor =
    Arc<dyn Fn(InlinedCursorRequest) -> Result<Box<dyn InlinedRowsCursor>> + Send + Sync>;

/// The cursor of a catalog with no inlined-data tables.
#[cfg(any(feature = "metadata-postgres", feature = "metadata-sqlite"))]
pub(crate) struct NoInlinedRows;

#[cfg(any(feature = "metadata-postgres", feature = "metadata-sqlite"))]
impl InlinedRowsCursor for NoInlinedRows {
    fn next_page(&mut self) -> Result<Vec<DuckLakeInlinedRows>> {
        Ok(Vec::new())
    }
}

/// The cursor of a read whose provider has no cursor of its own: one
/// [`MetadataProvider::read_inlined_rows_page`] per page, each resuming after
/// the last version of the page before.
struct KeysetInlinedRowsCursor {
    provider: Arc<dyn MetadataProvider>,
    request: InlinedCursorRequest,
    // Where the next page starts; `None` once the last page was read.
    after: Option<InlinedRowsAfter>,
}

impl InlinedRowsCursor for KeysetInlinedRowsCursor {
    fn next_page(&mut self) -> Result<Vec<DuckLakeInlinedRows>> {
        let Some(after) = self.after.take() else {
            return Ok(Vec::new());
        };
        let request = &self.request;
        let rows = self.provider.read_inlined_rows_page(
            request.table_id,
            &request.columns,
            request.selection,
            request.filter.as_ref(),
            Some(&after),
            request.page_rows,
        )?;
        let read: usize = rows.iter().map(|rows| rows.row_ids.len()).sum();
        if read >= request.page_rows {
            self.after = InlinedRowsAfter::after_last(&rows);
        }
        Ok(rows)
    }
}

impl ConsistentRead {
    /// A read through `provider`, which [`Self::end`] ends by calling `end`.
    ///
    /// A read dropped without [`Self::end`] drops `end` uncalled, so a provider
    /// must also release what the read holds when its last handle drops.
    pub fn new(
        provider: Arc<dyn MetadataProvider>,
        end: impl FnOnce() -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        Self {
            provider,
            end: Some(Box::new(end)),
            inlined_cursor: None,
        }
    }

    /// A read through `provider`, which is already bound to a consistent read
    /// that someone else ends. [`Self::end`] ends nothing.
    pub fn within(provider: Arc<dyn MetadataProvider>) -> Self {
        Self {
            provider,
            end: None,
            inlined_cursor: None,
        }
    }

    /// The provider every read of this one goes through.
    pub fn provider(&self) -> &Arc<dyn MetadataProvider> {
        &self.provider
    }

    /// This read, streaming a change feed's inlined row versions with `open`
    /// rather than with one keyset query per page.
    #[cfg_attr(
        not(any(feature = "metadata-postgres", feature = "metadata-sqlite")),
        allow(dead_code)
    )]
    pub(crate) fn with_inlined_cursor(mut self, open: OpenInlinedRowsCursor) -> Self {
        self.inlined_cursor = Some(open);
        self
    }

    /// How this read streams inlined row versions, for a read that wraps it.
    pub(crate) fn inlined_cursor(&self) -> Option<&OpenInlinedRowsCursor> {
        self.inlined_cursor.as_ref()
    }

    /// The pages of `request`, read inside this read: through the cursor its
    /// provider streams them with, else one
    /// [`MetadataProvider::read_inlined_rows_page`] per page.
    pub(crate) fn open_inlined_rows_cursor(
        &self,
        request: InlinedCursorRequest,
    ) -> Result<Box<dyn InlinedRowsCursor>> {
        match &self.inlined_cursor {
            Some(open) => open(request),
            None => Ok(Box::new(KeysetInlinedRowsCursor {
                provider: Arc::clone(&self.provider),
                after: Some(request.after.clone()),
                request,
            })),
        }
    }

    /// End the read. Reads through [`Self::provider`] after this see the
    /// catalog as of their own statement again.
    pub fn end(mut self) -> Result<()> {
        match self.end.take() {
            Some(end) => end(),
            None => Ok(()),
        }
    }
}

impl std::fmt::Debug for ConsistentRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConsistentRead")
            .field("provider", &self.provider)
            .field("ends", &self.end.is_some())
            .field("inlined_cursor", &self.inlined_cursor.is_some())
            .finish()
    }
}

/// Run `read` with every catalog read it makes through its provider seeing one
/// state of the catalog: through a [`ConsistentRead`] of `provider`, or through
/// `provider` itself when it cannot begin one.
///
/// `read` is synchronous, so the read never spans an await: it holds no
/// catalog state across object-store I/O, and on a single-threaded runtime no
/// other scan runs inside it.
pub(crate) fn read_consistently<T, E>(
    provider: &Arc<dyn MetadataProvider>,
    read: impl FnOnce(&Arc<dyn MetadataProvider>) -> std::result::Result<T, E>,
) -> std::result::Result<T, E>
where
    E: From<DuckLakeError>,
{
    let Some(consistent) = provider.begin_consistent_read()? else {
        return read(provider);
    };
    let result = read(consistent.provider());
    let ended = consistent.end();
    let value = result?;
    ended?;
    Ok(value)
}

#[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql", feature = "metadata-sqlite"))]
/// The runtime that drives catalog I/O for every sqlx-backed provider and
/// writer in this crate.
///
/// [`MetadataProvider`] is synchronous, and so are four of the DataFusion
/// catalog methods it answers: `CatalogProvider::schema_names`,
/// `CatalogProvider::schema`, `SchemaProvider::table_names` and
/// `SchemaProvider::table_exist` are plain `fn`. Those four alone put a catalog
/// round trip inside a blocking context somewhere in this crate.
///
/// They are also the only methods that need one. `SchemaProvider::table` and
/// `table_type`, where a query's metadata I/O actually happens, are `async
/// fn`; and DataFusion ships `AsyncSchemaProvider`, `AsyncCatalogProvider` and
/// `AsyncCatalogProviderList`, which resolve the names a statement mentions up
/// front and hand planning a synchronous snapshot. This crate implements the
/// synchronous traits directly, so spelling [`MetadataProvider`] async would
/// narrow this bridge to the four listing and existence calls rather than
/// remove it. Either way it stays, and has to work wherever the embedder calls
/// from.
///
/// What that blocking context must not do is depend on the embedder's runtime
/// for the answer. Driving a catalog future there costs one of its threads per
/// in-flight call, and once in-flight calls outnumber the threads that runtime
/// can spare, the future nobody is left to poll is the one every blocked thread
/// is waiting for — the runtime stops entirely, timers included. Owning the
/// driver removes the cycle: a caller blocked on a catalog call is never also
/// the thread that call's readiness comes from, so the number of concurrent
/// calls stops being a correctness threshold.
///
/// Two workers, because nothing is computed on them. They drive the I/O driver
/// and whatever the connection pools spawn; the futures themselves are polled
/// by the calling threads. The blocking pool is capped far below tokio's
/// default of 512 for the same reason: what reaches it is address resolution
/// while a pool opens a connection, and an embedder has no way to size a
/// runtime this crate builds for itself.
///
/// Process-wide and never shut down: an embedder can hold one provider per
/// catalog, and a runtime apiece would cost threads per catalog for work that
/// shares a driver perfectly well.
pub(crate) fn catalog_runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: std::sync::OnceLock<tokio::runtime::Runtime> = std::sync::OnceLock::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(16)
            .thread_name("ducklake-catalog")
            .enable_all()
            .build()
            .expect("failed to start the DuckLake catalog runtime")
    })
}

#[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql", feature = "metadata-sqlite"))]
/// Drives `future` to completion on this thread, parking between polls.
///
/// `futures::executor::block_on` refuses to run inside another of its own
/// executors, which a provider method reached from inside another one does.
/// Parking has no such guard and needs no executor of its own: the wakes come
/// from the driver [`catalog_runtime`] owns.
///
/// A thread holds one park permit however many times it is unparked, so the
/// permit cannot say which call a wake was meant for. Each call therefore keeps
/// its own flag, set by its waker and cleared only by itself, and treats the
/// permit as a hint that some flag may have changed: a nested call that parked
/// would otherwise spend the permit deposited for the call around it, leaving
/// that one parked with nothing left to wake it. This is the shape — and the
/// reason — `futures::executor::block_on` uses.
///
/// The future is polled outside Tokio's cooperative budget. A thread that
/// calls in from a task is still that task's thread, so the resources the
/// future polls (the pool's semaphore, a read's lock, a timer) would charge
/// the caller's budget. A spent budget makes such a resource answer `Pending`
/// and hand its wake to the caller's scheduler, to deliver when the task
/// yields, which it cannot do while this parks; under a `current_thread`
/// runtime nothing else would deliver it. `block_in_place` lifts the budget
/// for the same reason.
fn park_until_ready<F: std::future::Future>(future: F) -> F::Output {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Unpark {
        thread: std::thread::Thread,
        woken: AtomicBool,
    }

    impl std::task::Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            // Only on the false -> true edge. Once the flag is set the wait
            // loop reads it without parking at all, and permits do not
            // accumulate, so a second unpark would buy nothing.
            if !self.woken.swap(true, Ordering::Release) {
                self.thread.unpark();
            }
        }
    }

    let mut future = std::pin::pin!(tokio::task::coop::unconstrained(future));
    let unpark = Arc::new(Unpark {
        thread: std::thread::current(),
        woken: AtomicBool::new(false),
    });
    let waker = std::task::Waker::from(Arc::clone(&unpark));
    let mut context = std::task::Context::from_waker(&waker);
    loop {
        if let std::task::Poll::Ready(output) = future.as_mut().poll(&mut context) {
            // A wake that raced the last poll leaves a permit behind on a
            // thread this crate does not own, where the next park to run on it
            // would spend it on someone else's wait. Take it back if it is
            // there — best-effort, because `wake_by_ref` sets the flag before
            // it unparks, so a waker caught between those two lines leaves the
            // flag reading `true` with its permit still to come, and the park
            // below then consumes nothing. Neither outcome can cost anyone a
            // wakeup, because a permit decides nothing on its own: a park loop
            // re-reads its own condition, and has to, since a wake landing
            // after this leaves a permit again.
            if unpark.woken.swap(false, Ordering::Acquire) {
                std::thread::park_timeout(std::time::Duration::ZERO);
            }
            return output;
        }
        // A park can return without a wake, so the flag — not the park — is
        // what decides whether to poll again.
        while !unpark.woken.swap(false, Ordering::Acquire) {
            std::thread::park();
        }
    }
}

#[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql", feature = "metadata-sqlite"))]
thread_local! {
    /// Whether this thread is already inside [`block_on`].
    static IN_CATALOG_CALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql", feature = "metadata-sqlite"))]
/// Marks this thread as inside [`block_on`] for as long as it is held.
struct CatalogCall;

#[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql", feature = "metadata-sqlite"))]
impl CatalogCall {
    fn enter() -> Self {
        IN_CATALOG_CALL.with(|inside| inside.set(true));
        Self
    }
}

#[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql", feature = "metadata-sqlite"))]
impl Drop for CatalogCall {
    fn drop(&mut self) {
        IN_CATALOG_CALL.with(|inside| inside.set(false));
    }
}

#[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql", feature = "metadata-sqlite"))]
/// Awaits a catalog future from a synchronous [`MetadataProvider`] method.
///
/// Works the same under a `current_thread` runtime, a `multi_thread` one, and
/// on a thread with no runtime at all: the future is driven against the
/// driver [`catalog_runtime`] owns, on this thread, or under a
/// `current_thread` runtime on a thread of its own for the call (which costs
/// a thread's start per call), where no scheduler can defer its wakes.
pub(crate) fn block_on<F, T>(f: F) -> T
where
    F: std::future::Future<Output = T> + Send,
    T: Send,
{
    // A provider method reached from inside another one has nothing left to
    // hand off — the outer call already left the caller's runtime — and
    // `Handle::current` names the catalog runtime from here, so the flavour
    // check below would read the wrong runtime and blow up under a
    // `current_thread` caller.
    //
    // No method in this crate takes that path today: every provider that
    // delegates to another does so as a plain call outside `block_on`
    // (`SqliteMetadataProvider::get_data_path` through
    // `get_metadata_settings`, `get_table_file_metadata_page` through its
    // filtered form, the four `MulticatalogProvider` methods that forward to
    // their inlined provider). The guard is for the first one that awaits a
    // catalog call inside a catalog future instead.
    if IN_CATALOG_CALL.with(std::cell::Cell::get) {
        let _catalog = catalog_runtime().enter();
        return park_until_ready(f);
    }

    // Hand this worker's queue to another thread for as long as it blocks, so
    // the embedder's other tasks keep running. Only a multi-threaded runtime
    // can do that — `block_in_place` panics under a `current_thread` runtime —
    // and it is an optimisation, not what makes the call complete: the future
    // below is driven either way.
    let hand_off_worker = matches!(
        tokio::runtime::Handle::try_current().map(|handle| handle.runtime_flavor()),
        Ok(tokio::runtime::RuntimeFlavor::MultiThread)
    );
    let drive = || {
        let _nested = CatalogCall::enter();
        // Sockets, timers and tasks the future creates bind to the catalog
        // runtime, so their readiness comes from its driver rather than from a
        // runtime this call may itself have blocked.
        let _catalog = catalog_runtime().enter();
        park_until_ready(f)
    };
    if hand_off_worker {
        return tokio::task::block_in_place(drive);
    }
    // Under a `current_thread` runtime the future cannot be polled on this
    // thread: a wake a Tokio resource defers (`yield_now`, or any resource
    // once a task's coop budget is spent) goes to the scheduler of the thread
    // polling it, which is the one this call blocks. A thread of its own has
    // no scheduler, so a deferred wake there is delivered at once.
    if tokio::runtime::Handle::try_current().is_ok() {
        return std::thread::scope(|scope| {
            std::thread::Builder::new()
                .name("ducklake-catalog-call".to_string())
                .spawn_scoped(scope, drive)
                .expect("failed to start a thread for a catalog call")
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        });
    }
    drive()
}

#[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql"))]
/// A value whose drop needs a Tokio runtime (a pooled connection, whose drop
/// spawns its return to the pool, or a transaction), held between catalog
/// calls on the caller's thread, which may have no runtime. However it is
/// dropped (at the end of a call, or while unwinding a panic) it is dropped
/// inside the catalog runtime's context.
pub(crate) struct OnCatalogRuntime<T>(Option<T>);

#[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql"))]
impl<T> OnCatalogRuntime<T> {
    pub(crate) fn new(value: T) -> Self {
        Self(Some(value))
    }

    /// The value, to move into a catalog call.
    pub(crate) fn take(mut self) -> T {
        self.0.take().expect("taken only once")
    }
}

#[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql"))]
impl<T> Drop for OnCatalogRuntime<T> {
    fn drop(&mut self) {
        if let Some(value) = self.0.take() {
            let _catalog = catalog_runtime().enter();
            drop(value);
        }
    }
}

#[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql", feature = "metadata-sqlite"))]
/// Opens a connection pool on the catalog runtime.
///
/// A sqlx connection registers its socket with the I/O driver of the runtime
/// that opened it, and only that driver ever reports it readable. A pool opened
/// on the caller's runtime would leave every later query against it waiting on
/// the caller's driver still being driven — which is exactly what a blocking
/// `MetadataProvider` call on a single-threaded runtime stops. Opening it here
/// puts the whole pool on the driver [`block_on`] runs against.
pub(crate) async fn connect_on_catalog_runtime<F, T>(connect: F) -> T
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    match catalog_runtime().spawn(connect).await {
        Ok(pool) => pool,
        Err(err) if err.is_panic() => std::panic::resume_unwind(err.into_panic()),
        Err(err) => panic!("the DuckLake catalog runtime dropped a connection attempt: {err}"),
    }
}

#[cfg(test)]
mod nested_schema_tests {
    use super::{SchemaMetadata, SchemaRow, nested_schema_at, schemas_by_path, top_level_schema};

    fn row(schema_id: i64, name: &str, parent_schema_id: Option<i64>) -> SchemaRow {
        SchemaRow {
            schema: SchemaMetadata {
                schema_id,
                schema_name: name.to_string(),
                path: format!("{name}/"),
                path_is_relative: true,
            },
            parent_schema_id,
        }
    }

    fn rows() -> Vec<SchemaRow> {
        vec![
            row(0, "main", None),
            row(1, "a", None),
            row(2, "b", Some(1)),
            row(5, "b", None),
            row(7, "c", Some(2)),
            row(8, "orphan", Some(99)),
        ]
    }

    #[test]
    fn a_nested_schema_is_named_by_its_path() {
        let names: Vec<(i64, String)> = schemas_by_path(rows())
            .into_iter()
            .map(|schema| (schema.schema_id, schema.schema_name))
            .collect();
        assert_eq!(
            names,
            vec![
                (0, "main".to_string()),
                (1, "a".to_string()),
                (2, "a.b".to_string()),
                (5, "b".to_string()),
                (7, "a.b.c".to_string()),
            ]
        );
    }

    #[test]
    fn a_plain_name_is_the_top_level_schema() {
        let named_b = rows()
            .into_iter()
            .filter(|row| row.schema.schema_name == "b")
            .collect();
        assert_eq!(top_level_schema(named_b).unwrap().schema_id, 5);
        let named_c = rows()
            .into_iter()
            .filter(|row| row.schema.schema_name == "c")
            .collect();
        assert!(top_level_schema(named_c).is_none());
    }

    #[test]
    fn a_dotted_name_is_the_nested_schema() {
        assert_eq!(nested_schema_at(rows(), "a.b").unwrap().schema_id, 2);
        assert_eq!(nested_schema_at(rows(), "a.b.c").unwrap().schema_id, 7);
        assert!(nested_schema_at(rows(), "b").is_none());
        assert!(nested_schema_at(rows(), "b.c").is_none());
    }

    #[test]
    fn a_parent_cycle_names_no_schema() {
        let cycle = vec![row(1, "a", Some(2)), row(2, "b", Some(1))];
        assert!(schemas_by_path(cycle).is_empty());
    }
}

#[cfg(test)]
mod inlined_system_columns_tests {
    use super::InlinedSystemColumns;

    #[test]
    fn new_tables_follow_the_catalog_version() {
        for (version, expected) in [
            (None, InlinedSystemColumns::UNPREFIXED),
            (Some("0.3"), InlinedSystemColumns::UNPREFIXED),
            (Some("1.0"), InlinedSystemColumns::UNPREFIXED),
            (Some("1.1-dev1"), InlinedSystemColumns::PREFIXED),
            (Some("1.1"), InlinedSystemColumns::PREFIXED),
            (Some("2.0"), InlinedSystemColumns::PREFIXED),
            (Some("unknown"), InlinedSystemColumns::UNPREFIXED),
        ] {
            assert_eq!(
                InlinedSystemColumns::for_catalog_version(version),
                expected,
                "{version:?}"
            );
        }
    }

    #[test]
    fn only_the_layouts_own_names_are_reserved() {
        let legacy = InlinedSystemColumns::UNPREFIXED;
        let prefixed = InlinedSystemColumns::PREFIXED;
        assert!(legacy.conflicts_with("ROW_ID"));
        assert!(!prefixed.conflicts_with("row_id"));
        assert!(!prefixed.conflicts_with("begin_snapshot"));
        assert!(prefixed.conflicts_with("_DuckLake_End_Snapshot"));
        assert!(!legacy.conflicts_with("_ducklake_end_snapshot"));
        for layout in [legacy, prefixed] {
            assert!(layout.conflicts_with("_ducklake_internal_row_id"));
            assert!(layout.conflicts_with("_ducklake_internal_snapshot_id"));
        }
    }

    #[test]
    fn format_1_1_reserves_the_prefix_and_1_0_the_exact_names() {
        let legacy = InlinedSystemColumns::UNPREFIXED;
        let prefixed = InlinedSystemColumns::PREFIXED;
        assert!(prefixed.reserves_prefix());
        assert!(!legacy.reserves_prefix());
        for name in ["_ducklake_row_id", "_ducklake_foo", "_DUCKLAKE_Upper", "_ducklake_"] {
            assert!(prefixed.reserves(name), "{name}");
        }
        for name in ["row_id", "begin_snapshot", "_ducklake", "ducklake_x", "é_ducklake_"] {
            assert!(!prefixed.reserves(name), "{name}");
        }
        for name in ["row_id", "Begin_Snapshot", "end_snapshot", "_ducklake_internal_row_id"] {
            assert!(legacy.reserves(name), "{name}");
        }
        for name in ["_ducklake_row_id", "_ducklake_foo", "_ducklake_"] {
            assert!(!legacy.reserves(name), "{name}");
        }
    }

    #[test]
    fn existing_tables_are_read_by_their_leading_columns() {
        let prefixed = [
            "_ducklake_row_id",
            "_ducklake_begin_snapshot",
            "_ducklake_end_snapshot",
            "row_id",
            "begin_snapshot",
            "end_snapshot",
        ];
        assert_eq!(
            InlinedSystemColumns::from_columns("t", &prefixed).unwrap(),
            InlinedSystemColumns::PREFIXED
        );
        assert_eq!(
            InlinedSystemColumns::from_columns("t", &["row_id", "begin_snapshot", "end_snapshot"])
                .unwrap(),
            InlinedSystemColumns::UNPREFIXED
        );
        assert!(InlinedSystemColumns::from_columns("t", &["id", "row_id"]).is_err());
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema};

    use super::*;

    /// A table name is one string literal in every dialect: quotes doubled,
    /// and where `\` is an escape (MySQL) a name holding one written in hex.
    #[test]
    fn inlined_table_names_are_literals_in_every_dialect() {
        let name = "ducklake_inlined_data_1_1'\\x";
        let standard = inlined_version_snapshot_sql(name, SchemaVersionLedger::PerTable);
        assert!(
            standard.contains("'ducklake_inlined_data_1_1''\\x'"),
            "{standard}"
        );
        let mysql = inlined_version_snapshot_sql(
            name,
            InlinedVersionLookup {
                ledger: SchemaVersionLedger::PerTable,
                catalog_scoped: false,
                backslash_escapes: true,
            },
        );
        let hex: String = name.bytes().map(|byte| format!("{byte:02X}")).collect();
        assert!(mysql.contains(&format!("_utf8mb4 X'{hex}'")), "{mysql}");
        assert!(!mysql.contains("'ducklake_inlined"), "{mysql}");
        assert_eq!(text_literal("plain", true), "'plain'");
    }

    #[cfg(any(
        feature = "metadata-postgres",
        feature = "metadata-mysql",
        feature = "metadata-sqlite"
    ))]
    mod blocking_bridge {
        use super::super::block_on;

        /// The shape a provider method reached from inside another one takes.
        fn nested() -> i32 {
            block_on(async { block_on(async { 41 }) + 1 })
        }

        #[test]
        fn a_nested_call_completes_off_a_runtime() {
            assert_eq!(nested(), 42);
        }

        #[test]
        fn a_nested_call_completes_under_a_current_thread_runtime() {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            assert_eq!(runtime.block_on(async { nested() }), 42);
        }

        #[test]
        fn a_nested_call_completes_under_a_multi_thread_runtime() {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .unwrap();
            assert_eq!(runtime.block_on(async { nested() }), 42);
        }

        /// A call made by a task that has spent its cooperative budget.
        ///
        /// Tokio charges every resource a task polls (a lock, a semaphore such
        /// as a connection pool's, a channel, a timer) to the budget of the
        /// task polling it. Once that budget is spent, the resource answers
        /// `Pending` and hands its wake to the scheduler running the task, to
        /// deliver when the task yields back to it. A catalog future is polled
        /// inside the caller's task, so with the budget spent the first
        /// resource it polled never woke it: the caller's thread parked here,
        /// and the scheduler holding the wake was the one it had blocked.
        ///
        /// The task spends its budget on a channel that always has a message,
        /// then makes a call that takes a lock nobody holds. The call is made
        /// on a thread of its own and waited for from here, so that a call
        /// that never returns fails the test instead of hanging it.
        #[test]
        fn a_call_from_a_task_out_of_budget_completes() {
            let (finished_tx, finished_rx) = std::sync::mpsc::sync_channel(1);
            std::thread::Builder::new()
                .name("spent-budget".to_string())
                .spawn(move || {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .unwrap();
                    let value = runtime.block_on(async {
                        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
                        while tokio::task::coop::has_budget_remaining() {
                            sender.send(()).unwrap();
                            receiver.recv().await;
                        }
                        let lock = tokio::sync::Mutex::new(41);
                        block_on(async { *lock.lock().await + 1 })
                    });
                    let _ = finished_tx.send(value);
                })
                .unwrap();

            // The deadline is enforced from this thread, because the shape
            // under test is a call that never returns.
            let value = finished_rx
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("the call never returned: its wake went to the task it blocked");
            assert_eq!(value, 42);
        }

        /// A call from a `current_thread` task whose future yields.
        ///
        /// `tokio::task::yield_now` defers its wake to the scheduler of the
        /// thread polling it, whatever the task's budget; a connection pool
        /// yields so when it retries an acquire. A catalog future polled on
        /// the caller's thread handed that wake to the scheduler the call had
        /// blocked, so the call never returned.
        #[test]
        fn a_call_whose_future_yields_completes_on_a_current_thread_caller() {
            let (finished_tx, finished_rx) = std::sync::mpsc::sync_channel(1);
            std::thread::Builder::new()
                .name("yielding-call".to_string())
                .spawn(move || {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .unwrap();
                    let value = runtime.block_on(async {
                        block_on(async {
                            tokio::task::yield_now().await;
                            7
                        })
                    });
                    let _ = finished_tx.send(value);
                })
                .unwrap();
            let value = finished_rx
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("the call never returned: its yield woke the task it blocked");
            assert_eq!(value, 7);
        }

        /// A wake for an outer call that lands while a nested one is parked.
        ///
        /// A thread holds one park permit however many times it is unparked, so
        /// a call that parks without a record of its own wakes takes whatever
        /// permit it finds — including the one deposited for the call around
        /// it, which is then left parked with nothing to wake it.
        ///
        /// Every step here is ordered by a channel rather than by a delay: the
        /// nested future registers its waker and says so, the outer call is
        /// woken, and only then is the nested future allowed to finish. So the
        /// permit that wake deposits is always there for the nested park loop
        /// to take, and the outer call has to find its way back from its own
        /// record of the wake.
        #[test]
        fn a_wake_during_a_nested_call_still_reaches_the_call_around_it() {
            use std::sync::mpsc::sync_channel;
            use std::task::{Context, Poll, Waker};

            let (finished_tx, finished_rx) = sync_channel(1);
            std::thread::Builder::new()
                .name("nested-wake".to_string())
                .spawn(move || {
                    let (waker_tx, waker_rx) = sync_channel::<Waker>(1);
                    let (registered_tx, registered_rx) = sync_channel::<()>(1);
                    let (release_tx, mut release_rx) = tokio::sync::oneshot::channel::<()>();

                    let waker_thread = std::thread::spawn(move || {
                        let waker = waker_rx.recv().expect("the outer future is polled");
                        registered_rx
                            .recv()
                            .expect("the nested future registers before it parks");
                        waker.wake();
                        let _ = release_tx.send(());
                    });

                    let mut registered = Some(registered_tx);
                    let nested = std::future::poll_fn(move |context: &mut Context<'_>| {
                        match std::pin::Pin::new(&mut release_rx).poll(context) {
                            Poll::Ready(released) => {
                                released.expect("the release channel is not dropped");
                                Poll::Ready(())
                            },
                            Poll::Pending => {
                                // The waker is stored by the poll above, so the
                                // release that follows this cannot be missed.
                                if let Some(registered) = registered.take() {
                                    registered.send(()).unwrap();
                                }
                                Poll::Pending
                            },
                        }
                    });

                    let mut nested = Some(nested);
                    let mut polls = 0;
                    let outer = std::future::poll_fn(move |context: &mut Context<'_>| {
                        polls += 1;
                        match nested.take() {
                            Some(nested) => {
                                waker_tx.send(context.waker().clone()).unwrap();
                                block_on(nested);
                                Poll::Pending
                            },
                            None => Poll::Ready(polls),
                        }
                    });

                    let polls = block_on(outer);
                    waker_thread.join().unwrap();
                    let _ = finished_tx.send(polls);
                })
                .unwrap();

            // The deadline is enforced from this thread, because the shape
            // under test is a call that never returns: the thread making it
            // cannot report it.
            let polls = finished_rx
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("the outer call never returned: the nested one took its wake");
            assert_eq!(polls, 2, "the outer future is polled again once woken");
        }

        /// A call that returns leaves nothing behind for the next one, so the
        /// thread that made it can still hand its worker off.
        #[test]
        fn a_completed_call_stops_counting_as_nested() {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                assert_eq!(nested(), 42);
                assert!(!super::super::IN_CATALOG_CALL.with(std::cell::Cell::get));
            });
        }

        /// Nor does a call that unwinds.
        ///
        /// The nested branch is the one that neither checks the runtime flavour
        /// nor hands a worker off, so a thread left marked as inside a call
        /// would quietly stop doing either for every catalog call it made
        /// afterwards — no panic, no error, just an embedder's runtime blocked
        /// where it used to be handed over. `CatalogCall` clears the mark from
        /// `Drop`, which unwinding runs; this is what says so.
        #[test]
        fn a_panicking_call_leaves_the_thread_outside_a_call() {
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                block_on(async { panic!("this catalog future panics on purpose") })
            }));

            assert!(unwound.is_err(), "the panic reaches the caller");
            assert!(!super::super::IN_CATALOG_CALL.with(std::cell::Cell::get));
            assert_eq!(nested(), 42, "a later call still nests as it should");
        }
    }

    fn column(name: &str, column_type: &str) -> DuckLakeTableColumn {
        DuckLakeTableColumn::new(1, name.to_string(), column_type.to_string(), true)
    }

    #[test]
    fn inlined_text_projections_match_backend_encodings() {
        assert_eq!(
            inlined_text_projection(
                InlinedDataBackend::Postgres,
                &column("note", "varchar"),
                &DataType::Utf8View,
                "\"note\"",
                None,
            ),
            "convert_from(\"note\", 'UTF8')"
        );
        assert_eq!(
            inlined_text_projection(
                InlinedDataBackend::Postgres,
                &column("payload", "blob"),
                &DataType::BinaryView,
                "\"payload\"",
                None,
            ),
            "encode(\"payload\", 'hex')"
        );
        assert_eq!(
            inlined_text_projection(
                InlinedDataBackend::Postgres,
                &column("token", "uuid"),
                &DataType::FixedSizeBinary(16),
                "\"token\"",
                None,
            ),
            "CAST(\"token\" AS TEXT)"
        );
        assert_eq!(
            inlined_text_projection(
                InlinedDataBackend::MySql,
                &column("payload", "blob"),
                &DataType::BinaryView,
                "`payload`",
                None,
            ),
            "HEX(`payload`)"
        );
        assert_eq!(
            inlined_text_projection(
                InlinedDataBackend::MySql,
                &column("note", "varchar"),
                &DataType::Utf8View,
                "`note`",
                None,
            ),
            "CAST(`note` AS CHAR CHARACTER SET utf8mb4)"
        );
    }

    #[test]
    fn resolve_metadata_settings_uses_per_key_scope_precedence() {
        let rows = vec![
            MetadataSetting {
                key: "compression".into(),
                value: "global".into(),
                scope: None,
                scope_id: None,
            },
            MetadataSetting {
                key: "rows".into(),
                value: "global-rows".into(),
                scope: None,
                scope_id: None,
            },
            MetadataSetting {
                key: "compression".into(),
                value: "schema".into(),
                scope: Some("schema".into()),
                scope_id: Some(7),
            },
            MetadataSetting {
                key: "compression".into(),
                value: "other-schema".into(),
                scope: Some("schema".into()),
                scope_id: Some(8),
            },
            MetadataSetting {
                key: "compression".into(),
                value: "table".into(),
                scope: Some("table".into()),
                scope_id: Some(11),
            },
        ];

        let settings = resolve_metadata_settings(rows, Some(7), Some(11)).unwrap();

        assert_eq!(
            settings,
            HashMap::from([
                ("compression".to_string(), "table".to_string()),
                ("rows".to_string(), "global-rows".to_string()),
            ])
        );
    }

    #[test]
    fn inlined_missing_blob_defaults_preserve_bytes() {
        for data_type in [DataType::Binary, DataType::LargeBinary, DataType::BinaryView] {
            for (default, bytes) in [
                ("deadbeef", b"deadbeef".as_slice()),
                ("0102", b"0102".as_slice()),
                ("hello", b"hello".as_slice()),
                (r"\xDE\xAD\xBE\xEF", &[0xde, 0xad, 0xbe, 0xef]),
                (r"a\x00b\xFF", &[b'a', 0, b'b', 0xff]),
                ("", b"".as_slice()),
            ] {
                let mut column = column("payload", "blob");
                column.initial_default = Some(default.to_string());
                let expected = ScalarValue::Binary(Some(bytes.to_vec()))
                    .cast_to(&data_type)
                    .unwrap();
                assert_eq!(
                    inlined_missing_scalar(&column, &data_type).ok(),
                    Some(expected),
                    "default {default:?} as {data_type}"
                );
            }
        }
    }

    #[test]
    fn inlined_rows_parse_nested_encoding() {
        let columns = vec![column("items", "list<int32>")];
        let schema = Arc::new(Schema::new(vec![Field::new_list(
            "items",
            Field::new("item", DataType::Int32, true),
            true,
        )]));
        let batch =
            parse_inlined_rows(schema, &columns, vec![vec![Some("[1, 2]".to_string())]]).unwrap();
        assert_eq!(
            ScalarValue::try_from_array(batch.column(0), 0)
                .unwrap()
                .to_string(),
            "[1, 2]"
        );
    }

    #[test]
    fn resolve_metadata_settings_rejects_scoped_row_without_id() {
        let error = resolve_metadata_settings(
            vec![MetadataSetting {
                key: "compression".into(),
                value: "zstd".into(),
                scope: Some("table".into()),
                scope_id: None,
            }],
            Some(7),
            Some(11),
        )
        .unwrap_err();

        assert_eq!(
            error.to_string(),
            "Invalid configuration: ducklake_metadata table setting 'compression' has no scope_id"
        );
    }

    #[test]
    fn test_reconstruct_columns_list() {
        let rows = vec![
            (
                DuckLakeTableColumn::new(1, "id".into(), "int64".into(), false),
                None,
            ),
            (
                DuckLakeTableColumn::new(6, "vector".into(), "list".into(), true),
                None,
            ),
            (
                DuckLakeTableColumn::new(7, "element".into(), "float64".into(), true),
                Some(6),
            ),
        ];

        let result = reconstruct_columns(rows).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].column_name, "id");
        assert_eq!(result[0].column_type, "int64");
        assert_eq!(result[1].column_name, "vector");
        assert_eq!(result[1].column_type, "list<float64>");
    }

    #[test]
    fn test_reconstruct_columns_scalars() {
        let rows = vec![
            (
                DuckLakeTableColumn::new(1, "id".into(), "int64".into(), false),
                None,
            ),
            (
                DuckLakeTableColumn::new(2, "name".into(), "varchar".into(), true),
                None,
            ),
        ];

        let result = reconstruct_columns(rows).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].column_type, "int64");
        assert_eq!(result[1].column_type, "varchar");
    }

    #[test]
    fn test_reconstruct_columns_preserves_scalar_catalog_names() {
        let rows = vec![
            (
                DuckLakeTableColumn::new(1, "shape".into(), "geometry".into(), true),
                None,
            ),
            (
                DuckLakeTableColumn::new(2, "details".into(), "json".into(), true),
                None,
            ),
            (
                DuckLakeTableColumn::new(3, "at".into(), "timetz".into(), true),
                None,
            ),
            (
                DuckLakeTableColumn::new(4, "count".into(), "INT".into(), true),
                None,
            ),
        ];

        let result = reconstruct_columns(rows).unwrap();

        assert_eq!(result[0].column_type, "geometry");
        assert_eq!(result[1].column_type, "json");
        assert_eq!(result[2].column_type, "timetz");
        assert_eq!(result[3].column_type, "int32");
    }

    #[test]
    fn test_reconstruct_columns_depth_is_bounded() {
        let count = crate::types::MAX_NESTED_TYPE_DEPTH + 2;
        let rows = (0..count)
            .map(|index| {
                let column_id = index as i64 + 1;
                let column_type = if index + 1 == count {
                    "int32"
                } else {
                    "struct"
                };
                (
                    DuckLakeTableColumn::new(
                        column_id,
                        format!("field_{index}"),
                        column_type.to_string(),
                        true,
                    ),
                    (index > 0).then_some(column_id - 1),
                )
            })
            .collect();

        let error = reconstruct_columns(rows).unwrap_err();

        assert!(error.to_string().contains("maximum depth"));
    }

    #[test]
    fn test_reconstruct_columns_struct() {
        let rows = vec![
            (
                DuckLakeTableColumn::new(1, "data".into(), "struct".into(), true),
                None,
            ),
            (
                DuckLakeTableColumn::new(2, "field_a".into(), "int32".into(), true),
                Some(1),
            ),
        ];

        let result = reconstruct_columns(rows).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].column_type, "struct<field_a:int32>");
        assert_eq!(result[0].nested_column_ids, vec![2]);
    }

    #[test]
    fn test_reconstruct_columns_arbitrary_nesting() {
        let rows = vec![
            (
                DuckLakeTableColumn::new(1, "payload".into(), "struct".into(), false),
                None,
            ),
            (
                DuckLakeTableColumn::new(2, "levels".into(), "list".into(), false),
                Some(1),
            ),
            (
                DuckLakeTableColumn::new(3, "element".into(), "struct".into(), false),
                Some(2),
            ),
            (
                DuckLakeTableColumn::new(4, "price".into(), "decimal(38, 16)".into(), false),
                Some(3),
            ),
            (
                DuckLakeTableColumn::new(5, "attrs".into(), "map".into(), true),
                Some(1),
            ),
            (
                DuckLakeTableColumn::new(6, "key".into(), "varchar".into(), false),
                Some(5),
            ),
            (
                DuckLakeTableColumn::new(7, "value".into(), "list".into(), true),
                Some(5),
            ),
            (
                DuckLakeTableColumn::new(8, "element".into(), "int32".into(), true),
                Some(7),
            ),
        ];

        let result = reconstruct_columns(rows).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(
            result[0].column_type,
            "struct<levels:list<struct<price:decimal(38, 16)>>,attrs:map<varchar,list<int32>>>"
        );
        assert_eq!(result[0].nested_column_ids, vec![2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn test_reconstruct_columns_rejects_invalid_map_children() {
        let rows = vec![
            (
                DuckLakeTableColumn::new(1, "attrs".into(), "map".into(), true),
                None,
            ),
            (
                DuckLakeTableColumn::new(2, "value".into(), "int32".into(), true),
                Some(1),
            ),
            (
                DuckLakeTableColumn::new(3, "key".into(), "varchar".into(), false),
                Some(1),
            ),
        ];

        assert!(reconstruct_columns(rows).is_err());
    }

    #[test]
    fn test_reconstruct_columns_rejects_duplicate_ids() {
        let rows = vec![
            (
                DuckLakeTableColumn::new(1, "id".into(), "int64".into(), false),
                None,
            ),
            (
                DuckLakeTableColumn::new(1, "name".into(), "varchar".into(), true),
                None,
            ),
        ];

        assert!(reconstruct_columns(rows).is_err());
    }

    #[test]
    fn test_reconstruct_columns_rejects_parent_cycle() {
        let rows = vec![
            (
                DuckLakeTableColumn::new(1, "left".into(), "struct".into(), false),
                Some(2),
            ),
            (
                DuckLakeTableColumn::new(2, "right".into(), "struct".into(), false),
                Some(1),
            ),
        ];

        assert!(reconstruct_columns(rows).is_err());
    }

    #[test]
    fn test_reconstruct_columns_multiple_lists() {
        let rows = vec![
            (
                DuckLakeTableColumn::new(1, "tags".into(), "list".into(), true),
                None,
            ),
            (
                DuckLakeTableColumn::new(2, "element".into(), "varchar".into(), true),
                Some(1),
            ),
            (
                DuckLakeTableColumn::new(3, "scores".into(), "list".into(), true),
                None,
            ),
            (
                DuckLakeTableColumn::new(4, "element".into(), "float64".into(), true),
                Some(3),
            ),
        ];

        let result = reconstruct_columns(rows).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].column_type, "list<varchar>");
        assert_eq!(result[1].column_type, "list<float64>");
    }

    #[test]
    fn test_reconstruct_columns_with_table_list() {
        let rows = vec![
            (
                ColumnWithTable {
                    schema_name: "main".into(),
                    table_name: "t".into(),
                    table_id: 4,
                    column: DuckLakeTableColumn::new(6, "vector".into(), "list".into(), true),
                },
                None,
            ),
            (
                ColumnWithTable {
                    schema_name: "main".into(),
                    table_name: "t".into(),
                    table_id: 4,
                    column: DuckLakeTableColumn::new(7, "element".into(), "float64".into(), true),
                },
                Some(6),
            ),
        ];

        let result = reconstruct_columns_with_table(rows).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].column.column_type, "list<float64>");
    }
}
