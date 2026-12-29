//! DuckDB implementation of [`MetadataWriter`].
//!
//! Writes exactly the catalog tables
//! [`crate::metadata_writer_sqlite::SqliteMetadataWriter`] writes, so DuckDB's
//! own `ducklake` extension and [`crate::DuckdbMetadataProvider`] read it back.
//! It covers the single-catalog layout (`write-duckdb`) with the SQLite
//! writer's transaction and conflict semantics; [`MetadataWriter::catalog_id`]
//! returns `None`.
//!
//! ## How this differs from the SQLite writer
//!
//! 1. **Synchronous driver.** The `duckdb` crate is synchronous, so the
//!    trait's methods run directly on a `duckdb::Connection` with no
//!    `block_on`. One connection behind a `Mutex` serializes commits, which is
//!    the write lock the SQLite writer relies on (DuckLake file catalogs are
//!    single-writer). Each mutating method runs in one DuckDB transaction,
//!    rolled back on drop.
//! 2. **Id allocation as official DuckDB allocates.** Schema, table, partition
//!    and sort ids come from one `next_catalog_id` counter, and data and delete
//!    file ids from one `next_file_id` counter, both in `ducklake_metadata`;
//!    every snapshot row carries them, since official DuckDB reads them at the
//!    head. `snapshot_id` keeps SQLite's commit-time `MAX(snapshot_id)+1`, and
//!    `column_id` keeps SQLite's counter row. Columns of `ducklake_schema`,
//!    `ducklake_table`, `ducklake_data_file` and `ducklake_delete_file` follow
//!    official's order, since official inserts by position.
//! 3. **Same ordering and conflict detection.** The snapshot is allocated
//!    before the table reads, and a `Replace` commit aborts with
//!    [`crate::DuckLakeError::Conflict`] if any of the table's data files has a
//!    `begin_snapshot`/`end_snapshot` newer than the base observed at begin.

use crate::Result;
use crate::catalog_version::{
    CatalogState, DUCKLAKE_FORMAT, DUCKLAKE_FORMAT_KEY, DuckLakeFormat, SINGLE_CATALOG,
    require_migratable, require_writable,
};
use crate::error::{TypeChangeOperation, TypeChangeWriteMode};
use crate::inlined_reclaim::{SUPERSEDED_INLINED_TABLES_SQL, dead_table_inlined_storage};
use crate::maintenance::{
    CleanupCriteria, ExpireCriteria, ExpiredSnapshot, ScheduledFile, format_sql_timestamptz,
};
use crate::metadata_provider::InlinedSystemColumns;
use crate::metadata_provider_duckdb::catalog_state;
use crate::metadata_provider_duckdb::{catalog_inlined_system_columns, inlined_table_layout};
use crate::metadata_writer::{
    ColumnDef, ColumnStat, CommitIds, CompactionOutputFile, CompactionSourceFile, ConflictScope,
    DataFileInfo, DeleteFileEntry, DeleteFileInfo, ExistingCatalogColumn,
    INLINED_INDEX_COLUMNS_SETTING, InlinedFlushDeleteFile, InlinedFlushTable, InlinedRowRef,
    MetadataWriter, MultiTableCommit, ReservedTableId, ReservedTables, SnapshotCommitMetadata,
    SourceRetirement, StagedTableData, StagedTableWrite, StoredTablePaths, WriteMode,
    WriteSetupResult, assign_column_ids, carried_row_id_start, catalog_column_defs,
    catalog_column_type_equal, catalog_column_type_requires_migration, catalog_columns_differ,
    encode_inlined_index_columns, inlined_delete_groups, inlined_flush_changes,
    inlined_flush_conflict, inlined_inserts, live_inlined_index_columns,
    parse_inlined_index_columns, positional_columns, quote_snapshot_name, quote_snapshot_table,
    refuse_changed_table_id, reserved_id_taken, snapshot_has_change, staged_table_write_changes,
    table_storage_changes, top_level_column_ids, validate_delete_entries, validate_inlined_flush,
    validate_inlined_index_columns, validate_name,
};
use crate::metadata_writer::{
    DroppedDataFile, FileChanges, InlinedFileDelete, InlinedFlushFileDelete, OtherFileChanges,
    SQL_GLOBAL_INLINING_COLUMNS, SQL_TABLE_INLINING_COLUMNS, TableChanges, commit_conflict,
    enables_inlining, reject_reserved_inlining_columns, rewritten_delete_conflict,
    rewritten_deletes_snapshot, staged_conflict, validate_row_mutation_stage,
};
use crate::metadata_writer::{directory_path, table_directory};
use crate::partition::PartitionTransform;
use arrow::array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, Decimal128Array, FixedSizeBinaryArray,
    FixedSizeListArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    IntervalMonthDayNanoArray, LargeBinaryArray, LargeListArray, LargeStringArray, ListArray,
    MapArray, StringArray, StructArray, Time64MicrosecondArray, UInt8Array, UInt16Array,
    UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, TimeUnit as ArrowTimeUnit};
use arrow::record_batch::RecordBatch;
use duckdb::types::{Decimal, TimeUnit as DuckdbTimeUnit, Value};
use duckdb::{Connection, OptionalExt, Transaction, params, params_from_iter};
use std::fs::OpenOptions;
use std::sync::{Arc, Mutex, MutexGuard};

fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn inlined_duckdb_value(array: &dyn Array, row: usize) -> Result<Value> {
    if array.is_null(row) {
        return Ok(Value::Null);
    }
    if matches!(
        array.data_type(),
        DataType::Date32 | DataType::Timestamp(_, _)
    ) {
        // DuckDB's text, which the statement casts to the column's type:
        // duckdb-rs binds dates and timestamps through a microsecond
        // conversion that overflows on, or refuses, `infinity`, `-infinity`
        // and the far ends of the range. A value DuckDB's type does not hold
        // is refused, as the text backends refuse it.
        return Ok(Value::Text(crate::metadata_writer::inlined_text_value(
            array, row,
        )?));
    }
    if matches!(array.data_type(), DataType::Time64(_)) {
        crate::metadata_writer::inlined_text_value(array, row)?;
    }
    macro_rules! value {
        ($array:ty, $variant:ident) => {
            Value::$variant(
                array
                    .as_any()
                    .downcast_ref::<$array>()
                    .expect("Arrow data type and array implementation agree")
                    .value(row),
            )
        };
    }
    Ok(match array.data_type() {
        DataType::Boolean => value!(BooleanArray, Boolean),
        DataType::Int8 => value!(Int8Array, TinyInt),
        DataType::Int16 => value!(Int16Array, SmallInt),
        DataType::Int32 => value!(Int32Array, Int),
        DataType::Int64 => value!(Int64Array, BigInt),
        DataType::UInt8 => value!(UInt8Array, UTinyInt),
        DataType::UInt16 => value!(UInt16Array, USmallInt),
        DataType::UInt32 => value!(UInt32Array, UInt),
        DataType::UInt64 => value!(UInt64Array, UBigInt),
        DataType::Float32 => value!(Float32Array, Float),
        DataType::Float64 => value!(Float64Array, Double),
        DataType::Decimal128(precision, scale) => Value::Decimal(
            Decimal::new(
                *precision,
                u8::try_from(*scale).map_err(|e| {
                    crate::DuckLakeError::Unsupported(format!(
                        "DuckDB cannot inline decimal scale {scale}: {e}",
                    ))
                })?,
                array
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .expect("Arrow data type and array implementation agree")
                    .value(row),
            )
            .map_err(|e| {
                crate::DuckLakeError::Unsupported(format!(
                    "DuckDB cannot inline decimal({precision}, {scale}): {e}",
                ))
            })?,
        ),
        DataType::Time64(ArrowTimeUnit::Microsecond) => Value::Time64(
            DuckdbTimeUnit::Microsecond,
            array
                .as_any()
                .downcast_ref::<Time64MicrosecondArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row),
        ),
        DataType::Interval(arrow::datatypes::IntervalUnit::MonthDayNano) => {
            let value = array
                .as_any()
                .downcast_ref::<IntervalMonthDayNanoArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row);
            if value.nanoseconds % 1_000 != 0 {
                return Err(crate::DuckLakeError::Unsupported(format!(
                    "DuckDB INTERVAL cannot inline sub-microsecond nanoseconds: {}",
                    value.nanoseconds
                )));
            }
            Value::Interval {
                months: value.months,
                days: value.days,
                nanos: value.nanoseconds,
            }
        },
        DataType::Utf8 => Value::Text(
            array
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .to_owned(),
        ),
        DataType::LargeUtf8 => Value::Text(
            array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .to_owned(),
        ),
        DataType::Binary => Value::Blob(
            array
                .as_any()
                .downcast_ref::<BinaryArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .to_vec(),
        ),
        DataType::LargeBinary => Value::Blob(
            array
                .as_any()
                .downcast_ref::<LargeBinaryArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .to_vec(),
        ),
        DataType::BinaryView => Value::Blob(
            array
                .as_any()
                .downcast_ref::<BinaryViewArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .to_vec(),
        ),
        DataType::FixedSizeBinary(size) if *size != 16 => Value::Blob(
            array
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .to_vec(),
        ),
        _ => Value::Text(crate::metadata_writer::inlined_text_value(array, row)?),
    })
}

// Scalar leaves use backend-native DDL aliases; nested values use recursive native DDL and bind
// only their scalar leaves.
fn duckdb_type_inlines(data_type: &DataType) -> bool {
    crate::nested_inline::type_supports_inlining(data_type)
}

/// The DuckDB type of an inlined column of `data_type`, declared as DuckLake
/// type `ducklake_type`.
///
/// Built only from this crate's own type mapping, never from the stored type
/// text, which is spliced into DDL and a `CAST`: `ducklake_type` must parse as
/// a DuckLake type ([`crate::types::ducklake_to_arrow_type`] rejects unknown
/// names and trailing text) and only selects among fixed spellings where the
/// Arrow type alone does not say which DuckDB type official declares (`JSON`,
/// `UUID`, `TIMETZ`, the geometry types).
fn inlined_duckdb_type(data_type: &DataType, ducklake_type: &str) -> Result<String> {
    let unsupported = || {
        crate::DuckLakeError::UnsupportedType(format!(
            "no DuckDB type for an inlined column of DuckLake type '{ducklake_type}' ({data_type})"
        ))
    };
    if !ducklake_type.is_empty() {
        crate::types::ducklake_to_arrow_type(ducklake_type)?;
    }
    let declared = match ducklake_type.trim().to_ascii_lowercase().as_str() {
        "json" => Some("JSON"),
        "uuid" => Some("UUID"),
        "timetz" | "time with time zone" => Some("TIMETZ"),
        "geometry" => Some("GEOMETRY"),
        "point" => Some("POINT"),
        "linestring" => Some("LINESTRING"),
        "polygon" => Some("POLYGON"),
        "multipoint" => Some("MULTIPOINT"),
        "multilinestring" => Some("MULTILINESTRING"),
        "multipolygon" => Some("MULTIPOLYGON"),
        "geometrycollection" => Some("GEOMETRYCOLLECTION"),
        "linestring z" => Some("LINESTRING Z"),
        _ => None,
    };
    if let Some(declared) = declared {
        return Ok(declared.to_string());
    }
    crate::nested_inline::duckdb_type_name(data_type).ok_or_else(unsupported)
}

fn inlined_duckdb_value_sql(data_type: &DataType, ducklake_type: &str) -> Result<String> {
    Ok(format!(
        "CAST(? AS {})",
        inlined_duckdb_type(data_type, ducklake_type)?
    ))
}

struct EncodedDuckdbValue {
    sql: String,
    binds: Vec<Value>,
}

fn encode_duckdb_value(
    array: &dyn Array,
    row: usize,
    ducklake_type: &str,
    depth: usize,
) -> Result<EncodedDuckdbValue> {
    if depth > crate::types::MAX_NESTED_TYPE_DEPTH {
        return Err(crate::DuckLakeError::UnsupportedType(format!(
            "Nested inline value exceeds maximum depth {}",
            crate::types::MAX_NESTED_TYPE_DEPTH
        )));
    }

    let data_type = array.data_type();
    if let Some(nested_type) = crate::nested_inline::duckdb_type_name(data_type)
        && array.is_null(row)
        && !crate::nested_inline::scalar_type_supports_inlining(data_type)
    {
        return Ok(EncodedDuckdbValue {
            sql: format!("CAST(NULL AS {nested_type})"),
            binds: Vec::new(),
        });
    }

    match data_type {
        DataType::List(_) => {
            let array = array
                .as_any()
                .downcast_ref::<ListArray>()
                .expect("Arrow data type and array implementation agree");
            let offsets = array.value_offsets();
            encode_duckdb_list(
                array.values().as_ref(),
                offsets[row] as usize,
                offsets[row + 1] as usize,
                data_type,
                depth,
            )
        },
        DataType::LargeList(_) => {
            let array = array
                .as_any()
                .downcast_ref::<LargeListArray>()
                .expect("Arrow data type and array implementation agree");
            let offsets = array.value_offsets();
            encode_duckdb_list(
                array.values().as_ref(),
                offsets[row] as usize,
                offsets[row + 1] as usize,
                data_type,
                depth,
            )
        },
        DataType::FixedSizeList(_, size) => {
            let array = array
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .expect("Arrow data type and array implementation agree");
            let size = usize::try_from(*size).map_err(|e| {
                crate::DuckLakeError::UnsupportedType(format!(
                    "Invalid fixed-size list length {size}: {e}"
                ))
            })?;
            let start = row * size;
            encode_duckdb_list(
                array.values().as_ref(),
                start,
                start + size,
                data_type,
                depth,
            )
        },
        DataType::Struct(fields) => {
            let array = array
                .as_any()
                .downcast_ref::<StructArray>()
                .expect("Arrow data type and array implementation agree");
            let values = fields
                .iter()
                .enumerate()
                .map(|(index, field)| {
                    let value =
                        encode_duckdb_value(array.column(index).as_ref(), row, "", depth + 1)?;
                    Ok((
                        format!("{} := {}", quote_ident(field.name()), value.sql),
                        value.binds,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut binds = Vec::new();
            let sql = values
                .into_iter()
                .map(|(sql, values)| {
                    binds.extend(values);
                    sql
                })
                .collect::<Vec<_>>()
                .join(", ");
            Ok(EncodedDuckdbValue {
                sql: format!(
                    "CAST(struct_pack({sql}) AS {})",
                    crate::nested_inline::duckdb_type_name(data_type)
                        .expect("supported struct has DuckDB DDL")
                ),
                binds,
            })
        },
        DataType::Map(_, _) => {
            let array = array
                .as_any()
                .downcast_ref::<MapArray>()
                .expect("Arrow data type and array implementation agree");
            let offsets = array.value_offsets();
            let start = offsets[row] as usize;
            let end = offsets[row + 1] as usize;
            let mut key_sql = Vec::with_capacity(end - start);
            let mut value_sql = Vec::with_capacity(end - start);
            let mut key_binds = Vec::new();
            let mut value_binds = Vec::new();
            for index in start..end {
                let key = encode_duckdb_value(array.keys().as_ref(), index, "", depth + 1)?;
                key_sql.push(key.sql);
                key_binds.extend(key.binds);
                let value = encode_duckdb_value(array.values().as_ref(), index, "", depth + 1)?;
                value_sql.push(value.sql);
                value_binds.extend(value.binds);
            }
            key_binds.extend(value_binds);
            Ok(EncodedDuckdbValue {
                sql: format!(
                    "CAST(map([{}], [{}]) AS {})",
                    key_sql.join(", "),
                    value_sql.join(", "),
                    crate::nested_inline::duckdb_type_name(data_type)
                        .expect("supported map has DuckDB DDL")
                ),
                binds: key_binds,
            })
        },
        _ => Ok(EncodedDuckdbValue {
            sql: inlined_duckdb_value_sql(data_type, ducklake_type)?,
            binds: vec![inlined_duckdb_value(array, row)?],
        }),
    }
}

fn encode_duckdb_list(
    values: &dyn Array,
    start: usize,
    end: usize,
    data_type: &DataType,
    depth: usize,
) -> Result<EncodedDuckdbValue> {
    let mut sql = Vec::with_capacity(end - start);
    let mut binds = Vec::new();
    for index in start..end {
        let value = encode_duckdb_value(values, index, "", depth + 1)?;
        sql.push(value.sql);
        binds.extend(value.binds);
    }
    Ok(EncodedDuckdbValue {
        sql: format!(
            "CAST([{}] AS {})",
            sql.join(", "),
            crate::nested_inline::duckdb_type_name(data_type)
                .expect("supported list has DuckDB DDL")
        ),
        binds,
    })
}

fn duckdb_inlined_index_columns(tx: &Transaction<'_>, table_id: i64) -> Result<Vec<String>> {
    let value: Option<String> = tx
        .query_row(
            "SELECT value FROM ducklake_metadata
             WHERE key = ? AND scope = 'table' AND scope_id = ?",
            params![INLINED_INDEX_COLUMNS_SETTING, table_id],
            |row| row.get(0),
        )
        .optional()?;
    let declared = parse_inlined_index_columns(value.as_deref().unwrap_or_default())?;
    let mut statement = tx.prepare(
        "SELECT column_name FROM ducklake_column
         WHERE table_id = ? AND end_snapshot IS NULL AND parent_column IS NULL",
    )?;
    let available = statement
        .query_map(params![table_id], |row| row.get::<_, String>(0))?
        .collect::<std::result::Result<std::collections::HashSet<_>, _>>()?;
    drop(statement);
    Ok(live_inlined_index_columns(declared, &available))
}

fn ensure_duckdb_physical_indexes(
    tx: &Transaction<'_>,
    table_id: i64,
    physical_name: &str,
) -> Result<()> {
    let declared = duckdb_inlined_index_columns(tx, table_id)?;
    let mut statement = tx.prepare("SELECT name FROM pragma_table_info(?)")?;
    let present = statement
        .query_map(params![physical_name], |row| row.get::<_, String>(0))?
        .collect::<std::result::Result<std::collections::HashSet<_>, _>>()?;
    drop(statement);
    for column in declared.iter().map(String::as_str) {
        if !present.contains(column) {
            continue;
        }
        let index_name = format!("{physical_name}_{column}_idx");
        tx.execute(
            &format!(
                "CREATE INDEX IF NOT EXISTS {} ON {}({})",
                quote_ident(&index_name),
                quote_ident(physical_name),
                quote_ident(column),
            ),
            [],
        )?;
    }
    Ok(())
}

fn id_list(ids: &[i64]) -> String {
    ids.iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

const RESOLVED_PATH: &str = "CASE
    WHEN NOT df.path_is_relative THEN df.path
    WHEN NOT t.path_is_relative THEN RTRIM(t.path, '/') || '/' || LTRIM(df.path, '/')
    ELSE RTRIM(s.path, '/') || '/' || RTRIM(t.path, '/') || '/' || LTRIM(df.path, '/')
END";

const REL_FLAG: &str =
    "(CASE WHEN df.path_is_relative AND t.path_is_relative AND s.path_is_relative
           THEN true ELSE false END)";

/// The catalog tables official DuckDB inserts into by position, with their
/// columns, keys and order as official has them. `ducklake_table` has no key:
/// official keeps one row per version of a table, a rename's included. A
/// catalog this writer created before it followed them keeps its layout, which
/// a release before 0.10 still writes, until
/// [`DuckdbMetadataWriter::migrate_to_official_layout`] rebuilds it.
const POSITIONAL_TABLES: [(&str, &str); 4] = [
    (
        "ducklake_schema",
        "schema_id BIGINT PRIMARY KEY,
         schema_uuid UUID,
         begin_snapshot BIGINT NOT NULL,
         end_snapshot BIGINT,
         schema_name VARCHAR NOT NULL,
         path VARCHAR NOT NULL DEFAULT '',
         path_is_relative BOOLEAN NOT NULL DEFAULT true",
    ),
    (
        "ducklake_table",
        "table_id BIGINT NOT NULL,
         table_uuid UUID,
         begin_snapshot BIGINT NOT NULL,
         end_snapshot BIGINT,
         schema_id BIGINT NOT NULL,
         table_name VARCHAR NOT NULL,
         path VARCHAR NOT NULL DEFAULT '',
         path_is_relative BOOLEAN NOT NULL DEFAULT true",
    ),
    (
        "ducklake_data_file",
        "data_file_id BIGINT PRIMARY KEY,
         table_id BIGINT NOT NULL,
         begin_snapshot BIGINT NOT NULL,
         end_snapshot BIGINT,
         file_order BIGINT,
         path VARCHAR NOT NULL,
         path_is_relative BOOLEAN NOT NULL DEFAULT true,
         file_format VARCHAR DEFAULT 'parquet',
         record_count BIGINT,
         file_size_bytes BIGINT NOT NULL,
         footer_size BIGINT,
         row_id_start BIGINT,
         partition_id BIGINT,
         encryption_key VARCHAR,
         mapping_id BIGINT,
         partial_max BIGINT",
    ),
    (
        "ducklake_delete_file",
        "delete_file_id BIGINT PRIMARY KEY,
         table_id BIGINT NOT NULL,
         begin_snapshot BIGINT NOT NULL,
         end_snapshot BIGINT,
         data_file_id BIGINT NOT NULL,
         path VARCHAR NOT NULL,
         path_is_relative BOOLEAN NOT NULL DEFAULT true,
         format VARCHAR DEFAULT 'parquet',
         delete_count BIGINT,
         file_size_bytes BIGINT NOT NULL,
         footer_size BIGINT,
         encryption_key VARCHAR,
         partial_max BIGINT",
    ),
];

/// The sequences a release before 0.10 took schema, table, partition, sort
/// and file ids from, by [`IdAllocator`]. A catalog it created keeps them until
/// [`order_positional_tables`] drops them.
const LEGACY_SEQUENCES: [(&str, IdAllocator); 6] = [
    ("ducklake_schema_id_seq", IdAllocator::Catalog),
    ("ducklake_table_id_seq", IdAllocator::Catalog),
    ("ducklake_partition_id_seq", IdAllocator::Catalog),
    ("ducklake_sort_id_seq", IdAllocator::Catalog),
    ("ducklake_data_file_id_seq", IdAllocator::File),
    ("ducklake_delete_file_id_seq", IdAllocator::File),
];

/// Rebuild each of [`POSITIONAL_TABLES`] whose columns are those official
/// expects but in another order or with another key, as in a catalog this
/// writer created before it followed official's layout, then drop the
/// [`LEGACY_SEQUENCES`] the rebuilt tables no longer default from.
/// Idempotent: a table in official's layout is left alone.
fn order_positional_tables(conn: &mut duckdb::Connection) -> Result<()> {
    for (table, columns) in POSITIONAL_TABLES {
        let expected = positional_columns(columns)
            .into_iter()
            .map(|(name, _, key)| (name.to_string(), key))
            .collect::<Vec<_>>();
        let current = {
            let mut statement =
                conn.prepare("SELECT name, pk FROM pragma_table_info(?) ORDER BY cid")?;
            statement
                .query_map(params![table], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, bool>(1)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        let mut sorted_current = current.iter().map(|(name, _)| name).collect::<Vec<_>>();
        sorted_current.sort_unstable();
        let mut sorted_expected = expected.iter().map(|(name, _)| name).collect::<Vec<_>>();
        sorted_expected.sort_unstable();
        if current == expected || sorted_current != sorted_expected {
            continue;
        }
        let names = expected
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let tx = conn.transaction()?;
        tx.execute_batch(&format!(
            "CREATE TABLE {table}__ordered ({columns});
             INSERT INTO {table}__ordered ({names}) SELECT {names} FROM {table};
             DROP TABLE {table};
             ALTER TABLE {table}__ordered RENAME TO {table};"
        ))?;
        tx.commit()?;
    }
    // A release before 0.10 inserts no UUID once the columns have no default.
    conn.execute_batch(
        "UPDATE ducklake_schema SET schema_uuid = uuidv7() WHERE schema_uuid IS NULL;
         UPDATE ducklake_table SET table_uuid = uuidv7() WHERE table_uuid IS NULL;",
    )?;
    // DuckDB drops no sequence a column default still reads.
    let defaulted = {
        let mut statement = conn.prepare(
            "SELECT table_name, column_name, column_default FROM duckdb_columns()
             WHERE column_default LIKE '%nextval(%'",
        )?;
        statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
    };
    for (table, column, default) in defaulted {
        if LEGACY_SEQUENCES
            .iter()
            .any(|(sequence, _)| default.contains(sequence))
        {
            conn.execute_batch(&format!(
                "ALTER TABLE {} ALTER COLUMN {} DROP DEFAULT",
                quote_ident(&table),
                quote_ident(&column),
            ))?;
        }
    }
    for (sequence, _) in LEGACY_SEQUENCES {
        conn.execute_batch(&format!("DROP SEQUENCE IF EXISTS {sequence}"))?;
    }
    Ok(())
}

/// Make the snapshot id watermarks plain nullable `BIGINT`s, as official
/// declares them. With the defaults (`1` and `0`) a release before 0.10
/// committing to a migrated catalog would leave watermarks below the ids in
/// use, which official would hand out again; without them it leaves them
/// unset, and official refuses to attach until a 0.10 commit raises them.
fn drop_watermark_defaults(conn: &duckdb::Connection) -> Result<()> {
    for watermark in ["next_catalog_id", "next_file_id"] {
        let (not_null, default): (bool, Option<String>) = conn.query_row(
            "SELECT \"notnull\", dflt_value FROM pragma_table_info('ducklake_snapshot')
             WHERE name = ?",
            params![watermark],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        if default.is_some() {
            conn.execute_batch(&format!(
                "ALTER TABLE ducklake_snapshot ALTER COLUMN {watermark} DROP DEFAULT"
            ))?;
        }
        if not_null {
            conn.execute_batch(&format!(
                "ALTER TABLE ducklake_snapshot ALTER COLUMN {watermark} DROP NOT NULL"
            ))?;
        }
    }
    Ok(())
}

/// DuckLake catalog DDL for DuckDB, beside [`POSITIONAL_TABLES`].
///
/// Column-for-column identical to `SQL_CREATE_SCHEMA` in the SQLite writer; the
/// only changes are DuckDB spellings (BIGINT/VARCHAR/BOOLEAN, `DEFAULT true`)
/// and the two time columns, which are `TIMESTAMPTZ` as official declares
/// them.
const SQL_CREATE_SCHEMA: &str = r#"

CREATE TABLE IF NOT EXISTS ducklake_metadata (
    key VARCHAR NOT NULL,
    value VARCHAR NOT NULL,
    scope VARCHAR,
    scope_id BIGINT
);

CREATE TABLE IF NOT EXISTS ducklake_snapshot (
    snapshot_id BIGINT PRIMARY KEY,
    snapshot_time TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    schema_version BIGINT NOT NULL DEFAULT 0,
    next_catalog_id BIGINT,
    next_file_id BIGINT
);

CREATE TABLE IF NOT EXISTS ducklake_snapshot_changes (
    snapshot_id BIGINT PRIMARY KEY,
    changes_made VARCHAR,
    author VARCHAR,
    commit_message VARCHAR,
    commit_extra_info VARCHAR
);

CREATE TABLE IF NOT EXISTS ducklake_schema_versions (
    begin_snapshot BIGINT NOT NULL,
    schema_version BIGINT NOT NULL,
    table_id BIGINT NOT NULL
);

-- Bare table (no PK, no NOT NULL), upstream's exact column order, so a column
-- can be versioned by [begin_snapshot, end_snapshot) and a type promotion can
-- write a second row sharing the same column_id. Mirrors the SQLite writer's
-- `ducklake_column`. The four `*default*` columns + `parent_column` are left
-- NULL (no nested-type / column-default writes here).
CREATE TABLE IF NOT EXISTS ducklake_view (
    view_id BIGINT,
    view_uuid UUID,
    begin_snapshot BIGINT,
    end_snapshot BIGINT,
    schema_id BIGINT,
    view_name VARCHAR,
    dialect VARCHAR,
    sql VARCHAR,
    column_aliases VARCHAR
);

CREATE TABLE IF NOT EXISTS ducklake_tag (
    object_id BIGINT,
    begin_snapshot BIGINT,
    end_snapshot BIGINT,
    key VARCHAR,
    value VARCHAR
);

CREATE TABLE IF NOT EXISTS ducklake_column_tag (
    table_id BIGINT,
    column_id BIGINT,
    begin_snapshot BIGINT,
    end_snapshot BIGINT,
    key VARCHAR,
    value VARCHAR
);

CREATE TABLE IF NOT EXISTS ducklake_file_variant_stats (
    data_file_id BIGINT,
    table_id BIGINT,
    column_id BIGINT,
    variant_path VARCHAR,
    shredded_type VARCHAR,
    column_size_bytes BIGINT,
    value_count BIGINT,
    null_count BIGINT,
    min_value VARCHAR,
    max_value VARCHAR,
    contains_nan BOOLEAN,
    extra_stats VARCHAR
);

CREATE TABLE IF NOT EXISTS ducklake_column_mapping (
    mapping_id BIGINT,
    table_id BIGINT,
    type VARCHAR
);

CREATE TABLE IF NOT EXISTS ducklake_name_mapping (
    mapping_id BIGINT,
    column_id BIGINT,
    source_name VARCHAR,
    target_field_id BIGINT,
    parent_column BIGINT,
    is_partition BOOLEAN
);

CREATE TABLE IF NOT EXISTS ducklake_macro (
    schema_id BIGINT,
    macro_id BIGINT,
    macro_name VARCHAR,
    begin_snapshot BIGINT,
    end_snapshot BIGINT
);

CREATE TABLE IF NOT EXISTS ducklake_macro_impl (
    macro_id BIGINT,
    impl_id BIGINT,
    dialect VARCHAR,
    sql VARCHAR,
    type VARCHAR
);

CREATE TABLE IF NOT EXISTS ducklake_macro_parameters (
    macro_id BIGINT,
    impl_id BIGINT,
    column_id BIGINT,
    parameter_name VARCHAR,
    parameter_type VARCHAR,
    default_value VARCHAR,
    default_value_type VARCHAR
);

CREATE TABLE IF NOT EXISTS ducklake_column (
    column_id BIGINT,
    begin_snapshot BIGINT,
    end_snapshot BIGINT,
    table_id BIGINT,
    column_order BIGINT,
    column_name VARCHAR,
    column_type VARCHAR,
    initial_default VARCHAR,
    default_value VARCHAR,
    nulls_allowed BOOLEAN,
    parent_column BIGINT,
    default_value_type VARCHAR,
    default_value_dialect VARCHAR
);

CREATE TABLE IF NOT EXISTS ducklake_snapshot_changes (
    snapshot_id BIGINT PRIMARY KEY,
    changes_made VARCHAR NOT NULL,
    author VARCHAR,
    commit_message VARCHAR,
    commit_extra_info VARCHAR
);

CREATE TABLE IF NOT EXISTS ducklake_table_stats (
    table_id BIGINT PRIMARY KEY,
    record_count BIGINT NOT NULL DEFAULT 0,
    next_row_id BIGINT NOT NULL DEFAULT 0,
    file_size_bytes BIGINT NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS ducklake_inlined_data_tables (
    table_id BIGINT NOT NULL,
    table_name VARCHAR NOT NULL,
    schema_version BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS ducklake_snapshot_changes (
    snapshot_id BIGINT PRIMARY KEY,
    changes_made VARCHAR NOT NULL,
    author VARCHAR,
    commit_message VARCHAR,
    commit_extra_info VARCHAR
);

-- Per-file, per-column zone maps (DuckLake spec) — powers file pruning.
-- Column set mirrors the official extension and the other backends.
CREATE TABLE IF NOT EXISTS ducklake_file_column_stats (
    data_file_id BIGINT NOT NULL,
    table_id BIGINT NOT NULL,
    column_id BIGINT NOT NULL,
    column_size_bytes BIGINT,
    value_count BIGINT,
    null_count BIGINT,
    min_value VARCHAR,
    max_value VARCHAR,
    contains_nan BOOLEAN,
    extra_stats VARCHAR
);

-- Table-wide per-column roll-up (DuckLake spec) — feeds the optimizer.
CREATE TABLE IF NOT EXISTS ducklake_table_column_stats (
    table_id BIGINT NOT NULL,
    column_id BIGINT NOT NULL,
    contains_null BOOLEAN,
    contains_nan BOOLEAN,
    min_value VARCHAR,
    max_value VARCHAR,
    extra_stats VARCHAR
);

CREATE TABLE IF NOT EXISTS ducklake_files_scheduled_for_deletion (
    data_file_id BIGINT NOT NULL,
    path VARCHAR NOT NULL,
    path_is_relative BOOLEAN NOT NULL DEFAULT true,
    schedule_start TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Partition spec generations (DuckLake spec); end_snapshot NULL == active.
CREATE TABLE IF NOT EXISTS ducklake_partition_info (
    partition_id BIGINT NOT NULL,
    table_id BIGINT NOT NULL,
    begin_snapshot BIGINT NOT NULL,
    end_snapshot BIGINT
);

-- Partition-key columns for a spec (DuckLake spec), ordered by partition_key_index.
CREATE TABLE IF NOT EXISTS ducklake_partition_column (
    partition_id BIGINT NOT NULL,
    table_id BIGINT NOT NULL,
    partition_key_index BIGINT NOT NULL,
    column_id BIGINT NOT NULL,
    transform VARCHAR NOT NULL
);

-- Per-file partition values (DuckLake spec): the value every row in the file
-- shares for a partition key, DuckDB-canonical VARCHAR (NULL is legal).
CREATE TABLE IF NOT EXISTS ducklake_file_partition_value (
    data_file_id BIGINT NOT NULL,
    table_id BIGINT NOT NULL,
    partition_key_index BIGINT NOT NULL,
    partition_value VARCHAR
);

-- The partition pre-filter (`crate::stats_filter`) reads this table once per
-- listing, restricted to one table's rows for one partition key; unindexed that
-- is a scan of every table's partition values. Both columns are fixed-width
-- deliberately: `partition_value` is unbounded text.
CREATE INDEX IF NOT EXISTS idx_file_partition_value_table_key
    ON ducklake_file_partition_value (table_id, partition_key_index);

-- Sort spec generations (DuckLake spec); end_snapshot NULL == active. sort_id is
-- allocated from the next_sort_id counter (like partition_id).
CREATE TABLE IF NOT EXISTS ducklake_sort_info (
    sort_id BIGINT NOT NULL,
    table_id BIGINT NOT NULL,
    begin_snapshot BIGINT NOT NULL,
    end_snapshot BIGINT
);

-- Sort-key expressions for a spec (DuckLake spec), ordered by sort_key_index.
-- expression is a sort expression in `dialect` (this crate produces bare column
-- names under `duckdb`); sort_direction ASC/DESC; null_order NULLS_FIRST/LAST.
CREATE TABLE IF NOT EXISTS ducklake_sort_expression (
    sort_id BIGINT NOT NULL,
    table_id BIGINT NOT NULL,
    sort_key_index BIGINT NOT NULL,
    expression VARCHAR NOT NULL,
    dialect VARCHAR NOT NULL,
    sort_direction VARCHAR NOT NULL,
    null_order VARCHAR NOT NULL
);
"#;

/// DuckDB-based metadata writer for DuckLake catalogs.
///
/// Holds a single read-write `duckdb::Connection` behind a `Mutex` (cloneable via
/// `Arc`, sharing the one connection). See the module docs for the differences
/// from the SQLite writer.
#[derive(Debug, Clone)]
pub struct DuckdbMetadataWriter {
    conn: Arc<Mutex<Connection>>,
    catalog_path: String,
    commit_lock: Arc<Mutex<()>>,
    data_inlining_row_limit: Option<usize>,
    reserved_tables: ReservedTables,
}

/// The writer's locked connection, with its `data_inlining_row_limit` in
/// effect for the calls made through it.
struct WriterConnection<'a> {
    connection: MutexGuard<'a, Connection>,
    _limit: crate::metadata_writer::WriterInliningLimitScope,
}

impl std::ops::Deref for WriterConnection<'_> {
    type Target = Connection;

    fn deref(&self) -> &Connection {
        &self.connection
    }
}

impl std::ops::DerefMut for WriterConnection<'_> {
    fn deref_mut(&mut self) -> &mut Connection {
        &mut self.connection
    }
}

impl DuckdbMetadataWriter {
    /// [`MetadataWriter::register_data_files_with_deletes`]: every file and
    /// every delete in one snapshot, each file drawing its own row ids.
    #[allow(clippy::too_many_arguments)]
    fn register_files_with_deletes(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        files: &[DataFileInfo],
        deletes: &[DeleteFileEntry],
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
    ) -> Result<CommitIds> {
        validate_delete_entries(mode, deletes)?;
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let snapshot_id = finalize_snapshot(
            &tx,
            table_id,
            schema_name,
            table_name,
            columns,
            column_ids,
            mode,
            base_snapshot,
            self.reserved_tables.take(table_id),
        )?;
        if !deletes.is_empty() {
            let ours = TableChanges {
                inserted_into: true,
                deleted_from: true,
                ..TableChanges::default()
            };
            let source = deleted_files_table(&tx, table_id, deletes)?;
            let files = FileChanges::of_delete_entries(deletes);
            check_table_conflicts(&tx, source, base_snapshot, snapshot_id, ours, &files)?;
        }
        let live_partition_id: Option<i64> = tx.query_row(
            "SELECT (SELECT partition_id FROM ducklake_partition_info
                     WHERE table_id = ? AND end_snapshot IS NULL LIMIT 1)",
            params![table_id],
            |row| row.get(0),
        )?;
        for file in files {
            crate::metadata_writer::enforce_partition_fence(table_id, live_partition_id, file)?;
        }
        seed_stats_if_missing(&tx, table_id)?;
        for file in files {
            let next_row_id = tx.query_row(
                "SELECT next_row_id FROM ducklake_table_stats WHERE table_id = ?",
                params![table_id],
                |row| row.get::<_, i64>(0),
            )?;
            let row_ids = crate::metadata_writer::allocate_row_id_start(next_row_id, file);
            let data_file_id = reserve_file_ids(&tx, 1)?[0];
            tx.execute(
                "INSERT INTO ducklake_data_file
                     (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                      footer_size, record_count, row_id_start, begin_snapshot)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    data_file_id,
                    table_id,
                    file.path.as_str(),
                    file.path_is_relative,
                    file.file_size_bytes,
                    file.footer_size,
                    file.record_count,
                    row_ids.stored,
                    snapshot_id,
                ],
            )?;
            insert_file_column_stats(&tx, table_id, data_file_id, &file.column_stats)?;
            insert_partition_metadata(&tx, table_id, data_file_id, file)?;
            tx.execute(
                "UPDATE ducklake_table_stats
                 SET next_row_id = next_row_id + ?, record_count = record_count + ?,
                     file_size_bytes = file_size_bytes + ?
                 WHERE table_id = ?",
                params![row_ids.advance, file.record_count, file.file_size_bytes, table_id],
            )?;
        }
        merge_file_table_column_stats(
            &tx,
            table_id,
            &crate::metadata_writer::catalog_fields(columns, column_ids)?,
            &crate::metadata_writer::file_column_stats(files),
        )?;
        for entry in deletes {
            apply_delete_entry(&tx, table_id, base_snapshot, snapshot_id, entry)?;
        }
        record_table_write_changes(
            &tx,
            snapshot_id,
            table_id,
            schema_name,
            table_name,
            mode,
            !deletes.is_empty(),
            false,
            &SnapshotCommitMetadata::default(),
        )?;
        let schema_id = tx.query_row(
            "SELECT schema_id FROM ducklake_table WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        tx.commit()?;
        Ok(CommitIds {
            snapshot_id,
            schema_id,
            table_id,
        })
    }

    /// Open (creating if absent) a DuckDB catalog file for writing. Reads the
    /// catalog's layout version and runs no DDL; a catalog that needs
    /// migrating is refused with [`crate::DuckLakeError::MigrationRequired`]
    /// until [`Self::migrate`] runs.
    pub fn new(path: impl Into<String>) -> Result<Self> {
        let catalog_path = path.into();
        let conn = Connection::open(&catalog_path)?;
        require_writable(&catalog_state(&conn)?, "DuckdbMetadataWriter::migrate")?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            catalog_path,
            commit_lock: Arc::new(Mutex::new(())),
            data_inlining_row_limit: None,
            reserved_tables: ReservedTables::default(),
        })
    }

    /// Open the catalog and initialize the DuckLake schema tables.
    pub fn new_with_init(path: impl Into<String>) -> Result<Self> {
        let writer = Self::new(path)?;
        writer.initialize_schema()?;
        Ok(writer)
    }

    /// Open the catalog and, where the database holds none, create one in the
    /// DuckLake `format`, as official DuckDB's `DUCKLAKE_VERSION` option on
    /// `ATTACH` does. An existing catalog keeps its format.
    pub fn new_with_init_format(path: impl Into<String>, format: DuckLakeFormat) -> Result<Self> {
        let writer = Self::new(path)?;
        writer.create_catalog(format)?;
        Ok(writer)
    }

    /// Create the catalog tables in `format` in a database without a
    /// catalog; an existing catalog is checked to be writable and left as it
    /// is.
    fn create_catalog(&self, format: DuckLakeFormat) -> Result<()> {
        let mut conn = self.connection();
        match catalog_state(&conn)? {
            CatalogState::Absent => create_and_stamp(&mut conn, format),
            state => require_writable(&state, "DuckdbMetadataWriter::migrate"),
        }
    }

    /// Bring the catalog at `path`, which an earlier release of this crate
    /// created, to the layout this release writes, and record its layout
    /// version. A catalog official DuckDB created is refused. Opening a writer
    /// never migrates.
    pub fn migrate(path: impl Into<String>) -> Result<()> {
        let path = path.into();
        // The statistics step reads inlined rows through a provider, which
        // shares the connection.
        let shared = Arc::new(Mutex::new(Connection::open(&path)?));
        migrate_connection(&shared, &path)
    }

    /// Convert the catalog at `path`, which this crate created, to the DuckLake
    /// [`DUCKLAKE_FORMAT`] format, as official DuckDB converts a catalog it
    /// attaches with `AUTOMATIC_MIGRATION`: the inlined data tables' system
    /// columns are renamed, the catalog tables get the format's columns, and
    /// the catalog records the format. One transaction; a catalog already in
    /// the format is left alone. Stop every writer of the catalog first: a
    /// release that does not write the format cannot write the catalog
    /// afterwards.
    pub fn migrate_to_ducklake_format(path: impl Into<String>) -> Result<()> {
        let mut conn = Connection::open(path.into())?;
        let state = catalog_state(&conn)?;
        if state == CatalogState::Absent {
            return Err(crate::DuckLakeError::InvalidConfig(
                "no DuckLake catalog to convert; create one with new_with_init".to_string(),
            ));
        }
        require_writable(&state, "DuckdbMetadataWriter::migrate")?;
        use crate::metadata_writer::log_migration_step;
        const MIGRATION: &str = "migrate_to_ducklake_format";
        let tx = conn.transaction()?;
        if catalog_inlined_system_columns(&tx)? == InlinedSystemColumns::PREFIXED {
            crate::metadata_writer::log_migration_not_needed(BACKEND, MIGRATION, &state);
            return Ok(());
        }
        crate::metadata_writer::log_migration_start(BACKEND, MIGRATION, &state);
        let before = catalog_shape(&tx)?;
        let renamed = rename_inlined_system_columns(&tx)?;
        log_migration_step(
            BACKEND,
            MIGRATION,
            "rename inlined system columns",
            renamed,
            "tables",
        );
        let schema_versions = tx.execute(
            crate::metadata_writer::SQL_FORMAT_1_1_INLINED_SCHEMA_VERSIONS,
            [],
        )?;
        log_migration_step(
            BACKEND,
            MIGRATION,
            "record inlined tables' schema versions",
            schema_versions as u64,
            "rows",
        );
        let defaults = tx.execute(
            crate::metadata_writer::SQL_FORMAT_1_1_RENAMED_FIELD_DEFAULTS,
            [],
        )?;
        log_migration_step(
            BACKEND,
            MIGRATION,
            "restore renamed fields' defaults",
            defaults as u64,
            "rows",
        );
        let stored_bounds = |tx: &Transaction<'_>| -> Result<i64> {
            Ok(tx.query_row(
                "SELECT (SELECT count(min_value) + count(max_value)
                         FROM ducklake_file_column_stats)
                      + (SELECT count(min_value) + count(max_value)
                         FROM ducklake_table_column_stats)",
                [],
                |row| row.get(0),
            )?)
        };
        let bounds = stored_bounds(&tx)?;
        tx.execute_batch(SQL_FORMAT_1_1_RETYPED_BOUNDS)?;
        log_migration_step(
            BACKEND,
            MIGRATION,
            "clear bounds stale under the format",
            (bounds - stored_bounds(&tx)?).max(0) as u64,
            "bounds",
        );
        tx.execute_batch(SQL_ADD_FORMAT_1_1)?;
        tx.execute(
            "DELETE FROM ducklake_metadata WHERE key = ? AND scope IS NULL",
            [DUCKLAKE_FORMAT_KEY],
        )?;
        tx.execute(
            "INSERT INTO ducklake_metadata (key, value, scope) VALUES (?, ?, NULL)",
            [DUCKLAKE_FORMAT_KEY, DUCKLAKE_FORMAT],
        )?;
        let after = catalog_shape(&tx)?;
        tx.commit()?;
        crate::metadata_writer::log_migration_finished(BACKEND, MIGRATION, &before, &after);
        Ok(())
    }

    /// Rebuild the catalog tables official DuckDB inserts into by position
    /// into official's layout, so official DuckDB can write the catalog; one
    /// this writer created already has it. A release before 0.10 can no longer
    /// create a table or add a file in a migrated catalog, so migrate once
    /// every writer of the catalog runs 0.10 or later. Idempotent.
    pub fn migrate_to_official_layout(&self) -> Result<()> {
        self.initialize_schema()?;
        let mut conn = self.connection();
        order_positional_tables(&mut conn)?;
        drop_watermark_defaults(&conn)
    }

    /// Return a metadata provider sharing this writer's DuckDB connection.
    ///
    /// DuckDB permits one process-level client for a writable catalog file, so
    /// embedded catalogs retain provider and writer views over the same
    /// synchronized connection.
    #[must_use]
    pub fn metadata_provider(&self) -> crate::DuckdbMetadataProvider {
        crate::metadata_provider_duckdb::DuckdbMetadataProvider::from_shared_connection(
            Arc::clone(&self.conn),
            self.catalog_path.clone(),
        )
    }

    /// Lock the shared connection. Panics only if a previous holder panicked
    /// mid-write (poisoned mutex), which cannot leave partial SQL committed
    /// because every mutating method wraps its work in a transaction.
    ///
    /// The writer's `data_inlining_row_limit` is in effect while the guard
    /// lives.
    fn connection(&self) -> WriterConnection<'_> {
        let connection = self.conn.lock().expect("DuckDB connection mutex poisoned");
        WriterConnection {
            connection,
            _limit: crate::metadata_writer::WriterInliningLimitScope::enter(
                self.data_inlining_row_limit,
            ),
        }
    }

    /// Set the `data_inlining_row_limit` this writer applies where the
    /// catalog stores none at table, schema or catalog scope, as official's
    /// `DATA_INLINING_ROW_LIMIT` attach option does; see
    /// [`MetadataWriter::data_inlining_row_limit`]. `0` stores every write in
    /// Parquet and creates no inlined data tables.
    #[must_use]
    pub fn with_data_inlining_row_limit(mut self, limit: usize) -> Self {
        self.data_inlining_row_limit = Some(limit);
        self
    }

    /// Expire snapshots and remove catalog rows no longer reachable from a
    /// surviving snapshot. Physical files are queued for later cleanup. A fully
    /// expired table's inlined data and inlined delete tables are dropped with its
    /// registry rows in the same transaction, and the inlined rows no surviving
    /// snapshot can read are deleted from the tables still live, as official
    /// deletes them. The expired snapshots' `ducklake_snapshot_changes` rows
    /// stay, as official keeps them.
    pub fn expire_snapshots(&self, criteria: ExpireCriteria) -> Result<Vec<ExpiredSnapshot>> {
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let most_recent: Option<i64> = tx.query_row(
            "SELECT MAX(snapshot_id) FROM ducklake_snapshot",
            [],
            |row| row.get(0),
        )?;
        let Some(most_recent) = most_recent else {
            tx.commit()?;
            return Ok(Vec::new());
        };
        let candidates = match criteria {
            ExpireCriteria::Versions(versions) => {
                let versions = versions
                    .into_iter()
                    .filter(|snapshot| *snapshot != 0 && *snapshot != most_recent)
                    .collect::<Vec<_>>();
                if versions.is_empty() {
                    tx.commit()?;
                    return Ok(Vec::new());
                }
                let mut statement = tx.prepare(&format!(
                    "SELECT snapshot_id, CAST(snapshot_time AS VARCHAR)
                     FROM ducklake_snapshot WHERE snapshot_id IN ({}) ORDER BY snapshot_id",
                    id_list(&versions)
                ))?;
                statement
                    .query_map([], |row| {
                        Ok(ExpiredSnapshot {
                            snapshot_id: row.get(0)?,
                            snapshot_time: crate::metadata_provider::listed_snapshot_time(
                                row.get(1)?,
                            ),
                        })
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            },
            ExpireCriteria::OlderThan(cutoff) => {
                let mut statement = tx.prepare(
                    "SELECT snapshot_id, CAST(snapshot_time AS VARCHAR)
                     FROM ducklake_snapshot
                     WHERE snapshot_id != 0 AND snapshot_id != ?
                       AND snapshot_time < CAST(? AS TIMESTAMPTZ)
                     ORDER BY snapshot_id",
                )?;
                statement
                    .query_map(
                        params![most_recent, format_sql_timestamptz(&cutoff)],
                        |row| {
                            Ok(ExpiredSnapshot {
                                snapshot_id: row.get(0)?,
                                snapshot_time: crate::metadata_provider::listed_snapshot_time(
                                    row.get(1)?,
                                ),
                            })
                        },
                    )?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            },
        };
        if candidates.is_empty() {
            tx.commit()?;
            return Ok(Vec::new());
        }
        let expire_ids = candidates
            .iter()
            .map(|snapshot| snapshot.snapshot_id)
            .collect::<Vec<_>>();
        tx.execute_batch(&format!(
            "DELETE FROM ducklake_snapshot WHERE snapshot_id IN ({})",
            id_list(&expire_ids)
        ))?;

        let dead_tables = {
            let mut statement = tx.prepare(
                "SELECT t.table_id FROM ducklake_table t
                 WHERE t.end_snapshot IS NOT NULL AND NOT EXISTS (
                     SELECT 1 FROM ducklake_snapshot
                     WHERE snapshot_id >= t.begin_snapshot AND snapshot_id < t.end_snapshot)
                 AND NOT EXISTS (
                     SELECT 1 FROM ducklake_table t2
                     WHERE t2.table_id = t.table_id
                       AND (t2.end_snapshot IS NULL OR EXISTS (
                           SELECT 1 FROM ducklake_snapshot
                           WHERE snapshot_id >= t2.begin_snapshot
                             AND snapshot_id < t2.end_snapshot)))",
            )?;
            statement
                .query_map([], |row| row.get::<_, i64>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        let dead_table_filter = if dead_tables.is_empty() {
            "false".to_string()
        } else {
            format!("df.table_id IN ({})", id_list(&dead_tables))
        };
        let dead_data_files = {
            let mut statement = tx.prepare(&format!(
                "SELECT df.data_file_id FROM ducklake_data_file df
                 WHERE ({dead_table_filter}) OR (df.end_snapshot IS NOT NULL AND NOT EXISTS (
                     SELECT 1 FROM ducklake_snapshot
                     WHERE snapshot_id >= df.begin_snapshot AND snapshot_id < df.end_snapshot))"
            ))?;
            statement
                .query_map([], |row| row.get::<_, i64>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        if !dead_data_files.is_empty() {
            let ids = id_list(&dead_data_files);
            tx.execute_batch(&format!(
                "INSERT INTO ducklake_files_scheduled_for_deletion
                     (data_file_id, path, path_is_relative)
                 SELECT df.data_file_id, {RESOLVED_PATH}, {REL_FLAG}
                 FROM ducklake_data_file df
                 JOIN ducklake_table t ON t.table_id = df.table_id
                 JOIN ducklake_schema s ON s.schema_id = t.schema_id
                 WHERE df.data_file_id IN ({ids});
                 DELETE FROM ducklake_data_file WHERE data_file_id IN ({ids})"
            ))?;
        }
        let dead_data_filter = if dead_data_files.is_empty() {
            "false".to_string()
        } else {
            format!("df.data_file_id IN ({})", id_list(&dead_data_files))
        };
        let dead_delete_table_filter = if dead_tables.is_empty() {
            "false".to_string()
        } else {
            format!("df.table_id IN ({})", id_list(&dead_tables))
        };
        let dead_delete_files = {
            let mut statement = tx.prepare(&format!(
                "SELECT df.delete_file_id FROM ducklake_delete_file df
                 WHERE ({dead_data_filter}) OR ({dead_delete_table_filter})
                    OR (df.end_snapshot IS NOT NULL AND NOT EXISTS (
                        SELECT 1 FROM ducklake_snapshot
                        WHERE snapshot_id >= df.begin_snapshot AND snapshot_id < df.end_snapshot))"
            ))?;
            statement
                .query_map([], |row| row.get::<_, i64>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        if !dead_delete_files.is_empty() {
            let ids = id_list(&dead_delete_files);
            tx.execute_batch(&format!(
                "INSERT INTO ducklake_files_scheduled_for_deletion
                     (data_file_id, path, path_is_relative)
                 SELECT df.delete_file_id, {RESOLVED_PATH}, {REL_FLAG}
                 FROM ducklake_delete_file df
                 JOIN ducklake_table t ON t.table_id = df.table_id
                 JOIN ducklake_schema s ON s.schema_id = t.schema_id
                 WHERE df.delete_file_id IN ({ids});
                 DELETE FROM ducklake_delete_file WHERE delete_file_id IN ({ids})"
            ))?;
        }
        if !dead_tables.is_empty() {
            let ids = id_list(&dead_tables);
            // The table's inlined storage goes with it: its registered inlined data
            // tables and its inlined delete table, listed before the registry rows are
            // deleted and dropped after them, as official does.
            // A catalog this crate's writer created before data inlining has no registry.
            let has_registry = self.metadata_provider().has_inlined_data_registry(&tx)?;
            let registered = if has_registry {
                let mut statement = tx.prepare(&format!(
                    "SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id IN ({ids})"
                ))?;
                statement
                    .query_map([], |row| row.get::<_, String>(0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            } else {
                Vec::new()
            };
            let inlined_storage = dead_table_inlined_storage(registered, &dead_tables)?;
            tx.execute_batch(&format!(
                "DELETE FROM ducklake_table WHERE table_id IN ({ids});
                 DELETE FROM ducklake_table_stats WHERE table_id IN ({ids});
                 DELETE FROM ducklake_column WHERE table_id IN ({ids});
                 DELETE FROM ducklake_schema_versions WHERE table_id IN ({ids})"
            ))?;
            if has_registry {
                tx.execute_batch(&format!(
                    "DELETE FROM ducklake_inlined_data_tables WHERE table_id IN ({ids})"
                ))?;
            }
            for table in inlined_storage {
                tx.execute_batch(&format!("DROP TABLE IF EXISTS {}", quote_ident(&table)))?;
            }
        }
        tx.execute_batch(
            "DELETE FROM ducklake_schema
             WHERE end_snapshot IS NOT NULL AND NOT EXISTS (
                 SELECT 1 FROM ducklake_snapshot
                 WHERE snapshot_id >= ducklake_schema.begin_snapshot
                   AND snapshot_id < ducklake_schema.end_snapshot)",
        )?;
        // Inlined rows no surviving snapshot can read.
        if self.metadata_provider().has_inlined_data_registry(&tx)? {
            let inlined: Vec<String> = tx
                .prepare("SELECT table_name FROM ducklake_inlined_data_tables")?
                .query_map([], |row| row.get(0))?
                .collect::<std::result::Result<_, _>>()?;
            for table in inlined {
                let system = inlined_table_layout(&tx, &table)?.system;
                tx.execute_batch(
                    &crate::metadata_writer::sql_delete_unreachable_inlined_rows(
                        &quote_ident(&table),
                        &system,
                    ),
                )?;
            }
        }
        tx.commit()?;
        Ok(candidates)
    }
}

/// Atomically reserve `n` consecutive ids from a monotonic counter row in
/// `ducklake_metadata` (seeded by `initialize_schema`), returning the LAST id of
/// the block — the reserved ids are `last - n + 1 ..= last`. Mirrors the SQLite
/// writer's `reserve_ids`; used for `column_id`, which is reserved at begin and
/// baked into the staged parquet's `field_id` metadata. `value` is stored as
/// text and cast through BIGINT so the `UPDATE ... RETURNING` is exact.
fn reserve_ids(tx: &Transaction<'_>, key: &str, n: i64) -> Result<i64> {
    let last: i64 = tx.query_row(
        "UPDATE ducklake_metadata
         SET value = CAST(CAST(value AS BIGINT) + ? AS VARCHAR)
         WHERE key = ? AND scope IS NULL
         RETURNING CAST(value AS BIGINT)",
        params![n, key],
        |row| row.get(0),
    )?;
    Ok(last)
}

/// Raise the `next_column_id` counter, which `n` column ids were just reserved
/// from, past `table_id`'s columns, returning its last id. Official numbers a
/// column it adds from the table's largest column id, never from this counter.
fn raise_column_ids_past_table(tx: &Transaction<'_>, table_id: i64, n: i64) -> Result<i64> {
    Ok(tx.query_row(
        "UPDATE ducklake_metadata
         SET value = CAST(GREATEST(CAST(value AS BIGINT),
                                   COALESCE((SELECT MAX(column_id) FROM ducklake_column
                                             WHERE table_id = ?), 0) + ?) AS VARCHAR)
         WHERE key = 'next_column_id' AND scope IS NULL
         RETURNING CAST(value AS BIGINT)",
        params![table_id, n],
        |row| row.get(0),
    )?)
}

/// Add the columns of official's layout a catalog an earlier release created
/// lacks, last.
const SQL_ADD_OFFICIAL_COLUMNS: &str = "
    ALTER TABLE ducklake_snapshot ADD COLUMN IF NOT EXISTS next_catalog_id BIGINT;
    ALTER TABLE ducklake_snapshot ADD COLUMN IF NOT EXISTS next_file_id BIGINT;
    ALTER TABLE ducklake_schema ADD COLUMN IF NOT EXISTS schema_uuid UUID;
    ALTER TABLE ducklake_table ADD COLUMN IF NOT EXISTS table_uuid UUID;
    ALTER TABLE ducklake_data_file ADD COLUMN IF NOT EXISTS file_order BIGINT;
    ALTER TABLE ducklake_data_file ADD COLUMN IF NOT EXISTS file_format VARCHAR;
    ALTER TABLE ducklake_delete_file ADD COLUMN IF NOT EXISTS format VARCHAR";

/// An id namespace official DuckDB allocates from a snapshot watermark.
#[derive(Clone, Copy, PartialEq, Eq)]
enum IdAllocator {
    /// Schema, table, view, partition, sort and macro ids: `next_catalog_id`.
    Catalog,
    /// Data and delete file ids: `next_file_id`.
    File,
}

impl IdAllocator {
    /// The `ducklake_metadata` key of this writer's counter, and the
    /// `ducklake_snapshot` column of official's watermark: both are named
    /// `next_catalog_id` or `next_file_id`.
    fn key(self) -> &'static str {
        match self {
            Self::Catalog => "next_catalog_id",
            Self::File => "next_file_id",
        }
    }

    /// The largest id in use in this namespace, `-1` in an empty catalog, so
    /// the first id is `0` as in official.
    fn max_id_sql(self) -> &'static str {
        match self {
            Self::Catalog => {
                "SELECT COALESCE(GREATEST(
                     (SELECT MAX(schema_id) FROM ducklake_schema),
                     (SELECT MAX(table_id) FROM ducklake_table),
                     (SELECT MAX(view_id) FROM ducklake_view),
                     (SELECT MAX(partition_id) FROM ducklake_partition_info),
                     (SELECT MAX(sort_id) FROM ducklake_sort_info),
                     (SELECT MAX(macro_id) FROM ducklake_macro)), -1)"
            },
            Self::File => {
                "SELECT COALESCE(GREATEST(
                     (SELECT MAX(data_file_id) FROM ducklake_data_file),
                     (SELECT MAX(delete_file_id) FROM ducklake_delete_file)), -1)"
            },
        }
    }
}

/// Reserve `n` consecutive ids of `allocator`, returning the first. The ids
/// are past every id in use and every id official DuckDB handed out (those are
/// below the head snapshot's watermark); the snapshot the commit writes
/// carries a watermark past them ([`raise_snapshot_watermarks`]). The
/// [`LEGACY_SEQUENCES`] of a catalog not yet migrated
/// restart past them, so a release before 0.10 never takes one either.
fn reserve_ids_of(tx: &Transaction<'_>, allocator: IdAllocator, n: i64) -> Result<i64> {
    let key = allocator.key();
    let reserve = format!(
        "UPDATE ducklake_metadata
         SET value = CAST(GREATEST(CAST(value AS BIGINT),
             COALESCE((SELECT {key} FROM ducklake_snapshot
                       ORDER BY snapshot_id DESC LIMIT 1) - 1, -1),
             ({max})) + ? AS VARCHAR)
         WHERE key = ? AND scope IS NULL
         RETURNING CAST(value AS BIGINT)",
        max = allocator.max_id_sql()
    );
    let reserved = |tx: &Transaction<'_>| {
        tx.query_row(&reserve, params![n, key], |row| row.get::<_, i64>(0))
            .optional()
    };
    let last = match reserved(tx)? {
        Some(last) => last,
        None => {
            seed_id_allocator(tx, allocator)?;
            reserved(tx)?.expect("the counter was just seeded")
        },
    };
    restart_legacy_sequences(tx, allocator, last)?;
    Ok(last - n + 1)
}

/// Advance each of `allocator`'s [`LEGACY_SEQUENCES`] the catalog has past
/// `last`, unless its next value already is. A reopened catalog reports a
/// sequence's next value as either its `start_value` or one past its
/// `last_value`, so the lower is taken; advancing one already past `last`
/// only skips ids no row holds. The sequence is advanced, not replaced:
/// DuckDB replaces no sequence a column default reads.
fn restart_legacy_sequences(tx: &Transaction<'_>, allocator: IdAllocator, last: i64) -> Result<()> {
    let behind: Vec<(String, i64)> = {
        let mut statement = tx.prepare(
            "SELECT sequence_name, LEAST(start_value, COALESCE(last_value + 1, start_value))
             FROM duckdb_sequences()
             WHERE LEAST(start_value, COALESCE(last_value + 1, start_value)) <= ?",
        )?;
        statement
            .query_map(params![last], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<std::result::Result<_, _>>()?
    };
    for (sequence, of) in LEGACY_SEQUENCES {
        let Some((_, next)) = behind.iter().find(|(name, _)| name == sequence) else {
            continue;
        };
        if of == allocator {
            tx.query_row(
                &format!("SELECT max(nextval('{sequence}')) FROM range(?)"),
                params![last + 1 - next],
                |_| Ok(()),
            )?;
        }
    }
    Ok(())
}

/// Create the counter of `allocator` at the largest id in use, if it does not
/// exist yet, as on a catalog this writer created before it kept the counter.
fn seed_id_allocator(tx: &Transaction<'_>, allocator: IdAllocator) -> Result<()> {
    let key = allocator.key();
    tx.execute(
        &format!(
            "INSERT INTO ducklake_metadata (key, value, scope)
             SELECT ?, CAST(GREATEST(({max}),
                 COALESCE((SELECT {key} FROM ducklake_snapshot
                           ORDER BY snapshot_id DESC LIMIT 1) - 1, -1)) AS VARCHAR), NULL
             WHERE NOT EXISTS (
                 SELECT 1 FROM ducklake_metadata WHERE key = ? AND scope IS NULL
             )",
            max = allocator.max_id_sql()
        ),
        params![key, key],
    )?;
    Ok(())
}

/// Insert the schema and table rows of `table_id` at `snapshot_id` when
/// `begin_write_transaction` only reserved the id. Another transaction that
/// created the name first, or dropped or renamed the table since the setup,
/// makes this a conflict, as official DuckLake refuses a create of a table
/// another transaction created. A table without any row is the setup's
/// reservation only while `base_snapshot`, the head the setup saw, is kept
/// (`0`, an empty catalog's, has no table to drop): once that is expired, the
/// table may have been dropped and expired since, so the write conflicts.
#[allow(clippy::too_many_arguments)]
fn insert_new_table_rows(
    tx: &Transaction<'_>,
    snapshot_id: i64,
    table_id: i64,
    schema_name: &str,
    table_name: &str,
    base_snapshot: i64,
    mode: WriteMode,
    reserved_at_setup: bool,
) -> Result<()> {
    let live: Option<i64> = tx
        .query_row(
            "SELECT t.table_id
             FROM ducklake_table t
             JOIN ducklake_schema s ON s.schema_id = t.schema_id
             WHERE s.schema_name = ? AND s.end_snapshot IS NULL
               AND t.table_name = ? AND t.end_snapshot IS NULL",
            params![schema_name, table_name],
            |row| row.get(0),
        )
        .optional()?;
    match live {
        Some(live_id) if live_id == table_id => {
            // A setup that reserved the id found no table, and writes none, so a
            // live table of the id is another transaction's create that took it.
            if reserved_at_setup {
                refuse_changed_table_id(&reserved_id_taken(), mode, schema_name, table_name)?;
            }
            return Ok(());
        },
        Some(_) => {
            return Err(crate::DuckLakeError::Conflict(format!(
                "table {} was created by another transaction; retry the write",
                quote_snapshot_table(schema_name, table_name)
            )));
        },
        None => {},
    }
    let reserved = tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM ducklake_table WHERE table_id = $1 AND table_name = $2),
                EXISTS (SELECT 1 FROM ducklake_table WHERE table_id = $1 AND table_name <> $2)
                    OR EXISTS (SELECT 1 FROM ducklake_schema WHERE schema_id = $1)
                    OR EXISTS (SELECT 1 FROM ducklake_view WHERE view_id = $1)
                    OR EXISTS (SELECT 1 FROM ducklake_partition_info WHERE partition_id = $1)
                    OR EXISTS (SELECT 1 FROM ducklake_sort_info WHERE sort_id = $1)
                    OR EXISTS (SELECT 1 FROM ducklake_macro WHERE macro_id = $1),
                $3 > 0 AND NOT EXISTS (SELECT 1 FROM ducklake_snapshot WHERE snapshot_id = $3)",
        params![table_id, table_name, base_snapshot],
        |row| {
            Ok(ReservedTableId {
                renamed: row.get(0)?,
                taken: row.get(1)?,
                base_expired: row.get(2)?,
                reserved_at_setup,
            })
        },
    )?;
    refuse_changed_table_id(&reserved, mode, schema_name, table_name)?;
    let schema_id: i64 = match tx
        .query_row(
            "SELECT schema_id FROM ducklake_schema
             WHERE schema_name = ? AND end_snapshot IS NULL",
            params![schema_name],
            |row| row.get(0),
        )
        .optional()?
    {
        Some(id) => id,
        None => {
            let schema_id = reserve_ids_of(tx, IdAllocator::Catalog, 1)?;
            tx.execute(
                "INSERT INTO ducklake_schema
                     (schema_id, schema_uuid, schema_name, path, path_is_relative, begin_snapshot)
                 VALUES (?, uuidv7(), ?, ?, true, ?)",
                params![schema_id, schema_name, directory_path(schema_name), snapshot_id],
            )?;
            schema_id
        },
    };
    tx.execute(
        "INSERT INTO ducklake_table
             (table_id, table_uuid, schema_id, table_name, path, path_is_relative,
              begin_snapshot)
         VALUES (?, uuidv7(), ?, ?, ?, true, ?)",
        params![table_id, schema_id, table_name, directory_path(table_name), snapshot_id],
    )?;
    Ok(())
}

fn reserve_file_ids(tx: &Transaction<'_>, n: i64) -> Result<Vec<i64>> {
    let first = reserve_ids_of(tx, IdAllocator::File, n)?;
    Ok((first..first + n).collect())
}

/// Register each of `entries`, a delete file that records its positions'
/// snapshots, against its data file. One that replaces the file's live delete
/// file carries every position of it, so the replaced row is removed and its
/// object scheduled for deletion, as official's `DeleteOverwrittenDeleteFiles`
/// does. Fails with `conflict()` when a data file's `end_snapshot` is not the
/// entry's, or the delete file it replaces (a live file's live one, a retired
/// file's latest one) is not the entry's.
fn replace_delete_files(
    tx: &Transaction<'_>,
    table_id: i64,
    entries: &[InlinedFlushFileDelete],
    conflict: impl Fn() -> crate::DuckLakeError,
) -> Result<()> {
    for entry in entries {
        let target_end: Option<Option<i64>> = tx
            .query_row(
                "SELECT end_snapshot FROM ducklake_data_file WHERE data_file_id = ?",
                params![entry.data_file_id],
                |row| row.get(0),
            )
            .optional()?;
        // A live file's live delete file, or a retired file's latest one.
        let current: Option<i64> = tx
            .query_row(
                "SELECT delete_file_id FROM ducklake_delete_file
                 WHERE data_file_id = ? AND (end_snapshot IS NULL OR ?)
                 ORDER BY begin_snapshot DESC LIMIT 1",
                params![entry.data_file_id, entry.data_file_end.is_some()],
                |row| row.get(0),
            )
            .optional()?;
        if target_end != Some(entry.data_file_end) || current != entry.expected_prev_delete_file {
            return Err(conflict());
        }
        if let Some(previous) = entry.expected_prev_delete_file {
            tx.execute(
                &format!(
                    "INSERT INTO ducklake_files_scheduled_for_deletion
                         (data_file_id, path, path_is_relative)
                     SELECT df.delete_file_id, {RESOLVED_PATH}, {REL_FLAG}
                     FROM ducklake_delete_file df
                     JOIN ducklake_table t ON t.table_id = df.table_id
                     JOIN ducklake_schema s ON s.schema_id = t.schema_id
                     WHERE df.delete_file_id = ?"
                ),
                params![previous],
            )?;
            tx.execute(
                "DELETE FROM ducklake_delete_file WHERE delete_file_id = ?",
                params![previous],
            )?;
        }
        insert_flush_delete_file(tx, table_id, entry.data_file_id, &entry.delete)?;
    }
    Ok(())
}

/// Register a delete file an inlined flush wrote for `data_file_id`.
fn insert_flush_delete_file(
    tx: &Transaction<'_>,
    table_id: i64,
    data_file_id: i64,
    delete: &InlinedFlushDeleteFile,
) -> Result<()> {
    let delete_file_id = reserve_file_ids(tx, 1)?[0];
    tx.execute(
        "INSERT INTO ducklake_delete_file
             (delete_file_id, data_file_id, table_id, path, path_is_relative,
              file_size_bytes, footer_size, delete_count, begin_snapshot, partial_max,
              end_snapshot)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        params![
            delete_file_id,
            data_file_id,
            table_id,
            delete.delete.path.as_str(),
            delete.delete.path_is_relative,
            delete.delete.file_size_bytes,
            delete.delete.footer_size,
            delete.delete.delete_count,
            delete.begin_snapshot,
            delete.partial_max,
            delete.end_snapshot,
        ],
    )?;
    Ok(())
}

/// Refuse a commit to a catalog that holds a nested schema; see
/// [`crate::metadata_writer::nested_schemas_unsupported`].
fn refuse_nested_schemas(tx: &Transaction<'_>) -> Result<()> {
    if catalog_inlined_system_columns(tx)? != InlinedSystemColumns::PREFIXED {
        return Ok(());
    }
    let nested: Option<i64> = tx
        .query_row(crate::metadata_writer::SQL_LIVE_NESTED_SCHEMA, [], |row| {
            row.get(0)
        })
        .optional()?;
    match nested {
        Some(_) => Err(crate::metadata_writer::nested_schemas_unsupported()),
        None => Ok(()),
    }
}

/// Insert the next `ducklake_snapshot` row in commit order, carrying
/// `schema_version` forward (the pure-data-write default), and return
/// `(snapshot_id, schema_version)`.
///
/// Mirrors the SQLite writer's `insert_snapshot` — `MAX(snapshot_id)+1` assigned
/// at the commit, never reserved at begin — but split into a read then an insert
/// (DuckDB's single-writer connection is held under the `Mutex`, so no
/// concurrent writer can slip between them; the two-statement form avoids relying
/// on `INSERT ... SELECT ... RETURNING`). A DDL commit follows this with
/// [`bump_schema_version`].
fn insert_snapshot(tx: &Transaction<'_>) -> Result<(i64, i64)> {
    let (snapshot_id, schema_version): (i64, i64) = tx.query_row(
        "SELECT COALESCE(MAX(snapshot_id), 0) + 1, COALESCE(MAX(schema_version), 0)
         FROM ducklake_snapshot",
        [],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    // The id watermarks official DuckDB allocates from: the previous head's,
    // raised past every id in use and every id this writer reserved. A release
    // before 0.10 commits without watermarks, so the previous head's can be
    // missing while official's ids are in use.
    tx.execute(
        &format!(
            "INSERT INTO ducklake_snapshot
                 (snapshot_id, snapshot_time, schema_version, next_catalog_id, next_file_id)
             SELECT ?, CURRENT_TIMESTAMP, ?,
                 GREATEST(
                     COALESCE((SELECT next_catalog_id FROM ducklake_snapshot
                               ORDER BY snapshot_id DESC LIMIT 1), 0),
                     ({max_catalog}) + 1,
                     COALESCE((SELECT CAST(value AS BIGINT) + 1 FROM ducklake_metadata
                               WHERE key = 'next_catalog_id' AND scope IS NULL), 0)),
                 GREATEST(
                     COALESCE((SELECT next_file_id FROM ducklake_snapshot
                               ORDER BY snapshot_id DESC LIMIT 1), 0),
                     ({max_file}) + 1,
                     COALESCE((SELECT CAST(value AS BIGINT) + 1 FROM ducklake_metadata
                               WHERE key = 'next_file_id' AND scope IS NULL), 0))",
            max_catalog = IdAllocator::Catalog.max_id_sql(),
            max_file = IdAllocator::File.max_id_sql(),
        ),
        params![snapshot_id, schema_version],
    )?;
    tx.execute(
        "INSERT INTO ducklake_snapshot_changes (snapshot_id, changes_made)
         VALUES (?, NULL)",
        params![snapshot_id],
    )?;
    // After the commit's first write, which takes its lock.
    refuse_nested_schemas(tx)?;
    Ok((snapshot_id, schema_version))
}

fn record_snapshot_changes(
    tx: &Transaction<'_>,
    snapshot_id: i64,
    changes_made: &str,
    commit_metadata: &SnapshotCommitMetadata,
) -> Result<()> {
    let changes_made = (!changes_made.is_empty()).then_some(changes_made);
    tx.execute(
        "UPDATE ducklake_snapshot_changes
         SET changes_made = CASE
                 WHEN changes_made IS NULL THEN ?
                 WHEN ? IS NULL THEN changes_made
                 ELSE changes_made || ',' || ?
             END,
             author = ?,
             commit_message = ?,
             commit_extra_info = ?
         WHERE snapshot_id = ?",
        params![
            changes_made,
            changes_made,
            changes_made,
            commit_metadata.author(),
            commit_metadata.message(),
            commit_metadata.extra_info(),
            snapshot_id,
        ],
    )?;
    let inlined = inlined_inserts(changes_made.unwrap_or_default());
    if inlined > 0 {
        reserve_ids_of(tx, IdAllocator::File, inlined as i64)?;
    }
    raise_snapshot_watermarks(tx, snapshot_id)
}

/// Raise `snapshot_id`'s `next_catalog_id` and `next_file_id` past every id in
/// use and every id this writer reserved, so official DuckDB, which allocates
/// from them, never hands one out. Only the snapshot an operation writes is
/// raised: a committed snapshot is never rewritten.
fn raise_snapshot_watermarks(tx: &Transaction<'_>, snapshot_id: i64) -> Result<()> {
    tx.execute(
        &format!(
            "UPDATE ducklake_snapshot
             SET next_catalog_id = GREATEST(COALESCE(next_catalog_id, 0), ({catalog}) + 1,
                     COALESCE((SELECT CAST(value AS BIGINT) + 1 FROM ducklake_metadata
                               WHERE key = 'next_catalog_id' AND scope IS NULL), 0)),
                 next_file_id = GREATEST(COALESCE(next_file_id, 0), ({file}) + 1,
                     COALESCE((SELECT CAST(value AS BIGINT) + 1 FROM ducklake_metadata
                               WHERE key = 'next_file_id' AND scope IS NULL), 0))
             WHERE snapshot_id = ?",
            catalog = IdAllocator::Catalog.max_id_sql(),
            file = IdAllocator::File.max_id_sql(),
        ),
        params![snapshot_id],
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_table_write_changes(
    tx: &Transaction<'_>,
    snapshot_id: i64,
    table_id: i64,
    schema_name: &str,
    table_name: &str,
    mode: WriteMode,
    has_deletes: bool,
    inlined: bool,
    commit_metadata: &SnapshotCommitMetadata,
) -> Result<()> {
    let replaced_existing_data: bool = tx.query_row(
        "SELECT EXISTS(
            SELECT 1 FROM ducklake_data_file
            WHERE table_id = ? AND end_snapshot = ?
         )",
        params![table_id, snapshot_id],
        |row| row.get(0),
    )?;
    let mut replaced_inlined = false;
    if mode == WriteMode::Replace {
        // A Replace over inline-only prior data ends inline rows, not files.
        for (inlined_table, system) in inlined_tables(tx, table_id)? {
            let sql = format!(
                "SELECT EXISTS(SELECT 1 FROM {} WHERE {} = ?)",
                quote_ident(&inlined_table),
                system.end_snapshot,
            );
            if tx.query_row(&sql, params![snapshot_id], |row| row.get(0))? {
                replaced_inlined = true;
                break;
            }
        }
    }

    let write_changes = table_storage_changes(
        table_id,
        Some(inlined),
        has_deletes || (mode == WriteMode::Replace && replaced_existing_data),
        replaced_inlined,
    );
    record_table_changes(
        tx,
        snapshot_id,
        table_id,
        schema_name,
        table_name,
        &write_changes,
        commit_metadata,
    )
}

fn record_table_changes(
    tx: &Transaction<'_>,
    snapshot_id: i64,
    table_id: i64,
    schema_name: &str,
    table_name: &str,
    write_changes: &str,
    commit_metadata: &SnapshotCommitMetadata,
) -> Result<()> {
    let (schema_begin_snapshot, table_begin_snapshot): (i64, i64) = tx.query_row(
        "SELECT s.begin_snapshot, t.begin_snapshot
         FROM ducklake_table t
         JOIN ducklake_schema s ON s.schema_id = t.schema_id
         WHERE t.table_id = ?",
        params![table_id],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    let altered: bool = tx.query_row(
        "SELECT EXISTS(
            SELECT 1 FROM ducklake_schema_versions
            WHERE table_id = ? AND begin_snapshot = ?
         )",
        params![table_id, snapshot_id],
        |row| row.get(0),
    )?;
    let mut changes = Vec::new();
    if schema_begin_snapshot == snapshot_id {
        let entry = format!("created_schema:{}", quote_snapshot_name(schema_name));
        let recorded: Option<String> = tx
            .query_row(
                "SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = ?",
                params![snapshot_id],
                |row| row.get(0),
            )
            .optional()?
            .flatten();
        if !snapshot_has_change(recorded.as_deref().unwrap_or_default(), &entry) {
            changes.push(entry);
        }
    }
    if table_begin_snapshot == snapshot_id {
        changes.push(format!(
            "created_table:{}",
            quote_snapshot_table(schema_name, table_name)
        ));
    } else if altered {
        changes.push(format!("altered_table:{table_id}"));
    }
    changes.push(write_changes.to_string());
    record_snapshot_changes(tx, snapshot_id, &changes.join(","), commit_metadata)
}

/// Bump the per-catalog monotonic `schema_version` on a DDL snapshot to
/// `prev_max + 1` (max over the OTHER snapshots, so re-running is stable) and
/// return the new value. Mirrors the SQLite writer's `bump_schema_version`.
fn bump_schema_version(tx: &Transaction<'_>, snapshot_id: i64) -> Result<i64> {
    let prev_max: i64 = tx.query_row(
        "SELECT COALESCE(MAX(schema_version), 0) FROM ducklake_snapshot WHERE snapshot_id <> ?",
        params![snapshot_id],
        |row| row.get(0),
    )?;
    let new_version = prev_max + 1;
    tx.execute(
        "UPDATE ducklake_snapshot SET schema_version = ? WHERE snapshot_id = ?",
        params![new_version, snapshot_id],
    )?;
    Ok(new_version)
}

/// Record a `ducklake_schema_versions` ledger row for a DDL that leaves the table
/// live (create, column add/remove/reorder). Mirrors the SQLite writer.
fn record_schema_version(
    tx: &Transaction<'_>,
    snapshot_id: i64,
    schema_version: i64,
    table_id: i64,
) -> Result<()> {
    tx.execute(
        "INSERT INTO ducklake_schema_versions (begin_snapshot, schema_version, table_id)
         VALUES (?, ?, ?)",
        params![snapshot_id, schema_version, table_id],
    )?;
    Ok(())
}

/// Seed the `ducklake_table_stats` row for a brand-new table if it is missing.
///
/// Replaces the SQLite writer's `INSERT OR IGNORE` with an explicit
/// exists-check, avoiding any dependency on DuckDB upsert syntax while producing
/// the identical result (a single zeroed stats row per table).
fn seed_stats_if_missing(tx: &Transaction<'_>, table_id: i64) -> Result<()> {
    let exists: Option<i64> = tx
        .query_row(
            "SELECT 1 FROM ducklake_table_stats WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )
        .optional()?;
    if exists.is_none() {
        tx.execute(
            "INSERT INTO ducklake_table_stats
                 (table_id, record_count, next_row_id, file_size_bytes)
             VALUES (?, 0, 0, 0)",
            params![table_id],
        )?;
    }
    Ok(())
}

/// Optimistic-concurrency check for a `Replace` commit (mirrors the SQLite
/// writer). If any data file or delete file of the table has `begin_snapshot` or
/// `end_snapshot` newer than `base_snapshot` (the head observed when this write
/// began), or an inlined data or inlined delete row was committed after it,
/// another writer changed the table in the meantime, so this `Replace` aborts
/// with [`crate::DuckLakeError::Conflict`] rather than clobbering it.
/// An inlined-data flush ([`ConflictScope::InlinedFlush`]) does not count delete
/// files: official DuckLake commits a flush over a concurrent delete file.
fn detect_replace_conflict(
    tx: &Transaction<'_>,
    table_id: i64,
    base_snapshot: i64,
    scope: ConflictScope,
) -> Result<()> {
    let conflicts: i64 = tx.query_row(
        "SELECT (SELECT COUNT(*) FROM ducklake_data_file
                 WHERE table_id = ? AND (begin_snapshot > ? OR end_snapshot > ?))
              + (SELECT COUNT(*) FROM ducklake_delete_file
                 WHERE ? AND table_id = ? AND (begin_snapshot > ? OR end_snapshot > ?))",
        params![
            table_id,
            base_snapshot,
            base_snapshot,
            scope.counts_delete_files(),
            table_id,
            base_snapshot,
            base_snapshot
        ],
        |row| row.get(0),
    )?;
    if conflicts > 0 {
        return Err(crate::DuckLakeError::Conflict(format!(
            "Replace on table {table_id} conflicts with a concurrent write committed since \
             snapshot {base_snapshot}; aborting (retry the write against the new generation)"
        )));
    }
    for (table_name, system) in inlined_tables(tx, table_id)? {
        let conflicts: i64 = tx.query_row(
            &format!(
                "SELECT COUNT(*) FROM {} WHERE {} > ? OR {} > ?",
                quote_ident(&table_name),
                system.begin_snapshot,
                system.end_snapshot,
            ),
            params![base_snapshot, base_snapshot],
            |row| row.get(0),
        )?;
        if conflicts > 0 {
            return Err(crate::DuckLakeError::Conflict(format!(
                "Replace on table {table_id} conflicts with inlined data committed since \
                 snapshot {base_snapshot}; aborting"
            )));
        }
    }
    let inlined_deletes = crate::metadata_provider::inlined_delete_table_name(table_id)?;
    let exists: bool = tx.query_row(
        "SELECT COUNT(*) > 0 FROM information_schema.tables WHERE table_name = ?",
        params![inlined_deletes.as_str()],
        |row| row.get(0),
    )?;
    if exists {
        let conflicts: i64 = tx.query_row(
            &format!(
                "SELECT COUNT(*) FROM {} WHERE begin_snapshot > ?",
                quote_ident(&inlined_deletes)
            ),
            params![base_snapshot],
            |row| row.get(0),
        )?;
        if conflicts > 0 {
            return Err(crate::DuckLakeError::Conflict(format!(
                "Replace on table {table_id} conflicts with an inlined delete committed since \
                 snapshot {base_snapshot}; aborting"
            )));
        }
    }
    Ok(())
}

/// Conflict when the row of `table_id` began after `base_snapshot`: a write
/// that expects the catalog at that snapshot found the table's name free.
fn detect_created_table_conflict(
    tx: &Transaction<'_>,
    table_id: i64,
    base_snapshot: i64,
) -> Result<()> {
    let created: bool = tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM ducklake_table WHERE table_id = ? AND begin_snapshot > ?)",
        params![table_id, base_snapshot],
        |row| row.get(0),
    )?;
    if created {
        return Err(crate::metadata_writer::created_table_conflict(
            table_id,
            base_snapshot,
        ));
    }
    Ok(())
}

/// What the catalog holds about the data files `files`, for a commit's
/// per-file conflict check against the changes since `base_snapshot` (see
/// [`OtherFileChanges`]). `table_id` is the table whose inlined deletions
/// count, or `None` for a commit they do not conflict with. The caller has
/// written none of its own file changes.
fn other_file_changes(
    tx: &Transaction<'_>,
    table_id: Option<i64>,
    base_snapshot: i64,
    files: &FileChanges,
) -> Result<OtherFileChanges> {
    let mut other = OtherFileChanges::default();
    if files.files.is_empty() {
        return Ok(other);
    }
    let ids = |sql: &str| -> Result<std::collections::HashSet<i64>> {
        let mut statement = tx.prepare(sql)?;
        Ok(statement
            .query_map([], |row| row.get::<_, i64>(0))?
            .collect::<std::result::Result<_, _>>()?)
    };
    other.deleted_from = ids(&files.deleted_from_sql(base_snapshot))?;
    other.existing = ids(&files.existing_sql())?;
    other.live_delete_files = {
        let mut statement = tx.prepare(&files.live_delete_files_sql())?;
        statement
            .query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)))?
            .collect::<std::result::Result<_, _>>()?
    };
    other.base_next_file_id = tx
        .query_row(
            &FileChanges::base_next_file_id_sql(base_snapshot),
            [],
            |row| row.get::<_, Option<i64>>(0),
        )
        .optional()?
        .flatten();
    let Some(table_id) = table_id else {
        return Ok(other);
    };
    let table = crate::metadata_provider::inlined_delete_table_name(table_id)?;
    let exists: bool = tx.query_row(
        "SELECT COUNT(*) > 0 FROM information_schema.tables WHERE table_name = ?",
        params![table.as_str()],
        |row| row.get(0),
    )?;
    if exists {
        other.inlined_deleted =
            ids(&files.inlined_deleted_sql(&quote_ident(&table), base_snapshot))?;
    }
    Ok(other)
}

/// Retire the prior generation's still-visible data files and inlined rows at
/// `snapshot_id`. The `begin_snapshot < snapshot_id` guard spares files
/// registered for *this* snapshot. The retired files leave
/// `ducklake_table_stats` and the column statistics as official's dropped files
/// do (see [`apply_dropped_file_stats`]); retired inlined rows leave both as
/// they are. Mirrors the SQLite writer.
fn retire_prior_generation(tx: &Transaction<'_>, table_id: i64, snapshot_id: i64) -> Result<()> {
    let (files, rows, bytes) =
        dropped_file_totals(tx, table_id, "begin_snapshot < ?", snapshot_id)?;
    if files > 0 {
        apply_dropped_file_stats(tx, table_id, rows, bytes)?;
    }
    tx.execute(
        "UPDATE ducklake_data_file SET end_snapshot = ?
         WHERE table_id = ? AND end_snapshot IS NULL AND begin_snapshot < ?",
        params![snapshot_id, table_id, snapshot_id],
    )?;
    for (table_name, system) in inlined_tables(tx, table_id)? {
        tx.execute(
            &format!(
                "UPDATE {} SET {end} = ? WHERE {end} IS NULL AND {begin} < ?",
                quote_ident(&table_name),
                end = system.end_snapshot,
                begin = system.begin_snapshot,
            ),
            params![snapshot_id, snapshot_id],
        )?;
    }
    Ok(())
}

/// Persist the harvested per-column stats for a just-registered data file
/// (per-file zone maps). See the SQLite writer's equivalent for the rationale.
fn insert_file_column_stats(
    tx: &Transaction<'_>,
    table_id: i64,
    data_file_id: i64,
    column_stats: &[ColumnStat],
) -> Result<()> {
    crate::metadata_writer::reject_duplicate_column_stats(column_stats)?;
    for stat in column_stats {
        tx.execute(
            "INSERT INTO ducklake_file_column_stats
                 (data_file_id, table_id, column_id, column_size_bytes,
                  value_count, null_count, min_value, max_value, contains_nan, extra_stats)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            params![
                data_file_id,
                table_id,
                stat.column_id,
                stat.column_size_bytes,
                stat.value_count,
                stat.null_count,
                stat.min_value.as_deref(),
                stat.max_value.as_deref(),
                stat.contains_nan,
            ],
        )?;
    }
    Ok(())
}

/// Persist a partitioned data file's partition metadata within the commit
/// transaction: set `ducklake_data_file.partition_id` and insert one
/// `ducklake_file_partition_value` row per partition key. A no-op for an
/// unpartitioned file.
fn insert_partition_metadata(
    tx: &Transaction<'_>,
    table_id: i64,
    data_file_id: i64,
    file: &DataFileInfo,
) -> Result<()> {
    if let Some(partition_id) = file.partition_id {
        tx.execute(
            "UPDATE ducklake_data_file SET partition_id = ? WHERE data_file_id = ?",
            params![partition_id, data_file_id],
        )?;
    }
    for (key_index, value) in &file.partition_values {
        tx.execute(
            "INSERT INTO ducklake_file_partition_value
                 (data_file_id, table_id, partition_key_index, partition_value)
             VALUES (?, ?, ?, ?)",
            params![data_file_id, table_id, i64::from(*key_index), value.as_deref()],
        )?;
    }
    Ok(())
}

/// The field ids and DuckLake types of the table's live columns and nested
/// fields, by which the table-wide statistics merge compares bounds.
fn live_stat_fields(tx: &Transaction<'_>, table_id: i64) -> Result<Vec<(i64, String)>> {
    let mut statement = tx.prepare(
        "SELECT column_id, column_type FROM ducklake_column
         WHERE table_id = ? AND end_snapshot IS NULL",
    )?;
    let fields = statement
        .query_map(params![table_id], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<duckdb::Result<Vec<_>>>()?;
    Ok(fields)
}

/// Merge the statistics of `files`, newly committed to the table, into its
/// `ducklake_table_column_stats` roll-up, as official DuckLake does when it
/// commits data files (see [`crate::stats_encode::merge_file_column_stats`]).
/// Called before the write advances `ducklake_table_stats`, which says whether
/// the table had statistics, and rows, before it. A file without statistics of
/// a live field leaves that field's bounds unknown.
fn merge_file_table_column_stats(
    tx: &Transaction<'_>,
    table_id: i64,
    fields: &[(i64, String)],
    files: &[Vec<crate::stats_encode::FileColumnStat>],
) -> Result<()> {
    let live: Vec<i64> = fields.iter().map(|(id, _)| *id).collect();
    merge_new_file_column_stats(tx, table_id, fields, files, &live)
}

/// [`merge_file_table_column_stats`] for files flushed from inlined rows. One
/// flushed from rows written before a column was added records no statistics
/// of it, and leaves its roll-up as it is, as official's flush does.
fn merge_flushed_file_table_column_stats(
    tx: &Transaction<'_>,
    table_id: i64,
    fields: &[(i64, String)],
    files: &[Vec<crate::stats_encode::FileColumnStat>],
) -> Result<()> {
    merge_new_file_column_stats(tx, table_id, fields, files, &[])
}

fn merge_new_file_column_stats(
    tx: &Transaction<'_>,
    table_id: i64,
    fields: &[(i64, String)],
    files: &[Vec<crate::stats_encode::FileColumnStat>],
    unknown_fields: &[i64],
) -> Result<()> {
    let stored = load_table_stats(tx, table_id)?;
    let new = crate::stats_encode::new_file_column_stats(&stored, files, unknown_fields);
    let candidates = crate::stats_encode::null_only_candidates(&stored, &new);
    let null_only = null_only_columns(tx, table_id, candidates)?;
    let merged = crate::stats_encode::merge_table_column_stats(stored, &null_only, &new, |id| {
        crate::metadata_writer::stat_kind_of(fields, id)
    });
    store_table_column_stats(tx, table_id, merged)
}

/// The table's stored statistics, as a commit starts from them.
fn load_table_stats(
    tx: &Transaction<'_>,
    table_id: i64,
) -> Result<crate::stats_encode::StoredTableStats> {
    let initialized = table_stats_initialized(tx, table_id)?;
    let record_count: Option<Option<i64>> = tx
        .query_row(
            "SELECT record_count FROM ducklake_table_stats WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )
        .optional()?;
    let mut statement = tx.prepare(
        "SELECT column_id, contains_null, contains_nan, min_value, max_value, extra_stats
         FROM ducklake_table_column_stats WHERE table_id = ?",
    )?;
    let columns = statement
        .query_map(params![table_id], |row| {
            Ok(crate::stats_encode::GlobalColumnStat {
                column_id: row.get(0)?,
                contains_null: row.get(1)?,
                contains_nan: row.get(2)?,
                min_value: row.get(3)?,
                max_value: row.get(4)?,
                has_extra_stats: row.get::<_, Option<String>>(5)?.is_some(),
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(crate::stats_encode::StoredTableStats {
        initialized,
        has_rows: record_count.is_some_and(|count| count.is_none_or(|count| count > 0)),
        columns,
    })
}

/// Rows of two integers, which every statistics check query returns.
fn id_pairs(tx: &Transaction<'_>, sql: &str) -> Result<Vec<(i64, i64)>> {
    let mut statement = tx.prepare(sql)?;
    Ok(statement
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<std::result::Result<Vec<_>, _>>()?)
}

/// The columns among `columns` no live row of the table may hold a value of,
/// as official's `RemoveColumnsWithValues` finds them: first by the live
/// files' statistics, then by the files without statistics of a column, then
/// by the live inlined rows.
fn null_only_columns(
    tx: &Transaction<'_>,
    table_id: i64,
    mut columns: std::collections::BTreeSet<i64>,
) -> Result<std::collections::BTreeSet<i64>> {
    use crate::metadata_writer as shared;
    for sql in [shared::columns_with_recorded_values_sql, shared::columns_with_file_values_sql] {
        if columns.is_empty() {
            return Ok(columns);
        }
        for (column_id, _) in id_pairs(tx, &sql(table_id, &columns))? {
            columns.remove(&column_id);
        }
    }
    if columns.is_empty() {
        return Ok(columns);
    }
    let ids = |rows: Vec<(i64, i64)>| rows.into_iter().map(|(id, _)| id).collect();
    let value_defaults: std::collections::BTreeSet<i64> = ids(id_pairs(
        tx,
        &shared::column_defaults_sql(table_id, &columns, true),
    )?);
    let top_level: std::collections::BTreeSet<i64> = ids(id_pairs(
        tx,
        &shared::column_defaults_sql(table_id, &columns, false),
    )?);
    let held: Vec<(String, String, i64, i64)> = {
        let mut statement = tx.prepare(&shared::inlined_table_columns_sql(table_id))?;
        statement
            .query_map([], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
    };
    for (table_name, system) in inlined_tables(tx, table_id)? {
        let checks =
            shared::inlined_value_checks(&table_name, &columns, &top_level, &value_defaults, &held);
        for check in checks {
            let sql = shared::inlined_value_count_sql(
                &quote_ident(&table_name),
                check.column_name.as_deref().map(quote_ident).as_deref(),
                system.begin_snapshot,
                system.end_snapshot,
            );
            if id_pairs(tx, &sql)?.first().is_some_and(|row| row.0 > 0) {
                columns.remove(&check.column_id);
            }
        }
    }
    Ok(columns)
}

/// Lower `ducklake_table_stats` by data files this commit dropped, which held
/// `dropped_rows` rows in `dropped_bytes` bytes, and remove or reset the
/// table's column statistics, as official's `ApplyDroppedFileStats` does. Run
/// before the commit merges the statistics of its own new data.
fn apply_dropped_file_stats(
    tx: &Transaction<'_>,
    table_id: i64,
    dropped_rows: i64,
    dropped_bytes: i64,
) -> Result<()> {
    let stats: Option<(Option<i64>, Option<i64>)> = tx
        .query_row(
            "SELECT record_count, file_size_bytes FROM ducklake_table_stats WHERE table_id = ?",
            params![table_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let Some((record_count, file_size_bytes)) = stats else {
        return Err(crate::DuckLakeError::Internal(
            "Missing DuckLake table stats for table with dropped data files".to_string(),
        ));
    };
    let after = crate::metadata_writer::table_stats_after_dropped_files(
        record_count,
        file_size_bytes.unwrap_or(0),
        dropped_rows,
        dropped_bytes,
    )?;
    tx.execute(
        "UPDATE ducklake_table_stats
         SET record_count = ?,
             file_size_bytes = COALESCE(?, (
                 SELECT COALESCE(SUM(file_size_bytes), 0) FROM ducklake_data_file
                 WHERE table_id = ? AND end_snapshot IS NULL))
         WHERE table_id = ?",
        params![after.record_count, after.file_size_bytes, table_id, table_id],
    )?;
    let stored = load_table_stats(tx, table_id)?.columns;
    let columns =
        crate::stats_encode::column_stats_after_dropped_files(&stored, after.live_rows_remain);
    store_table_column_stats(tx, table_id, columns)
}

/// Lower the table's statistics by `files`, which this commit drops, as
/// [`apply_dropped_file_stats`] does. Run before the commit registers its own
/// new data, as official applies the dropped files first: data that replaces
/// a table's last rows then sets the reset bounds.
fn apply_dropped_data_file_stats(
    tx: &Transaction<'_>,
    table_id: i64,
    files: &[DroppedDataFile],
) -> Result<()> {
    if files.is_empty() {
        return Ok(());
    }
    let ids = files
        .iter()
        .map(|file| file.data_file_id.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let filter = format!("data_file_id IN ({ids}) AND begin_snapshot >= ?");
    let (_, rows, bytes) = dropped_file_totals(tx, table_id, &filter, 0)?;
    apply_dropped_file_stats(tx, table_id, rows, bytes)
}

/// The rows, bytes and number of the table's live data files `filter` (a
/// condition on `ducklake_data_file`, with `params`) selects, which a commit
/// is about to drop.
fn dropped_file_totals(
    tx: &Transaction<'_>,
    table_id: i64,
    filter: &str,
    snapshot: i64,
) -> Result<(i64, i64, i64)> {
    Ok(tx.query_row(
        &format!(
            "SELECT COUNT(*), CAST(COALESCE(SUM(record_count), 0) AS BIGINT),
                    CAST(COALESCE(SUM(file_size_bytes), 0) AS BIGINT)
             FROM ducklake_data_file
             WHERE table_id = ? AND end_snapshot IS NULL AND {filter}"
        ),
        params![table_id, snapshot],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?)
}

/// Replace the table's `ducklake_table_column_stats` rows with `globals`.
fn store_table_column_stats(
    tx: &Transaction<'_>,
    table_id: i64,
    globals: Vec<crate::stats_encode::GlobalColumnStat>,
) -> Result<()> {
    // A kept row keeps its `extra_stats` (a `GEOMETRY` column's bounds), which
    // this crate does not compute.
    let mut statement = tx.prepare(
        "SELECT column_id, extra_stats FROM ducklake_table_column_stats
         WHERE table_id = ? AND extra_stats IS NOT NULL",
    )?;
    let extra = statement
        .query_map(params![table_id], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<std::result::Result<std::collections::HashMap<_, _>, _>>()?;
    tx.execute(
        "DELETE FROM ducklake_table_column_stats WHERE table_id = ?",
        params![table_id],
    )?;
    for g in globals {
        tx.execute(
            "INSERT INTO ducklake_table_column_stats
                 (table_id, column_id, contains_null, contains_nan, min_value, max_value, extra_stats)
             VALUES (?, ?, ?, ?, ?, ?, ?)",
            params![
                table_id,
                g.column_id,
                g.contains_null,
                g.contains_nan,
                g.min_value,
                g.max_value,
                extra.get(&g.column_id).filter(|_| g.has_extra_stats),
            ],
        )?;
    }
    Ok(())
}

/// Insert the `ducklake_table_column_stats` rows of fields `added` to a table
/// that has statistics and a known `record_count`, as official's
/// `WriteAddedFieldStats` does (see
/// [`crate::metadata_writer::added_field_stats`]).
fn write_added_field_stats(
    tx: &Transaction<'_>,
    table_id: i64,
    columns: &[crate::metadata_writer::CatalogColumnDef],
    column_ids: &[i64],
    added: &std::collections::BTreeSet<i64>,
) -> Result<()> {
    if !table_stats_initialized(tx, table_id)? {
        // The first insert writes the statistics of every column.
        return Ok(());
    }
    let record_count: Option<Option<i64>> = tx
        .query_row(
            "SELECT record_count FROM ducklake_table_stats WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )
        .optional()?;
    // Older rows of unknown count leave the fields without statistics.
    let Some(count) = record_count
        .flatten()
        .and_then(|count| u64::try_from(count).ok())
    else {
        return Ok(());
    };
    let mut rows = load_table_stats(tx, table_id)?.columns;
    rows.retain(|row| !added.contains(&row.column_id));
    rows.extend(crate::metadata_writer::added_field_stats(
        columns, column_ids, added, count,
    ));
    store_table_column_stats(tx, table_id, rows)
}

/// Rewrite the stored bounds of a `FLOAT` column being widened to `DOUBLE`,
/// in every file's statistics and the table's, as official's
/// `WriteFloatWidenedStats` does: each bound becomes the text of the double
/// its float value widens to. The bounds are cleared instead when the
/// column's initial default does not survive the widening, or the column had
/// another type before `FLOAT`, whose files read as `DOUBLE` without `FLOAT`
/// rounding. Called before the column's new version is written.
fn widen_float_column_stats(
    tx: &Transaction<'_>,
    table_id: i64,
    column_id: i64,
    initial_default: Option<&str>,
) -> Result<()> {
    let types = {
        let mut statement = tx.prepare(
            "SELECT column_type FROM ducklake_column WHERE table_id = ? AND column_id = ?",
        )?;
        statement
            .query_map(params![table_id, column_id], |row| row.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?
    };
    let clear = !crate::stats_encode::default_survives_float_widening(initial_default)
        || types
            .iter()
            .any(|ty| !crate::types::types_equal_canonical(ty, "float32"));
    for (table, key) in [
        ("ducklake_file_column_stats", "data_file_id"),
        ("ducklake_table_column_stats", "column_id"),
    ] {
        let rows = {
            let mut statement = tx.prepare(&format!(
                "SELECT {key}, min_value, max_value FROM {table}
                 WHERE table_id = ? AND column_id = ?"
            ))?;
            statement
                .query_map(params![table_id, column_id], |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, Option<String>>(2)?,
                    ))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        for (id, min_value, max_value) in rows {
            let widen = |bound: Option<String>| {
                bound
                    .filter(|_| !clear)
                    .and_then(|text| crate::stats_encode::widen_float_bound(&text))
            };
            tx.execute(
                &format!(
                    "UPDATE {table} SET min_value = ?, max_value = ?
                     WHERE table_id = ? AND column_id = ? AND {key} = ?"
                ),
                params![widen(min_value), widen(max_value), table_id, column_id, id],
            )?;
        }
    }
    Ok(())
}

/// Whether the table's statistics were initialized before this write, as
/// official keys an inlined write's statistics on an existing
/// `ducklake_table_stats` row. This crate seeds that row with zeros when it
/// creates a table, so a seeded row counts once it has recorded a row
/// (`next_row_id > 0`) or the table has column statistics.
fn table_stats_initialized(tx: &Transaction<'_>, table_id: i64) -> Result<bool> {
    Ok(tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM ducklake_table_stats WHERE table_id = ? AND next_row_id > 0)
             OR EXISTS (SELECT 1 FROM ducklake_table_column_stats WHERE table_id = ?)",
        params![table_id, table_id],
        |row| row.get(0),
    )?)
}

/// Merge the statistics of `batches`, written inline to the table, into its
/// `ducklake_table_column_stats`, as official DuckLake does on an inlined write
/// (see [`crate::stats_encode::merge_inlined_column_stats`]). A NULL in one of
/// `snapshot_id_columns` is stored as `snapshot_id`.
#[expect(
    clippy::too_many_arguments,
    reason = "the statistics merge needs the table, its fields, the rows and the stats state"
)]
fn merge_inlined_table_column_stats(
    tx: &Transaction<'_>,
    table_id: i64,
    columns: &[ColumnDef],
    column_ids: &[i64],
    batches: &[RecordBatch],
    snapshot_id_columns: &[String],
    snapshot_id: i64,
    initialized: bool,
) -> Result<()> {
    let fields = crate::metadata_writer::catalog_fields(columns, column_ids)?;
    let inlined = crate::stats_encode::inlined_column_stats(batches, &fields, |i| {
        columns
            .get(i)
            .filter(|column| snapshot_id_columns.iter().any(|name| name == column.name()))
            .map(|_| datafusion::common::ScalarValue::Int64(Some(snapshot_id)))
    })?;
    let stored = crate::stats_encode::StoredTableStats {
        initialized,
        ..load_table_stats(tx, table_id)?
    };
    let new = [crate::stats_encode::new_inlined_column_stats(&inlined)];
    let candidates = crate::stats_encode::null_only_candidates(&stored, &new);
    let null_only = null_only_columns(tx, table_id, candidates)?;
    let merged = crate::stats_encode::merge_table_column_stats(stored, &null_only, &new, |id| {
        crate::metadata_writer::stat_kind_of(&fields, id)
    });
    store_table_column_stats(tx, table_id, merged)
}

/// Official's conflict check for a staged insert, `DELETE` or `UPDATE`
/// against every snapshot committed after its base snapshot and before
/// `snapshot_id`, per table and per data file (see [`staged_conflict`]).
fn check_staged_conflicts(
    tx: &Transaction<'_>,
    write: &StagedTableWrite,
    snapshot_id: i64,
) -> Result<()> {
    let changes = changes_between(tx, write.base_snapshot_id, snapshot_id)?;
    let files = FileChanges::of_staged(write);
    let other = other_file_changes(tx, Some(write.table_id), write.base_snapshot_id, &files)?;
    staged_conflict(write, &changes, &other).map_or(Ok(()), Err)
}

/// The `changes_made` of every snapshot after `base_snapshot` and before
/// `snapshot_id`, the commit's own.
fn changes_between(
    tx: &Transaction<'_>,
    base_snapshot: i64,
    snapshot_id: i64,
) -> Result<Vec<Option<String>>> {
    let mut statement = tx.prepare(
        "SELECT changes_made FROM ducklake_snapshot_changes
         WHERE snapshot_id > ? AND snapshot_id < ?",
    )?;
    Ok(statement
        .query_map(params![base_snapshot, snapshot_id], |row| {
            row.get::<_, Option<String>>(0)
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?)
}

/// The table the data files `deletes` delete from belong to: the table the
/// statement read, which a concurrent drop may have replaced under its name.
fn deleted_files_table(
    tx: &Transaction<'_>,
    table_id: i64,
    deletes: &[DeleteFileEntry],
) -> Result<i64> {
    let Some(entry) = deletes.first() else {
        return Ok(table_id);
    };
    let source: Option<i64> = tx
        .query_row(
            "SELECT table_id FROM ducklake_data_file WHERE data_file_id = ?",
            params![entry.data_file_id],
            |row| row.get(0),
        )
        .optional()?;
    Ok(source.unwrap_or(table_id))
}

/// Official's conflict check for a commit at `snapshot_id` making `ours` to
/// `table_id` and deleting from, dropping or compacting its data files
/// `files` (see [`commit_conflict`]).
fn check_table_conflicts(
    tx: &Transaction<'_>,
    table_id: i64,
    base_snapshot: i64,
    snapshot_id: i64,
    ours: TableChanges,
    files: &FileChanges,
) -> Result<()> {
    let changes = changes_between(tx, base_snapshot, snapshot_id)?;
    let other = other_file_changes(tx, Some(table_id), base_snapshot, files)?;
    let files = (!files.is_empty()).then_some((files, &other));
    commit_conflict(table_id, ours, files, &changes).map_or(Ok(()), Err)
}

fn apply_delete_entry(
    tx: &Transaction<'_>,
    table_id: i64,
    base_snapshot: i64,
    snapshot_id: i64,
    entry: &DeleteFileEntry,
) -> Result<()> {
    let target_live: Option<i64> = tx
        .query_row(
            "SELECT 1 FROM ducklake_data_file
             WHERE data_file_id = ? AND end_snapshot IS NULL",
            params![entry.data_file_id],
            |row| row.get(0),
        )
        .optional()?;
    if target_live.is_none() {
        return Err(crate::DuckLakeError::Conflict(format!(
            "UPDATE/DELETE on data file {} could not commit: the file is no longer live as of \
             the catalog's current head (retired since snapshot {base_snapshot}); re-open the \
             catalog at the latest snapshot and retry",
            entry.data_file_id
        )));
    }
    let current_delete: Option<i64> = tx
        .query_row(
            "SELECT delete_file_id FROM ducklake_delete_file
             WHERE data_file_id = ? AND end_snapshot IS NULL",
            params![entry.data_file_id],
            |row| row.get(0),
        )
        .optional()?;
    if current_delete != entry.expected_prev_delete_file {
        return Err(crate::DuckLakeError::Conflict(format!(
            "UPDATE/DELETE on data file {} could not commit: its live delete file changed from \
             {:?} to {current_delete:?} since snapshot {base_snapshot}; re-open the catalog at \
             the latest snapshot and retry",
            entry.data_file_id, entry.expected_prev_delete_file
        )));
    }
    if let Some(delete_file_id) = entry.expected_prev_delete_file {
        tx.execute(
            "UPDATE ducklake_delete_file SET end_snapshot = ?
             WHERE delete_file_id = ? AND end_snapshot IS NULL",
            params![snapshot_id, delete_file_id],
        )?;
    }
    let delete_file_id = reserve_file_ids(tx, 1)?[0];
    tx.execute(
        "INSERT INTO ducklake_delete_file
             (delete_file_id, data_file_id, table_id, path, path_is_relative,
              file_size_bytes, footer_size, delete_count, begin_snapshot)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        params![
            delete_file_id,
            entry.data_file_id,
            table_id,
            entry.delete.path.as_str(),
            entry.delete.path_is_relative,
            entry.delete.file_size_bytes,
            entry.delete.footer_size,
            entry.delete.delete_count,
            snapshot_id
        ],
    )?;
    Ok(())
}

/// The physical `ducklake_inlined_data_*` tables registered for the table, each
/// with its system column names. Mirrors the SQLite writer's `inlined_tables`.
fn inlined_tables(
    tx: &Transaction<'_>,
    table_id: i64,
) -> Result<Vec<(String, InlinedSystemColumns)>> {
    let mut statement =
        tx.prepare("SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id = ?")?;
    let names = statement
        .query_map(params![table_id], |row| row.get::<_, String>(0))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    drop(statement);
    names
        .into_iter()
        .map(|name| {
            let system = inlined_table_layout(tx, &name)?.system;
            Ok((name, system))
        })
        .collect()
}

/// Count the table's still-visible inlined rows across its registered physical
/// tables. Mirrors the SQLite writer's `live_inlined_row_count`.
fn live_inlined_row_count(tx: &Transaction<'_>, table_id: i64) -> Result<i64> {
    let mut total = 0;
    for (table_name, system) in inlined_tables(tx, table_id)? {
        let sql = format!(
            "SELECT COUNT(*) FROM {} WHERE {} IS NULL",
            quote_ident(&table_name),
            system.end_snapshot,
        );
        total += tx.query_row(&sql, [], |row| row.get::<_, i64>(0))?;
    }
    Ok(total)
}

/// End the referenced inlined rows at `snapshot_id`, fencing each against
/// `base_snapshot`. Mirrors the SQLite writer's `apply_inlined_deletes`
/// (used by the combined `commit_deletes` path).
fn apply_inlined_deletes(
    tx: &Transaction<'_>,
    table_id: i64,
    snapshot_id: i64,
    base_snapshot: i64,
    rows: &[InlinedRowRef],
) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let registered = inlined_tables(tx, table_id)?;
    for (name, system) in &registered {
        let sql = format!(
            "SELECT EXISTS(SELECT 1 FROM {} WHERE ({begin} > ? AND {begin} < ?) OR ({end} > ? AND {end} < ?))",
            quote_ident(name),
            begin = system.begin_snapshot,
            end = system.end_snapshot,
        );
        let changed: bool = tx.query_row(
            &sql,
            params![base_snapshot, snapshot_id, base_snapshot, snapshot_id],
            |row| row.get(0),
        )?;
        if changed {
            return Err(crate::DuckLakeError::Conflict(
                "inlined rows changed since the delete snapshot".to_string(),
            ));
        }
    }
    for (name, row_ids) in inlined_delete_groups(rows) {
        let Some((_, system)) = registered.iter().find(|(table, _)| table == name) else {
            return Err(crate::DuckLakeError::Conflict(format!(
                "inlined deletes reference unregistered table '{name}'"
            )));
        };
        let ids = row_ids
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "UPDATE {} SET {end} = ? WHERE {row_id} IN ({ids}) AND {end} IS NULL AND {begin} <> ?",
            quote_ident(name),
            end = system.end_snapshot,
            row_id = system.row_id,
            begin = system.begin_snapshot,
        );
        tx.execute(&sql, params![snapshot_id, snapshot_id])?;
    }
    Ok(())
}

/// The atomic commit point for a single-catalog write. Inserts the deferred
/// `ducklake_snapshot` row, finalizes the column generation surgically (stable
/// `column_id`s), classifies the commit as DDL vs pure data write to bump/carry
/// `schema_version`, and — for `Replace` — fences on the base snapshot and
/// retires the prior data generation. A faithful port of the SQLite writer's
/// `finalize_snapshot`; the only structural change is reading the current
/// columns into an owned `Vec` (dropping the prepared statement) before issuing
/// further writes on the same connection.
#[allow(clippy::too_many_arguments)]
fn finalize_snapshot(
    tx: &Transaction<'_>,
    table_id: i64,
    schema_name: &str,
    table_name: &str,
    columns: &[ColumnDef],
    column_ids: &[i64],
    mode: WriteMode,
    base_snapshot: i64,
    reserved_at_setup: bool,
) -> Result<i64> {
    let (snapshot_id, _) = insert_snapshot(tx)?;
    insert_new_table_rows(
        tx,
        snapshot_id,
        table_id,
        schema_name,
        table_name,
        base_snapshot,
        mode,
        reserved_at_setup,
    )?;
    finalize_table_snapshot(
        tx,
        snapshot_id,
        table_id,
        columns,
        column_ids,
        mode,
        base_snapshot,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_table_snapshot(
    tx: &Transaction<'_>,
    snapshot_id: i64,
    table_id: i64,
    columns: &[ColumnDef],
    column_ids: &[i64],
    mode: WriteMode,
    base_snapshot: i64,
    inserts: bool,
) -> Result<i64> {
    use std::collections::{HashMap, HashSet};
    let proposed = catalog_column_defs(columns)?;
    if proposed.len() != column_ids.len() {
        return Err(crate::DuckLakeError::InvalidConfig(format!(
            "column_ids has {} entries for {} catalog column nodes",
            column_ids.len(),
            proposed.len()
        )));
    }

    // Allocate the snapshot FIRST (carrying schema_version forward); corrected to
    // a DDL bump below once the commit is classified.
    let mut schema_version: i64 = tx.query_row(
        "SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = ?",
        params![snapshot_id],
        |row| row.get(0),
    )?;

    // The table's live columns ordered by column_order. Collected into an owned
    // Vec so the prepared statement is dropped before we mutate the same
    // connection. An empty set means a brand-new table (its creating write is DDL).
    let current: Vec<(i64, String, String, i64, bool, Option<i64>)> = {
        let mut stmt = tx.prepare(
            "SELECT column_id, column_name, column_type, column_order, nulls_allowed, parent_column
             FROM ducklake_column
             WHERE table_id = ? AND end_snapshot IS NULL
             ORDER BY column_order",
        )?;
        let mapped = stmt.query_map(params![table_id], |row| {
            let column_id: i64 = row.get(0)?;
            let name: String = row.get(1)?;
            let ty: String = row.get(2)?;
            let order: i64 = row.get(3)?;
            let nullable: Option<bool> = row.get(4)?;
            let parent_column: Option<i64> = row.get(5)?;
            Ok((
                column_id,
                name,
                ty,
                order,
                nullable.unwrap_or(true),
                parent_column,
            ))
        })?;
        mapped.collect::<std::result::Result<Vec<_>, duckdb::Error>>()?
    };
    let existing_catalog_columns = current
        .iter()
        .map(|column| ExistingCatalogColumn {
            column_id: column.0,
            name: column.1.clone(),
            ducklake_type: column.2.clone(),
            parent_column: column.5,
        })
        .collect::<Vec<_>>();
    let existing_nullability = current.iter().map(|column| column.4).collect::<Vec<_>>();
    let committed_ids = assign_column_ids(&proposed, &existing_catalog_columns, column_ids)?;
    if committed_ids != column_ids {
        return Err(crate::DuckLakeError::Conflict(
            "table columns were created concurrently with different field ids; retry the write"
                .to_string(),
        ));
    }

    if current.is_empty() {
        tx.execute("UPDATE ducklake_schema SET begin_snapshot = ? WHERE schema_id = (SELECT schema_id FROM ducklake_table WHERE table_id = ?) AND begin_snapshot = (SELECT begin_snapshot FROM ducklake_table WHERE table_id = ?)", params![snapshot_id, table_id, table_id])?;
        tx.execute(
            "UPDATE ducklake_table SET begin_snapshot = ? WHERE table_id = ?",
            params![snapshot_id, table_id],
        )?;
    }
    let is_ddl = current.is_empty()
        || catalog_columns_differ(
            &existing_catalog_columns,
            &existing_nullability,
            &proposed,
            column_ids,
        );
    if is_ddl {
        reject_new_reserved_columns(
            tx,
            table_id,
            &existing_catalog_columns,
            &proposed,
            column_ids,
        )?;
    }
    if is_ddl {
        // A DDL commit bumps schema_version (the insert only carried it forward).
        schema_version = bump_schema_version(tx, snapshot_id)?;
    }

    // Reconcile the column generation SURGICALLY so each column keeps a stable
    // column_id (== parquet field_id): end only removed columns, insert only new
    // ones, and leave unchanged columns (and their ids) in place.
    // Official refuses to drop a column its sort order references.
    let dropped =
        crate::metadata_writer::dropped_top_level_columns(&existing_catalog_columns, column_ids);
    if !dropped.is_empty() {
        let keys = tx
            .prepare(crate::sort::LIVE_SORT_KEYS_SQL)?
            .query_map(params![table_id], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        crate::sort::refuse_dropping_sort_columns(&keys, &dropped)?;
    }
    let proposed_ids = column_ids.iter().copied().collect::<HashSet<_>>();
    let mut current_by_id: HashMap<i64, (i64, bool, String)> = HashMap::new();
    for (column_id, _name, ty, order, nullable, _parent_id) in &current {
        if !proposed_ids.contains(column_id) {
            tx.execute(
                "UPDATE ducklake_column SET end_snapshot = ?
                 WHERE table_id = ? AND column_id = ? AND end_snapshot IS NULL",
                params![snapshot_id, table_id, column_id],
            )?;
        }
        current_by_id.insert(*column_id, (*order, *nullable, ty.clone()));
    }

    let existing_orders = current.iter().map(|column| column.3).collect::<Vec<_>>();
    let orders = crate::metadata_writer::proposed_column_orders(
        &existing_catalog_columns,
        &existing_orders,
        &proposed,
        column_ids,
    );
    for ((column, column_id), order) in proposed.iter().zip(column_ids).zip(orders) {
        let parent_id = column.parent_index.map(|index| column_ids[index]);
        match current_by_id.get(column_id) {
            // A data write leaves a live column's row as it is, as official's
            // does. A schema change that retypes it, changes its top-level
            // nullability or moves it records a new row version, keeping the
            // old one for time travel.
            Some((cur_order, cur_nullable, cur_type)) => {
                if !is_ddl {
                    continue;
                }
                let migrate_type = catalog_column_type_requires_migration(cur_type, column);
                let nullable = if column.parent_index.is_none() {
                    column.is_nullable
                } else {
                    *cur_nullable
                };
                if !migrate_type && *cur_order == order && *cur_nullable == nullable {
                    continue;
                }
                let column_type = if migrate_type {
                    column.ducklake_type.as_str()
                } else {
                    cur_type.as_str()
                };
                tx.execute(
                    "UPDATE ducklake_column SET end_snapshot = ?
                     WHERE table_id = ? AND column_id = ? AND end_snapshot IS NULL",
                    params![snapshot_id, table_id, column_id],
                )?;
                tx.execute(
                    "INSERT INTO ducklake_column
                         (column_id, table_id, column_name, column_type, column_order,
                          nulls_allowed, parent_column, begin_snapshot, initial_default,
                          default_value, default_value_type, default_value_dialect)
                     SELECT column_id, table_id, column_name, ?, ?, ?, parent_column, ?,
                            initial_default, default_value, default_value_type,
                            default_value_dialect
                     FROM ducklake_column
                     WHERE table_id = ? AND column_id = ? AND end_snapshot = ?
                     LIMIT 1",
                    params![
                        column_type,
                        order,
                        nullable,
                        snapshot_id,
                        table_id,
                        column_id,
                        snapshot_id
                    ],
                )?;
            },
            // Newly added column: insert it with its reserved id.
            None => {
                tx.execute(
                    "INSERT INTO ducklake_column
                          (column_id, table_id, column_name, column_type, column_order,
                           nulls_allowed, parent_column, begin_snapshot, initial_default,
                           default_value, default_value_type, default_value_dialect)
                      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    params![
                        column_id,
                        table_id,
                        column.name.as_str(),
                        column.ducklake_type.as_str(),
                        order,
                        column.is_nullable,
                        parent_id,
                        snapshot_id,
                        column.initial_default.as_deref(),
                        column.default_value.as_deref(),
                        column.default_value_type.as_deref(),
                        column.default_value_dialect.as_deref()
                    ],
                )?;
            },
        }
    }

    let added_fields: std::collections::BTreeSet<i64> = column_ids
        .iter()
        .copied()
        .filter(|id| !current_by_id.contains_key(id))
        .collect();
    if !current_by_id.is_empty() && !added_fields.is_empty() {
        write_added_field_stats(tx, table_id, &proposed, column_ids, &added_fields)?;
    }

    if mode == WriteMode::Replace {
        // Abort if a concurrent writer published a newer generation since begin.
        detect_replace_conflict(tx, table_id, base_snapshot, ConflictScope::Table)?;
        // Retire the prior data generation. A table gets its stats row with
        // its first rows, as official's `CREATE TABLE` writes none.
        retire_prior_generation(tx, table_id, snapshot_id)?;
    } else if inserts {
        // An insert refuses a drop, alter or delete of the table since its
        // base snapshot, as official's does; a stage that only deletes is
        // checked by its own rules.
        check_table_conflicts(
            tx,
            table_id,
            base_snapshot,
            snapshot_id,
            TableChanges::append(),
            &FileChanges::default(),
        )?;
    }

    // Record the schema-change ledger row for a DDL commit. A pure data write
    // carries schema_version forward and writes no row.
    if is_ddl {
        record_schema_version(tx, snapshot_id, schema_version, table_id)?;
        create_eager_inlined_table(tx, table_id, schema_version)?;
    }
    Ok(snapshot_id)
}

fn validate_staged_table(tx: &Transaction<'_>, write: &StagedTableWrite) -> Result<i64> {
    let schema_id: i64 = tx
        .query_row(
            "SELECT schema_id FROM ducklake_table
             WHERE table_id = ? AND end_snapshot IS NULL",
            params![write.table_id],
            |row| row.get(0),
        )
        .optional()?
        .ok_or_else(|| {
            crate::DuckLakeError::Conflict(format!(
                "multi-table write target {}.{} is no longer live",
                write.schema_name, write.table_name
            ))
        })?;
    let proposed = catalog_column_defs(&write.columns)?;
    let mut statement = tx.prepare(
        "SELECT column_id, column_name, column_type, nulls_allowed, parent_column
         FROM ducklake_column
         WHERE table_id = ? AND end_snapshot IS NULL
         ORDER BY column_order",
    )?;
    let current = statement
        .query_map(params![write.table_id], |row| {
            Ok((
                ExistingCatalogColumn {
                    column_id: row.get(0)?,
                    name: row.get(1)?,
                    ducklake_type: row.get(2)?,
                    parent_column: row.get(4)?,
                },
                row.get::<_, Option<bool>>(3)?.unwrap_or(true),
            ))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    drop(statement);
    if current.is_empty() && proposed.len() == write.column_ids.len() {
        return Ok(schema_id);
    }
    let (existing, nullability): (Vec<_>, Vec<_>) = current.into_iter().unzip();
    if !crate::metadata_writer::staged_columns_match(
        &existing,
        &nullability,
        &proposed,
        &write.column_ids,
    ) {
        return Err(crate::DuckLakeError::Conflict(format!(
            "multi-table write target {}.{} changed schema after staging",
            write.schema_name, write.table_name
        )));
    }
    Ok(schema_id)
}

fn has_live_data(tx: &Transaction<'_>, table_id: i64) -> Result<(bool, bool)> {
    let has_files: bool = tx.query_row(
        "SELECT EXISTS(
             SELECT 1 FROM ducklake_data_file
             WHERE table_id = ? AND end_snapshot IS NULL
         )",
        params![table_id],
        |row| row.get(0),
    )?;
    for (table_name, system) in inlined_tables(tx, table_id)? {
        let has_rows: bool = tx.query_row(
            &format!(
                "SELECT EXISTS(SELECT 1 FROM {} WHERE {} IS NULL)",
                quote_ident(&table_name),
                system.end_snapshot,
            ),
            [],
            |row| row.get(0),
        )?;
        if has_rows {
            return Ok((has_files, true));
        }
    }
    Ok((has_files, false))
}

fn commit_staged_files(
    tx: &Transaction<'_>,
    snapshot_id: i64,
    write: &StagedTableWrite,
    files: &[DataFileInfo],
) -> Result<()> {
    if files.is_empty() {
        return Err(crate::DuckLakeError::InvalidConfig(
            "multi-table file stage requires at least one file".to_string(),
        ));
    }
    let live_partition_id: Option<i64> = tx.query_row(
        "SELECT (SELECT partition_id FROM ducklake_partition_info
         WHERE table_id = ? AND end_snapshot IS NULL LIMIT 1)",
        params![write.table_id],
        |row| row.get(0),
    )?;
    for file in files {
        crate::metadata_writer::enforce_partition_fence(write.table_id, live_partition_id, file)?;
    }
    seed_stats_if_missing(tx, write.table_id)?;
    let mut next_row_id: i64 = tx.query_row(
        "SELECT next_row_id FROM ducklake_table_stats WHERE table_id = ?",
        params![write.table_id],
        |row| row.get(0),
    )?;
    let mut total_advance = 0i64;
    let mut total_records = 0i64;
    let mut total_bytes = 0i64;
    for file in files {
        let row_ids = crate::metadata_writer::allocate_row_id_start(next_row_id, file);
        let data_file_id = reserve_file_ids(tx, 1)?[0];
        tx.execute(
            "INSERT INTO ducklake_data_file
                 (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                  footer_size, record_count, row_id_start, begin_snapshot)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            params![
                data_file_id,
                write.table_id,
                file.path.as_str(),
                file.path_is_relative,
                file.file_size_bytes,
                file.footer_size,
                file.record_count,
                row_ids.stored,
                snapshot_id
            ],
        )?;
        insert_file_column_stats(tx, write.table_id, data_file_id, &file.column_stats)?;
        insert_partition_metadata(tx, write.table_id, data_file_id, file)?;
        next_row_id += row_ids.advance;
        total_advance += row_ids.advance;
        total_records += file.record_count;
        total_bytes += file.file_size_bytes;
    }
    merge_file_table_column_stats(
        tx,
        write.table_id,
        &crate::metadata_writer::catalog_fields(&write.columns, &write.column_ids)?,
        &crate::metadata_writer::file_column_stats(files),
    )?;
    tx.execute(
        "UPDATE ducklake_table_stats
         SET next_row_id = next_row_id + ?,
             record_count = record_count + ?,
             file_size_bytes = file_size_bytes + ?
         WHERE table_id = ?",
        params![total_advance, total_records, total_bytes, write.table_id],
    )?;
    Ok(())
}

/// The live column rows of `table_id`, each with its parent column id.
fn live_table_columns(
    tx: &Transaction<'_>,
    table_id: i64,
) -> Result<Vec<(crate::metadata_provider::DuckLakeTableColumn, Option<i64>)>> {
    table_columns_at(tx, table_id, i64::MAX)
}

/// The column rows of `table_id`, nested fields included, as of `snapshot_id`,
/// with their parent column ids.
fn table_columns_at(
    tx: &Transaction<'_>,
    table_id: i64,
    snapshot_id: i64,
) -> Result<Vec<(crate::metadata_provider::DuckLakeTableColumn, Option<i64>)>> {
    let mut statement = tx.prepare(
        "SELECT column_id, column_name, column_type, nulls_allowed, parent_column
         FROM ducklake_column
         WHERE table_id = ? AND begin_snapshot <= ?
           AND (end_snapshot IS NULL OR end_snapshot > ?)
         ORDER BY column_order",
    )?;
    let rows = statement
        .query_map(params![table_id, snapshot_id, snapshot_id], |row| {
            let nullable: Option<bool> = row.get(3)?;
            Ok((
                crate::metadata_provider::DuckLakeTableColumn::new(
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    nullable.unwrap_or(true),
                ),
                row.get::<_, Option<i64>>(4)?,
            ))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// Create the inlined data table `ducklake_inlined_data_{table_id}_{schema_version}`
/// holding `fields` after the system columns, as official's DDL does, and
/// register it. Returns its name.
fn create_inlined_data_table(
    tx: &Transaction<'_>,
    table_id: i64,
    schema_version: i64,
    fields: &[(String, DataType, String)],
) -> Result<String> {
    let physical_name = format!("ducklake_inlined_data_{table_id}_{schema_version}");
    let system = catalog_inlined_system_columns(tx)?;
    let mut ddl = format!(
        "CREATE TABLE IF NOT EXISTS {} ({} BIGINT, {} BIGINT, {} BIGINT",
        quote_ident(&physical_name),
        system.row_id,
        system.begin_snapshot,
        system.end_snapshot,
    );
    for (name, data_type, ducklake_type) in fields {
        ddl.push_str(", ");
        ddl.push_str(&quote_ident(name));
        ddl.push(' ');
        ddl.push_str(&inlined_duckdb_type(data_type, ducklake_type)?);
    }
    ddl.push(')');
    tx.execute(&ddl, [])?;
    ensure_duckdb_physical_indexes(tx, table_id, &physical_name)?;
    tx.execute(
        "INSERT INTO ducklake_inlined_data_tables (table_id, table_name, schema_version)
         SELECT ?, ?, ? WHERE NOT EXISTS (
             SELECT 1 FROM ducklake_inlined_data_tables
             WHERE table_id = ? AND schema_version = ?
         )",
        params![table_id, physical_name.as_str(), schema_version, table_id, schema_version],
    )?;
    Ok(physical_name)
}

/// The `data_inlining_row_limit` in effect for the live table `table_id`;
/// `0` when it is not live.
fn table_inlining_limit(tx: &Transaction<'_>, table_id: i64) -> Result<usize> {
    let Some(schema_id): Option<i64> = tx
        .query_row(
            "SELECT schema_id FROM ducklake_table WHERE table_id = ? AND end_snapshot IS NULL",
            params![table_id],
            |row| row.get(0),
        )
        .optional()?
    else {
        return Ok(0);
    };
    let mut statement = tx.prepare(
        "SELECT scope, scope_id, value FROM ducklake_metadata
         WHERE key = 'data_inlining_row_limit'",
    )?;
    let settings = statement
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
        .collect::<std::result::Result<Vec<(Option<String>, Option<i64>, String)>, _>>()?;
    crate::metadata_writer::effective_inlining_limit(&settings, schema_id, table_id)
}

/// Refuse a `set_columns` that gives `table_id` a top-level column whose name
/// the catalog's DuckLake format reserves and the table does not have, by the
/// rule of [`reject_new_reserved_columns`]. It reads the live columns, so it
/// runs before they are ended.
fn reject_reserved_set_columns(
    tx: &Transaction<'_>,
    table_id: i64,
    proposed: &[crate::metadata_writer::CatalogColumnDef],
) -> Result<()> {
    let system = catalog_inlined_system_columns(tx)?;
    let live = tx
        .prepare(
            "SELECT column_name FROM ducklake_column
             WHERE table_id = ? AND end_snapshot IS NULL AND parent_column IS NULL",
        )?
        .query_map(params![table_id], |row| row.get::<_, String>(0))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let Some(column) = crate::metadata_writer::new_reserved_name(&live, proposed, system) else {
        return Ok(());
    };
    if !system.reserves_prefix() && table_inlining_limit(tx, table_id)? == 0 {
        return Ok(());
    }
    Err(crate::metadata_writer::reserved_column_error(
        &column,
        system.reserves_prefix(),
    ))
}

/// Refuse a commit that creates `table_id` with, or adds to it, a top-level
/// column whose name the catalog's DuckLake format reserves, as official
/// refuses `CREATE TABLE`, `ADD COLUMN` and `RENAME COLUMN`: in 1.1 any name
/// starting with `_ducklake_`, at any inlining limit; in 1.0 an inlined data
/// table's system column name, while the table's inlining limit is above `0`.
/// It also refuses a new column whose type the catalog's DuckLake format
/// does not hold.
fn reject_new_reserved_columns(
    tx: &Transaction<'_>,
    table_id: i64,
    existing: &[ExistingCatalogColumn],
    proposed: &[crate::metadata_writer::CatalogColumnDef],
    column_ids: &[i64],
) -> Result<()> {
    let system = catalog_inlined_system_columns(tx)?;
    crate::metadata_writer::require_format_holds_new_columns(
        existing, proposed, column_ids, system,
    )?;
    let Some(column) = crate::metadata_writer::new_reserved_column(existing, proposed, system)
    else {
        return Ok(());
    };
    if !system.reserves_prefix() && table_inlining_limit(tx, table_id)? == 0 {
        return Ok(());
    }
    Err(crate::metadata_writer::reserved_column_error(
        &column,
        system.reserves_prefix(),
    ))
}

/// Official's eager inlined data table: a commit that creates `table_id` or
/// changes its columns or partitioning creates the inlined data table of its
/// `schema_version` while the table's `data_inlining_row_limit` is above `0`
/// and its columns can be inlined (`WriteNewInlinedTables`). On a DuckDB
/// catalog official then drops the table's latest earlier inlined data table
/// when it holds no row, live or ended (`DropInlinedTableIfEmpty`).
fn create_eager_inlined_table(
    tx: &Transaction<'_>,
    table_id: i64,
    schema_version: i64,
) -> Result<()> {
    if table_inlining_limit(tx, table_id)? == 0 {
        return Ok(());
    }
    let columns = live_table_columns(tx, table_id)?;
    let system = catalog_inlined_system_columns(tx)?;
    let Some(fields) =
        crate::metadata_writer::inlinable_columns(columns, system, None, duckdb_type_inlines)?
    else {
        return Ok(());
    };
    let replaced: Option<(String, i64)> = tx
        .query_row(
            crate::metadata_writer::SQL_LATEST_INLINED_TABLE,
            params![table_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    create_inlined_data_table(tx, table_id, schema_version, &fields)?;
    let Some((replaced, replaced_version)) = replaced else {
        return Ok(());
    };
    if replaced_version >= schema_version {
        return Ok(());
    }
    let quoted = quote_ident(&replaced);
    let has_rows = tx
        .query_row(&format!("SELECT 1 FROM {quoted} LIMIT 1"), [], |_| Ok(()))
        .optional()?
        .is_some();
    if !has_rows {
        tx.execute(
            "DELETE FROM ducklake_inlined_data_tables WHERE table_id = ? AND schema_version = ?",
            params![table_id, replaced_version],
        )?;
        tx.execute_batch(&format!("DROP TABLE IF EXISTS {quoted}"))?;
    }
    Ok(())
}

/// The inlined data table rows of `table_id` written at `snapshot_id` go to,
/// chosen and when needed created as official's `WriteNewInlinedData` does
/// (see [`crate::metadata_writer::inlined_insert_table`]). A latest table that
/// does not hold `fields` fails the insert, as official's insert into it fails.
fn inlined_insert_table(
    tx: &Transaction<'_>,
    table_id: i64,
    snapshot_id: i64,
    fields: &[(String, DataType, String)],
) -> Result<String> {
    use crate::metadata_writer::{InlinedInsertState, InlinedInsertTable};
    let latest: Option<(String, i64)> = tx
        .query_row(
            crate::metadata_writer::SQL_LATEST_INLINED_TABLE,
            params![table_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let state = tx.query_row(
        crate::metadata_writer::SQL_INLINED_INSERT_VERSIONS,
        params![
            table_id,
            snapshot_id,
            table_id,
            snapshot_id,
            snapshot_id,
            snapshot_id,
            snapshot_id
        ],
        |row| {
            Ok(InlinedInsertState {
                latest,
                creation: row.get(0)?,
                last_change: row.get(1)?,
                schema_changes: row.get::<_, i64>(2)? > 0,
                commit_schema_version: row.get(3)?,
                previous_schema_version: row.get(4)?,
            })
        },
    )?;
    match crate::metadata_writer::inlined_insert_table(&state) {
        InlinedInsertTable::Latest(name) => {
            let mut statement = tx.prepare("SELECT name FROM pragma_table_info(?) ORDER BY cid")?;
            let present = statement
                .query_map(params![name.as_str()], |row| row.get::<_, String>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let matches = present.len() == fields.len() + 3
                && present[3..]
                    .iter()
                    .zip(fields)
                    .all(|(stored, (name, _, _))| stored == name);
            if !matches {
                return Err(crate::metadata_writer::inlined_table_shape_error(
                    &name,
                    present.len(),
                    fields.len() + 3,
                ));
            }
            ensure_duckdb_physical_indexes(tx, table_id, &name)?;
            Ok(name)
        },
        InlinedInsertTable::New {
            schema_version,
            snapshot_schema_version,
        } => {
            tx.execute(
                "UPDATE ducklake_snapshot SET schema_version = ? WHERE snapshot_id = ?",
                params![snapshot_schema_version, snapshot_id],
            )?;
            create_inlined_data_table(tx, table_id, schema_version, fields)
        },
    }
}

fn commit_staged_inline(
    tx: &Transaction<'_>,
    snapshot_id: i64,
    write: &StagedTableWrite,
    batches: &[RecordBatch],
) -> Result<()> {
    enforce_inline_partition_fence(tx, write.table_id, write.base_snapshot_id)?;
    let record_count: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if record_count == 0 {
        return Err(crate::DuckLakeError::InvalidConfig(
            "multi-table inline stage requires at least one row".to_string(),
        ));
    }
    let schema = batches[0].schema();
    let fields = write
        .columns
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| {
            (
                column.name().to_string(),
                field.data_type().clone(),
                column.ducklake_type().to_string(),
            )
        })
        .collect::<Vec<_>>();
    let physical_name = inlined_insert_table(tx, write.table_id, snapshot_id, &fields)?;
    let system = inlined_table_layout(tx, &physical_name)?.system;
    let stats_initialized = table_stats_initialized(tx, write.table_id)?;
    seed_stats_if_missing(tx, write.table_id)?;
    let mut row_id: i64 = tx.query_row(
        "SELECT next_row_id FROM ducklake_table_stats WHERE table_id = ?",
        params![write.table_id],
        |row| row.get(0),
    )?;
    let column_list = write
        .columns
        .iter()
        .map(|column| quote_ident(column.name()))
        .collect::<Vec<_>>()
        .join(", ");
    let mut written = 0usize;
    for batch in batches {
        for batch_row in 0..batch.num_rows() {
            let encoded = batch
                .columns()
                .iter()
                .zip(&write.columns)
                .zip(schema.fields())
                .map(|((array, column), field)| {
                    if write
                        .snapshot_id_columns
                        .iter()
                        .any(|name| name == column.name())
                        && array.is_null(batch_row)
                    {
                        Ok(EncodedDuckdbValue {
                            sql: inlined_duckdb_value_sql(
                                field.data_type(),
                                column.ducklake_type(),
                            )?,
                            binds: vec![Value::BigInt(snapshot_id)],
                        })
                    } else {
                        encode_duckdb_value(array.as_ref(), batch_row, column.ducklake_type(), 0)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let value_list = encoded
                .iter()
                .map(|value| value.sql.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let insert_sql = format!(
                "INSERT INTO {} ({}, {}, {}, {}) \
                 VALUES (?, ?, ?, {})",
                quote_ident(&physical_name),
                system.row_id,
                system.begin_snapshot,
                system.end_snapshot,
                column_list,
                value_list
            );
            let stored_row_id = match write.kept_inlined_row_id(written) {
                Some(kept) => kept,
                None => {
                    row_id += 1;
                    row_id - 1
                },
            };
            let mut values = Vec::new();
            values.push(Value::BigInt(stored_row_id));
            values.push(Value::BigInt(snapshot_id));
            values.push(Value::Null);
            for value in encoded {
                values.extend(value.binds);
            }
            tx.execute(&insert_sql, params_from_iter(values))?;
            written += 1;
        }
    }
    merge_inlined_table_column_stats(
        tx,
        write.table_id,
        &write.columns,
        &write.column_ids,
        batches,
        &write.snapshot_id_columns,
        snapshot_id,
        stats_initialized,
    )?;
    let record_count = i64::try_from(record_count).map_err(|_| {
        crate::DuckLakeError::InvalidConfig("multi-table inline row count exceeds i64".to_string())
    })?;
    // Kept row ids were drawn when the rows were first written.
    let advance = write.drawn_inlined_row_ids(record_count);
    tx.execute(
        "UPDATE ducklake_table_stats
         SET next_row_id = next_row_id + ?, record_count = record_count + ?
         WHERE table_id = ?",
        params![advance, record_count, write.table_id],
    )?;
    Ok(())
}

fn apply_staged_inlined_deletes(
    tx: &Transaction<'_>,
    snapshot_id: i64,
    write: &StagedTableWrite,
) -> Result<()> {
    apply_inlined_deletes(
        tx,
        write.table_id,
        snapshot_id,
        write.base_snapshot_id,
        &write.inlined_deletes,
    )
}

/// Record `deletes` in `ducklake_inlined_delete_<table_id>`, creating it as
/// official DuckLake does. Aborts when a target data file is no longer live;
/// the caller has checked the table-level conflicts ([`table_conflict`]).
fn apply_inlined_file_deletes(
    tx: &Transaction<'_>,
    table_id: i64,
    snapshot_id: i64,
    base_snapshot: i64,
    deletes: &[InlinedFileDelete],
) -> Result<()> {
    if deletes.is_empty() {
        return Ok(());
    }
    for delete in deletes {
        let live: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM ducklake_data_file
                 WHERE data_file_id = ? AND table_id = ? AND end_snapshot IS NULL",
                params![delete.data_file_id, table_id],
                |row| row.get(0),
            )
            .optional()?;
        if live.is_none() {
            return Err(crate::DuckLakeError::Conflict(format!(
                "data file {} is no longer live since snapshot {base_snapshot}; re-open the \
                 catalog and retry the statement",
                delete.data_file_id
            )));
        }
    }
    let table = crate::metadata_provider::inlined_delete_table_name(table_id)?;
    tx.execute(
        &format!(
            "CREATE TABLE IF NOT EXISTS {} (file_id BIGINT, row_id BIGINT, begin_snapshot BIGINT)",
            quote_ident(&table)
        ),
        [],
    )?;
    let insert = format!(
        "INSERT INTO {} (file_id, row_id, begin_snapshot) VALUES (?, ?, ?)",
        quote_ident(&table)
    );
    let mut statement = tx.prepare(&insert)?;
    for delete in deletes {
        for position in &delete.positions {
            statement.execute(params![delete.data_file_id, position, snapshot_id])?;
        }
    }
    Ok(())
}

/// End each of `files` at `snapshot_id`, leaving its live delete file as it
/// is, as official's `DropDataFiles` does; the commit lowers the table's
/// statistics by them first (see [`apply_dropped_data_file_stats`]). Aborts when a file is no longer
/// live or its live delete file changed.
fn drop_data_files(
    tx: &Transaction<'_>,
    table_id: i64,
    snapshot_id: i64,
    base_snapshot: i64,
    files: &[DroppedDataFile],
) -> Result<()> {
    for file in files {
        let current: Option<i64> = tx
            .query_row(
                "SELECT delete_file_id FROM ducklake_delete_file
                 WHERE data_file_id = ? AND end_snapshot IS NULL",
                params![file.data_file_id],
                |row| row.get(0),
            )
            .optional()?;
        let ended = tx.execute(
            "UPDATE ducklake_data_file SET end_snapshot = ?
             WHERE data_file_id = ? AND table_id = ? AND end_snapshot IS NULL",
            params![snapshot_id, file.data_file_id, table_id],
        )?;
        if ended != 1 || current != file.expected_delete_file {
            return Err(crate::DuckLakeError::Conflict(format!(
                "data file {} or its delete file changed since snapshot {base_snapshot}; \
                 re-open the catalog and retry the statement",
                file.data_file_id
            )));
        }
    }
    Ok(())
}

impl DuckdbMetadataWriter {
    pub(crate) fn list_scheduled_for_deletion(
        &self,
        criteria: &CleanupCriteria,
    ) -> Result<Vec<ScheduledFile>> {
        let conn = self.connection();
        let (sql, cutoff) = match criteria {
            CleanupCriteria::All => (
                "SELECT data_file_id, path, path_is_relative \
                 FROM ducklake_files_scheduled_for_deletion",
                None,
            ),
            CleanupCriteria::OlderThan(cutoff) => (
                "SELECT data_file_id, path, path_is_relative \
                 FROM ducklake_files_scheduled_for_deletion \
                 WHERE schedule_start < CAST(? AS TIMESTAMPTZ)",
                Some(format_sql_timestamptz(cutoff)),
            ),
        };
        let mut statement = conn.prepare(sql)?;
        let decode = |row: &duckdb::Row<'_>| {
            Ok(ScheduledFile {
                data_file_id: row.get(0)?,
                path: row.get(1)?,
                path_is_relative: row.get(2)?,
                // Single-catalog layout — see the SQLite writer.
                scheduled_by_owner: None,
            })
        };
        let files = if let Some(cutoff) = cutoff {
            statement
                .query_map([cutoff], decode)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            statement
                .query_map([], decode)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        Ok(files)
    }

    pub(crate) fn remove_scheduled(&self, ids: &[i64]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let conn = self.connection();
        conn.execute_batch(&format!(
            "DELETE FROM ducklake_files_scheduled_for_deletion \
             WHERE data_file_id IN ({})",
            id_list(ids),
        ))?;
        Ok(())
    }

    pub(crate) fn list_referenced_paths(&self) -> Result<Vec<(String, bool)>> {
        let conn = self.connection();
        let sql = format!(
            "SELECT {RESOLVED_PATH} AS path, {REL_FLAG} AS path_is_relative \
             FROM ducklake_data_file AS df \
             JOIN ducklake_table AS t ON t.table_id = df.table_id \
             JOIN ducklake_schema AS s ON s.schema_id = t.schema_id \
             UNION ALL \
             SELECT {RESOLVED_PATH} AS path, {REL_FLAG} AS path_is_relative \
             FROM ducklake_delete_file AS df \
             JOIN ducklake_table AS t ON t.table_id = df.table_id \
             JOIN ducklake_schema AS s ON s.schema_id = t.schema_id \
             UNION ALL \
             SELECT path, path_is_relative \
             FROM ducklake_files_scheduled_for_deletion",
        );
        let mut statement = conn.prepare(&sql)?;
        let paths = statement
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(paths)
    }
}

impl DuckdbMetadataWriter {
    /// The `(scope, scope_id, value)` rows storing option `key`, with the
    /// live ids of `schema_name` and its `table_name` when they exist.
    #[allow(clippy::type_complexity)]
    fn scoped_setting_rows(
        &self,
        schema_name: &str,
        table_name: &str,
        key: &str,
    ) -> Result<(
        Vec<(Option<String>, Option<i64>, String)>,
        Option<i64>,
        Option<i64>,
    )> {
        let conn = self.connection();
        let schema_id: Option<i64> = conn
            .query_row(
                "SELECT schema_id FROM ducklake_schema
                 WHERE schema_name = ? AND end_snapshot IS NULL",
                params![schema_name],
                |row| row.get(0),
            )
            .optional()?;
        let table_id: Option<i64> = match schema_id {
            Some(schema_id) => conn
                .query_row(
                    "SELECT table_id FROM ducklake_table
                     WHERE schema_id = ? AND table_name = ? AND end_snapshot IS NULL",
                    params![schema_id, table_name],
                    |row| row.get(0),
                )
                .optional()?,
            None => None,
        };
        let settings = conn
            .prepare("SELECT scope, scope_id, value FROM ducklake_metadata WHERE key = ?")?
            .query_map(params![key], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })?
            .collect::<std::result::Result<Vec<(Option<String>, Option<i64>, String)>, _>>()?;
        Ok((settings, schema_id, table_id))
    }
}

impl MetadataWriter for DuckdbMetadataWriter {
    fn maintenance(&self) -> Option<&dyn crate::maintenance::CatalogMaintenance> {
        Some(self)
    }

    fn supports_update(&self) -> bool {
        true
    }

    fn supports_inlined_row_mutations(&self) -> bool {
        true
    }

    fn drop_empty_superseded_inlined_tables(&self) -> Result<()> {
        let mut conn = self.connection();
        // One transaction: a registry row and its physical table go together.
        let tx = conn.transaction()?;
        // A catalog this crate's writer created before data inlining has no registry,
        // and so nothing to drop.
        if !self.metadata_provider().has_inlined_data_registry(&tx)? {
            return Ok(());
        }
        let targets = {
            let mut statement = tx.prepare(SUPERSEDED_INLINED_TABLES_SQL)?;
            statement
                .query_map([], |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        for (table_id, schema_version, table_name) in targets {
            let quoted = quote_ident(&table_name);
            let rows: i64 = tx.query_row(&format!("SELECT COUNT(*) FROM {quoted}"), [], |row| {
                row.get(0)
            })?;
            if rows != 0 {
                continue;
            }
            tx.execute(
                "DELETE FROM ducklake_inlined_data_tables
                 WHERE table_id = ? AND schema_version = ?",
                params![table_id, schema_version],
            )?;
            tx.execute_batch(&format!("DROP TABLE IF EXISTS {quoted}"))?;
        }
        tx.commit()?;
        Ok(())
    }

    fn catalog_encrypted(&self) -> Result<bool> {
        let connection = self.connection();
        let mut statement = connection.prepare(
            "SELECT value FROM ducklake_metadata WHERE key = 'encrypted' AND scope IS NULL",
        )?;
        let values = statement
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<duckdb::Result<Vec<_>>>()?;
        crate::metadata_writer::encrypted_option(&values)
    }

    fn head_snapshot(&self) -> Result<Option<i64>> {
        Ok(self.connection().query_row(
            "SELECT MAX(snapshot_id) FROM ducklake_snapshot",
            [],
            |row| row.get(0),
        )?)
    }

    fn create_snapshot(&self) -> Result<i64> {
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        // A bare snapshot carries no schema change of its own → carry
        // schema_version forward (no DDL bump, no ledger row).
        let (snapshot_id, _schema_version) = insert_snapshot(&tx)?;
        tx.commit()?;
        Ok(snapshot_id)
    }

    fn set_global_setting(&self, key: &str, value: &str) -> Result<()> {
        // Option names are case-insensitive; official stores them lowercased.
        let key = key.to_ascii_lowercase();
        let key = key.as_str();
        let value = crate::metadata_writer::normalize_setting_value(key, value)?;
        let value = value.as_str();
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        if enables_inlining(key, value) {
            let columns = tx
                .prepare(SQL_GLOBAL_INLINING_COLUMNS)?
                .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
                .collect::<std::result::Result<Vec<(String, String)>, _>>()?;
            let system = crate::metadata_provider_duckdb::catalog_inlined_system_columns(&tx)?;
            reject_reserved_inlining_columns(&columns, system)?;
        }
        tx.execute(
            "DELETE FROM ducklake_metadata WHERE key = ? AND scope IS NULL",
            params![key],
        )?;
        tx.execute(
            "INSERT INTO ducklake_metadata (key, value, scope, scope_id) VALUES (?, ?, NULL, NULL)",
            params![key, value],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn data_inlining_row_limit(&self) -> Option<usize> {
        self.data_inlining_row_limit
    }

    fn table_data_inlining_row_limit(&self, schema_name: &str, table_name: &str) -> Result<usize> {
        let (settings, schema_id, table_id) =
            self.scoped_setting_rows(schema_name, table_name, "data_inlining_row_limit")?;
        // With this writer's limit in effect, as every call of it has.
        let _scope =
            crate::metadata_writer::WriterInliningLimitScope::enter(self.data_inlining_row_limit);
        crate::metadata_writer::effective_inlining_limit_of(&settings, schema_id, table_id)
    }

    fn table_setting(
        &self,
        schema_name: &str,
        table_name: &str,
        key: &str,
    ) -> Result<Option<String>> {
        let (settings, schema_id, table_id) =
            self.scoped_setting_rows(schema_name, table_name, key)?;
        Ok(crate::metadata_writer::scoped_setting_of(
            &settings, schema_id, table_id,
        ))
    }

    fn set_schema_setting(&self, schema_id: i64, key: &str, value: &str) -> Result<()> {
        // Option names are case-insensitive; official stores them lowercased.
        let key = key.to_ascii_lowercase();
        let value = crate::metadata_writer::normalize_scoped_setting_value(&key, value)?;
        let value = value.as_str();
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM ducklake_schema WHERE schema_id = ? AND end_snapshot IS NULL)",
            params![schema_id],
            |row| row.get(0),
        )?;
        if !exists {
            return Err(crate::DuckLakeError::SchemaNotFound(schema_id.to_string()));
        }
        if enables_inlining(&key, value) {
            let columns = tx
                .prepare(crate::metadata_writer::SQL_SCHEMA_INLINING_COLUMNS)?
                .query_map(params![schema_id], |row| Ok((row.get(0)?, row.get(1)?)))?
                .collect::<std::result::Result<Vec<(String, String)>, _>>()?;
            let system = crate::metadata_provider_duckdb::catalog_inlined_system_columns(&tx)?;
            reject_reserved_inlining_columns(&columns, system)?;
        }
        tx.execute(
            "DELETE FROM ducklake_metadata WHERE key = ? AND scope = 'schema' AND scope_id = ?",
            params![key, schema_id],
        )?;
        tx.execute(
            "INSERT INTO ducklake_metadata (key, value, scope, scope_id) VALUES (?, ?, 'schema', ?)",
            params![key, value, schema_id],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn set_table_setting(&self, table_id: i64, key: &str, value: &str) -> Result<()> {
        // Option names are case-insensitive; official stores them lowercased.
        let key = key.to_ascii_lowercase();
        let value = crate::metadata_writer::normalize_scoped_setting_value(&key, value)?;
        let value = value.as_str();
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM ducklake_table WHERE table_id = ? AND end_snapshot IS NULL)",
            params![table_id],
            |row| row.get(0),
        )?;
        if !exists {
            return Err(crate::DuckLakeError::TableNotFound(table_id.to_string()));
        }
        if enables_inlining(&key, value) {
            let columns = tx
                .prepare(SQL_TABLE_INLINING_COLUMNS)?
                .query_map(params![table_id], |row| Ok((row.get(0)?, row.get(1)?)))?
                .collect::<std::result::Result<Vec<(String, String)>, _>>()?;
            let system = crate::metadata_provider_duckdb::catalog_inlined_system_columns(&tx)?;
            reject_reserved_inlining_columns(&columns, system)?;
        }
        tx.execute(
            "DELETE FROM ducklake_metadata WHERE key = ? AND scope = 'table' AND scope_id = ?",
            params![key, table_id],
        )?;
        tx.execute(
            "INSERT INTO ducklake_metadata (key, value, scope, scope_id) VALUES (?, ?, 'table', ?)",
            params![key, value, table_id],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn set_inlined_index_columns(&self, table_id: i64, columns: &[String]) -> Result<()> {
        let value = encode_inlined_index_columns(columns)?;
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let mut statement = tx.prepare(
            "SELECT column_name FROM ducklake_column
             WHERE table_id = ? AND end_snapshot IS NULL AND parent_column IS NULL",
        )?;
        let available = statement
            .query_map(params![table_id], |row| row.get::<_, String>(0))?
            .collect::<std::result::Result<std::collections::HashSet<_>, _>>()?;
        drop(statement);
        if available.is_empty() {
            return Err(crate::DuckLakeError::TableNotFound(table_id.to_string()));
        }
        validate_inlined_index_columns(columns, &available)?;
        let existing: Option<String> = tx
            .query_row(
                "SELECT value FROM ducklake_metadata
                 WHERE key = ? AND scope = 'table' AND scope_id = ?",
                params![INLINED_INDEX_COLUMNS_SETTING, table_id],
                |row| row.get(0),
            )
            .optional()?;
        if existing.as_deref() == Some(value.as_str()) {
            tx.commit()?;
            return Ok(());
        }
        tx.execute(
            "DELETE FROM ducklake_metadata
             WHERE key = ? AND scope = 'table' AND scope_id = ?",
            params![INLINED_INDEX_COLUMNS_SETTING, table_id],
        )?;
        tx.execute(
            "INSERT INTO ducklake_metadata (key, value, scope, scope_id)
             VALUES (?, ?, 'table', ?)",
            params![INLINED_INDEX_COLUMNS_SETTING, value, table_id],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn ensure_inlined_indexes(&self, table_id: i64) -> Result<()> {
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let mut statement =
            tx.prepare("SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id = ?")?;
        let physical_tables = statement
            .query_map(params![table_id], |row| row.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(statement);
        duckdb_inlined_index_columns(&tx, table_id)?;
        for physical_table in physical_tables {
            ensure_duckdb_physical_indexes(&tx, table_id, &physical_table)?;
        }
        tx.commit()?;
        Ok(())
    }

    fn with_commit_lock(
        &self,
        _identity: &str,
        operation: Box<dyn FnOnce() -> Result<()> + '_>,
    ) -> Result<()> {
        if self.catalog_path == ":memory:" {
            let _guard = self.commit_lock.lock().map_err(|_| {
                crate::DuckLakeError::Internal("DuckDB commit lock is poisoned".to_string())
            })?;
            return operation();
        }

        let lock_path = format!("{}.commit.lock", self.catalog_path);
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .truncate(false)
            .write(true)
            .open(lock_path)?;
        lock_file.lock()?;
        let result = operation();
        let unlock = lock_file.unlock();
        match (result, unlock) {
            (Ok(()), Ok(())) => Ok(()),
            (Ok(()), Err(e)) => Err(e.into()),
            (Err(e), _) => Err(e),
        }
    }

    fn get_or_create_schema(
        &self,
        name: &str,
        path: Option<&str>,
        snapshot_id: i64,
    ) -> Result<(i64, bool)> {
        validate_name(name, "Schema")?;
        let mut conn = self.connection();
        let tx = conn.transaction()?;

        let existing: Option<i64> = tx
            .query_row(
                "SELECT schema_id FROM ducklake_schema
                 WHERE schema_name = ? AND end_snapshot IS NULL",
                params![name],
                |row| row.get(0),
            )
            .optional()?;

        if let Some(schema_id) = existing {
            tx.commit()?;
            return Ok((schema_id, false));
        }

        let schema_path = directory_path(path.unwrap_or(name));
        let schema_id = reserve_ids_of(&tx, IdAllocator::Catalog, 1)?;
        tx.execute(
            "INSERT INTO ducklake_schema
                 (schema_id, schema_uuid, schema_name, path, path_is_relative, begin_snapshot)
             VALUES (?, uuidv7(), ?, ?, true, ?)",
            params![schema_id, name, schema_path, snapshot_id],
        )?;
        record_snapshot_changes(
            &tx,
            snapshot_id,
            &format!("created_schema:{}", quote_snapshot_name(name)),
            &SnapshotCommitMetadata::default(),
        )?;
        tx.commit()?;
        Ok((schema_id, true))
    }

    fn get_or_create_table(
        &self,
        schema_id: i64,
        name: &str,
        path: Option<&str>,
        snapshot_id: i64,
    ) -> Result<(i64, bool)> {
        validate_name(name, "Table")?;
        let mut conn = self.connection();
        let tx = conn.transaction()?;

        let existing: Option<i64> = tx
            .query_row(
                "SELECT table_id FROM ducklake_table
                 WHERE schema_id = ? AND table_name = ? AND end_snapshot IS NULL",
                params![schema_id, name],
                |row| row.get(0),
            )
            .optional()?;

        if let Some(table_id) = existing {
            tx.commit()?;
            return Ok((table_id, false));
        }

        let schema_name: String = tx.query_row(
            "SELECT schema_name FROM ducklake_schema WHERE schema_id = ?",
            params![schema_id],
            |row| row.get(0),
        )?;

        let table_path = directory_path(path.unwrap_or(name));
        let table_id = reserve_ids_of(&tx, IdAllocator::Catalog, 1)?;
        tx.execute(
            "INSERT INTO ducklake_table
                 (table_id, table_uuid, schema_id, table_name, path, path_is_relative,
                  begin_snapshot)
             VALUES (?, uuidv7(), ?, ?, ?, true, ?)",
            params![table_id, schema_id, name, table_path, snapshot_id],
        )?;
        record_snapshot_changes(
            &tx,
            snapshot_id,
            &format!("created_table:{}", quote_snapshot_table(&schema_name, name)),
            &SnapshotCommitMetadata::default(),
        )?;
        tx.commit()?;
        Ok((table_id, true))
    }

    fn promote_column_type(
        &self,
        table_id: i64,
        column_name: &str,
        new_ducklake_type: &str,
    ) -> Result<i64> {
        crate::types::ducklake_to_arrow_type(new_ducklake_type)?;
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let (snapshot_id, _carried) = insert_snapshot(&tx)?;
        // The new version keeps everything but the type: defaults included,
        // so rows written before the column was added still read its default.
        type LiveColumn = (i64, String, i64, Option<bool>, [Option<String>; 4]);
        let row: Option<LiveColumn> = tx
            .query_row(
                "SELECT column_id, column_type, column_order, nulls_allowed, initial_default,
                        default_value, default_value_type, default_value_dialect
                 FROM ducklake_column
                 WHERE table_id = ? AND column_name = ? AND end_snapshot IS NULL
                   AND parent_column IS NULL",
                params![table_id, column_name],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        [row.get(4)?, row.get(5)?, row.get(6)?, row.get(7)?],
                    ))
                },
            )
            .optional()?;
        let (column_id, current_type, column_order, nulls_allowed, defaults) =
            row.ok_or_else(|| {
                crate::DuckLakeError::InvalidConfig(format!(
                    "promote_column_type: no live column '{column_name}' in table {table_id}"
                ))
            })?;
        if crate::types::types_equal_canonical(&current_type, new_ducklake_type) {
            return Err(crate::DuckLakeError::InvalidConfig(format!(
                "promote_column_type: column '{column_name}' is already type '{current_type}' (no change)"
            )));
        }
        if !crate::types::is_promotable(&current_type, new_ducklake_type) {
            return Err(crate::DuckLakeError::UnsupportedTypeChange {
                operation: TypeChangeOperation::PromoteColumnType,
                column: column_name.to_string(),
                from: current_type,
                to: new_ducklake_type.to_string(),
            });
        }

        let schema_version = bump_schema_version(&tx, snapshot_id)?;
        if crate::types::types_equal_canonical(&current_type, "float32")
            && crate::types::types_equal_canonical(new_ducklake_type, "float64")
        {
            widen_float_column_stats(&tx, table_id, column_id, defaults[0].as_deref())?;
        }
        tx.execute(
            "UPDATE ducklake_column SET end_snapshot = ?
             WHERE table_id = ? AND column_id = ? AND end_snapshot IS NULL",
            params![snapshot_id, table_id, column_id],
        )?;
        let [initial_default, default_value, default_value_type, default_value_dialect] = defaults;
        tx.execute(
            "INSERT INTO ducklake_column
                 (column_id, begin_snapshot, end_snapshot, table_id, column_order,
                  column_name, column_type, nulls_allowed, initial_default, default_value,
                  default_value_type, default_value_dialect)
             VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            params![
                column_id,
                snapshot_id,
                table_id,
                column_order,
                column_name,
                new_ducklake_type,
                nulls_allowed.unwrap_or(true),
                initial_default,
                default_value,
                default_value_type,
                default_value_dialect
            ],
        )?;
        record_schema_version(&tx, snapshot_id, schema_version, table_id)?;
        create_eager_inlined_table(&tx, table_id, schema_version)?;
        record_snapshot_changes(
            &tx,
            snapshot_id,
            &format!("altered_table:{table_id}"),
            &SnapshotCommitMetadata::default(),
        )?;
        tx.commit()?;
        Ok(snapshot_id)
    }

    fn set_columns(
        &self,
        table_id: i64,
        columns: &[ColumnDef],
        snapshot_id: i64,
    ) -> Result<Vec<i64>> {
        if columns.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "Table must have at least one column".to_string(),
            ));
        }
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let catalog_columns = catalog_column_defs(columns)?;
        reject_reserved_set_columns(&tx, table_id, &catalog_columns)?;

        tx.execute(
            "UPDATE ducklake_column SET end_snapshot = ?
             WHERE table_id = ? AND end_snapshot IS NULL",
            params![snapshot_id, table_id],
        )?;

        // Reserve a contiguous column_id block from the monotonic counter and
        // insert with explicit ids, keeping the allocator authoritative.
        let n = catalog_columns.len() as i64;
        reserve_ids(&tx, "next_column_id", n)?;
        let last_column_id = raise_column_ids_past_table(&tx, table_id, n)?;
        let first_column_id = last_column_id - n + 1;
        let column_ids = (first_column_id..=last_column_id).collect::<Vec<_>>();
        // Every column of the generation this call writes is new.
        crate::metadata_writer::require_format_holds_new_columns(
            &[],
            &catalog_columns,
            &column_ids,
            catalog_inlined_system_columns(&tx)?,
        )?;
        for (column, column_id) in catalog_columns.iter().zip(column_ids.iter()) {
            let parent_id = column.parent_index.map(|index| column_ids[index]);
            tx.execute(
                "INSERT INTO ducklake_column
                      (column_id, table_id, column_name, column_type, column_order,
                       nulls_allowed, parent_column, begin_snapshot, initial_default,
                       default_value, default_value_type, default_value_dialect)
                  VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    column_id,
                    table_id,
                    column.name.as_str(),
                    column.ducklake_type.as_str(),
                    // Official numbers a column it creates by its id.
                    *column_id,
                    column.is_nullable,
                    parent_id,
                    snapshot_id,
                    column.initial_default.as_deref(),
                    column.default_value.as_deref(),
                    column.default_value_type.as_deref(),
                    column.default_value_dialect.as_deref()
                ],
            )?;
        }

        let table_begin_snapshot: i64 = tx.query_row(
            "SELECT begin_snapshot FROM ducklake_table WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        if table_begin_snapshot != snapshot_id {
            record_snapshot_changes(
                &tx,
                snapshot_id,
                &format!("altered_table:{table_id}"),
                &SnapshotCommitMetadata::default(),
            )?;
        }
        tx.commit()?;
        top_level_column_ids(&catalog_columns, &column_ids)
    }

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
    ) -> Result<CommitIds> {
        self.register_data_file_with_commit_metadata(
            table_id,
            schema_name,
            table_name,
            snapshot_id,
            file,
            mode,
            base_snapshot,
            columns,
            column_ids,
            &SnapshotCommitMetadata::default(),
            None,
        )
    }

    fn register_data_file_with_commit_metadata(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        _snapshot_id: i64,
        file: &DataFileInfo,
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<CommitIds> {
        if expected_base_snapshot_id.is_some() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "conditional writes are not supported by the DuckDB metadata writer".to_string(),
            ));
        }
        let mut conn = self.connection();
        let tx = conn.transaction()?;

        // Single atomic commit: insert the deferred snapshot row + finalize the
        // column generation + retire the prior generation (Replace), then
        // register this file and advance the monotonic row-lineage counter.
        let snapshot_id = finalize_snapshot(
            &tx,
            table_id,
            schema_name,
            table_name,
            columns,
            column_ids,
            mode,
            base_snapshot,
            self.reserved_tables.take(table_id),
        )?;

        // Partition-spec fence: this file must be consistent with the table's live
        // partition generation at commit time (both directions — see
        // enforce_partition_fence). The scalar subquery yields NULL (→ None) when the
        // table is unpartitioned; the tx rolls back on a Conflict.
        let live_partition_id: Option<i64> = tx.query_row(
            "SELECT (SELECT partition_id FROM ducklake_partition_info
                     WHERE table_id = ? AND end_snapshot IS NULL LIMIT 1)",
            params![table_id],
            |row| row.get::<_, Option<i64>>(0),
        )?;
        crate::metadata_writer::enforce_partition_fence(table_id, live_partition_id, file)?;

        // Seed the stats row for the Append path (Replace already seeded it in
        // finalize_snapshot); a no-op if it exists.
        seed_stats_if_missing(&tx, table_id)?;

        let next_row_id: i64 = tx.query_row(
            "SELECT next_row_id FROM ducklake_table_stats WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        let row_ids = crate::metadata_writer::allocate_row_id_start(next_row_id, file);

        let data_file_id = reserve_file_ids(&tx, 1)?[0];
        tx.execute(
            "INSERT INTO ducklake_data_file
                 (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                  footer_size, record_count, row_id_start, begin_snapshot)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            params![
                data_file_id,
                table_id,
                file.path.as_str(),
                file.path_is_relative,
                file.file_size_bytes,
                file.footer_size,
                file.record_count,
                row_ids.stored,
                snapshot_id
            ],
        )?;

        insert_file_column_stats(&tx, table_id, data_file_id, &file.column_stats)?;
        insert_partition_metadata(&tx, table_id, data_file_id, file)?;
        merge_file_table_column_stats(
            &tx,
            table_id,
            &crate::metadata_writer::catalog_fields(columns, column_ids)?,
            &crate::metadata_writer::file_column_stats([file]),
        )?;

        // Advance the counter and accumulate stats. next_row_id monotonically
        // increases over the table's lifetime — rowids are never reused.
        tx.execute(
            "UPDATE ducklake_table_stats
             SET next_row_id     = next_row_id + ?,
                 record_count    = record_count + ?,
                 file_size_bytes = file_size_bytes + ?
             WHERE table_id = ?",
            params![row_ids.advance, file.record_count, file.file_size_bytes, table_id],
        )?;

        record_table_write_changes(
            &tx,
            snapshot_id,
            table_id,
            schema_name,
            table_name,
            mode,
            false,
            false,
            commit_metadata,
        )?;
        let schema_id: i64 = tx.query_row(
            "SELECT schema_id FROM ducklake_table WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;

        tx.commit()?;
        Ok(CommitIds {
            snapshot_id,
            schema_id,
            table_id,
        })
    }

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
        self.register_data_files_with_commit_metadata(
            table_id,
            schema_name,
            table_name,
            snapshot_id,
            files,
            mode,
            base_snapshot,
            columns,
            column_ids,
            &SnapshotCommitMetadata::default(),
            None,
        )
    }

    fn register_data_files_with_commit_metadata(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        _snapshot_id: i64,
        files: &[DataFileInfo],
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<CommitIds> {
        if expected_base_snapshot_id.is_some() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "conditional multi-file writes are not supported by the DuckDB metadata writer"
                    .to_string(),
            ));
        }
        if files.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "register_data_files: files must be non-empty".to_string(),
            ));
        }
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        // One atomic snapshot for all N partition files.
        let snapshot_id = finalize_snapshot(
            &tx,
            table_id,
            schema_name,
            table_name,
            columns,
            column_ids,
            mode,
            base_snapshot,
            self.reserved_tables.take(table_id),
        )?;
        // Partition-spec fence (both directions, every file): each file must be
        // consistent with the table's live partition generation at commit time. The
        // scalar subquery yields NULL (→ None) when unpartitioned; the tx rolls back
        // on a Conflict.
        let live_partition_id: Option<i64> = tx.query_row(
            "SELECT (SELECT partition_id FROM ducklake_partition_info
                     WHERE table_id = ? AND end_snapshot IS NULL LIMIT 1)",
            params![table_id],
            |row| row.get::<_, Option<i64>>(0),
        )?;
        for file in files {
            crate::metadata_writer::enforce_partition_fence(table_id, live_partition_id, file)?;
        }
        seed_stats_if_missing(&tx, table_id)?;
        let mut next_row_id: i64 = tx.query_row(
            "SELECT next_row_id FROM ducklake_table_stats WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        let mut total_advance: i64 = 0;
        let mut total_records: i64 = 0;
        let mut total_bytes: i64 = 0;
        for file in files {
            let row_ids = crate::metadata_writer::allocate_row_id_start(next_row_id, file);
            let data_file_id = reserve_file_ids(&tx, 1)?[0];
            tx.execute(
                "INSERT INTO ducklake_data_file
                     (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                      footer_size, record_count, row_id_start, begin_snapshot)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    data_file_id,
                    table_id,
                    file.path.as_str(),
                    file.path_is_relative,
                    file.file_size_bytes,
                    file.footer_size,
                    file.record_count,
                    row_ids.stored,
                    snapshot_id
                ],
            )?;
            insert_file_column_stats(&tx, table_id, data_file_id, &file.column_stats)?;
            insert_partition_metadata(&tx, table_id, data_file_id, file)?;
            next_row_id += row_ids.advance;
            total_advance += row_ids.advance;
            total_records += file.record_count;
            total_bytes += file.file_size_bytes;
        }
        merge_file_table_column_stats(
            &tx,
            table_id,
            &crate::metadata_writer::catalog_fields(columns, column_ids)?,
            &crate::metadata_writer::file_column_stats(files),
        )?;
        tx.execute(
            "UPDATE ducklake_table_stats
             SET next_row_id     = next_row_id + ?,
                 record_count    = record_count + ?,
                 file_size_bytes = file_size_bytes + ?
             WHERE table_id = ?",
            params![total_advance, total_records, total_bytes, table_id],
        )?;
        record_table_write_changes(
            &tx,
            snapshot_id,
            table_id,
            schema_name,
            table_name,
            mode,
            false,
            false,
            commit_metadata,
        )?;
        let schema_id: i64 = tx.query_row(
            "SELECT schema_id FROM ducklake_table WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        tx.commit()?;
        Ok(CommitIds {
            snapshot_id,
            schema_id,
            table_id,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn reserved_inlining_column(&self, columns: &[String]) -> Result<Option<String>> {
        let system = catalog_inlined_system_columns(&self.connection())?;
        Ok(columns
            .iter()
            .find(|column| system.reserves(column))
            .cloned())
    }

    fn reserves_ducklake_prefix(&self) -> Result<bool> {
        let system = catalog_inlined_system_columns(&self.connection())?;
        Ok(system.reserves_prefix())
    }

    fn supports_data_inlining(&self, schema: &arrow::datatypes::Schema) -> bool {
        let Ok(system) = catalog_inlined_system_columns(&self.connection()) else {
            return false;
        };
        if schema
            .fields()
            .iter()
            .any(|field| system.conflicts_with(field.name()))
        {
            return false;
        }
        schema
            .fields()
            .iter()
            .all(|field| duckdb_type_inlines(field.data_type()))
    }

    fn supports_data_inlining_values(&self, batches: &[RecordBatch]) -> bool {
        batches
            .iter()
            .flat_map(RecordBatch::columns)
            .all(|array| crate::nested_inline::values_support_inlining(array.as_ref()))
    }

    fn table_types_support_inlining(&self, schema_name: &str, table_name: &str) -> Result<bool> {
        let refused: bool = self.connection().query_row(
            &format!(
                "SELECT EXISTS(
                     SELECT 1 FROM ducklake_column c
                     JOIN ducklake_table t ON t.table_id = c.table_id
                     JOIN ducklake_schema s ON s.schema_id = t.schema_id
                     WHERE s.schema_name = ? AND s.end_snapshot IS NULL
                       AND t.table_name = ? AND t.end_snapshot IS NULL
                       AND c.end_snapshot IS NULL AND LOWER(c.column_type) IN ({}))",
                crate::types::sql_uninlinable_types()
            ),
            params![schema_name, table_name],
            |row| row.get(0),
        )?;
        Ok(!refused)
    }

    #[allow(clippy::too_many_arguments)]
    fn register_inlined_data(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        _snapshot_id: i64,
        batches: &[RecordBatch],
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<CommitIds> {
        let record_count: usize = batches.iter().map(RecordBatch::num_rows).sum();
        if record_count == 0 {
            return Err(crate::DuckLakeError::InvalidConfig(
                "register_inlined_data: batches must contain at least one row".to_string(),
            ));
        }
        if batches
            .iter()
            .any(|batch| batch.num_columns() != columns.len())
        {
            return Err(crate::DuckLakeError::InvalidConfig(
                "register_inlined_data: batch schema does not match table columns".to_string(),
            ));
        }

        let mut conn = self.connection();
        let tx = conn.transaction()?;
        enforce_inline_partition_fence(&tx, table_id, base_snapshot)?;
        let snapshot_id = finalize_snapshot(
            &tx,
            table_id,
            schema_name,
            table_name,
            columns,
            column_ids,
            mode,
            base_snapshot,
            self.reserved_tables.take(table_id),
        )?;
        if mode != WriteMode::Replace
            && let Some(expected_base_snapshot_id) = expected_base_snapshot_id
        {
            detect_replace_conflict(
                &tx,
                table_id,
                expected_base_snapshot_id,
                ConflictScope::Table,
            )?;
        }
        let schema = batches[0].schema();
        let fields = columns
            .iter()
            .zip(schema.fields())
            .map(|(column, field)| {
                (
                    column.name().to_string(),
                    field.data_type().clone(),
                    column.ducklake_type().to_string(),
                )
            })
            .collect::<Vec<_>>();
        let physical_name = inlined_insert_table(&tx, table_id, snapshot_id, &fields)?;
        let system = inlined_table_layout(&tx, &physical_name)?.system;
        let stats_initialized = table_stats_initialized(&tx, table_id)?;
        seed_stats_if_missing(&tx, table_id)?;
        let mut row_id: i64 = tx.query_row(
            "SELECT next_row_id FROM ducklake_table_stats WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;

        let column_list = columns
            .iter()
            .map(|column| quote_ident(column.name()))
            .collect::<Vec<_>>()
            .join(", ");
        for batch in batches {
            for batch_row in 0..batch.num_rows() {
                let encoded = batch
                    .columns()
                    .iter()
                    .zip(columns)
                    .map(|(array, column)| {
                        encode_duckdb_value(array.as_ref(), batch_row, column.ducklake_type(), 0)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let value_list = encoded
                    .iter()
                    .map(|value| value.sql.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                let insert_sql = format!(
                    "INSERT INTO {} ({}, {}, {}, {}) \
                     VALUES (?, ?, ?, {})",
                    quote_ident(&physical_name),
                    system.row_id,
                    system.begin_snapshot,
                    system.end_snapshot,
                    column_list,
                    value_list
                );
                let mut values = Vec::new();
                values.push(Value::BigInt(row_id));
                values.push(Value::BigInt(snapshot_id));
                values.push(Value::Null);
                for value in encoded {
                    values.extend(value.binds);
                }
                tx.execute(&insert_sql, params_from_iter(values))?;
                row_id += 1;
            }
        }

        merge_inlined_table_column_stats(
            &tx,
            table_id,
            columns,
            column_ids,
            batches,
            &[],
            snapshot_id,
            stats_initialized,
        )?;
        let record_count = i64::try_from(record_count).map_err(|_| {
            crate::DuckLakeError::InvalidConfig(
                "register_inlined_data: record count exceeds i64".to_string(),
            )
        })?;
        tx.execute(
            "UPDATE ducklake_table_stats
             SET next_row_id = next_row_id + ?, record_count = record_count + ?
             WHERE table_id = ?",
            params![record_count, record_count, table_id],
        )?;
        // The same composed ledger recording the Parquet path uses: DDL entries
        // plus the write change, appended rather than clobbered.
        record_table_write_changes(
            &tx,
            snapshot_id,
            table_id,
            schema_name,
            table_name,
            mode,
            false,
            true,
            commit_metadata,
        )?;
        let schema_id: i64 = tx.query_row(
            "SELECT schema_id FROM ducklake_table WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        tx.commit()?;
        Ok(CommitIds {
            snapshot_id,
            schema_id,
            table_id,
        })
    }

    fn commit_multi_table(
        &self,
        writes: &[StagedTableWrite],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<MultiTableCommit> {
        if writes.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "commit_multi_table requires at least one table stage".to_string(),
            ));
        }
        let table_ids = writes
            .iter()
            .map(|write| write.table_id)
            .collect::<std::collections::HashSet<_>>();
        if table_ids.len() != writes.len() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "commit_multi_table requires one stage per table".to_string(),
            ));
        }

        for write in writes {
            validate_row_mutation_stage(write)?;
        }
        let mut connection = self.connection();
        let tx = connection.transaction()?;
        if let Some(expected) = expected_base_snapshot_id {
            for write in writes {
                detect_replace_conflict(&tx, write.table_id, expected, ConflictScope::of(write))?;
                detect_created_table_conflict(&tx, write.table_id, expected)?;
            }
        }
        for write in writes {
            // Official checks its conflicts first.
            check_staged_conflicts(&tx, write, i64::MAX)?;
        }
        let had_live_data = writes
            .iter()
            .map(|write| has_live_data(&tx, write.table_id))
            .collect::<Result<Vec<_>>>()?;
        let (snapshot_id, _schema_version) = insert_snapshot(&tx)?;
        for write in writes {
            if let Some(dated) = rewritten_deletes_snapshot(write) {
                let between: bool = tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM ducklake_snapshot
                                   WHERE snapshot_id >= ? AND snapshot_id < ?)",
                    params![dated, snapshot_id],
                    |row| row.get(0),
                )?;
                if between {
                    return Err(rewritten_delete_conflict(write.table_id, dated));
                }
            }
        }
        let mut tables = Vec::with_capacity(writes.len());
        for write in writes {
            insert_new_table_rows(
                &tx,
                snapshot_id,
                write.table_id,
                &write.schema_name,
                &write.table_name,
                write.base_snapshot_id,
                write.mode,
                self.reserved_tables.take(write.table_id),
            )?;
            let schema_id = validate_staged_table(&tx, write)?;
            finalize_table_snapshot(
                &tx,
                snapshot_id,
                write.table_id,
                &write.columns,
                &write.column_ids,
                write.mode,
                write.base_snapshot_id,
                write.inserts_rows(),
            )?;
            tables.push(CommitIds {
                snapshot_id,
                schema_id,
                table_id: write.table_id,
            });
        }
        for (write, (had_files, had_inlined_rows)) in writes.iter().zip(had_live_data) {
            apply_dropped_data_file_stats(&tx, write.table_id, &write.dropped_files)?;
            // Files commit before inlined rows, so inlined rows draw their row
            // ids after every file's, as official's commit assigns them.
            if let StagedTableData::Files(files) = &write.data {
                commit_staged_files(&tx, snapshot_id, write, files)?;
            }
            if !write.inserted_files.is_empty() {
                commit_staged_files(&tx, snapshot_id, write, &write.inserted_files)?;
            }
            if let StagedTableData::Inlined(batches) = &write.data {
                commit_staged_inline(&tx, snapshot_id, write, batches)?;
            }
            for entry in &write.positional_deletes {
                apply_delete_entry(
                    &tx,
                    write.table_id,
                    write.base_snapshot_id,
                    snapshot_id,
                    entry,
                )?;
            }
            replace_delete_files(&tx, write.table_id, &write.rewritten_deletes, || {
                crate::DuckLakeError::Conflict(format!(
                    "a data file of table {} or its delete file changed since snapshot {}; \
                     re-open the catalog and retry the statement",
                    write.table_id, write.base_snapshot_id
                ))
            })?;
            apply_staged_inlined_deletes(&tx, snapshot_id, write)?;
            apply_inlined_file_deletes(
                &tx,
                write.table_id,
                snapshot_id,
                write.base_snapshot_id,
                &write.inlined_file_deletes,
            )?;
            drop_data_files(
                &tx,
                write.table_id,
                snapshot_id,
                write.base_snapshot_id,
                &write.dropped_files,
            )?;
            let changes_made = staged_table_write_changes(write, had_files, had_inlined_rows);
            record_table_changes(
                &tx,
                snapshot_id,
                write.table_id,
                &write.schema_name,
                &write.table_name,
                &changes_made,
                commit_metadata,
            )?;
        }
        tx.commit()?;
        Ok(MultiTableCommit {
            snapshot_id,
            tables,
        })
    }

    fn commit_inlined_deletes(
        &self,
        table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        base_snapshot: i64,
        rows: &[InlinedRowRef],
    ) -> Result<CommitIds> {
        if rows.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "commit_inlined_deletes requires at least one row".to_string(),
            ));
        }
        if rows.iter().collect::<std::collections::HashSet<_>>().len() != rows.len() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "commit_inlined_deletes contains duplicate rows".to_string(),
            ));
        }
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let (snapshot_id, _schema_version) = insert_snapshot(&tx)?;
        let ours = TableChanges {
            deleted_inlined: true,
            ..TableChanges::default()
        };
        check_table_conflicts(
            &tx,
            table_id,
            base_snapshot,
            snapshot_id,
            ours,
            &FileChanges::default(),
        )?;
        let registered = inlined_tables(&tx, table_id)?
            .into_iter()
            .collect::<std::collections::HashMap<_, _>>();
        for row in rows {
            let Some(system) = registered.get(&row.table_name) else {
                return Err(crate::DuckLakeError::Conflict(format!(
                    "inlined row {} belongs to an unregistered table '{}'",
                    row.row_id, row.table_name
                )));
            };
            let affected = tx.execute(
                &format!(
                    "UPDATE {} SET {end} = ? \
                     WHERE {row_id} = ? AND {begin} <= ? AND {end} IS NULL",
                    quote_ident(&row.table_name),
                    end = system.end_snapshot,
                    row_id = system.row_id,
                    begin = system.begin_snapshot,
                ),
                params![snapshot_id, row.row_id, base_snapshot],
            )?;
            if affected != 1 {
                return Err(crate::DuckLakeError::Conflict(format!(
                    "inlined row {} in '{}' is no longer live at snapshot {base_snapshot}",
                    row.row_id, row.table_name
                )));
            }
        }
        let changes_made = crate::metadata_writer::table_storage_changes(
            table_id,
            None,
            ours.deleted_from,
            ours.deleted_inlined,
        );
        record_snapshot_changes(
            &tx,
            snapshot_id,
            &changes_made,
            &SnapshotCommitMetadata::default(),
        )?;
        let schema_id: i64 = tx.query_row(
            "SELECT schema_id FROM ducklake_table WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        tx.commit()?;
        Ok(CommitIds {
            snapshot_id,
            schema_id,
            table_id,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn set_delete_file(
        &self,
        table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        _snapshot_id: i64,
        data_file_id: i64,
        expected_prev_delete_file: Option<i64>,
        base_snapshot: i64,
        delete: &DeleteFileInfo,
    ) -> Result<CommitIds> {
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let (snapshot_id, _schema_version) = insert_snapshot(&tx)?;
        // Official's check: a drop, alter or insert of the table since
        // `base_snapshot`, or another delete or a compaction of the data file,
        // refuses the delete.
        let ours = TableChanges {
            deleted_from: true,
            ..TableChanges::default()
        };
        let files = FileChanges::of_delete(data_file_id, expected_prev_delete_file);
        check_table_conflicts(&tx, table_id, base_snapshot, snapshot_id, ours, &files)?;
        apply_delete_entry(
            &tx,
            table_id,
            base_snapshot,
            snapshot_id,
            &DeleteFileEntry {
                data_file_id,
                expected_prev_delete_file,
                delete: delete.clone(),
            },
        )?;
        record_snapshot_changes(
            &tx,
            snapshot_id,
            &format!("deleted_from_table:{table_id}"),
            &SnapshotCommitMetadata::default(),
        )?;
        let schema_id = tx.query_row(
            "SELECT schema_id FROM ducklake_table WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        tx.commit()?;
        Ok(CommitIds {
            snapshot_id,
            schema_id,
            table_id,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn register_data_file_with_deletes(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        _snapshot_id: i64,
        file: &DataFileInfo,
        deletes: &[DeleteFileEntry],
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
    ) -> Result<CommitIds> {
        self.register_files_with_deletes(
            table_id,
            schema_name,
            table_name,
            std::slice::from_ref(file),
            deletes,
            mode,
            base_snapshot,
            columns,
            column_ids,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn register_data_files_with_deletes(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        _snapshot_id: i64,
        files: &[DataFileInfo],
        deletes: &[DeleteFileEntry],
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
    ) -> Result<CommitIds> {
        if files.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "register_data_files_with_deletes: files must be non-empty".to_string(),
            ));
        }
        self.register_files_with_deletes(
            table_id,
            schema_name,
            table_name,
            files,
            deletes,
            mode,
            base_snapshot,
            columns,
            column_ids,
        )
    }

    fn commit_positional_deletes(
        &self,
        table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        base_snapshot: i64,
        deletes: &[DeleteFileEntry],
    ) -> Result<CommitIds> {
        if deletes.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "commit_positional_deletes requires at least one delete entry".to_string(),
            ));
        }
        validate_delete_entries(WriteMode::Append, deletes)?;
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let (snapshot_id, _schema_version) = insert_snapshot(&tx)?;
        let ours = TableChanges {
            deleted_from: true,
            ..TableChanges::default()
        };
        let files = FileChanges::of_delete_entries(deletes);
        check_table_conflicts(&tx, table_id, base_snapshot, snapshot_id, ours, &files)?;
        for entry in deletes {
            apply_delete_entry(&tx, table_id, base_snapshot, snapshot_id, entry)?;
        }
        record_snapshot_changes(
            &tx,
            snapshot_id,
            &format!("deleted_from_table:{table_id}"),
            &SnapshotCommitMetadata::default(),
        )?;
        let schema_id = tx.query_row(
            "SELECT schema_id FROM ducklake_table WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        tx.commit()?;
        Ok(CommitIds {
            snapshot_id,
            schema_id,
            table_id,
        })
    }

    fn commit_deletes(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        base_snapshot: i64,
        positional: &[DeleteFileEntry],
        inlined: &[InlinedRowRef],
    ) -> Result<CommitIds> {
        // Mixed positional + inlined DELETE in ONE snapshot/transaction,
        // mirroring the SQLite writer's override (the trait default refuses the
        // combination). Single-form deletes keep their dedicated paths.
        if inlined.is_empty() {
            return self.commit_positional_deletes(
                table_id,
                schema_name,
                table_name,
                base_snapshot,
                positional,
            );
        }
        if positional.is_empty() {
            return self.commit_inlined_deletes(
                table_id,
                schema_name,
                table_name,
                base_snapshot,
                inlined,
            );
        }
        validate_delete_entries(WriteMode::Append, positional)?;
        if inlined
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != inlined.len()
        {
            return Err(crate::DuckLakeError::InvalidConfig(
                "commit_deletes contains duplicate inlined rows".to_string(),
            ));
        }
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let (snapshot_id, _schema_version) = insert_snapshot(&tx)?;
        let ours = TableChanges {
            deleted_from: !positional.is_empty(),
            deleted_inlined: !inlined.is_empty(),
            ..TableChanges::default()
        };
        let files = FileChanges::of_delete_entries(positional);
        check_table_conflicts(&tx, table_id, base_snapshot, snapshot_id, ours, &files)?;
        for entry in positional {
            apply_delete_entry(&tx, table_id, base_snapshot, snapshot_id, entry)?;
        }
        apply_inlined_deletes(&tx, table_id, snapshot_id, base_snapshot, inlined)?;
        record_snapshot_changes(
            &tx,
            snapshot_id,
            &crate::metadata_writer::table_storage_changes(
                table_id,
                None,
                ours.deleted_from,
                ours.deleted_inlined,
            ),
            &SnapshotCommitMetadata::default(),
        )?;
        let schema_id: i64 = tx.query_row(
            "SELECT schema_id FROM ducklake_table WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        tx.commit()?;
        Ok(CommitIds {
            snapshot_id,
            schema_id,
            table_id,
        })
    }

    fn commit_compaction(
        &self,
        table_id: i64,
        base_snapshot: i64,
        sources: &[CompactionSourceFile],
        outputs: &[CompactionOutputFile],
        retirement: SourceRetirement,
    ) -> Result<CommitIds> {
        if sources.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "commit_compaction requires at least one source file".to_string(),
            ));
        }
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let (snapshot_id, _schema_version) = insert_snapshot(&tx)?;
        // Official's check: a drop of the table, or another transaction's
        // delete from, or compaction of, a source file refuses the
        // compaction; changes to other files of the table do not.
        check_table_conflicts(
            &tx,
            table_id,
            base_snapshot,
            snapshot_id,
            TableChanges::compaction(),
            &FileChanges::of_compaction(sources),
        )?;
        let source_ids = sources
            .iter()
            .map(|source| source.data_file_id)
            .collect::<Vec<_>>();
        let source_ids = id_list(&source_ids);
        let live = tx
            .prepare(&format!(
                "SELECT data_file_id FROM ducklake_data_file
                 WHERE table_id = ? AND end_snapshot IS NULL AND data_file_id IN ({source_ids})"
            ))?
            .query_map(params![table_id], |row| row.get(0))?
            .collect::<std::result::Result<Vec<i64>, _>>()?;
        let live_deletes = tx
            .prepare(&format!(
                "SELECT data_file_id, delete_file_id FROM ducklake_delete_file
                 WHERE end_snapshot IS NULL AND data_file_id IN ({source_ids})"
            ))?
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<std::result::Result<Vec<(i64, i64)>, _>>()?;
        crate::metadata_writer::check_compaction_sources(
            table_id,
            base_snapshot,
            sources,
            &live,
            &live_deletes,
        )?;

        match retirement {
            SourceRetirement::Remove => {
                tx.execute_batch(&format!(
                    "INSERT INTO ducklake_files_scheduled_for_deletion
                         (data_file_id, path, path_is_relative)
                     SELECT df.data_file_id, {RESOLVED_PATH}, {REL_FLAG}
                     FROM ducklake_data_file df
                     JOIN ducklake_table t ON t.table_id = df.table_id
                     JOIN ducklake_schema s ON s.schema_id = t.schema_id
                     WHERE df.data_file_id IN ({source_ids});
                     INSERT INTO ducklake_files_scheduled_for_deletion
                         (data_file_id, path, path_is_relative)
                     SELECT df.delete_file_id, {RESOLVED_PATH}, {REL_FLAG}
                     FROM ducklake_delete_file df
                     JOIN ducklake_table t ON t.table_id = df.table_id
                     JOIN ducklake_schema s ON s.schema_id = t.schema_id
                     WHERE df.data_file_id IN ({source_ids});
                     DELETE FROM ducklake_delete_file WHERE data_file_id IN ({source_ids});
                     DELETE FROM ducklake_data_file WHERE data_file_id IN ({source_ids});
                     DELETE FROM ducklake_file_column_stats WHERE data_file_id IN ({source_ids});
                     DELETE FROM ducklake_file_partition_value
                     WHERE data_file_id IN ({source_ids})"
                ))?;
            },
            SourceRetirement::Retire => {
                tx.execute(
                    &format!(
                        "UPDATE ducklake_data_file SET end_snapshot = ?
                         WHERE data_file_id IN ({source_ids}) AND end_snapshot IS NULL"
                    ),
                    params![snapshot_id],
                )?;
                tx.execute(
                    &format!(
                        "UPDATE ducklake_delete_file SET end_snapshot = ?
                         WHERE data_file_id IN ({source_ids}) AND end_snapshot IS NULL"
                    ),
                    params![snapshot_id],
                )?;
            },
        }

        let output_count = i64::try_from(outputs.len()).map_err(|_| {
            crate::DuckLakeError::InvalidConfig(
                "commit_compaction output count exceeds i64".to_string(),
            )
        })?;
        let output_ids = reserve_file_ids(&tx, output_count)?;
        for (output, data_file_id) in outputs.iter().zip(output_ids) {
            let begin_snapshot = output.begin_snapshot.unwrap_or(snapshot_id);
            tx.execute(
                "INSERT INTO ducklake_data_file
                     (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                      footer_size, record_count, row_id_start, begin_snapshot, partial_max)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    data_file_id,
                    table_id,
                    output.file.path.as_str(),
                    output.file.path_is_relative,
                    output.file.file_size_bytes,
                    output.file.footer_size,
                    output.file.record_count,
                    crate::metadata_writer::carried_row_id_start(&output.file),
                    begin_snapshot,
                    output.partial_max,
                ],
            )?;
            insert_file_column_stats(&tx, table_id, data_file_id, &output.file.column_stats)?;
            insert_partition_metadata(&tx, table_id, data_file_id, &output.file)?;
        }
        // `record_count` is left as it is, as official's compaction leaves it;
        // the table's size is read back from its live files, as official's is.
        tx.execute(
            &crate::metadata_writer::refresh_table_size_sql(table_id),
            [],
        )?;
        record_snapshot_changes(
            &tx,
            snapshot_id,
            &crate::metadata_writer::compaction_change(retirement, table_id),
            &SnapshotCommitMetadata::new(),
        )?;
        let schema_id = tx.query_row(
            "SELECT schema_id FROM ducklake_table WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        tx.commit()?;
        Ok(CommitIds {
            snapshot_id,
            schema_id,
            table_id,
        })
    }

    fn commit_inlined_flush(
        &self,
        base_snapshot: i64,
        tables: &[InlinedFlushTable],
    ) -> Result<i64> {
        validate_inlined_flush(tables)?;
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        // A flush is not DDL: schema_version carries forward.
        let (snapshot_id, _schema_version) = insert_snapshot(&tx)?;
        let changes = {
            let mut statement = tx.prepare(
                "SELECT changes_made FROM ducklake_snapshot_changes
                 WHERE snapshot_id > ? AND snapshot_id < ?",
            )?;
            statement
                .query_map(params![base_snapshot, snapshot_id], |row| {
                    row.get::<_, Option<String>>(0)
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        let files = FileChanges::of_flush(tables);
        let other = other_file_changes(&tx, None, base_snapshot, &files)?;
        if let Some(conflict) =
            crate::metadata_writer::inlined_flush_table_conflict(tables, &changes, &other)
        {
            return Err(conflict);
        }
        for table in tables {
            let live: Option<i64> = tx
                .query_row(
                    "SELECT 1 FROM ducklake_table WHERE table_id = ? AND end_snapshot IS NULL",
                    params![table.table_id],
                    |row| row.get(0),
                )
                .optional()?;
            if live.is_none() {
                return Err(inlined_flush_conflict(table.table_id, base_snapshot));
            }
            seed_stats_if_missing(&tx, table.table_id)?;
            let output_count = i64::try_from(table.files.len()).map_err(|_| {
                crate::DuckLakeError::InvalidConfig("flush file count exceeds i64".to_string())
            })?;
            let output_ids = reserve_file_ids(&tx, output_count)?;
            let mut added_bytes = 0;
            for (out, data_file_id) in table.files.iter().zip(output_ids) {
                tx.execute(
                    "INSERT INTO ducklake_data_file
                         (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                          footer_size, record_count, row_id_start, begin_snapshot, partial_max)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    params![
                        data_file_id,
                        table.table_id,
                        out.file.path.as_str(),
                        out.file.path_is_relative,
                        out.file.file_size_bytes,
                        out.file.footer_size,
                        out.file.record_count,
                        carried_row_id_start(&out.file),
                        out.begin_snapshot,
                        out.partial_max,
                    ],
                )?;
                insert_file_column_stats(
                    &tx,
                    table.table_id,
                    data_file_id,
                    &out.file.column_stats,
                )?;
                insert_partition_metadata(&tx, table.table_id, data_file_id, &out.file)?;
                if let Some(delete) = &out.delete {
                    insert_flush_delete_file(&tx, table.table_id, data_file_id, delete)?;
                }
                added_bytes += out.file.file_size_bytes;
            }
            replace_delete_files(&tx, table.table_id, &table.file_deletes, || {
                inlined_flush_conflict(table.table_id, base_snapshot)
            })?;
            if !table.file_deletes.is_empty() {
                let inlined_delete =
                    crate::metadata_provider::inlined_delete_table_name(table.table_id)?;
                let ids = id_list(
                    &table
                        .file_deletes
                        .iter()
                        .map(|entry| entry.data_file_id)
                        .collect::<Vec<_>>(),
                );
                tx.execute(
                    &format!(
                        "DELETE FROM {} WHERE file_id IN ({ids}) AND begin_snapshot <= ?",
                        quote_ident(&inlined_delete)
                    ),
                    params![base_snapshot],
                )?;
            }
            for name in &table.inlined_tables {
                let system = inlined_table_layout(&tx, name)?.system;
                tx.execute(
                    &format!(
                        "DELETE FROM {} WHERE {} <= ?",
                        quote_ident(name),
                        system.begin_snapshot,
                    ),
                    params![base_snapshot],
                )?;
            }
            if !table.files.is_empty() {
                tx.execute(
                    "UPDATE ducklake_table_stats SET file_size_bytes = file_size_bytes + ?
                     WHERE table_id = ?",
                    params![added_bytes, table.table_id],
                )?;
                let fields = live_stat_fields(&tx, table.table_id)?;
                merge_flushed_file_table_column_stats(
                    &tx,
                    table.table_id,
                    &fields,
                    &crate::metadata_writer::file_column_stats(
                        table.files.iter().map(|flushed| &flushed.file),
                    ),
                )?;
            }
        }
        record_snapshot_changes(
            &tx,
            snapshot_id,
            &inlined_flush_changes(tables),
            &SnapshotCommitMetadata::default(),
        )?;
        tx.commit()?;
        Ok(snapshot_id)
    }

    fn retire_appends_since(&self, table_id: i64, base_snapshot: i64) -> Result<Option<i64>> {
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let (snapshot_id, _schema_version) = insert_snapshot(&tx)?;
        // A delete file rewritten after base begins at its earliest deletion,
        // which may precede base; its `partial_max` is its latest one.
        let impure_delete: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM ducklake_delete_file
                 WHERE table_id = ? AND (begin_snapshot > ? OR partial_max > ?) LIMIT 1",
                params![table_id, base_snapshot, base_snapshot],
                |row| row.get(0),
            )
            .optional()?;
        // A base-era file ended since, or a live file holding rows of both sides
        // of base (a flush's file begins at its earliest row).
        let impure_ended: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM ducklake_data_file
                 WHERE table_id = ? AND begin_snapshot <= ?
                   AND ((end_snapshot IS NOT NULL AND end_snapshot > ?)
                        OR (end_snapshot IS NULL AND partial_max > ?)) LIMIT 1",
                params![table_id, base_snapshot, base_snapshot, base_snapshot],
                |row| row.get(0),
            )
            .optional()?;
        let impure_column: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM ducklake_column
                 WHERE table_id = ? AND (begin_snapshot > ? OR end_snapshot > ?) LIMIT 1",
                params![table_id, base_snapshot, base_snapshot],
                |row| row.get(0),
            )
            .optional()?;
        let impure_partition: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM ducklake_partition_info
                 WHERE table_id = ? AND (begin_snapshot > ? OR end_snapshot > ?) LIMIT 1",
                params![table_id, base_snapshot, base_snapshot],
                |row| row.get(0),
            )
            .optional()?;
        // Inlined rows: a row ended after base is a deletion (or an update's old
        // version), as is any inlined deletion of a Parquet row.
        let table_exists = |name: &str| -> Result<bool> {
            Ok(tx.query_row(
                "SELECT COUNT(*) > 0 FROM information_schema.tables WHERE table_name = ?",
                params![name],
                |row| row.get(0),
            )?)
        };
        let inlined = if table_exists("ducklake_inlined_data_tables")? {
            inlined_tables(&tx, table_id)?
        } else {
            Vec::new()
        };
        let mut impure_inlined = false;
        for (name, system) in &inlined {
            let ended: Option<i64> = tx
                .query_row(
                    &format!(
                        "SELECT 1 FROM {} WHERE {} > ? LIMIT 1",
                        quote_ident(name),
                        system.end_snapshot
                    ),
                    params![base_snapshot],
                    |row| row.get(0),
                )
                .optional()?;
            impure_inlined |= ended.is_some();
        }
        let inlined_deletes = crate::metadata_provider::inlined_delete_table_name(table_id)?;
        if table_exists(&inlined_deletes)? {
            let deleted: Option<i64> = tx
                .query_row(
                    &format!(
                        "SELECT 1 FROM {} WHERE begin_snapshot > ? LIMIT 1",
                        quote_ident(&inlined_deletes)
                    ),
                    params![base_snapshot],
                    |row| row.get(0),
                )
                .optional()?;
            impure_inlined |= deleted.is_some();
        }
        if impure_delete.is_some()
            || impure_ended.is_some()
            || impure_column.is_some()
            || impure_partition.is_some()
            || impure_inlined
        {
            return Err(crate::DuckLakeError::Conflict(format!(
                "table {table_id}: changes since snapshot {base_snapshot} are not a pure append \
                 (delete/replace/update or schema/partition change present); refusing to retire"
            )));
        }
        let appended_rows: Option<i64> = tx.query_row(
            "SELECT CAST(SUM(record_count) AS BIGINT) FROM ducklake_data_file
             WHERE table_id = ? AND end_snapshot IS NULL AND begin_snapshot > ?",
            params![table_id, base_snapshot],
            |row| row.get(0),
        )?;
        let mut appended_inlined = 0_i64;
        for (name, system) in &inlined {
            appended_inlined += tx.query_row(
                &format!(
                    "SELECT COUNT(*) FROM {} WHERE {} > ? AND {} IS NULL",
                    quote_ident(name),
                    system.begin_snapshot,
                    system.end_snapshot
                ),
                params![base_snapshot],
                |row| row.get::<_, i64>(0),
            )?;
        }
        if appended_rows.is_none() && appended_inlined == 0 {
            return Ok(None);
        }
        // The retired files leave the statistics as official's dropped files
        // do; retired inlined rows leave them as they are.
        if appended_rows.is_some() {
            let (_, rows, bytes) =
                dropped_file_totals(&tx, table_id, "begin_snapshot > ?", base_snapshot)?;
            apply_dropped_file_stats(&tx, table_id, rows, bytes)?;
        }
        tx.execute(
            "UPDATE ducklake_data_file SET end_snapshot = ?
             WHERE table_id = ? AND end_snapshot IS NULL AND begin_snapshot > ?",
            params![snapshot_id, table_id, base_snapshot],
        )?;
        for (name, system) in &inlined {
            tx.execute(
                &format!(
                    "UPDATE {} SET {} = ? WHERE {} > ? AND {} IS NULL",
                    quote_ident(name),
                    system.end_snapshot,
                    system.begin_snapshot,
                    system.end_snapshot
                ),
                params![snapshot_id, base_snapshot],
            )?;
        }
        let changes_made = match (appended_rows.is_some(), appended_inlined > 0) {
            (true, true) => format!("deleted_from_table:{table_id},inlined_delete:{table_id}"),
            (false, true) => format!("inlined_delete:{table_id}"),
            _ => format!("deleted_from_table:{table_id}"),
        };
        record_snapshot_changes(
            &tx,
            snapshot_id,
            &changes_made,
            &SnapshotCommitMetadata::default(),
        )?;
        tx.commit()?;
        Ok(Some(snapshot_id))
    }

    fn commit_truncate(
        &self,
        table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        base_snapshot: i64,
    ) -> Result<u64> {
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let (snapshot_id, _schema_version) = insert_snapshot(&tx)?;
        let has_live_data: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM ducklake_data_file
                 WHERE table_id = ? AND end_snapshot IS NULL LIMIT 1",
                params![table_id],
                |row| row.get(0),
            )
            .optional()?;
        let live_inlined = live_inlined_row_count(&tx, table_id)?;
        if has_live_data.is_none() && live_inlined == 0 {
            return Ok(0);
        }
        let ours = TableChanges {
            deleted_from: has_live_data.is_some(),
            deleted_inlined: live_inlined > 0,
            ..TableChanges::default()
        };
        // Every data file the table had at `base_snapshot` is dropped.
        let files = if has_live_data.is_some() {
            let mut statement = tx.prepare(&FileChanges::truncated_sql(table_id, base_snapshot))?;
            FileChanges::truncated(
                statement
                    .query_map([], |row| row.get::<_, i64>(0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            )
        } else {
            FileChanges::default()
        };
        check_table_conflicts(&tx, table_id, base_snapshot, snapshot_id, ours, &files)?;
        let gross: Option<i64> = tx
            .query_row(
                "SELECT COALESCE(SUM(record_count), 0) FROM ducklake_data_file WHERE table_id = ? AND end_snapshot IS NULL",
                params![table_id],
                |row| row.get(0),
            )
            .optional()?;
        let deleted = tx.query_row(
            "SELECT COALESCE(SUM(delete_count), 0) FROM ducklake_delete_file
             WHERE table_id = ? AND end_snapshot IS NULL",
            params![table_id],
            |row| row.get::<_, i64>(0),
        )?;
        let live_rows =
            u64::try_from((gross.unwrap_or(0) + live_inlined - deleted).max(0)).unwrap_or(0);
        // The ended files leave the statistics as official's dropped files do.
        let (files, rows, bytes) = dropped_file_totals(&tx, table_id, "begin_snapshot >= ?", 0)?;
        if files > 0 {
            apply_dropped_file_stats(&tx, table_id, rows, bytes)?;
        }
        tx.execute(
            "UPDATE ducklake_data_file SET end_snapshot = ?
             WHERE table_id = ? AND end_snapshot IS NULL",
            params![snapshot_id, table_id],
        )?;
        for (table_name, system) in inlined_tables(&tx, table_id)? {
            tx.execute(
                &format!(
                    "UPDATE {} SET {end} = ? WHERE {end} IS NULL",
                    quote_ident(&table_name),
                    end = system.end_snapshot,
                ),
                params![snapshot_id],
            )?;
        }
        tx.execute(
            "UPDATE ducklake_delete_file SET end_snapshot = ?
             WHERE table_id = ? AND end_snapshot IS NULL",
            params![snapshot_id, table_id],
        )?;
        record_snapshot_changes(
            &tx,
            snapshot_id,
            &crate::metadata_writer::table_storage_changes(
                table_id,
                None,
                ours.deleted_from,
                ours.deleted_inlined,
            ),
            &SnapshotCommitMetadata::default(),
        )?;
        tx.commit()?;
        Ok(live_rows)
    }

    fn set_partition_spec(
        &self,
        table_id: i64,
        columns: &[(String, PartitionTransform)],
    ) -> Result<i64> {
        if columns.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "set_partition_spec: partition spec must have at least one column; \
                 use reset_partition_spec to remove partitioning"
                    .to_string(),
            ));
        }
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let partition_id = reserve_ids_of(&tx, IdAllocator::Catalog, 1)?;
        let (new_snapshot, _carried) = insert_snapshot(&tx)?;

        // Resolve each partition-key column NAME to its live column_id.
        let mut column_ids: Vec<i64> = Vec::with_capacity(columns.len());
        for (name, _transform) in columns {
            let column_id: i64 = tx
                .query_row(
                    "SELECT column_id FROM ducklake_column
                     WHERE table_id = ? AND column_name = ? AND end_snapshot IS NULL
                       AND parent_column IS NULL",
                    params![table_id, name.as_str()],
                    |row| row.get(0),
                )
                .optional()?
                .ok_or_else(|| {
                    crate::DuckLakeError::InvalidConfig(format!(
                        "set_partition_spec: no live column '{name}' in table {table_id}"
                    ))
                })?;
            column_ids.push(column_id);
        }

        tx.execute(
            "UPDATE ducklake_partition_info SET end_snapshot = ?
             WHERE table_id = ? AND end_snapshot IS NULL",
            params![new_snapshot, table_id],
        )?;
        tx.execute(
            "INSERT INTO ducklake_partition_info
                 (partition_id, table_id, begin_snapshot, end_snapshot)
             VALUES (?, ?, ?, NULL)",
            params![partition_id, table_id, new_snapshot],
        )?;
        for (key_index, column_id) in column_ids.iter().enumerate() {
            tx.execute(
                "INSERT INTO ducklake_partition_column
                     (partition_id, table_id, partition_key_index, column_id, transform)
                 VALUES (?, ?, ?, ?, ?)",
                params![
                    partition_id,
                    table_id,
                    key_index as i64,
                    *column_id,
                    columns[key_index].1.to_catalog_string()
                ],
            )?;
        }

        let new_schema_version = bump_schema_version(&tx, new_snapshot)?;
        record_schema_version(&tx, new_snapshot, new_schema_version, table_id)?;
        create_eager_inlined_table(&tx, table_id, new_schema_version)?;
        record_snapshot_changes(
            &tx,
            new_snapshot,
            &format!("altered_table:{table_id}"),
            &SnapshotCommitMetadata::default(),
        )?;
        tx.commit()?;
        Ok(new_snapshot)
    }

    fn live_partition_spec(
        &self,
        table_id: i64,
    ) -> Result<Option<crate::partition::PartitionSpec>> {
        let conn = self.connection();
        let mut stmt = conn.prepare(
            "SELECT pi.partition_id, pc.partition_key_index, pc.column_id, pc.transform
             FROM ducklake_partition_info AS pi
             JOIN ducklake_partition_column AS pc
               ON pc.partition_id = pi.partition_id AND pc.table_id = pi.table_id
             WHERE pi.table_id = ? AND pi.end_snapshot IS NULL
             ORDER BY pc.partition_key_index",
        )?;
        let rows = stmt
            .query_map(duckdb::params![table_id], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    i32::try_from(row.get::<_, i64>(1)?).unwrap_or(0),
                    row.get::<_, i64>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        // prune_safe = false: this spec is for laying out a write, never pruning.
        Ok(crate::partition::PartitionSpec::from_rows(rows, false))
    }

    fn reset_partition_spec(&self, table_id: i64) -> Result<i64> {
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let (new_snapshot, _carried) = insert_snapshot(&tx)?;
        let ended = tx.execute(
            "UPDATE ducklake_partition_info SET end_snapshot = ?
             WHERE table_id = ? AND end_snapshot IS NULL",
            params![new_snapshot, table_id],
        )?;
        if ended == 0 {
            // Nothing to reset: roll back the snapshot and report the head.
            drop(tx);
            let head: i64 = conn.query_row(
                "SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_snapshot",
                [],
                |row| row.get(0),
            )?;
            return Ok(head);
        }
        let new_schema_version = bump_schema_version(&tx, new_snapshot)?;
        record_schema_version(&tx, new_snapshot, new_schema_version, table_id)?;
        create_eager_inlined_table(&tx, table_id, new_schema_version)?;
        record_snapshot_changes(
            &tx,
            new_snapshot,
            &format!("altered_table:{table_id}"),
            &SnapshotCommitMetadata::default(),
        )?;
        tx.commit()?;
        Ok(new_snapshot)
    }

    fn live_sort_spec(&self, table_id: i64) -> Result<Option<crate::sort::SortSpec>> {
        let conn = self.connection();
        let mut stmt = conn.prepare(
            "SELECT si.sort_id, se.sort_key_index, se.expression, se.dialect,
                    se.sort_direction, se.null_order
             FROM ducklake_sort_info AS si
             JOIN ducklake_sort_expression AS se
               ON se.sort_id = si.sort_id AND se.table_id = si.table_id
             WHERE si.table_id = ? AND si.end_snapshot IS NULL
             ORDER BY se.sort_key_index",
        )?;
        let rows = stmt
            .query_map(duckdb::params![table_id], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    i32::try_from(row.get::<_, i64>(1)?).unwrap_or(0),
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, String>(5)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(crate::sort::SortSpec::from_rows(rows))
    }

    fn set_sort_spec(&self, table_id: i64, fields: &[crate::sort::SortField]) -> Result<i64> {
        if fields.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "set_sort_spec: at least one sort key is required (use reset_sort_spec to clear)"
                    .to_string(),
            ));
        }
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let sort_id = reserve_ids_of(&tx, IdAllocator::Catalog, 1)?;
        let (new_snapshot, _carried) = insert_snapshot(&tx)?;
        // Official bumps the schema version on every sort-order change, with no
        // `ducklake_schema_versions` row (checked with the DuckDB CLI).
        bump_schema_version(&tx, new_snapshot)?;

        // Validate every sort key resolves to a live column (v1 supports bare column
        // keys only), so a bad SET fails here rather than silently producing
        // unsorted writes later. A key binds to its column ignoring case, as
        // DuckDB's binder binds it.
        let names = tx
            .prepare(
                "SELECT column_name FROM ducklake_column
                 WHERE table_id = ? AND end_snapshot IS NULL AND parent_column IS NULL",
            )?
            .query_map(params![table_id], |row| row.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        crate::sort::check_sort_key_columns(fields, &names)?;

        tx.execute(
            "UPDATE ducklake_sort_info SET end_snapshot = ?
             WHERE table_id = ? AND end_snapshot IS NULL",
            params![new_snapshot, table_id],
        )?;
        tx.execute(
            "INSERT INTO ducklake_sort_info
                 (sort_id, table_id, begin_snapshot, end_snapshot)
             VALUES (?, ?, ?, NULL)",
            params![sort_id, table_id, new_snapshot],
        )?;
        for field in fields {
            tx.execute(
                "INSERT INTO ducklake_sort_expression
                     (sort_id, table_id, sort_key_index, expression, dialect,
                      sort_direction, null_order)
                 VALUES (?, ?, ?, ?, ?, ?, ?)",
                params![
                    sort_id,
                    table_id,
                    field.sort_key_index as i64,
                    field.expression.as_str(),
                    field.dialect.as_str(),
                    field.direction.to_catalog_string(),
                    field.null_order.to_catalog_string()
                ],
            )?;
        }
        record_snapshot_changes(
            &tx,
            new_snapshot,
            &format!("altered_table:{table_id}"),
            &SnapshotCommitMetadata::default(),
        )?;
        tx.commit()?;
        Ok(new_snapshot)
    }

    fn reset_sort_spec(&self, table_id: i64) -> Result<i64> {
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let (new_snapshot, _carried) = insert_snapshot(&tx)?;
        bump_schema_version(&tx, new_snapshot)?;
        tx.execute(
            "UPDATE ducklake_sort_info SET end_snapshot = ?
             WHERE table_id = ? AND end_snapshot IS NULL",
            params![new_snapshot, table_id],
        )?;
        record_snapshot_changes(
            &tx,
            new_snapshot,
            &format!("altered_table:{table_id}"),
            &SnapshotCommitMetadata::default(),
        )?;
        tx.commit()?;
        Ok(new_snapshot)
    }

    fn publish_snapshot(
        &self,
        table_id: i64,
        schema_name: &str,
        table_name: &str,
        _snapshot_id: i64,
        mode: WriteMode,
        base_snapshot: i64,
        columns: &[ColumnDef],
        column_ids: &[i64],
    ) -> Result<CommitIds> {
        // Fileless commit point (CREATE TABLE, zero-row Replace). Single-catalog
        // DuckDB defers the snapshot-row insert out of begin_write_transaction,
        // so this is NOT the trait's no-op default: it inserts the deferred
        // snapshot row + column generation and, for Replace, retires the prior
        // generation — making the new head visible atomically.
        let mut conn = self.connection();
        let tx = conn.transaction()?;
        let snapshot_id = finalize_snapshot(
            &tx,
            table_id,
            schema_name,
            table_name,
            columns,
            column_ids,
            mode,
            base_snapshot,
            self.reserved_tables.take(table_id),
        )?;
        record_table_write_changes(
            &tx,
            snapshot_id,
            table_id,
            schema_name,
            table_name,
            mode,
            false,
            false,
            &SnapshotCommitMetadata::default(),
        )?;
        let schema_id: i64 = tx.query_row(
            "SELECT schema_id FROM ducklake_table WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )?;
        tx.commit()?;
        Ok(CommitIds {
            snapshot_id,
            schema_id,
            table_id,
        })
    }

    fn end_table_files(&self, table_id: i64, snapshot_id: i64) -> Result<u64> {
        // End-snapshotting every visible file lowers the table's statistics as
        // official's dropped files do. next_row_id is deliberately NOT reset
        // (rowids stay monotonic).
        let mut conn = self.connection();
        let tx = conn.transaction()?;

        let (files, rows, bytes) = dropped_file_totals(&tx, table_id, "begin_snapshot >= ?", 0)?;
        if files > 0 {
            apply_dropped_file_stats(&tx, table_id, rows, bytes)?;
        }

        let rows_affected = tx.execute(
            "UPDATE ducklake_data_file SET end_snapshot = ?
             WHERE table_id = ? AND end_snapshot IS NULL",
            params![snapshot_id, table_id],
        )? as u64;

        tx.commit()?;
        Ok(rows_affected)
    }

    fn get_data_path(&self) -> Result<String> {
        let conn = self.connection();
        let row: Option<String> = conn
            .query_row(
                "SELECT value FROM ducklake_metadata WHERE key = ? AND scope IS NULL",
                params!["data_path"],
                |row| row.get(0),
            )
            .optional()?;
        match row {
            Some(path) => Ok(path),
            None => Err(crate::error::DuckLakeError::InvalidConfig(
                "Missing required catalog metadata: 'data_path' not configured.".to_string(),
            )),
        }
    }

    fn get_table_directory(&self, schema_name: &str, table_name: &str) -> Result<Option<String>> {
        let data_path = self.get_data_path()?;
        let conn = self.connection();
        let row: Option<StoredTablePaths> = conn
            .query_row(
                "SELECT s.path, s.path_is_relative, t.path, t.path_is_relative
                 FROM ducklake_schema s
                 LEFT JOIN ducklake_table t
                     ON t.schema_id = s.schema_id AND t.table_name = ? AND t.end_snapshot IS NULL
                 WHERE s.schema_name = ? AND s.end_snapshot IS NULL",
                params![table_name, schema_name],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .optional()?;
        row.map(
            |(schema_path, schema_relative, table_path, table_relative)| {
                table_directory(
                    &data_path,
                    (&schema_path, schema_relative.unwrap_or(true)),
                    (
                        &table_path.unwrap_or_else(|| directory_path(table_name)),
                        table_relative.unwrap_or(true),
                    ),
                )
            },
        )
        .transpose()
    }

    fn get_table_column_nullability(
        &self,
        schema_name: &str,
        table_name: &str,
    ) -> Result<Option<Vec<(String, bool)>>> {
        let conn = self.connection();
        let mut statement = conn.prepare(
            "SELECT c.column_name, c.nulls_allowed
             FROM ducklake_column c
             JOIN ducklake_table t ON t.table_id = c.table_id
             JOIN ducklake_schema s ON s.schema_id = t.schema_id
             WHERE s.schema_name = ? AND s.end_snapshot IS NULL
               AND t.table_name = ? AND t.end_snapshot IS NULL
               AND c.end_snapshot IS NULL AND c.parent_column IS NULL
             ORDER BY c.column_order",
        )?;
        let rows = statement.query_map(params![schema_name, table_name], |row| {
            let name: String = row.get(0)?;
            let nullable: Option<bool> = row.get(1)?;
            Ok((name, nullable.unwrap_or(true)))
        })?;
        let columns = rows.collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((!columns.is_empty()).then_some(columns))
    }

    fn set_data_path(&self, path: &str) -> Result<()> {
        let path = directory_path(path);
        let mut conn = self.connection();
        let current: Option<String> = conn
            .query_row(
                "SELECT value FROM ducklake_metadata WHERE key = 'data_path' AND scope IS NULL",
                [],
                |row| row.get(0),
            )
            .optional()?;
        if current.as_deref() == Some(path.as_str()) {
            return Ok(());
        }

        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM ducklake_metadata WHERE key = 'data_path' AND scope IS NULL",
            [],
        )?;
        tx.execute(
            "INSERT INTO ducklake_metadata (key, value, scope) VALUES ('data_path', ?, NULL)",
            params![path],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn initialize_schema(&self) -> Result<()> {
        self.create_catalog(DuckLakeFormat::default())
    }

    fn begin_write_transaction(
        &self,
        schema_name: &str,
        table_name: &str,
        columns: &[ColumnDef],
        mode: WriteMode,
    ) -> Result<WriteSetupResult> {
        validate_name(schema_name, "Schema")?;
        validate_name(table_name, "Table")?;
        if columns.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "Table must have at least one column".to_string(),
            ));
        }
        let mut conn = self.connection();
        let tx = conn.transaction()?;

        // Reserve the column ids first. These match the staged parquet field ids.
        let catalog_columns = catalog_column_defs(columns)?;
        let n = catalog_columns.len() as i64;
        reserve_ids(&tx, "next_column_id", n)?;

        // The catalog head this write is based on; a Replace commit aborts if
        // another writer published a newer generation of the table past it.
        let base_snapshot_id: i64 = tx.query_row(
            "SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_snapshot",
            [],
            |row| row.get(0),
        )?;

        // Tentative id for WriteSetupResult; the real one is assigned at the
        // commit (finalize_snapshot), so it may differ under concurrency.
        let snapshot_id: i64 = base_snapshot_id + 1;

        // Look up, do not create: a new schema or table gets an id from its
        // sequence here and its row at the commit, so a write that fails before
        // the commit leaves no row behind.
        let schema_id: i64 = tx
            .query_row(
                "SELECT schema_id FROM ducklake_schema
                 WHERE schema_name = ? AND end_snapshot IS NULL",
                params![schema_name],
                |row| row.get(0),
            )
            .optional()?
            .map_or_else(|| reserve_ids_of(&tx, IdAllocator::Catalog, 1), Ok)?;

        let table_id: i64 = tx
            .query_row(
                "SELECT table_id FROM ducklake_table
                 WHERE schema_id = ? AND table_name = ? AND end_snapshot IS NULL",
                params![schema_id, table_name],
                |row| row.get(0),
            )
            .optional()?
            .map_or_else(
                || {
                    let id = reserve_ids_of(&tx, IdAllocator::Catalog, 1)?;
                    self.reserved_tables.insert(id);
                    Ok::<_, crate::DuckLakeError>(id)
                },
                Ok,
            )?;
        // Freshly reserved ids. Only a genuinely-new column consumes one below; an
        // existing column keeps its current id, so some may go unused (harmless
        // monotonic-counter gaps).
        let last_column_id = raise_column_ids_past_table(&tx, table_id, n)?;
        let fresh_ids: Vec<i64> = ((last_column_id - n + 1)..=last_column_id).collect();

        // Existing columns to (a) check schema compatibility and (b) REUSE each
        // column's id (column_id == parquet field_id == a column's stable
        // identity). Collected into owned Vec so the statement drops before the
        // commit that follows.
        let existing_rows: Vec<(String, String, i64, Option<i64>)> = {
            let mut stmt = tx.prepare(
                "SELECT column_name, column_type, column_id, parent_column
                 FROM ducklake_column
                 WHERE table_id = ? AND end_snapshot IS NULL
                 ORDER BY column_order",
            )?;
            let mapped = stmt.query_map(params![table_id], |row| {
                let name: String = row.get(0)?;
                let col_type: String = row.get(1)?;
                let cid: i64 = row.get(2)?;
                let parent_column: Option<i64> = row.get(3)?;
                Ok((name, col_type, cid, parent_column))
            })?;
            mapped.collect::<std::result::Result<Vec<_>, duckdb::Error>>()?
        };

        let mut existing_catalog_columns = Vec::with_capacity(existing_rows.len());
        for (name, ducklake_type, column_id, parent_column) in existing_rows {
            existing_catalog_columns.push(ExistingCatalogColumn {
                column_id,
                name,
                ducklake_type,
                parent_column,
            });
        }
        let field_ids = assign_column_ids(&catalog_columns, &existing_catalog_columns, &fresh_ids)?;

        // Data-write policy: a data write — Replace OR Append — must NOT change a
        // column's type (that is schema evolution, which must go through
        // promote_column_type). Comparison is canonical (int64 ≡ bigint) so an
        // alias-only restatement is a no-op. Append additionally requires a
        // genuinely new column to be nullable. Mirrors the SQLite writer.
        if !existing_catalog_columns.is_empty() {
            use std::collections::HashMap;
            let existing_map: HashMap<i64, &ExistingCatalogColumn> = existing_catalog_columns
                .iter()
                .map(|column| (column.column_id, column))
                .collect();

            for (new_column, column_id) in catalog_columns.iter().zip(&field_ids) {
                if let Some(existing_column) = existing_map.get(column_id) {
                    let same_type =
                        catalog_column_type_equal(&existing_column.ducklake_type, new_column);
                    if !same_type {
                        return Err(crate::error::DuckLakeError::UnsupportedTypeChange {
                            operation: TypeChangeOperation::DataWrite {
                                mode: match mode {
                                    WriteMode::Replace => TypeChangeWriteMode::Replace,
                                    WriteMode::Append => TypeChangeWriteMode::Append,
                                },
                            },
                            column: new_column.name.clone(),
                            from: existing_column.ducklake_type.clone(),
                            to: new_column.ducklake_type.clone(),
                        });
                    }
                } else if mode == WriteMode::Append
                    && new_column.parent_index.is_none()
                    && !new_column.is_nullable
                {
                    return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                        "Schema evolution error: new column '{}' must be nullable. Adding non-nullable columns is not allowed.",
                        new_column.name
                    )));
                }
            }
        }

        // Final per-column ids: reuse the existing id for a column already in the
        // table, consume a freshly reserved id only for a genuinely new column.
        // These are baked into the staged parquet's field_id metadata, so they
        // must equal the ids finalize_snapshot commits. The column rows are
        // written at the commit point (not here).
        // Only the idempotent get-or-create schema/table rows are committed here;
        // they carry begin_snapshot = the reserved id and stay invisible until the
        // snapshot publishes, since schema/table reads ARE snapshot-scoped.
        tx.commit()?;

        Ok(WriteSetupResult {
            snapshot_id,
            base_snapshot_id,
            schema_id,
            table_id,
            column_ids: top_level_column_ids(&catalog_columns, &field_ids)?,
            field_ids,
        })
    }
}

fn enforce_inline_partition_fence(
    tx: &Transaction<'_>,
    table_id: i64,
    base_snapshot: i64,
) -> Result<()> {
    let changed: i64 = tx.query_row("SELECT COUNT(*) FROM ducklake_partition_info WHERE table_id = ? AND (begin_snapshot > ? OR end_snapshot > ?)", params![table_id, base_snapshot, base_snapshot], |row| row.get(0))?;
    if changed != 0 {
        return Err(crate::DuckLakeError::Conflict(format!(
            "partition spec for table {table_id} changed during inline write; retry the write"
        )));
    }
    Ok(())
}

/// The backend name migrations report under.
const BACKEND: &str = "duckdb";

/// The columns of the catalog's own tables, for reporting what a migration
/// changed.
fn catalog_shape(conn: &Connection) -> Result<crate::metadata_writer::CatalogShape> {
    let mut statement = conn.prepare(
        "SELECT table_name, column_name FROM duckdb_columns()
         WHERE database_name = current_database() AND schema_name = current_schema()",
    )?;
    let columns = statement
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(columns
        .into_iter()
        .filter(|(table, _)| crate::metadata_writer::in_catalog_shape(table))
        .collect())
}

/// Record the schema version of each inlined data table that
/// `ducklake_schema_versions` lacks; see
/// [`crate::metadata_writer::unrecorded_inlined_versions`]. Idempotent.
fn record_inlined_versions(conn: &mut Connection) -> Result<()> {
    use crate::metadata_writer as shared;
    let tx = conn.transaction()?;
    let unrecorded = tx
        .prepare(shared::SQL_UNRECORDED_INLINED_VERSIONS)?
        .query_map([], |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get(3)?,
                row.get(4)?,
            ))
        })?
        .collect::<std::result::Result<Vec<shared::UnrecordedInlinedVersion>, _>>()?;
    if unrecorded.is_empty() {
        return Ok(());
    }
    let physical = tx
        .prepare(
            "SELECT idt.table_name, c.column_name
             FROM ducklake_inlined_data_tables idt
             JOIN duckdb_columns() c ON c.table_name = idt.table_name
             WHERE c.database_name = current_database() AND c.schema_name = current_schema()",
        )?
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<std::result::Result<Vec<(String, String)>, _>>()?;
    let rows = shared::unrecorded_inlined_versions(BACKEND, unrecorded, physical);
    for (begin_snapshot, schema_version, table_id) in &rows {
        tx.execute(
            "INSERT INTO ducklake_schema_versions (begin_snapshot, schema_version, table_id)
             VALUES (?, ?, ?)",
            params![begin_snapshot, schema_version, table_id],
        )?;
    }
    tx.commit()?;
    shared::log_migration_step(
        BACKEND,
        "migrate",
        shared::RECORD_INLINED_VERSIONS_STEP,
        rows.len() as u64,
        "rows",
    );
    Ok(())
}

/// Merge the rows of every live table's inlined data tables into the table's
/// `ducklake_table_column_stats`, which a release before layout version 3
/// gathered from data files alone, while official trusts them to cover the
/// inlined rows too. Bounds only widen, so a table whose statistics already
/// cover its inlined rows keeps them, and running it again changes nothing.
/// See [`crate::metadata_writer::unrecorded_inlined_stats`]. One transaction
/// per table. A table whose inlined rows cannot be read or merged does not
/// stop the others: its column statistics are made unknown, which no reader
/// prunes with, and a warning names it.
fn merge_unrecorded_inlined_stats(conn: &Arc<Mutex<Connection>>, path: &str) -> Result<()> {
    use crate::metadata_writer as shared;
    let lock = || conn.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let (head, tables) = {
        let conn = lock();
        let head: Option<i64> = conn.query_row(
            "SELECT MAX(snapshot_id) FROM ducklake_snapshot",
            [],
            |row| row.get(0),
        )?;
        let mut statement = conn.prepare(shared::SQL_LIVE_TABLES_WITH_INLINED_DATA)?;
        let tables = statement
            .query_map([], |row| row.get::<_, i64>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        (head, tables)
    };
    let Some(head) = head else {
        return Ok(());
    };
    let provider = crate::metadata_provider_duckdb::DuckdbMetadataProvider::from_shared_connection(
        Arc::clone(conn),
        path.to_string(),
    );
    let mut merged_tables = 0u64;
    let mut unknown_tables = 0u64;
    for table_id in tables {
        match merge_table_inlined_stats(conn, &provider, table_id, head) {
            Ok(merged) => merged_tables += u64::from(merged),
            Err(error) => {
                shared::log_unmerged_inlined_stats(BACKEND, table_id, &error);
                lock().execute(shared::SQL_FORGET_TABLE_COLUMN_STATS, params![table_id])?;
                unknown_tables += 1;
            },
        }
    }
    shared::log_migration_step(
        BACKEND,
        "migrate",
        "merge inlined rows into table column statistics",
        merged_tables,
        "tables",
    );
    shared::log_migration_step(
        BACKEND,
        "migrate",
        "make unknown the column statistics of tables whose inlined rows could not be merged",
        unknown_tables,
        "tables",
    );
    Ok(())
}

/// Merge the inlined rows of table `table_id` at snapshot `head` into its
/// column statistics, in one transaction; `false` when it has none.
fn merge_table_inlined_stats(
    conn: &Arc<Mutex<Connection>>,
    provider: &crate::metadata_provider_duckdb::DuckdbMetadataProvider,
    table_id: i64,
    head: i64,
) -> Result<bool> {
    use crate::metadata_provider::MetadataProvider;
    use crate::metadata_writer as shared;
    let inlined = provider.get_inlined_data_for_flush(table_id, head)?;
    if inlined.is_empty() {
        return Ok(false);
    }
    let mut conn = conn.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let tx = conn.transaction()?;
    let next_row_id: Option<i64> = tx
        .query_row(
            "SELECT next_row_id FROM ducklake_table_stats WHERE table_id = ?",
            params![table_id],
            |row| row.get(0),
        )
        .optional()?;
    let whole = shared::inlined_rows_are_whole_table(
        &load_table_stats(&tx, table_id)?,
        next_row_id,
        &inlined,
    );
    for data in &inlined {
        let stored = crate::stats_encode::StoredTableStats {
            initialized: !whole,
            ..load_table_stats(&tx, table_id)?
        };
        let (fields, new) = shared::unrecorded_inlined_stats(&stored, data)?;
        let new = [new];
        let candidates = crate::stats_encode::null_only_candidates(&stored, &new);
        let null_only = null_only_columns(&tx, table_id, candidates)?;
        let merged =
            crate::stats_encode::merge_table_column_stats(stored, &null_only, &new, |id| {
                shared::stat_kind_of(&fields, id)
            });
        store_table_column_stats(&tx, table_id, merged)?;
    }
    tx.commit()?;
    Ok(true)
}

/// [`DuckdbMetadataWriter::migrate`] on `shared`, a connection to the
/// catalog at `path`.
fn migrate_connection(shared: &Arc<Mutex<Connection>>, path: &str) -> Result<()> {
    let lock = || {
        shared
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    };
    let state = catalog_state(&lock())?;
    match state {
        CatalogState::Absent => Err(crate::DuckLakeError::InvalidConfig(
            "no DuckLake catalog to migrate; create one with new_with_init".to_string(),
        )),
        CatalogState::Current | CatalogState::NewerCompatible(_) => {
            crate::metadata_writer::log_migration_not_needed(BACKEND, "migrate", &state);
            Ok(())
        },
        _ => {
            require_migratable(&state)?;
            crate::metadata_writer::log_migration_start(BACKEND, "migrate", &state);
            let before = {
                let mut conn = lock();
                let before = catalog_shape(&conn)?;
                upgrade(&mut conn)?;
                record_inlined_versions(&mut conn)?;
                before
            };
            merge_unrecorded_inlined_stats(shared, path)?;
            let mut conn = lock();
            stamp(&mut conn, None)?;
            crate::metadata_writer::log_migration_finished(
                BACKEND,
                "migrate",
                &before,
                &catalog_shape(&conn)?,
            );
            Ok(())
        },
    }
}

/// Make a cast between `TIMESTAMP` and `TIMESTAMPTZ` on this connection keep
/// a UTC instant. DuckDB's own cast keeps it; its `icu` extension, once
/// loaded, casts in the session's time zone instead, so a connection that has
/// it gets a UTC session. Nothing here loads or installs the extension.
fn cast_timestamps_in_utc(tx: &Transaction<'_>) -> Result<()> {
    let icu_loaded: bool = tx.query_row(
        "SELECT COALESCE(bool_or(loaded), false) FROM duckdb_extensions()
         WHERE extension_name = 'icu'",
        [],
        |row| row.get(0),
    )?;
    if icu_loaded {
        tx.execute_batch("SET TimeZone = 'UTC'")?;
    }
    Ok(())
}

/// The indexes of `table` as `(name, definition)`. DuckDB alters no table an
/// index depends on, so a change to the table drops them and runs their
/// definitions again after.
fn table_indexes(tx: &Transaction<'_>, table: &str) -> Result<Vec<(String, String)>> {
    let mut statement =
        tx.prepare("SELECT index_name, sql FROM duckdb_indexes() WHERE table_name = ?")?;
    Ok(statement
        .query_map(params![table], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?)
}

/// Declare `ducklake_snapshot.snapshot_time` and
/// `ducklake_files_scheduled_for_deletion.schedule_start` `TIMESTAMPTZ`, as
/// official declares them, where a release before layout version 3 declared
/// them `TIMESTAMP`. The stored values are UTC instants and stay the same
/// instants ([`cast_timestamps_in_utc`]). A value official DuckDB wrote there
/// from a session in another time zone is that session's wall time, which
/// nothing tells apart from a UTC one; it is converted as UTC. Idempotent: a
/// column already declared `TIMESTAMPTZ` is left alone.
fn declare_catalog_times_timestamptz(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction()?;
    let mut retyped = 0u64;
    for (table, column) in crate::metadata_writer::CATALOG_TIME_COLUMNS {
        let declared: Option<String> = tx
            .query_row(
                "SELECT type FROM pragma_table_info(?) WHERE name = ?",
                params![table, column],
                |row| row.get(0),
            )
            .optional()?;
        if declared.as_deref() != Some("TIMESTAMP") {
            continue;
        }
        if retyped == 0 {
            cast_timestamps_in_utc(&tx)?;
        }
        let indexes = table_indexes(&tx, table)?;
        for (index, _) in &indexes {
            tx.execute_batch(&format!("DROP INDEX {}", quote_ident(index)))?;
        }
        tx.execute_batch(&format!(
            "ALTER TABLE {table} ALTER COLUMN {column} SET DATA TYPE TIMESTAMPTZ"
        ))?;
        for (_, sql) in &indexes {
            tx.execute_batch(sql)?;
        }
        retyped += 1;
    }
    tx.commit()?;
    crate::metadata_writer::log_migration_step(
        BACKEND,
        "migrate",
        "declare snapshot_time and schedule_start TIMESTAMPTZ",
        retyped,
        "columns",
    );
    Ok(())
}

/// Drop the `UNIQUE (table_id, begin_snapshot)` constraint a release before
/// layout version 3 declared on `ducklake_schema_versions`, which official's
/// table does not have. DuckDB drops no constraint, so the table is created
/// again without it and takes the rows, in one transaction. Idempotent: a
/// table without the constraint is left alone.
fn drop_schema_versions_unique(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction()?;
    let constrained: bool = tx.query_row(
        "SELECT COUNT(*) > 0 FROM duckdb_constraints()
         WHERE database_name = current_database() AND schema_name = current_schema()
           AND table_name = 'ducklake_schema_versions' AND constraint_type = 'UNIQUE'",
        [],
        |row| row.get(0),
    )?;
    if constrained {
        tx.execute_batch(
            "CREATE TABLE ducklake_schema_versions_unconstrained (
                 begin_snapshot BIGINT NOT NULL,
                 schema_version BIGINT NOT NULL,
                 table_id BIGINT NOT NULL
             );
             INSERT INTO ducklake_schema_versions_unconstrained
                 SELECT begin_snapshot, schema_version, table_id FROM ducklake_schema_versions;
             DROP TABLE ducklake_schema_versions;
             ALTER TABLE ducklake_schema_versions_unconstrained
                 RENAME TO ducklake_schema_versions;",
        )?;
    }
    tx.commit()?;
    crate::metadata_writer::log_migration_step(
        BACKEND,
        "migrate",
        "drop the unique constraint of ducklake_schema_versions",
        u64::from(constrained),
        "tables",
    );
    Ok(())
}

/// Declare `TIMESTAMPTZ` each inlined column or nested field of DuckLake type
/// `timestamptz` that a release before layout version 3 declared `TIMESTAMP`,
/// as official declares it. The stored values are UTC instants and stay the
/// same instants ([`cast_timestamps_in_utc`]). A table's indexes are dropped
/// and created again around the change ([`table_indexes`]). Idempotent: a
/// column declared as official declares it is left alone.
fn declare_inlined_timestamptz(conn: &mut Connection) -> Result<()> {
    let tx = conn.transaction()?;
    let mut session_is_utc = false;
    let (mut retyped_tables, mut retyped_columns) = (0u64, 0u64);
    let tables = {
        let mut statement = tx.prepare(
            "SELECT table_id, table_name, schema_version FROM ducklake_inlined_data_tables",
        )?;
        statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
    };
    for (table_id, table, schema_version) in tables {
        let stored = {
            let mut statement =
                tx.prepare("SELECT name, type FROM pragma_table_info(?) ORDER BY cid")?;
            statement
                .query_map(params![table.as_str()], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        // The table holds the columns of the schema version it was created
        // for, which readers find the same way. The column rows of a live
        // table outlast the snapshot that began the version.
        let version_columns = {
            let mut statement =
                tx.prepare(&crate::metadata_provider::inlined_version_columns_sql(
                    &table,
                    crate::metadata_provider::SchemaVersionLedger::PerTable,
                    "?",
                ))?;
            statement
                .query_map(params![table_id], |row| {
                    Ok((
                        crate::metadata_provider::DuckLakeTableColumn::new(
                            row.get(0)?,
                            row.get(1)?,
                            row.get(2)?,
                            true,
                        ),
                        row.get::<_, Option<i64>>(3)?,
                    ))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        if version_columns.is_empty() {
            tracing::warn!(
                backend = BACKEND,
                migration = "migrate",
                inlined_table = %table,
                schema_version,
                "inlined data table left as it is: its table has no column at its \
                 schema version, so a TIMESTAMPTZ column it declares TIMESTAMP was \
                 not found"
            );
            continue;
        }
        let Ok(columns) = crate::metadata_provider::reconstruct_columns(version_columns) else {
            tracing::warn!(
                backend = BACKEND,
                migration = "migrate",
                inlined_table = %table,
                schema_version,
                "inlined data table left as it is: its table's columns at its schema \
                 version could not be reconstructed, so a TIMESTAMPTZ column it \
                 declares TIMESTAMP was not found"
            );
            continue;
        };
        // A stored column no column of the schema version is named like is
        // never compared.
        for (name, stored_type) in stored.iter().skip(3) {
            if stored_type.contains("TIMESTAMP")
                && !stored_type.contains("WITH TIME ZONE")
                && !columns.iter().any(|column| &column.column_name == name)
            {
                tracing::warn!(
                    backend = BACKEND,
                    migration = "migrate",
                    inlined_table = %table,
                    column = %name,
                    stored_type = %stored_type,
                    schema_version,
                    "inlined column left as it is: the table has no column of this name \
                     at the inlined data table's schema version, so whether it is a \
                     TIMESTAMPTZ declared TIMESTAMP is unknown"
                );
            }
        }
        let mut retyped = Vec::new();
        for column in &columns {
            let Some((_, stored_type)) = stored
                .iter()
                .skip(3)
                .find(|(name, _)| name == &column.column_name)
            else {
                // A column the table gained after this inlined data table
                // was created; the table does not hold it.
                continue;
            };
            let Ok(declared) = column
                .data_type()
                .and_then(|data_type| inlined_duckdb_type(&data_type, &column.column_type))
            else {
                tracing::warn!(
                    backend = BACKEND,
                    migration = "migrate",
                    inlined_table = %table,
                    column = %column.column_name,
                    column_type = %column.column_type,
                    "inlined column left as it is: its DuckLake type has no inlined \
                     DuckDB type to compare the stored one with"
                );
                continue;
            };
            let official: String = tx.query_row(
                &format!("SELECT typeof(CAST(NULL AS {declared}))"),
                [],
                |row| row.get(0),
            )?;
            if &official != stored_type && &official.replace(" WITH TIME ZONE", "") == stored_type {
                retyped.push((column.column_name.clone(), declared));
            }
        }
        if retyped.is_empty() {
            continue;
        }
        if !session_is_utc {
            cast_timestamps_in_utc(&tx)?;
            session_is_utc = true;
        }
        let indexes = table_indexes(&tx, &table)?;
        for (index, _) in &indexes {
            tx.execute_batch(&format!("DROP INDEX {}", quote_ident(index)))?;
        }
        for (column, declared) in &retyped {
            tx.execute_batch(&format!(
                "ALTER TABLE {} ALTER COLUMN {} SET DATA TYPE {declared}",
                quote_ident(&table),
                quote_ident(column),
            ))?;
        }
        for (_, sql) in &indexes {
            tx.execute_batch(sql)?;
        }
        retyped_tables += 1;
        retyped_columns += retyped.len() as u64;
    }
    tx.commit()?;
    for (changed, unit) in [(retyped_tables, "tables"), (retyped_columns, "columns")] {
        crate::metadata_writer::log_migration_step(
            BACKEND,
            "migrate",
            "declare inlined timestamptz columns TIMESTAMPTZ",
            changed,
            unit,
        );
    }
    Ok(())
}

/// Give every inlined data table the DuckLake 1.1 names of its system
/// columns, as official's `MigrateInlinedColumnNames` does. A table whose data
/// column already has one of those names is refused, as official refuses it.
/// DuckDB alters no table an index depends on, so a table's indexes are
/// dropped and created again around the renames. Returns how many tables it
/// renamed columns of.
fn rename_inlined_system_columns(tx: &Transaction<'_>) -> Result<u64> {
    let mut renamed = 0;
    let renames = [
        (
            InlinedSystemColumns::UNPREFIXED.row_id,
            InlinedSystemColumns::PREFIXED.row_id,
        ),
        (
            InlinedSystemColumns::UNPREFIXED.begin_snapshot,
            InlinedSystemColumns::PREFIXED.begin_snapshot,
        ),
        (
            InlinedSystemColumns::UNPREFIXED.end_snapshot,
            InlinedSystemColumns::PREFIXED.end_snapshot,
        ),
    ];
    let tables = {
        let mut statement = tx.prepare(
            "SELECT idt.table_name, COALESCE(tbl.table_name, idt.table_name)
             FROM ducklake_inlined_data_tables idt
             LEFT JOIN ducklake_table tbl
               ON idt.table_id = tbl.table_id AND tbl.end_snapshot IS NULL",
        )?;
        statement
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
    };
    for (table, user_table) in tables {
        let columns = {
            let mut statement = tx.prepare("SELECT name FROM pragma_table_info(?) ORDER BY cid")?;
            statement
                .query_map(params![table.as_str()], |row| row.get::<_, String>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        let pending = crate::metadata_writer::inlined_system_column_renames(
            &table,
            &user_table,
            &columns,
            &renames,
        )?;
        if pending.is_empty() {
            continue;
        }
        let indexes = table_indexes(tx, &table)?;
        for (index, _) in &indexes {
            tx.execute_batch(&format!("DROP INDEX {}", quote_ident(index)))?;
        }
        for (from, to) in pending {
            tx.execute_batch(&format!(
                "ALTER TABLE {} RENAME COLUMN {from} TO {to}",
                quote_ident(&table)
            ))?;
        }
        for (_, sql) in &indexes {
            tx.execute_batch(sql)?;
        }
        renamed += 1;
    }
    Ok(renamed)
}

/// Official's `MigrateRetypedBounds`: a release before DuckLake 1.1 stored the
/// bounds of an added file in the file's own type and kept a file's bounds
/// across a type change, so the bounds that read differently in the column's
/// type become unknown.
const SQL_FORMAT_1_1_RETYPED_BOUNDS: &str = r"
UPDATE ducklake_file_column_stats AS stats
SET min_value = CASE WHEN (TRY_CAST(TRY_CAST(stats.min_value AS REAL) AS VARCHAR) = stats.min_value AND TRY_CAST(TRY_CAST(stats.min_value AS REAL) AS DOUBLE PRECISION) <> TRY_CAST(stats.min_value AS DOUBLE PRECISION)) THEN NULL ELSE stats.min_value END,
    max_value = CASE WHEN (TRY_CAST(TRY_CAST(stats.max_value AS REAL) AS VARCHAR) = stats.max_value AND TRY_CAST(TRY_CAST(stats.max_value AS REAL) AS DOUBLE PRECISION) <> TRY_CAST(stats.max_value AS DOUBLE PRECISION)) THEN NULL ELSE stats.max_value END
WHERE EXISTS (SELECT 1 FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type IN ('float64'))
  AND (EXISTS (SELECT 1 FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type <> 'float64')
       OR EXISTS (SELECT 1 FROM ducklake_data_file AS added WHERE added.data_file_id = stats.data_file_id AND added.mapping_id IS NOT NULL))
  AND ((TRY_CAST(TRY_CAST(stats.min_value AS REAL) AS VARCHAR) = stats.min_value AND TRY_CAST(TRY_CAST(stats.min_value AS REAL) AS DOUBLE PRECISION) <> TRY_CAST(stats.min_value AS DOUBLE PRECISION))
       OR (TRY_CAST(TRY_CAST(stats.max_value AS REAL) AS VARCHAR) = stats.max_value AND TRY_CAST(TRY_CAST(stats.max_value AS REAL) AS DOUBLE PRECISION) <> TRY_CAST(stats.max_value AS DOUBLE PRECISION)));
UPDATE ducklake_file_column_stats AS stats
SET min_value = CASE WHEN length(regexp_extract(stats.min_value, '\.([0-9]+)', 1)) > (SELECT min(CASE column_type WHEN 'timestamp_s' THEN 0 WHEN 'timestamp_ms' THEN 3 ELSE 6 END) FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type IN ('timestamp', 'timestamp_ms', 'timestamp_s')) THEN NULL ELSE stats.min_value END,
    max_value = CASE WHEN length(regexp_extract(stats.max_value, '\.([0-9]+)', 1)) > (SELECT min(CASE column_type WHEN 'timestamp_s' THEN 0 WHEN 'timestamp_ms' THEN 3 ELSE 6 END) FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type IN ('timestamp', 'timestamp_ms', 'timestamp_s')) THEN NULL ELSE stats.max_value END
WHERE EXISTS (SELECT 1 FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type IN ('timestamp', 'timestamp_ms', 'timestamp_s'))
  AND EXISTS (SELECT 1 FROM ducklake_data_file AS added WHERE added.data_file_id = stats.data_file_id AND added.mapping_id IS NOT NULL)
  AND (length(regexp_extract(stats.min_value, '\.([0-9]+)', 1)) > (SELECT min(CASE column_type WHEN 'timestamp_s' THEN 0 WHEN 'timestamp_ms' THEN 3 ELSE 6 END) FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type IN ('timestamp', 'timestamp_ms', 'timestamp_s'))
       OR length(regexp_extract(stats.max_value, '\.([0-9]+)', 1)) > (SELECT min(CASE column_type WHEN 'timestamp_s' THEN 0 WHEN 'timestamp_ms' THEN 3 ELSE 6 END) FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type IN ('timestamp', 'timestamp_ms', 'timestamp_s')));
UPDATE ducklake_file_column_stats AS stats SET min_value = NULL, max_value = NULL
WHERE EXISTS (SELECT 1 FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type IN ('timestamptz'))
  AND EXISTS (SELECT 1 FROM ducklake_data_file AS added WHERE added.data_file_id = stats.data_file_id AND added.mapping_id IS NOT NULL)
  AND (stats.min_value IS NOT NULL OR stats.max_value IS NOT NULL);
UPDATE ducklake_table_column_stats AS stats SET min_value = NULL, max_value = NULL
WHERE (stats.min_value IS NOT NULL OR stats.max_value IS NOT NULL)
  AND ((EXISTS (SELECT 1 FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type IN ('float64'))
        AND (EXISTS (SELECT 1 FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type <> 'float64')
             OR EXISTS (SELECT 1 FROM ducklake_data_file AS added WHERE added.table_id = stats.table_id AND added.mapping_id IS NOT NULL)))
       OR ((EXISTS (SELECT 1 FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type IN ('timestamp', 'timestamp_ms', 'timestamp_s'))
            OR EXISTS (SELECT 1 FROM ducklake_column AS col WHERE col.table_id = stats.table_id AND col.column_id = stats.column_id AND col.column_type IN ('timestamptz')))
           AND EXISTS (SELECT 1 FROM ducklake_data_file AS added WHERE added.table_id = stats.table_id AND added.mapping_id IS NOT NULL)));
";

/// What DuckLake 1.1 adds to the tables of a 1.0 catalog, as official's
/// migration adds it: last in each table, so the tables match the ones
/// official creates.
const SQL_ADD_FORMAT_1_1: &str = "
    ALTER TABLE ducklake_data_file ADD COLUMN IF NOT EXISTS row_group_count BIGINT;
    ALTER TABLE ducklake_delete_file ADD COLUMN IF NOT EXISTS row_group_count BIGINT;
    ALTER TABLE ducklake_file_column_stats ADD COLUMN IF NOT EXISTS min_is_exact BOOLEAN;
    ALTER TABLE ducklake_file_column_stats ADD COLUMN IF NOT EXISTS max_is_exact BOOLEAN;
    ALTER TABLE ducklake_table_column_stats ADD COLUMN IF NOT EXISTS min_is_exact BOOLEAN;
    ALTER TABLE ducklake_table_column_stats ADD COLUMN IF NOT EXISTS max_is_exact BOOLEAN;
    ALTER TABLE ducklake_schema ADD COLUMN IF NOT EXISTS parent_schema_id BIGINT;
    CREATE TABLE IF NOT EXISTS ducklake_view_column_tag (
        view_id BIGINT,
        column_name VARCHAR,
        begin_snapshot BIGINT,
        end_snapshot BIGINT,
        key VARCHAR,
        value VARCHAR
    )";

/// Create the catalog in `format` in a database without one: its tables get
/// that format's shape and it records the format and the layout version.
fn create_and_stamp(conn: &mut Connection, format: DuckLakeFormat) -> Result<()> {
    upgrade(conn)?;
    stamp(conn, Some(format))
}

/// Create the catalog tables this release's layout has that the database
/// lacks and bring the tables of a catalog an earlier release created up to
/// it. Each step is idempotent; [`stamp`] records the layout version after.
fn upgrade(conn: &mut Connection) -> Result<()> {
    conn.execute_batch(SQL_CREATE_SCHEMA)?;
    for (table, columns) in POSITIONAL_TABLES {
        conn.execute_batch(&format!("CREATE TABLE IF NOT EXISTS {table} ({columns})"))?;
    }
    conn.execute_batch("ALTER TABLE ducklake_metadata ADD COLUMN IF NOT EXISTS scope VARCHAR")?;
    conn.execute_batch("ALTER TABLE ducklake_metadata ADD COLUMN IF NOT EXISTS scope_id BIGINT")?;
    conn.execute_batch(SQL_ADD_OFFICIAL_COLUMNS)?;
    // Upgrade a pre-existing catalog to carry ducklake_data_file.partition_id
    // (CREATE TABLE IF NOT EXISTS never alters an existing table). DuckDB supports
    // ADD COLUMN IF NOT EXISTS, so this is idempotent and lossless (NULL means
    // "not partitioned").
    conn.execute_batch(
        "ALTER TABLE ducklake_data_file ADD COLUMN IF NOT EXISTS partition_id BIGINT",
    )?;
    conn.execute_batch(
        "ALTER TABLE ducklake_snapshot_changes ALTER COLUMN changes_made DROP NOT NULL;
         ALTER TABLE ducklake_data_file ADD COLUMN IF NOT EXISTS partial_max BIGINT;
         ALTER TABLE ducklake_delete_file ADD COLUMN IF NOT EXISTS partial_max BIGINT",
    )?;
    // Seed the monotonic column_id allocator (snapshot_id uses MAX+1, so it
    // needs no counter). Idempotent on re-open, and seeded from the current
    // MAX so a pre-existing catalog continues without reusing ids.
    conn.execute_batch(
        "INSERT INTO ducklake_metadata (key, value, scope)
         SELECT 'next_column_id',
                CAST(COALESCE((SELECT MAX(column_id) FROM ducklake_column), 0) AS VARCHAR),
                NULL
         WHERE NOT EXISTS (
             SELECT 1 FROM ducklake_metadata WHERE key = 'next_column_id' AND scope IS NULL
         )",
    )?;
    // Give legacy directory paths the trailing `/` DuckLake readers expect.
    conn.execute_batch(
        "UPDATE ducklake_metadata SET value = value || '/'
         WHERE key = 'data_path' AND scope IS NULL AND value <> '' AND value NOT LIKE '%/';
         UPDATE ducklake_schema SET path = path || '/' WHERE path <> '' AND path NOT LIKE '%/';
         UPDATE ducklake_table SET path = path || '/' WHERE path <> '' AND path NOT LIKE '%/';",
    )?;
    conn.execute_batch(crate::metadata_writer::SQL_CANONICALIZE_LEGACY_BOOLEAN_SETTINGS)?;
    declare_inlined_timestamptz(conn)?;
    declare_catalog_times_timestamptz(conn)?;
    drop_schema_versions_unique(conn)
}

/// Record the layout version, last in a creation or a migration. `create` is
/// the format of a catalog being created, which it records and whose columns
/// the tables get. An existing catalog keeps its format, and one that records
/// [`DUCKLAKE_FORMAT`] gets the tables and columns of that format it lacks.
fn stamp(conn: &mut Connection, create: Option<DuckLakeFormat>) -> Result<()> {
    // A catalog this writer created before it kept the id watermarks has
    // them at their defaults; raise the head's past every id in use.
    let tx = conn.transaction()?;
    for allocator in [IdAllocator::Catalog, IdAllocator::File] {
        seed_id_allocator(&tx, allocator)?;
        let key = allocator.key();
        tx.execute(
            &format!(
                "UPDATE ducklake_snapshot
                 SET {key} = (SELECT CAST(value AS BIGINT) + 1 FROM ducklake_metadata
                              WHERE key = '{key}' AND scope IS NULL)
                 WHERE snapshot_id = (SELECT MAX(snapshot_id) FROM ducklake_snapshot)
                   AND {key} <= (SELECT CAST(value AS BIGINT) FROM ducklake_metadata
                                 WHERE key = '{key}' AND scope IS NULL)"
            ),
            [],
        )?;
    }
    let recorded: Option<String> = tx
        .query_row(
            "SELECT value FROM ducklake_metadata WHERE key = ? AND scope IS NULL",
            [DUCKLAKE_FORMAT_KEY],
            |row| row.get(0),
        )
        .optional()?;
    let format = create.map(DuckLakeFormat::as_str).or(recorded.as_deref());
    if format == Some(DUCKLAKE_FORMAT) {
        tx.execute_batch(SQL_ADD_FORMAT_1_1)?;
    }
    if let Some(format) = create {
        tx.execute(
            "INSERT INTO ducklake_metadata (key, value, scope) VALUES (?, ?, NULL)",
            [DUCKLAKE_FORMAT_KEY, format.as_str()],
        )?;
    }
    for (key, value) in SINGLE_CATALOG.stamp() {
        tx.execute(
            "DELETE FROM ducklake_metadata WHERE key = ? AND scope IS NULL",
            [key],
        )?;
        tx.execute(
            "INSERT INTO ducklake_metadata (key, value, scope) VALUES (?, ?, NULL)",
            [key, &value],
        )?;
    }
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DuckdbMetadataProvider;
    use crate::catalog_version::LAYOUT_VERSION_KEY;
    use crate::metadata_provider::MetadataProvider;
    use arrow::datatypes::{DataType, Field};
    use std::sync::Arc;
    use tempfile::TempDir;

    #[test]
    fn migrate_fixes_directory_paths_once() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("catalog.ducklake");
        let writer = DuckdbMetadataWriter::new_with_init(db_path.to_str().unwrap()).unwrap();
        writer.set_data_path("/tmp/ducklake-data").unwrap();
        let snapshot_id = writer.create_snapshot().unwrap();
        let (schema_id, _) = writer
            .get_or_create_schema("main", None, snapshot_id)
            .unwrap();
        writer
            .get_or_create_table(schema_id, "users", None, snapshot_id)
            .unwrap();
        let paths = |writer: &DuckdbMetadataWriter| {
            let conn = writer.connection();
            let data_path: String = conn
                .query_row(
                    "SELECT value FROM ducklake_metadata WHERE key = 'data_path' AND scope IS NULL",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            let schema_path: String = conn
                .query_row("SELECT path FROM ducklake_schema", [], |row| row.get(0))
                .unwrap();
            let table_path: String = conn
                .query_row("SELECT path FROM ducklake_table", [], |row| row.get(0))
                .unwrap();
            (data_path, schema_path, table_path)
        };
        let expected = (
            "/tmp/ducklake-data/".to_string(),
            "main/".to_string(),
            "users/".to_string(),
        );
        assert_eq!(paths(&writer), expected);

        writer
            .connection()
            .execute_batch(
                "UPDATE ducklake_metadata SET value = '/tmp/ducklake-data' WHERE key = 'data_path';
                 UPDATE ducklake_schema SET path = 'main';
                 UPDATE ducklake_table SET path = 'users';",
            )
            .unwrap();
        // An earlier release recorded no layout version and no DuckLake format.
        writer
            .connection()
            .execute(
                "DELETE FROM ducklake_metadata WHERE key IN (?, ?)",
                [LAYOUT_VERSION_KEY, DUCKLAKE_FORMAT_KEY],
            )
            .unwrap();
        drop(writer);
        for _ in 0..2 {
            DuckdbMetadataWriter::migrate(db_path.to_str().unwrap()).unwrap();
            let writer = DuckdbMetadataWriter::new(db_path.to_str().unwrap()).unwrap();
            assert_eq!(paths(&writer), expected);
        }
    }

    /// With `icu` loaded and a session that is not in UTC, the two time
    /// columns a release at layout version 2 declared `TIMESTAMP` become
    /// `TIMESTAMPTZ` at the UTC instants they held. Running the step again
    /// changes nothing.
    #[test]
    fn catalog_times_keep_their_instants_in_a_session_that_is_not_in_utc() {
        let temp = TempDir::new().unwrap();
        let mut conn = Connection::open(temp.path().join("catalog.db")).unwrap();
        create_and_stamp(&mut conn, DuckLakeFormat::default()).unwrap();
        conn.execute_batch(
            "INSERT INTO ducklake_snapshot (snapshot_id, snapshot_time, schema_version)
                 VALUES (7, TIMESTAMPTZ '2026-01-02 03:04:05.000006+00', 0);
             INSERT INTO ducklake_files_scheduled_for_deletion
                 VALUES (1, 'gone.parquet', true, TIMESTAMPTZ '2026-01-02 03:04:05.000006+00');
             SET TimeZone = 'UTC';
             ALTER TABLE ducklake_snapshot ALTER COLUMN snapshot_time SET DATA TYPE TIMESTAMP;
             ALTER TABLE ducklake_files_scheduled_for_deletion
                 ALTER COLUMN schedule_start SET DATA TYPE TIMESTAMP;
             SET TimeZone = 'Asia/Kolkata';",
        )
        .unwrap();
        let instant = chrono::NaiveDate::from_ymd_opt(2026, 1, 2)
            .unwrap()
            .and_hms_micro_opt(3, 4, 5, 6)
            .unwrap()
            .and_utc()
            .timestamp_micros();
        for _ in 0..2 {
            declare_catalog_times_timestamptz(&mut conn).unwrap();
            let read: (i64, String, i64, String) = conn
                .query_row(
                    "SELECT epoch_us(snapshot_time), typeof(snapshot_time),
                            (SELECT epoch_us(schedule_start)
                             FROM ducklake_files_scheduled_for_deletion),
                            (SELECT typeof(schedule_start)
                             FROM ducklake_files_scheduled_for_deletion)
                     FROM ducklake_snapshot WHERE snapshot_id = 7",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                )
                .unwrap();
            let zoned = "TIMESTAMP WITH TIME ZONE".to_string();
            assert_eq!(read, (instant, zoned.clone(), instant, zoned));
        }
    }

    /// Creating a catalog and migrating one at layout version 2 do not load
    /// `icu`: the bundled engine does not contain it, and loading it would
    /// fetch it. The migration retypes the time columns and an inlined
    /// `timestamptz` column, which a release at layout version 2 declared
    /// `TIMESTAMP`, and keeps their instants. Nothing here sets a time zone,
    /// which would load `icu`; without it DuckDB casts between `TIMESTAMP`
    /// and `TIMESTAMPTZ` in UTC.
    #[test]
    fn creating_and_migrating_a_catalog_does_not_load_icu() {
        use arrow::array::TimestampMicrosecondArray;
        use arrow::datatypes::TimeUnit;

        let icu_loaded = |conn: &Connection| -> bool {
            conn.query_row(
                "SELECT COALESCE(bool_or(loaded), false) FROM duckdb_extensions()
                 WHERE extension_name = 'icu'",
                [],
                |row| row.get(0),
            )
            .unwrap()
        };
        let temp = tempfile::TempDir::new().unwrap();
        let path = temp.path().join("catalog.db").display().to_string();
        let writer = DuckdbMetadataWriter::new_with_init(path.clone()).unwrap();
        assert!(!icu_loaded(&writer.connection()));
        let columns = vec![
            ColumnDef::new("id", "int32", false).unwrap(),
            ColumnDef::new("zoned", "timestamptz", true).unwrap(),
        ];
        let setup = writer
            .begin_write_transaction("main", "t", &columns, WriteMode::Append)
            .unwrap();
        let instant = 1_577_836_801_000_001_i64;
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "zoned",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(TimestampMicrosecondArray::from(vec![instant]).with_timezone("UTC")),
            ],
        )
        .unwrap();
        writer
            .register_inlined_data(
                setup.table_id,
                "main",
                "t",
                setup.snapshot_id,
                &[batch],
                WriteMode::Append,
                setup.base_snapshot_id,
                &columns,
                &setup.column_ids,
                &SnapshotCommitMetadata::default(),
                None,
            )
            .unwrap();
        let physical = inlined_table(&writer, setup.table_id);
        let instants = |conn: &Connection| -> Vec<i64> {
            let mut statement = conn
                .prepare(&format!(
                    "SELECT epoch_us(snapshot_time) FROM ducklake_snapshot
                     UNION ALL SELECT epoch_us(schedule_start)
                         FROM ducklake_files_scheduled_for_deletion
                     UNION ALL SELECT epoch_us(zoned) FROM {physical}"
                ))
                .unwrap();
            let mut instants = statement
                .query_map([], |row| row.get(0))
                .unwrap()
                .collect::<std::result::Result<Vec<i64>, _>>()
                .unwrap();
            instants.sort_unstable();
            instants
        };
        let declared = |conn: &Connection, table: &str, column: &str| -> String {
            conn.query_row(
                "SELECT type FROM pragma_table_info(?) WHERE name = ?",
                params![table, column],
                |row| row.get(0),
            )
            .unwrap()
        };
        let time_columns = [
            ("ducklake_snapshot", "snapshot_time"),
            ("ducklake_files_scheduled_for_deletion", "schedule_start"),
            (physical.as_str(), "zoned"),
        ];
        // The declarations of layout version 2: the time columns and the
        // inlined `timestamptz` column without a time zone, holding UTC.
        {
            let conn = writer.connection();
            conn.execute_batch(
                "INSERT INTO ducklake_files_scheduled_for_deletion
                     (data_file_id, path, path_is_relative, schedule_start)
                 VALUES (99, 'gone.parquet', true, TIMESTAMPTZ '2020-06-01 12:00:00.5+00')",
            )
            .unwrap();
            let before = instants(&conn);
            assert_eq!(before.len(), 3, "{before:?}");
            for (table, column) in time_columns {
                conn.execute_batch(&format!(
                    "ALTER TABLE {table} ALTER COLUMN {column} SET DATA TYPE TIMESTAMP"
                ))
                .unwrap();
                assert_eq!(declared(&conn, table, column), "TIMESTAMP");
            }
            conn.execute_batch(&format!(
                "UPDATE ducklake_metadata SET value = '2' WHERE key = '{LAYOUT_VERSION_KEY}'"
            ))
            .unwrap();
            assert_eq!(instants(&conn), before);
            assert!(!icu_loaded(&conn));
        }
        let before = instants(&writer.connection());
        drop(writer);
        assert!(matches!(
            DuckdbMetadataWriter::new(path.clone()),
            Err(crate::DuckLakeError::MigrationRequired(_))
        ));

        // `migrate`, on a connection this test keeps.
        let shared = Arc::new(Mutex::new(Connection::open(&path).unwrap()));
        migrate_connection(&shared, &path).unwrap();
        let conn = shared.lock().unwrap();
        for (table, column) in time_columns {
            assert_eq!(
                declared(&conn, table, column),
                "TIMESTAMP WITH TIME ZONE",
                "{table}.{column}"
            );
        }
        assert_eq!(instants(&conn), before);
        assert!(!icu_loaded(&conn));
        drop(conn);
        drop(shared);
        let writer = DuckdbMetadataWriter::new(path).unwrap();
        assert!(!icu_loaded(&writer.connection()));
    }

    #[test]
    fn migrate_declares_inlined_timestamptz_columns_without_moving_their_instants() {
        use arrow::array::TimestampMicrosecondArray;
        use arrow::datatypes::TimeUnit;

        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("catalog.ducklake");
        let writer = DuckdbMetadataWriter::new_with_init(db_path.to_str().unwrap()).unwrap();
        let columns = vec![
            ColumnDef::new("id", "int32", false).unwrap(),
            ColumnDef::new("zoned", "timestamptz", true).unwrap(),
            ColumnDef::new("naive", "timestamp", true).unwrap(),
        ];
        let setup = writer
            .begin_write_transaction("main", "t", &columns, WriteMode::Append)
            .unwrap();
        let instant = 1_577_836_800_000_000_i64;
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "zoned",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
            Field::new(
                "naive",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                true,
            ),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(TimestampMicrosecondArray::from(vec![instant]).with_timezone("UTC")),
                Arc::new(TimestampMicrosecondArray::from(vec![instant])),
            ],
        )
        .unwrap();
        writer
            .register_inlined_data(
                setup.table_id,
                "main",
                "t",
                setup.snapshot_id,
                &[batch],
                WriteMode::Append,
                setup.base_snapshot_id,
                &columns,
                &setup.column_ids,
                &SnapshotCommitMetadata::default(),
                None,
            )
            .unwrap();
        let physical = inlined_table(&writer, setup.table_id);
        // A release at layout version 2 declared the zoned column `TIMESTAMP`
        // and stored its UTC instant; an inlined index depends on the table.
        writer
            .connection()
            .execute_batch(&format!(
                "SET TimeZone = 'UTC';
                 ALTER TABLE {physical} ALTER COLUMN zoned SET DATA TYPE TIMESTAMP;
                 RESET TimeZone;
                 CREATE INDEX {physical}_id_idx ON {physical}(id);
                 UPDATE ducklake_metadata SET value = '2' WHERE key = '{LAYOUT_VERSION_KEY}';"
            ))
            .unwrap();
        drop(writer);
        assert!(matches!(
            DuckdbMetadataWriter::new(db_path.to_str().unwrap()),
            Err(crate::DuckLakeError::MigrationRequired(_))
        ));

        for _ in 0..2 {
            DuckdbMetadataWriter::migrate(db_path.to_str().unwrap()).unwrap();
            let writer = DuckdbMetadataWriter::new(db_path.to_str().unwrap()).unwrap();
            let conn = writer.connection();
            let declared = |column: &str| -> String {
                conn.query_row(
                    "SELECT type FROM pragma_table_info(?) WHERE name = ?",
                    params![physical.as_str(), column],
                    |row| row.get(0),
                )
                .unwrap()
            };
            assert_eq!(declared("zoned"), "TIMESTAMP WITH TIME ZONE");
            assert_eq!(declared("naive"), "TIMESTAMP");
            let (zoned, naive, indexes): (i64, i64, i64) = conn
                .query_row(
                    &format!(
                        "SELECT epoch_us(zoned), epoch_us(naive),
                                (SELECT COUNT(*) FROM duckdb_indexes() WHERE table_name = '{physical}')
                         FROM {physical}"
                    ),
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .unwrap();
            assert_eq!((zoned, naive, indexes), (instant, instant, 1));
        }
    }

    /// `migrate` and `migrate_to_ducklake_format` report what they changed:
    /// the start, each step that changed something with its count, and the
    /// end; a run with nothing to do says so; and an inlined column the
    /// retype step cannot check is named in a warning and left as it is.
    #[test]
    fn migrations_report_what_they_change() {
        use crate::metadata_writer::captured_log::capture;
        use arrow::array::TimestampMicrosecondArray;
        use arrow::datatypes::TimeUnit;

        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("catalog.ducklake");
        let path = db_path.to_str().unwrap();
        let writer = DuckdbMetadataWriter::new_with_init(path).unwrap();
        let columns = vec![
            ColumnDef::new("id", "int32", false).unwrap(),
            ColumnDef::new("zoned", "timestamptz", true).unwrap(),
            ColumnDef::new("lost", "timestamptz", true).unwrap(),
        ];
        let setup = writer
            .begin_write_transaction("main", "t", &columns, WriteMode::Append)
            .unwrap();
        let zoned = || {
            Arc::new(
                TimestampMicrosecondArray::from(vec![1_577_836_800_000_000_i64])
                    .with_timezone("UTC"),
            )
        };
        let zoned_type = DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
        let batch = RecordBatch::try_new(
            Arc::new(arrow::datatypes::Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("zoned", zoned_type.clone(), true),
                Field::new("lost", zoned_type, true),
            ])),
            vec![Arc::new(Int32Array::from(vec![1])), zoned(), zoned()],
        )
        .unwrap();
        writer
            .register_inlined_data(
                setup.table_id,
                "main",
                "t",
                setup.snapshot_id,
                &[batch],
                WriteMode::Append,
                setup.base_snapshot_id,
                &columns,
                &setup.column_ids,
                &SnapshotCommitMetadata::default(),
                None,
            )
            .unwrap();
        let physical = inlined_table(&writer, setup.table_id);
        // A catalog at layout version 2: both columns declared `TIMESTAMP`,
        // and one under a name the table's columns no longer have.
        writer
            .connection()
            .execute_batch(&format!(
                "SET TimeZone = 'UTC';
                 ALTER TABLE {physical} ALTER COLUMN zoned SET DATA TYPE TIMESTAMP;
                 ALTER TABLE {physical} ALTER COLUMN lost SET DATA TYPE TIMESTAMP;
                 RESET TimeZone;
                 ALTER TABLE {physical} RENAME COLUMN lost TO lost_before;
                 UPDATE ducklake_metadata SET value = '2' WHERE key = '{LAYOUT_VERSION_KEY}';"
            ))
            .unwrap();
        drop(writer);

        let has = |events: &[String], level: &str, needles: &[&str]| {
            events.iter().any(|event| {
                event.starts_with(level) && needles.iter().all(|needle| event.contains(needle))
            })
        };
        let (result, events) = capture(|| DuckdbMetadataWriter::migrate(path));
        result.unwrap();
        assert!(
            has(
                &events,
                "INFO",
                &["migration started", "migrate", "NeedsMigration(Some(2))"]
            ),
            "{events:#?}"
        );
        for unit in ["tables", "columns"] {
            assert!(
                has(
                    &events,
                    "INFO",
                    &["declare inlined timestamptz columns TIMESTAMPTZ", "changed=1", unit]
                ),
                "{unit}: {events:#?}"
            );
        }
        assert!(
            has(
                &events,
                "WARN",
                &["inlined column left as it is", &physical, "lost_before"]
            ),
            "{events:#?}"
        );
        assert!(
            has(&events, "INFO", &["migration finished", "columns_added="]),
            "{events:#?}"
        );
        assert!(
            events.iter().all(|event| !event.contains(path)),
            "a log line names the catalog's path: {events:#?}"
        );

        let (result, events) = capture(|| DuckdbMetadataWriter::migrate(path));
        result.unwrap();
        assert!(
            has(&events, "INFO", &["migration not needed", "migrate"]),
            "{events:#?}"
        );
        let (result, events) = capture(|| DuckdbMetadataWriter::migrate_to_ducklake_format(path));
        result.unwrap();
        assert!(
            has(
                &events,
                "INFO",
                &["migration not needed", "migrate_to_ducklake_format"]
            ),
            "{events:#?}"
        );
    }

    #[test]
    fn duckdb_writer_persists_recursive_columns() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("nested.ducklake");
        let writer = DuckdbMetadataWriter::new_with_init(db_path.to_str().unwrap()).unwrap();
        let levels = DataType::List(Arc::new(Field::new(
            "item",
            DataType::Struct(
                vec![
                    Arc::new(Field::new("price", DataType::Decimal128(38, 16), false)),
                    Arc::new(Field::new("count", DataType::UInt32, false)),
                ]
                .into(),
            ),
            false,
        )));
        let columns = vec![ColumnDef::from_arrow("bids", &levels, false).unwrap()];

        let setup = writer
            .begin_write_transaction("main", "depths", &columns, WriteMode::Replace)
            .unwrap();
        assert_eq!(setup.column_ids, vec![setup.field_ids[0]]);
        assert_eq!(setup.field_ids.len(), 4);
        writer
            .register_data_file(
                setup.table_id,
                "main",
                "depths",
                setup.snapshot_id,
                &DataFileInfo::new("depths.parquet", 1, 1),
                WriteMode::Replace,
                setup.base_snapshot_id,
                &columns,
                &setup.field_ids,
            )
            .unwrap();

        let mut connection = writer.connection();
        let transaction = connection.transaction().unwrap();
        let mut statement = transaction
            .prepare(
                "SELECT column_id, column_name, column_type, parent_column
                 FROM ducklake_column
                 WHERE table_id = ? AND end_snapshot IS NULL
                 ORDER BY column_order",
            )
            .unwrap();
        let rows = statement
            .query_map(params![setup.table_id], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, Option<i64>>(3)?,
                ))
            })
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(
            rows,
            vec![
                (setup.field_ids[0], "bids".into(), "list".into(), None),
                (
                    setup.field_ids[1],
                    "element".into(),
                    "struct".into(),
                    Some(setup.field_ids[0]),
                ),
                (
                    setup.field_ids[2],
                    "price".into(),
                    "decimal(38, 16)".into(),
                    Some(setup.field_ids[1]),
                ),
                (
                    setup.field_ids[3],
                    "count".into(),
                    "uint32".into(),
                    Some(setup.field_ids[1]),
                ),
            ]
        );
    }

    fn test_writer(temp: &TempDir) -> DuckdbMetadataWriter {
        let writer = DuckdbMetadataWriter::new_with_init(
            temp.path().join("catalog.ducklake").to_str().unwrap(),
        )
        .unwrap();
        writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
        writer
    }

    fn int_column() -> Vec<ColumnDef> {
        vec![ColumnDef::new("id", "int32", false).unwrap()]
    }

    fn append(
        writer: &DuckdbMetadataWriter,
        path: &str,
        rows: i64,
    ) -> (WriteSetupResult, CommitIds) {
        let columns = int_column();
        let setup = writer
            .begin_write_transaction("main", "t", &columns, WriteMode::Append)
            .unwrap();
        let commit = writer
            .register_data_file(
                setup.table_id,
                "main",
                "t",
                setup.snapshot_id,
                &DataFileInfo::new(path, rows * 10, rows),
                WriteMode::Append,
                setup.base_snapshot_id,
                &columns,
                &setup.column_ids,
            )
            .unwrap();
        (setup, commit)
    }

    fn file_id(writer: &DuckdbMetadataWriter, path: &str) -> i64 {
        writer
            .connection()
            .query_row(
                "SELECT data_file_id FROM ducklake_data_file WHERE path = ?",
                params![path],
                |row| row.get(0),
            )
            .unwrap()
    }

    fn append_inlined(
        writer: &DuckdbMetadataWriter,
        values: &[i32],
    ) -> (WriteSetupResult, CommitIds) {
        let columns = int_column();
        let setup = writer
            .begin_write_transaction("main", "t", &columns, WriteMode::Append)
            .unwrap();
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(values.to_vec()))])
            .unwrap();
        let commit = writer
            .register_inlined_data(
                setup.table_id,
                "main",
                "t",
                setup.snapshot_id,
                &[batch],
                WriteMode::Append,
                setup.base_snapshot_id,
                &columns,
                &setup.column_ids,
                &SnapshotCommitMetadata::default(),
                None,
            )
            .unwrap();
        (setup, commit)
    }

    fn inlined_table(writer: &DuckdbMetadataWriter, table_id: i64) -> String {
        writer
            .connection()
            .query_row(
                "SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id = ?",
                params![table_id],
                |row| row.get(0),
            )
            .unwrap()
    }

    fn changes_made(writer: &DuckdbMetadataWriter, snapshot_id: i64) -> Option<String> {
        writer
            .connection()
            .query_row(
                "SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = ?",
                params![snapshot_id],
                |row| row.get(0),
            )
            .unwrap()
    }

    /// End-to-end round trip: write a small table through the real write path
    /// (begin_write_transaction + register_data_file), then read every catalog
    /// facet back through the DuckdbMetadataProvider and assert the snapshot,
    /// data_path, table, columns and data-file rows are byte-compatible.
    #[test]
    fn duckdb_write_then_read_back_via_provider() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("catalog.ducklake");
        let db_path_str = db_path.to_str().unwrap().to_string();
        let data_path = temp.path().join("data");
        let data_path_str = data_path.to_str().unwrap().to_string();

        // --- write ---
        {
            let writer = DuckdbMetadataWriter::new_with_init(&db_path_str).unwrap();
            writer.set_data_path(&data_path_str).unwrap();

            let columns = vec![
                ColumnDef::new("id", "int64", false).unwrap(),
                ColumnDef::new("name", "varchar", true).unwrap(),
            ];

            let setup = writer
                .begin_write_transaction("main", "users", &columns, WriteMode::Append)
                .unwrap();
            assert_eq!(setup.column_ids.len(), 2);
            assert_eq!(setup.base_snapshot_id, 0, "fresh catalog: no prior head");

            let file = DataFileInfo::new("users/data-0.parquet", 1024, 3).with_footer_size(256);
            let commit = writer
                .register_data_file(
                    setup.table_id,
                    "main",
                    "users",
                    setup.snapshot_id,
                    &file,
                    WriteMode::Append,
                    setup.base_snapshot_id,
                    &columns,
                    &setup.column_ids,
                )
                .unwrap();
            assert_eq!(commit.snapshot_id, 1, "first write commits snapshot 1");
            // writer (and its read-write lock on the file) dropped at block end.
        }

        // --- read back through the provider (read-only connection) ---
        let provider = DuckdbMetadataProvider::new(&db_path_str).unwrap();

        let snapshot = provider.get_current_snapshot().unwrap();
        assert_eq!(snapshot, 1, "committed head is snapshot 1");

        assert_eq!(
            provider.get_data_path().unwrap(),
            format!("{data_path_str}/")
        );

        let schema = provider
            .get_schema_by_name("main", snapshot)
            .unwrap()
            .expect("schema 'main' must exist");
        let table = provider
            .get_table_by_name(schema.schema_id, "users", snapshot)
            .unwrap()
            .expect("table 'users' must exist");
        assert_eq!(table.table_name, "users");

        let cols = provider
            .get_table_structure(table.table_id, snapshot)
            .unwrap();
        assert_eq!(cols.len(), 2, "both columns must read back");
        assert_eq!(cols[0].column_name, "id");
        assert_eq!(cols[0].column_type, "int64");
        assert!(!cols[0].is_nullable);
        assert_eq!(cols[1].column_name, "name");
        assert_eq!(cols[1].column_type, "varchar");
        assert!(cols[1].is_nullable);

        let files = provider
            .get_table_files_for_select(table.table_id, snapshot)
            .unwrap();
        assert_eq!(files.len(), 1, "exactly one data file");
        assert_eq!(files[0].file.path, "users/data-0.parquet");
        assert!(files[0].file.path_is_relative);
        assert_eq!(files[0].file.file_size_bytes, 1024);
        assert_eq!(files[0].file.footer_size, Some(256));
        assert_eq!(files[0].max_row_count, Some(3));
        assert_eq!(
            files[0].row_id_start,
            Some(0),
            "first file starts at rowid 0"
        );
    }

    /// A second Append hands out a fresh, non-overlapping rowid range and
    /// accumulates the table stats — mirrors the SQLite writer's
    /// `row_id_start_advances_across_inserts`.
    #[test]
    fn duckdb_row_id_start_advances_across_appends() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("catalog.ducklake");
        let db_path_str = db_path.to_str().unwrap().to_string();

        let writer = DuckdbMetadataWriter::new_with_init(&db_path_str).unwrap();
        writer.set_data_path("/tmp/does-not-matter").unwrap();
        let columns = vec![ColumnDef::new("id", "int64", false).unwrap()];

        let setup1 = writer
            .begin_write_transaction("main", "t", &columns, WriteMode::Append)
            .unwrap();
        writer
            .register_data_file(
                setup1.table_id,
                "main",
                "t",
                setup1.snapshot_id,
                &DataFileInfo::new("a.parquet", 100, 3),
                WriteMode::Append,
                setup1.base_snapshot_id,
                &columns,
                &setup1.column_ids,
            )
            .unwrap();

        let setup2 = writer
            .begin_write_transaction("main", "t", &columns, WriteMode::Append)
            .unwrap();
        let commit2 = writer
            .register_data_file(
                setup2.table_id,
                "main",
                "t",
                setup2.snapshot_id,
                &DataFileInfo::new("b.parquet", 250, 7),
                WriteMode::Append,
                setup2.base_snapshot_id,
                &columns,
                &setup2.column_ids,
            )
            .unwrap();
        assert_eq!(commit2.snapshot_id, 2, "second write commits snapshot 2");

        // Read the two files' row_id_start directly to assert non-overlapping ranges.
        let mut conn = writer.connection();
        let tx = conn.transaction().unwrap();
        let a_start: i64 = tx
            .query_row(
                "SELECT row_id_start FROM ducklake_data_file WHERE path = 'a.parquet'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let b_start: i64 = tx
            .query_row(
                "SELECT row_id_start FROM ducklake_data_file WHERE path = 'b.parquet'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let (records, next, bytes): (i64, i64, i64) = tx
            .query_row(
                "SELECT record_count, next_row_id, file_size_bytes
                 FROM ducklake_table_stats WHERE table_id = ?",
                params![setup1.table_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        tx.commit().unwrap();

        assert_eq!(a_start, 0, "first file starts at 0");
        assert_eq!(b_start, 3, "second file starts after the first file's rows");
        assert_eq!(records, 10, "record_count = 3 + 7");
        assert_eq!(next, 10, "next_row_id advances by sum of record_counts");
        assert_eq!(bytes, 350, "file_size_bytes accumulates");
    }

    #[test]
    fn duckdb_delete_update_and_truncate_share_sqlite_semantics() {
        let temp = TempDir::new().unwrap();
        let writer = test_writer(&temp);
        let (first_setup, first_commit) = append(&writer, "source.parquet", 4);
        let source_id = file_id(&writer, "source.parquet");
        let first_delete = writer
            .set_delete_file(
                first_setup.table_id,
                "main",
                "t",
                first_commit.snapshot_id + 1,
                source_id,
                None,
                first_commit.snapshot_id,
                &DeleteFileInfo::new("delete-1.parquet", 10, 1),
            )
            .unwrap();
        let first_delete_id: i64 = writer
            .connection()
            .query_row(
                "SELECT delete_file_id FROM ducklake_delete_file
                 WHERE data_file_id = ? AND end_snapshot IS NULL",
                params![source_id],
                |row| row.get(0),
            )
            .unwrap();

        let columns = int_column();
        let update = writer
            .begin_write_transaction("main", "t", &columns, WriteMode::Append)
            .unwrap();
        let update_commit = writer
            .register_data_file_with_deletes(
                update.table_id,
                "main",
                "t",
                update.snapshot_id,
                &DataFileInfo::new("updated.parquet", 10, 1),
                &[DeleteFileEntry {
                    data_file_id: source_id,
                    expected_prev_delete_file: Some(first_delete_id),
                    delete: DeleteFileInfo::new("delete-2.parquet", 20, 2),
                }],
                WriteMode::Append,
                update.base_snapshot_id,
                &columns,
                &update.column_ids,
            )
            .unwrap();
        assert!(writer.supports_update());
        assert_eq!(update_commit.snapshot_id, first_delete.snapshot_id + 1);
        let (new_file_snapshot, old_delete_end, new_delete_snapshot): (i64, Option<i64>, i64) =
            writer
                .connection()
                .query_row(
                    "SELECT
                    (SELECT begin_snapshot FROM ducklake_data_file WHERE path = 'updated.parquet'),
                    (SELECT end_snapshot FROM ducklake_delete_file WHERE delete_file_id = ?),
                    (SELECT begin_snapshot FROM ducklake_delete_file
                     WHERE path = 'delete-2.parquet')",
                    params![first_delete_id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .unwrap();
        assert_eq!(new_file_snapshot, update_commit.snapshot_id);
        assert_eq!(old_delete_end, Some(update_commit.snapshot_id));
        assert_eq!(new_delete_snapshot, update_commit.snapshot_id);
        assert_eq!(
            changes_made(&writer, first_delete.snapshot_id),
            Some(format!("deleted_from_table:{}", first_setup.table_id))
        );
        assert_eq!(
            changes_made(&writer, update_commit.snapshot_id),
            Some(format!(
                "inserted_into_table:{0},deleted_from_table:{0}",
                first_setup.table_id
            ))
        );

        let removed = writer
            .commit_truncate(first_setup.table_id, "main", "t", update_commit.snapshot_id)
            .unwrap();
        assert_eq!(removed, 3);
        let state: (i64, i64, i64) = writer
            .connection()
            .query_row(
                "SELECT
                    (SELECT COUNT(*) FROM ducklake_data_file WHERE end_snapshot IS NULL),
                    (SELECT COUNT(*) FROM ducklake_delete_file WHERE end_snapshot IS NULL),
                    (SELECT record_count FROM ducklake_table_stats WHERE table_id = ?)",
                params![first_setup.table_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        // The truncate drops every file, whose rows leave the count.
        assert_eq!(state, (0, 0, 0));
    }

    #[test]
    fn duckdb_compaction_removes_sources_and_records_output() {
        let temp = TempDir::new().unwrap();
        let writer = test_writer(&temp);
        let (setup, first) = append(&writer, "a.parquet", 2);
        let (_, second) = append(&writer, "b.parquet", 3);
        let sources = [
            CompactionSourceFile {
                data_file_id: file_id(&writer, "a.parquet"),
                delete_file_id: None,
            },
            CompactionSourceFile {
                data_file_id: file_id(&writer, "b.parquet"),
                delete_file_id: None,
            },
        ];
        let output = CompactionOutputFile {
            file: DataFileInfo::new("merged.parquet", 45, 5),
            begin_snapshot: Some(first.snapshot_id),
            partial_max: Some(second.snapshot_id),
        };
        let commit = writer
            .commit_compaction(
                setup.table_id,
                second.snapshot_id,
                &sources,
                &[output],
                SourceRetirement::Remove,
            )
            .unwrap();
        let state: (i64, i64, Option<i64>, Option<i64>, i64, String) = writer
            .connection()
            .query_row(
                "SELECT
                    (SELECT COUNT(*) FROM ducklake_data_file),
                    (SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion),
                    (SELECT row_id_start FROM ducklake_data_file WHERE path = 'merged.parquet'),
                    (SELECT partial_max FROM ducklake_data_file WHERE path = 'merged.parquet'),
                    (SELECT record_count FROM ducklake_table_stats WHERE table_id = ?),
                    (SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = ?)",
                params![setup.table_id, commit.snapshot_id],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                    ))
                },
            )
            .unwrap();
        assert_eq!(
            state,
            (
                1,
                2,
                None,
                Some(second.snapshot_id),
                5,
                format!("merge_adjacent:{}", setup.table_id),
            )
        );
    }

    #[test]
    fn duckdb_restore_retires_only_the_append_delta() {
        let temp = TempDir::new().unwrap();
        let writer = test_writer(&temp);
        let (setup, base) = append(&writer, "base.parquet", 2);
        append(&writer, "appended.parquet", 3);
        let restore = writer
            .retire_appends_since(setup.table_id, base.snapshot_id)
            .unwrap()
            .unwrap();
        let state: (Option<i64>, Option<i64>, i64, i64) = writer
            .connection()
            .query_row(
                "SELECT
                    (SELECT end_snapshot FROM ducklake_data_file WHERE path = 'base.parquet'),
                    (SELECT end_snapshot FROM ducklake_data_file WHERE path = 'appended.parquet'),
                    (SELECT record_count FROM ducklake_table_stats WHERE table_id = ?),
                    (SELECT next_row_id FROM ducklake_table_stats WHERE table_id = ?)",
                params![setup.table_id, setup.table_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .unwrap();
        // The retired file's three rows leave the count; row ids are kept.
        assert_eq!(state, (None, Some(restore), 2, 5));
        assert_eq!(
            writer
                .retire_appends_since(setup.table_id, base.snapshot_id)
                .unwrap(),
            None
        );
    }

    #[test]
    fn duckdb_promotes_column_with_stable_identity() {
        let temp = TempDir::new().unwrap();
        let writer = test_writer(&temp);
        let (setup, _) = append(&writer, "a.parquet", 1);
        let old_column_id: i64 = writer
            .connection()
            .query_row(
                "SELECT column_id FROM ducklake_column WHERE end_snapshot IS NULL",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let snapshot = writer
            .promote_column_type(setup.table_id, "id", "int64")
            .unwrap();
        let versions: Vec<(i64, String, i64, Option<i64>)> = {
            let conn = writer.connection();
            let mut statement = conn
                .prepare(
                    "SELECT column_id, column_type, begin_snapshot, end_snapshot
                     FROM ducklake_column ORDER BY begin_snapshot",
                )
                .unwrap();
            statement
                .query_map([], |row| {
                    Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
                })
                .unwrap()
                .collect::<std::result::Result<Vec<_>, _>>()
                .unwrap()
        };
        assert_eq!(
            versions,
            vec![
                (old_column_id, "int32".to_string(), 1, Some(snapshot)),
                (old_column_id, "int64".to_string(), snapshot, None),
            ]
        );
        assert!(
            writer
                .promote_column_type(setup.table_id, "id", "int16")
                .is_err()
        );
    }

    #[test]
    fn duckdb_expiry_keeps_head_and_schedules_unreachable_files() {
        let temp = TempDir::new().unwrap();
        let writer = test_writer(&temp);
        let (setup, first) = append(&writer, "a.parquet", 2);
        writer
            .commit_truncate(setup.table_id, "main", "t", first.snapshot_id)
            .unwrap();
        let head: i64 = writer
            .connection()
            .query_row(
                "SELECT MAX(snapshot_id) FROM ducklake_snapshot",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let expired = writer
            .expire_snapshots(ExpireCriteria::Versions(vec![first.snapshot_id, head]))
            .unwrap();
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].snapshot_id, first.snapshot_id);
        let state: (i64, i64, i64) = writer
            .connection()
            .query_row(
                "SELECT
                    (SELECT COUNT(*) FROM ducklake_snapshot),
                    (SELECT COUNT(*) FROM ducklake_data_file),
                    (SELECT COUNT(*) FROM ducklake_files_scheduled_for_deletion)",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(state, (1, 0, 1));
    }

    /// `register_data_files_with_deletes` registers every appended file and
    /// every delete file in one snapshot, recording both kinds of change, and
    /// moves the table's row ids past every appended row.
    #[test]
    fn duckdb_register_data_files_with_deletes_commits_one_snapshot() {
        let temp = TempDir::new().unwrap();
        let writer = test_writer(&temp);
        let (setup, base) = append(&writer, "base.parquet", 4);
        let columns = int_column();
        let commit = writer
            .register_data_files_with_deletes(
                setup.table_id,
                "main",
                "t",
                0,
                &[
                    DataFileInfo::new("new_a.parquet", 20, 2),
                    DataFileInfo::new("new_b.parquet", 30, 3),
                ],
                &[DeleteFileEntry {
                    data_file_id: file_id(&writer, "base.parquet"),
                    expected_prev_delete_file: None,
                    delete: DeleteFileInfo::new("base_delete.parquet", 10, 2),
                }],
                WriteMode::Append,
                base.snapshot_id,
                &columns,
                &setup.column_ids,
            )
            .unwrap();
        assert_eq!(commit.snapshot_id, base.snapshot_id + 1);
        let (files, deletes, next_row_id): (i64, i64, i64) = writer
            .connection()
            .query_row(
                &format!(
                    "SELECT
                        (SELECT count(*) FROM ducklake_data_file
                         WHERE begin_snapshot = {0} AND path LIKE 'new_%'),
                        (SELECT count(*) FROM ducklake_delete_file
                         WHERE begin_snapshot = {0} AND path = 'base_delete.parquet'),
                        (SELECT next_row_id FROM ducklake_table_stats WHERE table_id = {1})",
                    commit.snapshot_id, setup.table_id
                ),
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!((files, deletes, next_row_id), (2, 1, 9));
        assert_eq!(
            changes_made(&writer, commit.snapshot_id),
            Some(format!(
                "inserted_into_table:{0},deleted_from_table:{0}",
                setup.table_id
            ))
        );
        let row_id_starts: Vec<i64> = writer
            .connection()
            .prepare(
                "SELECT row_id_start FROM ducklake_data_file WHERE path LIKE 'new_%' ORDER BY path",
            )
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<std::result::Result<_, _>>()
            .unwrap();
        assert_eq!(row_id_starts, vec![4, 6]);
    }

    /// Inlined DDL comes from the crate's own type mapping: catalog type text
    /// that does not parse as a DuckLake type is refused, never spliced.
    #[test]
    fn inlined_duckdb_type_is_built_from_the_type_mapping() {
        let decimal = DataType::Decimal128(18, 3);
        for hostile in [
            "decimal(18,3), pwned INTEGER",
            "decimal(18,3)); DROP TABLE ducklake_snapshot; --",
            "decimal(18,3) DEFAULT 1",
        ] {
            let error = inlined_duckdb_type(&decimal, hostile).unwrap_err();
            assert!(
                matches!(error, crate::DuckLakeError::UnsupportedType(_)),
                "{hostile}: {error}"
            );
        }
        assert_eq!(
            inlined_duckdb_type(&decimal, "decimal(18,3)").unwrap(),
            "DECIMAL(18, 3)"
        );
        assert_eq!(
            inlined_duckdb_type(&DataType::Int8, "int8").unwrap(),
            "TINYINT"
        );
        assert_eq!(
            inlined_duckdb_type(&DataType::FixedSizeBinary(16), "uuid").unwrap(),
            "UUID"
        );
        assert_eq!(
            inlined_duckdb_type(&DataType::Utf8, "json").unwrap(),
            "JSON"
        );
        assert_eq!(
            inlined_duckdb_value_sql(&DataType::UInt64, "uint64").unwrap(),
            "CAST(? AS UBIGINT)"
        );
    }

    #[test]
    fn duckdb_truncate_ends_inline_only_table() {
        let temp = TempDir::new().unwrap();
        let writer = test_writer(&temp);
        let (setup, commit) = append_inlined(&writer, &[1, 2]);
        let removed = writer
            .commit_truncate(setup.table_id, "main", "t", commit.snapshot_id)
            .unwrap();
        assert_eq!(removed, 2, "the two inline rows are the whole live table");
        let truncate_snapshot = commit.snapshot_id + 1;
        let physical = inlined_table(&writer, setup.table_id);
        let (head, live, ended, record_count): (i64, i64, i64, i64) = writer
            .connection()
            .query_row(
                &format!(
                    "SELECT
                        (SELECT MAX(snapshot_id) FROM ducklake_snapshot),
                        (SELECT COUNT(*) FROM {physical} WHERE _ducklake_end_snapshot IS NULL),
                        (SELECT COUNT(*) FROM {physical}
                         WHERE _ducklake_end_snapshot = {truncate_snapshot}),
                        (SELECT record_count FROM ducklake_table_stats WHERE table_id = {})",
                    setup.table_id
                ),
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .unwrap();
        assert_eq!(
            (head, live, ended, record_count),
            (truncate_snapshot, 0, 2, 2)
        );
        assert_eq!(
            changes_made(&writer, truncate_snapshot),
            Some(format!("inlined_delete:{}", setup.table_id))
        );
        // Nothing left to truncate: idempotent no-op with no new snapshot.
        assert_eq!(
            writer
                .commit_truncate(setup.table_id, "main", "t", truncate_snapshot)
                .unwrap(),
            0
        );
    }

    #[test]
    fn duckdb_truncate_retires_files_and_ends_inline_rows() {
        let temp = TempDir::new().unwrap();
        let writer = test_writer(&temp);
        let (setup, _) = append(&writer, "base.parquet", 3);
        let (_, inline_commit) = append_inlined(&writer, &[10, 11]);
        let removed = writer
            .commit_truncate(setup.table_id, "main", "t", inline_commit.snapshot_id)
            .unwrap();
        assert_eq!(removed, 5, "3 parquet rows + 2 inline rows");
        let truncate_snapshot = inline_commit.snapshot_id + 1;
        let physical = inlined_table(&writer, setup.table_id);
        let (file_end, live_inline, ended_inline, record_count): (Option<i64>, i64, i64, i64) =
            writer
                .connection()
                .query_row(
                    &format!(
                        "SELECT
                            (SELECT end_snapshot FROM ducklake_data_file
                             WHERE path = 'base.parquet'),
                            (SELECT COUNT(*) FROM {physical} WHERE _ducklake_end_snapshot IS NULL),
                            (SELECT COUNT(*) FROM {physical}
                             WHERE _ducklake_end_snapshot = {truncate_snapshot}),
                            (SELECT record_count FROM ducklake_table_stats WHERE table_id = {})",
                        setup.table_id
                    ),
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                )
                .unwrap();
        // The dropped file's three rows leave the count; the two ended
        // inlined rows stay in it.
        assert_eq!(
            (file_end, live_inline, ended_inline, record_count),
            (Some(truncate_snapshot), 0, 2, 2)
        );
        assert_eq!(
            changes_made(&writer, truncate_snapshot),
            Some(format!(
                "deleted_from_table:{0},inlined_delete:{0}",
                setup.table_id
            ))
        );
    }

    #[test]
    fn duckdb_commit_deletes_mixes_positional_and_inlined_in_one_snapshot() {
        let temp = TempDir::new().unwrap();
        let writer = test_writer(&temp);
        let (setup, _) = append(&writer, "base.parquet", 3);
        let (_, inline_commit) = append_inlined(&writer, &[10, 11]);
        let source_id = file_id(&writer, "base.parquet");
        let physical = inlined_table(&writer, setup.table_id);
        // Inline rows follow the parquet file's 3 rows: row_ids 3 and 4.
        let commit = writer
            .commit_deletes(
                setup.table_id,
                "main",
                "t",
                inline_commit.snapshot_id,
                &[DeleteFileEntry {
                    data_file_id: source_id,
                    expected_prev_delete_file: None,
                    delete: DeleteFileInfo::new("delete-1.parquet", 10, 1),
                }],
                &[InlinedRowRef {
                    table_name: physical.clone(),
                    row_id: 3,
                }],
            )
            .unwrap();
        assert_eq!(commit.snapshot_id, inline_commit.snapshot_id + 1);
        let (delete_begin, deleted_inline_end, other_inline_end, record_count): (
            i64,
            Option<i64>,
            Option<i64>,
            i64,
        ) = writer
            .connection()
            .query_row(
                &format!(
                    "SELECT
                        (SELECT begin_snapshot FROM ducklake_delete_file
                         WHERE path = 'delete-1.parquet'),
                        (SELECT _ducklake_end_snapshot FROM {physical} WHERE _ducklake_row_id = 3),
                        (SELECT _ducklake_end_snapshot FROM {physical} WHERE _ducklake_row_id = 4),
                        (SELECT record_count FROM ducklake_table_stats WHERE table_id = {})",
                    setup.table_id
                ),
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .unwrap();
        assert_eq!(delete_begin, commit.snapshot_id);
        assert_eq!(deleted_inline_end, Some(commit.snapshot_id));
        assert_eq!(other_inline_end, None);
        assert_eq!(record_count, 5, "deletes that drop no file leave the count");
        assert_eq!(
            changes_made(&writer, commit.snapshot_id),
            Some(format!(
                "deleted_from_table:{0},inlined_delete:{0}",
                setup.table_id
            ))
        );
    }

    #[test]
    fn duckdb_positional_delete_snapshot_records_changes_made() {
        let temp = TempDir::new().unwrap();
        let writer = test_writer(&temp);
        let (setup, base) = append(&writer, "a.parquet", 2);
        let commit = writer
            .commit_positional_deletes(
                setup.table_id,
                "main",
                "t",
                base.snapshot_id,
                &[DeleteFileEntry {
                    data_file_id: file_id(&writer, "a.parquet"),
                    expected_prev_delete_file: None,
                    delete: DeleteFileInfo::new("d.parquet", 10, 1),
                }],
            )
            .unwrap();
        assert_eq!(
            changes_made(&writer, commit.snapshot_id),
            Some(format!("deleted_from_table:{}", setup.table_id))
        );
    }

    #[test]
    fn duckdb_first_write_commits_after_abandoned_staging() {
        let temp = TempDir::new().unwrap();
        let writer = test_writer(&temp);
        let columns = int_column();
        // Stage the table but never write: only its id was reserved.
        let staged = writer
            .begin_write_transaction("main", "t", &columns, WriteMode::Append)
            .unwrap();
        // The next write's commit creates the columns rather than conflicting.
        let (setup, commit) = append(&writer, "a.parquet", 2);
        assert_ne!(setup.table_id, staged.table_id);
        assert_eq!(commit.snapshot_id, 1, "abandoned staging left no snapshot");
        let live_columns: i64 = writer
            .connection()
            .query_row(
                "SELECT COUNT(*) FROM ducklake_column
                 WHERE table_id = ? AND end_snapshot IS NULL",
                params![setup.table_id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(live_columns, 1);
    }
}
