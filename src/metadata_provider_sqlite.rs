//! SQLite metadata provider for DuckLake catalogs.

use crate::Result;
use crate::catalog_read_transaction::{CatalogConnection, ReadTransaction, catalog_connection};
use crate::catalog_version::{CatalogState, SINGLE_CATALOG, classify, require_readable};
use crate::inlined_filter::{
    InlinedDataScan, InlinedFilter, InlinedScanRead, InlinedSqlBind, InlinedSqlDialect,
    render_inlined_filter,
};
use crate::metadata_provider::{
    ColumnTag, ColumnWithTable, ConsistentRead, DataFileChange, DeleteFileChange,
    DuckLakeFileColumnStatistics, DuckLakeFileData, DuckLakeFileMetadata, DuckLakeInlinedData,
    DuckLakeInlinedDelete, DuckLakeInlinedFileDeleteForFlush, DuckLakeInlinedFlushData,
    DuckLakeInlinedRows, DuckLakeNameMapping, DuckLakeNameMappingEntry, DuckLakeStatistics,
    DuckLakeTableColumn, DuckLakeTableColumnStatistics, DuckLakeTableField, DuckLakeTableFile,
    DuckLakeTableStatistics, DuckLakeTag, FileWithTable, InlinedColumnMapping,
    InlinedCursorRequest, InlinedFileDeleteChange, InlinedFileDeleteRow, InlinedPageBound,
    InlinedPageTable, InlinedReadShape, InlinedRowSelection, InlinedRowsAfter, InlinedRowsCursor,
    InlinedTableLayout, InlinedVersionColumn, MetadataProvider, MetadataSetting, ObjectTag,
    OpenInlinedRowsCursor, SQL_GET_FILE_PARTITION_VALUES, SQL_GET_NAME_MAPPING,
    SQL_GET_PARTITION_SPEC, SQL_GET_SORT_SPEC, SQL_GET_TABLE_COLUMNS, SchemaMetadata,
    SchemaVersionLedger, SnapshotChangeMetadata, SnapshotMetadata, TableMetadata, TableWithSchema,
    TagTarget, ViewMetadata, ViewWithSchema, block_on, inlined_delete_table_name,
    inlined_file_delete_change, inlined_file_deletes_between_sql,
    inlined_file_deletes_for_flush_sql, inlined_missing_scalar, inlined_page_tables,
    inlined_version_columns_sql, inlined_version_snapshot_sql, is_inlined_data_table,
    reconstruct_columns, reconstruct_columns_with_table, resolve_metadata_settings, sql_id_list,
};
use crate::metadata_provider::{MacroMetadata, MacroRow, assemble_macros};
use crate::metadata_provider::{SQL_FILE_SCHEMA_VERSION, SQL_NEXT_FILE_ID};
use crate::partition::PartitionSpec;
use crate::sort::SortSpec;
use crate::stats_encode::{is_canonical_date, is_canonical_timestamp, is_canonical_timestamptz};
use crate::stats_filter::{StatKind, StatsFilter, StatsLiteral, StatsSqlDialect, known_count_sql};
use arrow::array::{
    ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, Float32Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, LargeBinaryArray, RecordBatch, StringViewArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, SchemaRef};
use datafusion::scalar::ScalarValue;
use sqlx::AssertSqlSafe;
use sqlx::Row;
use sqlx::sqlite::{Sqlite, SqliteConnection, SqlitePool, SqlitePoolOptions, SqliteRow};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

/// Quote a SQL identifier for SQLite (double-quote, doubling embedded quotes),
/// so catalog-supplied inlined-table / column names can't break the query.
fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn decode_view(row: &SqliteRow) -> Result<ViewMetadata> {
    Ok(ViewMetadata {
        view_id: row.try_get(0)?,
        schema_id: row.try_get(1)?,
        begin_snapshot: row.try_get(2)?,
        view_name: row.try_get(3)?,
        dialect: row.try_get(4)?,
        sql: row.try_get(5)?,
        column_aliases: row.try_get(6)?,
    })
}

fn decode_table_file(row: &SqliteRow, snapshot_id: i64) -> Result<DuckLakeTableFile> {
    let data_file = DuckLakeFileData {
        path: row.try_get(1)?,
        path_is_relative: row.try_get(2)?,
        file_size_bytes: row.try_get(3)?,
        footer_size: row.try_get(4)?,
        encryption_key: row.try_get(5)?,
        mapping_id: row.try_get(19).unwrap_or(None),
    };
    let (delete_file, delete_count) = if row.try_get::<Option<i64>, _>(8)?.is_some() {
        (
            Some(DuckLakeFileData {
                path: row.try_get(9)?,
                path_is_relative: row.try_get(10)?,
                file_size_bytes: row.try_get(11)?,
                footer_size: row.try_get(12)?,
                encryption_key: row.try_get(13)?,
                mapping_id: None,
            }),
            row.try_get(14)?,
        )
    } else {
        (None, None)
    };
    Ok(DuckLakeTableFile {
        data_file_id: row.try_get(0)?,
        file: data_file,
        delete_file_id: row.try_get(8)?,
        delete_file,
        row_id_start: row.try_get(6)?,
        snapshot_id: Some(snapshot_id),
        begin_snapshot: row.try_get(15)?,
        schema_version: row.try_get(17)?,
        partial_max: row.try_get(16)?,
        max_row_count: row.try_get(7)?,
        delete_count,
        // Column 18 is present on the select-path query (which projects
        // `data.partition_id`) and absent on callers that share this decoder
        // without it; `try_get` failing there degrades to `None`, matching the
        // pre-partition behaviour. Per-key values are filled in by the caller.
        partition_id: row.try_get(18).unwrap_or(None),
        partition_values: Vec::new(),
    })
}

/// A `ducklake_schema` row, with the parent a DuckLake 1.1 catalog records
/// for a nested schema.
fn schema_row(row: &sqlx::sqlite::SqliteRow) -> Result<crate::metadata_provider::SchemaRow> {
    let parent_schema_id = match row.try_get::<Option<i64>, _>("parent_schema_id") {
        Ok(parent) => parent,
        Err(sqlx::Error::ColumnNotFound(_)) => None,
        Err(error) => return Err(error.into()),
    };
    Ok(crate::metadata_provider::SchemaRow {
        schema: SchemaMetadata {
            schema_id: row.try_get("schema_id")?,
            schema_name: row.try_get("schema_name")?,
            path: row.try_get("path")?,
            path_is_relative: row.try_get("path_is_relative")?,
        },
        parent_schema_id,
    })
}

/// The system column names DuckLake gives a new inlined data table in this
/// catalog, from its `version` entry in `ducklake_metadata`.
pub(crate) async fn catalog_inlined_system_columns<'e, E>(
    executor: E,
) -> Result<crate::metadata_provider::InlinedSystemColumns>
where
    E: sqlx::Executor<'e, Database = sqlx::Sqlite>,
{
    let version: Option<String> = sqlx::query_scalar(
        "SELECT value FROM ducklake_metadata WHERE key = 'version' AND scope IS NULL",
    )
    .fetch_optional(executor)
    .await?;
    Ok(crate::metadata_provider::InlinedSystemColumns::for_catalog_version(version.as_deref()))
}

/// Read the physical columns of the inlined data table `table`.
pub(crate) async fn inlined_table_layout<'e, E>(
    executor: E,
    table: &str,
) -> Result<InlinedTableLayout>
where
    E: sqlx::Executor<'e, Database = sqlx::Sqlite>,
{
    let columns = sqlx::query_as::<_, (String, String)>(
        "SELECT name, type FROM pragma_table_info(?) ORDER BY cid",
    )
    .bind(table)
    .fetch_all(executor)
    .await?;
    InlinedTableLayout::from_columns(table, columns)
}

/// Build one Arrow [`RecordBatch`] (in `schema`, the table's physical schema)
/// from inlined rows fetched out of a `ducklake_inlined_data_*` table. `present`
/// is the set of the physical table's data-column names; a table column absent
/// from it (added after this inlined table's schema version) is null-filled.
/// Errors on a column type not yet supported for inlined reads (loud, never
/// silent) — inlined values for those types must be flushed to Parquet first.
fn build_inlined_batch(
    schema: &SchemaRef,
    columns: &[DuckLakeTableColumn],
    present: &HashSet<String>,
    _physical_types: &HashMap<String, String>,
    rows: &[sqlx::sqlite::SqliteRow],
) -> Result<RecordBatch> {
    let n = rows.len();
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(columns.len());
    for (i, col) in columns.iter().enumerate() {
        let dt = schema.field(i).data_type();
        let name = col.column_name.as_str();
        if !present.contains(name) {
            arrays.push(inlined_missing_scalar(col, dt)?.to_array_of_size(n)?);
            continue;
        }
        // SQLite stores INTEGER as i64 and REAL as f64; read at that width and
        // narrow/convert to the catalog's declared Arrow type.
        macro_rules! ints {
            ($arr:ty, $t:ty) => {{
                let mut b = Vec::with_capacity(n);
                for r in rows {
                    b.push(r.try_get::<Option<i64>, _>(name)?.map(|v| v as $t));
                }
                Arc::new(<$arr>::from(b)) as ArrayRef
            }};
        }
        let array: ArrayRef = match dt {
            DataType::Int8 => ints!(Int8Array, i8),
            DataType::Int16 => ints!(Int16Array, i16),
            DataType::Int32 => ints!(Int32Array, i32),
            DataType::Int64 => ints!(Int64Array, i64),
            DataType::UInt8 => ints!(UInt8Array, u8),
            DataType::UInt16 => ints!(UInt16Array, u16),
            DataType::UInt32 => ints!(UInt32Array, u32),
            DataType::UInt64 => {
                let mut values = Vec::with_capacity(n);
                for row in rows {
                    let value = row.try_get::<Option<String>, _>(name)?;
                    values.push(
                        value
                            .map(|value| value.parse::<u64>())
                            .transpose()
                            .map_err(|e| {
                                crate::DuckLakeError::InvalidConfig(format!(
                                    "invalid inlined UInt64 value for column '{name}': {e}"
                                ))
                            })?,
                    );
                }
                Arc::new(UInt64Array::from(values)) as ArrayRef
            },
            DataType::Date32
            | DataType::Time64(arrow::datatypes::TimeUnit::Microsecond)
            | DataType::Timestamp(_, _) => build_inlined_temporal_array(rows, name, dt)?,
            DataType::Float32 => {
                let mut b = Vec::with_capacity(n);
                for r in rows {
                    b.push(inlined_float(r, name)?.map(|v| v as f32));
                }
                Arc::new(Float32Array::from(b)) as ArrayRef
            },
            DataType::Float64 => {
                let mut b = Vec::with_capacity(n);
                for r in rows {
                    b.push(inlined_float(r, name)?);
                }
                Arc::new(Float64Array::from(b)) as ArrayRef
            },
            DataType::Utf8 => {
                let mut b: Vec<Option<String>> = Vec::with_capacity(n);
                for r in rows {
                    b.push(r.try_get::<Option<String>, _>(name)?);
                }
                Arc::new(arrow::array::StringArray::from(b)) as ArrayRef
            },
            DataType::Utf8View => {
                let mut values: Vec<Option<String>> = Vec::with_capacity(n);
                for row in rows {
                    values.push(row.try_get::<Option<String>, _>(name)?);
                }
                Arc::new(values.into_iter().collect::<StringViewArray>()) as ArrayRef
            },
            DataType::Boolean => {
                let mut b = Vec::with_capacity(n);
                for r in rows {
                    b.push(r.try_get::<Option<i64>, _>(name)?.map(|v| v != 0));
                }
                Arc::new(BooleanArray::from(b)) as ArrayRef
            },
            DataType::Binary => {
                let mut b: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);
                for r in rows {
                    b.push(r.try_get::<Option<Vec<u8>>, _>(name)?);
                }
                Arc::new(BinaryArray::from(
                    b.iter().map(|o| o.as_deref()).collect::<Vec<_>>(),
                )) as ArrayRef
            },
            DataType::LargeBinary => {
                let mut values: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);
                for row in rows {
                    values.push(row.try_get::<Option<Vec<u8>>, _>(name)?);
                }
                Arc::new(LargeBinaryArray::from(
                    values
                        .iter()
                        .map(|value| value.as_deref())
                        .collect::<Vec<_>>(),
                )) as ArrayRef
            },
            DataType::BinaryView => {
                let mut values: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);
                for row in rows {
                    values.push(row.try_get::<Option<Vec<u8>>, _>(name)?);
                }
                Arc::new(values.into_iter().collect::<BinaryViewArray>()) as ArrayRef
            },
            DataType::FixedSizeBinary(size) if *size != 16 => {
                let values = rows
                    .iter()
                    .map(|row| -> Result<datafusion::common::ScalarValue> {
                        Ok(match row.try_get::<Option<Vec<u8>>, _>(name)? {
                            Some(value) if value.len() == *size as usize => {
                                datafusion::common::ScalarValue::FixedSizeBinary(*size, Some(value))
                            },
                            Some(value) => {
                                return Err(crate::DuckLakeError::InvalidConfig(format!(
                                    "inlined data column '{name}' expected {size} bytes, was {}",
                                    value.len(),
                                )));
                            },
                            None => datafusion::common::ScalarValue::FixedSizeBinary(*size, None),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                datafusion::common::ScalarValue::iter_to_array(values)?
            },
            other => {
                let values = rows
                    .iter()
                    .map(|row| -> Result<datafusion::common::ScalarValue> {
                        let value = row.try_get::<Option<String>, _>(name)?;
                        match value {
                            Some(value) => crate::types::parse_ducklake_scalar(&value, other)
                                .ok_or_else(|| {
                                    crate::DuckLakeError::Unsupported(format!(
                                        "inlined data column '{name}' type {other:?} cannot decode \
                                 '{value}'; {}",
                                        crate::metadata_provider::INLINED_DATA_REMEDIATION,
                                    ))
                                }),
                            None => Ok(datafusion::common::ScalarValue::try_from(other)?),
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                datafusion::common::ScalarValue::iter_to_array(values)?
            },
        };
        arrays.push(array);
    }
    Ok(RecordBatch::try_new(schema.clone(), arrays)?)
}

/// An inlined float: DuckDB's text of the value (`0.5`, `inf`, `-inf`, `nan`,
/// `-0.0`) in a `VARCHAR` column, as official DuckLake's SQLite catalogs and
/// this crate store it, or a `REAL` in the `DOUBLE` columns earlier releases
/// of this crate created.
fn inlined_float(row: &sqlx::sqlite::SqliteRow, name: &str) -> Result<Option<f64>> {
    if let Ok(value) = row.try_get::<Option<f64>, _>(name) {
        return Ok(value);
    }
    let Some(text) = row.try_get::<Option<String>, _>(name)? else {
        return Ok(None);
    };
    let value = match text.trim().to_ascii_lowercase().as_str() {
        "inf" | "infinity" | "+inf" | "+infinity" => f64::INFINITY,
        "-inf" | "-infinity" => f64::NEG_INFINITY,
        "nan" | "+nan" => f64::NAN,
        "-nan" => -f64::NAN,
        other => other.parse::<f64>().map_err(|e| {
            crate::DuckLakeError::InvalidConfig(format!(
                "invalid inlined float value '{text}' for column '{name}': {e}"
            ))
        })?,
    };
    Ok(Some(value))
}

fn build_inlined_temporal_array(
    rows: &[SqliteRow],
    column_name: &str,
    data_type: &DataType,
) -> Result<ArrayRef> {
    let values = rows
        .iter()
        .map(|row| {
            let value = match row.try_get::<Option<String>, _>(column_name) {
                Ok(None) => return Ok(ScalarValue::try_from(data_type)?),
                Ok(Some(text)) => {
                    if let Some(value) = crate::types::parse_ducklake_scalar(&text, data_type) {
                        return Ok(value);
                    }
                    text.parse::<i64>().map_err(|_| {
                        crate::DuckLakeError::Unsupported(format!(
                            "inlined column '{column_name}' cannot decode {data_type}"
                        ))
                    })?
                },
                Err(_) => match row.try_get::<Option<i64>, _>(column_name)? {
                    Some(value) => value,
                    None => return Ok(ScalarValue::try_from(data_type)?),
                },
            };
            match data_type {
                DataType::Date32 => Ok(ScalarValue::Date32(Some(
                    i32::try_from(value)
                        .map_err(|e| crate::DuckLakeError::InvalidConfig(e.to_string()))?,
                ))),
                DataType::Time64(arrow::datatypes::TimeUnit::Microsecond) => {
                    Ok(ScalarValue::Time64Microsecond(Some(value)))
                },
                DataType::Timestamp(unit, timezone) => Ok(match unit {
                    arrow::datatypes::TimeUnit::Second => {
                        ScalarValue::TimestampSecond(Some(value), timezone.clone())
                    },
                    arrow::datatypes::TimeUnit::Millisecond => {
                        ScalarValue::TimestampMillisecond(Some(value), timezone.clone())
                    },
                    arrow::datatypes::TimeUnit::Microsecond => {
                        ScalarValue::TimestampMicrosecond(Some(value), timezone.clone())
                    },
                    arrow::datatypes::TimeUnit::Nanosecond => {
                        ScalarValue::TimestampNanosecond(Some(value), timezone.clone())
                    },
                }),
                _ => unreachable!("only temporal columns use this decoder"),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(ScalarValue::iter_to_array(values)?)
}

/// Read `selection` of the inlined-data table `table` of `table_id` under
/// `columns`, each resolved by column id against the schema version the table
/// was written with. `None` when no row matches.
#[allow(clippy::too_many_arguments)]
async fn read_sqlite_inlined_table(
    connection: &mut SqliteConnection,
    table_id: i64,
    table: &str,
    ledger: SchemaVersionLedger,
    columns: &[DuckLakeTableColumn],
    selection: InlinedRowSelection,
    filter: Option<&InlinedFilter>,
    shape: InlinedReadShape,
    page: Option<InlinedPageBound>,
) -> Result<Option<DuckLakeInlinedRows>> {
    let read = prepare_sqlite_inlined_read(
        &mut *connection,
        table_id,
        table,
        ledger,
        columns,
        selection,
        filter,
        shape,
        page,
    )
    .await?;
    let rows =
        bind_sqlite_inlined_values(sqlx::query(AssertSqlSafe(read.sql.as_str())), &read.binds)?
            .fetch_all(&mut *connection)
            .await?;
    read.decoder.decode(&rows)
}

/// A read of one inlined-data table, prepared on a connection: the `SELECT`,
/// the values it binds in placeholder order, and how its rows decode.
struct SqliteInlinedRead {
    sql: String,
    binds: Vec<InlinedSqlBind>,
    decoder: SqliteInlinedDecoder,
}

/// How the rows of a [`SqliteInlinedRead`] decode: the system columns by
/// position, then each physical column by its catalog name.
struct SqliteInlinedDecoder {
    table: String,
    columns: Vec<DuckLakeTableColumn>,
    schema: SchemaRef,
    decode_schema: SchemaRef,
    decode_columns: Vec<DuckLakeTableColumn>,
    physical_types: HashMap<String, String>,
    mapping: InlinedColumnMapping,
    // The names of the `SELECT`'s result columns, in order.
    result_names: Vec<String>,
}

/// `query` with `binds` bound in order.
fn bind_sqlite_inlined_values<'q>(
    mut query: sqlx::query::Query<'q, Sqlite, sqlx::sqlite::SqliteArguments>,
    binds: &[InlinedSqlBind],
) -> Result<sqlx::query::Query<'q, Sqlite, sqlx::sqlite::SqliteArguments>> {
    for bind in binds {
        query = match bind.clone() {
            InlinedSqlBind::Bool(value) => query.bind(value),
            InlinedSqlBind::I64(value) => query.bind(value),
            InlinedSqlBind::U64(value) => query.bind(i64::try_from(value).map_err(|_| {
                crate::DuckLakeError::Unsupported(format!(
                    "SQLite inlined filter cannot represent unsigned value {value}"
                ))
            })?),
            InlinedSqlBind::F64(value) => query.bind(value),
            InlinedSqlBind::Text(value) => query.bind(value),
            InlinedSqlBind::Bytes(value) => query.bind(value),
        };
    }
    Ok(query)
}

/// Prepare the read of `selection` of the inlined-data table `table` (see
/// [`read_sqlite_inlined_table`]), reading the table's layout and schema
/// version on `connection`.
#[allow(clippy::too_many_arguments)]
async fn prepare_sqlite_inlined_read(
    connection: &mut SqliteConnection,
    table_id: i64,
    table: &str,
    ledger: SchemaVersionLedger,
    columns: &[DuckLakeTableColumn],
    selection: InlinedRowSelection,
    filter: Option<&InlinedFilter>,
    shape: InlinedReadShape,
    page: Option<InlinedPageBound>,
) -> Result<SqliteInlinedRead> {
    let schema: SchemaRef = Arc::new(crate::types::build_arrow_schema(columns)?);
    let InlinedTableLayout {
        system,
        present,
        physical_types,
    } = inlined_table_layout(&mut *connection, table).await?;
    let version_columns: Vec<InlinedVersionColumn> = sqlx::query_as(AssertSqlSafe(
        inlined_version_columns_sql(table, ledger, "?"),
    ))
    .bind(table_id)
    .fetch_all(&mut *connection)
    .await?;
    let mapping = InlinedColumnMapping::resolve(columns, &version_columns, &present)?;
    let decode_columns = mapping.decode_columns(columns);
    let decode_schema: SchemaRef = Arc::new(crate::types::build_arrow_schema(&decode_columns)?);

    // Each physical column is selected under its catalog name, which is what
    // `build_inlined_batch` reads it by.
    let mut select_list = selection
        .system_select(&system)
        .iter()
        .map(|column| (*column).to_string())
        .collect::<Vec<_>>();
    let result_names: Vec<String> = select_list
        .iter()
        .cloned()
        .chain(
            columns
                .iter()
                .enumerate()
                .filter(|(index, _)| mapping.physical(*index).is_some())
                .map(|(_, column)| column.column_name.clone()),
        )
        .collect();
    select_list.extend(columns.iter().enumerate().filter_map(|(index, column)| {
        mapping.physical(index).map(|physical| {
            format!(
                "{} AS {}",
                quote_ident(physical),
                quote_ident(&column.column_name)
            )
        })
    }));
    let rendered = filter.and_then(|filter| {
        let (filter, filter_schema) = mapping.physical_filter(columns, &schema, filter)?;
        render_inlined_filter(
            &filter,
            InlinedSqlDialect::Sqlite,
            &filter_schema,
            &physical_types,
            2,
        )
    });
    let (first, second) = selection.bounds();
    let mut binds = vec![InlinedSqlBind::I64(first), InlinedSqlBind::I64(second)];
    let pushed = match rendered {
        Some(rendered) => {
            binds.extend(rendered.binds);
            format!(" AND ({})", rendered.sql)
        },
        None => String::new(),
    };
    let (keyset, order_by, limit) = match page {
        Some(page) => {
            if let Some((snapshot, row_id)) = page.after {
                binds.extend([InlinedSqlBind::I64(snapshot), InlinedSqlBind::I64(row_id)]);
            }
            let limit = match page.limit_value() {
                Some(limit) => {
                    binds.push(InlinedSqlBind::I64(limit));
                    " LIMIT ?"
                },
                None => "",
            };
            (
                page.predicate(&system, selection, "?", "?"),
                page.order_by(&system, selection),
                limit,
            )
        },
        None => (String::new(), shape.order_by(&system, selection), ""),
    };
    let sql = format!(
        "SELECT {} FROM {} WHERE {}{pushed}{keyset} ORDER BY {order_by}{limit}",
        select_list.join(", "),
        quote_ident(table),
        selection.predicate(&system, "?", "?"),
    );
    Ok(SqliteInlinedRead {
        sql,
        binds,
        decoder: SqliteInlinedDecoder {
            table: table.to_string(),
            columns: columns.to_vec(),
            schema,
            decode_schema,
            decode_columns,
            physical_types,
            mapping,
            result_names,
        },
    })
}

impl SqliteInlinedDecoder {
    /// The row versions `rows` hold; `None` when there are none.
    fn decode(&self, rows: &[sqlx::sqlite::SqliteRow]) -> Result<Option<DuckLakeInlinedRows>> {
        if rows.is_empty() {
            return Ok(None);
        }
        let row_ids = rows
            .iter()
            .map(|row| row.try_get(0))
            .collect::<std::result::Result<Vec<i64>, _>>()?;
        let snapshots = rows
            .iter()
            .map(|row| row.try_get(1))
            .collect::<std::result::Result<Vec<i64>, _>>()?;
        let end_snapshots = rows
            .iter()
            .map(|row| row.try_get(2))
            .collect::<std::result::Result<Vec<Option<i64>>, _>>()?;
        let batch = self.mapping.adapt(
            build_inlined_batch(
                &self.decode_schema,
                &self.decode_columns,
                &self.mapping.present(&self.columns),
                &self.physical_types,
                rows,
            )?,
            Arc::clone(&self.schema),
            &self.columns,
        )?;
        Ok(Some(DuckLakeInlinedRows {
            table_name: self.table.clone(),
            row_ids,
            snapshots,
            end_snapshots,
            batch,
            next_file_id: None,
        }))
    }
}

/// Names each temporary table a [`SqliteInlinedRowsCursor`] creates, unique
/// on any connection.
static NEXT_INLINED_CURSOR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A change feed's inlined row versions after a position, streamed inside a
/// pinned read (see `MetadataProvider::pin_consistent_read`): for each
/// physical inlined-data table, in name order, the table's whole remaining
/// selection is written once, in order, into a temporary table keyed by its
/// position (`INSERT INTO temp... SELECT ... ORDER BY`), and read back a page
/// at a time by that key. Each table's query therefore runs once however many
/// pages it spans, where a keyset query per page would scan and sort the
/// unindexed table once a page.
///
/// SQLite has no server-side cursor, and a statement stepped across pages
/// would keep the pinned connection busy between them, so the other nodes of
/// the plan reading through the same read would wait on it, and could wait
/// forever on a node that waits on them. The temporary table lives in SQLite's
/// temporary storage, not in the plan: a file behind the page cache, unless
/// the library or the connection keeps temporary storage in memory
/// (`SQLITE_TEMP_STORE`, `PRAGMA temp_store`), where it holds the whole
/// remaining selection. It is dropped once read, and rolled back with the
/// read otherwise.
pub(crate) struct SqliteInlinedRowsCursor {
    // A provider bound to the pinned read: every statement runs inside it.
    provider: SqliteMetadataProvider,
    request: InlinedCursorRequest,
    // The tables left to read, listed when the first page is read.
    tables: Option<std::collections::VecDeque<InlinedPageTable<i64>>>,
    open: Option<OpenInlinedCursor>,
    done: bool,
}

/// The temporary table of the inlined table a [`SqliteInlinedRowsCursor`]
/// is reading.
struct OpenInlinedCursor {
    name: String,
    next_file_id: i64,
    decoder: SqliteInlinedDecoder,
    // The `SELECT` of a page, binding the last position read and the limit.
    page_sql: String,
    // The rows read so far: the position of the last.
    read: i64,
}

impl SqliteInlinedRowsCursor {
    async fn read_page(&mut self) -> Result<Vec<DuckLakeInlinedRows>> {
        let mut out = Vec::new();
        if self.done {
            return Ok(out);
        }
        let request = &self.request;
        if self.tables.is_none() {
            let tables = self
                .provider
                .registered_inlined_tables_and_next_file_id(request.table_id)
                .await?;
            self.tables = Some(inlined_page_tables(tables, Some(&request.after)).into());
        }
        let ledger = self.provider.schema_version_ledger().await?;
        let mut connection = self.provider.connection().await?;
        if !connection.in_read() {
            return Err(crate::DuckLakeError::Internal(
                "the catalog read this change feed's inlined rows are read through has ended"
                    .to_string(),
            ));
        }
        let mut remaining = request.page_rows;
        while remaining > 0 {
            if self.open.is_none() {
                let Some((table, next_file_id, after)) =
                    self.tables.as_mut().and_then(|tables| tables.pop_front())
                else {
                    self.done = true;
                    break;
                };
                let read = prepare_sqlite_inlined_read(
                    &mut connection,
                    request.table_id,
                    &table,
                    ledger,
                    &request.columns,
                    request.selection,
                    request.filter.as_ref(),
                    InlinedReadShape::Changes,
                    Some(InlinedPageBound {
                        after,
                        limit: None,
                    }),
                )
                .await?;
                let name = format!(
                    "ducklake_inlined_feed_{}",
                    NEXT_INLINED_CURSOR.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                );
                // Columns without a declared type keep each value exactly as
                // the `SELECT` returned it; a page reads them back under the
                // `SELECT`'s own result names.
                let names = &read.decoder.result_names;
                let slots: Vec<String> = (0..names.len()).map(|slot| format!("c{slot}")).collect();
                sqlx::query(AssertSqlSafe(format!(
                    "CREATE TEMP TABLE {name} (position INTEGER PRIMARY KEY, {})",
                    slots.join(", ")
                )))
                .persistent(false)
                .execute(&mut *connection)
                .await?;
                let insert = format!(
                    "INSERT INTO temp.{name} ({}) {}",
                    slots.join(", "),
                    read.sql
                );
                bind_sqlite_inlined_values(
                    sqlx::query(AssertSqlSafe(insert.as_str())).persistent(false),
                    &read.binds,
                )?
                .execute(&mut *connection)
                .await?;
                let selected = slots
                    .iter()
                    .zip(names)
                    .map(|(slot, name)| format!("{slot} AS {}", quote_ident(name)))
                    .collect::<Vec<_>>();
                let page_sql = format!(
                    "SELECT {} FROM temp.{name} WHERE position > ? ORDER BY position LIMIT ?",
                    selected.join(", ")
                );
                self.open = Some(OpenInlinedCursor {
                    name,
                    next_file_id,
                    decoder: read.decoder,
                    page_sql,
                    read: 0,
                });
            }
            let Some(open) = &mut self.open else {
                break;
            };
            // A fresh table numbers its rows 1, 2, ... in insertion order.
            let rows = sqlx::query(AssertSqlSafe(open.page_sql.as_str()))
                .persistent(false)
                .bind(open.read)
                .bind(i64::try_from(remaining).unwrap_or(i64::MAX))
                .fetch_all(&mut *connection)
                .await?;
            let fetched = rows.len();
            open.read += i64::try_from(fetched).unwrap_or(i64::MAX);
            if let Some(mut page) = open.decoder.decode(&rows)? {
                page.next_file_id = Some(open.next_file_id);
                out.push(page);
            }
            if fetched < remaining {
                // The table is read to its end.
                sqlx::query(AssertSqlSafe(format!("DROP TABLE temp.{}", open.name)))
                    .persistent(false)
                    .execute(&mut *connection)
                    .await?;
                self.open = None;
            }
            remaining -= fetched;
        }
        Ok(out)
    }
}

impl InlinedRowsCursor for SqliteInlinedRowsCursor {
    fn next_page(&mut self) -> Result<Vec<DuckLakeInlinedRows>> {
        block_on(self.read_page())
    }
}

fn is_missing_statistics_table(error: &sqlx::Error) -> bool {
    let message = error.to_string().to_ascii_lowercase();
    message.contains("no such table") || message.contains("does not exist")
}

/// SQLite spelling of the statistics comparisons in [`crate::stats_filter`].
///
/// SQLite has no `TRY_CAST`, and its `CAST` never fails: `CAST('abc' AS REAL)`
/// is `0.0` and `CAST('abc' AS INTEGER)` is `0`. An unconditional cast would
/// therefore read a malformed bound as zero and could prune a file that matches,
/// so every cast below is guarded by a test that the text really is the number
/// it is about to be read as, and yields SQL `NULL` when it is not.
/// [`StatsSqlDialect::keep_when_unknown`] turns that `NULL` back into "keep the
/// file", so a bound this dialect will not read prunes nothing.
/// Whether `version`, spelled as `sqlite_version()` returns it, is 3.35 or
/// later — the release that added the `MATERIALIZED` CTE modifier.
///
/// Compared component-wise, never as text: `'3.9.0'` sorts above `'3.35.0'`
/// byte-wise, which would claim the modifier on a library that predates it. A
/// version that will not parse answers `false`, which costs pruning speed and
/// never correctness.
fn sqlite_has_materialized_cte(version: &str) -> bool {
    let mut components = version.split('.').map(str::parse::<u32>);
    match (components.next(), components.next()) {
        (Some(Ok(major)), Some(Ok(minor))) => (major, minor) >= (3, 35),
        _ => false,
    }
}

struct SqliteStatsDialect {
    /// The library accepts `WITH ... AS MATERIALIZED` (SQLite 3.35+).
    materialized_cte: bool,
}

impl StatsSqlDialect for SqliteStatsDialect {
    /// `AS MATERIALIZED` arrived in SQLite 3.35, and it is what stops the
    /// round-trip guard below being re-run once per comparison per file: a CTE
    /// referenced once is otherwise flattened into the join.
    ///
    /// The version is probed rather than assumed. `sqlx` bundles a library far
    /// past 3.35, but its `sqlite-unbundled` feature links the host's instead,
    /// and a host older than 3.35 would reject the whole narrowed listing —
    /// costing every catalog-side pruning, not just the modifier.
    fn cte_materialization(&self) -> &'static str {
        if self.materialized_cte {
            "MATERIALIZED "
        } else {
            ""
        }
    }

    /// A type not listed here is declined, which drops the comparison and
    /// prunes nothing. `DECIMAL` is the notable one: SQLite's only numeric with
    /// a fractional part is `REAL`, and a `DECIMAL(38, s)` constant can carry
    /// more significant digits than a double, so two decimals this engine
    /// orders can round to one value and compare equal.
    ///
    /// Temporal types are accepted only when *both* sides are canonically
    /// encoded, which is why the constant is inspected here. SQLite has no
    /// temporal type, so the comparison stays in the text domain, where order
    /// matches chronology only for the fixed-width four-digit-year encoding: a
    /// year past 9999 has a fifth digit, one before the common era is marked
    /// ` (BC)`, and other writers' `+12345` and `-0044` sort below every digit,
    /// so any of those on either side would invert the comparison. The stat is
    /// checked in SQL and the constant right here.
    fn try_cast(&self, expr: &str, literal: &StatsLiteral, data_type: &DataType) -> Option<String> {
        match data_type {
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64 => {
                // Round-tripping back to TEXT proves the cast consumed the
                // whole string and lost nothing: `'abc'` and `''` return as
                // `'0'`, `'1.5'` as `'1'`, and a value past `i64::MAX`
                // saturates, so all of them fail the comparison. Integer to
                // text is exact in SQLite, so a value that does round-trip is
                // compared exactly, including the full 64-bit range.
                Some(format!(
                    "CASE WHEN {expr} = CAST(CAST({expr} AS INTEGER) AS TEXT) \
                     THEN CAST({expr} AS INTEGER) END"
                ))
            },
            // That round trip cannot vet a REAL: SQLite renders a double back to
            // text with 15 significant digits, so an exact cast of
            // `0.30000000000000004` still returns as `0.3`. The text is checked
            // directly instead. `CAST(... AS REAL)` parses a well-formed decimal
            // to the nearest double, which is what `stats_encode` wrote and what
            // SQLite reads the constant as, so the comparison is exact.
            DataType::Float32 | DataType::Float64 => Some(format!(
                "CASE WHEN {} THEN CAST({expr} AS REAL) END",
                sqlite_is_float_text(expr)
            )),
            // A boolean stat is `true` / `false`, or `1` / `0` as official's
            // Parquet statistics spell it, and the constant is rendered quoted.
            // Both spellings map to `true` / `false`, which compare correctly
            // as text ('false' < 'true'). Any other spelling is not a DuckLake
            // boolean, and reading it as one would be a guess.
            DataType::Boolean => {
                let text = self.collate_binary(expr);
                Some(format!(
                    "CASE WHEN {text} IN ('true', '1') THEN 'true' \
                     WHEN {text} IN ('false', '0') THEN 'false' END COLLATE BINARY"
                ))
            },
            // `YYYY-MM-DD`: fixed width, so text order is date order.
            DataType::Date32 if is_canonical_date(literal.text()) => {
                Some(sqlite_guarded_text(expr, &sqlite_is_canonical_date(expr)))
            },
            // `YYYY-MM-DD HH:MM:SS[.fff]`. The time unit does not matter — what
            // matters is the shape both sides are written in. A shorter string
            // is a prefix of a longer one and so sorts below it, which is right:
            // no fraction is a zero fraction, and `stats_encode` trims trailing
            // zeros so `.5` and `.50` cannot both occur.
            DataType::Timestamp(_, None) if is_canonical_timestamp(literal.text()) => Some(
                sqlite_guarded_text(expr, &sqlite_is_canonical_timestamp(expr)),
            ),
            // The same, plus the `+00` suffix `stats_encode` appends after
            // normalizing to UTC. The suffix is constant across everything the
            // guard admits, so it does not disturb the ordering; a catalog
            // written at another offset is declined rather than compared, since
            // `12:00:00+01` sorts above `12:00:00+00` and is earlier.
            DataType::Timestamp(_, Some(_)) if is_canonical_timestamptz(literal.text()) => Some(
                sqlite_guarded_text(expr, &sqlite_is_canonical_timestamptz(expr)),
            ),
            _ => None,
        }
    }

    /// SQLite's default collation is already byte-wise, but a catalog is free to
    /// declare `min_value` / `max_value` `COLLATE NOCASE`, and a comparison
    /// takes its collation from the column when the other side is a plain
    /// literal. Naming it keeps the comparison byte-wise like DataFusion's.
    fn collate_binary(&self, expr: &str) -> String {
        format!("{expr} COLLATE BINARY")
    }

    /// `contains_nan` is stored as SQLite's `0` / `1`, so this compares against
    /// `0` rather than a boolean keyword. Any other stored spelling compares
    /// unequal to `0`, which reads as "NaN state unknown" and keeps the file.
    fn boolean_is_not_false(&self, expr: &str) -> String {
        format!("{expr} IS NULL OR {expr} <> 0")
    }

    /// The same round trip the integer cast above is vetted with, and it decides
    /// canonical spelling exactly rather than approximately: SQLite renders an
    /// integer back to text in one form, so the text round-trips only when it
    /// was already that form. `02`, `+2`, `2.0`, `0x2`, ` 2`, `-0` and a value
    /// past `i64::MAX` all come back as something else and are refused. SQLite
    /// has no regular expressions in a stock build, and this needs none.
    fn canonical_integer_text(&self, expr: &str) -> Option<String> {
        Some(format!("{expr} = CAST(CAST({expr} AS INTEGER) AS TEXT)"))
    }
}

/// SQL that is true only when `expr` holds text that `CAST(... AS REAL)` reads
/// as exactly the number it spells: an optional leading `-`, then digits around
/// a single `.`, with at least one digit present.
///
/// `CAST` stops at the first character it cannot use, so `'1.2.3'` becomes
/// `1.2`, `'1e'` becomes `1.0` and `'abc'` becomes `0.0`; only a whole-string
/// match rules those out. Exponent notation — which `stats_encode` emits outside
/// `[1e-4, 1e16)` — and `inf` deliberately do not match: those bounds prune
/// nothing rather than risk a partial parse.
/// Whether a stat is a float exactly as [`crate::stats_encode`] writes one, in
/// either notation it uses.
///
/// SQLite has no regular expressions in a stock build, so both shapes are
/// pinned with `GLOB`, `instr` and `substr`.
fn sqlite_is_float_text(expr: &str) -> String {
    format!(
        "(({}) OR ({}))",
        sqlite_is_fixed_decimal_text(expr),
        sqlite_is_scientific_text(expr)
    )
}

/// The scientific notation `stats_encode` writes for any magnitude outside
/// `[1e-4, 1e16)`: a mantissa, `e`, a sign, then digits.
///
/// The shape has to be checked because `CAST` stops at the first byte it cannot
/// use rather than failing — `CAST('1e' AS REAL)` is `1.0` and
/// `CAST('1e+2.5' AS REAL)` is `100.0`, both of which would compare as a value
/// the file does not contain. Everything this admits casts to exactly the double
/// `stats_encode` wrote, which is also how SQLite reads the constant, so the
/// comparison is exact.
///
/// `inf` and `-inf` are not admitted here and are not meant to be: SQLite reads
/// either as `0.0`, so a file carrying one contributes no usable bound and is
/// kept.
fn sqlite_is_scientific_text(expr: &str) -> String {
    let e = format!("instr({expr}, 'e')");
    let mantissa = format!("substr({expr}, 1, {e} - 1)");
    let exponent = format!("substr({expr}, {e} + 2)");
    format!(
        // A mantissa before the `e`, by the same reasoning as the fixed form
        // except that the dot is optional — `1e+20` has none — so stripping
        // digits from both ends must leave either nothing or exactly the dot.
        "{e} > 1 \
         AND {mantissa} GLOB '[-0-9]*' AND NOT ({mantissa} GLOB '?*-*') \
         AND ltrim({mantissa}, '-') GLOB '*[0-9]*' \
         AND rtrim(ltrim(ltrim({mantissa}, '-'), '0123456789'), '0123456789') IN ('', '.') \
         AND substr({expr}, {e} + 1, 1) GLOB '[-+]' \
         AND length({expr}) > {e} + 1 \
         AND {exponent} GLOB '[0-9]*' AND NOT ({exponent} GLOB '*[^0-9]*')"
    )
}

fn sqlite_is_fixed_decimal_text(expr: &str) -> String {
    // `ltrim(x, '-')` drops the sign, and the `?*-*` test rejects a `-` anywhere
    // but the front so a second one cannot survive that. Stripping leading and
    // then trailing digits from what is left must expose exactly the `.`, which
    // is what pins the shape to one dot with digits around it.
    format!(
        "{expr} GLOB '[-0-9]*' AND NOT ({expr} GLOB '?*-*') \
         AND ltrim({expr}, '-') GLOB '*[0-9]*' \
         AND rtrim(ltrim(ltrim({expr}, '-'), '0123456789'), '0123456789') = '.'"
    )
}

/// `expr` compared as text, but only where `guard` holds — SQL `NULL`
/// elsewhere, which keeps the file.
///
/// The collation is named on the `CASE` rather than inside it so it applies to
/// the value the comparison actually sees.
fn sqlite_guarded_text(expr: &str, guard: &str) -> String {
    format!("CASE WHEN {guard} THEN {expr} END COLLATE BINARY")
}

/// GLOB pattern for a canonical `YYYY-MM-DD`, four digits of year included.
const SQLITE_DATE_GLOB: &str = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]";

/// SQL that is true only when `expr` holds a canonical DuckLake date.
fn sqlite_is_canonical_date(expr: &str) -> String {
    format!("{expr} GLOB '{SQLITE_DATE_GLOB}'")
}

/// SQL that is true only when `expr` holds a canonical DuckLake timestamp:
/// `YYYY-MM-DD HH:MM:SS`, optionally followed by `.` and digits that do not end
/// in `0`.
///
/// The first 19 characters are pinned by the pattern, so every accepted value
/// has its fields in the same fixed-width positions. The fractional part is
/// checked separately because GLOB cannot say "one or more digits": position 20
/// must be a `.` followed by at least one digit, everything after it must be a
/// digit, and a trailing `0` is refused so that `.5` and `.50` — equal values
/// with different text order — cannot both be admitted.
fn sqlite_is_canonical_timestamp(expr: &str) -> String {
    format!(
        "{expr} GLOB '{SQLITE_DATE_GLOB} [0-9][0-9]:[0-9][0-9]:[0-9][0-9]*' \
         AND (substr({expr}, 20) = '' \
              OR (substr({expr}, 20) GLOB '.[0-9]*' \
                  AND ltrim(substr({expr}, 21), '0123456789') = '' \
                  AND NOT ({expr} GLOB '*0')))"
    )
}

/// SQL that is true only when `expr` holds a canonical DuckLake UTC timestamp:
/// a canonical timestamp with `stats_encode`'s `+00` suffix.
fn sqlite_is_canonical_timestamptz(expr: &str) -> String {
    // Check the timestamp on the value with the suffix removed. Truncating a
    // string shorter than the suffix yields '', which fails the shape test, and
    // the suffix test has already required the three characters anyway.
    let body = format!("substr({expr}, 1, length({expr}) - 3)");
    format!(
        "{expr} GLOB '*+00' AND {}",
        sqlite_is_canonical_timestamp(&body)
    )
}

/// Whether `text` is `YYYY-MM-DD` with a four-digit year.
/// The SQL a lowered statistics filter contributes to the file-listing query.
struct StatsFilterSql {
    /// `WITH col_<id>_stats AS (...), ...`, newline-terminated so it can be
    /// prefixed straight onto the `SELECT`.
    cte: String,
    /// One `LEFT JOIN` per column CTE.
    joins: String,
    /// The rendered per-column conditions, each already prefixed with `AND`.
    conditions: String,
}

/// Render `filter` for SQLite, or `None` when it contributes nothing.
///
/// Adds no bind parameters: [`crate::stats_filter`] inlines every literal, and
/// the only other values spliced in are `i64`s this process computed. The
/// caller's parameter list and its order are therefore untouched.
fn stats_filter_sql(
    filter: Option<&StatsFilter>,
    table_id: i64,
    materialized_cte: bool,
) -> Option<StatsFilterSql> {
    let dialect = SqliteStatsDialect {
        materialized_cte,
    };
    let rendered = filter?.render(&dialect)?;
    // See the PostgreSQL provider's `stats_filter_sql` for why the partition
    // conjunct is applied inside the CTE body as well as on the outer `WHERE`.
    let partitions = filter
        .map(|filter| filter.render_partition_prefilters(&dialect, table_id))
        .unwrap_or_default();
    let cte_partitions = partitions
        .iter()
        .map(|prefilter| {
            format!(
                "\n                   AND {}",
                prefilter.conjunct("ducklake_file_column_stats")
            )
        })
        .collect::<String>();
    let mut cte = String::from("WITH ");
    let mut joins = String::new();
    let mut conditions = String::new();
    for (index, column) in rendered.iter().enumerate() {
        if index > 0 {
            cte.push_str(",\n     ");
        }
        let alias = &column.alias;
        let stats = column.select_list();
        let column_id = column.column_id;
        cte.push_str(&format!(
            "{alias} AS {materialization}(SELECT data_file_id, {stats}
                 FROM ducklake_file_column_stats
                 WHERE column_id = {column_id} AND table_id = {table_id}{cte_partitions})",
            materialization = column.cte_materialization,
        ));
        joins.push_str(&format!(
            "
                 LEFT JOIN {alias} ON {alias}.data_file_id = data.data_file_id"
        ));
        // The condition arrives already wrapped in its no-stats, per-stat and
        // unknown guards, so it is spliced verbatim.
        conditions.push_str(&format!(
            "
                   AND {}",
            column.condition
        ));
    }
    for prefilter in &partitions {
        conditions.push_str(&format!(
            "
                   AND {}",
            prefilter.conjunct("data")
        ));
    }
    cte.push('\n');
    Some(StatsFilterSql {
        cte,
        joins,
        conditions,
    })
}

/// Optional catalog-schema capabilities probed before scan / CDC / inlined-data
/// queries.
///
/// Minimal / pre-v1.0 catalogs may lack the `partial_max` / `partition_id`
/// columns, the `ducklake_schema_versions` ledger, and the inlined-data
/// registry; the queries degrade the corresponding projections to NULL (or
/// skip inlined-data reads) when a capability is absent.
#[derive(Debug, Clone, Copy)]
struct SchemaCapabilities {
    /// `ducklake_data_file.partial_max` exists.
    data_file_partial_max: bool,
    /// `ducklake_delete_file.partial_max` exists.
    delete_file_partial_max: bool,
    /// `ducklake_data_file.partition_id` exists.
    data_file_partition_id: bool,
    /// The `ducklake_schema_versions` table exists.
    schema_versions: bool,
    /// The `ducklake_inlined_data_tables` registry exists.
    inlined_data_tables: bool,
    /// The `ducklake_view` table exists.
    views: bool,
    /// The library accepts `WITH ... AS MATERIALIZED` (SQLite 3.35+), which
    /// [`SqliteStatsDialect`] declares the statistics CTE with.
    ///
    /// A library capability rather than a catalog one, so it is deliberately
    /// not part of [`Self::all`]: gating the memo on it would make an otherwise
    /// fully-migrated catalog on an older library re-probe on every call, and a
    /// stale `false` only costs pruning speed.
    materialized_cte: bool,
}

impl SchemaCapabilities {
    fn all(&self) -> bool {
        self.data_file_partial_max
            && self.delete_file_partial_max
            && self.data_file_partition_id
            && self.schema_versions
            && self.inlined_data_tables
            && self.views
    }
}

/// SQLite-based metadata provider for DuckLake catalogs.
#[derive(Debug, Clone)]
pub struct SqliteMetadataProvider {
    pub pool: SqlitePool,
    // Positive-only memo of the optional-schema capability probes. `Arc` so
    // derived `Clone` shares the cache across provider clones.
    schema_capabilities: Arc<OnceLock<SchemaCapabilities>>,
    // The consistent read every catalog read runs on, when this provider is
    // bound to one (see `MetadataProvider::begin_consistent_read`).
    read: Option<Arc<ReadTransaction<Sqlite>>>,
    // Set once the catalog's layout version is found readable (see
    // `require_readable`). Shared across clones.
    readable: Arc<tokio::sync::OnceCell<()>>,
}

impl SqliteMetadataProvider {
    /// The inlined deletions of Parquet rows of `table_id` in the inclusive
    /// window, of the data files `data_file_ids` only when given.
    fn inlined_file_deletes(
        &self,
        table_id: i64,
        data_file_ids: Option<&[i64]>,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<InlinedFileDeleteChange>> {
        block_on(async {
            let table = quote_ident(&inlined_delete_table_name(table_id)?);
            let file_ids = data_file_ids.map(sql_id_list);
            let sql =
                inlined_file_deletes_between_sql(&table, ["?", "?", "?"], file_ids.as_deref());
            match sqlx::query_as::<_, InlinedFileDeleteRow>(AssertSqlSafe(sql.as_str()))
                .bind(table_id)
                .bind(start_snapshot)
                .bind(end_snapshot)
                // Ids written into the SQL make a string per id list: not
                // one for the connection's statement cache.
                .persistent(data_file_ids.is_none())
                .fetch_all(&mut *self.connection().await?)
                .await
            {
                Ok(rows) => Ok(rows.into_iter().map(inlined_file_delete_change).collect()),
                Err(error) if is_missing_statistics_table(&error) => Ok(Vec::new()),
                Err(error) => Err(error.into()),
            }
        })
    }

    /// Creates a new provider for an existing DuckLake catalog.
    ///
    /// Connection string format: `sqlite:///path/to/catalog.db` or `sqlite::memory:`
    pub async fn new(connection_string: &str) -> Result<Self> {
        let url = connection_string.to_string();
        let pool = crate::metadata_provider::connect_on_catalog_runtime(async move {
            SqlitePoolOptions::new()
                .max_connections(5)
                .connect(&url)
                .await
        })
        .await?;

        Ok(Self {
            pool,
            schema_capabilities: Arc::new(OnceLock::new()),
            read: None,
            readable: Arc::default(),
        })
    }

    /// Creates a provider over an existing connection pool. Replaces
    /// struct-literal construction, which stopped compiling when the
    /// schema-capability memo field was added.
    ///
    /// Adopting a pool moves nothing. The connections it already holds stay
    /// registered with the I/O driver of the runtime that opened them, while any
    /// connection it opens later — during a catalog call, say — registers with the
    /// runtime this crate drives catalog I/O on, so an adopted pool can end up
    /// spread across two drivers. Both halves work while both runtimes are being
    /// driven: a sqlx socket is only ever reported readable by the driver it was
    /// registered with, so what a synchronous `MetadataProvider` call must not do
    /// is block the runtime its own connections came from. `new` leaves nothing to
    /// arrange, opening the whole pool on the catalog runtime.
    pub fn from_pool(pool: SqlitePool) -> Self {
        Self {
            pool,
            schema_capabilities: Arc::new(OnceLock::new()),
            read: None,
            readable: Arc::default(),
        }
    }

    /// The connection for one catalog statement: the consistent read's while
    /// this provider is bound to an open one, else one from the pool. See
    /// [`catalog_connection`] for how long to hold it. The first refuses a
    /// catalog this release must not read.
    async fn connection(&self) -> Result<CatalogConnection<'_, Sqlite>> {
        self.require_readable().await?;
        Ok(catalog_connection(self.read.as_deref(), &self.pool).await?)
    }

    /// Refuse a catalog this release must not read (see [`require_readable`]),
    /// reading its version rows on the pool once per provider and its clones.
    async fn require_readable(&self) -> Result<()> {
        self.readable
            .get_or_try_init(|| async { require_readable(&catalog_state(&self.pool).await?) })
            .await?;
        Ok(())
    }

    /// The registered inlined-data tables of `table_id`; none on a catalog
    /// without the registry.
    async fn registered_inlined_tables(&self, table_id: i64) -> Result<Vec<String>> {
        if !self.schema_capabilities().await?.inlined_data_tables {
            return Ok(Vec::new());
        }
        let names: Vec<String> = sqlx::query_scalar(
            "SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id = ?",
        )
        .bind(table_id)
        .fetch_all(&mut *self.connection().await?)
        .await?;
        Ok(names
            .into_iter()
            .filter(|name| is_inlined_data_table(name))
            .collect())
    }

    /// The registered inlined-data tables of `table_id`, and the catalog's next
    /// data file id read in the same statement
    /// ([`DuckLakeInlinedRows::next_file_id`]); none on a catalog without the
    /// registry.
    async fn registered_inlined_tables_and_next_file_id(
        &self,
        table_id: i64,
    ) -> Result<Vec<(String, i64)>> {
        if !self.schema_capabilities().await?.inlined_data_tables {
            return Ok(Vec::new());
        }
        let tables: Vec<(String, i64)> = sqlx::query_as(AssertSqlSafe(format!(
            "SELECT table_name, {SQL_NEXT_FILE_ID}
             FROM ducklake_inlined_data_tables WHERE table_id = ?"
        )))
        .bind(table_id)
        .fetch_all(&mut *self.connection().await?)
        .await?;
        Ok(tables
            .into_iter()
            .filter(|(name, _)| is_inlined_data_table(name))
            .collect())
    }

    /// Read the inlined row versions `selection` picks, one entry per physical
    /// inlined-data table with rows. See [`MetadataProvider::read_inlined_rows`].
    async fn read_inlined_rows_sqlite(
        &self,
        table_id: i64,
        columns: &[DuckLakeTableColumn],
        selection: InlinedRowSelection,
        filter: Option<&InlinedFilter>,
        shape: InlinedReadShape,
    ) -> Result<Vec<DuckLakeInlinedRows>> {
        let mut out = Vec::new();
        let ledger = self.schema_version_ledger().await?;
        for (table, next_file_id) in self
            .registered_inlined_tables_and_next_file_id(table_id)
            .await?
        {
            if let Some(mut rows) = read_sqlite_inlined_table(
                &mut *self.connection().await?,
                table_id,
                &table,
                ledger,
                columns,
                selection,
                filter,
                shape,
                None,
            )
            .await?
            {
                rows.next_file_id = Some(next_file_id);
                out.push(rows);
            }
        }
        Ok(out)
    }

    /// One page of [`Self::read_inlined_rows_sqlite`]'s change-feed read. See
    /// [`MetadataProvider::read_inlined_rows_page`].
    async fn read_inlined_rows_page_sqlite(
        &self,
        table_id: i64,
        columns: &[DuckLakeTableColumn],
        selection: InlinedRowSelection,
        filter: Option<&InlinedFilter>,
        after: Option<&InlinedRowsAfter>,
        limit: usize,
    ) -> Result<Vec<DuckLakeInlinedRows>> {
        let mut out = Vec::new();
        let ledger = self.schema_version_ledger().await?;
        let mut remaining = limit;
        for (table, next_file_id, after) in inlined_page_tables(
            self.registered_inlined_tables_and_next_file_id(table_id)
                .await?,
            after,
        ) {
            if remaining == 0 {
                break;
            }
            if let Some(mut rows) = read_sqlite_inlined_table(
                &mut *self.connection().await?,
                table_id,
                &table,
                ledger,
                columns,
                selection,
                filter,
                InlinedReadShape::Changes,
                Some(InlinedPageBound::new(after, limit, remaining)),
            )
            .await?
            {
                remaining = remaining.saturating_sub(rows.row_ids.len());
                rows.next_file_id = Some(next_file_id);
                out.push(rows);
            }
        }
        Ok(out)
    }

    /// What the catalog's `ducklake_schema_versions` ledger records.
    async fn schema_version_ledger(&self) -> Result<SchemaVersionLedger> {
        Ok(if self.schema_capabilities().await?.schema_versions {
            SchemaVersionLedger::PerTable
        } else {
            SchemaVersionLedger::Absent
        })
    }

    /// Whether the schema-capability memo is populated. Exposed for tests.
    #[doc(hidden)]
    pub fn schema_capabilities_cached(&self) -> bool {
        self.schema_capabilities.get().is_some()
    }

    /// Returns the catalog's optional-schema capabilities, probing at most
    /// once per provider lifetime on a fully-migrated catalog.
    ///
    /// Cache-positive-only: capability existence is monotonic (migrations only
    /// add columns/tables, never drop them), so an all-`true` answer is an
    /// immutable fact and safe to memoize. A `false` answer is never cached —
    /// the next call re-probes, so a mid-flight catalog upgrade is picked up
    /// on the next call exactly like the previous per-call probing. Concurrent
    /// first calls may each probe once (one statement each) — harmless; a
    /// raced `set` is ignored.
    async fn schema_capabilities(&self) -> Result<SchemaCapabilities> {
        if let Some(caps) = self.schema_capabilities.get() {
            return Ok(*caps);
        }
        let row: (bool, bool, bool, bool, bool, bool, String) = sqlx::query_as(
            "SELECT
               (SELECT COUNT(*) FROM pragma_table_info('ducklake_data_file')
                WHERE name = 'partial_max') > 0,
               (SELECT COUNT(*) FROM pragma_table_info('ducklake_delete_file')
                WHERE name = 'partial_max') > 0,
               (SELECT COUNT(*) FROM pragma_table_info('ducklake_data_file')
                WHERE name = 'partition_id') > 0,
               (SELECT COUNT(*) FROM sqlite_master
                WHERE type = 'table' AND name = 'ducklake_schema_versions') > 0,
               (SELECT COUNT(*) FROM sqlite_master
                WHERE type = 'table' AND name = 'ducklake_inlined_data_tables') > 0,
               (SELECT COUNT(*) FROM sqlite_master
                WHERE type = 'table' AND name = 'ducklake_view') > 0,
               sqlite_version()",
        )
        .fetch_one(&mut *self.connection().await?)
        .await?;
        let caps = SchemaCapabilities {
            data_file_partial_max: row.0,
            delete_file_partial_max: row.1,
            data_file_partition_id: row.2,
            schema_versions: row.3,
            inlined_data_tables: row.4,
            views: row.5,
            materialized_cte: sqlite_has_materialized_cte(&row.6),
        };
        if caps.all() {
            let _ = self.schema_capabilities.set(caps);
        }
        Ok(caps)
    }

    /// Bind and run one page of the file-listing query.
    ///
    /// The parameter list is identical for the filtered and unfiltered
    /// spellings of that query — `stats_filter_sql` inlines everything it needs
    /// — which is what lets the caller retry with the filter dropped.
    async fn fetch_file_page(
        &self,
        sql: &str,
        table_id: i64,
        snapshot_id: i64,
        after_data_file_id: Option<i64>,
        limit: i64,
    ) -> Result<Vec<SqliteRow>> {
        Ok(sqlx::query(AssertSqlSafe(sql))
            .bind(table_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(table_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(after_data_file_id.unwrap_or(i64::MIN))
            .bind(limit)
            .fetch_all(&mut *self.connection().await?)
            .await?)
    }
}

/// The catalog's state from its version rows; [`CatalogState::Absent`] when
/// it has no `ducklake_metadata` table.
pub(crate) async fn catalog_state(pool: &SqlitePool) -> Result<CatalogState> {
    let read = sqlx::query_as(AssertSqlSafe(format!(
        "SELECT key, value FROM ducklake_metadata WHERE key IN {}",
        SINGLE_CATALOG.sql_keys()
    )))
    .fetch_all(pool)
    .await;
    let rows: Vec<(String, String)> = match read {
        Ok(rows) => rows,
        Err(sqlx::Error::Database(error)) if error.message().contains("no such table") => {
            return Ok(CatalogState::Absent);
        },
        Err(error) => return Err(error.into()),
    };
    classify(&rows, &SINGLE_CATALOG)
}

impl MetadataProvider for SqliteMetadataProvider {
    /// One pooled connection inside `BEGIN`: SQLite fixes a read
    /// transaction's snapshot at its first read. In WAL mode a writer commits
    /// meanwhile and the read keeps its snapshot; in rollback-journal mode the
    /// read holds a shared lock until it ends, so a writer's commit waits for
    /// it (for up to the writer's busy timeout).
    fn begin_consistent_read(&self) -> Result<Option<ConsistentRead>> {
        if self.read.as_ref().is_some_and(|read| read.is_open()) {
            return Ok(Some(ConsistentRead::within(Arc::new(self.clone()))));
        }
        block_on(self.require_readable())?;
        let read = Arc::new(block_on(ReadTransaction::begin(&self.pool, &["BEGIN"]))?);
        let provider = Self {
            read: Some(Arc::clone(&read)),
            ..self.clone()
        };
        Ok(Some(ConsistentRead::new(Arc::new(provider), move || {
            Ok(block_on(read.commit())?)
        })))
    }

    /// One pooled connection inside `BEGIN`, in WAL mode only, and only when
    /// its snapshot shows the catalog the open read shows.
    ///
    /// SQLite cannot hand a snapshot to another connection, so the new read
    /// takes its own and compares it: SQLite commits one writer at a time, and
    /// a commit that changes a table's inlined row versions adds a snapshot
    /// (an insert, a delete or update, a flush) or removes some (expiring
    /// them), so two reads that find the same latest snapshot and the same
    /// number of snapshots read the same row versions. When a commit falls
    /// between the two, the read is not pinned.
    ///
    /// In rollback-journal mode the read would hold a shared lock that a
    /// writer's commit waits on for as long as the read lasts, so it is not
    /// pinned either. In WAL mode a writer commits beside it; the read only
    /// keeps the log from being checkpointed past its snapshot until it ends.
    ///
    /// Nor is it pinned on a connection that refuses writes (`PRAGMA
    /// query_only`): its pages stream from a temporary table, which such a
    /// connection cannot create.
    ///
    /// Nor is it pinned when every connection the pool may hold is taken: it
    /// does not wait for an idle connection, though it can wait briefly when
    /// it races another task for the pool's last free place and loses
    /// (`ReadTransaction::try_begin`).
    fn pin_consistent_read(&self) -> Result<Option<ConsistentRead>> {
        let Some(read) = self.read.as_ref().filter(|read| read.is_open()) else {
            return Ok(None);
        };
        const STATE: &str = "SELECT COALESCE(MAX(snapshot_id), 0), COUNT(*) FROM ducklake_snapshot";
        let pinned = block_on(async {
            let state: (i64, i64) = {
                let Some(mut connection) = read.connection().await else {
                    return Ok(None);
                };
                sqlx::query_as(STATE).fetch_one(&mut *connection).await?
            };
            let Some(pinned) = ReadTransaction::try_begin(&self.pool, &["BEGIN"]).await else {
                return Ok(None);
            };
            {
                let Some(mut connection) = pinned.connection().await else {
                    return Ok(None);
                };
                let mode: String = sqlx::query_scalar("PRAGMA journal_mode")
                    .fetch_one(&mut *connection)
                    .await?;
                if !mode.eq_ignore_ascii_case("wal") {
                    return Ok(None);
                }
                let query_only: i64 = sqlx::query_scalar("PRAGMA query_only")
                    .fetch_one(&mut *connection)
                    .await?;
                if query_only != 0 {
                    return Ok(None);
                }
                let pinned_state: (i64, i64) =
                    sqlx::query_as(STATE).fetch_one(&mut *connection).await?;
                if pinned_state != state {
                    return Ok(None);
                }
            }
            Ok::<_, crate::DuckLakeError>(Some(pinned))
        })?;
        let Some(pinned) = pinned else {
            return Ok(None);
        };
        let pinned = Arc::new(pinned);
        let provider = Self {
            read: Some(Arc::clone(&pinned)),
            ..self.clone()
        };
        let cursor: OpenInlinedRowsCursor = {
            let provider = provider.clone();
            Arc::new(move |request| {
                Ok(Box::new(SqliteInlinedRowsCursor {
                    provider: provider.clone(),
                    request,
                    tables: None,
                    open: None,
                    done: false,
                }) as Box<dyn InlinedRowsCursor>)
            })
        };
        // Rolled back rather than committed, which drops every temporary
        // table a cursor left behind with the read.
        Ok(Some(
            ConsistentRead::new(Arc::new(provider), move || Ok(block_on(pinned.rollback())?))
                .with_inlined_cursor(cursor),
        ))
    }

    fn get_current_snapshot(&self) -> Result<i64> {
        block_on(async {
            let row = sqlx::query("SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_snapshot")
                .fetch_one(&mut *self.connection().await?)
                .await?;
            Ok(row.try_get(0)?)
        })
    }

    fn get_data_path(&self) -> Result<String> {
        self.get_metadata_settings(None, None)?
            .remove("data_path")
            .ok_or_else(|| {
                crate::error::DuckLakeError::InvalidConfig(
                    "Missing required catalog metadata: 'data_path' not configured. \
                     The catalog may be uninitialized or corrupted."
                        .to_string(),
                )
            })
    }

    fn get_metadata_settings(
        &self,
        schema_id: Option<i64>,
        table_id: Option<i64>,
    ) -> Result<HashMap<String, String>> {
        block_on(async {
            let has_scope_columns: bool = sqlx::query_scalar(
                "SELECT COUNT(*) = 2 FROM pragma_table_info('ducklake_metadata') \
                 WHERE name IN ('scope', 'scope_id')",
            )
            .fetch_one(&mut *self.connection().await?)
            .await?;
            let rows = if has_scope_columns {
                sqlx::query("SELECT key, value, scope, scope_id FROM ducklake_metadata")
                    .fetch_all(&mut *self.connection().await?)
                    .await?
                    .into_iter()
                    .map(|row| {
                        Ok(MetadataSetting {
                            key: row.try_get(0)?,
                            value: row.try_get(1)?,
                            scope: row.try_get(2)?,
                            scope_id: row.try_get(3)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                sqlx::query("SELECT key, value FROM ducklake_metadata")
                    .fetch_all(&mut *self.connection().await?)
                    .await?
                    .into_iter()
                    .map(|row| {
                        Ok(MetadataSetting {
                            key: row.try_get(0)?,
                            value: row.try_get(1)?,
                            scope: None,
                            scope_id: None,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?
            };
            resolve_metadata_settings(rows, schema_id, table_id)
        })
    }

    fn list_snapshots(&self) -> Result<Vec<SnapshotMetadata>> {
        block_on(async {
            let rows = sqlx::query(
                "SELECT s.snapshot_id, CAST(s.snapshot_time AS TEXT), s.schema_version
                 FROM ducklake_snapshot s
                 ORDER BY s.snapshot_id",
            )
            .fetch_all(&mut *self.connection().await?)
            .await?;

            rows.into_iter()
                .map(|row| {
                    let snapshot_id: i64 = row.try_get(0)?;
                    // The stored text carries the UTC offset of the session
                    // that wrote it, or none in a catalog before layout
                    // version 3; either is listed as its UTC time.
                    let stored: Option<String> = row.try_get(1)?;
                    let timestamp_str = stored.map(crate::metadata_provider::listed_snapshot_time);

                    Ok(SnapshotMetadata {
                        snapshot_id,
                        timestamp: timestamp_str,
                        schema_version: row.try_get(2)?,
                    })
                })
                .collect()
        })
    }

    fn snapshot_ids_between(&self, from_snapshot: i64, through_snapshot: i64) -> Result<Vec<i64>> {
        block_on(async {
            Ok(sqlx::query_scalar(
                "SELECT snapshot_id FROM ducklake_snapshot
                 WHERE snapshot_id >= ? AND snapshot_id <= ?
                 ORDER BY snapshot_id",
            )
            .bind(from_snapshot)
            .bind(through_snapshot)
            .fetch_all(&mut *self.connection().await?)
            .await?)
        })
    }

    fn list_table_snapshot_changes(
        &self,
        table_id: i64,
        after_snapshot: i64,
        through_snapshot: i64,
    ) -> Result<Vec<(i64, Option<String>)>> {
        let pattern = crate::change_detection::table_change_like_pattern(table_id);
        block_on(async {
            Ok(sqlx::query_as(
                "SELECT snapshot.snapshot_id, changes.changes_made
                 FROM ducklake_snapshot AS snapshot
                 LEFT JOIN ducklake_snapshot_changes AS changes
                   ON changes.snapshot_id = snapshot.snapshot_id
                 WHERE snapshot.snapshot_id > ? AND snapshot.snapshot_id <= ?
                   AND (changes.changes_made IS NULL OR changes.changes_made LIKE ?)
                 ORDER BY snapshot.snapshot_id",
            )
            .bind(after_snapshot)
            .bind(through_snapshot)
            .bind(pattern)
            .fetch_all(&mut *self.connection().await?)
            .await?)
        })
    }

    fn list_snapshot_changes(&self) -> Result<Vec<SnapshotChangeMetadata>> {
        block_on(async {
            let rows = sqlx::query(
                "SELECT snapshot.snapshot_id,
                        CAST(snapshot.snapshot_time AS TEXT) AS snapshot_time,
                        changes.changes_made,
                        changes.author,
                        changes.commit_message,
                        changes.commit_extra_info
                 FROM ducklake_snapshot AS snapshot
                 LEFT JOIN ducklake_snapshot_changes AS changes
                   ON changes.snapshot_id = snapshot.snapshot_id
                 ORDER BY snapshot.snapshot_id",
            )
            .fetch_all(&mut *self.connection().await?)
            .await?;

            rows.into_iter()
                .map(|row| {
                    Ok(SnapshotChangeMetadata {
                        snapshot_id: row.try_get("snapshot_id")?,
                        timestamp: row
                            .try_get::<Option<String>, _>("snapshot_time")?
                            .map(crate::metadata_provider::listed_snapshot_time),
                        changes_made: row.try_get("changes_made")?,
                        author: row.try_get("author")?,
                        commit_message: row.try_get("commit_message")?,
                        commit_extra_info: row.try_get("commit_extra_info")?,
                    })
                })
                .collect()
        })
    }

    fn find_snapshot_by_commit_extra_info(&self, needle: &str) -> Result<Option<i64>> {
        block_on(async {
            let row = sqlx::query(
                "SELECT changes.snapshot_id
                 FROM ducklake_snapshot_changes AS changes
                 WHERE (changes.commit_extra_info = ?
                        OR instr(changes.commit_extra_info, ?) > 0)
                   AND EXISTS (
                       SELECT 1 FROM ducklake_data_file AS files
                       WHERE files.begin_snapshot = changes.snapshot_id
                         AND files.end_snapshot IS NULL
                   )
                 ORDER BY changes.snapshot_id
                 LIMIT 1",
            )
            .bind(needle)
            .bind(needle)
            .fetch_optional(&mut *self.connection().await?)
            .await?;

            Ok(row.map(|row| row.try_get("snapshot_id")).transpose()?)
        })
    }

    fn list_schemas(&self, snapshot_id: i64) -> Result<Vec<SchemaMetadata>> {
        block_on(async {
            let rows = sqlx::query(
                "SELECT * FROM ducklake_schema
                 WHERE ? >= begin_snapshot AND (? < end_snapshot OR end_snapshot IS NULL)",
            )
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await?;
            let rows = rows.iter().map(schema_row).collect::<Result<Vec<_>>>()?;
            Ok(crate::metadata_provider::schemas_by_path(rows))
        })
    }

    fn list_tables(&self, schema_id: i64, snapshot_id: i64) -> Result<Vec<TableMetadata>> {
        block_on(async {
            let rows = sqlx::query(
                "SELECT table_id, table_name, path, path_is_relative FROM ducklake_table
                 WHERE schema_id = ?
                   AND ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)",
            )
            .bind(schema_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await?;

            rows.into_iter()
                .map(|row| {
                    Ok(TableMetadata {
                        table_id: row.try_get(0)?,
                        table_name: row.try_get(1)?,
                        path: row.try_get(2)?,
                        path_is_relative: row.try_get(3)?,
                    })
                })
                .collect()
        })
    }

    fn list_views(&self, schema_id: i64, snapshot_id: i64) -> Result<Vec<ViewMetadata>> {
        block_on(async {
            if !self.schema_capabilities().await?.views {
                return Ok(Vec::new());
            }
            let rows = sqlx::query(
                "SELECT view_id, schema_id, begin_snapshot, view_name, dialect, sql, column_aliases
                 FROM ducklake_view
                 WHERE schema_id = ?
                   AND ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)",
            )
            .bind(schema_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await?;

            rows.into_iter().map(|row| decode_view(&row)).collect()
        })
    }

    fn list_macros(&self, schema_id: i64, snapshot_id: i64) -> Result<Vec<MacroMetadata>> {
        block_on(async {
            let mut connection = self.connection().await?;
            let available: bool = sqlx::query_scalar(
                "SELECT COUNT(*) = 3 FROM sqlite_master WHERE type = 'table' AND name IN
                 ('ducklake_macro', 'ducklake_macro_impl', 'ducklake_macro_parameters')",
            )
            .fetch_one(&mut *connection)
            .await?;
            if !available {
                return Ok(Vec::new());
            }
            let rows = sqlx::query(
                "SELECT m.macro_id, m.schema_id, m.macro_name,
                        i.impl_id, i.dialect, i.sql, i.type,
                        p.column_id, p.parameter_name, p.parameter_type,
                        p.default_value, p.default_value_type
                 FROM ducklake_macro m
                 JOIN ducklake_macro_impl i ON i.macro_id = m.macro_id
                 LEFT JOIN ducklake_macro_parameters p
                   ON p.macro_id = i.macro_id AND p.impl_id = i.impl_id
                 WHERE m.schema_id = ?
                   AND ? >= m.begin_snapshot
                   AND (? < m.end_snapshot OR m.end_snapshot IS NULL)
                 ORDER BY m.macro_id, i.impl_id, p.column_id",
            )
            .bind(schema_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *connection)
            .await?;
            let rows = rows
                .into_iter()
                .map(|row| {
                    Ok(MacroRow {
                        macro_id: row.try_get(0)?,
                        schema_id: row.try_get(1)?,
                        macro_name: row.try_get(2)?,
                        impl_id: row.try_get(3)?,
                        dialect: row.try_get(4)?,
                        sql: row.try_get(5)?,
                        macro_type: row.try_get(6)?,
                        column_id: row.try_get(7)?,
                        parameter_name: row.try_get(8)?,
                        parameter_type: row.try_get(9)?,
                        default_value: row.try_get(10)?,
                        default_value_type: row.try_get(11)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(assemble_macros(rows))
        })
    }

    fn get_table_structure(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeTableColumn>> {
        block_on(async {
            let rows = sqlx::query(SQL_GET_TABLE_COLUMNS)
                .bind(table_id)
                .bind(snapshot_id)
                .bind(snapshot_id)
                .fetch_all(&mut *self.connection().await?)
                .await?;

            let raw: Result<Vec<(DuckLakeTableColumn, Option<i64>)>> = rows
                .into_iter()
                .map(|row| {
                    let nulls_allowed: Option<bool> = row.try_get(3)?;
                    let parent_column: Option<i64> = row.try_get(4)?;
                    Ok((
                        DuckLakeTableColumn::new(
                            row.try_get(0)?,
                            row.try_get(1)?,
                            row.try_get(2)?,
                            nulls_allowed.unwrap_or(true),
                        )
                        .with_defaults(
                            row.try_get(5)?,
                            row.try_get(6)?,
                            row.try_get(7)?,
                            row.try_get(8)?,
                        ),
                        parent_column,
                    ))
                })
                .collect();
            reconstruct_columns(raw?)
        })
    }

    fn get_table_fields(&self, table_id: i64, snapshot_id: i64) -> Result<Vec<DuckLakeTableField>> {
        block_on(async {
            let rows = sqlx::query(
                "SELECT column_id, column_name, column_type, nulls_allowed, parent_column
                 FROM ducklake_column
                 WHERE table_id = ?
                   AND ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY column_order",
            )
            .bind(table_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await?;
            rows.into_iter()
                .map(|row| {
                    Ok(DuckLakeTableField {
                        column_id: row.try_get(0)?,
                        column_name: row.try_get(1)?,
                        column_type: row.try_get(2)?,
                        is_nullable: row.try_get::<Option<bool>, _>(3)?.unwrap_or(true),
                        parent_column: row.try_get(4)?,
                    })
                })
                .collect()
        })
    }

    fn get_name_mapping(&self, mapping_id: i64) -> Result<DuckLakeNameMapping> {
        block_on(async {
            let rows = sqlx::query(SQL_GET_NAME_MAPPING)
                .bind(mapping_id)
                .fetch_all(&mut *self.connection().await?)
                .await?;
            let first = rows.first().ok_or_else(|| {
                crate::DuckLakeError::InvalidConfig(format!(
                    "DuckLake name mapping {mapping_id} does not exist"
                ))
            })?;
            let mut entries = Vec::new();
            for row in &rows {
                if let Some(column_id) = row.try_get::<Option<i64>, _>(3)? {
                    entries.push(DuckLakeNameMappingEntry {
                        column_id,
                        source_name: row.try_get(4)?,
                        target_field_id: row.try_get(5)?,
                        parent_column: row.try_get(6)?,
                        is_partition: row.try_get::<Option<bool>, _>(7)?.unwrap_or(false),
                    });
                }
            }
            Ok(DuckLakeNameMapping {
                mapping_id: first.try_get(0)?,
                table_id: first.try_get(1)?,
                mapping_type: first.try_get(2)?,
                entries,
            })
        })
    }

    fn get_table_files_for_select(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeTableFile>> {
        block_on(async {
            // Backward compatibility: minimal / pre-v1.0 catalogs may lack the
            // `partial_max` and `partition_id` columns and the
            // `ducklake_schema_versions` ledger. Detect each and degrade those
            // projections to NULL so plain reads still work (all are consumed only
            // by compaction; `partial_max` also by time-travel reads of partial
            // files, which such catalogs never contain).
            let caps = self.schema_capabilities().await?;
            let partial_max_expr = if caps.data_file_partial_max {
                "data.partial_max"
            } else {
                "NULL"
            };
            // Such a catalog holds no partitioned files either, so NULL is exact.
            let partition_id_expr = if caps.data_file_partition_id {
                "data.partition_id"
            } else {
                "NULL"
            };
            let schema_version_expr = if caps.schema_versions {
                SQL_FILE_SCHEMA_VERSION
            } else {
                "NULL"
            };
            let sql = format!(
                "SELECT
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
                    data.begin_snapshot AS data_begin_snapshot,
                    {partial_max_expr} AS data_partial_max,
                    {schema_version_expr} AS data_schema_version,
                    {partition_id_expr} AS data_partition_id,
                    data.mapping_id AS data_mapping_id
                FROM ducklake_data_file AS data
                LEFT JOIN ducklake_delete_file AS del
                    ON data.data_file_id = del.data_file_id
                    AND del.table_id = ?
                    AND ? >= del.begin_snapshot
                    AND (? < del.end_snapshot OR del.end_snapshot IS NULL)
                WHERE data.table_id = ?
                  AND ? >= data.begin_snapshot
                  AND (? < data.end_snapshot OR data.end_snapshot IS NULL)"
            );
            let rows = sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(table_id)
                .bind(snapshot_id)
                .bind(snapshot_id)
                .bind(table_id)
                .bind(snapshot_id)
                .bind(snapshot_id)
                .fetch_all(&mut *self.connection().await?)
                .await?;

            let mut files: Vec<DuckLakeTableFile> = rows
                .iter()
                .map(|row| decode_table_file(row, snapshot_id))
                .collect::<Result<Vec<_>>>()?;

            // Enrich with per-file partition values. Compaction reads its candidates
            // through this path and must group by, and preserve, each file's exact
            // partition — without the values it would merge across partitions and
            // strip the assignment. Scoped by the fetched id range; a catalog
            // predating partition support simply yields no rows.
            if let (Some(min), Some(max)) = (
                files.iter().map(|f| f.data_file_id).min(),
                files.iter().map(|f| f.data_file_id).max(),
            ) {
                let mut values_by_file: HashMap<i64, Vec<(i32, Option<String>)>> = HashMap::new();
                match sqlx::query(SQL_GET_FILE_PARTITION_VALUES)
                    .bind(table_id)
                    .bind(min - 1)
                    .bind(max)
                    .fetch_all(&mut *self.connection().await?)
                    .await
                {
                    Ok(rows) => {
                        for row in rows {
                            let data_file_id: i64 = row.try_get(0)?;
                            let key_index: i32 =
                                i32::try_from(row.try_get::<i64, _>(1)?).unwrap_or(0);
                            let value: Option<String> = row.try_get(2)?;
                            values_by_file
                                .entry(data_file_id)
                                .or_default()
                                .push((key_index, value));
                        }
                    },
                    Err(error) if is_missing_statistics_table(&error) => {},
                    Err(error) => return Err(error.into()),
                }
                for file in &mut files {
                    if let Some(values) = values_by_file.remove(&file.data_file_id) {
                        file.partition_values = values;
                    }
                }
            }
            Ok(files)
        })
    }

    fn get_partition_spec(&self, table_id: i64, snapshot_id: i64) -> Result<Option<PartitionSpec>> {
        block_on(async {
            // Pruning is only safe with exactly one spec generation ever (see
            // PartitionSpec::prune_safe); the live spec is returned regardless so
            // the write path always targets the current generation.
            let generation_count: i64 = match sqlx::query_scalar(
                "SELECT COUNT(*) FROM ducklake_partition_info WHERE table_id = ?",
            )
            .bind(table_id)
            .fetch_one(&mut *self.connection().await?)
            .await
            {
                Ok(count) => count,
                Err(error) if is_missing_statistics_table(&error) => return Ok(None),
                Err(error) => return Err(error.into()),
            };
            let prune_safe = generation_count == 1;
            let rows = match sqlx::query(SQL_GET_PARTITION_SPEC)
                .bind(table_id)
                .bind(snapshot_id)
                .bind(snapshot_id)
                .fetch_all(&mut *self.connection().await?)
                .await
            {
                Ok(rows) => rows,
                Err(error) if is_missing_statistics_table(&error) => return Ok(None),
                Err(error) => return Err(error.into()),
            };
            let parsed = rows
                .iter()
                .map(|row| {
                    Ok::<_, crate::DuckLakeError>((
                        row.try_get::<i64, _>(0)?,
                        i32::try_from(row.try_get::<i64, _>(1)?).unwrap_or(0),
                        row.try_get::<i64, _>(2)?,
                        row.try_get::<String, _>(3)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(PartitionSpec::from_rows(parsed, prune_safe))
        })
    }

    fn get_sort_spec(&self, table_id: i64, snapshot_id: i64) -> Result<Option<SortSpec>> {
        block_on(async {
            let rows = match sqlx::query(SQL_GET_SORT_SPEC)
                .bind(table_id)
                .bind(snapshot_id)
                .bind(snapshot_id)
                .fetch_all(&mut *self.connection().await?)
                .await
            {
                Ok(rows) => rows,
                Err(error) if is_missing_statistics_table(&error) => return Ok(None),
                Err(error) => return Err(error.into()),
            };
            let parsed = rows
                .iter()
                .map(|row| {
                    Ok::<_, crate::DuckLakeError>((
                        row.try_get::<i64, _>(0)?,
                        i32::try_from(row.try_get::<i64, _>(1)?).unwrap_or(0),
                        row.try_get::<String, _>(2)?,
                        row.try_get::<String, _>(3)?,
                        row.try_get::<String, _>(4)?,
                        row.try_get::<String, _>(5)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(SortSpec::from_rows(parsed))
        })
    }

    fn get_table_file_metadata_page(
        &self,
        table_id: i64,
        snapshot_id: i64,
        after_data_file_id: Option<i64>,
        limit: usize,
    ) -> Result<Vec<DuckLakeFileMetadata>> {
        self.get_table_file_metadata_page_filtered(
            table_id,
            snapshot_id,
            after_data_file_id,
            limit,
            None,
        )
    }

    fn get_table_file_metadata_page_filtered(
        &self,
        table_id: i64,
        snapshot_id: i64,
        after_data_file_id: Option<i64>,
        limit: usize,
        filter: Option<&StatsFilter>,
    ) -> Result<Vec<DuckLakeFileMetadata>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let limit = i64::try_from(limit).map_err(|_| {
            crate::DuckLakeError::InvalidConfig("file metadata page limit exceeds i64".to_string())
        })?;
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let partial_max_expr = if caps.data_file_partial_max {
                "data.partial_max"
            } else {
                "NULL"
            };
            let partition_id_expr = if caps.data_file_partition_id {
                "data.partition_id"
            } else {
                "NULL"
            };
            let schema_version_expr = if caps.schema_versions {
                SQL_FILE_SCHEMA_VERSION
            } else {
                "NULL"
            };
            // The statistics filter narrows the list inside this query, before
            // LIMIT and with the `ORDER BY data.data_file_id` keyset ordering
            // intact. Filtering a fetched page instead would break the cursor in
            // `crate::table::FileMetadataPages`: a page whose candidates all
            // fail the filter comes back empty, which reads as "no files left",
            // and every matching file beyond it is never visited.
            let filter_sql = stats_filter_sql(filter, table_id, caps.materialized_cte);
            let build_sql = |filter_sql: Option<&StatsFilterSql>| {
                let (cte, joins, conditions) = filter_sql.map_or(("", "", ""), |sql| {
                    (
                        sql.cte.as_str(),
                        sql.joins.as_str(),
                        sql.conditions.as_str(),
                    )
                });
                format!(
                    "{cte}SELECT
                    data.data_file_id, data.path, data.path_is_relative,
                    data.file_size_bytes, data.footer_size, data.encryption_key,
                    data.row_id_start, data.record_count,
                    del.delete_file_id, del.path, del.path_is_relative,
                    del.file_size_bytes, del.footer_size, del.encryption_key,
                    del.delete_count, data.begin_snapshot,
                    {partial_max_expr}, {schema_version_expr}, {partition_id_expr},
                    data.mapping_id
                 FROM ducklake_data_file AS data
                 LEFT JOIN ducklake_delete_file AS del
                   ON data.data_file_id = del.data_file_id
                  AND del.table_id = ?
                  AND ? >= del.begin_snapshot
                  AND (? < del.end_snapshot OR del.end_snapshot IS NULL){joins}
                 WHERE data.table_id = ?
                   AND ? >= data.begin_snapshot
                   AND (? < data.end_snapshot OR data.end_snapshot IS NULL)
                   AND data.data_file_id > ?{conditions}
                 ORDER BY data.data_file_id
                 LIMIT ?"
                )
            };
            let rows = match self
                .fetch_file_page(
                    &build_sql(filter_sql.as_ref()),
                    table_id,
                    snapshot_id,
                    after_data_file_id,
                    limit,
                )
                .await
            {
                Ok(rows) => rows,
                // The filter is advisory, so a catalog the narrowed query cannot
                // run — most importantly one predating `ducklake_file_column_stats`,
                // where joining it is a hard error — still lists its files. The
                // retry uses the same parameters, and a failure that is not the
                // filter's fault surfaces from it.
                Err(error) if filter_sql.is_some() => {
                    crate::metadata_provider::log_stats_filter_fallback(&error, table_id);
                    self.fetch_file_page(
                        &build_sql(None),
                        table_id,
                        snapshot_id,
                        after_data_file_id,
                        limit,
                    )
                    .await?
                },
                Err(error) => return Err(error),
            };
            let files = rows
                .iter()
                .map(|row| {
                    let mut file = decode_table_file(row, snapshot_id)?;
                    // partition_id projected as the trailing column (index 18); NULL
                    // (→ None) on unpartitioned files or pre-migration catalogs.
                    file.partition_id = row.try_get(18)?;
                    Ok(file)
                })
                .collect::<Result<Vec<_>>>()?;
            let Some(last_data_file_id) = files.last().map(|file| file.data_file_id) else {
                return Ok(Vec::new());
            };
            // A filtered page's ids are sparse within `(after, last]`, so the
            // two enrichment queries below are restricted to the ids actually
            // returned rather than to that whole range. Unfiltered the range
            // holds at most one page of files, but a selective filter can put a
            // handful of survivors at the far end of a million-file table, and
            // the range would then pull back the statistics of every file the
            // filter just pruned — the exact cost the pushdown exists to remove,
            // and unbounded resident memory besides.
            //
            // The ids are inlined rather than bound as one parameter, which is
            // what the PostgreSQL provider does. That is a dialect difference,
            // not a disagreement: `= ANY($n::bigint[])` needs an array type,
            // and PostgreSQL is the only one of these engines that has one (and
            // the only one sqlx 0.9 can bind a `Vec<i64>` to). SQLite's nearest
            // shape, `json_each` over a bound JSON document, would put the
            // JSON functions of whatever SQLite the build links between a
            // caller and its file listing. Ids are `i64`, so inlining them adds
            // no bind parameter and the parameter lists stay as they are.
            //
            // Inlining does give every page a distinct query string, and sqlx
            // keys its per-connection prepared-statement cache on that string.
            // Both queries below are therefore non-persistent whenever they
            // carry ids: sqlx then holds them in the driver's single scratch
            // slot rather than the cache, which holds 100 statements by default
            // and would otherwise fill with per-page strings that never repeat
            // and evict the listing query along with everything else the
            // connection had prepared. Preparing is local here, so what a fresh
            // string costs SQLite is a parse — the round trip PostgreSQL would
            // spend on Parse/Describe per page is the other half of why it
            // binds instead.
            let page_ids = filter_sql.as_ref().map(|_| {
                files
                    .iter()
                    .map(|file| file.data_file_id.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            });
            let page_id_filter = |column: &str| {
                page_ids.as_ref().map_or_else(String::new, |ids| {
                    format!("\n                   AND {column} IN ({ids})")
                })
            };

            let value_count = known_count_sql("stats.", StatKind::ValueCount);
            let null_count = known_count_sql("stats.", StatKind::NullCount);
            let statistics = match sqlx::query(AssertSqlSafe(format!(
                "SELECT stats.data_file_id, stats.column_id,
                        stats.column_size_bytes, {value_count}, {null_count},
                        stats.min_value, stats.max_value, stats.contains_nan
                 FROM ducklake_file_column_stats AS stats
                 INNER JOIN ducklake_data_file AS data
                   ON data.data_file_id = stats.data_file_id
                  AND data.table_id = stats.table_id
                 WHERE stats.table_id = ?
                   AND ? >= data.begin_snapshot
                   AND (? < data.end_snapshot OR data.end_snapshot IS NULL)
                   AND stats.data_file_id > ?
                   AND stats.data_file_id <= ?{}
                 ORDER BY stats.data_file_id, stats.column_id",
                page_id_filter("stats.data_file_id")
            )))
            .bind(table_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(after_data_file_id.unwrap_or(i64::MIN))
            .bind(last_data_file_id)
            // Cacheable only while the text is stable; see the note above.
            .persistent(page_ids.is_none())
            .fetch_all(&mut *self.connection().await?)
            .await
            {
                Ok(rows) => rows
                    .into_iter()
                    .map(|row| {
                        Ok(DuckLakeFileColumnStatistics {
                            data_file_id: row.try_get(0)?,
                            column_id: row.try_get(1)?,
                            column_size_bytes: row.try_get(2)?,
                            value_count: row.try_get(3)?,
                            null_count: row.try_get(4)?,
                            min_value: row.try_get(5)?,
                            max_value: row.try_get(6)?,
                            contains_nan: row.try_get(7)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
                Err(error) if is_missing_statistics_table(&error) => Vec::new(),
                Err(error) => return Err(error.into()),
            };
            let mut statistics_by_file: HashMap<i64, Vec<_>> = HashMap::new();
            for statistic in statistics {
                statistics_by_file
                    .entry(statistic.data_file_id)
                    .or_default()
                    .push(statistic);
            }

            // Enrich with per-file partition values (for pruning), scoped to the
            // page's data_file_id range. Missing partition table => no enrichment.
            let mut values_by_file: HashMap<i64, Vec<(i32, Option<String>)>> = HashMap::new();
            match sqlx::query(AssertSqlSafe(format!(
                "{SQL_GET_FILE_PARTITION_VALUES}{}",
                page_id_filter("data_file_id")
            )))
            .bind(table_id)
            .bind(after_data_file_id.unwrap_or(i64::MIN))
            .bind(last_data_file_id)
            // Cacheable only while the text is stable; see the note above.
            .persistent(page_ids.is_none())
            .fetch_all(&mut *self.connection().await?)
            .await
            {
                Ok(rows) => {
                    for row in rows {
                        let data_file_id: i64 = row.try_get(0)?;
                        let key_index: i32 = i32::try_from(row.try_get::<i64, _>(1)?).unwrap_or(0);
                        let value: Option<String> = row.try_get(2)?;
                        values_by_file
                            .entry(data_file_id)
                            .or_default()
                            .push((key_index, value));
                    }
                },
                Err(error) if is_missing_statistics_table(&error) => {},
                Err(error) => return Err(error.into()),
            }

            Ok(files
                .into_iter()
                .map(|mut file| {
                    if let Some(values) = values_by_file.remove(&file.data_file_id) {
                        file.partition_values = values;
                    }
                    DuckLakeFileMetadata {
                        column_statistics: statistics_by_file
                            .remove(&file.data_file_id)
                            .unwrap_or_default(),
                        file,
                    }
                })
                .collect())
        })
    }

    fn get_table_summary_statistics(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<DuckLakeStatistics> {
        block_on(async {
            let table = match sqlx::query(
                "SELECT record_count, file_size_bytes
                 FROM ducklake_table_stats WHERE table_id = ?",
            )
            .bind(table_id)
            .fetch_optional(&mut *self.connection().await?)
            .await
            {
                Ok(row) => row
                    .map(|row| {
                        Ok::<_, sqlx::Error>(DuckLakeTableStatistics {
                            record_count: row.try_get(0)?,
                            file_size_bytes: row.try_get(1)?,
                        })
                    })
                    .transpose()?,
                Err(error) if is_missing_statistics_table(&error) => None,
                Err(error) => return Err(error.into()),
            };
            let bounds_are_exact: bool = sqlx::query_scalar(
                "SELECT NOT EXISTS (
                     SELECT 1 FROM ducklake_delete_file
                     WHERE table_id = ?
                       AND ? >= begin_snapshot
                       AND (? < end_snapshot OR end_snapshot IS NULL)
                 )",
            )
            .bind(table_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_one(&mut *self.connection().await?)
            .await?;
            let columns = match sqlx::query(
                "SELECT column_id, contains_null, min_value, max_value, contains_nan
                 FROM ducklake_table_column_stats WHERE table_id = ?",
            )
            .bind(table_id)
            .fetch_all(&mut *self.connection().await?)
            .await
            {
                Ok(rows) => rows
                    .into_iter()
                    .map(|row| {
                        let column_id = row.try_get(0)?;
                        Ok(DuckLakeTableColumnStatistics {
                            column_id,
                            contains_null: row.try_get(1)?,
                            min_value: row.try_get(2)?,
                            max_value: row.try_get(3)?,
                            contains_nan: row.try_get(4)?,
                            column_size_bytes: None,
                            bounds_are_exact,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
                Err(error) if is_missing_statistics_table(&error) => Vec::new(),
                Err(error) => return Err(error.into()),
            };
            Ok(DuckLakeStatistics {
                table,
                columns,
                files: Vec::new(),
            })
        })
    }

    fn get_table_statistics(&self, table_id: i64, snapshot_id: i64) -> Result<DuckLakeStatistics> {
        block_on(async {
            let table = match sqlx::query(
                "SELECT record_count, file_size_bytes
                 FROM ducklake_table_stats WHERE table_id = ?",
            )
            .bind(table_id)
            .fetch_optional(&mut *self.connection().await?)
            .await
            {
                Ok(row) => row
                    .map(|row| {
                        Ok::<_, sqlx::Error>(DuckLakeTableStatistics {
                            record_count: row.try_get(0)?,
                            file_size_bytes: row.try_get(1)?,
                        })
                    })
                    .transpose()?,
                Err(error) if is_missing_statistics_table(&error) => None,
                Err(error) => return Err(error.into()),
            };

            let columns = match sqlx::query(
                "SELECT column_id, contains_null, min_value, max_value, contains_nan
                 FROM ducklake_table_column_stats WHERE table_id = ?",
            )
            .bind(table_id)
            .fetch_all(&mut *self.connection().await?)
            .await
            {
                Ok(rows) => rows
                    .into_iter()
                    .map(|row| {
                        Ok(DuckLakeTableColumnStatistics {
                            column_id: row.try_get(0)?,
                            contains_null: row.try_get(1)?,
                            min_value: row.try_get(2)?,
                            max_value: row.try_get(3)?,
                            contains_nan: row.try_get(4)?,
                            column_size_bytes: None,
                            bounds_are_exact: false,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
                Err(error) if is_missing_statistics_table(&error) => Vec::new(),
                Err(error) => return Err(error.into()),
            };

            let files = match sqlx::query(
                "SELECT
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
                   AND (? < data.end_snapshot OR data.end_snapshot IS NULL)",
            )
            .bind(table_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await
            {
                Ok(rows) => rows
                    .into_iter()
                    .map(|row| {
                        Ok(DuckLakeFileColumnStatistics {
                            data_file_id: row.try_get(0)?,
                            column_id: row.try_get(1)?,
                            column_size_bytes: row.try_get(2)?,
                            value_count: row.try_get(3)?,
                            null_count: row.try_get(4)?,
                            min_value: row.try_get(5)?,
                            max_value: row.try_get(6)?,
                            contains_nan: row.try_get(7)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
                Err(error) if is_missing_statistics_table(&error) => Vec::new(),
                Err(error) => return Err(error.into()),
            };

            Ok(DuckLakeStatistics {
                table,
                columns,
                files,
            })
        })
    }

    fn get_data_file_column_statistics(
        &self,
        table_id: i64,
        data_file_ids: &[i64],
    ) -> Result<Vec<DuckLakeFileColumnStatistics>> {
        block_on(async {
            let mut out = Vec::new();
            for ids in data_file_ids.chunks(crate::metadata_provider::FILE_STATISTICS_ID_CHUNK) {
                let placeholders = vec!["?"; ids.len()].join(", ");
                let sql = format!(
                    "SELECT data_file_id, column_id, column_size_bytes, value_count,
                            null_count, min_value, max_value, contains_nan
                     FROM ducklake_file_column_stats
                     WHERE table_id = ? AND data_file_id IN ({placeholders})"
                );
                let mut query = sqlx::query(AssertSqlSafe(sql)).bind(table_id);
                for id in ids {
                    query = query.bind(*id);
                }
                let rows = match query.fetch_all(&mut *self.connection().await?).await {
                    Ok(rows) => rows,
                    Err(error) if is_missing_statistics_table(&error) => return Ok(Vec::new()),
                    Err(error) => return Err(error.into()),
                };
                for row in rows {
                    out.push(DuckLakeFileColumnStatistics {
                        data_file_id: row.try_get(0)?,
                        column_id: row.try_get(1)?,
                        column_size_bytes: row.try_get(2)?,
                        value_count: row.try_get(3)?,
                        null_count: row.try_get(4)?,
                        min_value: row.try_get(5)?,
                        max_value: row.try_get(6)?,
                        contains_nan: row.try_get(7)?,
                    });
                }
            }
            Ok(out)
        })
    }

    fn get_inlined_data(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
    ) -> Result<Vec<RecordBatch>> {
        Ok(self
            .scan_inlined_data(table_id, snapshot_id, columns, None)?
            .batches)
    }

    fn scan_inlined_data(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
        filter: Option<&InlinedFilter>,
    ) -> Result<InlinedDataScan> {
        Ok(self
            .scan_inlined_data_noting_absence(table_id, snapshot_id, columns, filter)?
            .scan)
    }

    fn scan_inlined_data_noting_absence(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
        filter: Option<&InlinedFilter>,
    ) -> Result<InlinedScanRead> {
        let rows = block_on(self.read_inlined_rows_sqlite(
            table_id,
            columns,
            InlinedRowSelection::VisibleAt(snapshot_id),
            filter,
            InlinedReadShape::Scan,
        ))?;
        Ok(InlinedScanRead::from_rows(rows))
    }

    fn get_delete_file_begin_snapshot(&self, delete_file_id: i64) -> Result<Option<i64>> {
        block_on(async {
            Ok(sqlx::query_scalar(
                "SELECT begin_snapshot FROM ducklake_delete_file WHERE delete_file_id = ?",
            )
            .bind(delete_file_id)
            .fetch_optional(&mut *self.connection().await?)
            .await?)
        })
    }

    fn get_partition_count_facts(
        &self,
        table_id: i64,
        snapshot_id: i64,
        partition_id: i64,
        partition_key_index: i32,
        values: &[String],
    ) -> Result<Option<crate::partition_counts::PartitionCountFacts>> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let partition_values: bool = sqlx::query_scalar(
                "SELECT COUNT(*) > 0 FROM sqlite_master
                 WHERE type = 'table' AND name = 'ducklake_file_partition_value'",
            )
            .fetch_one(&mut *self.connection().await?)
            .await?;
            if !(partition_values
                && caps.data_file_partial_max
                && caps.delete_file_partial_max
                && caps.data_file_partition_id)
            {
                return Ok(None);
            }
            use crate::partition_counts::{PartitionCountFacts, PartitionCountFile};
            let snapshot_exists: bool = sqlx::query_scalar(
                "SELECT EXISTS (SELECT 1 FROM ducklake_snapshot WHERE snapshot_id = ?)",
            )
            .bind(snapshot_id)
            .fetch_one(&mut *self.connection().await?)
            .await?;
            if !snapshot_exists {
                return Ok(Some(PartitionCountFacts::new(
                    false,
                    false,
                    Vec::new(),
                    Vec::new(),
                )));
            }
            let mut inlined_rows_visible = false;
            for table in self.registered_inlined_tables(table_id).await? {
                let system = inlined_table_layout(&mut *self.connection().await?, &table)
                    .await?
                    .system;
                let sql = format!(
                    "SELECT EXISTS (SELECT 1 FROM {} WHERE {begin} <= ? \
                     AND ({end} IS NULL OR {end} > ?))",
                    quote_ident(&table),
                    begin = system.begin_snapshot,
                    end = system.end_snapshot,
                );
                let visible: bool = sqlx::query_scalar(AssertSqlSafe(sql))
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .fetch_one(&mut *self.connection().await?)
                    .await?;
                if visible {
                    inlined_rows_visible = true;
                    break;
                }
            }
            // Every visible file of the table, as the Postgres statement reads
            // them before narrowing by value; the narrowing is done here, since
            // SQLite has no array parameter to bind the values to.
            let rows = sqlx::query(
                "WITH pv AS (
                    SELECT data_file_id, COUNT(*) AS value_rows,
                           MIN(partition_value) AS partition_value
                    FROM ducklake_file_partition_value
                    WHERE table_id = ?1 AND partition_key_index = ?3
                    GROUP BY data_file_id),
                live AS (
                    SELECT d.data_file_id, d.partition_id,
                           COALESCE(pv.value_rows, 0) AS value_rows,
                           CASE WHEN pv.value_rows = 1 THEN pv.partition_value END
                               AS partition_value,
                           d.record_count, d.partial_max
                    FROM ducklake_data_file AS d
                    LEFT JOIN pv ON pv.data_file_id = d.data_file_id
                    WHERE d.table_id = ?1 AND d.begin_snapshot <= ?2
                      AND (d.end_snapshot IS NULL OR d.end_snapshot > ?2))
                SELECT l.data_file_id, l.partition_id, l.value_rows, l.partition_value,
                       l.record_count, l.partial_max,
                       COUNT(f.delete_file_id),
                       CASE WHEN COUNT(f.delete_file_id) = 1 THEN MAX(f.delete_count) END,
                       CASE WHEN COUNT(f.delete_file_id) = 1 THEN MAX(f.partial_max) END
                FROM live AS l
                LEFT JOIN ducklake_delete_file AS f
                  ON f.data_file_id = l.data_file_id AND f.table_id = ?1
                 AND f.begin_snapshot <= ?2
                 AND (f.end_snapshot IS NULL OR f.end_snapshot > ?2)
                GROUP BY l.data_file_id, l.partition_id, l.value_rows, l.partition_value,
                         l.record_count, l.partial_max",
            )
            .bind(table_id)
            .bind(snapshot_id)
            .bind(i64::from(partition_key_index))
            .fetch_all(&mut *self.connection().await?)
            .await?;
            let requested: HashSet<&str> = values.iter().map(String::as_str).collect();
            let mut stored_values = HashSet::new();
            let mut files = Vec::new();
            for row in &rows {
                let file = PartitionCountFile::new(
                    row.try_get(0)?,
                    row.try_get(1)?,
                    row.try_get(2)?,
                    row.try_get(3)?,
                    row.try_get(4)?,
                    row.try_get(5)?,
                )
                .with_delete_files(
                    row.try_get(6)?,
                    row.try_get(7)?,
                    row.try_get(8)?,
                );
                if let Some(value) = &file.partition_value {
                    stored_values.insert(value.clone());
                }
                let attributable = file.value_rows == 1 && file.partition_id == Some(partition_id);
                let wanted = file
                    .partition_value
                    .as_deref()
                    .is_some_and(|value| requested.contains(value));
                if wanted || !attributable {
                    files.push(file);
                }
            }
            Ok(Some(PartitionCountFacts::new(
                true,
                inlined_rows_visible,
                stored_values.into_iter().collect(),
                files,
            )))
        })
    }

    fn get_inlined_deletes(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeInlinedDelete>> {
        block_on(async {
            let table = inlined_delete_table_name(table_id)?;
            let sql = format!(
                "SELECT file_id, row_id FROM {} WHERE begin_snapshot <= ? ORDER BY file_id, row_id",
                quote_ident(&table)
            );
            match sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(snapshot_id)
                .fetch_all(&mut *self.connection().await?)
                .await
            {
                Ok(rows) => rows
                    .into_iter()
                    .map(|row| {
                        Ok(DuckLakeInlinedDelete {
                            data_file_id: row.try_get(0)?,
                            row_id: row.try_get(1)?,
                        })
                    })
                    .collect(),
                Err(error) if is_missing_statistics_table(&error) => Ok(Vec::new()),
                Err(error) => Err(error.into()),
            }
        })
    }

    fn get_inlined_data_with_row_ids(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
    ) -> Result<Vec<DuckLakeInlinedData>> {
        let rows = block_on(self.read_inlined_rows_sqlite(
            table_id,
            columns,
            InlinedRowSelection::VisibleAt(snapshot_id),
            None,
            InlinedReadShape::Mutation,
        ))?;
        Ok(rows.into_iter().map(DuckLakeInlinedData::from).collect())
    }

    fn read_inlined_rows(
        &self,
        table_id: i64,
        columns: &[DuckLakeTableColumn],
        selection: InlinedRowSelection,
        filter: Option<&InlinedFilter>,
    ) -> Result<Vec<DuckLakeInlinedRows>> {
        block_on(self.read_inlined_rows_sqlite(
            table_id,
            columns,
            selection,
            filter,
            InlinedReadShape::Changes,
        ))
    }

    fn read_inlined_rows_page(
        &self,
        table_id: i64,
        columns: &[DuckLakeTableColumn],
        selection: InlinedRowSelection,
        filter: Option<&InlinedFilter>,
        after: Option<&InlinedRowsAfter>,
        limit: usize,
    ) -> Result<Vec<DuckLakeInlinedRows>> {
        block_on(
            self.read_inlined_rows_page_sqlite(table_id, columns, selection, filter, after, limit),
        )
    }

    fn oldest_inlined_row_snapshot(&self, table_id: i64, snapshot_id: i64) -> Result<Option<i64>> {
        let ledger = block_on(self.schema_version_ledger())?;
        let mut oldest: Option<i64> = None;
        for table in block_on(self.registered_inlined_tables(table_id))? {
            let system = block_on(async {
                inlined_table_layout(&mut *self.connection().await?, &table).await
            })?
            .system;
            let sql = format!(
                "SELECT MIN({begin}) FROM {} WHERE {begin} <= ?",
                quote_ident(&table),
                begin = system.begin_snapshot,
            );
            let first: Option<i64> = block_on(async {
                Ok::<_, crate::DuckLakeError>(
                    sqlx::query_scalar(AssertSqlSafe(sql))
                        .bind(snapshot_id)
                        .fetch_one(&mut *self.connection().await?)
                        .await?,
                )
            })?;
            // As the flush, which skips a table whose schema version it
            // cannot resolve.
            if first.is_none() {
                continue;
            }
            let version: Option<i64> = block_on(async {
                Ok::<_, crate::DuckLakeError>(
                    sqlx::query_scalar(AssertSqlSafe(format!(
                        "SELECT {}",
                        inlined_version_snapshot_sql(&table, ledger)
                    )))
                    .fetch_one(&mut *self.connection().await?)
                    .await?,
                )
            })?;
            if version.is_some() {
                oldest = oldest.into_iter().chain(first).min();
            }
        }
        Ok(oldest)
    }

    fn get_inlined_data_for_flush(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeInlinedFlushData>> {
        let tables = block_on(self.registered_inlined_tables(table_id))?;
        let ledger = block_on(self.schema_version_ledger())?;
        let mut flushed = Vec::new();
        for table in tables {
            let system = block_on(async {
                inlined_table_layout(&mut *self.connection().await?, &table).await
            })?
            .system;
            let sql = format!(
                "SELECT MIN({begin}) FROM {} WHERE {begin} <= ?",
                quote_ident(&table),
                begin = system.begin_snapshot,
            );
            let first: Option<i64> = block_on(async {
                Ok::<_, crate::DuckLakeError>(
                    sqlx::query_scalar(AssertSqlSafe(sql))
                        .bind(snapshot_id)
                        .fetch_one(&mut *self.connection().await?)
                        .await?,
                )
            })?;
            if first.is_none() {
                continue;
            }
            let version: Option<i64> = block_on(async {
                Ok::<_, crate::DuckLakeError>(
                    sqlx::query_scalar(AssertSqlSafe(format!(
                        "SELECT {}",
                        inlined_version_snapshot_sql(&table, ledger)
                    )))
                    .fetch_one(&mut *self.connection().await?)
                    .await?,
                )
            })?;
            let Some(version) = version else {
                continue;
            };
            let columns = self.get_table_structure(table_id, version)?;
            if let Some(rows) = block_on(async {
                read_sqlite_inlined_table(
                    &mut *self.connection().await?,
                    table_id,
                    &table,
                    ledger,
                    &columns,
                    InlinedRowSelection::WrittenUpTo(snapshot_id),
                    None,
                    InlinedReadShape::Flush,
                    None,
                )
                .await
            })? {
                flushed.push(DuckLakeInlinedFlushData {
                    rows,
                    columns,
                    columns_snapshot: version,
                });
            }
        }
        Ok(flushed)
    }

    fn get_inlined_file_deletes_for_flush(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeInlinedFileDeleteForFlush>> {
        block_on(async {
            let table = inlined_delete_table_name(table_id)?;
            let sql = format!(
                "{} ORDER BY del.file_id, del.row_id",
                inlined_file_deletes_for_flush_sql(&quote_ident(&table), |_| "?".to_string())
            );
            let mut query = sqlx::query(AssertSqlSafe(sql));
            for _ in 0..crate::metadata_provider::INLINED_FILE_DELETES_FOR_FLUSH_PARAMS {
                query = query.bind(snapshot_id);
            }
            let rows = match query.fetch_all(&mut *self.connection().await?).await {
                Ok(rows) => rows,
                Err(error) if is_missing_statistics_table(&error) => return Ok(Vec::new()),
                Err(error) => return Err(error.into()),
            };
            rows.iter()
                .map(|row| {
                    let mut data_file =
                        DuckLakeFileData::new(row.try_get(3)?, row.try_get(4)?, row.try_get(5)?);
                    data_file.encryption_key = row.try_get(6)?;
                    let existing_delete = match row.try_get::<Option<i64>, _>(7)? {
                        Some(id) => {
                            let mut file = DuckLakeFileData::new(
                                row.try_get(8)?,
                                row.try_get(9)?,
                                row.try_get(10)?,
                            );
                            file.footer_size = row.try_get(11)?;
                            file.encryption_key = row.try_get(12)?;
                            Some((id, file, row.try_get(13)?))
                        },
                        None => None,
                    };
                    Ok(DuckLakeInlinedFileDeleteForFlush {
                        data_file_id: row.try_get(0)?,
                        row_id: row.try_get(1)?,
                        begin_snapshot: row.try_get(2)?,
                        data_file,
                        existing_delete,
                        data_file_end: row.try_get(14)?,
                        existing_delete_end: row.try_get(15)?,
                        earlier_delete_end: row.try_get(16)?,
                    })
                })
                .collect()
        })
    }

    fn get_inlined_file_deletes_between(
        &self,
        table_id: i64,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<InlinedFileDeleteChange>> {
        self.inlined_file_deletes(table_id, None, start_snapshot, end_snapshot)
    }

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
        self.inlined_file_deletes(table_id, Some(data_file_ids), start_snapshot, end_snapshot)
    }

    fn get_schema_by_name(&self, name: &str, snapshot_id: i64) -> Result<Option<SchemaMetadata>> {
        block_on(async {
            let mut connection = self.connection().await?;
            let rows = sqlx::query(
                "SELECT * FROM ducklake_schema
                 WHERE schema_name = ?
                   AND ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)",
            )
            .bind(name)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *connection)
            .await?;
            let rows = rows.iter().map(schema_row).collect::<Result<Vec<_>>>()?;
            if let Some(schema) = crate::metadata_provider::top_level_schema(rows) {
                return Ok(Some(schema));
            }
            if !name.contains('.') {
                return Ok(None);
            }
            let rows = sqlx::query(
                "SELECT * FROM ducklake_schema
                 WHERE ? >= begin_snapshot AND (? < end_snapshot OR end_snapshot IS NULL)",
            )
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *connection)
            .await?;
            let rows = rows.iter().map(schema_row).collect::<Result<Vec<_>>>()?;
            Ok(crate::metadata_provider::nested_schema_at(rows, name))
        })
    }

    fn get_table_by_name(
        &self,
        schema_id: i64,
        name: &str,
        snapshot_id: i64,
    ) -> Result<Option<TableMetadata>> {
        block_on(async {
            let row = sqlx::query(
                "SELECT table_id, table_name, path, path_is_relative FROM ducklake_table
                 WHERE schema_id = ?
                   AND table_name = ?
                   AND ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)",
            )
            .bind(schema_id)
            .bind(name)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_optional(&mut *self.connection().await?)
            .await?;

            match row {
                Some(r) => Ok(Some(TableMetadata {
                    table_id: r.try_get(0)?,
                    table_name: r.try_get(1)?,
                    path: r.try_get(2)?,
                    path_is_relative: r.try_get(3)?,
                })),
                None => Ok(None),
            }
        })
    }

    fn get_view_by_name(
        &self,
        schema_id: i64,
        name: &str,
        snapshot_id: i64,
    ) -> Result<Option<ViewMetadata>> {
        block_on(async {
            if !self.schema_capabilities().await?.views {
                return Ok(None);
            }
            let row = sqlx::query(
                "SELECT view_id, schema_id, begin_snapshot, view_name, dialect, sql, column_aliases
                 FROM ducklake_view
                 WHERE schema_id = ?
                   AND view_name = ?
                   AND ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)",
            )
            .bind(schema_id)
            .bind(name)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_optional(&mut *self.connection().await?)
            .await?;

            row.map(|row| decode_view(&row)).transpose()
        })
    }

    fn table_exists(&self, schema_id: i64, name: &str, snapshot_id: i64) -> Result<bool> {
        block_on(async {
            let row = sqlx::query(
                "SELECT COUNT(*) FROM ducklake_table
                 WHERE schema_id = ?
                   AND table_name = ?
                   AND ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)",
            )
            .bind(schema_id)
            .bind(name)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_one(&mut *self.connection().await?)
            .await?;

            let count: i64 = row.try_get(0)?;
            Ok(count > 0)
        })
    }

    fn get_tags(&self, target: TagTarget, snapshot_id: i64) -> Result<Vec<DuckLakeTag>> {
        block_on(async {
            let result = match target {
                TagTarget::Object {
                    object_id,
                    ..
                } => {
                    sqlx::query(
                        "SELECT begin_snapshot, end_snapshot, \"key\", value
                     FROM ducklake_tag
                     WHERE object_id = ? AND ? >= begin_snapshot
                       AND (? < end_snapshot OR end_snapshot IS NULL)
                     ORDER BY \"key\"",
                    )
                    .bind(object_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .fetch_all(&mut *self.connection().await?)
                    .await
                },
                TagTarget::Column {
                    table_id,
                    column_id,
                } => {
                    sqlx::query(
                        "SELECT begin_snapshot, end_snapshot, \"key\", value
                     FROM ducklake_column_tag
                     WHERE table_id = ? AND column_id = ? AND ? >= begin_snapshot
                       AND (? < end_snapshot OR end_snapshot IS NULL)
                     ORDER BY \"key\"",
                    )
                    .bind(table_id)
                    .bind(column_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .fetch_all(&mut *self.connection().await?)
                    .await
                },
            };
            let rows = match result {
                Ok(rows) => rows,
                Err(error) if is_missing_statistics_table(&error) => return Ok(Vec::new()),
                Err(error) => return Err(error.into()),
            };
            rows.into_iter()
                .map(|row| {
                    Ok(DuckLakeTag {
                        begin_snapshot: row.try_get(0)?,
                        end_snapshot: row.try_get(1)?,
                        key: row.try_get(2)?,
                        value: row.try_get(3)?,
                    })
                })
                .collect()
        })
    }

    fn get_view_id_by_name(
        &self,
        schema_id: i64,
        name: &str,
        snapshot_id: i64,
    ) -> Result<Option<i64>> {
        block_on(async {
            let result = sqlx::query(
                "SELECT view_id FROM ducklake_view
                 WHERE schema_id = ? AND view_name = ? AND ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)",
            )
            .bind(schema_id)
            .bind(name)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_optional(&mut *self.connection().await?)
            .await;
            match result {
                Ok(Some(row)) => Ok(Some(row.try_get(0)?)),
                Ok(None) => Ok(None),
                Err(error) if is_missing_statistics_table(&error) => Ok(None),
                Err(error) => Err(error.into()),
            }
        })
    }

    fn list_all_tables(&self, snapshot_id: i64) -> Result<Vec<TableWithSchema>> {
        block_on(async {
            let rows = sqlx::query(
                "SELECT s.schema_name, t.table_id, t.table_name, t.path, t.path_is_relative
                 FROM ducklake_schema s
                 JOIN ducklake_table t ON s.schema_id = t.schema_id
                 WHERE ? >= s.begin_snapshot
                   AND (? < s.end_snapshot OR s.end_snapshot IS NULL)
                   AND ? >= t.begin_snapshot
                   AND (? < t.end_snapshot OR t.end_snapshot IS NULL)
                 ORDER BY s.schema_name, t.table_name",
            )
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await?;

            rows.into_iter()
                .map(|row| {
                    let schema_name: String = row.try_get(0)?;
                    let table = TableMetadata {
                        table_id: row.try_get(1)?,
                        table_name: row.try_get(2)?,
                        path: row.try_get(3)?,
                        path_is_relative: row.try_get(4)?,
                    };
                    Ok(TableWithSchema {
                        schema_name,
                        table,
                    })
                })
                .collect()
        })
    }

    fn list_all_views(&self, snapshot_id: i64) -> Result<Vec<ViewWithSchema>> {
        block_on(async {
            if !self.schema_capabilities().await?.views {
                return Ok(Vec::new());
            }
            let rows = sqlx::query(
                "SELECT s.schema_name, v.view_id, v.schema_id, v.begin_snapshot, v.view_name,
                        v.dialect, v.sql, v.column_aliases
                 FROM ducklake_schema s
                 JOIN ducklake_view v ON s.schema_id = v.schema_id
                 WHERE ? >= s.begin_snapshot
                   AND (? < s.end_snapshot OR s.end_snapshot IS NULL)
                   AND ? >= v.begin_snapshot
                   AND (? < v.end_snapshot OR v.end_snapshot IS NULL)
                 ORDER BY s.schema_name, v.view_name",
            )
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await?;
            rows.into_iter()
                .map(|row| {
                    Ok(ViewWithSchema {
                        schema_name: row.try_get(0)?,
                        view: ViewMetadata {
                            view_id: row.try_get(1)?,
                            schema_id: row.try_get(2)?,
                            begin_snapshot: row.try_get(3)?,
                            view_name: row.try_get(4)?,
                            dialect: row.try_get(5)?,
                            sql: row.try_get(6)?,
                            column_aliases: row.try_get(7)?,
                        },
                    })
                })
                .collect()
        })
    }

    fn list_all_columns(&self, snapshot_id: i64) -> Result<Vec<ColumnWithTable>> {
        block_on(async {
            let rows = sqlx::query(
                "SELECT s.schema_name, t.table_name, t.table_id, c.column_id, c.column_name, c.column_type,
                        c.nulls_allowed, c.parent_column, c.initial_default, c.default_value,
                        c.default_value_type, c.default_value_dialect
                 FROM ducklake_schema s
                 JOIN ducklake_table t ON s.schema_id = t.schema_id
                 JOIN ducklake_column c ON t.table_id = c.table_id
                 WHERE ? >= s.begin_snapshot
                   AND (? < s.end_snapshot OR s.end_snapshot IS NULL)
                   AND ? >= t.begin_snapshot
                   AND (? < t.end_snapshot OR t.end_snapshot IS NULL)
                   AND ? >= c.begin_snapshot
                   AND (? < c.end_snapshot OR c.end_snapshot IS NULL)
                 ORDER BY s.schema_name, t.table_name, c.column_order",
            )
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await?;

            let raw: Result<Vec<(ColumnWithTable, Option<i64>)>> = rows
                .into_iter()
                .map(|row| {
                    let schema_name: String = row.try_get(0)?;
                    let table_name: String = row.try_get(1)?;
                    let table_id: i64 = row.try_get(2)?;
                    let nulls_allowed: Option<bool> = row.try_get(6)?;
                    let parent_column: Option<i64> = row.try_get(7)?;
                    let column = DuckLakeTableColumn::new(
                        row.try_get(3)?,
                        row.try_get(4)?,
                        row.try_get(5)?,
                        nulls_allowed.unwrap_or(true),
                    )
                    .with_defaults(
                        row.try_get(8)?,
                        row.try_get(9)?,
                        row.try_get(10)?,
                        row.try_get(11)?,
                    );
                    Ok((
                        ColumnWithTable {
                            schema_name,
                            table_name,
                            table_id,
                            column,
                        },
                        parent_column,
                    ))
                })
                .collect();
            reconstruct_columns_with_table(raw?)
        })
    }

    fn list_all_object_tags(&self, snapshot_id: i64) -> Result<Vec<ObjectTag>> {
        block_on(async {
            let result = sqlx::query(
                "SELECT object_id, begin_snapshot, end_snapshot, \"key\", value
                 FROM ducklake_tag
                 WHERE ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY object_id, \"key\"",
            )
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await;
            let rows = match result {
                Ok(rows) => rows,
                Err(error) if is_missing_statistics_table(&error) => return Ok(Vec::new()),
                Err(error) => return Err(error.into()),
            };
            rows.into_iter()
                .map(|row| {
                    Ok(ObjectTag {
                        object_type: None,
                        object_id: row.try_get(0)?,
                        tag: DuckLakeTag {
                            begin_snapshot: row.try_get(1)?,
                            end_snapshot: row.try_get(2)?,
                            key: row.try_get(3)?,
                            value: row.try_get(4)?,
                        },
                    })
                })
                .collect()
        })
    }

    fn list_all_column_tags(&self, snapshot_id: i64) -> Result<Vec<ColumnTag>> {
        block_on(async {
            let result = sqlx::query(
                "SELECT table_id, column_id, begin_snapshot, end_snapshot, \"key\", value
                 FROM ducklake_column_tag
                 WHERE ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY table_id, column_id, \"key\"",
            )
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await;
            let rows = match result {
                Ok(rows) => rows,
                Err(error) if is_missing_statistics_table(&error) => return Ok(Vec::new()),
                Err(error) => return Err(error.into()),
            };
            rows.into_iter()
                .map(|row| {
                    Ok(ColumnTag {
                        table_id: row.try_get(0)?,
                        column_id: row.try_get(1)?,
                        tag: DuckLakeTag {
                            begin_snapshot: row.try_get(2)?,
                            end_snapshot: row.try_get(3)?,
                            key: row.try_get(4)?,
                            value: row.try_get(5)?,
                        },
                    })
                })
                .collect()
        })
    }

    fn list_all_files(&self, snapshot_id: i64) -> Result<Vec<FileWithTable>> {
        block_on(async {
            let rows = sqlx::query(
                "SELECT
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
                ORDER BY s.schema_name, t.table_name, data.path",
            )
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await?;

            rows.into_iter()
                .map(|row| {
                    let data_file = DuckLakeFileData {
                        path: row.try_get(3)?,
                        path_is_relative: row.try_get(4)?,
                        file_size_bytes: row.try_get(5)?,
                        footer_size: row.try_get(6)?,
                        encryption_key: row.try_get(7)?,
                        mapping_id: None,
                    };

                    let delete_file = if row.try_get::<Option<i64>, _>(8)?.is_some() {
                        Some(DuckLakeFileData {
                            path: row.try_get(9)?,
                            path_is_relative: row.try_get(10)?,
                            file_size_bytes: row.try_get(11)?,
                            footer_size: row.try_get(12)?,
                            encryption_key: row.try_get(13)?,
                            mapping_id: None,
                        })
                    } else {
                        None
                    };

                    Ok(FileWithTable {
                        schema_name: row.try_get(0)?,
                        table_name: row.try_get(1)?,
                        file: DuckLakeTableFile {
                            data_file_id: row.try_get(2)?,
                            file: data_file,
                            delete_file_id: row.try_get(8)?,
                            delete_file,
                            row_id_start: None,
                            snapshot_id: None,
                            begin_snapshot: None,
                            schema_version: None,
                            partial_max: None,
                            max_row_count: row.try_get(14)?,
                            delete_count: None,
                            partition_id: None,
                            partition_values: Vec::new(),
                        },
                    })
                })
                .collect()
        })
    }

    fn get_data_files_added_between_snapshots(
        &self,
        table_id: i64,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<DataFileChange>> {
        block_on(async {
            // Older catalogs predate `partial_max`; degrade it to NULL there
            // (they cannot contain partial files), matching the probe pattern
            // used by the scan queries above.
            let pm = if self.schema_capabilities().await?.data_file_partial_max {
                "data.partial_max"
            } else {
                "NULL"
            };
            let rows = sqlx::query(AssertSqlSafe(format!(
                "SELECT
                    data.begin_snapshot,
                    data.path,
                    data.path_is_relative,
                    data.file_size_bytes,
                    data.footer_size,
                    data.encryption_key,
                    data.row_id_start,
                    {pm},
                    data.mapping_id,
                    data.data_file_id
                FROM ducklake_data_file AS data
                WHERE data.table_id = ?1
                  AND data.begin_snapshot <= ?3
                  AND (data.begin_snapshot >= ?2
                       OR ({pm} IS NOT NULL AND {pm} >= ?2))
                ORDER BY data.begin_snapshot"
            )))
            .bind(table_id)
            .bind(start_snapshot)
            .bind(end_snapshot)
            .fetch_all(&mut *self.connection().await?)
            .await?;

            rows.into_iter()
                .map(|row| {
                    Ok(DataFileChange {
                        begin_snapshot: row.try_get(0)?,
                        path: row.try_get(1)?,
                        path_is_relative: row.try_get(2)?,
                        file_size_bytes: row.try_get(3)?,
                        footer_size: row.try_get(4)?,
                        encryption_key: row.try_get(5)?,
                        row_id_start: row.try_get(6)?,
                        partial_max: row.try_get(7)?,
                        mapping_id: row.try_get(8)?,
                        data_file_id: row.try_get(9)?,
                    })
                })
                .collect()
        })
    }

    fn get_delete_files_added_between_snapshots(
        &self,
        table_id: i64,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<DeleteFileChange>> {
        block_on(async {
            // SQLite doesn't support LATERAL JOIN, so we use correlated subqueries instead
            // This query has two parts:
            // 1. Partial deletes: delete files that begin by the window's end
            // 2. Full file deletes: data files that were completely removed in the snapshot range
            //
            // Part 1 takes every delete file that begins by the window's end, as
            // official does: a delete file that records each row's deleting
            // snapshot (a flush's, dated at the earliest of them) can hold
            // in-window deletions though it begins before the window. The feed
            // windows its rows per row; a delete file without that column adds
            // nothing before its own begin_snapshot.
            let rows = sqlx::query(
                r#"
-- Part 1: Incremental deletes (delete file added)
SELECT
    data.path AS data_path,
    data.path_is_relative AS data_path_is_relative,
    data.file_size_bytes AS data_file_size,
    data.footer_size AS data_footer_size,
    data.row_id_start,
    data.record_count,
    data.mapping_id,

    cd.path AS current_delete_path,
    cd.path_is_relative AS current_delete_path_is_relative,
    cd.file_size_bytes AS current_delete_file_size,
    cd.footer_size AS current_delete_footer_size,

    -- Previous delete file (correlated subquery instead of LATERAL)
    (SELECT path FROM ducklake_delete_file pd
     WHERE pd.table_id = ?
       AND pd.data_file_id = cd.data_file_id
       AND pd.begin_snapshot < cd.begin_snapshot
     ORDER BY pd.begin_snapshot DESC LIMIT 1) AS prev_delete_path,
    (SELECT path_is_relative FROM ducklake_delete_file pd
     WHERE pd.table_id = ?
       AND pd.data_file_id = cd.data_file_id
       AND pd.begin_snapshot < cd.begin_snapshot
     ORDER BY pd.begin_snapshot DESC LIMIT 1) AS prev_delete_path_is_relative,
    (SELECT file_size_bytes FROM ducklake_delete_file pd
     WHERE pd.table_id = ?
       AND pd.data_file_id = cd.data_file_id
       AND pd.begin_snapshot < cd.begin_snapshot
     ORDER BY pd.begin_snapshot DESC LIMIT 1) AS prev_delete_file_size,
    (SELECT footer_size FROM ducklake_delete_file pd
     WHERE pd.table_id = ?
       AND pd.data_file_id = cd.data_file_id
       AND pd.begin_snapshot < cd.begin_snapshot
     ORDER BY pd.begin_snapshot DESC LIMIT 1) AS prev_delete_footer_size,

    cd.begin_snapshot AS snapshot_id,
    data.data_file_id
FROM ducklake_delete_file cd
JOIN ducklake_data_file data ON data.data_file_id = cd.data_file_id
WHERE cd.table_id = ?
  AND cd.begin_snapshot <= ?
  AND data.table_id = ?

UNION ALL

-- Part 2: Full file deletes (data file removed entirely)
SELECT
    data.path AS data_path,
    data.path_is_relative AS data_path_is_relative,
    data.file_size_bytes AS data_file_size,
    data.footer_size AS data_footer_size,
    data.row_id_start,
    data.record_count,
    data.mapping_id,

    NULL AS current_delete_path,
    NULL AS current_delete_path_is_relative,
    NULL AS current_delete_file_size,
    NULL AS current_delete_footer_size,

    -- Previous delete file
    (SELECT path FROM ducklake_delete_file pd
     WHERE pd.table_id = ?
       AND pd.data_file_id = data.data_file_id
       AND pd.begin_snapshot <= data.end_snapshot
     ORDER BY pd.begin_snapshot DESC LIMIT 1) AS prev_delete_path,
    (SELECT path_is_relative FROM ducklake_delete_file pd
     WHERE pd.table_id = ?
       AND pd.data_file_id = data.data_file_id
       AND pd.begin_snapshot <= data.end_snapshot
     ORDER BY pd.begin_snapshot DESC LIMIT 1) AS prev_delete_path_is_relative,
    (SELECT file_size_bytes FROM ducklake_delete_file pd
     WHERE pd.table_id = ?
       AND pd.data_file_id = data.data_file_id
       AND pd.begin_snapshot <= data.end_snapshot
     ORDER BY pd.begin_snapshot DESC LIMIT 1) AS prev_delete_file_size,
    (SELECT footer_size FROM ducklake_delete_file pd
     WHERE pd.table_id = ?
       AND pd.data_file_id = data.data_file_id
       AND pd.begin_snapshot <= data.end_snapshot
     ORDER BY pd.begin_snapshot DESC LIMIT 1) AS prev_delete_footer_size,

    data.end_snapshot AS snapshot_id,
    data.data_file_id
FROM ducklake_data_file data
WHERE data.table_id = ?
  AND data.end_snapshot >= ?
  AND data.end_snapshot <= ?
"#,
            )
            // Part 1 bindings: 4x table_id for prev subqueries, table_id for cd,
            // end, table_id for data
            .bind(table_id)
            .bind(table_id)
            .bind(table_id)
            .bind(table_id)
            .bind(table_id)
            .bind(end_snapshot)
            .bind(table_id)
            // Part 2 bindings: 4x table_id for prev subqueries, table_id for data, start, end
            .bind(table_id)
            .bind(table_id)
            .bind(table_id)
            .bind(table_id)
            .bind(table_id)
            .bind(start_snapshot)
            .bind(end_snapshot)
            .fetch_all(&mut *self.connection().await?)
            .await?;

            rows.into_iter()
                .map(|row| {
                    Ok(DeleteFileChange {
                        // data file
                        data_file_id: row.try_get(16)?,
                        data_file_path: row.try_get(0)?,
                        data_file_path_is_relative: row.try_get(1)?,
                        data_file_size_bytes: row.try_get(2)?,
                        data_file_footer_size: row.try_get(3)?,
                        data_row_id_start: row.try_get(4)?,
                        data_record_count: row.try_get(5)?,
                        data_mapping_id: row.try_get(6)?,

                        // current delete
                        current_delete_path: row.try_get(7)?,
                        current_delete_path_is_relative: row.try_get(8)?,
                        current_delete_file_size_bytes: row.try_get(9)?,
                        current_delete_footer_size: row.try_get(10)?,

                        // previous delete
                        previous_delete_path: row.try_get(11)?,
                        previous_delete_path_is_relative: row.try_get(12)?,
                        previous_delete_file_size_bytes: row.try_get(13)?,
                        previous_delete_footer_size: row.try_get(14)?,

                        // snapshot
                        snapshot_id: row.try_get(15)?,
                    })
                })
                .collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats_filter::lower_predicate;
    use arrow::datatypes::{Field, Schema, TimeUnit};
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{BinaryExpr, Column, lit};

    /// Lower `a < <value>` on a column of `data_type` whose `column_id` is 1.
    fn lower_one(data_type: DataType, value: ScalarValue) -> crate::stats_filter::StatsFilter {
        let column = Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
        let predicate =
            Arc::new(BinaryExpr::new(column, Operator::Lt, lit(value))) as Arc<dyn PhysicalExpr>;
        let schema = Schema::new(vec![Field::new("a", data_type, true)]);
        let columns = vec![DuckLakeTableColumn::new(1, "a".to_string(), "x".to_string(), true)];
        lower_predicate(&predicate, &schema, &columns).expect("lowered")
    }

    fn int32_column(column_id: i64) -> (Schema, Vec<DuckLakeTableColumn>) {
        (
            Schema::new(vec![Field::new("a", DataType::Int32, true)]),
            vec![DuckLakeTableColumn::new(column_id, "a".to_string(), "int32".to_string(), true)],
        )
    }

    /// The shape of `a > 5 AND a < 10` on an `INTEGER` column, as the listing
    /// query splices it. Both conjuncts read a bound and neither reads
    /// `null_count`, so the CTE also selects `value_count` for the guard.
    #[test]
    fn renders_a_two_conjunct_integer_filter() {
        let column = Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
        let predicate = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                Arc::clone(&column),
                Operator::Gt,
                lit(5i32),
            )),
            Operator::And,
            Arc::new(BinaryExpr::new(column, Operator::Lt, lit(10i32))),
        )) as Arc<dyn PhysicalExpr>;
        let (schema, columns) = int32_column(7);
        let filter = lower_predicate(&predicate, &schema, &columns).expect("lowered");
        let sql = stats_filter_sql(Some(&filter), 42, true).expect("rendered");
        println!("CTE:\n{}", sql.cte);
        println!("JOINS:{}", sql.joins);
        println!("CONDITIONS:{}", sql.conditions);

        // The CTE is materialized, so the round-trip guard below runs once per
        // file rather than once per comparison per file.
        assert!(
            sql.cte
                .starts_with("WITH col_7_stats AS MATERIALIZED (SELECT data_file_id, "),
            "{}",
            sql.cte
        );
        // A library below 3.35 gets the plain spelling; the modifier would be a
        // syntax error there and cost the whole narrowed listing.
        let plain = stats_filter_sql(Some(&filter), 42, false).expect("rendered");
        assert!(
            plain
                .cte
                .starts_with("WITH col_7_stats AS (SELECT data_file_id, "),
            "{}",
            plain.cte
        );
        // The raw stats, which the fail-open `IS NULL` disjuncts read, then one
        // column per conversion the condition needs.
        assert!(sql.cte.contains(
            "min_value, max_value, CASE WHEN value_count = 0 AND null_count = 0 THEN NULL \
             ELSE value_count END AS value_count"
        ));
        assert!(sql.cte.contains("WHERE column_id = 7 AND table_id = 42)"));
        assert!(
            sql.joins
                .contains("LEFT JOIN col_7_stats ON col_7_stats.data_file_id = data.data_file_id")
        );
        // Both bounds are read through the round-trip guard, which sits in the
        // CTE body over the unqualified column and is named once per file...
        assert!(
            sql.cte.contains(
                "CASE WHEN max_value = CAST(CAST(max_value AS INTEGER) AS TEXT) \
                 THEN CAST(max_value AS INTEGER) END AS max_value_1"
            ),
            "{}",
            sql.cte
        );
        // ...and the comparison reads that column, not the guard again.
        assert!(
            sql.conditions.contains("col_7_stats.max_value_1 > 5"),
            "{}",
            sql.conditions
        );
        assert!(!sql.conditions.contains("CAST("), "{}", sql.conditions);
        assert!(sql.conditions.trim_end().ends_with(") IS NOT FALSE"));
    }

    /// A float bound is read through the text check, and the whole condition
    /// sits behind the `contains_nan` gate: catalog bounds exclude NaN, and
    /// DataFusion orders a negative NaN below every value, so neither bound can
    /// be trusted while the NaN state is unknown or positive.
    #[test]
    fn renders_a_float_filter_behind_the_nan_gate() {
        let column = Arc::new(Column::new("f", 0)) as Arc<dyn PhysicalExpr>;
        let predicate =
            Arc::new(BinaryExpr::new(column, Operator::Lt, lit(5.0f64))) as Arc<dyn PhysicalExpr>;
        let schema = Schema::new(vec![Field::new("f", DataType::Float64, true)]);
        let columns =
            vec![DuckLakeTableColumn::new(2, "f".to_string(), "double".to_string(), true)];
        let filter = lower_predicate(&predicate, &schema, &columns).expect("lowered");
        let sql = stats_filter_sql(Some(&filter), 1, true).expect("rendered");
        println!("CONDITIONS:{}", sql.conditions);
        assert!(sql.cte.contains(
            "min_value, CASE WHEN value_count = 0 AND null_count = 0 THEN NULL \
             ELSE value_count END AS value_count, contains_nan"
        ));
        assert!(
            sql.conditions
                .contains("(col_2_stats.contains_nan IS NULL OR col_2_stats.contains_nan <> 0)")
        );
        // The bound is only read as a number when the whole text is one, and
        // that test sits in the CTE body.
        assert!(
            sql.cte
                .contains("rtrim(ltrim(ltrim(min_value, '-'), '0123456789'), '0123456789') = '.'")
        );
        assert!(
            sql.cte
                .contains("THEN CAST(min_value AS REAL) END AS min_value_1"),
            "{}",
            sql.cte
        );
        assert!(
            sql.conditions.contains("col_2_stats.min_value_1 < 5e0"),
            "{}",
            sql.conditions
        );
    }

    /// An identity partition key narrows the listing without reading a single
    /// statistic, and the same conjunct goes inside the CTE body so the
    /// materialized statistics are not computed for files it already excludes.
    #[test]
    fn an_identity_partition_key_prefilters_the_listing() {
        use crate::partition::{PartitionSpec, PartitionSpecColumn, PartitionTransform};

        let column = Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
        let predicate =
            Arc::new(BinaryExpr::new(column, Operator::Eq, lit(5i32))) as Arc<dyn PhysicalExpr>;
        let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
        let columns = vec![DuckLakeTableColumn::new(7, "a".to_string(), "int32".to_string(), true)];
        let filter = lower_predicate(&predicate, &schema, &columns)
            .expect("lowered")
            .with_partition_prefilters(Some(&PartitionSpec {
                partition_id: 1,
                columns: vec![PartitionSpecColumn {
                    partition_key_index: 0,
                    column_id: 7,
                    transform: PartitionTransform::Identity,
                }],
                prune_safe: true,
            }));
        let sql = stats_filter_sql(Some(&filter), 42, true).expect("rendered");
        // Inside the CTE body, correlated to the statistics row's file.
        assert!(
            sql.cte.contains(
                "AND NOT EXISTS (SELECT 1 FROM ducklake_file_partition_value AS part_0_values \
                 WHERE part_0_values.table_id = 42 \
                 AND part_0_values.data_file_id = ducklake_file_column_stats.data_file_id"
            ),
            "{}",
            sql.cte
        );
        // And on the outer WHERE, correlated to the listed file. Both carry the
        // guards that keep a file the membership test cannot decide.
        assert!(
            sql.conditions.contains(
                "AND NOT EXISTS (SELECT 1 FROM ducklake_file_partition_value AS part_0_values \
                 WHERE part_0_values.table_id = 42 \
                 AND part_0_values.data_file_id = data.data_file_id \
                 AND part_0_values.partition_key_index = 0 \
                 AND part_0_values.partition_value IS NOT NULL \
                 AND part_0_values.partition_value COLLATE BINARY NOT IN ('5') \
                 AND part_0_values.partition_value \
                 = CAST(CAST(part_0_values.partition_value AS INTEGER) AS TEXT))"
            ),
            "{}",
            sql.conditions
        );
    }

    /// `sqlite_version()` is compared component-wise. Byte-wise it would read
    /// `3.9.0` as newer than `3.35.0` and emit a modifier that library rejects,
    /// which costs every catalog-side pruning rather than just the modifier.
    #[test]
    fn reads_the_sqlite_version_for_the_materialized_modifier() {
        assert!(sqlite_has_materialized_cte("3.46.1"));
        assert!(sqlite_has_materialized_cte("3.35.0"));
        assert!(sqlite_has_materialized_cte("4.0.0"));
        assert!(!sqlite_has_materialized_cte("3.34.1"));
        // RHEL 8 ships this one, and it sorts above "3.35" as text.
        assert!(!sqlite_has_materialized_cte("3.26.0"));
        assert!(!sqlite_has_materialized_cte("3.9.2"));
        // Anything unreadable declines, which costs speed and never rows.
        assert!(!sqlite_has_materialized_cte(""));
        assert!(!sqlite_has_materialized_cte("3"));
        assert!(!sqlite_has_materialized_cte("three.point.five"));
    }

    /// A `DECIMAL` comparison is declined outright, so the column contributes
    /// no CTE, no join and no condition at all.
    #[test]
    fn declines_decimal_comparisons() {
        let filter = lower_one(
            DataType::Decimal128(10, 2),
            ScalarValue::Decimal128(Some(1234), 10, 2),
        );
        assert!(stats_filter_sql(Some(&filter), 1, true).is_none());
    }

    /// A date is compared as text, behind a shape test that pins the stat to the
    /// same fixed-width encoding the constant is in.
    #[test]
    fn renders_a_date_filter_as_a_guarded_text_comparison() {
        // 19_723 days after the epoch is 2024-01-01.
        let filter = lower_one(DataType::Date32, ScalarValue::Date32(Some(19_723)));
        let sql = stats_filter_sql(Some(&filter), 1, true).expect("rendered");
        println!("CONDITIONS:{}", sql.conditions);
        assert!(
            sql.cte.contains(
                "CASE WHEN min_value GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]' \
                 THEN min_value END COLLATE BINARY AS min_value_1"
            ),
            "{}",
            sql.cte
        );
        assert!(
            sql.conditions
                .contains("col_1_stats.min_value_1 < '2024-01-01'"),
            "{}",
            sql.conditions
        );
    }

    /// A constant outside the canonical four-digit-year encoding is declined:
    /// its text would not order with four-digit years. `stats_encode` renders
    /// 4_000_000 days after the epoch as `12921-08-18` and 800_000 before it as
    /// `0222-09-04 (BC)`.
    #[test]
    fn declines_a_date_constant_outside_the_canonical_encoding() {
        for days in [4_000_000, -800_000] {
            let filter = lower_one(DataType::Date32, ScalarValue::Date32(Some(days)));
            assert!(
                stats_filter_sql(Some(&filter), 1, true).is_none(),
                "date at {days} days must not render"
            );
        }
    }

    /// A timestamp is compared as text too, fraction and all, and the UTC suffix
    /// `stats_encode` appends is part of the shape the stat must match.
    #[test]
    fn renders_timestamp_filters_with_and_without_a_zone() {
        let filter = lower_one(
            DataType::Timestamp(TimeUnit::Microsecond, None),
            ScalarValue::TimestampMicrosecond(Some(1_700_000_000_500_000), None),
        );
        let sql = stats_filter_sql(Some(&filter), 1, true).expect("rendered");
        println!("NAIVE:{}", sql.conditions);
        assert!(
            sql.conditions
                .contains("col_1_stats.min_value_1 < '2023-11-14 22:13:20.5'")
        );
        assert!(
            sql.cte.contains("OR (substr(min_value, 20) GLOB '.[0-9]*'"),
            "{}",
            sql.cte
        );

        let filter = lower_one(
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            ScalarValue::TimestampMicrosecond(Some(1_700_000_000_000_000), Some("UTC".into())),
        );
        let sql = stats_filter_sql(Some(&filter), 1, true).expect("rendered");
        println!("ZONED:{}", sql.conditions);
        assert!(
            sql.conditions
                .contains("col_1_stats.min_value_1 < '2023-11-14 22:13:20+00'")
        );
        assert!(
            sql.cte.contains(
                "min_value GLOB '*+00' AND substr(min_value, 1, length(min_value) - 3) GLOB"
            ),
            "{}",
            sql.cte
        );
    }

    /// The canonical-encoding tests above are only meaningful if the checks
    /// agree with what `stats_encode` actually writes.
    #[test]
    fn the_canonical_checks_accept_what_the_encoder_writes() {
        assert!(is_canonical_date("2024-01-01"));
        assert!(!is_canonical_date("+12921-08-18"));
        assert!(!is_canonical_date("-0221-09-04"));
        assert!(!is_canonical_date("2024-01-01 00:00:00"));

        assert!(is_canonical_timestamp("2023-11-14 22:13:20"));
        assert!(is_canonical_timestamp("2023-11-14 22:13:20.5"));
        assert!(is_canonical_timestamp("2023-11-14 22:13:20.123456"));
        // Equal to `.5` but ordered above it as text, so never admitted.
        assert!(!is_canonical_timestamp("2023-11-14 22:13:20.50"));
        assert!(!is_canonical_timestamp("2023-11-14 22:13:20."));
        assert!(!is_canonical_timestamp("2023-11-14 22:13:20+00"));
        assert!(!is_canonical_timestamp("2024-01-01"));

        assert!(is_canonical_timestamptz("2023-11-14 22:13:20+00"));
        assert!(is_canonical_timestamptz("2023-11-14 22:13:20.5+00"));
        // Another offset orders wrongly against `+00`, so it is not canonical.
        assert!(!is_canonical_timestamptz("2023-11-14 22:13:20+01"));
        assert!(!is_canonical_timestamptz("2023-11-14 22:13:20"));
    }
}
