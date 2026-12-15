//! PostgreSQL metadata provider for DuckLake catalogs.

use crate::Result;
use crate::catalog_read_transaction::{CatalogConnection, ReadTransaction, catalog_connection};
use crate::catalog_version::{
    CatalogState, Layout, MULTICATALOG_LAYOUT_VERSION_KEY, SINGLE_CATALOG, classify,
    require_readable,
};
use crate::inlined_filter::{
    InlinedDataScan, InlinedFilter, InlinedScanRead, InlinedSqlBind, InlinedSqlDialect,
    render_inlined_filter,
};
use crate::metadata_provider::{
    ColumnTag, ColumnWithTable, ConsistentRead, DataFileChange, DeleteFileChange,
    DuckLakeFileColumnStatistics, DuckLakeFileData, DuckLakeFileMetadata, DuckLakeInlinedData,
    DuckLakeInlinedDelete, DuckLakeNameMapping, DuckLakeNameMappingEntry, DuckLakeStatistics,
    DuckLakeTableColumn, DuckLakeTableColumnStatistics, DuckLakeTableField, DuckLakeTableFile,
    DuckLakeTableStatistics, DuckLakeTag, FileWithTable, InlinedDataBackend, InlinedTableLayout,
    MetadataProvider, MetadataSetting, ObjectTag, SchemaMetadata, SnapshotChangeMetadata,
    SnapshotMetadata, TableMetadata, TableWithSchema, TagTarget, ViewMetadata, ViewWithSchema,
    block_on, inlined_delete_table_name, inlined_text_projection, is_inlined_data_table,
    parse_inlined_rows_with_present, reconstruct_columns, reconstruct_columns_with_table,
    resolve_metadata_settings,
};
use crate::metadata_provider::{
    DuckLakeInlinedFileDeleteForFlush, DuckLakeInlinedFlushData, DuckLakeInlinedRows,
    INLINED_SYSTEM_SELECT_WIDTH, InlinedColumnMapping, InlinedCursorRequest,
    InlinedFileDeleteChange, InlinedFileDeleteRow, InlinedPageBound, InlinedPageTable,
    InlinedReadShape, InlinedRowSelection, InlinedRowsAfter, InlinedRowsCursor,
    InlinedVersionColumn, InlinedVersionLookup, SQL_NEXT_FILE_ID, SchemaVersionLedger,
    inlined_file_delete_change, inlined_file_deletes_between_sql,
    inlined_file_deletes_for_flush_sql, inlined_page_tables, inlined_version_columns_sql,
    inlined_version_snapshot_sql, next_table_file_id_sql,
};
use crate::metadata_provider::{MacroMetadata, MacroRow, assemble_macros};
use crate::partition::PartitionSpec;
use crate::sort::SortSpec;
use crate::stats_encode::{is_canonical_date, is_canonical_timestamp, is_canonical_timestamptz};
use crate::stats_filter::{
    RenderedColumnFilter, RenderedPartitionPrefilter, StatKind, StatsFilter, StatsLiteral,
    StatsSqlDialect, known_count_sql,
};
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use sqlx::AssertSqlSafe;
use sqlx::Row;
use sqlx::postgres::{PgConnection, PgPool, PgPoolOptions, PgRow, Postgres};
use sqlx::types::chrono::NaiveDateTime;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// Read `selection` of the inlined-data table `table` of `table_id` under
/// `columns`, each resolved by column id against the schema version the table
/// was written with. `None` when no row matches.
#[allow(clippy::too_many_arguments)]
async fn read_postgres_inlined_table(
    connection: &mut PgConnection,
    ledger: InlinedVersionLookup,
    table_id: i64,
    table: &str,
    columns: &[DuckLakeTableColumn],
    selection: InlinedRowSelection,
    filter: Option<&InlinedFilter>,
    shape: InlinedReadShape,
    page: Option<InlinedPageBound>,
) -> Result<Option<DuckLakeInlinedRows>> {
    let read = prepare_postgres_inlined_read(
        &mut *connection,
        ledger,
        table_id,
        table,
        columns,
        selection,
        filter,
        shape,
        page,
    )
    .await?;
    let rows = bind_inlined_values(sqlx::query(AssertSqlSafe(read.sql.as_str())), &read.binds)
        .fetch_all(&mut *connection)
        .await?;
    read.decoder.decode(&rows)
}

/// A read of one inlined-data table, prepared on a connection: the `SELECT`,
/// the values it binds in placeholder order, and how its rows decode.
struct PostgresInlinedRead {
    sql: String,
    binds: Vec<InlinedSqlBind>,
    decoder: PostgresInlinedDecoder,
}

/// How the rows of a [`PostgresInlinedRead`] decode.
struct PostgresInlinedDecoder {
    table: String,
    columns: Vec<DuckLakeTableColumn>,
    schema: SchemaRef,
    decode_schema: SchemaRef,
    decode_columns: Vec<DuckLakeTableColumn>,
    // Per column, whether it is a string stored as `BYTEA` and read as bytes.
    raw_strings: Vec<bool>,
    mapping: InlinedColumnMapping,
}

/// `query` with `binds` bound in order.
fn bind_inlined_values<'q>(
    mut query: sqlx::query::Query<'q, Postgres, sqlx::postgres::PgArguments>,
    binds: &[InlinedSqlBind],
) -> sqlx::query::Query<'q, Postgres, sqlx::postgres::PgArguments> {
    for bind in binds {
        query = match bind.clone() {
            InlinedSqlBind::Bool(value) => query.bind(value),
            InlinedSqlBind::I64(value) => query.bind(value),
            InlinedSqlBind::U64(value) => query.bind(value.to_string()),
            InlinedSqlBind::F64(value) => query.bind(value),
            InlinedSqlBind::Text(value) => query.bind(value),
            InlinedSqlBind::Bytes(value) => query.bind(value),
        };
    }
    query
}

/// Prepare the read of `selection` of the inlined-data table `table` (see
/// [`read_postgres_inlined_table`]), reading the table's layout and schema
/// version on `connection`.
#[allow(clippy::too_many_arguments)]
async fn prepare_postgres_inlined_read(
    connection: &mut PgConnection,
    ledger: InlinedVersionLookup,
    table_id: i64,
    table: &str,
    columns: &[DuckLakeTableColumn],
    selection: InlinedRowSelection,
    filter: Option<&InlinedFilter>,
    shape: InlinedReadShape,
    page: Option<InlinedPageBound>,
) -> Result<PostgresInlinedRead> {
    let schema: SchemaRef = Arc::new(crate::types::build_arrow_schema(columns)?);
    let InlinedTableLayout {
        system,
        present,
        physical_types,
    } = inlined_table_layout(&mut *connection, table).await?;
    let version_columns: Vec<InlinedVersionColumn> = sqlx::query_as(AssertSqlSafe(
        inlined_version_columns_sql(table, ledger, "$1"),
    ))
    .bind(table_id)
    .fetch_all(&mut *connection)
    .await?;
    let mapping = InlinedColumnMapping::resolve(columns, &version_columns, &present)?;
    let decode_columns = mapping.decode_columns(columns);
    let decode_schema: SchemaRef = Arc::new(crate::types::build_arrow_schema(&decode_columns)?);

    let mut select_list = selection
        .system_select(&system)
        .iter()
        .map(|column| (*column).to_string())
        .collect::<Vec<_>>();
    // A string stored as `BYTEA` is read as its bytes: PostgreSQL text, which
    // a conversion would produce, cannot hold the NUL bytes it may contain.
    let raw_strings = columns
        .iter()
        .zip(schema.fields())
        .enumerate()
        .map(|(index, (_, field))| {
            matches!(
                field.data_type(),
                arrow::datatypes::DataType::Utf8
                    | arrow::datatypes::DataType::LargeUtf8
                    | arrow::datatypes::DataType::Utf8View
            ) && mapping.physical(index).is_some_and(|physical| {
                physical_types
                    .get(physical)
                    .is_some_and(|ty| ty.trim().eq_ignore_ascii_case("bytea"))
            })
        })
        .collect::<Vec<_>>();
    select_list.extend(columns.iter().zip(schema.fields()).enumerate().map(
        |(index, (column, field))| match mapping.physical(index) {
            None => "NULL::text".to_string(),
            Some(physical) if raw_strings[index] => quote_ident(physical),
            Some(physical) => inlined_text_projection(
                InlinedDataBackend::Postgres,
                column,
                field.data_type(),
                &quote_ident(physical),
                physical_types.get(physical).map(String::as_str),
            ),
        },
    ));
    let rendered = filter.and_then(|filter| {
        let (filter, filter_schema) = mapping.physical_filter(columns, &schema, filter)?;
        render_inlined_filter(
            &filter,
            InlinedSqlDialect::Postgres,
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
            // The page's placeholders follow the selection's and the filter's.
            let keyset = match page.after {
                Some((snapshot, row_id)) => {
                    let next = binds.len() + 1;
                    binds.extend([InlinedSqlBind::I64(snapshot), InlinedSqlBind::I64(row_id)]);
                    page.predicate(
                        &system,
                        selection,
                        &format!("${next}"),
                        &format!("${}", next + 1),
                    )
                },
                None => String::new(),
            };
            let limit = match page.limit_value() {
                Some(limit) => {
                    binds.push(InlinedSqlBind::I64(limit));
                    format!(" LIMIT ${}", binds.len())
                },
                None => String::new(),
            };
            (keyset, page.order_by(&system, selection), limit)
        },
        None => (
            String::new(),
            shape.order_by(&system, selection),
            String::new(),
        ),
    };
    let sql = format!(
        "SELECT {} FROM {} WHERE {}{pushed}{keyset} ORDER BY {order_by}{limit}",
        select_list.join(", "),
        quote_ident(table),
        selection.predicate(&system, "$1", "$2"),
    );
    Ok(PostgresInlinedRead {
        sql,
        binds,
        decoder: PostgresInlinedDecoder {
            table: table.to_string(),
            columns: columns.to_vec(),
            schema,
            decode_schema,
            decode_columns,
            raw_strings,
            mapping,
        },
    })
}

impl PostgresInlinedDecoder {
    /// The row versions `rows` hold; `None` when there are none.
    fn decode(&self, rows: &[PgRow]) -> Result<Option<DuckLakeInlinedRows>> {
        if rows.is_empty() {
            return Ok(None);
        }
        let Self {
            table,
            columns,
            schema,
            decode_schema,
            decode_columns,
            raw_strings,
            mapping,
        } = self;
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
        let values = rows
            .iter()
            .map(|row| {
                (0..columns.len())
                    .map(|index| {
                        let at = index + INLINED_SYSTEM_SELECT_WIDTH;
                        if raw_strings[index] {
                            row.try_get::<Option<Vec<u8>>, _>(at)?
                                .map(|bytes| {
                                    String::from_utf8(bytes).map_err(|error| {
                                        crate::DuckLakeError::Internal(format!(
                                            "inlined string in {table} is not UTF-8: {error}"
                                        ))
                                    })
                                })
                                .transpose()
                        } else {
                            Ok(row.try_get::<Option<String>, _>(at)?)
                        }
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(DuckLakeInlinedRows {
            table_name: table.clone(),
            row_ids,
            snapshots,
            end_snapshots,
            batch: mapping.adapt(
                parse_inlined_rows_with_present(
                    Arc::clone(decode_schema),
                    decode_columns,
                    values,
                    Some(&mapping.present(columns)),
                )?,
                Arc::clone(schema),
                columns,
            )?,
            next_file_id: None,
        }))
    }
}

/// Names each server-side cursor a [`PostgresInlinedRowsCursor`] declares,
/// unique within any transaction.
static NEXT_INLINED_CURSOR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A change feed's inlined row versions after a position, streamed inside a
/// pinned read (see `MetadataProvider::pin_consistent_read`): one
/// server-side cursor per physical inlined-data table, in name order, each
/// declared over the table's whole remaining selection
/// (`DECLARE ... NO SCROLL CURSOR`) and fetched a page at a time
/// (`FETCH FORWARD`). Each table's query therefore runs once however many
/// pages it spans, where a keyset query per page would scan and sort the
/// unindexed table once a page. The server holds what the cursor has not yet
/// returned; the transaction's end closes it.
pub(crate) struct PostgresInlinedRowsCursor {
    read: Arc<ReadTransaction<Postgres>>,
    ledger: InlinedVersionLookup,
    catalog_id: Option<i64>,
    request: InlinedCursorRequest,
    // The tables left to read, listed when the first page is read.
    tables: Option<std::collections::VecDeque<InlinedPageTable<i64>>>,
    open: Option<OpenInlinedCursor>,
    done: bool,
}

/// The cursor of the table a [`PostgresInlinedRowsCursor`] is reading.
struct OpenInlinedCursor {
    name: String,
    next_file_id: i64,
    decoder: PostgresInlinedDecoder,
}

impl PostgresInlinedRowsCursor {
    /// The pages of `request` inside `read`, in the inlined tables registered
    /// for `catalog_id` (the single-catalog layout's when `None`).
    pub(crate) fn new(
        read: Arc<ReadTransaction<Postgres>>,
        ledger: InlinedVersionLookup,
        catalog_id: Option<i64>,
        request: InlinedCursorRequest,
    ) -> Self {
        Self {
            read,
            ledger,
            catalog_id,
            request,
            tables: None,
            open: None,
            done: false,
        }
    }

    async fn read_page(&mut self) -> Result<Vec<DuckLakeInlinedRows>> {
        let mut out = Vec::new();
        if self.done {
            return Ok(out);
        }
        let Some(mut connection) = self.read.connection().await else {
            return Err(crate::DuckLakeError::Internal(
                "the catalog read this change feed's inlined rows are read through has ended"
                    .to_string(),
            ));
        };
        let request = &self.request;
        if self.tables.is_none() {
            let tables = registered_inlined_tables_and_next_file_id_on(
                &mut connection,
                self.catalog_id,
                request.table_id,
            )
            .await?;
            self.tables = Some(inlined_page_tables(tables, Some(&request.after)).into());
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
                let read = prepare_postgres_inlined_read(
                    &mut connection,
                    self.ledger,
                    request.table_id,
                    &table,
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
                let declare = format!("DECLARE {name} NO SCROLL CURSOR FOR {}", read.sql);
                bind_inlined_values(
                    sqlx::query(AssertSqlSafe(declare.as_str())).persistent(false),
                    &read.binds,
                )
                .execute(&mut *connection)
                .await?;
                self.open = Some(OpenInlinedCursor {
                    name,
                    next_file_id,
                    decoder: read.decoder,
                });
            }
            let Some(open) = &self.open else {
                break;
            };
            let fetch = format!("FETCH FORWARD {remaining} FROM {}", open.name);
            let rows = sqlx::query(AssertSqlSafe(fetch.as_str()))
                .persistent(false)
                .fetch_all(&mut *connection)
                .await?;
            let fetched = rows.len();
            if let Some(mut page) = open.decoder.decode(&rows)? {
                page.next_file_id = Some(open.next_file_id);
                out.push(page);
            }
            if fetched < remaining {
                // The table is read to its end.
                let close = format!("CLOSE {}", open.name);
                sqlx::query(AssertSqlSafe(close.as_str()))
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

impl InlinedRowsCursor for PostgresInlinedRowsCursor {
    fn next_page(&mut self) -> Result<Vec<DuckLakeInlinedRows>> {
        block_on(self.read_page())
    }
}

/// The `ducklake_file_column_stats` rows of the data files `ids` of
/// `table_id`, read on `connection`, decoded by [`file_column_statistics_row`].
/// Shared with [`crate::multicatalog_provider`].
pub(crate) async fn file_column_statistics_on(
    connection: &mut PgConnection,
    table_id: i64,
    ids: &[i64],
) -> std::result::Result<Vec<PgRow>, sqlx::Error> {
    sqlx::query(
        "SELECT data_file_id, column_id, column_size_bytes, value_count, null_count,
                min_value, max_value, contains_nan
         FROM ducklake_file_column_stats
         WHERE table_id = $1 AND data_file_id = ANY($2)",
    )
    .bind(table_id)
    .bind(ids)
    .fetch_all(connection)
    .await
}

/// One row of [`file_column_statistics_on`].
pub(crate) fn file_column_statistics_row(row: &PgRow) -> Result<DuckLakeFileColumnStatistics> {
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
}

/// The statement that begins a consistent read's transaction on PostgreSQL.
pub(crate) const CONSISTENT_READ_BEGIN: &str = "BEGIN ISOLATION LEVEL REPEATABLE READ, READ ONLY";

/// Whether the server exports snapshots (`pg_export_snapshot`), as a
/// provider and its clones have found it: probed on a connection of the pool
/// of its own, outside every consistent read, before the first export.
///
/// An export runs inside the open read it pins, and a failed statement aborts
/// that transaction, so a server that cannot export (a database that speaks
/// the protocol without implementing the function, or a role it is revoked
/// from) would fail the query that only wanted the pin. The probe makes such a
/// server pin nothing instead. `pg_export_snapshot` cannot run in a
/// subtransaction, so a savepoint cannot guard the export itself.
#[derive(Debug, Default)]
pub(crate) struct SnapshotExportProbe(std::sync::atomic::AtomicU8);

impl SnapshotExportProbe {
    const UNKNOWN: u8 = 0;
    const SUPPORTED: u8 = 1;
    const UNSUPPORTED: u8 = 2;

    /// Whether the server behind `pool` exports snapshots, probing it until
    /// it answers. `false`, without remembering it, when the probe cannot run
    /// or its answer is not final: every connection the pool may hold is
    /// taken (the probe does not wait for an idle one, though it can wait
    /// briefly when it races another task for the pool's last free place and
    /// loses), the connection fails, or the export fails with an error other
    /// than the server lacking the function, the privilege or the feature.
    async fn supported(&self, pool: &PgPool) -> bool {
        match self.0.load(std::sync::atomic::Ordering::Acquire) {
            Self::SUPPORTED => return true,
            Self::UNSUPPORTED => return false,
            _ => {},
        }
        let mut connection = match pool.try_acquire() {
            Some(connection) => connection,
            None if pool.size() < pool.options().get_max_connections() => {
                match pool.acquire().await {
                    Ok(connection) => connection,
                    Err(_) => return false,
                }
            },
            None => return false,
        };
        if let Err(error) = sqlx::raw_sql(CONSISTENT_READ_BEGIN)
            .execute(&mut *connection)
            .await
        {
            tracing::debug!(%error, "cannot probe the catalog's snapshot export");
            connection.close_on_drop();
            return false;
        }
        let exported = sqlx::query_scalar::<_, String>("SELECT pg_export_snapshot()")
            .fetch_one(&mut *connection)
            .await;
        if sqlx::raw_sql("ROLLBACK")
            .execute(&mut *connection)
            .await
            .is_err()
        {
            connection.close_on_drop();
        }
        let state = match exported {
            Ok(_) => Self::SUPPORTED,
            // The server refused the export as a capability it lacks: it will
            // refuse it again. SQLSTATE `42883` undefined_function, `42501`
            // insufficient_privilege, `0A000` feature_not_supported.
            Err(sqlx::Error::Database(error))
                if matches!(error.code().as_deref(), Some("42883" | "42501" | "0A000")) =>
            {
                tracing::debug!(%error, "the catalog cannot export snapshots; feeds read every page at planning");
                Self::UNSUPPORTED
            },
            // Any other failure (a cancelled statement, a resource limit) may
            // pass: nothing is remembered, and the next probe tries again.
            Err(error) => {
                tracing::debug!(%error, "cannot probe the catalog's snapshot export");
                return false;
            },
        };
        let _ = self.0.compare_exchange(
            Self::UNKNOWN,
            state,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        );
        state == Self::SUPPORTED
    }
}

/// Begin a consistent read on a connection of `pool`'s own that sees exactly
/// the snapshot of the open transaction `exporting` is inside (see
/// [`MetadataProvider::pin_consistent_read`]): the snapshot is exported there
/// (`pg_export_snapshot`) and imported first thing in a new read-only
/// `REPEATABLE READ` transaction (`SET TRANSACTION SNAPSHOT`), as `pg_dump`
/// shares one snapshot among its workers. The new transaction takes only the
/// locks its reads take, as any read does.
///
/// `None`, with `exporting` untouched, when `probe` finds the server cannot
/// export a snapshot ([`SnapshotExportProbe`]). `None` as well when every
/// connection the pool may hold is taken (`ReadTransaction::try_begin`, which
/// does not wait for an idle one but can wait briefly when it loses a race
/// for the pool's last free place), or when the new transaction cannot begin
/// or import the snapshot, for example on a connection to another server; the
/// exporting transaction is unaffected. An export that fails all the same is
/// returned: it fails the exporting transaction.
pub(crate) async fn begin_read_at_snapshot_of(
    exporting: &mut PgConnection,
    pool: &PgPool,
    probe: &SnapshotExportProbe,
) -> Result<Option<ReadTransaction<Postgres>>> {
    if !probe.supported(pool).await {
        return Ok(None);
    }
    let snapshot: String = sqlx::query_scalar("SELECT pg_export_snapshot()")
        .fetch_one(&mut *exporting)
        .await?;
    // `SET TRANSACTION SNAPSHOT` takes no parameter, so the id, hex digits
    // and dashes, is written into the statement.
    if snapshot.is_empty() || !snapshot.chars().all(|c| c.is_ascii_hexdigit() || c == '-') {
        return Ok(None);
    }
    let Some(read) = ReadTransaction::try_begin(pool, &[CONSISTENT_READ_BEGIN]).await else {
        return Ok(None);
    };
    let imported = match read.connection().await {
        Some(mut connection) => sqlx::raw_sql(AssertSqlSafe(format!(
            "SET TRANSACTION SNAPSHOT '{snapshot}'"
        )))
        .execute(&mut *connection)
        .await
        .is_ok(),
        None => false,
    };
    // A read that did not import is dropped, which rolls it back and pools
    // its connection again.
    Ok(imported.then_some(read))
}

/// How a read pinned on `read` streams a change feed's inlined row versions
/// ([`PostgresInlinedRowsCursor`]), for the inlined tables registered for
/// `catalog_id`. `ledger` reads, when a cursor opens, how the catalog
/// records schema versions, or `None` when it has no inlined-data tables.
pub(crate) fn inlined_rows_cursor_opener(
    read: Arc<ReadTransaction<Postgres>>,
    catalog_id: Option<i64>,
    ledger: impl Fn() -> Result<Option<InlinedVersionLookup>> + Send + Sync + 'static,
) -> crate::metadata_provider::OpenInlinedRowsCursor {
    Arc::new(move |request| {
        let Some(ledger) = ledger()? else {
            return Ok(Box::new(crate::metadata_provider::NoInlinedRows));
        };
        Ok(Box::new(PostgresInlinedRowsCursor::new(
            Arc::clone(&read),
            ledger,
            catalog_id,
            request,
        )))
    })
}

fn is_missing_statistics_table(error: &sqlx::Error) -> bool {
    let message = error.to_string().to_ascii_lowercase();
    message.contains("does not exist") || message.contains("undefined table")
}

/// `result`, a read of an optional catalog table the capability probe found,
/// with a missing-table error read as `None` outside a transaction: the table
/// was dropped since the probe, and holds nothing to read.
///
/// Inside a transaction (`in_transaction`) every error is returned as it is.
/// PostgreSQL ends a transaction at its first failed statement, so no later
/// read could run, and a read the probe found possible fails only for a reason
/// the caller must see. A caller skips a table the probe found missing instead
/// of reading it, so no statement is sent that is expected to fail.
pub(crate) fn missing_table_as_none<T>(
    result: std::result::Result<T, sqlx::Error>,
    in_transaction: bool,
) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if !in_transaction && is_missing_statistics_table(&error) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// A `ducklake_schema` row, with the parent a DuckLake 1.1 catalog records
/// for a nested schema.
fn schema_row(row: &sqlx::postgres::PgRow) -> Result<crate::metadata_provider::SchemaRow> {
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
    E: sqlx::Executor<'e, Database = sqlx::Postgres>,
{
    let version: Option<String> = sqlx::query_scalar(
        "SELECT value FROM ducklake_metadata WHERE key = 'version' AND scope IS NULL",
    )
    .fetch_optional(executor)
    .await?;
    Ok(crate::metadata_provider::InlinedSystemColumns::for_catalog_version(version.as_deref()))
}

/// Read the physical columns of the inlined data table `table` in the current
/// schema.
pub(crate) async fn inlined_table_layout<'e, E>(
    executor: E,
    table: &str,
) -> Result<InlinedTableLayout>
where
    E: sqlx::Executor<'e, Database = sqlx::Postgres>,
{
    let columns = sqlx::query_as::<_, (String, String)>(
        "SELECT column_name::text, data_type::text FROM information_schema.columns
         WHERE table_schema = current_schema() AND table_name = $1
         ORDER BY ordinal_position",
    )
    .bind(table)
    .fetch_all(executor)
    .await?;
    InlinedTableLayout::from_columns(table, columns)
}

fn decode_view(row: &PgRow) -> Result<ViewMetadata> {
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

fn decode_table_file(row: &PgRow, snapshot_id: i64) -> Result<DuckLakeTableFile> {
    let delete_file_id: Option<i64> = row.try_get(8)?;
    let (delete_file, delete_count) = if delete_file_id.is_some() {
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
        file: DuckLakeFileData {
            path: row.try_get(1)?,
            path_is_relative: row.try_get(2)?,
            file_size_bytes: row.try_get(3)?,
            footer_size: row.try_get(4)?,
            encryption_key: row.try_get(5)?,
            mapping_id: row.try_get(19).unwrap_or(None),
        },
        delete_file_id,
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

fn decode_name_mapping_rows(
    requested_mapping_id: i64,
    rows: &[PgRow],
) -> Result<DuckLakeNameMapping> {
    let first = rows.first().ok_or_else(|| {
        crate::DuckLakeError::InvalidConfig(format!(
            "DuckLake name mapping {requested_mapping_id} does not exist"
        ))
    })?;
    let mut entries = Vec::new();
    for row in rows {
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
}

macro_rules! bind_repeat {
    ($query:expr, $value:expr, 1) => {
        $query.bind($value)
    };
    ($query:expr, $value:expr, 2) => {
        $query.bind($value).bind($value)
    };
    ($query:expr, $value:expr, 3) => {
        $query.bind($value).bind($value).bind($value)
    };
    ($query:expr, $value:expr, 4) => {
        $query.bind($value).bind($value).bind($value).bind($value)
    };
    ($query:expr, $value:expr, 6) => {
        $query
            .bind($value)
            .bind($value)
            .bind($value)
            .bind($value)
            .bind($value)
            .bind($value)
    };
    ($query:expr, $value:expr, 8) => {
        $query
            .bind($value)
            .bind($value)
            .bind($value)
            .bind($value)
            .bind($value)
            .bind($value)
            .bind($value)
            .bind($value)
    };
}

/// Optional catalog-schema capabilities probed before scan / CDC / inlined-data
/// queries.
///
/// Minimal / pre-v1.0 catalogs may lack the `partial_max` columns, the
/// `ducklake_schema_versions` ledger, and the inlined-data registry. Queries
/// degrade the corresponding projections to NULL or skip inlined-data reads
/// when a capability is absent.
#[derive(Debug, Clone, Copy)]
struct SchemaCapabilities {
    /// `ducklake_data_file.partial_max` exists.
    data_file_partial_max: bool,
    /// The `ducklake_schema_versions` table exists.
    schema_versions: bool,
    /// `ducklake_schema_versions.table_id` exists (DuckLake 0.4 on).
    schema_versions_table_id: bool,
    /// `ducklake_data_file.partition_id` exists.
    data_file_partition_id: bool,
    /// The `ducklake_inlined_data_tables` registry exists.
    inlined_data_tables: bool,
    /// The `ducklake_view` table exists.
    views: bool,
    /// The `ducklake_file_column_stats` table exists. A listing page carries
    /// each file's column statistics only when it does.
    file_column_stats: bool,
    /// The `ducklake_file_partition_value` table exists. A listing carries
    /// each file's partition values only when it does.
    file_partition_values: bool,
    /// The `ducklake_partition_info` and `ducklake_partition_column` tables
    /// exist. A table has a partition spec only when they do.
    partition_specs: bool,
    /// The `ducklake_sort_info` and `ducklake_sort_expression` tables exist
    /// (DuckLake 0.4 on). A table has a sort spec only when they do.
    sort_specs: bool,
    /// The `ducklake_table_stats` table exists.
    table_stats: bool,
    /// The `ducklake_table_column_stats` table exists.
    table_column_stats: bool,
    /// The `ducklake_tag` table exists.
    tags: bool,
    /// The `ducklake_column_tag` table exists.
    column_tags: bool,
    /// The server has `pg_input_is_valid` (PostgreSQL 16+), which
    /// [`PostgresStatsDialect`] needs for its exact `TRY_CAST` stand-in.
    ///
    /// A server capability rather than a catalog one, so no probe runs for it
    /// alone (see [`CapabilityMemo`]): a catalog whose capabilities are
    /// all known on an older server probes no more, and a stale `false` only
    /// costs pruning.
    soft_input_validation: bool,
    /// The server accepts `WITH ... AS MATERIALIZED` (PostgreSQL 12+), which
    /// [`PostgresStatsDialect`] declares the statistics CTE with.
    ///
    /// A server capability like `soft_input_validation`, and probed no more
    /// once the catalog's are known, for the same reason. A stale `false` costs
    /// only the time the narrowed listing takes.
    materialized_cte: bool,
}

impl SchemaCapabilities {
    /// The SQL that probes each capability, by bit (see [`Self::from_bits`]).
    const PROBES: [&'static str; CAPABILITY_BITS] = [
        "EXISTS (SELECT 1 FROM information_schema.columns
                 WHERE table_name = 'ducklake_data_file' AND column_name = 'partial_max')",
        "to_regclass('ducklake_schema_versions') IS NOT NULL",
        "EXISTS (SELECT 1 FROM information_schema.columns
                 WHERE table_name = 'ducklake_schema_versions' AND column_name = 'table_id')",
        "EXISTS (SELECT 1 FROM information_schema.columns
                 WHERE table_name = 'ducklake_data_file' AND column_name = 'partition_id')",
        "to_regclass('ducklake_inlined_data_tables') IS NOT NULL",
        "to_regclass('ducklake_view') IS NOT NULL",
        "to_regclass('ducklake_file_column_stats') IS NOT NULL",
        "to_regclass('ducklake_file_partition_value') IS NOT NULL",
        "to_regclass('ducklake_partition_info') IS NOT NULL
           AND to_regclass('ducklake_partition_column') IS NOT NULL",
        "to_regclass('ducklake_sort_info') IS NOT NULL
           AND to_regclass('ducklake_sort_expression') IS NOT NULL",
        "to_regclass('ducklake_table_stats') IS NOT NULL",
        "to_regclass('ducklake_table_column_stats') IS NOT NULL",
        "to_regclass('ducklake_tag') IS NOT NULL",
        "to_regclass('ducklake_column_tag') IS NOT NULL",
        "to_regprocedure('pg_input_is_valid(text,text)') IS NOT NULL",
        "current_setting('server_version_num')::int >= 120000",
    ];

    /// The capabilities whose bits `bits` sets, in the order of
    /// [`Self::PROBES`].
    fn from_bits(bits: u32) -> Self {
        let has = |bit: u32| bits & (1 << bit) != 0;
        Self {
            data_file_partial_max: has(0),
            schema_versions: has(1),
            schema_versions_table_id: has(2),
            data_file_partition_id: has(3),
            inlined_data_tables: has(4),
            views: has(5),
            file_column_stats: has(6),
            file_partition_values: has(7),
            partition_specs: has(8),
            sort_specs: has(9),
            table_stats: has(10),
            table_column_stats: has(11),
            tags: has(12),
            column_tags: has(13),
            soft_input_validation: has(14),
            materialized_cte: has(15),
        }
    }

    /// What the catalog's `ducklake_schema_versions` ledger records.
    fn ledger(&self) -> SchemaVersionLedger {
        schema_version_ledger(self.schema_versions, self.schema_versions_table_id)
    }
}

/// The ledger a catalog keeps, from whether `ducklake_schema_versions` and its
/// `table_id` column exist.
pub(crate) fn schema_version_ledger(exists: bool, per_table: bool) -> SchemaVersionLedger {
    match (exists, per_table) {
        (true, true) => SchemaVersionLedger::PerTable,
        (true, false) => SchemaVersionLedger::Global,
        (false, _) => SchemaVersionLedger::Absent,
    }
}

/// How many capabilities a PostgreSQL provider probes: the bits of a
/// [`CapabilityMemo`].
pub(crate) const CAPABILITY_BITS: usize = 16;

/// The bits of the server's capabilities, `pg_input_is_valid` and
/// `MATERIALIZED`, which come after the catalog's.
pub(crate) const CAPABILITY_SERVER_BITS: u32 = (1 << 14) | (1 << 15);

/// The capabilities a provider has found present, one bit each, shared across
/// the provider's clones.
///
/// DuckLake adds catalog tables and columns and never drops them, so each bit
/// found true is kept on its own, and a later probe checks only the bits not
/// yet found. A bit found false is probed again by the next call, so a catalog
/// upgraded meanwhile is picked up. Once every catalog bit is known, no probe
/// runs: a server capability found false then stays false (see
/// [`CAPABILITY_SERVER_BITS`]). Concurrent calls may each probe, which is
/// harmless: bits are only ever added.
#[derive(Debug, Default)]
pub(crate) struct CapabilityMemo(std::sync::atomic::AtomicU32);

impl CapabilityMemo {
    /// The bits found present so far.
    pub(crate) fn known(&self) -> u32 {
        self.0.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether every catalog capability is known present, so no probe runs.
    pub(crate) fn complete(&self) -> bool {
        Self::covers(self.known())
    }

    /// Whether `known`, bits read from the memo, holds every catalog
    /// capability. A caller that answers from `known` decides with this, so
    /// its answer and its decision come from one read of the memo.
    pub(crate) fn covers(known: u32) -> bool {
        let catalog = ((1u32 << CAPABILITY_BITS) - 1) & !CAPABILITY_SERVER_BITS;
        known & catalog == catalog
    }

    /// Probe, in one statement on `connection`, the capabilities `probes` lists
    /// by bit, skipping the bits in `skip`; keep the bits found present, and
    /// return them with `skip`'s.
    pub(crate) async fn probe(
        &self,
        connection: &mut PgConnection,
        probes: &[&str; CAPABILITY_BITS],
        skip: u32,
    ) -> std::result::Result<u32, sqlx::Error> {
        let unknown: Vec<usize> = (0..CAPABILITY_BITS)
            .filter(|bit| skip & (1 << bit) == 0)
            .collect();
        if unknown.is_empty() {
            return Ok(skip);
        }
        let sql = format!(
            "SELECT {}",
            unknown
                .iter()
                .map(|&bit| probes[bit])
                .collect::<Vec<_>>()
                .join(",\n       ")
        );
        let row = sqlx::query(AssertSqlSafe(sql))
            .fetch_one(connection)
            .await?;
        let mut found = 0;
        for (column, &bit) in unknown.iter().enumerate() {
            if row.try_get::<bool, _>(column)? {
                found |= 1 << bit;
            }
        }
        self.0.fetch_or(found, std::sync::atomic::Ordering::AcqRel);
        Ok(skip | found)
    }
}

/// Run one page of the data-file listing.
///
/// Returns the raw `sqlx::Error` so the caller can retry unfiltered when the
/// narrowed form of the query is what the catalog could not run. The bind order
/// is the listing query's, filtered or not: statistics literals are inlined by
/// [`crate::stats_filter`], so narrowing the query adds no parameter.
pub(crate) async fn fetch_data_file_page<'c, E>(
    executor: E,
    sql: &str,
    table_id: i64,
    snapshot_id: i64,
    after_data_file_id: i64,
    limit: i64,
) -> std::result::Result<Vec<PgRow>, sqlx::Error>
where
    E: sqlx::Executor<'c, Database = Postgres>,
{
    sqlx::query(AssertSqlSafe(sql))
        .bind(table_id)
        .bind(snapshot_id)
        .bind(snapshot_id)
        .bind(table_id)
        .bind(snapshot_id)
        .bind(snapshot_id)
        .bind(after_data_file_id)
        .bind(limit)
        .fetch_all(executor)
        .await
}

/// The registered inlined-data tables of `table_id`, read on `connection`.
///
/// Shared with [`crate::multicatalog_provider`], which runs it on a query's read
/// session. The caller checks first that the catalog has
/// `ducklake_inlined_data_tables`.
pub(crate) async fn registered_inlined_tables_on(
    connection: &mut PgConnection,
    table_id: i64,
) -> Result<Vec<String>> {
    let names: Vec<String> = sqlx::query_scalar(
        "SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id = $1",
    )
    .bind(table_id)
    .fetch_all(&mut *connection)
    .await?;
    Ok(names
        .into_iter()
        .filter(|name| is_inlined_data_table(name))
        .collect())
}

/// The catalog's next data file id for the files of `table_id`, as a scalar
/// subquery whose `$1` is `table_id` ([`DuckLakeInlinedRows::next_file_id`]).
/// The catalogs of a multicatalog store (`catalog_id`) commit in their own
/// orders while sharing the data file id sequence, so there it is read over
/// the table's own files, which only its catalog's commits add.
fn next_file_id_sql(catalog_id: Option<i64>) -> std::borrow::Cow<'static, str> {
    match catalog_id {
        None => SQL_NEXT_FILE_ID.into(),
        Some(_) => next_table_file_id_sql("$1").into(),
    }
}

/// The registered inlined-data tables of `table_id`, read on `connection`,
/// and the catalog's next data file id read in the same statement (see
/// [`next_file_id_sql`] for `catalog_id`).
///
/// The caller checks first that the catalog has
/// `ducklake_inlined_data_tables`.
pub(crate) async fn registered_inlined_tables_and_next_file_id_on(
    connection: &mut PgConnection,
    catalog_id: Option<i64>,
    table_id: i64,
) -> Result<Vec<(String, i64)>> {
    let tables: Vec<(String, i64)> = sqlx::query_as(AssertSqlSafe(format!(
        "SELECT table_name::text, {}
         FROM ducklake_inlined_data_tables WHERE table_id = $1",
        next_file_id_sql(catalog_id)
    )))
    .bind(table_id)
    .fetch_all(&mut *connection)
    .await?;
    Ok(tables
        .into_iter()
        .filter(|(name, _)| is_inlined_data_table(name))
        .collect())
}

/// Every inlined row of table `table_id` visible at `snapshot_id`, read on one
/// connection: the table's inlined-data tables from the registry, then each
/// one's rows. `filter`, when given, narrows the rows in SQL. Also returns the
/// snapshot through which the catalog holds no inlined row of `table_id`, if
/// it holds none (see [`MetadataProvider::scan_inlined_data_noting_absence`]),
/// and the catalog's next data file id, read with the registry.
///
/// `catalog_id` names the multicatalog catalog whose head bounds that
/// snapshot, and scopes the next file id ([`next_file_id_sql`]). `None` takes
/// the head of a single-catalog store.
///
/// Shared with [`crate::multicatalog_provider`], which runs it on a query's read
/// session. The caller checks first that the catalog has
/// `ducklake_inlined_data_tables`.
pub(crate) async fn scan_inlined_data_on(
    connection: &mut PgConnection,
    ledger: InlinedVersionLookup,
    catalog_id: Option<i64>,
    table_id: i64,
    snapshot_id: i64,
    columns: &[DuckLakeTableColumn],
    filter: Option<&InlinedFilter>,
) -> Result<InlinedScanRead> {
    // The head and the next file id are read in the same statement as the
    // registry, so all three describe one state of the catalog, which no row
    // read after it predates.
    let next_file_id = next_file_id_sql(catalog_id);
    let row = match catalog_id {
        None => sqlx::query(AssertSqlSafe(format!(
            "SELECT ARRAY(SELECT table_name::text FROM ducklake_inlined_data_tables
                          WHERE table_id = $1),
                    (SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_snapshot),
                    {next_file_id}"
        )))
        .bind(table_id),
        Some(catalog_id) => sqlx::query(AssertSqlSafe(format!(
            "SELECT ARRAY(SELECT table_name::text FROM ducklake_inlined_data_tables
                          WHERE table_id = $1),
                    (SELECT COALESCE(MAX(snapshot_id), 0)
                     FROM ducklake_catalog_snapshot_map
                     WHERE catalog_id = $2),
                    {next_file_id}"
        )))
        .bind(table_id)
        .bind(catalog_id),
    }
    .fetch_one(&mut *connection)
    .await?;
    let (registry, head, next_file_id): (Vec<String>, i64, i64) =
        (row.try_get(0)?, row.try_get(1)?, row.try_get(2)?);
    let through = snapshot_id.min(head);
    let mut batches = Vec::new();
    // `CREATE TABLE` and column changes register an inlined-data table before
    // it holds a row, so an empty registry is not the only answer to keep: a
    // registered table holding no row begun at or below `through` answers the
    // same. Commits to one catalog take their snapshots in commit order, each
    // above the last, so every row inserted after this read, into a registered
    // table or a newly registered one, begins above `head`.
    let mut absent = true;
    for table in registry.iter().filter(|table| is_inlined_data_table(table)) {
        if let Some(rows) = read_postgres_inlined_table(
            connection,
            ledger,
            table_id,
            table,
            columns,
            InlinedRowSelection::VisibleAt(snapshot_id),
            filter,
            InlinedReadShape::Scan,
            None,
        )
        .await?
        {
            absent = false;
            batches.push(rows.batch);
        } else if absent {
            // No row visible at `snapshot_id` under `filter`, but a row the
            // filter excludes, or one ended by then, can still be seen at an
            // earlier snapshot.
            absent = first_inlined_snapshot_on(connection, table, through)
                .await?
                .is_none();
        }
    }
    Ok(InlinedScanRead {
        scan: InlinedDataScan::from_batches(batches),
        absent_through: absent.then_some(through),
        next_file_id: Some(next_file_id),
    })
}

/// The inlined row versions of `table_id` that `selection` picks, one entry per
/// registered inlined-data table with rows, all read on `connection`, each with
/// the catalog's next data file id read with the registry (scoped by
/// `catalog_id` as [`next_file_id_sql`] says). See
/// [`MetadataProvider::read_inlined_rows`].
///
/// Shared with [`crate::multicatalog_provider`], which runs it on a query's read
/// session. The caller checks first that the catalog has
/// `ducklake_inlined_data_tables`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn read_inlined_rows_on(
    connection: &mut PgConnection,
    ledger: InlinedVersionLookup,
    catalog_id: Option<i64>,
    table_id: i64,
    columns: &[DuckLakeTableColumn],
    selection: InlinedRowSelection,
    filter: Option<&InlinedFilter>,
    shape: InlinedReadShape,
) -> Result<Vec<DuckLakeInlinedRows>> {
    let mut out = Vec::new();
    for (table, next_file_id) in
        registered_inlined_tables_and_next_file_id_on(connection, catalog_id, table_id).await?
    {
        if let Some(mut rows) = read_postgres_inlined_table(
            connection, ledger, table_id, &table, columns, selection, filter, shape, None,
        )
        .await?
        {
            rows.next_file_id = Some(next_file_id);
            out.push(rows);
        }
    }
    Ok(out)
}

/// One page of [`read_inlined_rows_on`]'s change-feed read, on `connection`.
/// See [`MetadataProvider::read_inlined_rows_page`].
///
/// Shared with [`crate::multicatalog_provider`]. The caller checks first that
/// the catalog has `ducklake_inlined_data_tables`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn read_inlined_rows_page_on(
    connection: &mut PgConnection,
    ledger: InlinedVersionLookup,
    catalog_id: Option<i64>,
    table_id: i64,
    columns: &[DuckLakeTableColumn],
    selection: InlinedRowSelection,
    filter: Option<&InlinedFilter>,
    after: Option<&InlinedRowsAfter>,
    limit: usize,
) -> Result<Vec<DuckLakeInlinedRows>> {
    let mut out = Vec::new();
    let mut remaining = limit;
    for (table, next_file_id, after) in inlined_page_tables(
        registered_inlined_tables_and_next_file_id_on(connection, catalog_id, table_id).await?,
        after,
    ) {
        if remaining == 0 {
            break;
        }
        if let Some(mut rows) = read_postgres_inlined_table(
            connection,
            ledger,
            table_id,
            &table,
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

/// The earliest begin snapshot at or below `snapshot_id` in the inlined-data
/// table `table`, read on `connection`; `None` when it holds no such row.
pub(crate) async fn first_inlined_snapshot_on(
    connection: &mut PgConnection,
    table: &str,
    snapshot_id: i64,
) -> Result<Option<i64>> {
    let system = inlined_table_layout(&mut *connection, table).await?.system;
    let sql = format!(
        "SELECT MIN({begin}) FROM {} WHERE {begin} <= $1",
        quote_ident(table),
        begin = system.begin_snapshot,
    );
    Ok(sqlx::query_scalar(AssertSqlSafe(sql))
        .bind(snapshot_id)
        .fetch_one(&mut *connection)
        .await?)
}

/// Whether `table`, an inlined-data table, holds a row visible at
/// `snapshot_id`, read on `connection`.
async fn inlined_rows_visible_on(
    connection: &mut PgConnection,
    table: &str,
    snapshot_id: i64,
) -> Result<bool> {
    let system = inlined_table_layout(&mut *connection, table).await?.system;
    let sql = format!(
        "SELECT EXISTS (SELECT 1 FROM {} WHERE {begin} <= $1 \
         AND ({end} IS NULL OR {end} > $1))",
        quote_ident(table),
        begin = system.begin_snapshot,
        end = system.end_snapshot,
    );
    Ok(sqlx::query_scalar(AssertSqlSafe(sql))
        .bind(snapshot_id)
        .fetch_one(&mut *connection)
        .await?)
}

/// The visible data files of `table_id` at `$2` whose value for key `$3` is
/// one of `$5`, and those not attributable to a value under spec `$4`, each
/// with the visible delete files of it rolled up
/// ([`PartitionCountFile`](crate::partition_counts::PartitionCountFile)).
///
/// `ducklake_file_partition_value` is read through its
/// `(table_id, partition_key_index)` index, so the statement reads one row
/// per file of the table in the catalog, not one per requested file. It is
/// not narrowed by value: `partition_value` is unbounded text, which the
/// crate keeps out of its indexes (see `idx_file_partition_value_table_key`).
const SQL_PARTITION_COUNT_FILES: &str = "WITH pv AS (
        SELECT data_file_id, COUNT(*) AS value_rows, MIN(partition_value) AS partition_value
        FROM ducklake_file_partition_value
        WHERE table_id = $1 AND partition_key_index = $3
        GROUP BY data_file_id),
    live AS (
        SELECT d.data_file_id, d.partition_id::bigint AS partition_id,
               COALESCE(pv.value_rows, 0)::bigint AS value_rows,
               CASE WHEN pv.value_rows = 1 THEN pv.partition_value END AS partition_value,
               d.record_count::bigint AS record_count, d.partial_max::bigint AS partial_max
        FROM ducklake_data_file AS d
        LEFT JOIN pv ON pv.data_file_id = d.data_file_id
        WHERE d.table_id = $1 AND d.begin_snapshot <= $2
          AND (d.end_snapshot IS NULL OR d.end_snapshot > $2))
    SELECT l.data_file_id, l.partition_id, l.value_rows, l.partition_value::text,
           l.record_count, l.partial_max,
           COUNT(f.delete_file_id)::bigint,
           CASE WHEN COUNT(f.delete_file_id) = 1 THEN MAX(f.delete_count) END::bigint,
           CASE WHEN COUNT(f.delete_file_id) = 1 THEN MAX(f.partial_max) END::bigint
    FROM live AS l
    LEFT JOIN ducklake_delete_file AS f
      ON f.data_file_id = l.data_file_id AND f.table_id = $1
     AND f.begin_snapshot <= $2 AND (f.end_snapshot IS NULL OR f.end_snapshot > $2)
    WHERE l.partition_value = ANY($5::text[]) OR l.value_rows <> 1
       OR l.partition_id IS DISTINCT FROM $4
    GROUP BY l.data_file_id, l.partition_id, l.value_rows, l.partition_value,
             l.record_count, l.partial_max";

/// The distinct non-NULL values the data files of `table_id` visible at `$2`
/// have for key `$3`
/// ([`PartitionCountFacts::stored_values`](crate::partition_counts::PartitionCountFacts::stored_values)).
const SQL_PARTITION_STORED_VALUES: &str = "SELECT DISTINCT v.partition_value::text
    FROM ducklake_file_partition_value AS v
    JOIN ducklake_data_file AS d
      ON d.data_file_id = v.data_file_id AND d.table_id = v.table_id
    WHERE v.table_id = $1 AND v.partition_key_index = $3
      AND v.partition_value IS NOT NULL
      AND d.begin_snapshot <= $2 AND (d.end_snapshot IS NULL OR d.end_snapshot > $2)";

/// [`MetadataProvider::get_partition_count_facts`], read on `connection`.
/// `None` when the catalog lacks a table or column the count needs.
pub(crate) async fn partition_count_facts_on(
    connection: &mut PgConnection,
    table_id: i64,
    snapshot_id: i64,
    partition_id: i64,
    partition_key_index: i32,
    values: &[String],
) -> Result<Option<crate::partition_counts::PartitionCountFacts>> {
    let (complete, registry, snapshot_exists): (bool, bool, bool) = sqlx::query_as(
        "SELECT to_regclass('ducklake_file_partition_value') IS NOT NULL
                AND (SELECT COUNT(*) FROM pg_attribute
                     WHERE NOT attisdropped
                       AND ((attrelid = to_regclass('ducklake_data_file')
                             AND attname IN ('partial_max', 'partition_id'))
                         OR (attrelid = to_regclass('ducklake_delete_file')
                             AND attname = 'partial_max'))) = 3,
                to_regclass('ducklake_inlined_data_tables') IS NOT NULL,
                EXISTS (SELECT 1 FROM ducklake_snapshot WHERE snapshot_id = $1)",
    )
    .bind(snapshot_id)
    .fetch_one(&mut *connection)
    .await?;
    if !complete {
        return Ok(None);
    }
    use crate::partition_counts::{PartitionCountFacts, PartitionCountFile};
    if !snapshot_exists {
        return Ok(Some(PartitionCountFacts::new(
            false,
            false,
            Vec::new(),
            Vec::new(),
        )));
    }
    let mut inlined_rows_visible = false;
    if registry {
        for table in registered_inlined_tables_on(connection, table_id).await? {
            if inlined_rows_visible_on(connection, &table, snapshot_id).await? {
                inlined_rows_visible = true;
                break;
            }
        }
    }
    let stored_values: Vec<String> = sqlx::query_scalar(SQL_PARTITION_STORED_VALUES)
        .bind(table_id)
        .bind(snapshot_id)
        .bind(i64::from(partition_key_index))
        .fetch_all(&mut *connection)
        .await?;
    let rows = sqlx::query(SQL_PARTITION_COUNT_FILES)
        .bind(table_id)
        .bind(snapshot_id)
        .bind(i64::from(partition_key_index))
        .bind(partition_id)
        .bind(values)
        .fetch_all(&mut *connection)
        .await?;
    let files = rows
        .iter()
        .map(|row| {
            Ok(PartitionCountFile::new(
                row.try_get(0)?,
                row.try_get(1)?,
                row.try_get(2)?,
                row.try_get(3)?,
                row.try_get(4)?,
                row.try_get(5)?,
            )
            .with_delete_files(row.try_get(6)?, row.try_get(7)?, row.try_get(8)?))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(PartitionCountFacts::new(
        true,
        inlined_rows_visible,
        stored_values,
        files,
    )))
}

/// The snapshot whose columns the inlined data table `table` holds, read on
/// `connection` ([`inlined_version_snapshot_sql`]). A flush reads the table
/// under the columns of that snapshot.
pub(crate) async fn inlined_version_snapshot_on(
    connection: &mut PgConnection,
    ledger: InlinedVersionLookup,
    table: &str,
) -> Result<Option<i64>> {
    Ok(sqlx::query_scalar(AssertSqlSafe(format!(
        "SELECT ({})::bigint",
        inlined_version_snapshot_sql(table, ledger)
    )))
    .fetch_one(&mut *connection)
    .await?)
}

/// The rows of `table`, an inlined-data table of `table_id`, written at or
/// below `snapshot_id`, for a flush, read on `connection`.
pub(crate) async fn inlined_table_for_flush_on(
    connection: &mut PgConnection,
    ledger: InlinedVersionLookup,
    table_id: i64,
    table: &str,
    columns: &[DuckLakeTableColumn],
    snapshot_id: i64,
) -> Result<Option<DuckLakeInlinedRows>> {
    read_postgres_inlined_table(
        connection,
        ledger,
        table_id,
        table,
        columns,
        InlinedRowSelection::WrittenUpTo(snapshot_id),
        None,
        InlinedReadShape::Flush,
        None,
    )
    .await
}

/// The inlined deletions of Parquet rows of `table_id` a flush at `snapshot_id`
/// writes out, with their data files and live delete files, read on
/// `connection`. A table without an inlined-deletion table has none: check
/// that it exists first. `in_transaction` says whether `connection` is inside
/// a transaction; outside one, a table gone since the check reads as `None`
/// (see [`missing_table_as_none`]).
pub(crate) async fn inlined_file_deletes_for_flush_on(
    connection: &mut PgConnection,
    in_transaction: bool,
    table_id: i64,
    snapshot_id: i64,
) -> Result<Option<Vec<DuckLakeInlinedFileDeleteForFlush>>> {
    let table = inlined_delete_table_name(table_id)?;
    let sql = format!(
        "{} ORDER BY del.file_id, del.row_id",
        inlined_file_deletes_for_flush_sql(&quote_ident(&table), |n| format!("${n}"))
    );
    let mut query = sqlx::query(AssertSqlSafe(sql));
    for _ in 0..crate::metadata_provider::INLINED_FILE_DELETES_FOR_FLUSH_PARAMS {
        query = query.bind(snapshot_id);
    }
    let Some(rows) = missing_table_as_none(query.fetch_all(connection).await, in_transaction)?
    else {
        return Ok(None);
    };
    rows.iter()
        .map(|row| {
            let mut data_file =
                DuckLakeFileData::new(row.try_get(3)?, row.try_get(4)?, row.try_get(5)?);
            data_file.encryption_key = row.try_get(6)?;
            let existing_delete = match row.try_get::<Option<i64>, _>(7)? {
                Some(id) => {
                    let mut file =
                        DuckLakeFileData::new(row.try_get(8)?, row.try_get(9)?, row.try_get(10)?);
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
        .collect::<Result<_>>()
        .map(Some)
}

/// The inlined deletions of Parquet rows of `table_id` committed after
/// `start_snapshot` and at or below `end_snapshot`, of the data files
/// `data_file_ids` only when given, read on `connection`. A table without an
/// inlined-deletion table has none: check that it exists first.
/// `in_transaction` says whether `connection` is inside a transaction;
/// outside one, a table gone since the check reads as `None` (see
/// [`missing_table_as_none`]).
pub(crate) async fn inlined_file_deletes_between_on(
    connection: &mut PgConnection,
    in_transaction: bool,
    table_id: i64,
    data_file_ids: Option<&[i64]>,
    start_snapshot: i64,
    end_snapshot: i64,
) -> Result<Option<Vec<InlinedFileDeleteChange>>> {
    let table = quote_ident(&inlined_delete_table_name(table_id)?);
    // The ids are bound as one array, so the statement stays one string.
    let file_ids = data_file_ids.map(|_| "= ANY($4::bigint[])");
    let sql = inlined_file_deletes_between_sql(&table, ["$1", "$2", "$3"], file_ids);
    let mut query = sqlx::query_as::<_, InlinedFileDeleteRow>(AssertSqlSafe(sql.as_str()))
        .bind(table_id)
        .bind(start_snapshot)
        .bind(end_snapshot);
    if let Some(ids) = data_file_ids {
        query = query.bind(ids);
    }
    let rows = query.fetch_all(connection).await;
    Ok(missing_table_as_none(rows, in_transaction)?
        .map(|rows| rows.into_iter().map(inlined_file_delete_change).collect()))
}

/// The begin snapshot of delete file `delete_file_id`, read on `connection`.
pub(crate) async fn delete_file_begin_snapshot_on(
    connection: &mut PgConnection,
    delete_file_id: i64,
) -> Result<Option<i64>> {
    Ok(sqlx::query_scalar(
        "SELECT begin_snapshot FROM ducklake_delete_file WHERE delete_file_id = $1",
    )
    .bind(delete_file_id)
    .fetch_optional(&mut *connection)
    .await?)
}

/// Statistics SQL for a catalog queried natively as PostgreSQL.
///
/// Shared with [`crate::multicatalog_provider`], which speaks the same dialect
/// to the same server, so the two readers cannot diverge.
///
/// PostgreSQL has no `TRY_CAST`, and a `CAST` of an unparseable stat aborts the
/// whole listing query. So a stat is cast only after it passes:
///
/// - on every server, a shape test ([`postgres_castable_pattern`]) that admits
///   only the text this crate and DuckDB write;
/// - on PostgreSQL 16+, also `pg_input_is_valid(text, type)`, which rejects a
///   value out of the type's range (an overflowing `numeric`).
///
/// Both are wrapped in a `CASE`, evaluated lazily, so the `CAST` never runs on a
/// rejected value. Date and timestamp stats are never cast: they are compared
/// as canonical text on every server
/// ([`postgres_canonical_temporal_pattern`]).
pub(crate) struct PostgresStatsDialect {
    /// `pg_input_is_valid` exists (PostgreSQL 16+).
    pub(crate) soft_input_validation: bool,
    /// The server accepts `WITH ... AS MATERIALIZED` (PostgreSQL 12+).
    pub(crate) materialized_cte: bool,
}

impl StatsSqlDialect for PostgresStatsDialect {
    /// From PostgreSQL 12 on, a CTE referenced once is inlined unless told
    /// otherwise, which pushes the `CASE` guard and the `CAST` below into the
    /// join condition, where they are re-evaluated once per comparison per
    /// file. 12 is also the release that introduced `AS MATERIALIZED`, and
    /// before it every CTE was an optimization fence — so an older server
    /// materializes this one regardless and the modifier is left off rather
    /// than sent to a parser that would reject it.
    fn cte_materialization(&self) -> &'static str {
        if self.materialized_cte {
            "MATERIALIZED "
        } else {
            ""
        }
    }

    /// Both sides are inspected, for different reasons.
    ///
    /// The validity test built below covers only the *stat*, which is a value
    /// read from a row. The constant is a different matter: it is spliced into
    /// the statement as a bare literal on the other side of the comparison, and
    /// PostgreSQL coerces that unknown-type literal to the cast target while
    /// *parsing*, before a single row is read. A constant the target's input
    /// function refuses is therefore a syntax-time error that aborts the entire
    /// listing query — it fires on `EXPLAIN` against an empty table. Only a
    /// temporal constant can do that, and a temporal comparison never reaches a
    /// cast: it is compared as text, gated on both sides by
    /// [`postgres_canonical_temporal_pattern`].
    ///
    /// Declining drops that one comparison and costs pruning. Emitting a
    /// constant PostgreSQL cannot read costs the scan.
    fn try_cast(&self, expr: &str, literal: &StatsLiteral, data_type: &DataType) -> Option<String> {
        if let Some(pattern) = postgres_canonical_temporal_pattern(data_type, literal.text()) {
            // Compared as text, not cast. PostgreSQL's temporal types hold
            // microseconds and *round* a longer fraction, which is monotonic but
            // not injective — two distinct nanosecond instants can land on one
            // microsecond, making a strict comparison that holds of the stored
            // values come back false. Casting also needs the input function,
            // which decides a calendar no pattern can, and which is only
            // interrogable through `pg_input_is_valid` on PostgreSQL 16 and
            // later.
            //
            // Text sidesteps all of it. The canonical encoding is
            // chronologically ordered byte-wise, so comparing the two strings
            // answers the same question a cast would, exactly, at full
            // precision, on every server version — and nothing is parsed, so an
            // impossible date cannot raise.
            let text = self.collate_binary(expr);
            return Some(format!("CASE WHEN {text} ~ '{pattern}' THEN {text} END"));
        }
        // Past the temporal branch every constant is a bare number or quoted
        // `true` / `false`, and no encoding of those aborts the statement while
        // PostgreSQL parses it — so from here only the stat needs vetting.
        let _ = literal;
        let target = postgres_cast_type(data_type)?;
        // The shape test is required on every server version. `pg_input_is_valid`
        // is not a substitute for it: it answers "can the input function read
        // this", and that function is deliberately permissive. It accepts
        // `today`, `now`, `epoch` and `infinity` for a date, `NaN` and
        // `Infinity` for a numeric, `nan` for a float, and `0x10` and `+5` for
        // an integer — none of which this crate or official DuckLake writes, and
        // each of which casts to a *value* that then prunes files. A stat of
        // `today` on a date column would make pruning depend on the wall clock.
        //
        // `COLLATE "C"` so the pattern's character ranges are ASCII and nothing
        // else, whatever the database's collation. Without it `[0-9]` is a
        // locale-dependent range, and a locale that widened it would feed the
        // `CAST` a digit its input function rejects.
        let pattern = postgres_castable_pattern(target)?;
        let shape = format!("({expr} COLLATE \"C\") ~ '{pattern}'");
        let guard = if self.soft_input_validation {
            // Shape proves the text is one this crate could have written;
            // `pg_input_is_valid` proves the value is in range. Neither is
            // redundant: the shape rejects `NaN` and `0x10`, which the input
            // function reads, and the input function rejects an overflowing
            // 300-digit numeric, which the shape admits.
            format!("{shape} AND pg_input_is_valid({expr}, '{target}')")
        } else {
            shape
        };
        Some(format!(
            "CASE WHEN {guard} THEN CAST({expr} AS {target}) END"
        ))
    }

    /// PostgreSQL compares `text` in the database's collation, which for any
    /// ICU or libc locale is neither byte-wise nor even a fixed order across
    /// servers. DataFusion compares `Utf8` byte-wise, so a raw stat comparison
    /// is forced into `C` — the one collation defined to be byte-wise.
    fn collate_binary(&self, expr: &str) -> String {
        format!("({expr} COLLATE \"C\")")
    }

    fn boolean_is_not_false(&self, expr: &str) -> String {
        format!("{expr} IS NULL OR {expr} <> false")
    }

    /// `^-?[0-9]+$` pins the character set, and the two `LIKE`s reject the
    /// leading zero and the `-0` the pattern still admits. Together they accept
    /// exactly `0` and `-?[1-9][0-9]*`.
    ///
    /// The pattern is deliberately unbounded where the statistics patterns above
    /// carry `{1,255}`, and that is a cost decision: on a 409,600-row
    /// `ducklake_file_partition_value` the whole listing is **roughly nine times
    /// faster** with this than with the same test written
    /// `^(0|-?[1-9][0-9]{0,254})$` (6.8 ms against 63 ms on that fixture),
    /// because a bounded quantifier forces the slow path in PostgreSQL's regex
    /// engine. There is nothing to bound here anyway:
    /// unlike a cast, a long run of digits cannot overflow a comparison that
    /// never happens — an over-long value simply is not one of the listed
    /// constants and refutes on its own text.
    ///
    /// `COLLATE "C"` on all three operands, not just the pattern match. It is
    /// what makes `[0-9]` ASCII and nothing else whatever the database's
    /// collation — a locale that widened the range would admit a digit
    /// PostgreSQL reads as a different value, or not at all — and on the two
    /// `LIKE`s it is what keeps the statement runnable: against a column of a
    /// nondeterministic collation, `LIKE` raises *"nondeterministic collations
    /// are not supported for LIKE"* on every server through 17, which costs the
    /// listing its entire statistics filter and not merely this pre-filter.
    /// Verified raising on 17.11 and fixed upstream in 18.6.
    ///
    /// Two things about the pattern must not change. `[0-9]` must never become
    /// `\d` or `[[:digit:]]`: both admit non-ASCII digits, which are spellings
    /// of nothing this crate wrote and must keep their file. And no `(?n)` flag
    /// may be added — newline-sensitive mode makes `$` match before a trailing
    /// newline, so `E'2\n'` and even `E'2\n3'` would pass and a file would be
    /// dropped for a value that is not the one it was compared against.
    fn canonical_integer_text(&self, expr: &str) -> Option<String> {
        let collated = self.collate_binary(expr);
        Some(format!(
            "{collated} ~ '^-?[0-9]+$' \
             AND {collated} NOT LIKE '0_%' AND {collated} NOT LIKE '-0%'"
        ))
    }
}

/// The PostgreSQL type a statistic is cast to for comparison against a constant
/// of `data_type`, or `None` when there is none that orders the constant's
/// values the way this engine does.
///
/// Arrow's `Display` is not SQL, so the mapping is written out. Declining a type
/// drops that one comparison, which costs pruning and never rows.
///
/// Every integer width and `DECIMAL` maps to `numeric`: it holds all of them,
/// compares exactly with the literal, and cannot overflow on a stat another
/// engine wrote, where a narrower type would decline it. Floats map to
/// `double precision`; a `FLOAT` constant is compared through its rounding
/// window (`stats_filter`, divergence 11). Other types have no canonical text
/// in [`crate::stats_encode::encode_scalar`], so no literal of them reaches here.
pub(crate) fn postgres_cast_type(data_type: &DataType) -> Option<&'static str> {
    Some(match data_type {
        DataType::Boolean => "boolean",
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Decimal128(_, _) => "numeric",
        DataType::Float16 | DataType::Float32 | DataType::Float64 => "double precision",
        _ => return None,
    })
}

/// A pattern that admits only text `CAST(... AS <target>)` is guaranteed to
/// accept. Every server version runs it. `None` declines the type.
///
/// Each pattern admits exactly the shapes [`crate::stats_encode`] (and DuckDB)
/// write, and rejects forms PostgreSQL would accept (`+5`, `nan`, hex
/// `numeric`, leading whitespace). A rejected stat yields `NULL` and the file
/// is kept, so strictness costs only pruning, while one case too loose aborts
/// the query. Digit counts are capped at 255, the largest repetition count
/// PostgreSQL's regex engine accepts:
///
/// - `numeric`: at most 255 digits on either side of the point, far below the
///   131072 at which input overflows.
/// - `double precision`: fixed-point within ±1e255 (and 1e-255 away from zero);
///   scientific notation with one leading digit and a two-digit exponent. Larger
///   magnitudes are declined rather than risk a `CAST` overflow. `inf` and
///   `-inf` are admitted, since stored bounds spell infinities that way;
///   [`crate::stats_filter`] never passes a non-finite constant.
///
/// Temporal types have no pattern: no regex decides a calendar (`2020-02-31`
/// matches and its `CAST` raises). Dates and timestamps are compared as text
/// instead ([`postgres_canonical_temporal_pattern`]).
pub(crate) fn postgres_castable_pattern(target: &str) -> Option<&'static str> {
    Some(match target {
        "boolean" => r"^(true|false|1|0)$",
        "numeric" => r"^-?[0-9]{1,255}(\.[0-9]{1,255})?$",
        // `inf` is a value this crate writes and PostgreSQL orders correctly.
        // `nan` is not: it parses, and comparing against it prunes a file whose
        // other rows may well match.
        "double precision" => {
            r"^-?(inf|[0-9]{1,255}(\.[0-9]{1,255})?|[0-9](\.[0-9]{1,255})?e[-+][0-9]{1,2})$"
        },
        _ => return None,
    })
}

/// The pattern gating a temporal stat compared as text, or `None` when this is
/// not a temporal type or the constant is not canonically encoded.
///
/// Both sides have to be in the one encoding whose byte order is chronological.
/// The constant is checked here in Rust; the returned pattern checks the stat in
/// SQL. A fraction ending in `0` is refused on both sides: as text `.50` sorts
/// above `.5` while naming the same instant.
fn postgres_canonical_temporal_pattern(
    data_type: &DataType,
    constant: &str,
) -> Option<&'static str> {
    const DATE: &str = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$";
    const TIMESTAMP: &str =
        r"^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}([.][0-9]*[1-9])?$";
    const TIMESTAMPTZ: &str =
        r"^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}([.][0-9]*[1-9])?[+]00$";

    match data_type {
        DataType::Date32 | DataType::Date64 if is_canonical_date(constant) => Some(DATE),
        DataType::Timestamp(_, None) if is_canonical_timestamp(constant) => Some(TIMESTAMP),
        DataType::Timestamp(_, Some(_)) if is_canonical_timestamptz(constant) => Some(TIMESTAMPTZ),
        _ => None,
    }
}

/// The three fragments that narrow a file listing by catalog statistics: the
/// `WITH` prefix, the joins that bring each column's stats in, and the extra
/// `WHERE` conjuncts. `None` when there is nothing to narrow by.
pub(crate) struct StatsFilterSql {
    pub(crate) with_prefix: String,
    pub(crate) joins: String,
    pub(crate) conditions: String,
}

/// Build the statistics fragments for `filters` as official DuckLake assembles
/// them: one CTE per column selecting only the stats its condition reads, one
/// `LEFT JOIN` on `data_file_id`, and the conditions ANDed onto the listing's
/// `WHERE`.
///
/// `partitions` adds a partition-value conjunct in two places: the outer
/// `WHERE`, which drops the files, and each CTE body, which stops the
/// materialized CTE converting statistics of files already dropped (the outer
/// conjunct cannot reach inside that optimization fence). The pre-filter rides
/// with the statistics conditions, so `None` means no narrowing at all and the
/// caller's unfiltered retry still covers everything this emits.
///
/// Every literal is inlined by [`crate::stats_filter`], so the listing query's
/// bind placeholders and `.bind()` chain are unchanged.
pub(crate) fn stats_filter_sql(
    table_id: i64,
    filters: &[RenderedColumnFilter],
    partitions: &[RenderedPartitionPrefilter],
) -> Option<StatsFilterSql> {
    if filters.is_empty() {
        return None;
    }
    let cte_partitions = partitions
        .iter()
        .map(|prefilter| {
            format!(
                "\n                       AND {}",
                prefilter.conjunct("ducklake_file_column_stats")
            )
        })
        .collect::<String>();
    let ctes = filters
        .iter()
        .map(|filter| {
            format!(
                "{alias} AS {materialization}(
                     SELECT data_file_id, {stats}
                     FROM ducklake_file_column_stats
                     WHERE column_id = {column_id} AND table_id = {table_id}{cte_partitions}
                 )",
                alias = filter.alias,
                materialization = filter.cte_materialization,
                stats = filter.select_list(),
                column_id = filter.column_id,
            )
        })
        .collect::<Vec<_>>()
        .join(",\n                 ");
    let joins = filters
        .iter()
        .map(|filter| {
            format!(
                "\n                 LEFT JOIN {alias} ON {alias}.data_file_id = data.data_file_id",
                alias = filter.alias
            )
        })
        .collect::<String>();
    // Each condition already carries its own fail-open guards — the no-stats-row
    // `data_file_id IS NULL`, the per-stat `IS NULL` disjuncts, and
    // `StatsSqlDialect::keep_when_unknown` for a comparison that lands on NULL
    // because a present stat would not parse. They are spliced verbatim.
    let conditions =
        filters
            .iter()
            .map(|filter| {
                format!(
                    "\n                   AND {condition}",
                    condition = filter.condition
                )
            })
            .chain(partitions.iter().map(|prefilter| {
                format!("\n                   AND {}", prefilter.conjunct("data"))
            }))
            .collect::<String>();
    Some(StatsFilterSql {
        with_prefix: format!("WITH {ctes}\n                 "),
        joins,
        conditions,
    })
}

/// What a provider knows about one table's inlined-deletion table,
/// `ducklake_inlined_delete_<table_id>`, which the table's first inlined
/// deletion creates.
///
/// Kept as official DuckLake keeps it (`CheckInlinedDeletionTableCache`). Once
/// it exists, only expiring a table no surviving snapshot sees, or dropping its
/// multicatalog catalog, drops it, and table ids are never reused, so "exists"
/// goes stale only for tables nothing reads. A read that finds it gone reads no
/// deletions, and the entry is forgotten.
///
/// "Absent" holds only for reads at or below the head at the time of the
/// check, since a later deletion commits above it. Unlike official, this crate
/// accepts snapshots above the head (e.g. `DuckLakeCatalog::with_snapshot`),
/// so absence is recorded up to the lower of the snapshot read and the head.
#[derive(Debug, Clone, Copy)]
enum InlinedDeletionTable {
    Exists,
    AbsentThrough(i64),
}

/// A provider's memo of [`InlinedDeletionTable`]s, by table id.
///
/// It lets a read of a table without inlined deletions skip the table instead
/// of reading a missing one, a statement that fails: inside a consistent read,
/// a failed statement ends the read's transaction.
#[derive(Debug, Default)]
pub(crate) struct InlinedDeletionTables(Mutex<HashMap<i64, InlinedDeletionTable>>);

impl InlinedDeletionTables {
    /// The memo, locked. It is never held across a catalog read.
    fn tables(&self) -> MutexGuard<'_, HashMap<i64, InlinedDeletionTable>> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Whether `table_id`'s inlined-deletion table exists for a read at
    /// `snapshot_id`, when the memo can tell.
    pub(crate) fn known(&self, table_id: i64, snapshot_id: i64) -> Option<bool> {
        match self.tables().get(&table_id).copied() {
            Some(InlinedDeletionTable::Exists) => Some(true),
            Some(InlinedDeletionTable::AbsentThrough(seen)) if snapshot_id <= seen => Some(false),
            _ => None,
        }
    }

    /// Record a check that found the table, or did not, for a read at
    /// `snapshot_id`, with the catalog's head read in the same statement.
    pub(crate) fn record(&self, table_id: i64, snapshot_id: i64, exists: bool, head: i64) {
        // Commits take their snapshots in commit order, each above the last,
        // so any deletion committed after the check has a snapshot above
        // `head`.
        let absent_through = snapshot_id.min(head);
        let mut tables = self.tables();
        let entry = tables
            .entry(table_id)
            .or_insert(InlinedDeletionTable::AbsentThrough(absent_through));
        *entry = match (*entry, exists) {
            // A read beside this one may already have seen the table.
            (_, true) | (InlinedDeletionTable::Exists, false) => InlinedDeletionTable::Exists,
            (InlinedDeletionTable::AbsentThrough(seen), false) => {
                InlinedDeletionTable::AbsentThrough(seen.max(absent_through))
            },
        };
    }

    /// Forget `table_id`'s table: a read found it gone.
    pub(crate) fn forget(&self, table_id: i64) {
        self.tables().remove(&table_id);
    }

    /// The rows of `read`, a read of `table_id`'s inlined-deletion table the
    /// memo found, or none when the table is gone. When it is gone, or the
    /// read failed, the memo forgets the table, so the next read asks again.
    pub(crate) fn rows_or_forget<T: Default>(
        &self,
        table_id: i64,
        read: Result<Option<T>>,
    ) -> Result<T> {
        match read {
            Ok(Some(rows)) => Ok(rows),
            read => {
                self.forget(table_id);
                read.map(|_| T::default())
            },
        }
    }
}

/// PostgreSQL-based metadata provider for DuckLake catalogs.
#[derive(Debug, Clone)]
pub struct PostgresMetadataProvider {
    pub pool: PgPool,
    // The optional-schema capabilities found present (see `CapabilityMemo`).
    // `Arc` so derived `Clone` shares the memo across provider clones.
    schema_capabilities: Arc<CapabilityMemo>,
    // Each table's inlined-deletion table, by table id, as far as this provider
    // has looked (see `InlinedDeletionTable`). Shared across clones.
    inlined_deletion_tables: Arc<InlinedDeletionTables>,
    // The consistent read every catalog read runs on, when this provider is
    // bound to one (see `MetadataProvider::begin_consistent_read`).
    read: Option<Arc<ReadTransaction<Postgres>>>,
    // Set once the catalog's layout version is found readable (see
    // `require_readable`). Shared across clones.
    readable: Arc<tokio::sync::OnceCell<()>>,
    // Whether the server exports snapshots, once probed (see
    // `SnapshotExportProbe`). Shared across clones.
    snapshot_export: Arc<SnapshotExportProbe>,
}

impl PostgresMetadataProvider {
    /// The inlined deletions of Parquet rows of `table_id` in the inclusive
    /// window, of the data files `data_file_ids` only when given.
    fn inlined_file_deletes(
        &self,
        table_id: i64,
        data_file_ids: Option<&[i64]>,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<InlinedFileDeleteChange>> {
        let table = inlined_delete_table_name(table_id)?;
        block_on(async {
            if !self
                .inlined_deletion_table_exists(table_id, &table, end_snapshot)
                .await?
            {
                return Ok(Vec::new());
            }
            let mut connection = self.connection().await?;
            let in_read = connection.in_read();
            let read = inlined_file_deletes_between_on(
                &mut connection,
                in_read,
                table_id,
                data_file_ids,
                start_snapshot,
                end_snapshot,
            )
            .await;
            self.inlined_deletion_tables.rows_or_forget(table_id, read)
        })
    }

    /// Creates a new provider for an existing DuckLake catalog.
    pub async fn new(connection_string: &str) -> Result<Self> {
        let url = connection_string.to_string();
        let pool = crate::metadata_provider::connect_on_catalog_runtime(async move {
            PgPoolOptions::new().max_connections(5).connect(&url).await
        })
        .await?;

        Ok(Self {
            pool,
            schema_capabilities: Arc::default(),
            snapshot_export: Arc::default(),
            inlined_deletion_tables: Arc::default(),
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
    pub fn from_pool(pool: PgPool) -> Self {
        Self {
            pool,
            schema_capabilities: Arc::default(),
            snapshot_export: Arc::default(),
            inlined_deletion_tables: Arc::default(),
            read: None,
            readable: Arc::default(),
        }
    }

    /// The connection for one catalog statement: the consistent read's while
    /// this provider is bound to an open one, else one from the pool. See
    /// [`catalog_connection`] for how long to hold it. The first refuses a
    /// catalog this release must not read.
    async fn connection(&self) -> Result<CatalogConnection<'_, Postgres>> {
        self.require_readable().await?;
        Ok(catalog_connection(self.read.as_deref(), &self.pool).await?)
    }

    /// Refuse a catalog this release must not read (see [`require_readable`]),
    /// reading its version rows on the pool once per provider and its clones.
    async fn require_readable(&self) -> Result<()> {
        self.readable
            .get_or_try_init(|| async {
                require_readable(&catalog_state(&self.pool, &SINGLE_CATALOG).await?)
            })
            .await?;
        Ok(())
    }

    /// Run `read`, a read of an optional catalog table, on the connection of
    /// [`Self::connection`] when the capability probe found the table
    /// (`present`), else `None` without a statement. See
    /// [`missing_table_as_none`] for a read that fails.
    async fn read_if_present<T>(
        &self,
        present: bool,
        read: impl AsyncFnOnce(&mut PgConnection) -> std::result::Result<T, sqlx::Error>,
    ) -> Result<Option<T>> {
        if !present {
            return Ok(None);
        }
        let mut connection = self.connection().await?;
        let in_read = connection.in_read();
        missing_table_as_none(read(&mut connection).await, in_read)
    }

    /// Whether `table_id`'s inlined-deletion table, named `table`, exists for a
    /// read at `snapshot_id`.
    ///
    /// The memo answers when it can (see `InlinedDeletionTable`). Otherwise
    /// `to_regclass` is asked. Unlike a read of a missing table, it raises no
    /// error, so reading a table without inlined deletions never issues a
    /// failing statement.
    async fn inlined_deletion_table_exists(
        &self,
        table_id: i64,
        table: &str,
        snapshot_id: i64,
    ) -> Result<bool> {
        if let Some(exists) = self.inlined_deletion_tables.known(table_id, snapshot_id) {
            return Ok(exists);
        }
        // `to_regclass` looks the name up in the catalog as it is now. Inside a
        // consistent read's `REPEATABLE READ` transaction, `MAX(snapshot_id)`
        // reads the transaction's snapshot, which can be older. Recording
        // `min(snapshot_id, head)` stays safe: a table the check misses is
        // created, if ever, by a commit after the check, whose snapshot is
        // above the head now and so above the transaction's head too. A table
        // the check finds is read at the transaction's snapshot, which shows
        // none of the deletions committed after it.
        let (exists, head): (bool, i64) = sqlx::query_as(
            "SELECT to_regclass($1) IS NOT NULL,
                    (SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_snapshot)",
        )
        .bind(table)
        .fetch_one(&mut *self.connection().await?)
        .await?;
        self.inlined_deletion_tables
            .record(table_id, snapshot_id, exists, head);
        Ok(exists)
    }

    /// The registered inlined-data tables of `table_id`; none on a catalog
    /// without the registry.
    async fn registered_inlined_tables(&self, table_id: i64) -> Result<Vec<String>> {
        if !self.schema_capabilities().await?.inlined_data_tables {
            return Ok(Vec::new());
        }
        let mut connection = self.connection().await?;
        registered_inlined_tables_on(&mut connection, table_id).await
    }

    /// Read the inlined row versions `selection` picks, one entry per physical
    /// inlined-data table with rows. See [`MetadataProvider::read_inlined_rows`].
    async fn read_inlined_rows_postgres(
        &self,
        table_id: i64,
        columns: &[DuckLakeTableColumn],
        selection: InlinedRowSelection,
        filter: Option<&InlinedFilter>,
        shape: InlinedReadShape,
    ) -> Result<Vec<DuckLakeInlinedRows>> {
        let caps = self.schema_capabilities().await?;
        if !caps.inlined_data_tables {
            return Ok(Vec::new());
        }
        let mut connection = self.connection().await?;
        read_inlined_rows_on(
            &mut connection,
            caps.ledger().into(),
            None,
            table_id,
            columns,
            selection,
            filter,
            shape,
        )
        .await
    }

    /// Whether the catalog has the `ducklake_inlined_data_tables` registry, from
    /// the capability probe every inlined read uses. A catalog created before data
    /// inlining lacks it.
    pub(crate) async fn has_inlined_data_registry(&self) -> Result<bool> {
        Ok(self.schema_capabilities().await?.inlined_data_tables)
    }

    /// Whether the schema-capability memo knows every catalog capability
    /// present, so no probe runs. Exposed for tests.
    #[doc(hidden)]
    pub fn schema_capabilities_cached(&self) -> bool {
        self.schema_capabilities.complete()
    }

    /// Returns the catalog's optional-schema capabilities: from the memo when
    /// it knows every catalog capability present, else from one probe of the
    /// capabilities it does not know (see [`CapabilityMemo`]).
    async fn schema_capabilities(&self) -> Result<SchemaCapabilities> {
        let known = self.schema_capabilities.known();
        if CapabilityMemo::covers(known) {
            return Ok(SchemaCapabilities::from_bits(known));
        }
        let bits = self
            .schema_capabilities
            .probe(
                &mut *self.connection().await?,
                &SchemaCapabilities::PROBES,
                known,
            )
            .await?;
        Ok(SchemaCapabilities::from_bits(bits))
    }

    /// One page of the visible file listing, optionally narrowed inside SQL by
    /// catalog statistics.
    ///
    /// Backs both [`MetadataProvider::get_table_file_metadata_page`] (`filter`
    /// `None`) and [`MetadataProvider::get_table_file_metadata_page_filtered`],
    /// so the paging contract is written once.
    fn file_metadata_page(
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
            let partition_id_expr = if caps.data_file_partition_id {
                "data.partition_id::bigint"
            } else {
                "NULL::bigint"
            };
            let partial_max_expr = if caps.data_file_partial_max {
                "data.partial_max::bigint"
            } else {
                "NULL::bigint"
            };
            let schema_version_expr = if caps.schema_versions {
                "(SELECT sv.schema_version::bigint
                  FROM ducklake_schema_versions sv
                  WHERE sv.table_id = data.table_id
                    AND sv.begin_snapshot <= data.begin_snapshot
                  ORDER BY sv.begin_snapshot DESC LIMIT 1)"
            } else {
                "NULL::bigint"
            };
            let dialect = PostgresStatsDialect {
                soft_input_validation: caps.soft_input_validation,
                materialized_cte: caps.materialized_cte,
            };
            // The narrowed query reads `ducklake_file_column_stats`, and its
            // partition pre-filters `ducklake_file_partition_value`. A catalog
            // without one lists unnarrowed by it.
            let rendered = filter
                .filter(|_| caps.file_column_stats)
                .and_then(|filter| filter.render(&dialect));
            let partitions = filter
                .filter(|_| caps.file_partition_values)
                .map(|filter| filter.render_partition_prefilters(&dialect, table_id))
                .unwrap_or_default();
            let stats_sql = rendered
                .as_deref()
                .and_then(|filters| stats_filter_sql(table_id, filters, &partitions));

            // The statistics conditions go inside the query, ahead of the
            // LIMIT, with the keyset ordering untouched. Filtering a page after
            // fetching it would break the cursor `FileMetadataPages` drives: a
            // page whose candidates all failed the filter would come back
            // empty, which ends the iteration and hides every matching file
            // beyond it.
            let listing_sql = |stats_sql: Option<&StatsFilterSql>| {
                let (with_prefix, joins, conditions) = stats_sql
                    .map(|sql| {
                        (
                            sql.with_prefix.as_str(),
                            sql.joins.as_str(),
                            sql.conditions.as_str(),
                        )
                    })
                    .unwrap_or_default();
                format!(
                    "{with_prefix}SELECT data.data_file_id, data.path, data.path_is_relative,
                        data.file_size_bytes, data.footer_size, data.encryption_key,
                        data.row_id_start, data.record_count,
                        del.delete_file_id, del.path, del.path_is_relative,
                        del.file_size_bytes, del.footer_size, del.encryption_key,
                        del.delete_count, data.begin_snapshot::bigint,
                        {partial_max_expr}, {schema_version_expr},
                        {partition_id_expr} AS data_partition_id,
                        data.mapping_id::bigint
                 FROM ducklake_data_file AS data
                 LEFT JOIN ducklake_delete_file AS del
                   ON data.data_file_id = del.data_file_id
                  AND del.table_id = $1
                  AND $2 >= del.begin_snapshot
                  AND ($3 < del.end_snapshot OR del.end_snapshot IS NULL){joins}
                 WHERE data.table_id = $4
                   AND $5 >= data.begin_snapshot
                   AND ($6 < data.end_snapshot OR data.end_snapshot IS NULL)
                   AND data.data_file_id > $7{conditions}
                 ORDER BY data.data_file_id
                 LIMIT $8"
                )
            };

            let after = after_data_file_id.unwrap_or(i64::MIN);
            let rows = {
                let mut connection = self.connection().await?;
                let in_read = connection.in_read();
                match fetch_data_file_page(
                    &mut *connection,
                    &listing_sql(stats_sql.as_ref()),
                    table_id,
                    snapshot_id,
                    after,
                    limit,
                )
                .await
                {
                    Ok(rows) => rows,
                    // The filter is advisory, so outside a consistent read a
                    // narrowed query the catalog cannot run (its stats provoke
                    // an error the dialect did not anticipate, or a table was
                    // dropped since the probe) lists the page again
                    // unnarrowed. Any error retries: the narrowed query is the
                    // only thing this arm adds, and listing every live file is
                    // always correct. The retry uses the same parameters, and a
                    // failure that is not the filter's fault surfaces from it.
                    // Inside a consistent read the error ended the read's
                    // transaction, where a retry would only fail again and hide
                    // it, so the error fails the read.
                    Err(error) if stats_sql.is_some() && !in_read => {
                        crate::metadata_provider::log_stats_filter_fallback(&error, table_id);
                        fetch_data_file_page(
                            &mut *connection,
                            &listing_sql(None),
                            table_id,
                            snapshot_id,
                            after,
                            limit,
                        )
                        .await?
                    },
                    Err(error) => return Err(error.into()),
                }
            };
            let files = rows
                .iter()
                .map(|row| decode_table_file(row, snapshot_id))
                .collect::<Result<Vec<_>>>()?;
            let Some(last_data_file_id) = files.last().map(|file| file.data_file_id) else {
                return Ok(Vec::new());
            };
            // A filtered page's ids are sparse within `(after, last]`, so the
            // two enrichment queries below are restricted to the ids actually
            // returned instead of to that whole range — otherwise a selective
            // filter would read the per-column stats of every file it just
            // pruned, which is the cost the filter exists to avoid.
            //
            // The ids are bound as one array parameter rather than spelled out
            // in the SQL. Inlining a page's worth of them gives every page a
            // distinct query string, and sqlx keys its per-connection
            // prepared-statement cache on that string: each page would pay a
            // Parse/Describe round trip and evict the other statements the
            // connection had cached. The listing query's own `$1..$8` are fixed
            // by `fetch_data_file_page` and untouched by this; the two
            // enrichment queries number their parameters independently.
            let page_ids: Option<Vec<i64>> = stats_sql
                .as_ref()
                .map(|_| files.iter().map(|file| file.data_file_id).collect());
            let page_id_filter = |column: &str, parameter: usize| {
                page_ids.as_ref().map_or_else(String::new, |_| {
                    format!("\n                   AND {column} = ANY(${parameter}::bigint[])")
                })
            };
            let value_count = known_count_sql("stats.", StatKind::ValueCount);
            let null_count = known_count_sql("stats.", StatKind::NullCount);
            let statistics_sql = format!(
                "SELECT stats.data_file_id, stats.column_id,
                        stats.column_size_bytes, {value_count}, {null_count},
                        stats.min_value, stats.max_value, stats.contains_nan
                 FROM ducklake_file_column_stats AS stats
                 INNER JOIN ducklake_data_file AS data
                   ON data.data_file_id = stats.data_file_id
                  AND data.table_id = stats.table_id
                 WHERE stats.table_id = $1
                   AND $2 >= data.begin_snapshot
                   AND ($3 < data.end_snapshot OR data.end_snapshot IS NULL)
                   AND stats.data_file_id > $4
                   AND stats.data_file_id <= $5{}
                 ORDER BY stats.data_file_id, stats.column_id",
                page_id_filter("stats.data_file_id", 6)
            );
            let mut statistics_query = sqlx::query(AssertSqlSafe(statistics_sql))
                .bind(table_id)
                .bind(snapshot_id)
                .bind(snapshot_id)
                .bind(after_data_file_id.unwrap_or(i64::MIN))
                .bind(last_data_file_id);
            if let Some(ids) = page_ids.as_deref() {
                statistics_query = statistics_query.bind(ids);
            }
            // A catalog without the table has no statistics.
            let statistics = self
                .read_if_present(caps.file_column_stats, async |connection| {
                    statistics_query.fetch_all(connection).await
                })
                .await?
                .unwrap_or_default()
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
                .collect::<Result<Vec<_>>>()?;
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
            let partition_values_sql = format!(
                "SELECT data_file_id, partition_key_index, partition_value
                 FROM ducklake_file_partition_value
                 WHERE table_id = $1 AND data_file_id > $2 AND data_file_id <= $3{}",
                page_id_filter("data_file_id", 4)
            );
            let mut partition_values_query = sqlx::query(AssertSqlSafe(partition_values_sql))
                .bind(table_id)
                .bind(after_data_file_id.unwrap_or(i64::MIN))
                .bind(last_data_file_id);
            if let Some(ids) = page_ids.as_deref() {
                partition_values_query = partition_values_query.bind(ids);
            }
            let partition_values = self
                .read_if_present(caps.file_partition_values, async |connection| {
                    partition_values_query.fetch_all(connection).await
                })
                .await?;
            for row in partition_values.unwrap_or_default() {
                let data_file_id: i64 = row.try_get(0)?;
                let key_index: i32 = i32::try_from(row.try_get::<i64, _>(1)?).unwrap_or(0);
                let value: Option<String> = row.try_get(2)?;
                values_by_file
                    .entry(data_file_id)
                    .or_default()
                    .push((key_index, value));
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
}

/// The state of the catalog or store behind `pool` from its version rows, for
/// `layout`; [`CatalogState::Absent`] when it has no `ducklake_metadata` table.
/// Both layouts are PostgreSQL databases, so one that records no layout
/// version, which an earlier release created, is told apart by
/// `ducklake_catalog`, which only the multicatalog layout has. So is one that
/// records only a DuckLake format: official DuckDB's catalog, or a
/// multicatalog store, which records its format too.
pub(crate) async fn catalog_state(pool: &PgPool, layout: &Layout) -> Result<CatalogState> {
    let read = sqlx::query_as(AssertSqlSafe(format!(
        "SELECT key, value FROM ducklake_metadata WHERE key IN {}",
        layout.sql_keys()
    )))
    .fetch_all(pool)
    .await;
    let rows: Vec<(String, String)> = match read {
        Ok(rows) => rows,
        // undefined_table
        Err(sqlx::Error::Database(error)) if error.code().as_deref() == Some("42P01") => {
            return Ok(CatalogState::Absent);
        },
        Err(error) => return Err(error.into()),
    };
    let multicatalog_store = async || -> Result<bool> {
        Ok(
            sqlx::query_scalar("SELECT to_regclass('ducklake_catalog') IS NOT NULL")
                .fetch_one(pool)
                .await?,
        )
    };
    let multicatalog_layout = layout.key == MULTICATALOG_LAYOUT_VERSION_KEY;
    match classify(&rows, layout)? {
        CatalogState::NeedsMigration(None) => {
            if multicatalog_store().await? == multicatalog_layout {
                Ok(CatalogState::NeedsMigration(None))
            } else {
                Ok(CatalogState::OtherLayout(layout.other_name))
            }
        },
        CatalogState::Official(format) => {
            match (multicatalog_store().await?, multicatalog_layout) {
                (true, true) => Ok(CatalogState::NeedsMigration(None)),
                (true, false) => Ok(CatalogState::OtherLayout(layout.other_name)),
                (false, _) => Ok(CatalogState::Official(format)),
            }
        },
        state => Ok(state),
    }
}

impl MetadataProvider for PostgresMetadataProvider {
    /// One pooled connection inside `BEGIN ISOLATION LEVEL REPEATABLE READ,
    /// READ ONLY`, whose snapshot the first read fixes.
    fn begin_consistent_read(&self) -> Result<Option<ConsistentRead>> {
        if self.read.as_ref().is_some_and(|read| read.is_open()) {
            return Ok(Some(ConsistentRead::within(Arc::new(self.clone()))));
        }
        block_on(self.require_readable())?;
        let read = Arc::new(block_on(ReadTransaction::begin(
            &self.pool,
            &[CONSISTENT_READ_BEGIN],
        ))?);
        let provider = Self {
            read: Some(Arc::clone(&read)),
            ..self.clone()
        };
        Ok(Some(ConsistentRead::new(Arc::new(provider), move || {
            Ok(block_on(read.commit())?)
        })))
    }

    /// A pooled connection inside a read-only `REPEATABLE READ` transaction
    /// that imports the snapshot of the open read (see
    /// `begin_read_at_snapshot_of`).
    fn pin_consistent_read(&self) -> Result<Option<ConsistentRead>> {
        let Some(read) = self.read.as_ref().filter(|read| read.is_open()) else {
            return Ok(None);
        };
        let pinned = block_on(async {
            let Some(mut connection) = read.connection().await else {
                return Ok(None);
            };
            begin_read_at_snapshot_of(&mut connection, &self.pool, &self.snapshot_export).await
        })?;
        let Some(pinned) = pinned else {
            return Ok(None);
        };
        let pinned = Arc::new(pinned);
        let provider = Self {
            read: Some(Arc::clone(&pinned)),
            ..self.clone()
        };
        let cursor = {
            let provider = provider.clone();
            inlined_rows_cursor_opener(Arc::clone(&pinned), None, move || {
                let caps = block_on(provider.schema_capabilities())?;
                Ok(caps.inlined_data_tables.then(|| caps.ledger().into()))
            })
        };
        Ok(Some(
            ConsistentRead::new(Arc::new(provider), move || Ok(block_on(pinned.commit())?))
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
                "SELECT COUNT(*) = 2 FROM information_schema.columns \
                 WHERE table_schema = current_schema() \
                 AND table_name = 'ducklake_metadata' \
                 AND column_name IN ('scope', 'scope_id')",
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
                "SELECT s.snapshot_id, s.snapshot_time, s.schema_version
                 FROM ducklake_snapshot s
                 ORDER BY s.snapshot_id",
            )
            .fetch_all(&mut *self.connection().await?)
            .await?;

            rows.into_iter()
                .map(|row| {
                    let snapshot_id: i64 = row.try_get(0)?;
                    // A catalog before layout version 3 stores a `TIMESTAMP`
                    // (UTC), a later one and official's a `TIMESTAMPTZ`: either
                    // is printed as its UTC instant.
                    let timestamp: Option<NaiveDateTime> = match row.try_get(1) {
                        Ok(timestamp) => timestamp,
                        Err(_) => row
                            .try_get::<Option<chrono::DateTime<chrono::Utc>>, _>(1)?
                            .map(|instant| instant.naive_utc()),
                    };
                    let timestamp_str = timestamp
                        .map(|ts: NaiveDateTime| ts.format("%Y-%m-%d %H:%M:%S%.6f").to_string());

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
                 WHERE snapshot_id >= $1 AND snapshot_id <= $2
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
                 WHERE snapshot.snapshot_id > $1 AND snapshot.snapshot_id <= $2
                   AND (changes.changes_made IS NULL OR changes.changes_made LIKE $3)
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
                        snapshot.snapshot_time::text AS snapshot_time,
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
                 WHERE (changes.commit_extra_info = $1
                        OR strpos(changes.commit_extra_info, $2) > 0)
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
                 WHERE $1 >= begin_snapshot AND ($2 < end_snapshot OR end_snapshot IS NULL)",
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
                 WHERE schema_id = $1
                   AND $2 >= begin_snapshot
                   AND ($3 < end_snapshot OR end_snapshot IS NULL)",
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
                 WHERE schema_id = $1
                   AND $2 >= begin_snapshot
                   AND ($3 < end_snapshot OR end_snapshot IS NULL)",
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
                "SELECT to_regclass('ducklake_macro') IS NOT NULL
                     AND to_regclass('ducklake_macro_impl') IS NOT NULL
                     AND to_regclass('ducklake_macro_parameters') IS NOT NULL",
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
                 WHERE m.schema_id = $1
                   AND $2 >= m.begin_snapshot
                   AND ($3 < m.end_snapshot OR m.end_snapshot IS NULL)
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
            let rows = sqlx::query(
                "SELECT column_id, column_name, column_type, nulls_allowed, parent_column,
                        initial_default, default_value, default_value_type, default_value_dialect
                 FROM ducklake_column
                 WHERE table_id = $1
                   AND $2 >= begin_snapshot
                   AND ($3 < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY column_order",
            )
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
                 WHERE table_id = $1
                   AND $2 >= begin_snapshot
                   AND ($3 < end_snapshot OR end_snapshot IS NULL)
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
            let rows = sqlx::query(
                "SELECT mapping.mapping_id, mapping.table_id, mapping.type,
                        name.column_id, name.source_name, name.target_field_id,
                        name.parent_column, name.is_partition
                 FROM ducklake_column_mapping AS mapping
                 JOIN ducklake_name_mapping AS name
                   ON name.mapping_id = mapping.mapping_id
                 WHERE mapping.mapping_id = $1
                 ORDER BY name.parent_column NULLS FIRST, name.column_id",
            )
            .bind(mapping_id)
            .fetch_all(&mut *self.connection().await?)
            .await?;
            decode_name_mapping_rows(mapping_id, &rows)
        })
    }

    fn get_table_files_for_select(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeTableFile>> {
        block_on(async {
            // Backward compatibility: minimal / pre-v1.0 catalogs may lack the
            // `partial_max` column and the `ducklake_schema_versions` ledger.
            // Detect both and degrade those projections to NULL so plain reads
            // still work (both are consumed only by compaction; `partial_max`
            // also by time-travel reads of partial files, which such catalogs
            // never contain).
            let caps = self.schema_capabilities().await?;
            let partial_max_expr = if caps.data_file_partial_max {
                "data.partial_max::bigint"
            } else {
                "NULL::bigint"
            };
            // A catalog predating partition support has no `partition_id` column;
            // such a catalog holds no partitioned files either, so NULL is exact.
            let partition_id_expr = if caps.data_file_partition_id {
                "data.partition_id::bigint"
            } else {
                "NULL::bigint"
            };
            let schema_version_expr = if caps.schema_versions {
                "(SELECT sv.schema_version::bigint
                  FROM ducklake_schema_versions sv
                  WHERE sv.table_id = data.table_id
                    AND sv.begin_snapshot <= data.begin_snapshot
                  ORDER BY sv.begin_snapshot DESC
                  LIMIT 1)"
            } else {
                "NULL::bigint"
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
                    data.begin_snapshot::bigint AS data_begin_snapshot,
                    {partial_max_expr} AS data_partial_max,
                    {schema_version_expr} AS data_schema_version,
                    {partition_id_expr} AS data_partition_id,
                    data.mapping_id::bigint AS data_mapping_id
                FROM ducklake_data_file AS data
                LEFT JOIN ducklake_delete_file AS del
                    ON data.data_file_id = del.data_file_id
                    AND del.table_id = $1
                    AND $2 >= del.begin_snapshot
                    AND ($3 < del.end_snapshot OR del.end_snapshot IS NULL)
                WHERE data.table_id = $4
                  AND $5 >= data.begin_snapshot
                  AND ($6 < data.end_snapshot OR data.end_snapshot IS NULL)"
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
            // predating partition support has no values to read.
            if let (Some(min), Some(max)) = (
                files.iter().map(|f| f.data_file_id).min(),
                files.iter().map(|f| f.data_file_id).max(),
            ) {
                let mut values_by_file: HashMap<i64, Vec<(i32, Option<String>)>> = HashMap::new();
                let rows = self
                    .read_if_present(caps.file_partition_values, async |connection| {
                        sqlx::query(
                            "SELECT data_file_id, partition_key_index, partition_value
                     FROM ducklake_file_partition_value
                     WHERE table_id = $1 AND data_file_id >= $2 AND data_file_id <= $3",
                        )
                        .bind(table_id)
                        .bind(min)
                        .bind(max)
                        .fetch_all(connection)
                        .await
                    })
                    .await?;
                for row in rows.unwrap_or_default() {
                    let data_file_id: i64 = row.try_get(0)?;
                    let key_index: i32 = i32::try_from(row.try_get::<i64, _>(1)?).unwrap_or(0);
                    let value: Option<String> = row.try_get(2)?;
                    values_by_file
                        .entry(data_file_id)
                        .or_default()
                        .push((key_index, value));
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
            let caps = self.schema_capabilities().await?;
            // Pruning is only safe with exactly one spec generation ever (see
            // PartitionSpec::prune_safe); the live spec is returned regardless so
            // the write path always targets the current generation.
            let generation_count: i64 = match self
                .read_if_present(caps.partition_specs, async |connection| {
                    sqlx::query_scalar(
                        "SELECT COUNT(*) FROM ducklake_partition_info WHERE table_id = $1",
                    )
                    .bind(table_id)
                    .fetch_one(connection)
                    .await
                })
                .await?
            {
                Some(count) => count,
                None => return Ok(None),
            };
            let prune_safe = generation_count == 1;
            let rows = match self
                .read_if_present(caps.partition_specs, async |connection| {
                    sqlx::query(
                        "SELECT pi.partition_id, pc.partition_key_index, pc.column_id, pc.transform
                 FROM ducklake_partition_info AS pi
                 JOIN ducklake_partition_column AS pc
                   ON pc.partition_id = pi.partition_id AND pc.table_id = pi.table_id
                 WHERE pi.table_id = $1
                   AND $2 >= pi.begin_snapshot
                   AND ($3 < pi.end_snapshot OR pi.end_snapshot IS NULL)
                 ORDER BY pc.partition_key_index",
                    )
                    .bind(table_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .fetch_all(connection)
                    .await
                })
                .await?
            {
                Some(rows) => rows,
                None => return Ok(None),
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
            let caps = self.schema_capabilities().await?;
            let rows = match self
                .read_if_present(caps.sort_specs, async |connection| {
                    sqlx::query(
                        "SELECT si.sort_id, se.sort_key_index, se.expression, se.dialect,
                        se.sort_direction, se.null_order
                 FROM ducklake_sort_info AS si
                 JOIN ducklake_sort_expression AS se
                   ON se.sort_id = si.sort_id AND se.table_id = si.table_id
                 WHERE si.table_id = $1
                   AND $2 >= si.begin_snapshot
                   AND ($3 < si.end_snapshot OR si.end_snapshot IS NULL)
                 ORDER BY se.sort_key_index",
                    )
                    .bind(table_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .fetch_all(connection)
                    .await
                })
                .await?
            {
                Some(rows) => rows,
                None => return Ok(None),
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
        self.file_metadata_page(table_id, snapshot_id, after_data_file_id, limit, None)
    }

    fn get_table_file_metadata_page_filtered(
        &self,
        table_id: i64,
        snapshot_id: i64,
        after_data_file_id: Option<i64>,
        limit: usize,
        filter: Option<&StatsFilter>,
    ) -> Result<Vec<DuckLakeFileMetadata>> {
        self.file_metadata_page(table_id, snapshot_id, after_data_file_id, limit, filter)
    }

    fn get_table_summary_statistics(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<DuckLakeStatistics> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let table = match self
                .read_if_present(caps.table_stats, async |connection| {
                    sqlx::query(
                        "SELECT record_count, file_size_bytes
                 FROM ducklake_table_stats WHERE table_id = $1",
                    )
                    .bind(table_id)
                    .fetch_optional(connection)
                    .await
                })
                .await?
            {
                Some(row) => row
                    .map(|row| {
                        Ok::<_, sqlx::Error>(DuckLakeTableStatistics {
                            record_count: row.try_get(0)?,
                            file_size_bytes: row.try_get(1)?,
                        })
                    })
                    .transpose()?,
                None => None,
            };
            let bounds_are_exact: bool = sqlx::query_scalar(
                "SELECT NOT EXISTS (
                     SELECT 1 FROM ducklake_delete_file
                     WHERE table_id = $1
                       AND $2 >= begin_snapshot
                       AND ($3 < end_snapshot OR end_snapshot IS NULL)
                 )",
            )
            .bind(table_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_one(&mut *self.connection().await?)
            .await?;
            let columns = match self
                .read_if_present(caps.table_column_stats, async |connection| {
                    sqlx::query(
                        "SELECT column_id, contains_null, min_value, max_value, contains_nan
                 FROM ducklake_table_column_stats WHERE table_id = $1",
                    )
                    .bind(table_id)
                    .fetch_all(connection)
                    .await
                })
                .await?
            {
                Some(rows) => rows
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
                None => Vec::new(),
            };
            Ok(DuckLakeStatistics {
                table,
                columns,
                files: Vec::new(),
            })
        })
    }

    fn get_data_file_column_statistics(
        &self,
        table_id: i64,
        data_file_ids: &[i64],
    ) -> Result<Vec<DuckLakeFileColumnStatistics>> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let mut out = Vec::new();
            for ids in data_file_ids.chunks(crate::metadata_provider::FILE_STATISTICS_ID_CHUNK) {
                let rows = self
                    .read_if_present(caps.file_column_stats, async |connection| {
                        file_column_statistics_on(connection, table_id, ids).await
                    })
                    .await?
                    .unwrap_or_default();
                for row in rows {
                    out.push(file_column_statistics_row(&row)?);
                }
            }
            Ok(out)
        })
    }

    fn get_table_statistics(&self, table_id: i64, snapshot_id: i64) -> Result<DuckLakeStatistics> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let table = match self
                .read_if_present(caps.table_stats, async |connection| {
                    sqlx::query(
                        "SELECT record_count, file_size_bytes
                 FROM ducklake_table_stats WHERE table_id = $1",
                    )
                    .bind(table_id)
                    .fetch_optional(connection)
                    .await
                })
                .await?
            {
                Some(row) => row
                    .map(|row| {
                        Ok::<_, sqlx::Error>(DuckLakeTableStatistics {
                            record_count: row.try_get(0)?,
                            file_size_bytes: row.try_get(1)?,
                        })
                    })
                    .transpose()?,
                None => None,
            };

            let columns = match self
                .read_if_present(caps.table_column_stats, async |connection| {
                    sqlx::query(
                        "SELECT column_id, contains_null, min_value, max_value, contains_nan
                 FROM ducklake_table_column_stats WHERE table_id = $1",
                    )
                    .bind(table_id)
                    .fetch_all(connection)
                    .await
                })
                .await?
            {
                Some(rows) => rows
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
                None => Vec::new(),
            };

            let files = match self
                .read_if_present(caps.file_column_stats, async |connection| {
                    sqlx::query(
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
                 WHERE stats.table_id = $1
                   AND $2 >= data.begin_snapshot
                   AND ($3 < data.end_snapshot OR data.end_snapshot IS NULL)",
                    )
                    .bind(table_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .fetch_all(connection)
                    .await
                })
                .await?
            {
                Some(rows) => rows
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
                None => Vec::new(),
            };

            Ok(DuckLakeStatistics {
                table,
                columns,
                files,
            })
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
        block_on(async {
            // No registry yet, so no inlined rows. Not an answer to keep: a
            // migration can add the registry, and a later commit inline rows.
            let caps = self.schema_capabilities().await?;
            if !caps.inlined_data_tables {
                return Ok(InlinedScanRead::default());
            }
            let mut connection = self.connection().await?;
            scan_inlined_data_on(
                &mut connection,
                caps.ledger().into(),
                None,
                table_id,
                snapshot_id,
                columns,
                filter,
            )
            .await
        })
    }

    fn get_inlined_data_with_row_ids(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
    ) -> Result<Vec<DuckLakeInlinedData>> {
        let rows = block_on(self.read_inlined_rows_postgres(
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
        block_on(self.read_inlined_rows_postgres(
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
        block_on(async {
            let caps = self.schema_capabilities().await?;
            if !caps.inlined_data_tables {
                return Ok(Vec::new());
            }
            let mut connection = self.connection().await?;
            read_inlined_rows_page_on(
                &mut connection,
                caps.ledger().into(),
                None,
                table_id,
                columns,
                selection,
                filter,
                after,
                limit,
            )
            .await
        })
    }

    fn oldest_inlined_row_snapshot(&self, table_id: i64, snapshot_id: i64) -> Result<Option<i64>> {
        let tables = block_on(self.registered_inlined_tables(table_id))?;
        let ledger: InlinedVersionLookup = block_on(self.schema_capabilities())?.ledger().into();
        block_on(async {
            let mut connection = self.connection().await?;
            let mut oldest: Option<i64> = None;
            for table in &tables {
                let first = first_inlined_snapshot_on(&mut connection, table, snapshot_id).await?;
                // As the flush, which skips a table whose schema version it
                // cannot resolve.
                if first.is_some()
                    && inlined_version_snapshot_on(&mut connection, ledger, table)
                        .await?
                        .is_some()
                {
                    oldest = oldest.into_iter().chain(first).min();
                }
            }
            Ok(oldest)
        })
    }

    fn get_inlined_data_for_flush(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeInlinedFlushData>> {
        let tables = block_on(self.registered_inlined_tables(table_id))?;
        let ledger: InlinedVersionLookup = block_on(self.schema_capabilities())?.ledger().into();
        let mut flushed = Vec::new();
        for table in tables {
            let version = block_on(async {
                let mut connection = self.connection().await?;
                if first_inlined_snapshot_on(&mut connection, &table, snapshot_id)
                    .await?
                    .is_none()
                {
                    return Ok(None);
                }
                inlined_version_snapshot_on(&mut connection, ledger, &table).await
            })?;
            let Some(version) = version else {
                continue;
            };
            let columns = self.get_table_structure(table_id, version)?;
            let rows = block_on(async {
                let mut connection = self.connection().await?;
                inlined_table_for_flush_on(
                    &mut connection,
                    ledger,
                    table_id,
                    &table,
                    &columns,
                    snapshot_id,
                )
                .await
            })?;
            if let Some(rows) = rows {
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
        let table = inlined_delete_table_name(table_id)?;
        block_on(async {
            if !self
                .inlined_deletion_table_exists(table_id, &table, snapshot_id)
                .await?
            {
                return Ok(Vec::new());
            }
            let mut connection = self.connection().await?;
            let in_read = connection.in_read();
            let read =
                inlined_file_deletes_for_flush_on(&mut connection, in_read, table_id, snapshot_id)
                    .await;
            self.inlined_deletion_tables.rows_or_forget(table_id, read)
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

    fn get_delete_file_begin_snapshot(&self, delete_file_id: i64) -> Result<Option<i64>> {
        block_on(async {
            let mut connection = self.connection().await?;
            delete_file_begin_snapshot_on(&mut connection, delete_file_id).await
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
            let mut connection = self.connection().await?;
            partition_count_facts_on(
                &mut connection,
                table_id,
                snapshot_id,
                partition_id,
                partition_key_index,
                values,
            )
            .await
        })
    }

    fn get_inlined_deletes(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeInlinedDelete>> {
        block_on(async {
            let table = inlined_delete_table_name(table_id)?;
            if !self
                .inlined_deletion_table_exists(table_id, &table, snapshot_id)
                .await?
            {
                return Ok(Vec::new());
            }
            let sql = format!(
                "SELECT file_id, row_id FROM {} WHERE begin_snapshot <= $1 ORDER BY file_id, row_id",
                quote_ident(&table)
            );
            let rows = match self
                .read_if_present(true, async |connection| {
                    sqlx::query(AssertSqlSafe(sql.as_str()))
                        .bind(snapshot_id)
                        .fetch_all(connection)
                        .await
                })
                .await
            {
                Ok(Some(rows)) => rows,
                // The table was seen, and is gone: expire dropped it with a
                // table no surviving snapshot sees (see `InlinedDeletionTable`).
                // A missing table holds no deletions to apply, or, inside a
                // consistent read, fails the read (see `missing_table_as_none`).
                // Either way the memo forgets it, so the next read asks again.
                result => {
                    self.inlined_deletion_tables.forget(table_id);
                    return result.map(|_| Vec::new());
                },
            };
            rows.into_iter()
                .map(|row| {
                    Ok(DuckLakeInlinedDelete {
                        data_file_id: row.try_get(0)?,
                        row_id: row.try_get(1)?,
                    })
                })
                .collect()
        })
    }

    fn get_schema_by_name(&self, name: &str, snapshot_id: i64) -> Result<Option<SchemaMetadata>> {
        block_on(async {
            let mut connection = self.connection().await?;
            let rows = sqlx::query(
                "SELECT * FROM ducklake_schema
                 WHERE schema_name = $1
                   AND $2 >= begin_snapshot
                   AND ($3 < end_snapshot OR end_snapshot IS NULL)",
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
                 WHERE $1 >= begin_snapshot AND ($2 < end_snapshot OR end_snapshot IS NULL)",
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
                 WHERE schema_id = $1
                   AND table_name = $2
                   AND $3 >= begin_snapshot
                   AND ($4 < end_snapshot OR end_snapshot IS NULL)",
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
                 WHERE schema_id = $1
                   AND view_name = $2
                   AND $3 >= begin_snapshot
                   AND ($4 < end_snapshot OR end_snapshot IS NULL)",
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
                "SELECT EXISTS(
                    SELECT 1 FROM ducklake_table
                    WHERE schema_id = $1
                      AND table_name = $2
                      AND $3 >= begin_snapshot
                      AND ($4 < end_snapshot OR end_snapshot IS NULL)
                )",
            )
            .bind(schema_id)
            .bind(name)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_one(&mut *self.connection().await?)
            .await?;

            Ok(row.try_get(0)?)
        })
    }

    fn get_tags(&self, target: TagTarget, snapshot_id: i64) -> Result<Vec<DuckLakeTag>> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let result = match target {
                TagTarget::Object {
                    object_id,
                    ..
                } => {
                    self.read_if_present(caps.tags, async |connection| {
                        sqlx::query(
                            "SELECT begin_snapshot, end_snapshot, key, value FROM ducklake_tag
                     WHERE object_id = $1 AND $2 >= begin_snapshot
                       AND ($3 < end_snapshot OR end_snapshot IS NULL)
                     ORDER BY key",
                        )
                        .bind(object_id)
                        .bind(snapshot_id)
                        .bind(snapshot_id)
                        .fetch_all(connection)
                        .await
                    })
                    .await?
                },
                TagTarget::Column {
                    table_id,
                    column_id,
                } => {
                    self.read_if_present(caps.column_tags, async |connection| {
                        sqlx::query(
                        "SELECT begin_snapshot, end_snapshot, key, value FROM ducklake_column_tag
                     WHERE table_id = $1 AND column_id = $2 AND $3 >= begin_snapshot
                       AND ($4 < end_snapshot OR end_snapshot IS NULL)
                     ORDER BY key",
                    )
                    .bind(table_id)
                    .bind(column_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .fetch_all(connection).await
                    })
                    .await?
                },
            };
            let rows = match result {
                Some(rows) => rows,
                None => return Ok(Vec::new()),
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
            let caps = self.schema_capabilities().await?;
            let result = self
                .read_if_present(caps.views, async |connection| {
                    sqlx::query(
                        "SELECT view_id FROM ducklake_view
                 WHERE schema_id = $1 AND view_name = $2 AND $3 >= begin_snapshot
                   AND ($4 < end_snapshot OR end_snapshot IS NULL)",
                    )
                    .bind(schema_id)
                    .bind(name)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .fetch_optional(connection)
                    .await
                })
                .await?;
            match result.flatten() {
                Some(row) => Ok(Some(row.try_get(0)?)),
                None => Ok(None),
            }
        })
    }

    fn list_all_tables(&self, snapshot_id: i64) -> Result<Vec<TableWithSchema>> {
        block_on(async {
            let rows = bind_repeat!(
                sqlx::query(
                    "SELECT s.schema_name, t.table_id, t.table_name, t.path, t.path_is_relative
                     FROM ducklake_schema s
                     JOIN ducklake_table t ON s.schema_id = t.schema_id
                     WHERE $1 >= s.begin_snapshot
                       AND ($2 < s.end_snapshot OR s.end_snapshot IS NULL)
                       AND $3 >= t.begin_snapshot
                       AND ($4 < t.end_snapshot OR t.end_snapshot IS NULL)
                     ORDER BY s.schema_name, t.table_name"
                ),
                snapshot_id,
                4
            )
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
                 WHERE $1 >= s.begin_snapshot
                   AND ($1 < s.end_snapshot OR s.end_snapshot IS NULL)
                   AND $1 >= v.begin_snapshot
                   AND ($1 < v.end_snapshot OR v.end_snapshot IS NULL)
                 ORDER BY s.schema_name, v.view_name",
            )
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
                 WHERE $1 >= s.begin_snapshot
                   AND ($2 < s.end_snapshot OR s.end_snapshot IS NULL)
                   AND $3 >= t.begin_snapshot
                   AND ($4 < t.end_snapshot OR t.end_snapshot IS NULL)
                   AND $5 >= c.begin_snapshot
                   AND ($6 < c.end_snapshot OR c.end_snapshot IS NULL)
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
            let caps = self.schema_capabilities().await?;
            let result = self
                .read_if_present(caps.tags, async |connection| {
                    sqlx::query(
                "SELECT object_id, begin_snapshot, end_snapshot, key, value FROM ducklake_tag
                 WHERE $1 >= begin_snapshot
                   AND ($2 < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY object_id, key",
            )
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(connection).await
                })
                .await?;
            let rows = match result {
                Some(rows) => rows,
                None => return Ok(Vec::new()),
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
            let caps = self.schema_capabilities().await?;
            let result = self
                .read_if_present(caps.column_tags, async |connection| {
                    sqlx::query(
                        "SELECT table_id, column_id, begin_snapshot, end_snapshot, key, value
                 FROM ducklake_column_tag
                 WHERE $1 >= begin_snapshot
                   AND ($2 < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY table_id, column_id, key",
                    )
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .fetch_all(connection)
                    .await
                })
                .await?;
            let rows = match result {
                Some(rows) => rows,
                None => return Ok(Vec::new()),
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
                    AND $1 >= del.begin_snapshot
                    AND ($2 < del.end_snapshot OR del.end_snapshot IS NULL)
                WHERE $3 >= s.begin_snapshot
                  AND ($4 < s.end_snapshot OR s.end_snapshot IS NULL)
                  AND $5 >= t.begin_snapshot
                  AND ($6 < t.end_snapshot OR t.end_snapshot IS NULL)
                  AND $7 >= data.begin_snapshot
                  AND ($8 < data.end_snapshot OR data.end_snapshot IS NULL)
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
                "data.partial_max::bigint"
            } else {
                "NULL::bigint"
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
                WHERE data.table_id = $1
                  AND data.begin_snapshot <= $3
                  AND (data.begin_snapshot >= $2
                       OR ({pm} IS NOT NULL AND {pm} >= $2))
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
            // PostgreSQL equivalent of DuckDB's SQL_GET_DELETE_FILES_ADDED_BETWEEN_SNAPSHOTS
            // Uses LATERAL joins instead of MAX_BY/COLUMNS
            // `current_delete` takes every delete file that begins by the
            // window's end, as official does: one that records each row's
            // deleting snapshot (a flush's, dated at the earliest of them) can
            // hold in-window deletions though it begins before the window. The
            // feed windows its rows per row; a delete file without that column
            // adds nothing before its own begin_snapshot.
            let rows = sqlx::query(
                r#"
WITH current_delete AS (
    SELECT
        ddf.data_file_id,
        ddf.begin_snapshot,
        ddf.path,
        ddf.path_is_relative,
        ddf.file_size_bytes,
        ddf.footer_size,
        ddf.encryption_key
    FROM ducklake_delete_file ddf
    WHERE ddf.table_id = $1
      AND ddf.begin_snapshot <= $3
),

data_files AS (
    SELECT df.*
    FROM ducklake_data_file df
    WHERE df.table_id = $1
)

-- Part 1: Incremental deletes
SELECT
    data.path,
    data.path_is_relative,
    data.file_size_bytes,
    data.footer_size,
    data.row_id_start,
    data.record_count,
    data.mapping_id,
    current_delete.path,
    current_delete.path_is_relative,
    current_delete.file_size_bytes,
    current_delete.footer_size,
    prev.path,
    prev.path_is_relative,
    prev.file_size_bytes,
    prev.footer_size,
    current_delete.begin_snapshot,
    current_delete.data_file_id
FROM current_delete
JOIN data_files data USING (data_file_id)
LEFT JOIN LATERAL (
    SELECT
        ddf.path,
        ddf.path_is_relative,
        ddf.file_size_bytes,
        ddf.footer_size
    FROM ducklake_delete_file ddf
    WHERE ddf.table_id = $1
      AND ddf.data_file_id = current_delete.data_file_id
      AND ddf.begin_snapshot < current_delete.begin_snapshot
    ORDER BY ddf.begin_snapshot DESC
    LIMIT 1
) prev ON true

UNION ALL

-- Part 2: Full file deletes
SELECT
    data.path,
    data.path_is_relative,
    data.file_size_bytes,
    data.footer_size,
    data.row_id_start,
    data.record_count,
    data.mapping_id,
    NULL::VARCHAR,
    NULL::BOOLEAN,
    NULL::BIGINT,
    NULL::BIGINT,
    prev.path,
    prev.path_is_relative,
    prev.file_size_bytes,
    prev.footer_size,
    data.end_snapshot,
    data.data_file_id
FROM ducklake_data_file data
LEFT JOIN LATERAL (
    SELECT
        ddf.path,
        ddf.path_is_relative,
        ddf.file_size_bytes,
        ddf.footer_size
    FROM ducklake_delete_file ddf
    WHERE ddf.table_id = $1
      AND ddf.data_file_id = data.data_file_id
      AND ddf.begin_snapshot <= data.end_snapshot
    ORDER BY ddf.begin_snapshot DESC
    LIMIT 1
) prev ON true
WHERE data.table_id = $1
  AND data.end_snapshot >= $2
  AND data.end_snapshot <= $3
"#,
            )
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
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{BinaryExpr, Column, lit};

    use super::{PostgresStatsDialect, StatsFilterSql, stats_filter_sql};
    use crate::metadata_provider::DuckLakeTableColumn;
    use crate::stats_filter::lower_predicate;

    fn column(name: &str, data_type: DataType, column_id: i64) -> (Field, DuckLakeTableColumn) {
        (
            Field::new(name, data_type, true),
            DuckLakeTableColumn {
                column_id,
                column_name: name.to_string(),
                column_type: "int32".to_string(),
                is_nullable: true,
                data_type: None,
                nested_column_ids: Vec::new(),
                nested_initial_defaults: Default::default(),
                initial_default: None,
                default_value: None,
                default_value_type: None,
                default_value_dialect: None,
            },
        )
    }

    /// Lower `predicate` over one column and splice it, or `None` when nothing
    /// pushes down for this server. Every server these tests describe is
    /// PostgreSQL 12 or later, so the CTE is materialized;
    /// `cte_is_not_materialized_before_postgresql_12` covers the other case.
    fn splice(
        predicate: Arc<dyn PhysicalExpr>,
        field: (Field, DuckLakeTableColumn),
        table_id: i64,
        soft_input_validation: bool,
    ) -> Option<StatsFilterSql> {
        splice_on(predicate, field, table_id, soft_input_validation, true)
    }

    fn splice_on(
        predicate: Arc<dyn PhysicalExpr>,
        field: (Field, DuckLakeTableColumn),
        table_id: i64,
        soft_input_validation: bool,
        materialized_cte: bool,
    ) -> Option<StatsFilterSql> {
        let schema = Schema::new(vec![field.0]);
        let rendered = lower_predicate(&predicate, &schema, &[field.1])
            .expect("predicate lowers")
            .render(&PostgresStatsDialect {
                soft_input_validation,
                materialized_cte,
            })?;
        stats_filter_sql(table_id, &rendered, &[])
    }

    fn int_range_predicate() -> Arc<dyn PhysicalExpr> {
        // a > 5 AND a < 10
        let a = Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
        Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(Arc::clone(&a), Operator::Gt, lit(5i32))),
            Operator::And,
            Arc::new(BinaryExpr::new(a, Operator::Lt, lit(10i32))),
        ))
    }

    /// The CTE is materialized, so the `CASE` shape gate and the `CAST` run
    /// once per file instead of once per comparison per file. PostgreSQL
    /// otherwise inlines a CTE referenced once and folds all of it into the
    /// join condition, which makes the cost of pruning grow with the file count
    /// times the predicate's width.
    #[test]
    fn cte_is_materialized() {
        let spliced = splice(
            int_range_predicate(),
            column("a", DataType::Int32, 7),
            3,
            true,
        )
        .expect("filter splices");
        assert!(
            spliced
                .with_prefix
                .contains("col_7_stats AS MATERIALIZED ("),
            "{}",
            spliced.with_prefix
        );
    }

    /// `AS MATERIALIZED` arrived in PostgreSQL 12, the same release that
    /// started inlining a CTE referenced once. An older server is sent the
    /// plain spelling — which it materializes anyway — rather than a statement
    /// its parser would reject, costing the whole narrowed listing.
    #[test]
    fn cte_is_not_materialized_before_postgresql_12() {
        let spliced = splice_on(
            int_range_predicate(),
            column("a", DataType::Int32, 7),
            3,
            true,
            false,
        )
        .expect("filter splices");
        assert!(
            spliced.with_prefix.starts_with("WITH col_7_stats AS ("),
            "{}",
            spliced.with_prefix
        );
    }

    /// The shape official assembles — one CTE selecting only the stats the
    /// condition reads, one LEFT JOIN, the condition ANDed onto the existing
    /// WHERE — with `pg_input_is_valid` standing in for `TRY_CAST`.
    #[test]
    fn two_conjunct_integer_filter_renders_the_official_shape() {
        let spliced = splice(
            int_range_predicate(),
            column("a", DataType::Int32, 7),
            3,
            true,
        )
        .expect("filter splices");
        // The raw stats the fail-open disjuncts read, then one column per
        // conversion the condition needs, each written against the unqualified
        // statistics column so it resolves inside the CTE body.
        assert_eq!(
            spliced.with_prefix,
            "WITH col_7_stats AS MATERIALIZED (
                     SELECT data_file_id, min_value, max_value, \
             CASE WHEN value_count = 0 AND null_count = 0 THEN NULL \
             ELSE value_count END AS value_count, \
             CASE WHEN (min_value COLLATE \"C\") ~ '^-?[0-9]{1,255}(\\.[0-9]{1,255})?$' \
             AND pg_input_is_valid(min_value, 'numeric') \
             THEN CAST(min_value AS numeric) END AS min_value_1, \
             CASE WHEN (max_value COLLATE \"C\") ~ '^-?[0-9]{1,255}(\\.[0-9]{1,255})?$' \
             AND pg_input_is_valid(max_value, 'numeric') \
             THEN CAST(max_value AS numeric) END AS max_value_1
                     FROM ducklake_file_column_stats
                     WHERE column_id = 7 AND table_id = 3
                 )
                 "
        );
        assert_eq!(
            spliced.joins,
            "\n                 LEFT JOIN col_7_stats ON col_7_stats.data_file_id = data.data_file_id"
        );
        // The condition names those columns; the guard and the cast appear in
        // it nowhere.
        assert_eq!(
            spliced.conditions,
            "\n                   AND ((col_7_stats.data_file_id IS NULL OR \
             ((col_7_stats.value_count IS NULL OR col_7_stats.value_count > 0) AND \
             (col_7_stats.min_value IS NULL OR col_7_stats.max_value IS NULL OR \
             (col_7_stats.max_value_1 > 5) AND (col_7_stats.min_value_1 < 10))))) IS NOT FALSE"
        );
    }

    /// An identity partition key narrows the listing without reading a single
    /// statistic, and the same conjunct goes inside the CTE body so the
    /// materialized statistics are not computed for files it already excludes.
    #[test]
    fn an_identity_partition_key_prefilters_the_listing() {
        use crate::partition::{PartitionSpec, PartitionSpecColumn, PartitionTransform};

        let a = Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
        let predicate =
            Arc::new(BinaryExpr::new(a, Operator::Eq, lit(5i32))) as Arc<dyn PhysicalExpr>;
        let (field, ducklake_column) = column("a", DataType::Int32, 7);
        let schema = Schema::new(vec![field]);
        let filter = lower_predicate(&predicate, &schema, &[ducklake_column])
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
        let dialect = PostgresStatsDialect {
            soft_input_validation: true,
            materialized_cte: true,
        };
        let rendered = filter.render(&dialect).expect("renders");
        let partitions = filter.render_partition_prefilters(&dialect, 42);
        let sql = stats_filter_sql(42, &rendered, &partitions).expect("splices");

        assert!(
            sql.with_prefix.contains(
                "AND NOT EXISTS (SELECT 1 FROM ducklake_file_partition_value AS part_0_values \
                 WHERE part_0_values.table_id = 42 \
                 AND part_0_values.data_file_id = ducklake_file_column_stats.data_file_id"
            ),
            "{}",
            sql.with_prefix
        );
        assert!(
            sql.conditions.contains(
                "AND NOT EXISTS (SELECT 1 FROM ducklake_file_partition_value AS part_0_values \
                 WHERE part_0_values.table_id = 42 \
                 AND part_0_values.data_file_id = data.data_file_id \
                 AND part_0_values.partition_key_index = 0 \
                 AND part_0_values.partition_value IS NOT NULL \
                 AND (part_0_values.partition_value COLLATE \"C\") NOT IN ('5') \
                 AND (part_0_values.partition_value COLLATE \"C\") ~ '^-?[0-9]+$' \
                 AND (part_0_values.partition_value COLLATE \"C\") NOT LIKE '0_%' \
                 AND (part_0_values.partition_value COLLATE \"C\") NOT LIKE '-0%')"
            ),
            "{}",
            sql.conditions
        );
    }

    /// A server without `pg_input_is_valid` validates by pattern instead, and
    /// still pushes the same comparison down.
    #[test]
    fn integer_filter_falls_back_to_a_pattern_before_postgresql_16() {
        let spliced = splice(
            int_range_predicate(),
            column("a", DataType::Int32, 7),
            3,
            false,
        )
        .expect("filter splices");
        assert!(
            spliced.with_prefix.contains(
                "CASE WHEN (max_value COLLATE \"C\") ~ \
                 '^-?[0-9]{1,255}(\\.[0-9]{1,255})?$' \
                 THEN CAST(max_value AS numeric) END AS max_value_1"
            ),
            "unexpected CTE:\n{}",
            spliced.with_prefix
        );
        assert!(
            spliced.conditions.contains("col_7_stats.max_value_1 > 5"),
            "unexpected condition:\n{}",
            spliced.conditions
        );
        assert!(!spliced.with_prefix.contains("pg_input_is_valid"));
    }

    /// Soft validation never stands alone: the stat's shape is required too.
    ///
    /// `pg_input_is_valid` answers "can the input function read this", and that
    /// function is permissive by design — it accepts `today`, `now`, `epoch` and
    /// `infinity` for a date, `NaN` for a numeric, and `nan` for a float. Each
    /// casts to a *value* that then prunes files, and a stat of `today` would
    /// make pruning depend on the wall clock. So a shape pattern gates every
    /// comparison on every server version, and soft validation only adds the
    /// calendar check on top.
    #[test]
    fn soft_validation_still_requires_the_stat_shape() {
        let float_filter = |soft| {
            let f = Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
            let predicate =
                Arc::new(BinaryExpr::new(f, Operator::Eq, lit(5.0f64))) as Arc<dyn PhysicalExpr>;
            splice(predicate, column("a", DataType::Float64, 2), 3, soft)
                .expect("a float equality pushes down")
                .with_prefix
        };

        for soft in [false, true] {
            let sql = float_filter(soft);
            // The shape pattern is present whether or not the server can soft-validate.
            assert!(
                sql.contains("COLLATE \"C\") ~ '^-?(inf|"),
                "no shape gate (soft_input_validation = {soft}): {sql}"
            );
            // `inf` is admitted, `nan` is not: `nan` parses on PostgreSQL 16 and
            // comparing against it prunes a file whose other rows can match.
            assert!(!sql.contains("nan"), "nan admitted: {sql}");
        }
    }

    /// A temporal comparison happens in the text domain, on every server
    /// version and at every precision.
    ///
    /// This is where PostgreSQL stops needing `pg_input_is_valid`: nothing is
    /// parsed, so no calendar has to be decided and no fraction is rounded away.
    /// Both are real gains — a pre-16 server pruned nothing at all on a date
    /// column, and a nanosecond column pruned nothing on any version because
    /// `timestamp` holds microseconds and rounds.
    #[test]
    fn temporal_is_compared_as_text_on_every_server_version() {
        let render = |value: ScalarValue, data_type: DataType, soft| {
            let t = Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
            let predicate =
                Arc::new(BinaryExpr::new(t, Operator::Lt, lit(value))) as Arc<dyn PhysicalExpr>;
            // The conversion lives in the CTE body over the unqualified stat and
            // the comparison in the condition, so both halves are read together.
            splice(predicate, column("a", data_type, 2), 3, soft)
                .map(|sql| format!("{}{}", sql.with_prefix, sql.conditions))
        };

        for soft in [false, true] {
            let date = render(ScalarValue::Date32(Some(19_723)), DataType::Date32, soft)
                .expect("a date pushes down");
            assert!(
                date.contains("(min_value COLLATE \"C\") ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}$'"),
                "date not compared as text (soft = {soft}): {date}"
            );
            // No cast, and therefore no dependence on the input function.
            assert!(!date.contains("CAST("), "date was cast: {date}");
            assert!(!date.contains("pg_input_is_valid"), "date parsed: {date}");

            // Nanosecond precision, which a microsecond cast could not order.
            let nanos = render(
                ScalarValue::TimestampNanosecond(Some(1_577_836_800_123_456_700), None),
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                soft,
            )
            .expect("a nanosecond timestamp pushes down");
            assert!(nanos.contains("'2020-01-01 00:00:00.1234567'"), "{nanos}");
            assert!(!nanos.contains("CAST("), "nanosecond was cast: {nanos}");

            // Zoned, carrying the `+00` suffix on both sides.
            let zoned = render(
                ScalarValue::TimestampMicrosecond(
                    Some(1_577_836_800_000_000),
                    Some("+00:00".into()),
                ),
                DataType::Timestamp(TimeUnit::Microsecond, Some("+00:00".into())),
                soft,
            )
            .expect("a zoned timestamp pushes down");
            assert!(zoned.contains("[+]00$"), "{zoned}");
        }
    }

    /// An encoding whose bytes do not order chronologically is declined.
    ///
    /// Text comparison is only sound for the one shape `stats_encode` writes.
    /// A year past 9999 has a fifth digit and one before the common era is
    /// marked ` (BC)`, or, from other writers, `+12345` and `-0044`, which sort
    /// below every digit; `.50` sorts above `.5`
    /// while naming the same instant; and `12:00:00+01` sorts above
    /// `12:00:00+00` while being earlier.
    #[test]
    fn temporal_declines_encodings_that_do_not_order_as_text() {
        let declines = |value: ScalarValue, data_type: DataType| {
            let t = Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
            let predicate =
                Arc::new(BinaryExpr::new(t, Operator::Lt, lit(value))) as Arc<dyn PhysicalExpr>;
            splice(predicate, column("a", data_type, 2), 3, true).is_none()
        };

        // 4_000_000 days after the epoch renders `12921-08-18`; -800_000 gives
        // `0222-09-04 (BC)`.
        assert!(declines(
            ScalarValue::Date32(Some(4_000_000)),
            DataType::Date32
        ));
        assert!(declines(
            ScalarValue::Date32(Some(-800_000)),
            DataType::Date32
        ));

        // Year zero is 1 BC, spelled `0001-01-01 (BC)` as DuckDB spells it.
        assert!(declines(
            ScalarValue::Date32(Some(-719_528)),
            DataType::Date32
        ));

        // A constant at another offset cannot be built: `encode_scalar`
        // normalizes to UTC and appends `+00` whatever the zone says. The
        // offset guard therefore protects the stat side, where a foreign
        // catalog may hold `+01` — and that is the emitted pattern's job, which
        // `temporal_is_compared_as_text_on_every_server_version` pins.

        // The stat side is pinned by the emitted pattern, which admits no
        // fraction ending in `0`.
        let t = Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
        let predicate = Arc::new(BinaryExpr::new(
            t,
            Operator::Lt,
            lit(ScalarValue::TimestampMicrosecond(
                Some(1_577_836_800_500_000),
                None,
            )),
        )) as Arc<dyn PhysicalExpr>;
        let sql = splice(
            predicate,
            column("a", DataType::Timestamp(TimeUnit::Microsecond, None), 2),
            3,
            true,
        )
        .expect("a canonical timestamp pushes down")
        .with_prefix;
        assert!(sql.contains("([.][0-9]*[1-9])?$"), "{sql}");
    }

    /// A string bound is compared raw, forced to the one collation PostgreSQL
    /// defines as byte-wise so it agrees with DataFusion's `Utf8` ordering.
    #[test]
    fn string_bounds_are_compared_under_the_c_collation() {
        let s = Arc::new(Column::new("s", 0)) as Arc<dyn PhysicalExpr>;
        let predicate =
            Arc::new(BinaryExpr::new(s, Operator::Eq, lit("abc"))) as Arc<dyn PhysicalExpr>;
        let spliced =
            splice(predicate, column("s", DataType::Utf8, 1), 3, true).expect("filter splices");
        // The collation is named once per file, in the CTE body.
        assert!(
            spliced.with_prefix.contains(
                "(min_value COLLATE \"C\") AS min_value_1, \
                 (max_value COLLATE \"C\") AS max_value_1"
            ),
            "unexpected CTE:\n{}",
            spliced.with_prefix
        );
        assert!(
            spliced
                .conditions
                .contains("'abc' BETWEEN col_1_stats.min_value_1 AND col_1_stats.max_value_1"),
            "unexpected condition:\n{}",
            spliced.conditions
        );
        assert!(!spliced.conditions.contains("CAST"));
    }
}
