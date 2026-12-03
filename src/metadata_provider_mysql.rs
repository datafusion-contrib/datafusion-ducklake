//! MySQL metadata provider for DuckLake catalogs.

use crate::Result;
use crate::catalog_read_transaction::{CatalogConnection, ReadTransaction, catalog_connection};
use crate::catalog_version::{CatalogState, SINGLE_CATALOG, classify, require_readable};
use crate::inlined_filter::{
    InlinedDataScan, InlinedFilter, InlinedScanRead, InlinedSqlBind, InlinedSqlDialect,
    render_inlined_filter,
};
use crate::metadata_provider::SQL_NEXT_FILE_ID;
use crate::metadata_provider::{
    ColumnTag, ColumnWithTable, ConsistentRead, DataFileChange, DeleteFileChange,
    DuckLakeFileColumnStatistics, DuckLakeFileData, DuckLakeFileMetadata, DuckLakeInlinedData,
    DuckLakeInlinedDelete, DuckLakeNameMapping, DuckLakeNameMappingEntry, DuckLakeStatistics,
    DuckLakeTableColumn, DuckLakeTableColumnStatistics, DuckLakeTableField, DuckLakeTableFile,
    DuckLakeTableStatistics, DuckLakeTag, FileWithTable, InlinedDataBackend, InlinedTableLayout,
    MetadataProvider, MetadataSetting, ObjectTag, SQL_GET_FILE_PARTITION_VALUES,
    SQL_GET_PARTITION_SPEC, SQL_GET_SORT_SPEC, SQL_GET_TABLE_COLUMNS, SchemaMetadata,
    SnapshotChangeMetadata, SnapshotMetadata, TableMetadata, TableWithSchema, TagTarget,
    ViewMetadata, ViewWithSchema, block_on, inlined_delete_table_name, inlined_text_projection,
    is_inlined_data_table, parse_inlined_rows_with_present, reconstruct_columns,
    reconstruct_columns_with_table, resolve_metadata_settings,
};
use crate::metadata_provider::{
    DuckLakeInlinedFileDeleteForFlush, DuckLakeInlinedFlushData, DuckLakeInlinedRows,
    INLINED_SYSTEM_SELECT_WIDTH, InlinedColumnMapping, InlinedFileDeleteChange,
    InlinedFileDeleteRow, InlinedReadShape, InlinedRowSelection, InlinedVersionColumn,
    SQL_FILE_SCHEMA_VERSION, SchemaVersionLedger, inlined_file_delete_change,
    inlined_file_deletes_between_sql, inlined_file_deletes_for_flush_sql,
    inlined_version_columns_sql, inlined_version_snapshot_sql, sql_id_list,
};
use crate::metadata_provider::{MacroMetadata, MacroRow, assemble_macros};
use crate::partition::PartitionSpec;
use crate::sort::SortSpec;
use crate::stats_encode::{is_canonical_date, is_canonical_timestamp, is_canonical_timestamptz};
use crate::stats_filter::{StatKind, StatsFilter, StatsLiteral, StatsSqlDialect, known_count_sql};
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use sqlx::AssertSqlSafe;
use sqlx::Row;
use sqlx::mysql::{MySql, MySqlConnection, MySqlPool, MySqlPoolOptions, MySqlRow};
use sqlx::types::chrono::NaiveDateTime;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// How a MySQL catalog finds an inlined table's schema version: its quoted
/// strings read `\` as an escape unless `NO_BACKSLASH_ESCAPES` is set.
fn mysql_lookup(ledger: SchemaVersionLedger) -> crate::metadata_provider::InlinedVersionLookup {
    crate::metadata_provider::InlinedVersionLookup {
        ledger,
        catalog_scoped: false,
        backslash_escapes: true,
    }
}

/// Read `selection` of the inlined-data table `table` of `table_id` under
/// `columns`, each resolved by column id against the schema version the table
/// was written with. `None` when no row matches.
#[allow(clippy::too_many_arguments)]
async fn read_mysql_inlined_table(
    connection: &mut MySqlConnection,
    table_id: i64,
    table: &str,
    ledger: SchemaVersionLedger,
    columns: &[DuckLakeTableColumn],
    selection: InlinedRowSelection,
    filter: Option<&InlinedFilter>,
    shape: InlinedReadShape,
) -> Result<Option<DuckLakeInlinedRows>> {
    let schema: SchemaRef = Arc::new(crate::types::build_arrow_schema(columns)?);
    let InlinedTableLayout {
        system,
        present,
        physical_types,
    } = inlined_table_layout(&mut *connection, table).await?;
    let version_columns: Vec<InlinedVersionColumn> = sqlx::query_as(AssertSqlSafe(
        inlined_version_columns_sql(table, mysql_lookup(ledger), "?"),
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
    select_list.extend(columns.iter().zip(schema.fields()).enumerate().map(
        |(index, (column, field))| match mapping.physical(index) {
            None => "NULL".to_string(),
            Some(physical) => inlined_text_projection(
                InlinedDataBackend::MySql,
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
            InlinedSqlDialect::MySql,
            &filter_schema,
            &physical_types,
            2,
        )
    });
    let pushed = rendered
        .as_ref()
        .map(|rendered| format!(" AND ({})", rendered.sql))
        .unwrap_or_default();
    let sql = format!(
        "SELECT {} FROM {} WHERE {}{pushed} ORDER BY {}",
        select_list.join(", "),
        quote_ident(table),
        selection.predicate(&system, "?", "?"),
        shape.order_by(&system, selection),
    );
    let (first, second) = selection.bounds();
    let mut query = sqlx::query(AssertSqlSafe(sql.as_str()))
        .bind(first)
        .bind(second);
    if let Some(rendered) = rendered {
        for bind in rendered.binds {
            query = match bind {
                InlinedSqlBind::Bool(value) => query.bind(value),
                InlinedSqlBind::I64(value) => query.bind(value),
                InlinedSqlBind::U64(value) => query.bind(value),
                InlinedSqlBind::F64(value) => query.bind(value),
                InlinedSqlBind::Text(value) => query.bind(value),
                InlinedSqlBind::Bytes(value) => query.bind(value),
            };
        }
    }
    let rows = query.fetch_all(&mut *connection).await?;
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
    let values = rows
        .iter()
        .map(|row| {
            (0..columns.len())
                .map(|index| row.try_get::<Option<String>, _>(index + INLINED_SYSTEM_SELECT_WIDTH))
                .collect::<std::result::Result<Vec<_>, _>>()
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(Some(DuckLakeInlinedRows {
        table_name: table.to_string(),
        row_ids,
        snapshots,
        end_snapshots,
        batch: mapping.adapt(
            parse_inlined_rows_with_present(
                decode_schema,
                &decode_columns,
                values,
                Some(&mapping.present(columns)),
            )?,
            schema,
            columns,
        )?,
        next_file_id: None,
    }))
}

fn is_missing_statistics_table(error: &sqlx::Error) -> bool {
    let message = error.to_string().to_ascii_lowercase();
    message.contains("doesn't exist")
        || message.contains("does not exist")
        || message.contains("unknown table")
}

/// Whether a read of a table's inlined-deletion table found none at its
/// snapshot: the table is missing, or a consistent read reached a table created
/// after its snapshot (`ER_TABLE_DEF_CHANGED`), which holds nothing at that
/// snapshot. DuckLake creates and drops an inlined-deletion table, and never
/// alters it, so for it that error means a table created since.
fn is_absent_inlined_deletion_table(error: &sqlx::Error) -> bool {
    const ER_TABLE_DEF_CHANGED: u16 = 1412;
    is_missing_statistics_table(error)
        || error
            .as_database_error()
            .and_then(|error| error.try_downcast_ref::<sqlx::mysql::MySqlDatabaseError>())
            .is_some_and(|error| error.number() == ER_TABLE_DEF_CHANGED)
}

/// A `ducklake_schema` row, with the parent a DuckLake 1.1 catalog records
/// for a nested schema.
fn schema_row(row: &sqlx::mysql::MySqlRow) -> Result<crate::metadata_provider::SchemaRow> {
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
    E: sqlx::Executor<'e, Database = sqlx::MySql>,
{
    let version: Option<String> = sqlx::query_scalar(
        "SELECT value FROM ducklake_metadata WHERE `key` = 'version' AND scope IS NULL",
    )
    .fetch_optional(executor)
    .await?;
    Ok(crate::metadata_provider::InlinedSystemColumns::for_catalog_version(version.as_deref()))
}

/// Read the physical columns of the inlined data table `table` in the current
/// database.
pub(crate) async fn inlined_table_layout<'e, E>(
    executor: E,
    table: &str,
) -> Result<InlinedTableLayout>
where
    E: sqlx::Executor<'e, Database = sqlx::MySql>,
{
    let columns = sqlx::query_as::<_, (String, String)>(
        "SELECT column_name, column_type FROM information_schema.columns
         WHERE table_schema = DATABASE() AND table_name = ?
         ORDER BY ordinal_position",
    )
    .bind(table)
    .fetch_all(executor)
    .await?;
    InlinedTableLayout::from_columns(table, columns)
}

fn quote_ident(name: &str) -> String {
    format!("`{}`", name.replace('`', "``"))
}

/// MySQL spelling of the statistics comparisons in [`crate::stats_filter`].
///
/// - **No `TRY_CAST`, and numeric `CAST` never fails:** `CAST('abc' AS DOUBLE)`
///   is `0` with a warning, so a malformed bound would compare as zero and
///   could prune a matching file. Every numeric cast is gated on a `REGEXP`
///   for that number shape and yields `NULL` otherwise, which
///   [`StatsSqlDialect::keep_when_unknown`] turns into "keep the file". A
///   `DATE` stat is also checked for its canonical shape before the cast, since
///   MySQL reads `2020/01/01` and `20200101` as dates. Timestamps are compared
///   as canonical text, not cast.
/// - **Case- and accent-insensitive default collation**
///   (`utf8mb4_0900_ai_ci`): `'Apple' = 'apple'` and `'cafe' = 'café'` are
///   true, while DataFusion compares `Utf8` byte-wise, so a raw bound could
///   drop a matching file. [`Self::collate_binary`] forces byte-wise comparison
///   on every uncast string comparison.
/// - **No CTE materialization modifier** (`AS MATERIALIZED` is a syntax error),
///   so this dialect keeps [`StatsSqlDialect::cte_materialization`]'s empty
///   default. MySQL's equivalent, the `NO_MERGE` hint, belongs to the outer
///   query block, not this seam.
struct MySqlStatsDialect;

impl StatsSqlDialect for MySqlStatsDialect {
    /// A type not listed here is declined, which drops the comparison and
    /// prunes nothing: `TIMESTAMP` in nanoseconds, because `DATETIME` holds
    /// microseconds and MySQL *rounds* the extra digits (`.123456789` becomes
    /// `.123457`), which can move a bound outward past the constant; a
    /// timezone-bearing `TIMESTAMP`, because `stats_encode` writes it with a
    /// `+00` suffix that MySQL's datetime parser rejects; and `DECIMAL` with a
    /// scale past 30, MySQL's maximum.
    ///
    /// A temporal constant is inspected as well as its type. MySQL converts the
    /// constant to the stat's type to compare them, and one it cannot convert is
    /// an *error* — `CAST('2024-01-01' AS DATE) <= '12345-01-01'` raises 1525 —
    /// not a NULL. That would cost the whole listing its filter (the unfiltered
    /// retry catches it), so a constant outside the canonical four-digit-year
    /// encoding is declined here instead.
    fn try_cast(&self, expr: &str, literal: &StatsLiteral, data_type: &DataType) -> Option<String> {
        match data_type {
            // Every integer bound is read as DECIMAL(65, 0) rather than SIGNED:
            // `CAST(... AS SIGNED)` saturates at `i64::MAX`, which would read a
            // `u64` bound above it as a smaller number, while DECIMAL(65, 0)
            // holds the whole unsigned range exactly and compares exactly
            // against the constant. The 20-digit cap is what keeps a longer
            // string from saturating DECIMAL(65, 0) in turn.
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64 => Some(mysql_guarded_cast(
                expr,
                "^-?[0-9]{1,20}$",
                "DECIMAL(65, 0)",
            )),
            // `stats_encode` writes a finite double as its shortest round-trip
            // decimal, in fixed or exponent form, so parsing it back as DOUBLE
            // recovers the exact value the writer had. The pattern also rejects
            // the `inf` / `-inf` bounds the encoder writes for infinities, which
            // MySQL would otherwise read as `0`.
            //
            // Both digit runs are bounded, and that bound is load-bearing. A
            // magnitude MySQL cannot represent does not fail the cast — it
            // *saturates*, silently: on 8.x `CAST('1e+400' AS DOUBLE)` is
            // `1.7976931348623157e308`, `CAST('1e-400' AS DOUBLE)` is `0`, and
            // 400 nines is DBL_MAX again. Saturation moves a bound inward or
            // outward without a warning the guard can see, which is the
            // "coerces it to a number" failure this dialect exists to prevent.
            // The bounds mirror the PostgreSQL dialect's: fixed point to ±1e255,
            // and scientific to one leading digit with a two-digit exponent, so
            // roughly 1e100 — both far inside the ±1.8e308 a DOUBLE holds, and
            // far outside anything a real bound of a float column is. A larger
            // magnitude is declined rather than read, which costs pruning only.
            DataType::Float32 | DataType::Float64 => Some(mysql_guarded_cast(
                expr,
                "^-?([0-9]{1,255}([.][0-9]{1,255})?|[0-9]([.][0-9]{1,255})?e[-+][0-9]{1,2})$",
                "DOUBLE",
            )),
            DataType::Decimal128(precision, scale) => {
                let scale = usize::try_from(*scale).ok().filter(|scale| *scale <= 30)?;
                // A DECIMAL(p, s) value has at most p - s integer digits, and
                // `encode_decimal128` always writes at least one ("0.5"). More
                // than that is not a value of the constant's type, and more
                // fractional digits than the scale would be *rounded* by the
                // cast, which can move a bound past the constant.
                let integer_digits = usize::from(*precision).saturating_sub(scale).max(1);
                let pattern = if scale == 0 {
                    format!("^-?[0-9]{{1,{integer_digits}}}$")
                } else {
                    format!("^-?[0-9]{{1,{integer_digits}}}([.][0-9]{{1,{scale}}})?$")
                };
                Some(mysql_guarded_cast(
                    expr,
                    &pattern,
                    &format!("DECIMAL(65, {scale})"),
                ))
            },
            // Shape first, then the cast — both are load-bearing, and neither
            // covers the other. MySQL's `DATE` parser is lenient in a way that
            // turns a stat no writer of ours produces into a definite bound:
            // `' 2020-01-01 '`, `2020/01/01`, `20200101`, `2020.01.01` and
            // `2020-1-1` all convert to 2020-01-01, so a catalog carrying one
            // would prune on a bound this crate never wrote. The shape test
            // refuses them. The cast then refuses what a shape cannot judge —
            // `2020-02-31` is `NNNN-NN-NN` and no calendar has it, and MySQL
            // reads it as NULL.
            //
            // The constant is checked in Rust for the same reason it is
            // everywhere else: one outside MySQL's year range makes the
            // comparison's implicit conversion an *error* rather than a NULL,
            // and only the unfiltered retry in
            // `get_table_file_metadata_page_filtered` would keep that from
            // failing the listing.
            DataType::Date32 if is_canonical_date(literal.text()) => {
                let guarded = self.collate_binary(expr);
                Some(format!(
                    "CAST(CASE WHEN {} THEN {guarded} END AS DATE)",
                    mysql_matches_whole(&guarded, MYSQL_CANONICAL_DATE)
                ))
            },
            // Every timestamp is compared as text rather than cast, at every
            // precision. `DATETIME(6)` holds microseconds and *rounds* a longer
            // fraction, which is monotonic but not injective: two distinct
            // nanosecond instants can land on one microsecond, so a strict
            // comparison that holds of the stored values comes back false.
            // Guarding only the constant does not help, because it is the
            // *stat* that gets rounded — `CAST('…00.1234566' AS DATETIME(6))`
            // is `…123457`, which is not less than `…123457`.
            //
            // The canonical encoding is chronologically ordered byte-wise, so
            // comparing the two strings answers the same question exactly and
            // at full precision. Byte-collated so the server's case-insensitive
            // default cannot equate two different instants.
            DataType::Timestamp(_, None) if is_canonical_timestamp(literal.text()) => {
                let text = self.collate_binary(expr);
                Some(mysql_guarded_text(&text, MYSQL_CANONICAL_TIMESTAMP))
            },
            // The same, plus the `+00` suffix `stats_encode` appends after
            // normalizing to UTC. No temporal type parses it — `CAST('… +00' AS
            // DATETIME)` is NULL — and it is constant across everything the
            // guard admits, so it does not disturb the ordering.
            DataType::Timestamp(_, Some(_)) if is_canonical_timestamptz(literal.text()) => {
                let text = self.collate_binary(expr);
                Some(mysql_guarded_text(&text, MYSQL_CANONICAL_TIMESTAMPTZ))
            },
            // A boolean bound is `true` / `false`, or `1` / `0` as official's
            // Parquet statistics spell it, and the constant is rendered quoted.
            // Both spellings map to `true` / `false`, which compare correctly
            // as text ('false' < 'true'). The guard is applied to the
            // binary-collated form so that a catalog holding some other
            // spelling — `TRUE`, which the default collation would accept here —
            // is declined rather than mis-compared.
            DataType::Boolean => {
                let text = self.collate_binary(expr);
                Some(format!(
                    "CASE WHEN {text} IN ('true', '1') THEN 'true' \
                     WHEN {text} IN ('false', '0') THEN 'false' END"
                ))
            },
            _ => None,
        }
    }

    /// `utf8mb4_0900_bin`, not `utf8mb4_bin`: the latter is a PAD SPACE
    /// collation, so it compares `'a'` and `'a '` as equal and orders neither
    /// below the other. DataFusion compares `Utf8` byte-wise, where `'a'` is
    /// less than `'a '` — so under the padded collation a file whose bound is
    /// `'a'` is pruned from `WHERE s < 'a '` though it holds a matching row.
    /// `utf8mb4_0900_bin` is NO PAD and byte-wise. A server without it raises,
    /// and the unfiltered retry lists every file rather than pruning wrongly.
    ///
    /// `CONVERT ... USING utf8mb4` before the collation, not a bare
    /// `COLLATE`: naming a collation from another character set is
    /// error 1253, which would fail the whole listing query on a catalog whose
    /// `min_value` / `max_value` are, say, `latin1`. Transcoding first also
    /// makes the comparison byte-wise over *UTF-8* bytes, which is the order
    /// DataFusion compares `Utf8` in.
    fn collate_binary(&self, expr: &str) -> String {
        format!("CONVERT({expr} USING utf8mb4) COLLATE utf8mb4_0900_bin")
    }

    /// `contains_nan` is a `BOOLEAN` column, which MySQL stores as `TINYINT(1)`,
    /// so the `FALSE` keyword compares against it correctly.
    fn boolean_is_not_false(&self, expr: &str) -> String {
        format!("{expr} IS NULL OR {expr} <> FALSE")
    }

    /// The character set is pinned with [`mysql_matches_whole`] rather than a
    /// `$` anchor, for the reason written there: MySQL 8's `REGEXP` is ICU,
    /// where `$` also matches before a final line terminator. Measured on MySQL
    /// 8.1, `'^-?[0-9]+$'` returns true for both `'51\n'` and `'51\r'` — two
    /// spellings of nothing, each of which would drop a file holding rows the
    /// predicate wants. The whole-value comparison refuses both. The two
    /// `LIKE`s then reject the leading zero and the `-0` the pattern still
    /// admits (also measured true under the anchored form).
    ///
    /// `[0-9]` must never become `[[:digit:]]`, which matches U+0662 and U+FF12
    /// here, nor `\d`, which does the same under MariaDB's PCRE2. A non-ASCII
    /// digit is a spelling of nothing this crate wrote and must keep its file.
    ///
    /// MariaDB is not a backend this crate supports, and this guard would need
    /// re-examining if it became one: its `REGEXP_SUBSTR` returns `''` rather
    /// than NULL when nothing matches, so a stored empty string would compare
    /// equal and refute.
    fn canonical_integer_text(&self, expr: &str) -> Option<String> {
        let collated = self.collate_binary(expr);
        Some(format!(
            "{} AND {collated} NOT LIKE '0_%' AND {collated} NOT LIKE '-0%'",
            mysql_matches_whole(&collated, "^-?[0-9]+")
        ))
    }

    /// MySQL gives `\` a second meaning inside a quoted string: unless the
    /// server's `sql_mode` carries `NO_BACKSLASH_ESCAPES` it opens an escape
    /// sequence. `stats_encode` passes `Utf8` through verbatim, so a value
    /// holding a backslash reaches this text, and the standard rendering of a
    /// constant `a\` is `'a\'` — whose closing quote the server reads as
    /// escaped, taking the rest of the statement with it (error 1064).
    ///
    /// Doubling the backslash repairs that under the default mode only. Under
    /// `NO_BACKSLASH_ESCAPES`, which the `ORACLE` mode sets, `'a\\'` is the
    /// two-character string `a\\`; comparing it against a file whose bounds are
    /// both `a\` is false, and the file is pruned though it matches. That is the
    /// one outcome this module never accepts, so backslash-bearing text is
    /// rendered as a hexadecimal literal instead, which has a single meaning in
    /// both modes. The `_utf8mb4` introducer keeps it a character string rather
    /// than a binary one; the explicit `COLLATE` on the stat side of every raw
    /// string comparison has the stronger coercibility and still decides the
    /// collation.
    ///
    /// Text with no backslash — every temporal and boolean constant, and nearly
    /// every string one — takes the ordinary quoted form, quotes doubled.
    fn quote_literal(&self, text: &str) -> String {
        crate::metadata_provider::text_literal(text, true)
    }
}

/// The date shape [`crate::stats_encode`] writes, as a MySQL regular expression
/// — unanchored at the end; see [`mysql_matches_whole`].
const MYSQL_CANONICAL_DATE: &str = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}";

/// The naive timestamp shape [`crate::stats_encode`] writes, as a MySQL regular
/// expression — deliberately *unanchored at the end*; see
/// [`mysql_matches_whole`].
///
/// A fraction must not end in `0`: as text `.50` sorts above `.5` while naming
/// the same instant, so admitting both would misorder them.
const MYSQL_CANONICAL_TIMESTAMP: &str =
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}([.][0-9]*[1-9])?";

/// The same, plus the `+00` suffix. Another offset is refused rather than
/// compared: `12:00:00+01` sorts above `12:00:00+00` and names an earlier
/// instant.
const MYSQL_CANONICAL_TIMESTAMPTZ: &str =
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}([.][0-9]*[1-9])?[+]00";

/// A collated stat, or SQL `NULL` when it is not the encoding this comparison
/// expects.
fn mysql_guarded_text(collated: &str, pattern: &str) -> String {
    format!(
        "CASE WHEN {} THEN {collated} END",
        mysql_matches_whole(collated, pattern)
    )
}

/// Whether `expr` matches `pattern` over its *whole* value.
///
/// `$` will not do it. MySQL 8's `REGEXP` is ICU, where `$` matches before a
/// final line terminator, so a pattern ending in `$` also admits a stat with a
/// trailing newline, carriage return, U+0085, U+2028 or U+2029. That is not
/// cosmetic: U+2028's UTF-8 lead byte is `0xE2` and U+0085's is `0xC2`, both of
/// which sort *above* `.` (0x2E), so such a stat compares as though it were
/// later than any fractional timestamp and a file holding matching rows is
/// pruned.
///
/// `\z` is the usual answer and is unusable here — under `NO_BACKSLASH_ESCAPES`
/// the server reads the pattern literally, `\z` matches nothing, and every
/// temporal comparison would silently stop pruning. Comparing the value against
/// its own leading match needs no escape and means the same thing in both modes.
fn mysql_matches_whole(expr: &str, pattern: &str) -> String {
    format!("{expr} = REGEXP_SUBSTR({expr}, '{pattern}')")
}

/// `CAST(<expr> AS <sql_type>)` for text matching `pattern`, SQL `NULL`
/// otherwise.
///
/// `pattern` is a MySQL regular expression anchored at both ends. It is written
/// with `[.]` rather than `\.` deliberately: a backslash in MySQL's `REGEXP`
/// argument is a string escape as well as a regex one, and doubling it once more
/// through `format!` is a well-known way to end up matching any character.
fn mysql_guarded_cast(expr: &str, pattern: &str, sql_type: &str) -> String {
    format!("CASE WHEN {expr} REGEXP '{pattern}' THEN CAST({expr} AS {sql_type}) END")
}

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

/// Render `filter` for MySQL, or `None` when it contributes nothing.
///
/// Adds no bind parameters: [`crate::stats_filter`] inlines every literal, and
/// the only other values spliced in are `i64`s this process computed. The
/// caller's parameter list and its order are therefore untouched.
fn stats_filter_sql(filter: Option<&StatsFilter>, table_id: i64) -> Option<StatsFilterSql> {
    let rendered = filter?.render(&MySqlStatsDialect)?;
    // See the PostgreSQL provider's `stats_filter_sql` for why the partition
    // conjunct is applied inside the CTE body as well as on the outer `WHERE`.
    let partitions = filter
        .map(|filter| filter.render_partition_prefilters(&MySqlStatsDialect, table_id))
        .unwrap_or_default();
    let cte_partitions = partitions
        .iter()
        .map(|prefilter| {
            format!(
                "\n                          AND {}",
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

fn decode_view(row: &MySqlRow) -> Result<ViewMetadata> {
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

fn decode_table_file(row: &MySqlRow, snapshot_id: i64) -> Result<DuckLakeTableFile> {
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
            mapping_id: row.try_get(15).unwrap_or(None),
        },
        delete_file_id,
        delete_file,
        row_id_start: row.try_get(6)?,
        snapshot_id: Some(snapshot_id),
        begin_snapshot: row.try_get(16)?,
        schema_version: row.try_get(18)?,
        partial_max: row.try_get(17)?,
        max_row_count: row.try_get(7)?,
        delete_count,
        partition_id: row.try_get(19)?,
        partition_values: Vec::new(),
    })
}

/// The file-lineage columns [`decode_table_file`] reads after `data.mapping_id`:
/// the file's `begin_snapshot`, `partial_max`, the schema version at its
/// `begin_snapshot`, and its `partition_id`, each NULL on a catalog predating
/// it (such a catalog holds no file it would describe). A partial file's rows
/// are filtered by their embedded snapshot below `partial_max`, so a reader
/// that drops these serves rows at snapshots before they existed.
fn file_lineage_columns(caps: SchemaCapabilities) -> String {
    let or_null = |present: bool, expr: &'static str| {
        if present {
            expr
        } else {
            "NULL"
        }
    };
    format!(
        "data.begin_snapshot, {} AS partial_max, {} AS schema_version, {} AS partition_id",
        or_null(caps.data_file_partial_max, "data.partial_max"),
        or_null(caps.schema_versions, SQL_FILE_SCHEMA_VERSION),
        or_null(caps.data_file_partition_id, "data.partition_id"),
    )
}

/// Optional catalog-schema capabilities probed before CDC / inlined-data queries.
///
/// Older catalogs may lack the `partial_max` columns and the inlined-data
/// registry. CDC queries degrade the corresponding projections/predicates to
/// NULL, and inlined-data reads return empty when a capability is absent.
#[derive(Debug, Clone, Copy)]
struct SchemaCapabilities {
    /// `ducklake_data_file.partial_max` exists.
    data_file_partial_max: bool,
    /// `ducklake_delete_file.partial_max` exists.
    delete_file_partial_max: bool,
    /// The `ducklake_inlined_data_tables` registry exists.
    inlined_data_tables: bool,
    /// The `ducklake_view` table exists.
    views: bool,
    /// `ducklake_data_file.partition_id` exists.
    data_file_partition_id: bool,
    /// The `ducklake_schema_versions` ledger exists.
    schema_versions: bool,
}

impl SchemaCapabilities {
    fn all(&self) -> bool {
        self.data_file_partial_max
            && self.delete_file_partial_max
            && self.inlined_data_tables
            && self.views
            && self.data_file_partition_id
            && self.schema_versions
    }
}

/// MySQL-based metadata provider for DuckLake catalogs.
#[derive(Debug, Clone)]
pub struct MySqlMetadataProvider {
    pub pool: MySqlPool,
    // Positive-only memo of the optional-schema capability probes. `Arc` so
    // derived `Clone` shares the cache across provider clones.
    schema_capabilities: Arc<OnceLock<SchemaCapabilities>>,
    // The consistent read every catalog read runs on, when this provider is
    // bound to one (see `MetadataProvider::begin_consistent_read`).
    read: Option<Arc<ReadTransaction<MySql>>>,
    // Set once the catalog's layout version is found readable (see
    // `require_readable`). Shared across clones.
    readable: Arc<tokio::sync::OnceCell<()>>,
}

impl MySqlMetadataProvider {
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
                Err(error) if is_absent_inlined_deletion_table(&error) => Ok(Vec::new()),
                Err(error) => Err(error.into()),
            }
        })
    }

    /// Creates a new provider for an existing DuckLake catalog.
    pub async fn new(connection_string: &str) -> Result<Self> {
        let url = connection_string.to_string();
        let pool = crate::metadata_provider::connect_on_catalog_runtime(async move {
            MySqlPoolOptions::new()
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
    pub fn from_pool(pool: MySqlPool) -> Self {
        Self {
            pool,
            schema_capabilities: Arc::new(OnceLock::new()),
            read: None,
            readable: Arc::default(),
        }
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

    /// The connection for one catalog statement: the consistent read's while
    /// this provider is bound to an open one, else one from the pool. See
    /// [`catalog_connection`] for how long to hold it. The first refuses a
    /// catalog this release must not read.
    async fn connection(&self) -> Result<CatalogConnection<'_, MySql>> {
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

    /// Read the inlined row versions `selection` picks, one entry per physical
    /// inlined-data table with rows. See [`MetadataProvider::read_inlined_rows`].
    async fn read_inlined_rows_mysql(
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
            if let Some(mut rows) = read_mysql_inlined_table(
                &mut *self.connection().await?,
                table_id,
                &table,
                ledger,
                columns,
                selection,
                filter,
                shape,
            )
            .await?
            {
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

    /// Whether the catalog has the `ducklake_inlined_data_tables` registry, from
    /// the capability probe every inlined read uses. A catalog created before data
    /// inlining lacks it.
    pub(crate) async fn has_inlined_data_registry(&self) -> Result<bool> {
        Ok(self.schema_capabilities().await?.inlined_data_tables)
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
        let row: (i64, i64, i64, i64, i64, i64) = sqlx::query_as(
            "SELECT
               (SELECT COUNT(*) FROM information_schema.columns
                WHERE table_schema = DATABASE()
                  AND table_name = 'ducklake_data_file'
                  AND column_name = 'partial_max'),
               (SELECT COUNT(*) FROM information_schema.columns
                WHERE table_schema = DATABASE()
                  AND table_name = 'ducklake_delete_file'
                  AND column_name = 'partial_max'),
               (SELECT COUNT(*) FROM information_schema.tables
                WHERE table_schema = DATABASE()
                  AND table_name = 'ducklake_inlined_data_tables'),
               (SELECT COUNT(*) FROM information_schema.tables
                WHERE table_schema = DATABASE()
                  AND table_name = 'ducklake_view'),
               (SELECT COUNT(*) FROM information_schema.columns
                WHERE table_schema = DATABASE()
                  AND table_name = 'ducklake_data_file'
                  AND column_name = 'partition_id'),
               (SELECT COUNT(*) FROM information_schema.tables
                WHERE table_schema = DATABASE()
                  AND table_name = 'ducklake_schema_versions')",
        )
        .fetch_one(&mut *self.connection().await?)
        .await?;
        let caps = SchemaCapabilities {
            data_file_partial_max: row.0 > 0,
            delete_file_partial_max: row.1 > 0,
            inlined_data_tables: row.2 > 0,
            views: row.3 > 0,
            data_file_partition_id: row.4 > 0,
            schema_versions: row.5 > 0,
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
    ) -> Result<Vec<MySqlRow>> {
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
pub(crate) async fn catalog_state(pool: &MySqlPool) -> Result<CatalogState> {
    let read = sqlx::query_as(AssertSqlSafe(format!(
        "SELECT `key`, `value` FROM ducklake_metadata WHERE `key` IN {}",
        SINGLE_CATALOG.sql_keys()
    )))
    .fetch_all(pool)
    .await;
    let rows: Vec<(String, String)> = match read {
        Ok(rows) => rows,
        // ER_NO_SUCH_TABLE
        Err(sqlx::Error::Database(error)) if error.code().as_deref() == Some("42S02") => {
            return Ok(CatalogState::Absent);
        },
        Err(error) => return Err(error.into()),
    };
    classify(&rows, &SINGLE_CATALOG)
}

impl MetadataProvider for MySqlMetadataProvider {
    /// One pooled connection inside `START TRANSACTION READ ONLY` at
    /// `REPEATABLE READ`, whatever the server's default isolation level: InnoDB
    /// takes the snapshot at the transaction's first read.
    fn begin_consistent_read(&self) -> Result<Option<ConsistentRead>> {
        if self.read.as_ref().is_some_and(|read| read.is_open()) {
            return Ok(Some(ConsistentRead::within(Arc::new(self.clone()))));
        }
        block_on(self.require_readable())?;
        let read = Arc::new(block_on(ReadTransaction::begin(
            &self.pool,
            &[
                // Official DuckLake begins its metadata transaction at the
                // server's default isolation level. At `READ COMMITTED` each
                // statement would see the commits since the last, and a merge
                // between two pages of a listing would list rows twice; official
                // lists a table's files in one statement, so it does not need
                // this.
                "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ",
                "START TRANSACTION READ ONLY",
            ],
        ))?);
        let provider = Self {
            read: Some(Arc::clone(&read)),
            ..self.clone()
        };
        Ok(Some(ConsistentRead::new(Arc::new(provider), move || {
            Ok(block_on(read.commit())?)
        })))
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
            let scope_column_count: i64 = sqlx::query_scalar(
                "SELECT COUNT(*) FROM information_schema.columns \
                 WHERE table_schema = DATABASE() AND table_name = 'ducklake_metadata' \
                 AND column_name IN ('scope', 'scope_id')",
            )
            .fetch_one(&mut *self.connection().await?)
            .await?;
            let rows = if scope_column_count == 2 {
                sqlx::query("SELECT `key`, value, scope, scope_id FROM ducklake_metadata")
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
                sqlx::query("SELECT `key`, value FROM ducklake_metadata")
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
                    let timestamp: Option<NaiveDateTime> = row.try_get(1)?;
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
                        CAST(snapshot.snapshot_time AS CHAR) AS snapshot_time,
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
                 WHERE (BINARY changes.commit_extra_info = BINARY ?
                        OR instr(BINARY changes.commit_extra_info, BINARY ?) > 0)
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
                "SELECT view_id, schema_id, begin_snapshot, view_name, dialect, `sql`, column_aliases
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
                "SELECT COUNT(*) = 3 FROM information_schema.tables WHERE table_schema = DATABASE()
                 AND table_name IN ('ducklake_macro', 'ducklake_macro_impl', 'ducklake_macro_parameters')",
            )
            .fetch_one(&mut *connection)
            .await?;
            if !available {
                return Ok(Vec::new());
            }
            let rows = sqlx::query(
                "SELECT m.macro_id, m.schema_id, m.macro_name,
                        i.impl_id, i.dialect, i.`sql`, i.`type`,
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
            let rows = sqlx::query(
                "SELECT mapping.mapping_id, mapping.table_id, mapping.type,
                        name.column_id, name.source_name, name.target_field_id,
                        name.parent_column, name.is_partition
                 FROM ducklake_column_mapping AS mapping
                 JOIN ducklake_name_mapping AS name
                   ON name.mapping_id = mapping.mapping_id
                 WHERE mapping.mapping_id = ?
                 ORDER BY name.parent_column IS NOT NULL, name.parent_column, name.column_id",
            )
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
            let lineage = file_lineage_columns(self.schema_capabilities().await?);
            let rows = sqlx::query(AssertSqlSafe(format!(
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
                    data.mapping_id,
                    {lineage}
                FROM ducklake_data_file AS data
                LEFT JOIN ducklake_delete_file AS del
                    ON data.data_file_id = del.data_file_id
                    AND del.table_id = ?
                    AND ? >= del.begin_snapshot
                    AND (? < del.end_snapshot OR del.end_snapshot IS NULL)
                WHERE data.table_id = ?
                  AND ? >= data.begin_snapshot
                  AND (? < data.end_snapshot OR data.end_snapshot IS NULL)"
            )))
            .bind(table_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(table_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .fetch_all(&mut *self.connection().await?)
            .await?;

            let mut files = rows
                .iter()
                .map(|row| decode_table_file(row, snapshot_id))
                .collect::<Result<Vec<_>>>()?;
            // Enrich with per-file partition values. Compaction reads its
            // candidates through this path and must group by, and preserve,
            // each file's exact partition — without the values it would merge
            // across partitions and strip the assignment. Scoped by the
            // fetched id range; a catalog predating partition support simply
            // yields no rows.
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
            // The statistics filter narrows the list inside this query, before
            // LIMIT and with the `ORDER BY data.data_file_id` keyset ordering
            // intact. Filtering a fetched page instead would break the cursor in
            // `crate::table::FileMetadataPages`: a page whose candidates all
            // fail the filter comes back empty, which reads as "no files left",
            // and every matching file beyond it is never visited.
            let filter_sql = stats_filter_sql(filter, table_id);
            let lineage = file_lineage_columns(self.schema_capabilities().await?);
            let build_sql = |filter_sql: Option<&StatsFilterSql>| {
                let (cte, joins, conditions) = filter_sql.map_or(("", "", ""), |sql| {
                    (
                        sql.cte.as_str(),
                        sql.joins.as_str(),
                        sql.conditions.as_str(),
                    )
                });
                format!(
                    "{cte}SELECT data.data_file_id, data.path, data.path_is_relative,
                        data.file_size_bytes, data.footer_size, data.encryption_key,
                        data.row_id_start, data.record_count,
                        del.delete_file_id, del.path, del.path_is_relative,
                        del.file_size_bytes, del.footer_size, del.encryption_key,
                        del.delete_count,
                        data.mapping_id, {lineage}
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
                // run — most importantly one predating
                // `ducklake_file_column_stats`, where joining it is a hard error
                // — still lists its files. The retry uses the same parameters,
                // and a failure that is not the filter's fault surfaces from it.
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
                .map(|row| decode_table_file(row, snapshot_id))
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
            // the only one sqlx 0.9 can bind a `Vec<i64>` to). MySQL's
            // single-parameter shapes are worse than the inlining: `FIND_IN_SET`
            // over a comma-separated string is a per-row scan that no index on
            // `data_file_id` can serve, and a `JSON_TABLE` join would raise the
            // server floor to MySQL 8.0.4. Ids are `i64`, so inlining them adds
            // no bind parameter and the parameter lists stay as they are.
            //
            // Inlining does give every page a distinct query string, and sqlx
            // keys its per-connection prepared-statement cache on that string.
            // A fresh string costs a `COM_STMT_PREPARE` round trip that nothing
            // can amortize, since it will never be reused — so both queries
            // below are non-persistent whenever they carry ids, which has sqlx
            // close the statement after executing it instead of caching it. The
            // cache holds 100 statements by default and would otherwise fill
            // with per-page strings, evicting the listing query and everything
            // else the connection had prepared, adding a second prepare per
            // page to the one already paid.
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
        let rows = block_on(self.read_inlined_rows_mysql(
            table_id,
            columns,
            InlinedRowSelection::VisibleAt(snapshot_id),
            filter,
            InlinedReadShape::Scan,
        ))?;
        Ok(InlinedScanRead::from_rows(rows))
    }

    fn get_inlined_data_with_row_ids(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
    ) -> Result<Vec<DuckLakeInlinedData>> {
        let rows = block_on(self.read_inlined_rows_mysql(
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
        block_on(self.read_inlined_rows_mysql(
            table_id,
            columns,
            selection,
            filter,
            InlinedReadShape::Changes,
        ))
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
                        inlined_version_snapshot_sql(&table, mysql_lookup(ledger))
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
                        inlined_version_snapshot_sql(&table, mysql_lookup(ledger))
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
                read_mysql_inlined_table(
                    &mut *self.connection().await?,
                    table_id,
                    &table,
                    ledger,
                    &columns,
                    InlinedRowSelection::WrittenUpTo(snapshot_id),
                    None,
                    InlinedReadShape::Flush,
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
                Err(error) if is_absent_inlined_deletion_table(&error) => return Ok(Vec::new()),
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
                Err(error) if is_absent_inlined_deletion_table(&error) => Ok(Vec::new()),
                Err(error) => Err(error.into()),
            }
        })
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
                "SELECT view_id, schema_id, begin_snapshot, view_name, dialect, `sql`, column_aliases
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
            // MySQL doesn't support SELECT EXISTS(...) the same way PostgreSQL does
            // Use COUNT instead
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
            let result =
                match target {
                    TagTarget::Object {
                        object_id,
                        ..
                    } => {
                        sqlx::query(
                            "SELECT begin_snapshot, end_snapshot, `key`, value FROM ducklake_tag
                     WHERE object_id = ? AND ? >= begin_snapshot
                       AND (? < end_snapshot OR end_snapshot IS NULL)
                     ORDER BY `key`",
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
                    } => sqlx::query(
                        "SELECT begin_snapshot, end_snapshot, `key`, value FROM ducklake_column_tag
                     WHERE table_id = ? AND column_id = ? AND ? >= begin_snapshot
                       AND (? < end_snapshot OR end_snapshot IS NULL)
                     ORDER BY `key`",
                    )
                    .bind(table_id)
                    .bind(column_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .fetch_all(&mut *self.connection().await?)
                    .await,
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
                        v.dialect, v.`sql`, v.column_aliases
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
                "SELECT object_id, begin_snapshot, end_snapshot, `key`, value FROM ducklake_tag
                 WHERE ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY object_id, `key`",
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
                "SELECT table_id, column_id, begin_snapshot, end_snapshot, `key`, value
                 FROM ducklake_column_tag
                 WHERE ? >= begin_snapshot
                   AND (? < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY table_id, column_id, `key`",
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
            // (they cannot contain partial files).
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
                    data.mapping_id
                FROM ducklake_data_file AS data
                WHERE data.table_id = ?
                  AND data.begin_snapshot <= ?
                  AND (data.begin_snapshot >= ?
                       OR ({pm} IS NOT NULL AND {pm} >= ?))
                ORDER BY data.begin_snapshot"
            )))
            .bind(table_id)
            .bind(end_snapshot)
            .bind(start_snapshot)
            .bind(start_snapshot)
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
                        data_file_id: None,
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
            // MySQL equivalent of DuckDB's SQL_GET_DELETE_FILES_ADDED_BETWEEN_SNAPSHOTS
            // Uses LATERAL (supported in MySQL 8.0.14+) for previous delete file lookup
            //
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
    WHERE ddf.table_id = ?
      AND ddf.begin_snapshot <= ?
),

data_files AS (
    SELECT df.*
    FROM ducklake_data_file df
    WHERE df.table_id = ?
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
    WHERE ddf.table_id = ?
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
    NULL,
    NULL,
    NULL,
    NULL,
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
    WHERE ddf.table_id = ?
      AND ddf.data_file_id = data.data_file_id
      AND ddf.begin_snapshot <= data.end_snapshot
    ORDER BY ddf.begin_snapshot DESC
    LIMIT 1
) prev ON true
WHERE data.table_id = ?
  AND data.end_snapshot >= ?
  AND data.end_snapshot <= ?
"#,
            )
            // Part 1 bindings: table_id (current_delete), end, table_id
            // (data_files), table_id (prev lateral)
            .bind(table_id)
            .bind(end_snapshot)
            .bind(table_id)
            .bind(table_id)
            // Part 2 bindings: table_id (prev lateral), table_id (data), start_snapshot, end_snapshot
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
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{BinaryExpr, Column, lit};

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
        let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
        let columns = vec![DuckLakeTableColumn::new(7, "a".to_string(), "int32".to_string(), true)];
        let filter = lower_predicate(&predicate, &schema, &columns).expect("lowered");
        let sql = stats_filter_sql(Some(&filter), 42).expect("rendered");
        println!("CTE:\n{}", sql.cte);
        println!("JOINS:{}", sql.joins);
        println!("CONDITIONS:{}", sql.conditions);

        assert!(
            sql.cte
                .starts_with("WITH col_7_stats AS (SELECT data_file_id, ")
        );
        assert!(sql.cte.contains(
            "min_value, max_value, CASE WHEN value_count = 0 AND null_count = 0 THEN NULL \
             ELSE value_count END AS value_count"
        ));
        assert!(sql.cte.contains("WHERE column_id = 7 AND table_id = 42)"));
        assert!(
            sql.joins
                .contains("LEFT JOIN col_7_stats ON col_7_stats.data_file_id = data.data_file_id")
        );
        // The guard and the cast sit in the CTE body, over the unqualified
        // column, and the condition names the one output column they produce.
        assert!(
            sql.cte.contains(
                "CASE WHEN max_value REGEXP '^-?[0-9]{1,20}$' \
                 THEN CAST(max_value AS DECIMAL(65, 0)) END AS max_value_1"
            ),
            "{}",
            sql.cte
        );
        assert!(
            sql.conditions.contains("col_7_stats.max_value_1 > 5"),
            "{}",
            sql.conditions
        );
        assert!(!sql.conditions.contains("CAST("), "{}", sql.conditions);
        assert!(sql.conditions.trim_end().ends_with(") IS NOT FALSE"));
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
        let sql = stats_filter_sql(Some(&filter), 42).expect("rendered");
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
                 AND CONVERT(part_0_values.partition_value USING utf8mb4) \
                 COLLATE utf8mb4_0900_bin NOT IN ('5') \
                 AND CONVERT(part_0_values.partition_value USING utf8mb4) \
                 COLLATE utf8mb4_0900_bin \
                 = REGEXP_SUBSTR(CONVERT(part_0_values.partition_value USING utf8mb4) \
                 COLLATE utf8mb4_0900_bin, '^-?[0-9]+') \
                 AND CONVERT(part_0_values.partition_value USING utf8mb4) \
                 COLLATE utf8mb4_0900_bin NOT LIKE '0_%' \
                 AND CONVERT(part_0_values.partition_value USING utf8mb4) \
                 COLLATE utf8mb4_0900_bin NOT LIKE '-0%')"
            ),
            "{}",
            sql.conditions
        );
    }

    /// MySQL has no CTE materialization modifier: `WITH ... AS MATERIALIZED` is
    /// a syntax error there, and one would cost the whole narrowed listing
    /// rather than just the modifier. The other dialects declare the CTE with
    /// one, so this is the seam that has to stay empty.
    #[test]
    fn cte_is_not_materialized() {
        let column = Arc::new(Column::new("a", 0)) as Arc<dyn PhysicalExpr>;
        let predicate =
            Arc::new(BinaryExpr::new(column, Operator::Gt, lit(5i32))) as Arc<dyn PhysicalExpr>;
        let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
        let columns = vec![DuckLakeTableColumn::new(7, "a".to_string(), "int32".to_string(), true)];
        let filter = lower_predicate(&predicate, &schema, &columns).expect("lowered");
        let sql = stats_filter_sql(Some(&filter), 42).expect("rendered");
        assert!(
            sql.cte.starts_with("WITH col_7_stats AS (SELECT "),
            "{}",
            sql.cte
        );
        assert!(!sql.cte.contains("MATERIALIZED"), "{}", sql.cte);
    }

    /// A raw string bound is compared byte-wise, never under the connection's
    /// default case- and accent-insensitive collation.
    #[test]
    fn compares_string_bounds_byte_wise() {
        let column = Arc::new(Column::new("s", 0)) as Arc<dyn PhysicalExpr>;
        let predicate =
            Arc::new(BinaryExpr::new(column, Operator::Eq, lit("apple"))) as Arc<dyn PhysicalExpr>;
        let schema = Schema::new(vec![Field::new("s", DataType::Utf8, true)]);
        let columns =
            vec![DuckLakeTableColumn::new(3, "s".to_string(), "varchar".to_string(), true)];
        let filter = lower_predicate(&predicate, &schema, &columns).expect("lowered");
        let sql = stats_filter_sql(Some(&filter), 1).expect("rendered");
        assert!(
            sql.cte.contains(
                "CONVERT(min_value USING utf8mb4) COLLATE utf8mb4_0900_bin AS min_value_1, \
                 CONVERT(max_value USING utf8mb4) COLLATE utf8mb4_0900_bin AS max_value_1"
            ),
            "{}",
            sql.cte
        );
        assert!(
            sql.conditions
                .contains("'apple' BETWEEN col_3_stats.min_value_1 AND col_3_stats.max_value_1"),
            "{}",
            sql.conditions
        );
    }

    /// A date constant MySQL would refuse to convert is declined here instead:
    /// comparing a `DATE` against `'+12921-08-18'` is error 1525, which would
    /// cost the listing its filter entirely.
    #[test]
    fn declines_a_date_constant_outside_the_canonical_encoding() {
        let column = Arc::new(Column::new("d", 0)) as Arc<dyn PhysicalExpr>;
        let schema = Schema::new(vec![Field::new("d", DataType::Date32, true)]);
        let columns = vec![DuckLakeTableColumn::new(1, "d".to_string(), "date".to_string(), true)];
        let lower = |days: i32| {
            let predicate = Arc::new(BinaryExpr::new(
                Arc::clone(&column),
                Operator::Lt,
                datafusion::physical_expr::expressions::lit(
                    datafusion::common::ScalarValue::Date32(Some(days)),
                ),
            )) as Arc<dyn PhysicalExpr>;
            lower_predicate(&predicate, &schema, &columns).expect("lowered")
        };

        // 19_723 days after the epoch is 2024-01-01; 4_000_000 is 12921-08-18.
        let sql = stats_filter_sql(Some(&lower(19_723)), 1).expect("rendered");
        // Shape-guarded before the cast: MySQL's DATE parser normalises
        // `' 2020-01-01 '`, `2020/01/01` and `20200101`, so the stat has to be
        // pinned to the encoder's spelling before it is converted.
        assert!(
            sql.cte.contains("REGEXP_SUBSTR(") && sql.cte.contains("AS DATE) AS min_value_1"),
            "unexpected date CTE: {}",
            sql.cte
        );
        assert!(
            sql.conditions
                .contains("col_1_stats.min_value_1 < '2024-01-01'"),
            "unexpected date condition: {}",
            sql.conditions
        );
        assert!(stats_filter_sql(Some(&lower(4_000_000)), 1).is_none());
    }

    /// A nanosecond timestamp is compared as text, not cast.
    ///
    /// `DATETIME(6)` holds microseconds and rounds a longer fraction, which is
    /// monotonic but not injective — two distinct nanosecond instants can land
    /// on one microsecond, so a strict comparison that holds of the stored
    /// values comes back false. The encoded text is chronologically ordered at
    /// full precision, so comparing the strings answers the same question
    /// exactly. `stats_encode` trims trailing zeros, and the pattern refuses a
    /// fraction ending in `0`, because as text `.50` sorts above `.5` while
    /// naming the same instant.
    #[test]
    fn nanosecond_timestamps_are_compared_as_text() {
        let column = Arc::new(Column::new("t", 0)) as Arc<dyn PhysicalExpr>;
        let predicate = Arc::new(BinaryExpr::new(
            column,
            Operator::Lt,
            datafusion::physical_expr::expressions::lit(
                datafusion::common::ScalarValue::TimestampNanosecond(Some(1), None),
            ),
        )) as Arc<dyn PhysicalExpr>;
        let schema = Schema::new(vec![Field::new(
            "t",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            true,
        )]);
        let columns =
            vec![DuckLakeTableColumn::new(1, "t".to_string(), "timestamp_ns".to_string(), true)];
        let filter = lower_predicate(&predicate, &schema, &columns).expect("lowered");
        let spliced =
            stats_filter_sql(Some(&filter), 1).expect("a nanosecond timestamp pushes down");
        // The conversion sits in the CTE body and the comparison in the
        // condition, so both halves are read together.
        let sql = format!("{}{}", spliced.cte, spliced.conditions);

        // The constant keeps all nine digits, and nothing is cast.
        assert!(sql.contains("'1970-01-01 00:00:00.000000001'"), "{sql}");
        assert!(!sql.contains("CAST("), "nanosecond was cast: {sql}");
        // The stat side is pinned to the same encoding, byte-collated.
        assert!(
            sql.contains("= REGEXP_SUBSTR(") && sql.contains("([.][0-9]*[1-9])?'"),
            "the stat must be matched over its whole value, not to a `$` anchor: {sql}"
        );
        assert!(sql.contains("COLLATE utf8mb4_0900_bin"), "{sql}");
    }

    /// A constant holding a backslash never reaches the SQL as an escape.
    ///
    /// `'a\'` — the standard rendering — makes MySQL read the closing quote as
    /// escaped and the statement dies with error 1064. Doubling the backslash
    /// repairs that only under the default `sql_mode`: with
    /// `NO_BACKSLASH_ESCAPES` set, `'a\\'` is the two-character string `a\\`,
    /// which does not equal the value the writer stored and would prune a file
    /// that matches. The hexadecimal form has one meaning under both.
    #[test]
    fn backslash_bearing_constants_render_as_hex_literals() {
        let dialect = MySqlStatsDialect;
        assert_eq!(dialect.quote_literal("apple"), "'apple'");
        assert_eq!(dialect.quote_literal("a'b"), "'a''b'");
        assert_eq!(dialect.quote_literal("a\\"), "_utf8mb4 X'615C'");
        assert_eq!(dialect.quote_literal("a\\'"), "_utf8mb4 X'615C27'");
        // UTF-8 bytes, not code points: `é` is 0xC3 0xA9.
        assert_eq!(dialect.quote_literal("\u{e9}\\"), "_utf8mb4 X'C3A95C'");

        let column = Arc::new(Column::new("s", 0)) as Arc<dyn PhysicalExpr>;
        let predicate =
            Arc::new(BinaryExpr::new(column, Operator::Eq, lit("a\\"))) as Arc<dyn PhysicalExpr>;
        let schema = Schema::new(vec![Field::new("s", DataType::Utf8, true)]);
        let columns =
            vec![DuckLakeTableColumn::new(3, "s".to_string(), "varchar".to_string(), true)];
        let filter = lower_predicate(&predicate, &schema, &columns).expect("lowered");
        let sql = stats_filter_sql(Some(&filter), 1).expect("rendered");
        assert!(
            sql.conditions
                .contains("_utf8mb4 X'615C' BETWEEN col_3_stats.min_value_1"),
            "unexpected condition: {}",
            sql.conditions
        );
        assert!(
            sql.cte.contains(
                "CONVERT(min_value USING utf8mb4) COLLATE utf8mb4_0900_bin AS min_value_1"
            ),
            "unexpected CTE: {}",
            sql.cte
        );
        assert!(
            !sql.conditions.contains('\\'),
            "a backslash reached the SQL text: {}",
            sql.conditions
        );
    }

    /// The float guard bounds both digit runs, because `CAST` does not fail on a
    /// magnitude no `DOUBLE` holds — it saturates. Measured on MySQL 8:
    /// `CAST('1e+400' AS DOUBLE)` is `1.7976931348623157e308`,
    /// `CAST('1e-400' AS DOUBLE)` is `0`, and 400 nines is DBL_MAX again, all
    /// without an error the guard could see. Reading a bound that way is the
    /// "coerces it to a number" failure this dialect exists to prevent.
    #[test]
    fn the_float_guard_declines_magnitudes_mysql_would_saturate() {
        let column = Arc::new(Column::new("f", 0)) as Arc<dyn PhysicalExpr>;
        let predicate =
            Arc::new(BinaryExpr::new(column, Operator::Gt, lit(1.0f64))) as Arc<dyn PhysicalExpr>;
        let schema = Schema::new(vec![Field::new("f", DataType::Float64, true)]);
        let columns =
            vec![DuckLakeTableColumn::new(9, "f".to_string(), "double".to_string(), true)];
        let filter = lower_predicate(&predicate, &schema, &columns).expect("lowered");
        let sql = stats_filter_sql(Some(&filter), 1).expect("rendered");

        // Read the pattern out of the SQL the dialect actually emitted, so this
        // cannot drift from it.
        let (_, after) = sql
            .cte
            .split_once("REGEXP '")
            .expect("the float cast is guarded by a REGEXP");
        let (pattern, _) = after.split_once("' THEN").expect("guarded cast");
        let guard = regex::Regex::new(pattern).expect("a valid pattern");

        for admitted in
            ["0.0", "-1.5", "1e+16", "1e-20", "1.2345678901234568e+16", &"9".repeat(255)]
        {
            assert!(guard.is_match(admitted), "{admitted} should be admitted");
        }
        for declined in [
            // Saturating magnitudes: the reason the bounds exist.
            "1e+400",
            "1e-400",
            &"9".repeat(400),
            // Representable but past the margin, so declined rather than read.
            "1e+100",
            // The encoder's infinities, which MySQL would read as 0.
            "inf",
            "-inf",
            // Not this encoding at all.
            "nan",
            "0x10",
            " 1.0",
        ] {
            assert!(!guard.is_match(declined), "{declined} should be declined");
        }
    }
}
