//! User-Defined Table Functions (UDTFs) for DuckLake catalog metadata

use datafusion::catalog::TableFunctionImpl;
use datafusion::common::{Result as DataFusionResult, ScalarValue, plan_err};
use datafusion::datasource::TableProvider;
use datafusion::logical_expr::Expr;
use std::sync::Arc;

use crate::information_schema::{FilesTable, SnapshotsTable, TableInfoTable};
use crate::metadata_provider::{
    MetadataProvider, parse_snapshot_timestamp, require_snapshot, require_snapshot_in_sequence,
    resolve_snapshot_at_or_after, resolve_snapshot_at_or_before,
};
use crate::path_resolver::{parse_object_store_url, resolve_path};
use crate::table::DuckLakeTable;
use crate::table_changes::{TableChangesTable, TableInsertionsTable};
use crate::table_deletions::TableDeletionsTable;

#[derive(Debug)]
pub struct DucklakeSnapshotsFunction {
    provider: Arc<dyn MetadataProvider>,
}

impl DucklakeSnapshotsFunction {
    pub fn new(provider: Arc<dyn MetadataProvider>) -> Self {
        Self {
            provider,
        }
    }
}

impl TableFunctionImpl for DucklakeSnapshotsFunction {
    fn call(&self, exprs: &[Expr]) -> DataFusionResult<Arc<dyn TableProvider>> {
        if !exprs.is_empty() {
            return plan_err!("ducklake_snapshots() takes no arguments");
        }

        Ok(Arc::new(SnapshotsTable::new(self.provider.clone())))
    }
}

#[derive(Debug)]
pub struct DucklakeTableInfoFunction {
    provider: Arc<dyn MetadataProvider>,
}

impl DucklakeTableInfoFunction {
    pub fn new(provider: Arc<dyn MetadataProvider>) -> Self {
        Self {
            provider,
        }
    }
}

impl TableFunctionImpl for DucklakeTableInfoFunction {
    fn call(&self, exprs: &[Expr]) -> DataFusionResult<Arc<dyn TableProvider>> {
        if !exprs.is_empty() {
            return plan_err!("ducklake_table_info() takes no arguments");
        }

        Ok(Arc::new(TableInfoTable::new(self.provider.clone())))
    }
}

#[derive(Debug)]
pub struct DucklakeListFilesFunction {
    provider: Arc<dyn MetadataProvider>,
}

impl DucklakeListFilesFunction {
    pub fn new(provider: Arc<dyn MetadataProvider>) -> Self {
        Self {
            provider,
        }
    }
}

impl TableFunctionImpl for DucklakeListFilesFunction {
    fn call(&self, exprs: &[Expr]) -> DataFusionResult<Arc<dyn TableProvider>> {
        if !exprs.is_empty() {
            return plan_err!("ducklake_list_files() takes no arguments");
        }

        Ok(Arc::new(FilesTable::new(self.provider.clone())))
    }
}

#[derive(Debug)]
pub struct DucklakeTableAtFunction {
    provider: Arc<dyn MetadataProvider>,
}

impl DucklakeTableAtFunction {
    pub fn new(provider: Arc<dyn MetadataProvider>) -> Self {
        Self {
            provider,
        }
    }
}

impl TableFunctionImpl for DucklakeTableAtFunction {
    fn call(&self, exprs: &[Expr]) -> DataFusionResult<Arc<dyn TableProvider>> {
        const FN_NAME: &str = "ducklake_table_at";
        if exprs.len() != 3 {
            return plan_err!(
                "{FN_NAME}() requires 3 arguments: \
                 {FN_NAME}('schema', 'table', version_or_timestamp)"
            );
        }
        let string_arg = |expr: &Expr, name: &str| match expr {
            Expr::Literal(ScalarValue::Utf8(Some(value)), _) => Ok(value.clone()),
            _ => plan_err!("{name} of {FN_NAME}() must be a string literal"),
        };
        let schema_name = string_arg(&exprs[0], "schema")?;
        let table_name = string_arg(&exprs[1], "table")?;
        let snapshot_id = resolve_snapshot_bound(
            &self.provider,
            &exprs[2],
            FN_NAME,
            "version_or_timestamp",
            false,
        )?
        .require(self.provider.as_ref())?;

        let schema = self
            .provider
            .get_schema_by_name(&schema_name, snapshot_id)
            .map_err(|error| datafusion::error::DataFusionError::External(Box::new(error)))?
            .ok_or_else(|| {
                datafusion::error::DataFusionError::Plan(format!(
                    "Schema '{schema_name}' does not exist at snapshot {snapshot_id}"
                ))
            })?;
        let table = self
            .provider
            .get_table_by_name(schema.schema_id, &table_name, snapshot_id)
            .map_err(|error| datafusion::error::DataFusionError::External(Box::new(error)))?
            .ok_or_else(|| {
                datafusion::error::DataFusionError::Plan(format!(
                    "Table '{schema_name}.{table_name}' does not exist at snapshot {snapshot_id}"
                ))
            })?;
        let data_path = self
            .provider
            .get_data_path()
            .map_err(|error| datafusion::error::DataFusionError::External(Box::new(error)))?;
        let (object_store_url, catalog_path) = parse_object_store_url(&data_path)
            .map_err(|error| datafusion::error::DataFusionError::External(Box::new(error)))?;
        let schema_path = resolve_path(&catalog_path, &schema.path, schema.path_is_relative)
            .map_err(|error| datafusion::error::DataFusionError::External(Box::new(error)))?;
        let table_path = resolve_path(&schema_path, &table.path, table.path_is_relative)
            .map_err(|error| datafusion::error::DataFusionError::External(Box::new(error)))?;
        let provider = DuckLakeTable::new(
            table.table_id,
            table.table_name,
            Arc::clone(&self.provider),
            snapshot_id,
            Arc::new(object_store_url),
            table_path,
        )
        .map_err(|error| datafusion::error::DataFusionError::External(Box::new(error)))?;

        Ok(Arc::new(provider))
    }
}

#[derive(Debug)]
pub struct DucklakeTableChangesFunction {
    provider: Arc<dyn MetadataProvider>,
}

impl DucklakeTableChangesFunction {
    pub fn new(provider: Arc<dyn MetadataProvider>) -> Self {
        Self {
            provider,
        }
    }
}

/// Everything a CDC table function needs about its target table.
pub(crate) struct CdcTableContext {
    pub(crate) table_id: i64,
    pub(crate) object_store_url: datafusion::execution::object_store::ObjectStoreUrl,
    pub(crate) table_path: String,
    pub(crate) table_schema: Arc<arrow::datatypes::Schema>,
    /// The columns the `table_schema` was built from, carrying the field ids each
    /// data file's columns are resolved by.
    pub(crate) columns: Vec<crate::metadata_provider::DuckLakeTableColumn>,
}

/// Split `'schema.table'` (defaulting to schema `main`).
fn parse_table_name(table_name: &str) -> (&str, &str) {
    if let Some(dot_pos) = table_name.find('.') {
        (&table_name[..dot_pos], &table_name[dot_pos + 1..])
    } else {
        ("main", table_name)
    }
}

/// A snapshot bound argument, resolved to a snapshot id.
#[derive(Debug, Clone, Copy)]
struct SnapshotBound {
    snapshot_id: i64,
    /// Whether the argument was an integer version, which has to name a
    /// snapshot the catalog holds. A timestamp resolves to one that exists, or
    /// for a START later than every snapshot to the id after the newest.
    is_version: bool,
}

impl SnapshotBound {
    /// The bound's snapshot id. An integer version that is negative, past the
    /// head or expired fails as official's does (`No snapshot found at version
    /// N`).
    fn require(self, provider: &dyn MetadataProvider) -> DataFusionResult<i64> {
        if !self.is_version {
            return Ok(self.snapshot_id);
        }
        require_snapshot(provider, self.snapshot_id)
            .map_err(|error| datafusion::error::DataFusionError::Plan(error.to_string()))
    }

    /// [`Self::require`] for a catalog whose snapshot ids are not
    /// consecutive: an integer version has to lie inside its id sequence.
    fn require_in_sequence(self, provider: &dyn MetadataProvider) -> DataFusionResult<i64> {
        if !self.is_version {
            return Ok(self.snapshot_id);
        }
        require_snapshot_in_sequence(provider, self.snapshot_id)
            .map_err(|error| datafusion::error::DataFusionError::Plan(error.to_string()))
    }
}

/// Resolve a snapshot bound argument: an integer snapshot id, or a timestamp
/// (a string literal or a `TIMESTAMP '...'` cast) resolved against the
/// catalog's snapshot times: a START bound resolves to the FIRST snapshot
/// at-or-after the timestamp, an END bound to the LAST snapshot at-or-before
/// it. A timestamp later than the current time is refused, and a START later
/// than every snapshot resolves to the id after the newest one. A NULL is
/// refused. An integer id is returned unchecked; [`SnapshotBound::require`]
/// checks it.
fn resolve_snapshot_bound(
    provider: &Arc<dyn MetadataProvider>,
    expr: &Expr,
    fn_name: &str,
    arg_name: &str,
    is_start: bool,
) -> DataFusionResult<SnapshotBound> {
    let version = |snapshot_id: i64| SnapshotBound {
        snapshot_id,
        is_version: true,
    };
    // `TIMESTAMP '...'` parses as a cast around a literal; unwrap it.
    let mut expr = expr;
    while let Expr::Cast(cast) = expr {
        expr = cast.expr.as_ref();
    }
    let ts: chrono::NaiveDateTime = match expr {
        Expr::Literal(value, _) if value.is_null() => {
            return plan_err!("Snapshot identifier cannot be NULL");
        },
        Expr::Literal(ScalarValue::Int64(Some(v)), _) => return Ok(version(*v)),
        Expr::Literal(ScalarValue::Int32(Some(v)), _) => return Ok(version(*v as i64)),
        Expr::Literal(ScalarValue::Utf8(Some(s)), _) => match parse_snapshot_timestamp(s) {
            Some(ts) => ts,
            None => {
                return plan_err!(
                    "{arg_name} of {fn_name}() is not a valid timestamp: '{s}' \
                     (expected 'YYYY-MM-DD[ HH:MM:SS[.ffffff]][+HH[:MM]]', UTC without an offset)"
                );
            },
        },
        Expr::Literal(other, _) => {
            let unit_and_value = match other {
                ScalarValue::TimestampSecond(Some(v), _) => Some((*v, 1_000_000_000i64)),
                ScalarValue::TimestampMillisecond(Some(v), _) => Some((*v, 1_000_000)),
                ScalarValue::TimestampMicrosecond(Some(v), _) => Some((*v, 1_000)),
                ScalarValue::TimestampNanosecond(Some(v), _) => Some((*v, 1)),
                _ => None,
            };
            match unit_and_value {
                Some((v, factor)) => {
                    let nanos = v.saturating_mul(factor);
                    match chrono::DateTime::from_timestamp(
                        nanos.div_euclid(1_000_000_000),
                        (nanos.rem_euclid(1_000_000_000)) as u32,
                    ) {
                        Some(dt) => dt.naive_utc(),
                        None => {
                            return plan_err!(
                                "{arg_name} of {fn_name}() is out of timestamp range"
                            );
                        },
                    }
                },
                None => {
                    return plan_err!(
                        "{arg_name} of {fn_name}() must be an integer snapshot id or a \
                         timestamp literal"
                    );
                },
            }
        },
        _ => {
            return plan_err!(
                "{arg_name} of {fn_name}() must be an integer snapshot id or a timestamp \
                 literal"
            );
        },
    };

    let resolved = if is_start {
        resolve_snapshot_at_or_after(provider.as_ref(), ts)
    } else {
        resolve_snapshot_at_or_before(provider.as_ref(), ts)
    };
    resolved
        .map(|snapshot_id| SnapshotBound {
            snapshot_id,
            is_version: false,
        })
        .map_err(|error| datafusion::error::DataFusionError::Plan(format!("{fn_name}(): {error}")))
}

/// Parse the common `('schema.table', start, end)` argument list of the CDC
/// table functions and resolve the target table.
fn parse_cdc_args(
    provider: &Arc<dyn MetadataProvider>,
    exprs: &[Expr],
    fn_name: &str,
) -> DataFusionResult<(i64, i64, CdcTableContext)> {
    if exprs.len() != 3 {
        return plan_err!(
            "{fn_name}() requires 3 arguments: \
             {fn_name}('schema.table', start_snapshot, end_snapshot)"
        );
    }
    let table_name = match &exprs[0] {
        Expr::Literal(ScalarValue::Utf8(Some(name)), _) => name.clone(),
        _ => {
            return plan_err!(
                "First argument to {fn_name}() must be a string literal \
                 (e.g., 'main.users' or 'users')"
            );
        },
    };
    let start_bound = resolve_snapshot_bound(provider, &exprs[1], fn_name, "start_snapshot", true)?;
    let end_bound = resolve_snapshot_bound(provider, &exprs[2], fn_name, "end_snapshot", false)?;
    // Official checks the end version, resolves the table at it, and then
    // checks the start version, so an error names what official's names. A
    // window whose start is after its end holds no change, when both exist.
    // A multi-catalog store, which official does not have, numbers the
    // snapshots of all its catalogs in one sequence: an id inside that
    // sequence that is none of this catalog's snapshots is still a point in
    // its history, and bounds a window there. A negative id, or one past the
    // newest snapshot of the store, fails as official's does.
    let versions_name_snapshots = provider.snapshot_ids_are_consecutive();
    let require = |bound: SnapshotBound| {
        if versions_name_snapshots {
            bound.require(provider.as_ref())
        } else {
            bound.require_in_sequence(provider.as_ref())
        }
    };
    let end_snapshot = require(end_bound)?;
    // A change feed reports against the schema as of the window's END snapshot —
    // the table and its schema included, not only its columns. Resolving them at
    // the CURRENT snapshot instead makes a window over a since-dropped table
    // unreadable, even though every snapshot in it still has the table, and makes
    // a window that predates a table's creation resolve to a table it should not
    // see. Official DuckLake resolves at the end snapshot and reports "does not
    // exist at version N" beyond it.
    let (schema_name, table_name_only) = parse_table_name(&table_name);
    let schema = provider
        .get_schema_by_name(schema_name, end_snapshot)
        .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?
        .ok_or_else(|| {
            datafusion::error::DataFusionError::Plan(format!(
                "Schema '{schema_name}' does not exist at snapshot {end_snapshot}"
            ))
        })?;
    let table = provider
        .get_table_by_name(schema.schema_id, table_name_only, end_snapshot)
        .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?
        .ok_or_else(|| {
            datafusion::error::DataFusionError::Plan(format!(
                "Table '{schema_name}.{table_name_only}' does not exist at snapshot \
                 {end_snapshot}"
            ))
        })?;
    let start_snapshot = require(start_bound)?;
    Ok((
        start_snapshot,
        end_snapshot,
        cdc_table_context(provider.as_ref(), &schema, &table, end_snapshot)?,
    ))
}

/// What a change feed over table `table` of schema `schema` needs, its columns
/// as of `end_snapshot`.
pub(crate) fn cdc_table_context(
    provider: &dyn MetadataProvider,
    schema: &crate::metadata_provider::SchemaMetadata,
    table: &crate::metadata_provider::TableMetadata,
    end_snapshot: i64,
) -> DataFusionResult<CdcTableContext> {
    let data_path = provider
        .get_data_path()
        .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?;
    let (object_store_url, catalog_path) = parse_object_store_url(&data_path)
        .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?;
    let schema_path = resolve_path(&catalog_path, &schema.path, schema.path_is_relative)
        .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?;
    let table_path = resolve_path(&schema_path, &table.path, table.path_is_relative)
        .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?;
    let fields = provider
        .get_table_fields(table.table_id, end_snapshot)
        .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?;
    // The full column records: a row written before a column was added reads
    // that column's `initial_default`, which the field list does not carry.
    let columns = provider
        .get_table_structure(table.table_id, end_snapshot)
        .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?;
    let table_schema = Arc::new(
        crate::types::build_arrow_schema_from_fields(&fields)
            .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?,
    );

    Ok(CdcTableContext {
        table_id: table.table_id,
        object_store_url,
        table_path,
        table_schema,
        columns,
    })
}

impl TableFunctionImpl for DucklakeTableChangesFunction {
    fn call(&self, exprs: &[Expr]) -> DataFusionResult<Arc<dyn TableProvider>> {
        let (start_snapshot, end_snapshot, ctx) =
            parse_cdc_args(&self.provider, exprs, "ducklake_table_changes")?;
        Ok(Arc::new(
            TableChangesTable::new(
                self.provider.clone(),
                ctx.table_id,
                start_snapshot,
                end_snapshot,
                Arc::new(ctx.object_store_url),
                ctx.table_path,
                ctx.table_schema,
            )
            .with_columns(ctx.columns),
        ))
    }
}

#[derive(Debug)]
pub struct DucklakeTableDeletionsFunction {
    provider: Arc<dyn MetadataProvider>,
}

impl DucklakeTableDeletionsFunction {
    pub fn new(provider: Arc<dyn MetadataProvider>) -> Self {
        Self {
            provider,
        }
    }
}

impl TableFunctionImpl for DucklakeTableDeletionsFunction {
    fn call(&self, exprs: &[Expr]) -> DataFusionResult<Arc<dyn TableProvider>> {
        let (start_snapshot, end_snapshot, ctx) =
            parse_cdc_args(&self.provider, exprs, "ducklake_table_deletions")?;
        Ok(Arc::new(
            TableDeletionsTable::new(
                self.provider.clone(),
                ctx.table_id,
                start_snapshot,
                end_snapshot,
                Arc::new(ctx.object_store_url),
                ctx.table_path,
                ctx.table_schema,
            )
            .with_columns(ctx.columns),
        ))
    }
}

/// `ducklake_table_insertions('schema.table', start, end)`: every row added
/// in the inclusive snapshot window, with `(snapshot_id, rowid)` leading and
/// no `change_type` column — official DuckLake's insertions feed.
#[derive(Debug)]
pub struct DucklakeTableInsertionsFunction {
    provider: Arc<dyn MetadataProvider>,
}

impl DucklakeTableInsertionsFunction {
    pub fn new(provider: Arc<dyn MetadataProvider>) -> Self {
        Self {
            provider,
        }
    }
}

impl TableFunctionImpl for DucklakeTableInsertionsFunction {
    fn call(&self, exprs: &[Expr]) -> DataFusionResult<Arc<dyn TableProvider>> {
        let (start_snapshot, end_snapshot, ctx) =
            parse_cdc_args(&self.provider, exprs, "ducklake_table_insertions")?;
        Ok(Arc::new(
            TableInsertionsTable::new(
                self.provider.clone(),
                ctx.table_id,
                start_snapshot,
                end_snapshot,
                Arc::new(ctx.object_store_url),
                ctx.table_path,
                ctx.table_schema,
            )
            .with_columns(ctx.columns),
        ))
    }
}

/// Registers all ducklake_*() table functions with a SessionContext.
pub fn register_ducklake_functions(
    ctx: &datafusion::execution::context::SessionContext,
    provider: Arc<dyn MetadataProvider>,
) {
    ctx.register_udtf(
        "ducklake_snapshots",
        Arc::new(DucklakeSnapshotsFunction::new(provider.clone())),
    );
    ctx.register_udtf(
        "ducklake_table_info",
        Arc::new(DucklakeTableInfoFunction::new(provider.clone())),
    );
    ctx.register_udtf(
        "ducklake_list_files",
        Arc::new(DucklakeListFilesFunction::new(provider.clone())),
    );
    ctx.register_udtf(
        "ducklake_table_at",
        Arc::new(DucklakeTableAtFunction::new(provider.clone())),
    );
    ctx.register_udtf(
        "ducklake_table_changes",
        Arc::new(DucklakeTableChangesFunction::new(provider.clone())),
    );
    ctx.register_udtf(
        "ducklake_table_insertions",
        Arc::new(DucklakeTableInsertionsFunction::new(provider.clone())),
    );
    ctx.register_udtf(
        "ducklake_table_deletions",
        Arc::new(DucklakeTableDeletionsFunction::new(provider.clone())),
    );
}

/// Registers the ducklake_*() table functions that write to a catalog:
/// `ducklake_flush_inlined_data`.
///
/// Opt-in, and separate from [`register_ducklake_functions`], because these
/// functions commit catalog changes from a `SELECT`: a session built with
/// `SQLOptions::with_allow_dml(false)` still runs them, since DataFusion
/// treats a table function as a read. Register them only in sessions whose SQL
/// may change the catalog. The `CALL ducklake_flush_inlined_data(...)` form
/// through [`crate::execute_ducklake_sql`] needs no registration.
#[cfg(feature = "write")]
pub fn register_ducklake_maintenance_functions(
    ctx: &datafusion::execution::context::SessionContext,
) {
    ctx.register_udtf(
        "ducklake_flush_inlined_data",
        Arc::new(crate::inlined_flush::DucklakeFlushInlinedDataFunction),
    );
}

#[cfg(test)]
mod snapshot_bound_tests {
    use crate::metadata_provider::parse_snapshot_timestamp;

    #[test]
    fn parses_backend_snapshot_time_formats() {
        for raw in [
            "2026-07-16 12:34:56.123456",
            "2026-07-16 12:34:56",
            "2026-07-16T12:34:56.123456",
            "2026-07-16 12:34:56+00",
            "2026-07-16 12:34:56+00:00",
            "2026-07-16 12:34:56 UTC",
            "2026-07-16T12:34:56Z",
        ] {
            assert!(
                parse_snapshot_timestamp(raw).is_some(),
                "failed to parse {raw:?}"
            );
        }
        // A bare date is midnight UTC.
        assert_eq!(
            parse_snapshot_timestamp("2026-07-16").unwrap(),
            parse_snapshot_timestamp("2026-07-16 00:00:00").unwrap()
        );
    }

    /// Every UTC offset form PostgreSQL and DuckDB print a `TIMESTAMPTZ` with
    /// (`+05:30` in `Asia/Kolkata`, `+00:19:32` for Amsterdam's 1930s mean
    /// time, `-03` in `America/Sao_Paulo`) reads as the same UTC instant.
    #[test]
    fn offsets_convert_to_utc() {
        let utc = parse_snapshot_timestamp("2026-07-16 12:00:00.5").unwrap();
        for raw in [
            "2026-07-16 17:30:00.5+05:30",
            "2026-07-16 17:30:00.5+0530",
            "2026-07-16 09:00:00.5-03",
            "2026-07-16T09:00:00.5-03:00",
            "2026-07-16 12:19:32.5+00:19:32",
            "2026-07-16 12:00:00.5Z",
            "2026-07-17 01:45:00.5+13:45",
        ] {
            assert_eq!(parse_snapshot_timestamp(raw), Some(utc), "{raw:?}");
        }
        for raw in ["2026-07-16 12:00:00+5", "2026-07-16 12:00:00+05:3", "2026-07-16 12:00:00+aa"] {
            assert!(parse_snapshot_timestamp(raw).is_none(), "{raw:?}");
        }
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse_snapshot_timestamp("not a time").is_none());
        assert!(parse_snapshot_timestamp("").is_none());
    }
}
