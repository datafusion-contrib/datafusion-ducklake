//! PostgreSQL implementation of [`MetadataWriter`], multicatalog-aware from day one.
//!
//! Each `PostgresMetadataWriter` instance is bound to a single `catalog_id`. All
//! snapshot and schema inserts are paired with mapping-table inserts in the same
//! transaction, so cross-catalog isolation is enforced at write time.
//!
//! Schema-version allocation is per-catalog dense: a writer computes the next
//! `schema_version` under `FOR UPDATE` on the catalog's mapping rows, bumps on DDL
//! (table create or column-set change), and carries forward on DML (Append/Replace
//! with unchanged columns).

use crate::Result;
use crate::catalog_version::{
    CatalogState, Layout, MULTICATALOG, require_migratable, require_writable,
};
use crate::error::{TypeChangeOperation, TypeChangeWriteMode};
use crate::inlined_reclaim::SUPERSEDED_INLINED_TABLES_SQL;
use crate::metadata_provider::{InlinedSystemColumns, TagObjectType, TagTarget, block_on};
use crate::metadata_provider_postgres::catalog_state;
use crate::metadata_provider_postgres::{catalog_inlined_system_columns, inlined_table_layout};
use crate::metadata_writer::CarriedTags;
use crate::metadata_writer::{
    ColumnDef, ColumnStat, CommitIds, ConflictScope, DataFileInfo, DeleteFileEntry, DeleteFileInfo,
    ExistingCatalogColumn, INLINED_INDEX_COLUMNS_SETTING, InlinedRowRef, MetadataWriter,
    MultiTableCommit, PromoteLayout, PromotedFile, SnapshotCommitMetadata, StagedTableData,
    StagedTableWrite, WriteMode, WriteSetupResult, assign_column_ids, catalog_column_defs,
    catalog_column_type_equal, catalog_column_type_requires_migration, catalog_columns_differ,
    encode_inlined_index_columns, inlined_delete_groups, live_inlined_index_columns,
    parse_inlined_index_columns, snapshot_has_change, staged_table_write_changes,
    table_storage_changes, table_write_changes, tag_change, top_level_column_ids,
    validate_delete_entries, validate_inlined_index_columns, validate_name,
};
use crate::metadata_writer::{
    DroppedDataFile, FileChanges, InlinedFileDelete, InlinedFlushFileDelete, OtherFileChanges,
    TableChanges, commit_conflict, enables_inlining, reject_reserved_inlining_columns,
    rewritten_delete_conflict, rewritten_deletes_snapshot, staged_conflict,
    validate_row_mutation_stage,
};
use crate::metadata_writer::{
    InlinedFlushDeleteFile, InlinedFlushTable, carried_row_id_start, inlined_flush_changes,
    inlined_flush_conflict, validate_inlined_flush,
};
use crate::partition::PartitionTransform;
use arrow::array::{
    Array, BinaryArray, BinaryViewArray, FixedSizeBinaryArray, IntervalMonthDayNanoArray,
    LargeBinaryArray, LargeStringArray, StringArray,
};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use sqlx::AssertSqlSafe;
use sqlx::QueryBuilder;
use sqlx::Row;
use sqlx::postgres::{PgPool, PgPoolOptions, Postgres};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;

pub(crate) const SQL_CREATE_INLINED_DATA_TABLES: &str =
    "CREATE TABLE IF NOT EXISTS ducklake_inlined_data_tables (
    table_id BIGINT,
    table_name VARCHAR,
    schema_version BIGINT
)";

const DEFAULT_MAX_CONNECTIONS: u32 = 5;

pub const DEFAULT_LOCK_TIMEOUT_MS: u32 = 30_000;

pub(crate) fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn inlined_postgres_type(data_type: &DataType, ducklake_type: &str) -> String {
    match data_type {
        DataType::Boolean => "BOOLEAN".to_string(),
        DataType::Int8 | DataType::Int16 => "SMALLINT".to_string(),
        DataType::Int32 => "INTEGER".to_string(),
        DataType::Int64 => "BIGINT".to_string(),
        DataType::UInt8 | DataType::UInt16 => "INTEGER".to_string(),
        DataType::UInt32 => "BIGINT".to_string(),
        DataType::UInt64 => "VARCHAR".to_string(),
        DataType::Float32 => "REAL".to_string(),
        DataType::Float64 => "DOUBLE PRECISION".to_string(),
        DataType::Decimal32(precision, scale)
        | DataType::Decimal64(precision, scale)
        | DataType::Decimal128(precision, scale)
        | DataType::Decimal256(precision, scale) => format!("DECIMAL({precision},{scale})"),
        DataType::Date32 => "VARCHAR".to_string(),
        DataType::Time32(_) | DataType::Time64(_) => "TIME".to_string(),
        DataType::Timestamp(_, _) => "VARCHAR".to_string(),
        DataType::Interval(_) => "INTERVAL".to_string(),
        DataType::FixedSizeBinary(16) if ducklake_type.trim().eq_ignore_ascii_case("uuid") => {
            "UUID".to_string()
        },
        // Official's native PostgreSQL type for `TIMETZ`.
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            if matches!(
                ducklake_type.trim().to_ascii_lowercase().as_str(),
                "timetz" | "time with time zone"
            ) =>
        {
            "TIME WITH TIME ZONE".to_string()
        },
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => "BYTEA".to_string(),
        _ => "VARCHAR".to_string(),
    }
}

// Nested values use reference DuckDB literal text so the shared parser and external readers
// agree.
fn postgres_type_inlines(data_type: &DataType) -> bool {
    crate::nested_inline::type_supports_inlining(data_type)
}

fn push_inlined_postgres_value(
    query: &mut QueryBuilder<Postgres>,
    array: &dyn Array,
    row: usize,
    sql_type: &str,
) -> Result<()> {
    if array.data_type() == &DataType::Interval(arrow::datatypes::IntervalUnit::MonthDayNano)
        && !array.is_null(row)
    {
        let value = array
            .as_any()
            .downcast_ref::<IntervalMonthDayNanoArray>()
            .expect("Arrow data type and array implementation agree")
            .value(row);
        if value.nanoseconds % 1_000 != 0 {
            return Err(crate::DuckLakeError::Unsupported(format!(
                "PostgreSQL INTERVAL cannot inline sub-microsecond nanoseconds: {}",
                value.nanoseconds
            )));
        }
    }
    if sql_type == "BYTEA" {
        if array.is_null(row) {
            query.push_bind(Option::<Vec<u8>>::None);
            return Ok(());
        }
        let value = match array.data_type() {
            DataType::Utf8 => array
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .as_bytes()
                .to_vec(),
            DataType::LargeUtf8 => array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .as_bytes()
                .to_vec(),
            DataType::Binary => array
                .as_any()
                .downcast_ref::<BinaryArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .to_vec(),
            DataType::LargeBinary => array
                .as_any()
                .downcast_ref::<LargeBinaryArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .to_vec(),
            DataType::BinaryView => array
                .as_any()
                .downcast_ref::<BinaryViewArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .to_vec(),
            DataType::FixedSizeBinary(_) => array
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .expect("Arrow data type and array implementation agree")
                .value(row)
                .to_vec(),
            _ => crate::metadata_writer::inlined_text_value(array, row)?.into_bytes(),
        };
        query.push_bind(value);
        return Ok(());
    }

    query.push("CAST(");
    if array.is_null(row) {
        query.push_bind(Option::<String>::None);
    } else {
        query.push_bind(crate::metadata_writer::inlined_text_value(array, row)?);
    }
    query.push(" AS ").push(sql_type).push(')');
    Ok(())
}

/// Each registered inlined data table of `table_id`, with its system column names.
pub(crate) async fn inlined_tables(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
) -> Result<Vec<(String, InlinedSystemColumns)>> {
    let names: Vec<String> = sqlx::query_scalar(
        "SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id = $1",
    )
    .bind(table_id)
    .fetch_all(&mut **tx)
    .await?;
    let mut tables = Vec::with_capacity(names.len());
    for name in names {
        let system = inlined_table_layout(&mut **tx, &name).await?.system;
        tables.push((name, system));
    }
    Ok(tables)
}

async fn postgres_inlined_index_columns(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
) -> Result<Vec<String>> {
    let value: Option<String> = sqlx::query_scalar(
        "SELECT value FROM ducklake_metadata
         WHERE key = $1 AND scope = 'table' AND scope_id = $2",
    )
    .bind(INLINED_INDEX_COLUMNS_SETTING)
    .bind(table_id)
    .fetch_optional(&mut **tx)
    .await?;
    let declared = parse_inlined_index_columns(value.as_deref().unwrap_or_default())?;
    let available = sqlx::query_scalar::<_, String>(
        "SELECT column_name FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL AND parent_column IS NULL",
    )
    .bind(table_id)
    .fetch_all(&mut **tx)
    .await?
    .into_iter()
    .collect::<std::collections::HashSet<_>>();
    Ok(live_inlined_index_columns(declared, &available))
}

async fn ensure_postgres_physical_indexes(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    physical_name: &str,
) -> Result<()> {
    let declared = postgres_inlined_index_columns(tx, table_id).await?;
    let physical_rows = sqlx::query(
        "SELECT column_name, data_type FROM information_schema.columns
         WHERE table_schema = current_schema() AND table_name = $1",
    )
    .bind(physical_name)
    .fetch_all(&mut **tx)
    .await?;
    let present = physical_rows
        .iter()
        .filter_map(|row| row.try_get::<String, _>(0).ok())
        .collect::<std::collections::HashSet<_>>();
    for column in declared.iter().map(String::as_str) {
        if !present.contains(column) {
            continue;
        }
        let index_name = format!("{physical_name}_{column}_idx");
        sqlx::query(AssertSqlSafe(format!(
            "CREATE INDEX IF NOT EXISTS {} ON {}({})",
            quote_ident(&index_name),
            quote_ident(physical_name),
            quote_ident(column),
        )))
        .execute(&mut **tx)
        .await?;
    }
    Ok(())
}

/// The standard DuckLake tables, one statement each. A statement that would
/// change an existing table checks the system catalogs first: `ALTER TABLE`
/// takes an `ACCESS EXCLUSIVE` lock and `CREATE INDEX` a `SHARE` lock before
/// finding there is nothing to do, and a migration applies every statement in
/// one transaction, which holds each lock it takes until it commits. `CREATE
/// TABLE IF NOT EXISTS` takes no lock on a table that exists.
///
/// Each index guard first drops an invalid index of its name: a `CREATE INDEX
/// CONCURRENTLY` that is interrupted leaves one behind, which `CREATE INDEX IF
/// NOT EXISTS` would skip forever — paying the maintenance cost on every write
/// with none of the read benefit. Dropping it makes an interrupted concurrent
/// build self-healing on the next migration.
pub(crate) const SQL_CREATE_STANDARD_TABLES: &[&str] = &[
    r#"CREATE TABLE IF NOT EXISTS ducklake_metadata (
        key VARCHAR NOT NULL,
        value VARCHAR NOT NULL,
        scope VARCHAR,
        scope_id BIGINT
    )"#,
    // A store from v0.6.0 and earlier has no `scope_id`, which the inlining
    // limit's table and catalog scopes are read from on every table commit.
    // The system catalogs are checked first: a bare `ADD COLUMN IF NOT EXISTS`
    // takes an `ACCESS EXCLUSIVE` lock even when the column exists. The `ALTER`
    // keeps `IF NOT EXISTS` for an initialization that passed the check while
    // another added the column: it waits for that one's lock, then skips.
    r#"DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = 'ducklake_metadata'::regclass
                  AND attname = 'scope'
                  AND NOT attisdropped
            ) THEN
                ALTER TABLE ducklake_metadata ADD COLUMN IF NOT EXISTS scope VARCHAR;
            END IF;
            IF NOT EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = 'ducklake_metadata'::regclass
                  AND attname = 'scope_id'
                  AND NOT attisdropped
            ) THEN
                ALTER TABLE ducklake_metadata ADD COLUMN IF NOT EXISTS scope_id BIGINT;
            END IF;
        END
    $$"#,
    // `next_file_id` is the snapshot's data file id watermark; see
    // `record_file_id_watermark`.
    r#"CREATE TABLE IF NOT EXISTS ducklake_snapshot (
        snapshot_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        snapshot_time TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
        schema_version BIGINT NOT NULL DEFAULT 0,
        next_file_id BIGINT
    )"#,
    r#"CREATE TABLE IF NOT EXISTS ducklake_schema (
        schema_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        schema_name VARCHAR NOT NULL,
        path VARCHAR NOT NULL DEFAULT '',
        path_is_relative BOOLEAN NOT NULL DEFAULT TRUE,
        begin_snapshot BIGINT NOT NULL,
        end_snapshot BIGINT,
        parent_schema_id BIGINT
    )"#,
    r#"CREATE TABLE IF NOT EXISTS ducklake_table (
        table_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        schema_id BIGINT NOT NULL,
        table_name VARCHAR NOT NULL,
        path VARCHAR NOT NULL DEFAULT '',
        path_is_relative BOOLEAN NOT NULL DEFAULT TRUE,
        begin_snapshot BIGINT NOT NULL,
        end_snapshot BIGINT
    )"#,
    // Multicatalog layout (NOT the upstream/DuckDB-readable single-catalog format,
    // so it is free to carry DB-level guarantees — design §4.1). `column_id` keeps
    // its IDENTITY (a global sequence the allocator reserves from), but is NO LONGER
    // a single-row PRIMARY KEY: a versioned / type-promoted column needs a second
    // row sharing the same `column_id`. Identity is the composite
    // (table_id, column_id, begin_snapshot); a partial unique index (below) enforces
    // at most one *live* version per field-id.
    r#"CREATE TABLE IF NOT EXISTS ducklake_view (
        view_id BIGINT,
        view_uuid UUID,
        begin_snapshot BIGINT,
        end_snapshot BIGINT,
        schema_id BIGINT,
        view_name VARCHAR,
        dialect VARCHAR,
        sql VARCHAR,
        column_aliases VARCHAR
    )"#,
    r#"CREATE TABLE IF NOT EXISTS ducklake_column (
        column_id BIGINT GENERATED ALWAYS AS IDENTITY,
        table_id BIGINT NOT NULL,
        column_name VARCHAR NOT NULL,
        column_type VARCHAR NOT NULL,
        column_order BIGINT NOT NULL,
        nulls_allowed BOOLEAN DEFAULT TRUE,
        parent_column BIGINT,
        initial_default VARCHAR,
        default_value VARCHAR,
        default_value_type VARCHAR,
        default_value_dialect VARCHAR,
        begin_snapshot BIGINT NOT NULL,
        end_snapshot BIGINT,
        PRIMARY KEY (table_id, column_id, begin_snapshot)
    )"#,
    // File ownership is NOT stored here: a reference to another catalog's file is
    // recorded in
    // `ducklake_catalog_data_file_reference` instead. See copy_legacy_file_ownership.
    r#"CREATE TABLE IF NOT EXISTS ducklake_data_file (
        data_file_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        table_id BIGINT NOT NULL,
        path VARCHAR NOT NULL,
        path_is_relative BOOLEAN NOT NULL DEFAULT TRUE,
        file_size_bytes BIGINT NOT NULL,
        footer_size BIGINT,
        encryption_key VARCHAR,
        record_count BIGINT,
        row_id_start BIGINT,
        mapping_id BIGINT,
        begin_snapshot BIGINT NOT NULL,
        end_snapshot BIGINT,
        partial_max BIGINT,
        partition_id BIGINT,
        row_group_count BIGINT
    )"#,
    // Per-table running counters maintained inside the writer's transaction
    // so concurrent writes hand out non-overlapping rowid ranges. `next_row_id`
    // increases monotonically over the table's lifetime (rowids are never
    // reused, even after end-snapshot); `record_count` and `file_size_bytes`
    // mirror the currently-visible totals so DuckDB's `ducklake_table_info`
    // aggregate sees correct numbers for tables this writer produced. Mirrors
    // the sqlite writer's `ducklake_table_stats`.
    r#"CREATE TABLE IF NOT EXISTS ducklake_table_stats (
        table_id BIGINT PRIMARY KEY,
        record_count BIGINT NOT NULL DEFAULT 0,
        next_row_id BIGINT NOT NULL DEFAULT 0,
        file_size_bytes BIGINT NOT NULL DEFAULT 0
    )"#,
    SQL_CREATE_INLINED_DATA_TABLES,
    // Per-file, per-column zone maps (DuckLake spec) — powers file pruning.
    // Column set mirrors the official extension and the SQLite writer.
    r#"CREATE TABLE IF NOT EXISTS ducklake_file_column_stats (
        data_file_id BIGINT NOT NULL,
        table_id BIGINT NOT NULL,
        column_id BIGINT NOT NULL,
        column_size_bytes BIGINT,
        value_count BIGINT,
        null_count BIGINT,
        min_value VARCHAR,
        max_value VARCHAR,
        contains_nan BOOLEAN,
        extra_stats VARCHAR,
        min_is_exact BOOLEAN,
        max_is_exact BOOLEAN
    )"#,
    // Postgres needs an index here that the DuckLake spec does not define. Every
    // planning read of this table filters `table_id` for equality and then walks
    // `data_file_id` as a range — the statistics page query in
    // `MulticatalogProvider` and the per-commit recomputation in this writer — so
    // without one a catalog pays a sequential scan of the whole table
    // on the planning path of every query, growing with the number of data files
    // ever written. The official extension leaves this to the operator on Postgres:
    // duckdb/ducklake#1147 taught its filter pushdown to use such an index but
    // deliberately does not create one. That is a reasonable default when a person
    // owns the catalog and a trap when a library does, so this writer creates it.
    //
    // Column order follows the predicates rather than convention: `table_id` is the
    // only equality, `data_file_id` is the only range (and the join key), and
    // `column_id` costs 8 bytes and lets the planner satisfy the `ORDER BY` without
    // a sort. `column_size_bytes` rides in INCLUDE for a column-size roll-up that
    // building a table no longer runs (#404); dropping it changes the layout.
    // `min_value` / `max_value` stay out on purpose: other clients writing the
    // same catalog bound their length by their own rules, and an INCLUDE payload
    // can be compressed but never moved out of line, so a wide pair would exceed
    // the btree tuple limit and fail the INSERT — turning a read optimisation into
    // a write outage.
    r#"DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_index
                       WHERE indexrelid = to_regclass('idx_file_column_stats_table_file_column')
                         AND NOT indisvalid) THEN
                DROP INDEX idx_file_column_stats_table_file_column;
            END IF;
            IF to_regclass('idx_file_column_stats_table_file_column') IS NULL THEN
                CREATE INDEX IF NOT EXISTS idx_file_column_stats_table_file_column
                    ON ducklake_file_column_stats (table_id, data_file_id, column_id)
                    INCLUDE (column_size_bytes);
            END IF;
        END
    $$"#,
    // The index above cannot serve a filtered listing's statistics CTEs
    // (`stats_filter_sql`), which read one column of one table:
    // `column_id = ? AND table_id = ?`, two equalities and no range. Behind
    // `data_file_id` the `column_id` key narrows nothing, so each CTE read every
    // statistic of the table, growing with files x columns (#403). This is the
    // shape duckdb/ducklake#1147 recommends for the same predicate.
    r#"DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_index
                       WHERE indexrelid = to_regclass('idx_file_column_stats_table_column')
                         AND NOT indisvalid) THEN
                DROP INDEX idx_file_column_stats_table_column;
            END IF;
            IF to_regclass('idx_file_column_stats_table_column') IS NULL THEN
                CREATE INDEX IF NOT EXISTS idx_file_column_stats_table_column
                    ON ducklake_file_column_stats (table_id, column_id);
            END IF;
        END
    $$"#,
    // Table-wide per-column roll-up (DuckLake spec) — feeds the optimizer.
    r#"CREATE TABLE IF NOT EXISTS ducklake_table_column_stats (
        table_id BIGINT NOT NULL,
        column_id BIGINT NOT NULL,
        contains_null BOOLEAN,
        contains_nan BOOLEAN,
        min_value VARCHAR,
        max_value VARCHAR,
        extra_stats VARCHAR,
        min_is_exact BOOLEAN,
        max_is_exact BOOLEAN
    )"#,
    r#"CREATE TABLE IF NOT EXISTS ducklake_delete_file (
        delete_file_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        data_file_id BIGINT NOT NULL,
        table_id BIGINT NOT NULL,
        path VARCHAR NOT NULL,
        path_is_relative BOOLEAN NOT NULL DEFAULT TRUE,
        file_size_bytes BIGINT NOT NULL,
        footer_size BIGINT,
        encryption_key VARCHAR,
        delete_count BIGINT,
        begin_snapshot BIGINT NOT NULL,
        end_snapshot BIGINT,
        -- Max embedded per-row snapshot of a cumulative delete file (current
        -- DuckLake spec). This crate's writer emits per-snapshot delete files
        -- and leaves it NULL; readers use it to window cumulative files by row.
        partial_max BIGINT,
        row_group_count BIGINT
    )"#,
    // An existing single-catalog Postgres catalog populated by another tool may
    // not have schema_version on ducklake_snapshot.
    r#"DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = 'ducklake_snapshot'::regclass
                  AND attname = 'schema_version'
                  AND NOT attisdropped
            ) THEN
                ALTER TABLE ducklake_snapshot
                ADD COLUMN IF NOT EXISTS schema_version BIGINT NOT NULL DEFAULT 0;
            END IF;
        END
    $$"#,
    // An existing store may predate the v1.0 partial-file marker. NULL means
    // "not a partial file", correct for every pre-compaction file.
    r#"DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = 'ducklake_data_file'::regclass
                  AND attname = 'partial_max'
                  AND NOT attisdropped
            ) THEN
                ALTER TABLE ducklake_data_file ADD COLUMN IF NOT EXISTS partial_max BIGINT;
            END IF;
        END
    $$"#,
    // A store from v0.5.0 and earlier has no `ducklake_delete_file.partial_max`.
    // The system catalogs are checked first: a bare `ADD COLUMN IF NOT EXISTS`
    // takes an `ACCESS EXCLUSIVE` lock even when the column exists. The `ALTER`
    // keeps `IF NOT EXISTS` for an initialization that passed the check while
    // another added the column: it waits for that one's lock, then skips.
    r#"DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = 'ducklake_delete_file'::regclass
                  AND attname = 'partial_max'
                  AND NOT attisdropped
            ) THEN
                ALTER TABLE ducklake_delete_file ADD COLUMN IF NOT EXISTS partial_max BIGINT;
            END IF;
        END
    $$"#,
    // An existing store may predate partitioning support. NULL means "not
    // partitioned", correct for every pre-partitioning file.
    r#"DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = 'ducklake_data_file'::regclass
                  AND attname = 'partition_id'
                  AND NOT attisdropped
            ) THEN
                ALTER TABLE ducklake_data_file ADD COLUMN IF NOT EXISTS partition_id BIGINT;
            END IF;
        END
    $$"#,
    // Per-snapshot change ledger (DuckLake spec).
    r#"CREATE TABLE IF NOT EXISTS ducklake_snapshot_changes (
        snapshot_id BIGINT PRIMARY KEY,
        changes_made VARCHAR,
        author VARCHAR,
        commit_message VARCHAR,
        commit_extra_info VARCHAR
    )"#,
    r#"DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = 'ducklake_snapshot_changes'::regclass
                  AND attname = 'changes_made'
                  AND attnotnull
            ) THEN
                ALTER TABLE ducklake_snapshot_changes ALTER COLUMN changes_made DROP NOT NULL;
            END IF;
        END
    $$"#,
    // Partition spec generations (DuckLake spec); end_snapshot NULL == active.
    // partition_id is IDENTITY so set_partition_spec allocates it via RETURNING
    // (like the other ids on the multicatalog path). No catalog_id needed —
    // scoped implicitly via table_id, exactly like ducklake_file_column_stats.
    r#"CREATE TABLE IF NOT EXISTS ducklake_partition_info (
        partition_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        table_id BIGINT NOT NULL,
        begin_snapshot BIGINT NOT NULL,
        end_snapshot BIGINT
    )"#,
    // Partition-key columns for a spec (DuckLake spec), ordered by partition_key_index.
    r#"CREATE TABLE IF NOT EXISTS ducklake_partition_column (
        partition_id BIGINT NOT NULL,
        table_id BIGINT NOT NULL,
        partition_key_index BIGINT NOT NULL,
        column_id BIGINT NOT NULL,
        transform VARCHAR NOT NULL
    )"#,
    // Per-file partition values (DuckLake spec): the value every row in the file
    // shares for a partition key, DuckDB-canonical VARCHAR (NULL is legal).
    r#"CREATE TABLE IF NOT EXISTS ducklake_file_partition_value (
        data_file_id BIGINT NOT NULL,
        table_id BIGINT NOT NULL,
        partition_key_index BIGINT NOT NULL,
        partition_value VARCHAR
    )"#,
    // The partition pre-filter (`crate::stats_filter`) reads this table once per
    // listing, restricted to one table's rows for one partition key. Unindexed
    // that is a scan of every table's partition values. Measured on PostgreSQL 18
    // over 409,600 rows (50 tables x 8,192 files), 72 ms without this index and
    // 6.8 ms with it; an independent rebuild of the same shape measured 79 ms and
    // 25 ms. The magnitude is fixture-bound, the direction is not, and either
    // index shape wins — the value column earns nothing here, because the
    // anti-join reads every row for the key regardless.
    // Both columns are fixed-width, deliberately — `partition_value`
    // is unbounded text, and indexing it would put a value's length between a
    // partitioned INSERT and success.
    r#"DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_index
                       WHERE indexrelid = to_regclass('idx_file_partition_value_table_key')
                         AND NOT indisvalid) THEN
                DROP INDEX idx_file_partition_value_table_key;
            END IF;
            IF to_regclass('idx_file_partition_value_table_key') IS NULL THEN
                CREATE INDEX IF NOT EXISTS idx_file_partition_value_table_key
                    ON ducklake_file_partition_value (table_id, partition_key_index);
            END IF;
        END
    $$"#,
    // Sort spec generations (DuckLake spec); end_snapshot NULL == active. sort_id
    // is IDENTITY so set_sort_spec allocates it via RETURNING (like partition_id).
    r#"CREATE TABLE IF NOT EXISTS ducklake_sort_info (
        sort_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        table_id BIGINT NOT NULL,
        begin_snapshot BIGINT NOT NULL,
        end_snapshot BIGINT
    )"#,
    // Sort-key expressions for a spec (DuckLake spec), ordered by sort_key_index.
    // expression is a sort expression in `dialect` (this crate produces bare column
    // names under `duckdb`); sort_direction ASC/DESC; null_order NULLS_FIRST/LAST.
    r#"CREATE TABLE IF NOT EXISTS ducklake_sort_expression (
        sort_id BIGINT NOT NULL,
        table_id BIGINT NOT NULL,
        sort_key_index BIGINT NOT NULL,
        expression VARCHAR NOT NULL,
        dialect VARCHAR NOT NULL,
        sort_direction VARCHAR NOT NULL,
        null_order VARCHAR NOT NULL
    )"#,
];

/// Multicatalog scaffolding tables. Always run after the standard tables.
pub(crate) const SQL_CREATE_MULTICATALOG_TABLES: &[&str] = &[
    r#"CREATE TABLE IF NOT EXISTS ducklake_catalog (
        catalog_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        catalog_name VARCHAR NOT NULL UNIQUE,
        data_path VARCHAR,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )"#,
    r#"DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = 'ducklake_catalog'::regclass
                  AND attname = 'data_path'
                  AND NOT attisdropped
            ) THEN
                ALTER TABLE ducklake_catalog ADD COLUMN data_path VARCHAR;
                UPDATE ducklake_catalog AS catalog
                SET data_path = (
                    SELECT value FROM ducklake_metadata
                    WHERE key = 'data_path' AND scope IS NULL
                    LIMIT 1
                )
                WHERE catalog.data_path IS NULL;
            END IF;
        END $$"#,
    r#"CREATE TABLE IF NOT EXISTS ducklake_catalog_snapshot_map (
        catalog_id BIGINT NOT NULL,
        snapshot_id BIGINT NOT NULL,
        PRIMARY KEY (catalog_id, snapshot_id)
    )"#,
    // The catalog of each expired snapshot. Expiry deletes a snapshot's map row
    // and keeps its `ducklake_snapshot_changes` row, as official keeps it, so
    // this is how `drop_catalog` finds that row. Nothing else reads it.
    r#"CREATE TABLE IF NOT EXISTS ducklake_catalog_expired_snapshot (
        catalog_id BIGINT NOT NULL,
        snapshot_id BIGINT NOT NULL,
        PRIMARY KEY (catalog_id, snapshot_id)
    )"#,
    r#"CREATE TABLE IF NOT EXISTS ducklake_catalog_schema_map (
        catalog_id BIGINT NOT NULL,
        schema_id BIGINT NOT NULL,
        PRIMARY KEY (catalog_id, schema_id)
    )"#,
    r#"CREATE TABLE IF NOT EXISTS ducklake_catalog_tag (
        catalog_id BIGINT NOT NULL,
        object_type VARCHAR NOT NULL,
        object_id BIGINT NOT NULL,
        begin_snapshot BIGINT NOT NULL,
        end_snapshot BIGINT,
        key VARCHAR NOT NULL,
        value VARCHAR
    )"#,
    r#"CREATE TABLE IF NOT EXISTS ducklake_catalog_column_tag (
        catalog_id BIGINT NOT NULL,
        table_id BIGINT NOT NULL,
        column_id BIGINT NOT NULL,
        begin_snapshot BIGINT NOT NULL,
        end_snapshot BIGINT,
        key VARCHAR NOT NULL,
        value VARCHAR
    )"#,
    // DuckLake 1.1's `ducklake_view_column_tag`, scoped to its catalog as the
    // two tag tables above are. This crate reads and writes no view column tag.
    r#"CREATE TABLE IF NOT EXISTS ducklake_catalog_view_column_tag (
        catalog_id BIGINT NOT NULL,
        view_id BIGINT,
        column_name VARCHAR,
        begin_snapshot BIGINT,
        end_snapshot BIGINT,
        key VARCHAR,
        value VARCHAR
    )"#,
    r#"CREATE TABLE IF NOT EXISTS ducklake_schema_versions (
        begin_snapshot BIGINT NOT NULL,
        schema_version BIGINT NOT NULL,
        table_id BIGINT NOT NULL
    )"#,
    // Files queued for physical deletion by the two-phase vacuum (DuckLake
    // spec). `expire_snapshots_in_catalog` GCs unreachable catalog rows and
    // records the orphaned physical paths here; `cleanup_old_files` deletes
    // the objects and removes these rows. `path` is stored relative to the
    // catalog `data_path` root (already resolved through schema/table) so
    // cleanup needs only a single-level join with `data_path`.
    //
    // Deviation from the single-catalog upstream schema: `catalog_id` scopes
    // each scheduled file to its catalog. Without it cleanup couldn't tell
    // catalogs apart — the data-file rows it would otherwise join against are
    // already deleted by the time the file is scheduled.
    //
    // `scheduled_by_owner` records that the scheduling catalog owned the object, so
    // cleanup can tell a row written under the ownership rule from one written before
    // it. TRUE on every row inserted here — a catalog only ever schedules what it owns
    // — and NULL exactly on rows predating the rule, which may name another catalog's
    // live file and are therefore held to the stricter layout check in
    // `retain_unreferenced`. It is a boolean, not an `owner_catalog_id` like the
    // reference tables carry: there the value names ANOTHER catalog, and reusing the name for
    // the opposite polarity invites a query that gets it backwards.
    r#"CREATE TABLE IF NOT EXISTS ducklake_files_scheduled_for_deletion (
        catalog_id BIGINT NOT NULL,
        data_file_id BIGINT NOT NULL,
        path VARCHAR NOT NULL,
        path_is_relative BOOLEAN NOT NULL DEFAULT TRUE,
        schedule_start TIMESTAMPTZ DEFAULT NOW(),
        scheduled_by_owner BOOLEAN
    )"#,
    r#"DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_index
                       WHERE indexrelid = to_regclass('idx_scheduled_for_deletion_catalog')
                         AND NOT indisvalid) THEN
                DROP INDEX idx_scheduled_for_deletion_catalog;
            END IF;
            IF to_regclass('idx_scheduled_for_deletion_catalog') IS NULL THEN
                CREATE INDEX IF NOT EXISTS idx_scheduled_for_deletion_catalog
                    ON ducklake_files_scheduled_for_deletion(catalog_id);
            END IF;
        END
    $$"#,
    // File ownership, kept out of the file tables. A row here marks a
    // `ducklake_data_file` / `ducklake_delete_file` row as a *reference* to a file
    // that `owner_catalog_id` owns, which a database fork registers instead of
    // copying the object. No row means the catalog holding the file row owns the
    // object and reclaims it, however its path is spelled. Only
    // `register_existing_data_files` writes these; expire, compaction and
    // `drop_catalog` delete them with their file rows. Keyed by the file id alone:
    // both ids are store-wide identities, so the referring catalog is the one the
    // file row belongs to.
    r#"CREATE TABLE IF NOT EXISTS ducklake_catalog_data_file_reference (
        data_file_id BIGINT PRIMARY KEY,
        owner_catalog_id BIGINT NOT NULL
    )"#,
    r#"CREATE TABLE IF NOT EXISTS ducklake_catalog_delete_file_reference (
        delete_file_id BIGINT PRIMARY KEY,
        owner_catalog_id BIGINT NOT NULL
    )"#,
    r#"CREATE TABLE IF NOT EXISTS ducklake_dropped_data_path (
        data_path VARCHAR PRIMARY KEY,
        dropped_at TIMESTAMPTZ DEFAULT NOW()
    )"#,
    r#"DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_index
                       WHERE indexrelid = to_regclass('idx_catalog_snapshot_map_snapshot')
                         AND NOT indisvalid) THEN
                DROP INDEX idx_catalog_snapshot_map_snapshot;
            END IF;
            IF to_regclass('idx_catalog_snapshot_map_snapshot') IS NULL THEN
                CREATE INDEX IF NOT EXISTS idx_catalog_snapshot_map_snapshot
                    ON ducklake_catalog_snapshot_map(snapshot_id);
            END IF;
        END
    $$"#,
    r#"DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_index
                       WHERE indexrelid = to_regclass('idx_catalog_schema_map_schema')
                         AND NOT indisvalid) THEN
                DROP INDEX idx_catalog_schema_map_schema;
            END IF;
            IF to_regclass('idx_catalog_schema_map_schema') IS NULL THEN
                CREATE INDEX IF NOT EXISTS idx_catalog_schema_map_schema
                    ON ducklake_catalog_schema_map(schema_id);
            END IF;
        END
    $$"#,
    r#"DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_index
                       WHERE indexrelid = to_regclass('idx_schema_versions_table')
                         AND NOT indisvalid) THEN
                DROP INDEX idx_schema_versions_table;
            END IF;
            IF to_regclass('idx_schema_versions_table') IS NULL THEN
                CREATE INDEX IF NOT EXISTS idx_schema_versions_table
                    ON ducklake_schema_versions(table_id, begin_snapshot);
            END IF;
        END
    $$"#,
    // Belt-and-suspenders: app-level lock_catalog should already prevent
    // duplicates, but a partial unique index catches anyone bypassing the
    // writer (manual SQL, external migrations).
    r#"DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_index
                       WHERE indexrelid = to_regclass('idx_active_table_per_schema')
                         AND NOT indisvalid) THEN
                DROP INDEX idx_active_table_per_schema;
            END IF;
            IF to_regclass('idx_active_table_per_schema') IS NULL THEN
                CREATE UNIQUE INDEX IF NOT EXISTS idx_active_table_per_schema
                    ON ducklake_table(schema_id, table_name)
                    WHERE end_snapshot IS NULL;
            END IF;
        END
    $$"#,
    // At most one *live* version per field-id (design §4.1, reviews #2/#3). The
    // promote's retire-then-insert (end the old row, then insert the new live row,
    // in one txn) keeps this satisfied at every commit boundary.
    r#"DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_index
                       WHERE indexrelid = to_regclass('idx_ducklake_column_live')
                         AND NOT indisvalid) THEN
                DROP INDEX idx_ducklake_column_live;
            END IF;
            IF to_regclass('idx_ducklake_column_live') IS NULL THEN
                CREATE UNIQUE INDEX IF NOT EXISTS idx_ducklake_column_live
                    ON ducklake_column(table_id, column_id)
                    WHERE end_snapshot IS NULL;
            END IF;
        END
    $$"#,
];

/// Brings a store that earlier releases created to the multicatalog layout.
/// Runs after [`SQL_CREATE_STANDARD_TABLES`] and [`SQL_CREATE_MULTICATALOG_TABLES`].
const SQL_UPGRADE_MULTICATALOG_TABLES: &[&str] = &[
    // Default metadata for a catalog created before those DuckLake columns were
    // supported. The fields are nullable, so existing column versions retain the
    // specified absence of a default.
    r#"DO $$
        BEGIN
            IF (SELECT count(*) FROM pg_attribute
                WHERE attrelid = 'ducklake_column'::regclass
                  AND attname IN ('initial_default', 'default_value',
                                  'default_value_type', 'default_value_dialect')
                  AND NOT attisdropped) < 4 THEN
                ALTER TABLE ducklake_column
                ADD COLUMN IF NOT EXISTS initial_default VARCHAR,
                ADD COLUMN IF NOT EXISTS default_value VARCHAR,
                ADD COLUMN IF NOT EXISTS default_value_type VARCHAR,
                ADD COLUMN IF NOT EXISTS default_value_dialect VARCHAR;
            END IF;
        END
    $$"#,
    // Replace the legacy single-row `column_id` PRIMARY KEY of `ducklake_column`
    // with the composite `(table_id, column_id, begin_snapshot)` PK, so a
    // versioned / type-promoted column can have a second row sharing its
    // `column_id`. Lossless; the `IDENTITY` on `column_id` (the allocator's
    // sequence) is independent of the PK and survives the swap.
    r#"DO $$
        DECLARE pk_name text;
        BEGIN
            SELECT conname INTO pk_name
            FROM pg_constraint
            WHERE conrelid = 'ducklake_column'::regclass
              AND contype = 'p'
              AND array_length(conkey, 1) = 1;
            IF pk_name IS NOT NULL THEN
                EXECUTE 'ALTER TABLE ducklake_column DROP CONSTRAINT ' || quote_ident(pk_name);
                EXECUTE 'ALTER TABLE ducklake_column ADD PRIMARY KEY (table_id, column_id, begin_snapshot)';
            END IF;
        END $$"#,
    // `scheduled_by_owner` lives on this layout's own scheduling table, which has
    // carried layout-specific columns since it gained `catalog_id`.
    r#"DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = 'ducklake_files_scheduled_for_deletion'::regclass
                  AND attname = 'scheduled_by_owner'
                  AND NOT attisdropped
            ) THEN
                ALTER TABLE ducklake_files_scheduled_for_deletion
                ADD COLUMN IF NOT EXISTS scheduled_by_owner BOOLEAN;
            END IF;
        END
    $$"#,
    // Indexes from before v0.8.0, when an absolute path was read as a reference.
    // `DROP INDEX IF EXISTS` takes no lock when the index is absent.
    "DROP INDEX IF EXISTS idx_data_file_absolute_path",
    "DROP INDEX IF EXISTS idx_delete_file_absolute_path",
];

/// Every statement the multicatalog layout's initialization applies, in order.
fn multicatalog_ddl() -> impl Iterator<Item = &'static str> {
    SQL_CREATE_STANDARD_TABLES
        .iter()
        .chain(SQL_CREATE_MULTICATALOG_TABLES)
        .chain(SQL_UPGRADE_MULTICATALOG_TABLES)
        .copied()
}

async fn multicatalog_state(pool: &PgPool) -> Result<CatalogState> {
    catalog_state(pool, &MULTICATALOG).await
}

/// The function that migrates a multicatalog store, named in refusals.
const MIGRATE_MULTICATALOG: &str = "migrate_multicatalog_schema";

/// Refuse a store a multicatalog writer cannot write as it is.
pub(crate) async fn require_writable_multicatalog(pool: &PgPool) -> Result<()> {
    require_writable(&multicatalog_state(pool).await?, MIGRATE_MULTICATALOG)
}

/// Create the multicatalog layout in a database without a catalog, and record
/// its layout version. A current store is left as it is, reading only its
/// version; one that needs migrating is refused until
/// [`migrate_multicatalog_layout`] runs.
pub(crate) async fn initialize_multicatalog_layout(pool: &PgPool) -> Result<()> {
    match multicatalog_state(pool).await? {
        CatalogState::Absent => create_multicatalog_and_stamp(pool).await,
        state => require_writable(&state, MIGRATE_MULTICATALOG),
    }
}

/// The backend name the multicatalog migration reports under.
const BACKEND: &str = "postgres-multicatalog";

/// The inlined data tables [`migrate_multicatalog_layout`] renames the system
/// columns of in one transaction. PostgreSQL holds the lock each `ALTER TABLE`
/// takes until its transaction ends, and its lock table is bounded
/// (`max_locks_per_transaction` times the connection slots, shared by every
/// session), so a store's inlined data tables are not all renamed in one.
const RENAME_BATCH_TABLES: i64 = 100;

/// Bring a store an earlier release created to the multicatalog layout this
/// release writes, which has the DuckLake 1.1 shape, and record its format
/// and layout version. A catalog official DuckDB created, a single-catalog
/// layout and a newer store are refused.
///
/// The migration is several transactions, each of which leaves a store the
/// next run completes, and every step skips what an earlier run did:
///
/// 1. One transaction brings the catalog tables to this layout
///    ([`upgrade_multicatalog_tables`]), once every inlined data table is
///    checked to be one the rename can convert: a store with one it cannot is
///    left as it was.
/// 2. The inlined data tables' system columns are renamed,
///    [`RENAME_BATCH_TABLES`] tables to a transaction.
/// 3. One transaction applies the data fixes of official's migration to
///    DuckLake 1.1, gives each catalog's head snapshot its file id watermark
///    and records the format and the layout ([`finish_multicatalog_migration`]).
///
/// The layout version is recorded last, so until then the writers and readers
/// of this release refuse the store. Each transaction first takes one
/// advisory lock ([`begin_migration_step`]) and reads the layout version under
/// it, so two processes migrating one store take turns, transaction by
/// transaction, and neither repeats a step the other committed. No transaction
/// locks a catalog table it does not change.
pub(crate) async fn migrate_multicatalog_layout(pool: &PgPool) -> Result<()> {
    use crate::metadata_writer as shared;
    let state = multicatalog_state(pool).await?;
    match state {
        CatalogState::Absent => Err(crate::DuckLakeError::InvalidConfig(
            "no multicatalog store to migrate; create one with initialize_multicatalog_schema"
                .to_string(),
        )),
        CatalogState::Current | CatalogState::NewerCompatible(_) => {
            shared::log_migration_not_needed(BACKEND, MIGRATE_MULTICATALOG, &state);
            Ok(())
        },
        _ => {
            require_migratable(&state)?;
            shared::log_migration_start(BACKEND, MIGRATE_MULTICATALOG, &state);
            let before = crate::metadata_writer_postgres_single::catalog_shape(pool).await?;
            upgrade_multicatalog_tables(pool).await?;
            loop {
                rename_inlined_system_columns(pool).await?;
                if finish_multicatalog_migration(pool).await? {
                    break;
                }
            }
            shared::log_migration_finished(
                BACKEND,
                MIGRATE_MULTICATALOG,
                &before,
                &crate::metadata_writer_postgres_single::catalog_shape(pool).await?,
            );
            Ok(())
        },
    }
}

/// Begin a transaction that creates or migrates the multicatalog layout: one
/// that holds, until it ends, the transaction-level advisory lock every other
/// such transaction on this database and schema takes first. The lock is the
/// two-key form, keyed by this layout and the schema, and blocks no reader or
/// writer of the store.
async fn begin_migration_step(pool: &PgPool) -> Result<sqlx::Transaction<'_, Postgres>> {
    let mut tx = pool.begin().await?;
    sqlx::query(
        "SELECT pg_advisory_xact_lock(hashtext('datafusion_ducklake_multicatalog_layout'),
                                      hashtext(current_schema()))",
    )
    .execute(&mut *tx)
    .await?;
    Ok(tx)
}

/// Whether the store `conn` reads still needs migrating, read inside a
/// migration step's transaction: `false` once another process has recorded
/// the layout.
async fn still_needs_migration(conn: &mut sqlx::PgConnection) -> Result<bool> {
    let recorded: Option<String> =
        sqlx::query_scalar("SELECT value FROM ducklake_metadata WHERE key = $1")
            .bind(MULTICATALOG.key)
            .fetch_optional(conn)
            .await?;
    let recorded = recorded.and_then(|version| version.trim().parse::<u64>().ok());
    Ok(recorded.is_none_or(|version| version < MULTICATALOG.current))
}

/// Create the multicatalog layout in a database without a catalog, in the
/// DuckLake 1.1 shape, and record its format and layout ([`Layout::stamp`]),
/// in one transaction.
async fn create_multicatalog_and_stamp(pool: &PgPool) -> Result<()> {
    let batch = multicatalog_ddl().collect::<Vec<_>>().join(";\n");
    let mut tx = begin_migration_step(pool).await?;
    // Another process may have created the store while this one waited.
    let exists: bool = sqlx::query_scalar("SELECT to_regclass('ducklake_metadata') IS NOT NULL")
        .fetch_one(&mut *tx)
        .await?;
    if exists {
        drop(tx);
        return require_writable(&multicatalog_state(pool).await?, MIGRATE_MULTICATALOG);
    }
    sqlx::raw_sql(AssertSqlSafe(batch))
        .execute(&mut *tx)
        .await?;
    record_ducklake_format(&mut tx).await?;
    stamp(&mut tx, &MULTICATALOG).await?;
    tx.commit().await?;
    Ok(())
}

/// Record that the store has the DuckLake 1.1 shape, under the key the shared
/// writer code reads a catalog's format from
/// ([`catalog_inlined_system_columns`]), replacing any earlier value.
async fn record_ducklake_format(conn: &mut sqlx::PgConnection) -> Result<()> {
    sqlx::query("DELETE FROM ducklake_metadata WHERE key = $1 AND scope IS NULL")
        .bind(crate::catalog_version::DUCKLAKE_FORMAT_KEY)
        .execute(&mut *conn)
        .await?;
    sqlx::query("INSERT INTO ducklake_metadata (key, value, scope) VALUES ($1, $2, NULL)")
        .bind(crate::catalog_version::DUCKLAKE_FORMAT_KEY)
        .bind(crate::catalog_version::DUCKLAKE_FORMAT)
        .execute(&mut *conn)
        .await?;
    Ok(())
}

/// The first step of the multicatalog migration, one transaction: apply the
/// multicatalog DDL in one round trip, run the data migrations of earlier
/// releases, add the columns DuckLake 1.1 adds and the snapshot's file id
/// watermark, declare the catalog times `TIMESTAMPTZ` and drop the unique
/// constraint of `ducklake_schema_versions`. Each statement that could lock
/// an existing table checks the system catalogs first, so a rerun locks only
/// what it still changes. It records neither the format nor the layout.
///
/// Every inlined data table is first checked to be one the rename can convert
/// ([`pending_inlined_renames`]); a refusal rolls the transaction back.
async fn upgrade_multicatalog_tables(pool: &PgPool) -> Result<()> {
    use crate::metadata_writer_postgres_single as single;
    let batch = multicatalog_ddl().collect::<Vec<_>>().join(";\n");
    let mut tx = begin_migration_step(pool).await?;
    if !still_needs_migration(&mut tx).await? {
        return Ok(());
    }
    sqlx::raw_sql(AssertSqlSafe(batch))
        .execute(&mut *tx)
        .await?;
    pending_inlined_renames(&mut *tx, None).await?;
    sqlx::query(crate::metadata_writer::SQL_CANONICALIZE_LEGACY_BOOLEAN_SETTINGS)
        .execute(&mut *tx)
        .await?;
    let legacy = legacy_owner_columns(&mut tx).await?;
    copy_legacy_file_ownership(&mut tx, legacy).await?;
    let mut added = 0u64;
    for (table, column, _) in crate::metadata_writer::FORMAT_1_1_COLUMNS {
        added += u64::from(!column_exists(&mut *tx, table, column).await?);
    }
    if added > 0 {
        single::add_format_1_1_columns(&mut tx).await?;
    }
    if !column_exists(&mut *tx, "ducklake_snapshot", "next_file_id").await? {
        sqlx::query("ALTER TABLE ducklake_snapshot ADD COLUMN IF NOT EXISTS next_file_id BIGINT")
            .execute(&mut *tx)
            .await?;
        added += 1;
    }
    crate::metadata_writer::log_migration_step(
        BACKEND,
        MIGRATE_MULTICATALOG,
        "add the DuckLake 1.1 columns and the file id watermark",
        added,
        "columns",
    );
    single::declare_catalog_times_timestamptz(&mut tx, BACKEND, MIGRATE_MULTICATALOG).await?;
    single::drop_schema_versions_unique(&mut tx, BACKEND, MIGRATE_MULTICATALOG).await?;
    tx.commit().await?;
    Ok(())
}

/// The registered inlined data tables whose system columns are still to
/// rename, each with the renames it needs, in table name order: every one
/// when `limit` is `None`, else the first `limit`. A registered table that no
/// longer exists is skipped. A table the rename cannot convert is refused
/// ([`crate::metadata_writer::inlined_system_column_renames`]).
///
/// The system columns are the first three a table was created with, so a
/// table is pending while one of those has a DuckLake 1.0 name; a data column
/// of a converted table may have one.
async fn pending_inlined_renames<'e, E>(
    executor: E,
    limit: Option<i64>,
) -> Result<Vec<(String, Vec<(&'static str, &'static str)>)>>
where
    E: sqlx::PgExecutor<'e>,
{
    use crate::metadata_writer::FORMAT_1_1_SYSTEM_COLUMN_RENAMES as RENAMES;
    let unprefixed: Vec<&str> = RENAMES.iter().map(|(from, _)| *from).collect();
    let tables: Vec<(String, String, Vec<String>)> = sqlx::query_as(
        "SELECT idt.table_name::TEXT,
                COALESCE((SELECT tbl.table_name FROM ducklake_table tbl
                          WHERE tbl.table_id = idt.table_id AND tbl.end_snapshot IS NULL
                          LIMIT 1), idt.table_name)::TEXT,
                ARRAY(SELECT a.attname::TEXT FROM pg_attribute a
                      WHERE a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
                      ORDER BY a.attnum)
         FROM ducklake_inlined_data_tables idt
         JOIN pg_class c ON c.oid = to_regclass(quote_ident(idt.table_name))
         WHERE EXISTS (SELECT 1 FROM pg_attribute a
                       WHERE a.attrelid = c.oid AND a.attnum BETWEEN 1 AND 3
                         AND NOT a.attisdropped AND a.attname = ANY($1))
         ORDER BY idt.table_name
         LIMIT $2",
    )
    .bind(&unprefixed)
    .bind(limit)
    .fetch_all(executor)
    .await?;
    tables
        .into_iter()
        .map(|(table, user_table, columns)| {
            let renames = crate::metadata_writer::inlined_system_column_renames(
                &table,
                &user_table,
                &columns,
                &RENAMES,
            )?;
            Ok((table, renames))
        })
        .collect()
}

/// Rename the system columns of every registered inlined data table that
/// still has DuckLake 1.0 names to their DuckLake 1.1 names,
/// [`RENAME_BATCH_TABLES`] tables to a transaction. A table an earlier run
/// renamed is not pending, so a rerun continues where that run stopped.
async fn rename_inlined_system_columns(pool: &PgPool) -> Result<()> {
    let (mut renamed, mut batches) = (0u64, 0u64);
    loop {
        let mut tx = begin_migration_step(pool).await?;
        if !still_needs_migration(&mut tx).await? {
            break;
        }
        let pending = pending_inlined_renames(&mut *tx, Some(RENAME_BATCH_TABLES)).await?;
        if pending.is_empty() {
            break;
        }
        let mut statements = String::new();
        for (table, renames) in &pending {
            for (from, to) in renames {
                statements.push_str(&format!(
                    "ALTER TABLE {} RENAME COLUMN {from} TO {to};\n",
                    quote_ident(table)
                ));
            }
        }
        sqlx::raw_sql(AssertSqlSafe(statements))
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        renamed += pending.len() as u64;
        batches += 1;
        tracing::info!(
            backend = BACKEND,
            migration = MIGRATE_MULTICATALOG,
            batch = batches,
            tables = pending.len(),
            renamed,
            "DuckLake catalog migration renamed a batch of inlined data tables' system columns"
        );
    }
    crate::metadata_writer::log_migration_step(
        BACKEND,
        MIGRATE_MULTICATALOG,
        "rename inlined system columns",
        renamed,
        "tables",
    );
    Ok(())
}

/// The last step of the multicatalog migration, one transaction: check that
/// every inlined data table is renamed, apply the data fixes of official's
/// migration to DuckLake 1.1, give each catalog's head snapshot its file id
/// watermark, and record the format and the layout. Returns `false`, having
/// changed nothing, when a table is still to rename: one registered since the
/// renames ran.
///
/// It does not lock out a writer of an older release, which is not refused
/// until the layout is recorded and must be stopped before the migration.
async fn finish_multicatalog_migration(pool: &PgPool) -> Result<bool> {
    let mut tx = begin_migration_step(pool).await?;
    if !still_needs_migration(&mut tx).await? {
        return Ok(true);
    }
    if !pending_inlined_renames(&mut *tx, Some(1)).await?.is_empty() {
        return Ok(false);
    }
    crate::metadata_writer_postgres_single::apply_format_1_1_data_fixes(
        &mut tx,
        BACKEND,
        MIGRATE_MULTICATALOG,
        crate::metadata_writer::SQL_FORMAT_1_1_INLINED_SCHEMA_VERSIONS_MULTICATALOG,
    )
    .await?;
    // No file of a catalog is committed after its head snapshot, and the
    // snapshots before it are no statement's base once the store is migrated.
    let watermarks = sqlx::query(AssertSqlSafe(format!(
        "UPDATE ducklake_snapshot SET next_file_id = {SQL_FILE_ID_WATERMARK}
         WHERE next_file_id IS NULL AND snapshot_id IN (
             SELECT MAX(snapshot_id) FROM ducklake_catalog_snapshot_map GROUP BY catalog_id)"
    )))
    .execute(&mut *tx)
    .await?
    .rows_affected();
    crate::metadata_writer::log_migration_step(
        BACKEND,
        MIGRATE_MULTICATALOG,
        "record the head snapshots' file id watermarks",
        watermarks,
        "rows",
    );
    record_ducklake_format(&mut tx).await?;
    stamp(&mut tx, &MULTICATALOG).await?;
    tx.commit().await?;
    Ok(true)
}

/// The data file id watermark of a snapshot committed now, as a scalar: one
/// past every data file id the store has handed out, or `NULL` where this
/// role may not read the sequence. See [`record_file_id_watermark`].
const SQL_FILE_ID_WATERMARK: &str = "(SELECT CASE WHEN has_sequence_privilege(sequence, 'SELECT')
             THEN COALESCE(pg_sequence_last_value(sequence::regclass), 0) + 1 END
      FROM (SELECT pg_get_serial_sequence('ducklake_data_file', 'data_file_id') AS sequence)
          AS data_file_ids)";

/// Record the data file id watermark of `catalog_id`'s head snapshot, in the
/// transaction about to commit: `ducklake_snapshot.next_file_id`, which every
/// data file the catalog holds at that snapshot is below and every data file
/// it commits later is at or above, as official records it. A commit's
/// conflict check reads its base snapshot's
/// ([`crate::metadata_writer::OtherFileChanges::base_next_file_id`]).
///
/// The catalogs of a store share one data file id sequence, so the watermark
/// is the sequence's position, not a count of the catalog's own files. The
/// transaction holds the catalog's row lock ([`lock_catalog`]): a file id is
/// allocated by the commit that registers it, under that lock, so the catalog
/// committed no file above the position and commits none below it later.
/// Another catalog's files on either side do not matter: the check compares
/// the watermark only with files of this catalog's tables.
pub(crate) async fn record_file_id_watermark(
    conn: &mut sqlx::PgConnection,
    catalog_id: i64,
) -> Result<()> {
    sqlx::query(AssertSqlSafe(format!(
        "UPDATE ducklake_snapshot SET next_file_id = {SQL_FILE_ID_WATERMARK}
         WHERE snapshot_id = (SELECT MAX(snapshot_id) FROM ducklake_catalog_snapshot_map
                              WHERE catalog_id = $1)"
    )))
    .bind(catalog_id)
    .execute(conn)
    .await?;
    Ok(())
}

/// Record `layout`'s version and minimum version in `tx`, replacing
/// any earlier ones.
pub(crate) async fn stamp(tx: &mut sqlx::PgConnection, layout: &Layout) -> Result<()> {
    for (key, value) in layout.stamp() {
        sqlx::query("DELETE FROM ducklake_metadata WHERE key = $1 AND scope IS NULL")
            .bind(key)
            .execute(&mut *tx)
            .await?;
        sqlx::query("INSERT INTO ducklake_metadata (key, value, scope) VALUES ($1, $2, NULL)")
            .bind(key)
            .bind(value)
            .execute(&mut *tx)
            .await?;
    }
    Ok(())
}

/// Copy the references a v0.8.0 store records in its `owner_catalog_id`
/// columns into the reference tables. Runs when such a store is migrated.
///
/// Ownership lives in `ducklake_catalog_data_file_reference` and
/// `ducklake_catalog_delete_file_reference`, which `SQL_CREATE_MULTICATALOG_TABLES`
/// creates. v0.8.0 stored it as an `owner_catalog_id` column on
/// `ducklake_data_file` and `ducklake_delete_file` instead. A store that v0.8.0
/// bootstrapped still has that column, and this crate keeps it working for one
/// release so that a rollback to
/// v0.8.0 stays safe:
///
/// - the reference rows in it are copied into the reference tables here, when the
///   store is migrated;
/// - [`legacy_owner_columns`] reports it, and every read of ownership also honours
///   it while it exists, and registration writes it too.
///
/// A fresh store never gets the column. Nothing here adds it, and nothing here
/// drops it: dropping it would let a rolled-back v0.8.0 read every reference as
/// owned and delete a file another catalog reads.
async fn copy_legacy_file_ownership(
    conn: &mut sqlx::PgConnection,
    legacy: LegacyOwnerColumns,
) -> Result<()> {
    // The v0.8.0 partial index `idx_*_file_owner_catalog` serves both copies.
    if legacy.data_file {
        sqlx::query(
            "INSERT INTO ducklake_catalog_data_file_reference (data_file_id, owner_catalog_id)
             SELECT data_file_id, owner_catalog_id FROM ducklake_data_file
             WHERE owner_catalog_id IS NOT NULL
             ON CONFLICT (data_file_id) DO NOTHING",
        )
        .execute(&mut *conn)
        .await?;
    }
    if legacy.delete_file {
        sqlx::query(
            "INSERT INTO ducklake_catalog_delete_file_reference (delete_file_id, owner_catalog_id)
             SELECT delete_file_id, owner_catalog_id FROM ducklake_delete_file
             WHERE owner_catalog_id IS NOT NULL
             ON CONFLICT (delete_file_id) DO NOTHING",
        )
        .execute(&mut *conn)
        .await?;
    }
    Ok(())
}

/// Whether `table` has a live column named `column`, resolved through the
/// connection's `search_path` exactly as an unqualified query would be.
async fn column_exists<'e, E>(executor: E, table: &str, column: &str) -> Result<bool>
where
    E: sqlx::PgExecutor<'e>,
{
    Ok(sqlx::query_scalar(
        "SELECT EXISTS (
             SELECT 1 FROM pg_attribute
             WHERE attrelid = to_regclass($1) AND attname = $2
               AND attnum > 0 AND NOT attisdropped
         )",
    )
    .bind(table)
    .bind(column)
    .fetch_one(executor)
    .await?)
}

/// Which file tables still carry the v0.8.0 `owner_catalog_id` column. See
/// [`copy_legacy_file_ownership`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LegacyOwnerColumns {
    pub(crate) data_file: bool,
    pub(crate) delete_file: bool,
}

/// Read [`LegacyOwnerColumns`] for this store. Checked per operation rather than
/// cached, because a v0.8.0 process booting against the store adds the column.
pub(crate) async fn legacy_owner_columns(
    conn: &mut sqlx::PgConnection,
) -> Result<LegacyOwnerColumns> {
    Ok(LegacyOwnerColumns {
        data_file: column_exists(&mut *conn, "ducklake_data_file", "owner_catalog_id").await?,
        delete_file: column_exists(&mut *conn, "ducklake_delete_file", "owner_catalog_id").await?,
    })
}

/// SQL boolean: the `ducklake_data_file` row aliased `df` is this catalog's own
/// file, not a reference to another catalog's.
pub(crate) fn data_file_owned_sql(legacy: LegacyOwnerColumns) -> &'static str {
    if legacy.data_file {
        "(NOT EXISTS (SELECT 1 FROM ducklake_catalog_data_file_reference r
                      WHERE r.data_file_id = df.data_file_id)
          AND df.owner_catalog_id IS NULL)"
    } else {
        "(NOT EXISTS (SELECT 1 FROM ducklake_catalog_data_file_reference r
                      WHERE r.data_file_id = df.data_file_id))"
    }
}

/// [`data_file_owned_sql`] for the `ducklake_delete_file` row aliased `df`.
pub(crate) fn delete_file_owned_sql(legacy: LegacyOwnerColumns) -> &'static str {
    if legacy.delete_file {
        "(NOT EXISTS (SELECT 1 FROM ducklake_catalog_delete_file_reference r
                      WHERE r.delete_file_id = df.delete_file_id)
          AND df.owner_catalog_id IS NULL)"
    } else {
        "(NOT EXISTS (SELECT 1 FROM ducklake_catalog_delete_file_reference r
                      WHERE r.delete_file_id = df.delete_file_id))"
    }
}

/// SQL query: the stored `path` of every reference row in any catalog, as one
/// `path` column. Bounded by how many references exist: the reference tables are
/// joined to the file tables by primary key, and the legacy arms use the v0.8.0
/// partial indexes.
pub(crate) fn reference_paths_sql(legacy: LegacyOwnerColumns) -> String {
    let mut arms = vec![
        "SELECT df.path FROM ducklake_data_file df
         JOIN ducklake_catalog_data_file_reference r ON r.data_file_id = df.data_file_id",
        "SELECT df.path FROM ducklake_delete_file df
         JOIN ducklake_catalog_delete_file_reference r ON r.delete_file_id = df.delete_file_id",
    ];
    if legacy.data_file {
        arms.push("SELECT path FROM ducklake_data_file WHERE owner_catalog_id IS NOT NULL");
    }
    if legacy.delete_file {
        arms.push("SELECT path FROM ducklake_delete_file WHERE owner_catalog_id IS NOT NULL");
    }
    arms.join(" UNION ")
}

/// Which file table a reference row points into.
#[derive(Debug, Clone, Copy)]
pub(crate) enum FileTable {
    Data,
    Delete,
}

/// Mark file row `file_id` as a reference to a file that `owner_catalog_id` owns.
/// Also writes the v0.8.0 `owner_catalog_id` column while the store still has it,
/// so a rolled-back v0.8.0 process sees the reference too.
async fn record_file_reference(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table: FileTable,
    file_id: i64,
    owner_catalog_id: i64,
    legacy: LegacyOwnerColumns,
) -> Result<()> {
    let (reference_table, file_table, key, has_legacy) = match table {
        FileTable::Data => (
            "ducklake_catalog_data_file_reference",
            "ducklake_data_file",
            "data_file_id",
            legacy.data_file,
        ),
        FileTable::Delete => (
            "ducklake_catalog_delete_file_reference",
            "ducklake_delete_file",
            "delete_file_id",
            legacy.delete_file,
        ),
    };
    sqlx::query(AssertSqlSafe(format!(
        "INSERT INTO {reference_table} ({key}, owner_catalog_id) VALUES ($1, $2)"
    )))
    .bind(file_id)
    .bind(owner_catalog_id)
    .execute(&mut **tx)
    .await?;
    if has_legacy {
        sqlx::query(AssertSqlSafe(format!(
            "UPDATE {file_table} SET owner_catalog_id = $2 WHERE {key} = $1"
        )))
        .bind(file_id)
        .bind(owner_catalog_id)
        .execute(&mut **tx)
        .await?;
    }
    Ok(())
}

/// Run the rest of the transaction on `conn` in UTC (`SET LOCAL TIME ZONE
/// 'UTC'`), so a snapshot's `NOW()` lands as UTC in a `TIMESTAMP` column (a
/// single catalog before its layout version 3) as well as in a `TIMESTAMPTZ`
/// one, whatever the session's `TimeZone`. Readers take a `snapshot_time`
/// without an offset as UTC.
pub(crate) async fn utc_snapshot_time(conn: &mut sqlx::PgConnection) -> Result<()> {
    sqlx::query("SET LOCAL TIME ZONE 'UTC'")
        .execute(conn)
        .await?;
    Ok(())
}

/// Give legacy `data_path`, schema path, and table path values the trailing `/`
/// DuckLake readers expect. Idempotent. Used by the single-catalog writer; the
/// multicatalog layout keeps its paths as given because its cleanup APIs match
/// `data_path` strings exactly and DuckDB never reads that layout.
pub(crate) async fn migrate_directory_paths(conn: &mut sqlx::PgConnection) -> Result<()> {
    sqlx::query(
        "UPDATE ducklake_metadata SET value = value || '/'
         WHERE key = 'data_path' AND scope IS NULL AND value <> '' AND value NOT LIKE '%/'",
    )
    .execute(&mut *conn)
    .await?;
    sqlx::query(
        "UPDATE ducklake_schema SET path = path || '/' WHERE path <> '' AND path NOT LIKE '%/'",
    )
    .execute(&mut *conn)
    .await?;
    sqlx::query(
        "UPDATE ducklake_table SET path = path || '/' WHERE path <> '' AND path NOT LIKE '%/'",
    )
    .execute(&mut *conn)
    .await?;
    Ok(())
}

/// Batch size for one `DELETE` inside the orphan purge, and the cap on how many
/// batches a single call will run. Bounded on purpose, so no single statement
/// may run long and no single call may run away. A backlog larger than the cap
/// drains over later maintenance sweeps.
const ORPHAN_PURGE_BATCH: NonZeroU32 = NonZeroU32::new(20_000).unwrap();
const ORPHAN_PURGE_MAX_BATCHES: NonZeroUsize = NonZeroUsize::new(10).unwrap();

/// Delete per-file metadata rows whose data or delete file row is already gone.
///
/// Earlier versions' expire dropped `ducklake_data_file` rows without their
/// per-file rows. Those rows are unreachable (every read joins through the
/// file) and nothing else collects them. No current path produces them, so on
/// a drained catalog every pass finds nothing; this stays in the maintenance
/// sweep to repair older catalogs and to catch any future path that forgets
/// its children.
///
/// `ducklake_snapshot_changes` is not a target. Expiry keeps the change rows
/// of the snapshots it deletes, as official does, because the conflict check
/// reads them by id range: a commit whose base predates an expired snapshot
/// still conflicts with what that snapshot changed. Only
/// [`crate::multicatalog::MulticatalogManager::drop_catalog`] deletes them,
/// with the catalog they belong to.
///
/// It runs beside expire, not inside it (expire deletes exactly what official
/// deletes), and never at schema initialization, where callers bootstrap behind
/// a lock and a long scan would fail the boot.
///
/// Safety rests on the anti-join: a row whose owner is absent is unreachable by
/// construction, and owners and dependants are written in one transaction, so
/// no snapshot sees a dependant before its owner. Batched by `ctid` so each
/// statement touches a bounded number of rows.
///
/// Returns the number of rows this call deleted, across all four tables. More
/// than `0` is progress: a backlog larger than the per-call cap may remain, so
/// a later sweep continues it. `0` means this call deleted no rows. That means
/// those tables hold no orphans only when no other purge ran at the same time:
/// two purges can pick the same batch, and the one that deletes none of it
/// stops early. Each batch commits on its own, so a call that fails keeps what
/// it deleted and returns the error without the count.
pub async fn purge_orphaned_metadata(pool: &PgPool) -> Result<u64> {
    purge_orphaned_metadata_with_limits(pool, ORPHAN_PURGE_BATCH, ORPHAN_PURGE_MAX_BATCHES).await
}

/// [`purge_orphaned_metadata`] with its limits as arguments: at most
/// `max_batches` statements for each table, each deleting at most `batch` rows.
/// For tests, which cannot seed a backlog larger than the production cap.
#[doc(hidden)]
pub async fn purge_orphaned_metadata_with_limits(
    pool: &PgPool,
    batch: NonZeroU32,
    max_batches: NonZeroUsize,
) -> Result<u64> {
    let batch = i64::from(batch.get());
    // (dependant table, owning table, shared key)
    const TARGETS: &[(&str, &str, &str)] = &[
        (
            "ducklake_file_column_stats",
            "ducklake_data_file",
            "data_file_id",
        ),
        (
            "ducklake_file_partition_value",
            "ducklake_data_file",
            "data_file_id",
        ),
        // A v0.8.0 process expiring a reference deletes its file row but not the
        // reference row, which it does not know about.
        (
            "ducklake_catalog_data_file_reference",
            "ducklake_data_file",
            "data_file_id",
        ),
        (
            "ducklake_catalog_delete_file_reference",
            "ducklake_delete_file",
            "delete_file_id",
        ),
    ];

    let mut total: u64 = 0;
    for (child, owner, key) in TARGETS {
        let mut removed: u64 = 0;
        for _ in 0..max_batches.get() {
            let affected = sqlx::query(AssertSqlSafe(format!(
                "DELETE FROM {child} WHERE ctid IN (
                     SELECT c.ctid FROM {child} c
                     WHERE NOT EXISTS (
                         SELECT 1 FROM {owner} o WHERE o.{key} = c.{key}
                     )
                     LIMIT $1
                 )"
            )))
            .bind(batch)
            .execute(pool)
            .await?
            .rows_affected();

            removed += affected;
            if affected < batch as u64 {
                break;
            }
        }
        total += removed;
        if removed > 0 {
            tracing::info!(
                table = child,
                removed,
                "purged orphaned DuckLake metadata rows whose {owner} row was already gone"
            );
        }
    }
    Ok(total)
}

/// The error a [`PostgresCommitGuard`] returns to refuse a commit.
pub type CommitGuardError = Box<dyn std::error::Error + Send + Sync>;

/// A check a PostgreSQL metadata writer runs inside each metadata transaction it
/// commits, after the transaction's last write and immediately before `COMMIT`.
///
/// It ties a commit to a condition in the same database, such as a lease row
/// read with `SELECT ... FOR SHARE`: the check and the commit are one
/// transaction, so the condition cannot change between them.
///
/// `before_commit` gets the transaction's own connection and sees every row it
/// wrote. It may read anything and write its own tables, but must not write any
/// `ducklake_*` table, commit or roll back. Returning `Err` rolls back and the
/// writer returns [`DuckLakeError::CommitRefused`](crate::DuckLakeError::CommitRefused);
/// a write session then removes the files it uploaded.
///
/// A guard must return `Err` if any statement it ran on `conn` failed: an
/// aborted transaction answers `COMMIT` with a silent rollback, so a swallowed
/// failure makes the writer report a commit that never happened.
///
/// The guard runs with the locks the transaction holds. On
/// [`PostgresMetadataWriter`], a commit that locks its catalog row
/// `FOR UPDATE` runs the guard under that lock and the writer's
/// `SET LOCAL lock_timeout`, so the guard's time adds to every such commit;
/// [`PostgresMetadataWriter::create_snapshot`], table settings and the
/// single-catalog writer take no catalog lock and set no timeout. A `SET`
/// without `LOCAL` outlives the transaction on the pooled connection.
///
/// It runs once per committed metadata transaction, including ones that write
/// nothing (the id reservation at the start of a write, a lookup that finds its
/// schema or table). Unguarded: [`MetadataWriter::initialize_schema`], the
/// writers' `migrate` functions, and the `CREATE TABLE IF NOT EXISTS` of
/// `ducklake_inlined_data_tables` a staged commit runs first.
#[async_trait::async_trait]
pub trait PostgresCommitGuard: Send + Sync + std::fmt::Debug {
    /// Approve or refuse the commit of the transaction `conn` is running.
    async fn before_commit(
        &self,
        conn: &mut sqlx::PgConnection,
    ) -> std::result::Result<(), CommitGuardError>;
}

/// Commit `tx` once `guard` approves it; with no guard this is `tx.commit()`.
/// A refusal rolls `tx` back and returns
/// [`DuckLakeError::CommitRefused`](crate::DuckLakeError::CommitRefused).
pub(crate) async fn commit_guarded(
    tx: sqlx::Transaction<'_, Postgres>,
    guard: Option<&dyn PostgresCommitGuard>,
) -> Result<()> {
    approve_commit(tx, guard).await?.commit().await?;
    Ok(())
}

/// [`commit_guarded`] for the commits that report a failed `COMMIT` as
/// [`DuckLakeError::CommitOutcomeUnknown`](crate::DuckLakeError::CommitOutcomeUnknown).
/// A refusal is never reported that way: the guard runs before `COMMIT` is sent.
pub(crate) async fn commit_networked_guarded(
    tx: sqlx::Transaction<'_, Postgres>,
    guard: Option<&dyn PostgresCommitGuard>,
) -> Result<()> {
    crate::metadata_writer::commit_networked(approve_commit(tx, guard).await?).await
}

/// Hand `tx` back once `guard` approves it, or roll it back on a refusal.
async fn approve_commit<'c>(
    mut tx: sqlx::Transaction<'c, Postgres>,
    guard: Option<&dyn PostgresCommitGuard>,
) -> Result<sqlx::Transaction<'c, Postgres>> {
    let Some(guard) = guard else {
        return Ok(tx);
    };
    let Err(refusal) = guard.before_commit(&mut tx).await else {
        return Ok(tx);
    };
    // A failed rollback leaves the transaction to the server, which aborts it
    // when the connection closes; either way nothing was committed.
    if let Err(error) = tx.rollback().await {
        tracing::warn!(%error, "failed to roll back a transaction its commit guard refused");
    }
    Err(crate::DuckLakeError::CommitRefused(refusal))
}

/// PostgreSQL-based metadata writer for DuckLake catalogs.
///
/// Bound to a single `catalog_id` at construction. To write to a different
/// catalog, construct a new writer with the desired `catalog_id`.
#[derive(Debug, Clone)]
pub struct PostgresMetadataWriter {
    pool: PgPool,
    catalog_id: i64,
    lock_timeout_ms: u32,
    commit_guard: Option<Arc<dyn PostgresCommitGuard>>,
    data_inlining_row_limit: Option<usize>,
    reserve_retry_snapshots: bool,
}

impl PostgresMetadataWriter {
    /// [`MetadataWriter::register_existing_data_files`], giving the table
    /// exactly `tags` in the same commit when they are given.
    #[allow(clippy::too_many_arguments)]
    fn register_existing_data_files_tagged(
        &self,
        schema_name: &str,
        table_name: &str,
        columns: &[ColumnDef],
        column_ids: &[i64],
        files: &[PromotedFile],
        layout: Option<&PromoteLayout>,
        mode: WriteMode,
        tags: Option<&CarriedTags>,
    ) -> Result<CommitIds> {
        // This method bypasses begin_write_transaction, so it must do begin's
        // input validation itself. `column_ids[i]` is inserted for `columns[i]`
        // (finalize_snapshot zips them), so a length mismatch would silently drop
        // the trailing columns.
        if let Some(tags) = tags {
            validate_carried_tags(0, tags)?;
        }
        if columns.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "register_existing_data_file requires at least one column".to_string(),
            ));
        }
        let catalog_column_count = catalog_column_defs(columns)?.len();
        if column_ids.len() != catalog_column_count {
            return Err(crate::DuckLakeError::InvalidConfig(format!(
                "register_existing_data_file: column_ids (len {}) must match catalog column nodes (len {})",
                column_ids.len(),
                catalog_column_count
            )));
        }
        // An all-empty layout is the same as none, so the commit path below never
        // has to distinguish "asked for nothing" from "asked for no layout".
        let layout = match layout {
            Some(layout) if !layout.is_empty() => Some(layout),
            _ => None,
        };
        let mints_partition_spec = layout.is_some_and(|layout| !layout.partition_by.is_empty());

        // One path may appear once in a batch. Official's plural entry point
        // DEDUPLICATES instead, keeping the first and skipping the rest
        // (`ducklake_add_data_files.cpp:299-308` at 08089b16, pinned by
        // `test/sql/add_files/add_files_overlapping_globs.test`), because its entries
        // are bare paths produced by glob expansion: overlapping globs are routine,
        // and two entries for one path are byte-identical, so dropping one loses
        // nothing.
        //
        // Here an entry is not a path but a `PromotedFile` carrying record count,
        // sizes, row-id policy, partition values, ownership and its own delete file —
        // none of it derived, all of it the caller's. Two entries for one path can
        // disagree on every field, so "keep the first" is a silent choice between
        // them. The case that decides it: two entries, same path, only the second
        // carrying the delete file. Deduplicating drops that delete and the
        // destination then reads rows the source had deleted — a wrong answer
        // produced by the safer-looking option. Refusing loses nothing, since a
        // caller passing an explicit list has no glob to overlap.
        //
        // The residual is narrower than the refusal: the argument above only bites
        // when the entries DISAGREE. Two structurally identical entries have no
        // delete file to lose and no field to choose between, so refusing those is
        // stricter than official with nothing gained. Splitting the two cases is
        // #328.
        //
        // Exact spellings only. Two ways of writing one object (relative vs absolute)
        // are not resolvable here — that needs the table path the commit has not
        // looked up yet — and official's normalization is likewise about glob and URL
        // forms, not catalog path resolution.
        let mut seen_paths = std::collections::HashSet::with_capacity(files.len());
        // Indexed once for the batch: every stat of every file is checked against
        // it, and a wide table's batch would otherwise scan the id list per stat.
        let adopted_column_ids: std::collections::HashSet<i64> =
            column_ids.iter().copied().collect();
        for entry in files {
            let (file, delete) = (&entry.file, entry.delete.as_ref());
            if !seen_paths.insert(file.path.as_str()) {
                return Err(crate::DuckLakeError::InvalidConfig(format!(
                    "register_existing_data_files: {} appears more than once in the batch. Each \
                     entry becomes its own ducklake_data_file row, so a repeat would double the \
                     table's record count and hand one object two row-id ranges. Union the \
                     entries for a path into one.",
                    file.path
                )));
            }
            // Both ways of getting ownership wrong are refused here, where the caller
            // can still fix them.
            //
            // Naming THIS catalog as owner is a contradiction, and a silent leak: the
            // row would be a reference nobody schedules, while the owner cleanup that
            // would have reclaimed it is this very catalog, holding itself back for as
            // long as its own row stands.
            //
            // A reference with a RELATIVE path is worse — it deletes rather than leaks.
            // `all_reference_paths` hands cleanup the stored path verbatim, which the
            // owner then compares against its own fully-resolved key; a relative
            // spelling can never match, so the owner's cleanup is not deferred and
            // reclaims the object while this row still names it. (The row does not even
            // read back correctly here: a relative path resolves through THIS catalog's
            // schema and table rows, not the owner's.)
            for (kind, path, owner, is_relative) in [
                Some((
                    "file",
                    file.path.as_str(),
                    file.owner_catalog_id,
                    file.path_is_relative,
                )),
                delete.map(|delete| {
                    (
                        "delete file",
                        delete.path.as_str(),
                        delete.owner_catalog_id,
                        delete.path_is_relative,
                    )
                }),
            ]
            .into_iter()
            .flatten()
            {
                let Some(owner) = owner else {
                    continue;
                };
                if owner == self.catalog_id {
                    return Err(crate::DuckLakeError::InvalidConfig(format!(
                        "register_existing_data_file: {kind} {path} owner_catalog_id {owner} is \
                         this catalog; a row that references its own catalog's file is never \
                         reclaimed by anyone. Leave it unset for a file this catalog owns."
                    )));
                }
                if is_relative {
                    return Err(crate::DuckLakeError::InvalidConfig(format!(
                        "register_existing_data_file: {kind} {path} references catalog {owner} \
                         but its path is relative, so it resolves through this catalog's layout \
                         and never matches the object the owner's cleanup defers against. Mark \
                         it absolute with `with_absolute_path()`."
                    )));
                }
            }
            // A partition_id alongside a layout that mints one can only name a
            // generation this very commit is about to retire. Refuse rather than
            // silently overwrite it: the caller is working from a stale spec.
            if let Some(partition_id) = file.partition_id.filter(|_| mints_partition_spec) {
                return Err(crate::DuckLakeError::InvalidConfig(format!(
                    "register_existing_data_files: {} carries partition_id {partition_id} while \
                     this batch establishes a new partition spec, whose generation does not exist \
                     yet. Supply the values alone with DataFileInfo::with_partition_values.",
                    file.path
                )));
            }
            // A file's statistics are stored as given, under the ids adopted
            // above, so each must name one of them. A stat for any other column
            // is not merely dead weight: the commit merges every per-file row
            // into the roll-up by `column_id`, so it would put a table-wide
            // bound on a column the table does not have. And a column may be
            // described once per file: a repeat would merge one file's values
            // twice under rows that disagree. Both are a caller working from
            // the wrong column set — refused here, where it can still fix them.
            let mut seen_columns =
                std::collections::HashSet::with_capacity(file.column_stats.len());
            for stat in &file.column_stats {
                if !adopted_column_ids.contains(&stat.column_id) {
                    return Err(crate::DuckLakeError::InvalidConfig(format!(
                        "register_existing_data_files: {} carries statistics for column_id {}, \
                         which is not among the adopted column_ids {column_ids:?}. A promoted \
                         file's statistics are stored as given, so they must describe the \
                         columns this registration creates.",
                        file.path, stat.column_id
                    )));
                }
                if !seen_columns.insert(stat.column_id) {
                    return Err(crate::DuckLakeError::InvalidConfig(format!(
                        "register_existing_data_files: {} carries statistics for column_id {} \
                         more than once. One row per column per file, or the table roll-up \
                         counts this file twice.",
                        file.path, stat.column_id
                    )));
                }
            }
        }
        // The catalogs whose rows the batch's references copy (a fork's
        // source), locked with this one so their expire, compaction and
        // drop wait for the commit.
        let source_catalogs: std::collections::BTreeSet<i64> = files
            .iter()
            .filter_map(|entry| entry.source_rows.map(|rows| rows.catalog_id))
            .filter(|catalog| *catalog != self.catalog_id)
            .collect();
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            // Ascending ids, so two forks locking the same catalogs in opposite
            // roles cannot deadlock.
            let mut locked = source_catalogs.clone();
            locked.insert(self.catalog_id);
            for catalog in locked {
                lock_catalog(catalog, self.lock_timeout_ms, &mut tx).await?;
            }
            refuse_removed_source_rows(files, &mut tx).await?;
            let legacy = legacy_owner_columns(&mut tx).await?;
            let existing_table = refuse_foreign_column_ids(
                self.catalog_id,
                schema_name,
                table_name,
                columns,
                column_ids,
                &mut tx,
            )
            .await?;

            // No begin_write_transaction: derive the conflict base (catalog head)
            // and a table-id hint (used only if the table doesn't exist yet) here.
            let base_snapshot: i64 = sqlx::query_scalar(
                "SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_catalog_snapshot_map
                 WHERE catalog_id = $1",
            )
            .bind(self.catalog_id)
            .fetch_one(&mut *tx)
            .await?;
            let table_id_hint = reserve_ids("ducklake_table", "table_id", 1, &mut tx).await?[0];

            // finalize inserts the columns with the adopted `column_ids`
            // (OVERRIDING SYSTEM VALUE), so the file's field-ids match. `mode`
            // applies to the batch as a whole: a Replace retires the prior
            // generation exactly once, here, before any of `files` lands.
            let (snapshot_id, schema_id, table_id) = finalize_snapshot(
                self.catalog_id,
                schema_name,
                table_name,
                table_id_hint,
                columns,
                column_ids,
                mode,
                base_snapshot,
                &mut tx,
            )
            .await?;

            // The layout goes on this same snapshot, between the columns and the
            // fence. It has to: a partition spec names its keys by column NAME, and
            // the only commit that creates those columns under the SOURCE's
            // `column_ids` is this one. Establishing it here is what lets a
            // partitioned promote be a single commit rather than a bootstrap
            // registration, a SET, and a re-registration.
            if let Some(layout) = layout {
                if !layout.partition_by.is_empty() {
                    // Setting a partition spec is DDL. Idempotent against the bump
                    // finalize_snapshot already made when it created the table.
                    record_schema_version_bump(self.catalog_id, table_id, snapshot_id, &mut tx)
                        .await?;
                    write_partition_generation(
                        table_id,
                        snapshot_id,
                        &layout.partition_by,
                        &mut tx,
                    )
                    .await?;
                }
                if !layout.sorted_by.is_empty() {
                    // Sort order is not DDL (see `set_sort_spec`): no version bump.
                    write_sort_generation(table_id, snapshot_id, &layout.sorted_by, &mut tx)
                        .await?;
                }
            }

            // The table's tags, exactly `tags`: every other live one ends here.
            // Changing an existing table's tags is what `set_tag` records: a
            // `schema_version` bump (no ledger row) and `altered_table`.
            let tags_changed = match (tags, existing_table) {
                (Some(tags), Some(existing)) if existing == table_id => {
                    live_tags(self.catalog_id, table_id, &mut tx).await? != tags.sorted()
                },
                _ => false,
            };
            let rewrite_tags = existing_table != Some(table_id) || tags_changed;
            if let Some(tags) = tags.filter(|_| rewrite_tags) {
                sqlx::query(
                    "UPDATE ducklake_catalog_tag SET end_snapshot = $1
                     WHERE catalog_id = $2 AND object_type = 'table' AND object_id = $3
                       AND end_snapshot IS NULL",
                )
                .bind(snapshot_id)
                .bind(self.catalog_id)
                .bind(table_id)
                .execute(&mut *tx)
                .await?;
                sqlx::query(
                    "UPDATE ducklake_catalog_column_tag SET end_snapshot = $1
                     WHERE catalog_id = $2 AND table_id = $3 AND end_snapshot IS NULL",
                )
                .bind(snapshot_id)
                .bind(self.catalog_id)
                .bind(table_id)
                .execute(&mut *tx)
                .await?;
                for (key, value) in &tags.table {
                    sqlx::query(
                        "INSERT INTO ducklake_catalog_tag
                             (catalog_id, object_type, object_id, begin_snapshot,
                              end_snapshot, key, value)
                         VALUES ($1, 'table', $2, $3, NULL, $4, $5)",
                    )
                    .bind(self.catalog_id)
                    .bind(table_id)
                    .bind(snapshot_id)
                    .bind(key)
                    .bind(value)
                    .execute(&mut *tx)
                    .await?;
                }
                for (column_id, key, value) in &tags.columns {
                    sqlx::query(
                        "INSERT INTO ducklake_catalog_column_tag
                             (catalog_id, table_id, column_id, begin_snapshot,
                              end_snapshot, key, value)
                         VALUES ($1, $2, $3, $4, NULL, $5, $6)",
                    )
                    .bind(self.catalog_id)
                    .bind(table_id)
                    .bind(column_id)
                    .bind(snapshot_id)
                    .bind(key)
                    .bind(value)
                    .execute(&mut *tx)
                    .await?;
                }
            }

            if tags_changed {
                let previous: Option<i64> = sqlx::query_scalar(
                    "SELECT MAX(s.schema_version) FROM ducklake_snapshot s
                     JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                     WHERE m.catalog_id = $1 AND s.snapshot_id < $2",
                )
                .bind(self.catalog_id)
                .bind(snapshot_id)
                .fetch_one(&mut *tx)
                .await?;
                sqlx::query(
                    "UPDATE ducklake_snapshot SET schema_version = $1
                     WHERE snapshot_id = $2 AND schema_version <= $1",
                )
                .bind(previous.unwrap_or(0) + 1)
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;
                let altered = format!("altered_table:{table_id}");
                let recorded: Option<String> = sqlx::query_scalar(
                    "SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = $1",
                )
                .bind(snapshot_id)
                .fetch_optional(&mut *tx)
                .await?
                .flatten();
                if !snapshot_has_change(&recorded.unwrap_or_default(), &altered) {
                    record_snapshot_changes(
                        &mut tx,
                        snapshot_id,
                        &altered,
                        &SnapshotCommitMetadata::default(),
                    )
                    .await?;
                }
            }

            // Rowids: a fresh range by default, or the source's carried value
            // when the caller supplied one. See `allocate_row_id_start`. Within a
            // batch the allocator moves file by file, so two Assign files never
            // draw the same range.
            sqlx::query(
                "INSERT INTO ducklake_table_stats (table_id, record_count, next_row_id, file_size_bytes)
                 VALUES ($1, 0, 0, 0)
                 ON CONFLICT (table_id) DO NOTHING",
            )
            .bind(table_id)
            .execute(&mut *tx)
            .await?;
            let first_row_id: i64 = sqlx::query_scalar(
                "SELECT next_row_id FROM ducklake_table_stats WHERE table_id = $1",
            )
            .bind(table_id)
            .fetch_one(&mut *tx)
            .await?;

            // Partition-spec fence + validation. A promoted file is registered
            // as-is, so the caller is asserting it already holds rows of exactly one
            // partition (official DuckLake's ducklake_add_data_files makes the same
            // assumption, deriving the values from the file's Hive path). We check
            // everything checkable without reading the data: the file agrees with the
            // live generation, and its values fit that generation's keys.
            //
            // Read once for the batch — the catalog lock is held, so the live
            // generation cannot move underneath the loop, including when the block
            // above is what made it live.
            let live_partition_id: Option<i64> = sqlx::query_scalar(
                "SELECT partition_id FROM ducklake_partition_info
                 WHERE table_id = $1 AND end_snapshot IS NULL",
            )
            .bind(table_id)
            .fetch_optional(&mut *tx)
            .await?;
            // Every catalog column node's `(column_id, type)`, nested children
            // included: `column_ids` is 1:1 with these nodes, not with the
            // top-level `columns`.
            let catalog_fields = crate::metadata_writer::catalog_fields(columns, column_ids)?;
            let mut transforms: Vec<String> = Vec::new();
            let mut key_column_types: Vec<Option<arrow::datatypes::DataType>> = Vec::new();
            if let Some(partition_id) = live_partition_id {
                let key_rows = sqlx::query(
                    "SELECT transform, column_id FROM ducklake_partition_column
                     WHERE table_id = $1 AND partition_id = $2
                     ORDER BY partition_key_index",
                )
                .bind(table_id)
                .bind(partition_id)
                .fetch_all(&mut *tx)
                .await?;
                for (key_index, row) in key_rows.iter().enumerate() {
                    transforms.push(row.try_get::<String, _>(0)?);
                    // Resolve each key's column_id to the Arrow type of the column
                    // node with that field id, so an `identity` value can be
                    // cast-checked the way official's MapHiveColumn does. Official
                    // looks a partition field up by field id too
                    // (`GetByFieldIndex`), among the table's own fields, so it
                    // always finds the key's column: official refuses to drop a
                    // partition key's column. Promoted columns without it are
                    // refused for the same reason, rather than registered with
                    // the key unchecked.
                    let column_id: i64 = row.try_get(1)?;
                    let Some((_, ducklake_type)) =
                        catalog_fields.iter().find(|(id, _)| *id == column_id)
                    else {
                        return Err(crate::DuckLakeError::InvalidConfig(format!(
                            "cannot promote into table {table_id}: its live partition key \
                             {key_index} is on column_id {column_id}, which the promoted \
                             columns do not include"
                        )));
                    };
                    key_column_types.push(crate::types::ducklake_to_arrow_type(ducklake_type).ok());
                }
            }

            let mut next_row_id = first_row_id;
            let mut batch_records: i64 = 0;
            let mut batch_bytes: i64 = 0;
            for entry in files {
                // A minted generation is stamped on here, not by the caller: its id
                // did not exist when the batch was built (the `partition_id.is_some()`
                // combination was refused above).
                let stamped;
                let file = match live_partition_id.filter(|_| mints_partition_spec) {
                    Some(partition_id) => {
                        stamped = entry
                            .file
                            .clone()
                            .with_partition(partition_id, entry.file.partition_values.clone());
                        &stamped
                    },
                    None => &entry.file,
                };

                // Diagnose the promote-specific case before the shared fence: a caller
                // that supplied no partition assignment for a partitioned table has not
                // lost a race, so the fence's "concurrent SET PARTITIONED BY … retry"
                // wording would send them chasing a problem that does not exist. Tell
                // them what to actually do instead.
                //
                // Deliberately NOT exempting a 0-row file, unlike the shared fence.
                // That exemption exists for the empty-Replace truncate marker a write
                // session emits, which has no promote equivalent — a promoted file is
                // one the caller actually produced. Official agrees: `AddFileToTable`
                // compares the derived value count against the spec's key count with no
                // row-count exception, so an empty file with no assignment is rejected
                // there too.
                if file.partition_id.is_none() && live_partition_id.is_some() {
                    return Err(crate::DuckLakeError::InvalidConfig(format!(
                        "cannot promote {} into table {table_id}: the table is partitioned, so a \
                         registered file must declare the single partition its rows belong to. \
                         Attach it with DataFileInfo::with_partition (copy the values from the \
                         source catalog, or derive them from the file's Hive path).",
                        file.path
                    )));
                }
                // The mirror of the stale-`partition_id` refusal above: values with no
                // generation to hang them off. Nothing downstream catches this —
                // `enforce_partition_fence` passes when both ids are None and
                // `validate_promoted_partition_values` is gated on the file's id — so
                // `insert_partition_metadata` would write
                // `ducklake_file_partition_value` rows under a NULL `partition_id` in a
                // table with no live spec. No reader can use that shape and no other
                // write path produces it. Reached only on an unpartitioned table: a
                // partitioned one is diagnosed above, and a batch that mints a spec has
                // already stamped every file.
                if file.partition_id.is_none() && !file.partition_values.is_empty() {
                    return Err(crate::DuckLakeError::InvalidConfig(format!(
                        "cannot promote {} into table {table_id}: it carries {} partition \
                         value(s) but names no partition generation, and the table has no live \
                         spec for them to belong to. Establish one in this commit \
                         (PromoteLayout::partition_by), or drop the values.",
                        file.path,
                        file.partition_values.len()
                    )));
                }
                crate::metadata_writer::enforce_partition_fence(table_id, live_partition_id, file)?;
                if live_partition_id.is_some() && file.partition_id.is_some() {
                    crate::metadata_writer::validate_promoted_partition_values(
                        table_id,
                        &transforms,
                        &key_column_types,
                        file,
                    )?;
                }

                let row_ids = crate::metadata_writer::allocate_row_id_start(next_row_id, file);
                next_row_id = next_row_id.saturating_add(row_ids.advance);
                batch_records = batch_records.saturating_add(file.record_count);
                batch_bytes = batch_bytes.saturating_add(file.file_size_bytes);

                let data_file_id: i64 = sqlx::query_scalar(
                    "INSERT INTO ducklake_data_file
                         (table_id, path, path_is_relative, file_size_bytes,
                          footer_size, record_count, row_id_start, begin_snapshot,
                          partial_max)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) RETURNING data_file_id",
                )
                .bind(table_id)
                .bind(&file.path)
                .bind(file.path_is_relative)
                .bind(file.file_size_bytes)
                .bind(file.footer_size)
                .bind(file.record_count)
                .bind(row_ids.stored)
                .bind(snapshot_id)
                .bind(entry.partial_max)
                .fetch_one(&mut *tx)
                .await?;
                // Ownership is the one thing registration decides that no other
                // write path does: no reference row for a file this catalog owns
                // (including one promoted from outside its own layout), one naming
                // the source's catalog for a reference. Every reclaim path reads it.
                if let Some(owner) = file.owner_catalog_id {
                    record_file_reference(&mut tx, FileTable::Data, data_file_id, owner, legacy)
                        .await?;
                }
                // Persist the caller-supplied partition assignment. Without this a
                // promoted file lands with no partition_id and no
                // ducklake_file_partition_value rows, i.e. unprunable and inconsistent
                // with the table's spec.
                insert_partition_metadata(&mut tx, table_id, data_file_id, file).await?;
                // And its per-column zone maps, under the id just assigned. A
                // promoted file is registered as-is, so these are the source
                // catalog's rows for the same bytes — which is why the caller
                // copies them rather than re-reading the footer: `contains_nan`
                // is not in a footer, and without it a float max is never
                // trusted. Empty means no rows, and the roll-up below then
                // reports the file's columns as unknown, exactly as the source did.
                insert_file_column_stats(&mut tx, table_id, data_file_id, &file.column_stats)
                    .await?;

                // An existing positional delete file travels with its data file: same
                // commit, same snapshot, hanging off the id just assigned. The path is
                // stored as given (a fork marks it absolute, pointing at the source's
                // object), like the data file's.
                if let Some(delete) = &entry.delete {
                    let delete_file_id: i64 = sqlx::query_scalar(
                        "INSERT INTO ducklake_delete_file
                             (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                              footer_size, delete_count, begin_snapshot)
                         VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING delete_file_id",
                    )
                    .bind(data_file_id)
                    .bind(table_id)
                    .bind(&delete.path)
                    .bind(delete.path_is_relative)
                    .bind(delete.file_size_bytes)
                    .bind(delete.footer_size)
                    .bind(delete.delete_count)
                    .bind(snapshot_id)
                    .fetch_one(&mut *tx)
                    .await?;
                    if let Some(owner) = delete.owner_catalog_id {
                        record_file_reference(
                            &mut tx,
                            FileTable::Delete,
                            delete_file_id,
                            owner,
                            legacy,
                        )
                        .await?;
                    }
                }
            }

            // Merge the batch's statistics into the table-wide roll-up, as every
            // other register path does.
            merge_file_table_column_stats(
                &mut tx,
                table_id,
                &catalog_fields,
                &crate::metadata_writer::file_column_stats(files.iter().map(|entry| &entry.file)),
            )
            .await?;

            // A layout is DDL, but only worth its own entry when finalize did not
            // already record one for this table on this snapshot: a table created
            // here is `created_table`, and a column change is already
            // `altered_table`. Appending a second entry would report one DDL as two.
            if layout.is_some() {
                let created = format!(
                    "created_table:{}",
                    crate::metadata_writer::quote_snapshot_table(schema_name, table_name)
                );
                let altered = format!("altered_table:{table_id}");
                let recorded: Option<String> = sqlx::query_scalar(
                    "SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = $1",
                )
                .bind(snapshot_id)
                .fetch_optional(&mut *tx)
                .await?
                .flatten();
                let recorded = recorded.unwrap_or_default();
                if !snapshot_has_change(&recorded, &created)
                    && !snapshot_has_change(&recorded, &altered)
                {
                    record_snapshot_changes(
                        &mut tx,
                        snapshot_id,
                        &altered,
                        &SnapshotCommitMetadata::default(),
                    )
                    .await?;
                }
            }

            if !files.is_empty() {
                sqlx::query(
                    "UPDATE ducklake_table_stats
                     SET next_row_id     = next_row_id + $1,
                         record_count    = record_count + $2,
                         file_size_bytes = file_size_bytes + $3
                     WHERE table_id = $4",
                )
                .bind(next_row_id - first_row_id)
                .bind(batch_records)
                .bind(batch_bytes)
                .bind(table_id)
                .execute(&mut *tx)
                .await?;
            }
            // A Replace that retired rows records their removal, as every other
            // Replace does, also when it registers no file (a fork of an empty
            // source), so the change ledger shows the rows it removed.
            let (replaced_files, replaced_inlined) = if mode == WriteMode::Replace {
                replaced_storage(&mut tx, table_id, snapshot_id).await?
            } else {
                (false, false)
            };
            let changes = table_storage_changes(
                table_id,
                (!files.is_empty()).then_some(false),
                replaced_files,
                replaced_inlined,
            );
            if !changes.is_empty() {
                record_snapshot_changes(
                    &mut tx,
                    snapshot_id,
                    &changes,
                    &SnapshotCommitMetadata::default(),
                )
                .await?;
            }
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;
            // A failed `COMMIT` may have applied: `CommitOutcomeUnknown`, so a
            // caller keeps the files the registration may now name.
            self.commit_networked(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
        })
    }

    /// A manager on this writer's store, with the name of the writer's catalog.
    pub(crate) async fn catalog_manager(
        &self,
    ) -> Result<(crate::multicatalog::MulticatalogManager, String)> {
        let manager = crate::multicatalog::MulticatalogManager::new(self.pool.clone());
        let name = manager
            .list_catalogs()
            .await?
            .into_iter()
            .find(|(id, _)| *id == self.catalog_id)
            .map(|(_, name)| name)
            .ok_or_else(|| {
                crate::DuckLakeError::CatalogNotFound(format!("catalog id {}", self.catalog_id))
            })?;
        Ok((manager, name))
    }

    /// Bind a writer to `catalog_id` of the store behind `pool`. Reads the
    /// store's layout version and runs no DDL; a store that needs migrating is
    /// refused with [`crate::DuckLakeError::MigrationRequired`] until
    /// [`crate::migrate_multicatalog_schema`] runs.
    ///
    /// Use [`crate::multicatalog::MulticatalogManager::create_catalog`] to obtain
    /// or create a catalog id by name.
    pub async fn with_pool(pool: PgPool, catalog_id: i64) -> Result<Self> {
        require_writable_multicatalog(&pool).await?;
        Ok(Self {
            pool,
            catalog_id,
            lock_timeout_ms: DEFAULT_LOCK_TIMEOUT_MS,
            commit_guard: None,
            data_inlining_row_limit: None,
            reserve_retry_snapshots: false,
        })
    }

    pub async fn new(connection_string: &str, catalog_id: i64) -> Result<Self> {
        Self::with_max_connections(connection_string, catalog_id, DEFAULT_MAX_CONNECTIONS).await
    }

    pub async fn with_max_connections(
        connection_string: &str,
        catalog_id: i64,
        max_connections: u32,
    ) -> Result<Self> {
        let url = connection_string.to_string();
        let pool = crate::metadata_provider::connect_on_catalog_runtime(async move {
            PgPoolOptions::new()
                .max_connections(max_connections)
                .connect(&url)
                .await
        })
        .await?;
        Self::with_pool(pool, catalog_id).await
    }

    /// Sets the Postgres `lock_timeout` (ms) applied before `FOR UPDATE`.
    /// `0` disables the timeout — not recommended for production.
    pub fn with_lock_timeout(mut self, ms: u32) -> Self {
        self.lock_timeout_ms = ms;
        self
    }

    /// Runs `guard` inside every metadata transaction this writer commits, right
    /// before `COMMIT`; see [`PostgresCommitGuard`].
    pub fn with_commit_guard(mut self, guard: Arc<dyn PostgresCommitGuard>) -> Self {
        self.commit_guard = Some(guard);
        self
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

    /// Opt in to locking the catalog for the retry of a commit whose
    /// rewritten delete files lost their snapshot id to another commit
    /// ([`MetadataWriter::reserve_commit_snapshot`]). Off by default.
    ///
    /// **This is not DuckLake behaviour.** Official DuckLake retries such a
    /// commit without a lock: it waits, re-dates the files to the snapshot
    /// after the catalog's latest and commits, which another commit can still
    /// beat. Upstream was offered the lock (duckdb/ducklake#1866) and chose to
    /// shorten the re-dating instead (duckdb/ducklake#1875, #1999), as this
    /// crate does by default. With the lock, a retry draws its snapshot id and
    /// holds the catalog lock while it rewrites the files, so it cannot lose
    /// the id again, however often other catalogs of the store commit. The
    /// costs:
    ///
    /// - Every other commit to this catalog waits for the rewrite, and fails
    ///   once it has waited [`Self::with_lock_timeout`].
    /// - The retried snapshot is stamped when it commits, while the commits
    ///   queued behind it are stamped when their transaction began, so their
    ///   times can run behind their ids by the length of the rewrite, which
    ///   misleads time-based lookups (`with_snapshot_at`, expiry by age).
    #[must_use]
    pub fn with_reserved_retry_snapshots(mut self, reserve: bool) -> Self {
        self.reserve_retry_snapshots = reserve;
        self
    }

    /// Drive `future`, a catalog call of this writer, with its
    /// `data_inlining_row_limit` in effect for the call.
    fn block_on<F: std::future::Future + Send>(&self, future: F) -> F::Output
    where
        F::Output: Send,
    {
        crate::metadata_writer::with_writer_inlining_limit(self.data_inlining_row_limit, || {
            crate::metadata_provider::block_on(future)
        })
    }

    pub fn catalog_id(&self) -> i64 {
        self.catalog_id
    }

    /// Tombstone the live table `schema_name.table_name` of this writer's catalog
    /// at a new snapshot, as
    /// [`MulticatalogManager::drop_table_in_catalog`](crate::MulticatalogManager::drop_table_in_catalog)
    /// does, in one transaction committed through this writer's commit guard.
    /// Returns `Ok(false)`, having written nothing, when no such table is live.
    pub fn drop_table(&self, schema_name: &str, table_name: &str) -> Result<bool> {
        for (name, what) in [(schema_name, "Schema"), (table_name, "Table")] {
            if name.trim().is_empty() {
                return Err(crate::DuckLakeError::InvalidConfig(format!(
                    "{what} name cannot be empty"
                )));
            }
        }
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            let dropped = crate::multicatalog::drop_live_table(
                &mut tx,
                self.catalog_id,
                schema_name,
                table_name,
            )
            .await?;
            self.commit(tx).await?;
            Ok(dropped)
        })
    }

    /// Commit `tx`, which holds this catalog's row lock ([`lock_catalog`]),
    /// once its head snapshot has its file id watermark
    /// ([`record_file_id_watermark`]).
    async fn commit(&self, mut tx: sqlx::Transaction<'_, Postgres>) -> Result<()> {
        record_file_id_watermark(&mut tx, self.catalog_id).await?;
        commit_guarded(tx, self.commit_guard.as_deref()).await
    }

    /// [`Self::commit`], reporting a failed `COMMIT` as
    /// [`commit_networked_guarded`] does.
    async fn commit_networked(&self, mut tx: sqlx::Transaction<'_, Postgres>) -> Result<()> {
        record_file_id_watermark(&mut tx, self.catalog_id).await?;
        commit_networked_guarded(tx, self.commit_guard.as_deref()).await
    }
}

/// The live table `schema_name.table_name` of `catalog_id`, if any, with its
/// live columns.
pub(crate) async fn live_named_table_columns(
    catalog_id: i64,
    schema_name: &str,
    table_name: &str,
    connection: &mut sqlx::PgConnection,
) -> Result<Option<(i64, Vec<ExistingCatalogColumn>)>> {
    let table_id: Option<i64> = sqlx::query_scalar(
        "SELECT t.table_id FROM ducklake_table t
         JOIN ducklake_schema s ON s.schema_id = t.schema_id AND s.end_snapshot IS NULL
         JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
         WHERE m.catalog_id = $1 AND s.schema_name = $2 AND t.table_name = $3
           AND t.end_snapshot IS NULL",
    )
    .bind(catalog_id)
    .bind(schema_name)
    .bind(table_name)
    .fetch_optional(&mut *connection)
    .await?;
    let Some(table_id) = table_id else {
        return Ok(None);
    };
    let rows = sqlx::query(
        "SELECT column_id, column_name, column_type, parent_column FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL ORDER BY column_order",
    )
    .bind(table_id)
    .fetch_all(&mut *connection)
    .await?;
    let columns = rows
        .iter()
        .map(|row| {
            Ok(ExistingCatalogColumn {
                column_id: row.try_get(0)?,
                name: row.try_get(1)?,
                ducklake_type: row.try_get(2)?,
                parent_column: row.try_get(3)?,
            })
        })
        .collect::<std::result::Result<Vec<_>, sqlx::Error>>()?;
    Ok(Some((table_id, columns)))
}

/// Refuse to register `columns` under the caller's `column_ids` (the field
/// ids its files carry) as `schema_name.table_name` of `catalog_id` when a
/// live table there gives one of those columns another id, or one of those
/// ids to another column: a write keeps a column's id by its name, so the
/// files' field ids would never resolve, and no retry changes that. Returns
/// the live table's id, if any.
pub(crate) async fn refuse_foreign_column_ids(
    catalog_id: i64,
    schema_name: &str,
    table_name: &str,
    columns: &[ColumnDef],
    column_ids: &[i64],
    connection: &mut sqlx::PgConnection,
) -> Result<Option<i64>> {
    let Some((table_id, existing)) =
        live_named_table_columns(catalog_id, schema_name, table_name, connection).await?
    else {
        return Ok(None);
    };
    let proposed = catalog_column_defs(columns)?;
    let assigned = assign_column_ids(&proposed, &existing, column_ids)?;
    let mut paths: Vec<String> = Vec::with_capacity(proposed.len());
    for column in &proposed {
        let path = match column.parent_index {
            Some(parent) => format!("{}.{}", paths[parent], column.name),
            None => column.name.clone(),
        };
        paths.push(path);
    }
    // Each live column's path, by id.
    let mut existing_paths: std::collections::HashMap<i64, String> =
        std::collections::HashMap::with_capacity(existing.len());
    while existing_paths.len() < existing.len() {
        let before = existing_paths.len();
        for column in &existing {
            if existing_paths.contains_key(&column.column_id) {
                continue;
            }
            let path = match column.parent_column {
                None => column.name.clone(),
                Some(parent) => match existing_paths.get(&parent) {
                    Some(parent) => format!("{parent}.{}", column.name),
                    None => continue,
                },
            };
            existing_paths.insert(column.column_id, path);
        }
        if existing_paths.len() == before {
            break;
        }
    }
    for ((path, wanted), assigned) in paths.iter().zip(column_ids).zip(&assigned) {
        let reason = if wanted != assigned {
            format!("has column_id {assigned} there")
        } else if let Some(other) = existing_paths.get(wanted)
            && other != path
        {
            format!("would take column_id {wanted}, which '{other}' has there")
        } else {
            continue;
        };
        return Err(crate::DuckLakeError::InvalidConfig(format!(
            "register_existing_data_files: column '{path}' of the existing table \
             {schema_name}.{table_name} (table_id {table_id}) {reason}, but the \
             registration adopts column_id {wanted}, the field id its files carry. A write \
             keeps a column's id by name, so the files would not resolve; drop the \
             destination table first, or register under its column ids."
        )));
    }
    Ok(Some(table_id))
}

/// The live tags of table `table_id` in `catalog_id`, as
/// [`CarriedTags::sorted`] lists them.
async fn live_tags(
    catalog_id: i64,
    table_id: i64,
    connection: &mut sqlx::PgConnection,
) -> Result<crate::metadata_writer::SortedTags> {
    let table: Vec<(String, Option<String>)> = sqlx::query_as(
        "SELECT key, value FROM ducklake_catalog_tag
         WHERE catalog_id = $1 AND object_type = 'table' AND object_id = $2
           AND end_snapshot IS NULL",
    )
    .bind(catalog_id)
    .bind(table_id)
    .fetch_all(&mut *connection)
    .await?;
    let columns: Vec<(i64, String, Option<String>)> = sqlx::query_as(
        "SELECT column_id, key, value FROM ducklake_catalog_column_tag
         WHERE catalog_id = $1 AND table_id = $2 AND end_snapshot IS NULL",
    )
    .bind(catalog_id)
    .bind(table_id)
    .fetch_all(&mut *connection)
    .await?;
    Ok(CarriedTags {
        table,
        columns,
    }
    .sorted())
}

/// Refuse tags `set_tag` refuses: a column tag other than `comment`.
pub(crate) fn validate_carried_tags(table_id: i64, tags: &CarriedTags) -> Result<()> {
    for (key, _) in &tags.table {
        validate_name(key, "Tag key")?;
    }
    for (column_id, key, _) in &tags.columns {
        validate_name(key, "Tag key")?;
        tag_change(
            TagTarget::Column {
                table_id,
                column_id: *column_id,
            },
            key,
        )?;
    }
    Ok(())
}

/// Refuse with [`crate::DuckLakeError::Conflict`] a batch whose reference
/// copies a source row that is gone: a data or delete file another catalog's
/// expire, compaction or drop removed after the batch read it. Its object is
/// then scheduled for (or past) deletion with no reference to hold it back, so
/// registering it would name an object cleanup may already have reclaimed.
/// The caller holds the source catalogs' locks, which every removal takes, so
/// a row seen here stands until the reference committed with it holds the
/// object back.
async fn refuse_removed_source_rows(
    files: &[PromotedFile],
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    let rows = files
        .iter()
        .filter_map(|entry| entry.source_rows)
        .collect::<Vec<_>>();
    if rows.is_empty() {
        return Ok(());
    }
    for (kind, table, column, ids) in [
        (
            "data file",
            "ducklake_data_file",
            "data_file_id",
            rows.iter()
                .map(|rows| rows.data_file_id)
                .collect::<Vec<_>>(),
        ),
        (
            "delete file",
            "ducklake_delete_file",
            "delete_file_id",
            rows.iter()
                .filter_map(|rows| rows.delete_file_id)
                .collect::<Vec<_>>(),
        ),
    ] {
        if ids.is_empty() {
            continue;
        }
        let present: std::collections::HashSet<i64> = sqlx::query_scalar(AssertSqlSafe(format!(
            "SELECT {column} FROM {table} WHERE {column} = ANY($1)"
        )))
        .bind(&ids)
        .fetch_all(&mut **tx)
        .await?
        .into_iter()
        .collect();
        if let Some(missing) = ids.iter().find(|id| !present.contains(id)) {
            return Err(crate::DuckLakeError::Conflict(format!(
                "source {kind} {missing} was removed (expired, compacted or dropped) after it \
                 was read; retry the fork"
            )));
        }
    }
    Ok(())
}

async fn lock_catalog(
    catalog_id: i64,
    lock_timeout_ms: u32,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    if lock_timeout_ms > 0 {
        sqlx::query(AssertSqlSafe(format!(
            "SET LOCAL lock_timeout = {}",
            lock_timeout_ms
        )))
        .execute(&mut **tx)
        .await?;
    }
    let row =
        sqlx::query("SELECT catalog_id FROM ducklake_catalog WHERE catalog_id = $1 FOR UPDATE")
            .bind(catalog_id)
            .fetch_optional(&mut **tx)
            .await?;
    if row.is_none() {
        return Err(crate::DuckLakeError::CatalogNotFound(format!(
            "catalog_id {}",
            catalog_id
        )));
    }
    Ok(())
}

async fn assert_schema_in_catalog(
    catalog_id: i64,
    schema_id: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    let row = sqlx::query(
        "SELECT 1 FROM ducklake_catalog_schema_map
         WHERE catalog_id = $1 AND schema_id = $2",
    )
    .bind(catalog_id)
    .bind(schema_id)
    .fetch_optional(&mut **tx)
    .await?;
    if row.is_none() {
        return Err(crate::DuckLakeError::InvalidConfig(format!(
            "schema_id {} does not belong to catalog_id {}",
            schema_id, catalog_id
        )));
    }
    Ok(())
}

async fn assert_table_in_catalog(
    catalog_id: i64,
    table_id: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    let row = sqlx::query(
        "SELECT m.catalog_id FROM ducklake_table t
         LEFT JOIN ducklake_catalog_schema_map m ON m.schema_id = t.schema_id
         WHERE t.table_id = $1",
    )
    .bind(table_id)
    .fetch_optional(&mut **tx)
    .await?;
    match row {
        None => Err(crate::DuckLakeError::TableNotFound(format!(
            "table_id {}",
            table_id
        ))),
        Some(r) => {
            let owner: Option<i64> = r.try_get(0)?;
            if owner != Some(catalog_id) {
                Err(crate::DuckLakeError::InvalidConfig(format!(
                    "table_id {} does not belong to catalog_id {}",
                    table_id, catalog_id
                )))
            } else {
                Ok(())
            }
        },
    }
}

/// Create a new snapshot for a sort-spec DDL change and advance this catalog's
/// head, carrying the current `schema_version` forward; the caller bumps it, as
/// official does for a sort change, and writes no `ducklake_schema_versions`
/// row. Returns the new snapshot id.
async fn insert_metadata_snapshot(
    catalog_id: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<i64> {
    crate::metadata_writer_postgres::utc_snapshot_time(tx).await?;
    let snapshot_id: i64 = sqlx::query(
        "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
         VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
    )
    .fetch_one(&mut **tx)
    .await?
    .try_get(0)?;
    sqlx::query(
        "INSERT INTO ducklake_catalog_snapshot_map (catalog_id, snapshot_id) VALUES ($1, $2)",
    )
    .bind(catalog_id)
    .bind(snapshot_id)
    .execute(&mut **tx)
    .await?;
    // Carry the live schema_version forward; the sort change's caller bumps it.
    let carried: i64 = sqlx::query(
        "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
         JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
         WHERE m.catalog_id = $1 AND s.snapshot_id <> $2",
    )
    .bind(catalog_id)
    .bind(snapshot_id)
    .fetch_one(&mut **tx)
    .await?
    .try_get(0)?;
    sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
        .bind(carried)
        .bind(snapshot_id)
        .execute(&mut **tx)
        .await?;
    Ok(snapshot_id)
}

/// Reject a `table_id` whose table has been dropped, so a tag cannot outlive its table.
async fn assert_table_live(
    table_id: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    let live: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM ducklake_table WHERE table_id = $1 AND end_snapshot IS NULL)",
    )
    .bind(table_id)
    .fetch_one(&mut **tx)
    .await?;
    if live {
        Ok(())
    } else {
        Err(crate::DuckLakeError::InvalidConfig(format!(
            "table_id {table_id} is not live"
        )))
    }
}

/// Reject only a `table_id` hint that exists and belongs to ANOTHER catalog. A
/// hint that does not yet exist is fine — it is the id reserved at begin that
/// `finalize_snapshot` is about to create under this catalog (first write to a
/// new table). Used by the commit path (`register_data_file`/`publish_snapshot`),
/// which must tolerate a not-yet-created table while still catching a caller that
/// hands in a different catalog's table.
async fn assert_table_not_in_other_catalog(
    catalog_id: i64,
    table_id: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    let row = sqlx::query(
        "SELECT m.catalog_id FROM ducklake_table t
         LEFT JOIN ducklake_catalog_schema_map m ON m.schema_id = t.schema_id
         WHERE t.table_id = $1",
    )
    .bind(table_id)
    .fetch_optional(&mut **tx)
    .await?;
    if let Some(r) = row {
        let owner: Option<i64> = r.try_get(0)?;
        if owner != Some(catalog_id) {
            return Err(crate::DuckLakeError::InvalidConfig(format!(
                "table_id {} does not belong to catalog_id {}",
                table_id, catalog_id
            )));
        }
    }
    Ok(())
}

/// Reserve `n` ids from the IDENTITY-backing sequence of `table.col` WITHOUT
/// inserting rows, so begin can hand out column/schema/table ids (column ids are
/// the parquet field-ids baked into the staged file) that the commit later
/// inserts explicitly via `OVERRIDING SYSTEM VALUE`. Sequences are
/// non-transactional, so gaps from an aborted write are fine and expected. The
/// ids come back in order.
async fn reserve_ids(
    table: &str,
    col: &str,
    n: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<Vec<i64>> {
    if n <= 0 {
        return Ok(Vec::new());
    }
    let rows =
        sqlx::query("SELECT nextval(pg_get_serial_sequence($1, $2)) FROM generate_series(1, $3)")
            .bind(table)
            .bind(col)
            .bind(n)
            .fetch_all(&mut **tx)
            .await?;
    rows.into_iter().map(|r| Ok(r.try_get(0)?)).collect()
}

/// Optimistic-concurrency check for a `Replace` commit. Run under the catalog
/// `FOR UPDATE` lock at the commit point, BEFORE this writer inserts its own
/// files/columns and before `advance_catalog_head`. Because snapshot ids are
/// assigned at commit (id order == commit order per catalog) and all metadata is
/// written at commit (no dormant rows), this scalar check is exact: if any data
/// file, delete file OR column of the table has `begin_snapshot` or
/// `end_snapshot` > `base` (the catalog head observed at begin), or an inlined
/// delete row has `begin_snapshot` > `base`, another writer changed this table
/// since this write began ⇒ [`DuckLakeError::Conflict`](crate::DuckLakeError::Conflict). Catches a data Replace
/// (new file begin), a fileless `CREATE`/Replace (new column begin), a DROP
/// (end-stamp), and a DELETE that wrote or retired only a delete file or an
/// inlined delete. The writer's own rows are not written yet, so the check
/// never self-conflicts. (`Append` does not call this unless the write set an
/// expected base snapshot: concurrent appends commute, matching upstream DuckLake.)
/// An inlined-data flush ([`ConflictScope::InlinedFlush`]) does not count delete
/// files: official DuckLake commits a flush over a concurrent delete file.
pub(crate) async fn detect_replace_conflict(
    table_id: i64,
    base_snapshot: i64,
    scope: ConflictScope,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    let conflict = sqlx::query(
        "SELECT 1 WHERE EXISTS (SELECT 1 FROM ducklake_data_file
             WHERE table_id = $1 AND (begin_snapshot > $2 OR end_snapshot > $2))
           OR EXISTS (SELECT 1 FROM ducklake_column
             WHERE table_id = $1 AND (begin_snapshot > $2 OR end_snapshot > $2))
           OR ($3 AND EXISTS (SELECT 1 FROM ducklake_delete_file
             WHERE table_id = $1 AND (begin_snapshot > $2 OR end_snapshot > $2)))",
    )
    .bind(table_id)
    .bind(base_snapshot)
    .bind(scope.counts_delete_files())
    .fetch_optional(&mut **tx)
    .await?;
    if conflict.is_some() {
        return Err(crate::DuckLakeError::Conflict(format!(
            "Replace on table {table_id} conflicts with a concurrent write committed since \
             snapshot {base_snapshot}; aborting (retry the write against the new generation)"
        )));
    }
    for (table_name, system) in inlined_tables(tx, table_id).await? {
        let sql = format!(
            "SELECT 1 FROM {} WHERE {} > $1 OR {} > $1 LIMIT 1",
            quote_ident(&table_name),
            system.begin_snapshot,
            system.end_snapshot,
        );
        if sqlx::query(AssertSqlSafe(sql))
            .bind(base_snapshot)
            .fetch_optional(&mut **tx)
            .await?
            .is_some()
        {
            return Err(crate::DuckLakeError::Conflict(format!(
                "Replace on table {table_id} conflicts with inlined data committed since \
                 snapshot {base_snapshot}; aborting"
            )));
        }
    }
    detect_inlined_delete_since(table_id, base_snapshot, tx).await
}

/// Conflict when the row of `table_id` began after `base_snapshot`: a write
/// that expects the catalog at that snapshot found the table's name free.
async fn detect_created_table_conflict(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    base_snapshot: i64,
) -> Result<()> {
    let created: bool = sqlx::query_scalar(
        "SELECT EXISTS (SELECT 1 FROM ducklake_table WHERE table_id = $1 AND begin_snapshot > $2)",
    )
    .bind(table_id)
    .bind(base_snapshot)
    .fetch_one(&mut **tx)
    .await?;
    if created {
        return Err(crate::metadata_writer::created_table_conflict(
            table_id,
            base_snapshot,
        ));
    }
    Ok(())
}

/// Abort with [`crate::DuckLakeError::Conflict`] when the table's inlined
/// delete table holds a row committed after `base_snapshot`: another writer
/// deleted rows of the table's data files without writing a delete file.
pub(crate) async fn detect_inlined_delete_since(
    table_id: i64,
    base_snapshot: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    let table = crate::metadata_provider::inlined_delete_table_name(table_id)?;
    let exists: bool = sqlx::query_scalar("SELECT to_regclass($1) IS NOT NULL")
        .bind(&table)
        .fetch_one(&mut **tx)
        .await?;
    if !exists {
        return Ok(());
    }
    let conflict = sqlx::query(AssertSqlSafe(format!(
        "SELECT 1 FROM {} WHERE begin_snapshot > $1 LIMIT 1",
        quote_ident(&table)
    )))
    .bind(base_snapshot)
    .fetch_optional(&mut **tx)
    .await?;
    if conflict.is_some() {
        return Err(crate::DuckLakeError::Conflict(format!(
            "Replace on table {table_id} conflicts with an inlined delete committed since \
             snapshot {base_snapshot}; aborting"
        )));
    }
    Ok(())
}

/// What the catalog holds about the data files `files`, for a commit's
/// per-file conflict check against the changes since `base_snapshot` (see
/// [`OtherFileChanges`]). `table_id` is the table whose inlined deletions
/// count, or `None` for a commit they do not conflict with. The caller has
/// written none of its own file changes. A SHARE lock on the inlined deletion
/// table orders inserts from other PostgreSQL clients with this check and the
/// surrounding metadata commit.
pub(crate) async fn other_file_changes(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: Option<i64>,
    base_snapshot: i64,
    files: &FileChanges,
) -> Result<OtherFileChanges> {
    let mut other = OtherFileChanges::default();
    if files.files.is_empty() {
        return Ok(other);
    }
    other.deleted_from =
        sqlx::query_scalar::<_, i64>(AssertSqlSafe(files.deleted_from_sql(base_snapshot)))
            .fetch_all(&mut **tx)
            .await?
            .into_iter()
            .collect();
    other.existing = sqlx::query_scalar::<_, i64>(AssertSqlSafe(files.existing_sql()))
        .fetch_all(&mut **tx)
        .await?
        .into_iter()
        .collect();
    other.live_delete_files =
        sqlx::query_as::<_, (i64, i64)>(AssertSqlSafe(files.live_delete_files_sql()))
            .fetch_all(&mut **tx)
            .await?
            .into_iter()
            .collect();
    other.base_next_file_id = sqlx::query_scalar::<_, Option<i64>>(AssertSqlSafe(
        FileChanges::base_next_file_id_sql(base_snapshot),
    ))
    .fetch_optional(&mut **tx)
    .await?
    .flatten();
    let Some(table_id) = table_id else {
        return Ok(other);
    };
    let table = crate::metadata_provider::inlined_delete_table_name(table_id)?;
    let exists: bool = sqlx::query_scalar("SELECT to_regclass($1) IS NOT NULL")
        .bind(&table)
        .fetch_one(&mut **tx)
        .await?;
    if exists {
        sqlx::query(AssertSqlSafe(format!(
            "LOCK TABLE \"{table}\" IN SHARE MODE"
        )))
        .execute(&mut **tx)
        .await?;
        other.inlined_deleted = sqlx::query_scalar::<_, i64>(AssertSqlSafe(
            files.inlined_deleted_sql(&format!("\"{table}\""), base_snapshot),
        ))
        .fetch_all(&mut **tx)
        .await?
        .into_iter()
        .collect();
    }
    Ok(other)
}

/// Retire the generation preceding `snapshot_id` for a Replace: end-snapshot
/// every still-live file and inlined row from an earlier snapshot. The
/// `begin_snapshot < snapshot_id` guard leaves the current write's own files
/// untouched (multi-file safety). The retired files leave
/// `ducklake_table_stats` and the column statistics as official's dropped files
/// do (see [`apply_dropped_file_stats`]); retired inlined rows leave both as
/// they are, and `next_row_id` stays monotonic so rowids are never reused.
async fn retire_prior_generation(
    table_id: i64,
    snapshot_id: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    let (files, rows, bytes) =
        dropped_file_totals(tx, table_id, "begin_snapshot < $2", snapshot_id).await?;
    if files > 0 {
        apply_dropped_file_stats(tx, table_id, rows, bytes).await?;
    }
    sqlx::query(
        "UPDATE ducklake_data_file SET end_snapshot = $1
         WHERE table_id = $2 AND end_snapshot IS NULL AND begin_snapshot < $1",
    )
    .bind(snapshot_id)
    .bind(table_id)
    .execute(&mut **tx)
    .await?;

    for (table_name, system) in inlined_tables(tx, table_id).await? {
        let sql = format!(
            "UPDATE {} SET {end} = $1 WHERE {end} IS NULL AND {begin} < $1",
            quote_ident(&table_name),
            end = system.end_snapshot,
            begin = system.begin_snapshot,
        );
        sqlx::query(AssertSqlSafe(sql))
            .bind(snapshot_id)
            .execute(&mut **tx)
            .await?;
    }
    Ok(())
}

/// Publish `snapshot_id` as the catalog head by mapping it to the catalog.
/// Idempotent (the write path calls it once, but a retried/multi-file commit
/// must not fail on the PK).
async fn advance_catalog_head(
    catalog_id: i64,
    snapshot_id: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    sqlx::query(
        "INSERT INTO ducklake_catalog_snapshot_map (catalog_id, snapshot_id)
         VALUES ($1, $2)
         ON CONFLICT (catalog_id, snapshot_id) DO NOTHING",
    )
    .bind(catalog_id)
    .bind(snapshot_id)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// SQL expression resolving a `df`-aliased file row's path relative to the
/// catalog `data_path` root (file → table → schema). Mirrors the multicatalog
/// expire path's `PG_RESOLVED_PATH`; duplicated here (that one is private to
/// `multicatalog`) so the compaction commit can schedule retired files.
const COMPACTION_RESOLVED_PATH: &str = "CASE
    WHEN NOT df.path_is_relative THEN df.path
    WHEN NOT t.path_is_relative THEN t.path || '/' || df.path
    ELSE s.path || '/' || t.path || '/' || df.path
END";

/// Companion to [`COMPACTION_RESOLVED_PATH`]: true only when the whole chain is relative.
const COMPACTION_REL_FLAG: &str =
    "(df.path_is_relative AND t.path_is_relative AND s.path_is_relative)";

/// Insert `(id, resolved_path, rel, owned)` rows (as produced by
/// [`COMPACTION_RESOLVED_PATH`] / [`COMPACTION_REL_FLAG`] plus
/// [`data_file_owned_sql`]) into `ducklake_files_scheduled_for_deletion`, scoped
/// to `catalog_id`. Mirrors the multicatalog expire path's `schedule_pg_files`,
/// including its ownership rule: a file row naming another catalog as its owner is
/// a reference, so the row is retired by the caller but the object is never
/// scheduled here. Ownership is the test, not how the path is spelled — see
/// `schedule_pg_files`.
async fn schedule_compaction_files(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    catalog_id: i64,
    rows: Vec<sqlx::postgres::PgRow>,
) -> Result<()> {
    for row in rows {
        let id: i64 = row.try_get(0)?;
        let path: String = row.try_get(1)?;
        let rel: bool = row.try_get(2)?;
        let owned: bool = row.try_get(3)?;
        if !owned {
            continue;
        }
        sqlx::query(
            "INSERT INTO ducklake_files_scheduled_for_deletion
                 (catalog_id, data_file_id, path, path_is_relative, schedule_start,
                  scheduled_by_owner)
             VALUES ($1, $2, $3, $4, NOW(), TRUE)",
        )
        .bind(catalog_id)
        .bind(id)
        .bind(&path)
        .bind(rel)
        .execute(&mut **tx)
        .await?;
    }
    Ok(())
}

/// Persist the harvested per-column stats for a just-registered data file
/// (per-file zone maps). See the SQLite writer's equivalent for the rationale.
///
/// Sent as one `UNNEST` insert, not a statement per column, since this runs on
/// every commit and the round trip dominates. Passing columns as arrays keeps
/// the bind count at nine, far from Postgres's 65535-parameter limit however
/// wide the table.
pub(crate) async fn insert_file_column_stats(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    data_file_id: i64,
    column_stats: &[ColumnStat],
) -> Result<()> {
    crate::metadata_writer::reject_duplicate_column_stats(column_stats)?;
    if column_stats.is_empty() {
        return Ok(());
    }

    let column_ids: Vec<i64> = column_stats.iter().map(|s| s.column_id).collect();
    let sizes: Vec<Option<i64>> = column_stats.iter().map(|s| s.column_size_bytes).collect();
    let value_counts: Vec<Option<i64>> = column_stats.iter().map(|s| s.value_count).collect();
    let null_counts: Vec<Option<i64>> = column_stats.iter().map(|s| s.null_count).collect();
    // PostgreSQL text holds no NUL byte: such a bound is stored as unknown.
    let stored = |bound: &Option<String>| bound.clone().filter(|text| !text.contains('\0'));
    let mins: Vec<Option<String>> = column_stats.iter().map(|s| stored(&s.min_value)).collect();
    let maxes: Vec<Option<String>> = column_stats.iter().map(|s| stored(&s.max_value)).collect();
    let nans: Vec<Option<bool>> = column_stats.iter().map(|s| s.contains_nan).collect();

    sqlx::query(
        "INSERT INTO ducklake_file_column_stats
             (data_file_id, table_id, column_id, column_size_bytes,
              value_count, null_count, min_value, max_value, contains_nan, extra_stats)
         SELECT $1, $2, u.column_id, u.column_size_bytes,
                u.value_count, u.null_count, u.min_value, u.max_value, u.contains_nan, NULL
         FROM UNNEST($3::bigint[], $4::bigint[], $5::bigint[], $6::bigint[],
                     $7::text[], $8::text[], $9::boolean[])
              AS u(column_id, column_size_bytes, value_count, null_count,
                   min_value, max_value, contains_nan)",
    )
    .bind(data_file_id)
    .bind(table_id)
    .bind(&column_ids)
    .bind(&sizes)
    .bind(&value_counts)
    .bind(&null_counts)
    .bind(&mins)
    .bind(&maxes)
    .bind(&nans)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Record `snapshot_id` as a DDL snapshot for `table_id`: bump the catalog's
/// `schema_version` and write the matching `ducklake_schema_versions` row.
///
/// Idempotent on the `(snapshot_id, table_id)` pair. A commit that already bumped
/// while creating the table or its columns (`finalize_table_snapshot`) leaves its
/// row alone, so a partition spec established on that same snapshot does not
/// double-count — but a spec set on an otherwise-unchanged table still bumps.
async fn record_schema_version_bump(
    catalog_id: i64,
    table_id: i64,
    snapshot_id: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    let already: Option<i64> = sqlx::query_scalar(
        "SELECT schema_version FROM ducklake_schema_versions
         WHERE begin_snapshot = $1 AND table_id = $2",
    )
    .bind(snapshot_id)
    .bind(table_id)
    .fetch_optional(&mut **tx)
    .await?;
    if already.is_some() {
        return Ok(());
    }
    let prev_max: i64 = sqlx::query_scalar(
        "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
         JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
         WHERE m.catalog_id = $1 AND s.snapshot_id <> $2",
    )
    .bind(catalog_id)
    .bind(snapshot_id)
    .fetch_one(&mut **tx)
    .await?;
    let new_schema_version = prev_max + 1;
    sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
        .bind(new_schema_version)
        .bind(snapshot_id)
        .execute(&mut **tx)
        .await?;
    sqlx::query(
        "INSERT INTO ducklake_schema_versions (begin_snapshot, schema_version, table_id)
         VALUES ($1, $2, $3)",
    )
    .bind(snapshot_id)
    .bind(new_schema_version)
    .bind(table_id)
    .execute(&mut **tx)
    .await?;
    create_eager_inlined_table(tx, Some(catalog_id), table_id, new_schema_version).await
}

/// Retire the table's live partition generation at `snapshot_id` and write a new
/// one from `columns` (key order), returning its fresh `partition_id`. Each key's
/// column NAME is resolved to the live `column_id` first, so the caller's columns
/// must already be committed in this transaction.
///
/// Shared by `set_partition_spec` (its own snapshot) and the batched promote
/// (which establishes the spec on the promote's snapshot, right after the columns
/// are inserted under the adopted ids and before the files are fenced).
async fn write_partition_generation(
    table_id: i64,
    snapshot_id: i64,
    columns: &[(String, PartitionTransform)],
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<i64> {
    // Resolve each partition-key column NAME to its live column_id.
    let mut column_ids: Vec<i64> = Vec::with_capacity(columns.len());
    for (name, _transform) in columns {
        let column_id: i64 = sqlx::query_scalar(
            "SELECT column_id FROM ducklake_column
             WHERE table_id = $1 AND column_name = $2 AND end_snapshot IS NULL
               AND parent_column IS NULL",
        )
        .bind(table_id)
        .bind(name)
        .fetch_optional(&mut **tx)
        .await?
        .ok_or_else(|| {
            crate::DuckLakeError::InvalidConfig(format!(
                "set_partition_spec: no live column '{name}' in table {table_id}"
            ))
        })?;
        column_ids.push(column_id);
    }

    // End the currently-live spec generation (if any), then insert the new one
    // (partition_id is IDENTITY → RETURNING) and its per-key columns.
    sqlx::query(
        "UPDATE ducklake_partition_info SET end_snapshot = $1
         WHERE table_id = $2 AND end_snapshot IS NULL",
    )
    .bind(snapshot_id)
    .bind(table_id)
    .execute(&mut **tx)
    .await?;
    let partition_id: i64 = sqlx::query(
        "INSERT INTO ducklake_partition_info (table_id, begin_snapshot, end_snapshot)
         VALUES ($1, $2, NULL) RETURNING partition_id",
    )
    .bind(table_id)
    .bind(snapshot_id)
    .fetch_one(&mut **tx)
    .await?
    .try_get(0)?;
    for (key_index, column_id) in column_ids.iter().enumerate() {
        sqlx::query(
            "INSERT INTO ducklake_partition_column
                 (partition_id, table_id, partition_key_index, column_id, transform)
             VALUES ($1, $2, $3, $4, $5)",
        )
        .bind(partition_id)
        .bind(table_id)
        .bind(key_index as i64)
        .bind(*column_id)
        .bind(columns[key_index].1.to_catalog_string())
        .execute(&mut **tx)
        .await?;
    }
    Ok(partition_id)
}

/// Retire the table's live sort generation at `snapshot_id` and write a new one
/// from `fields` (key order). Counterpart of [`write_partition_generation`],
/// shared by `set_sort_spec` and the batched promote.
async fn write_sort_generation(
    table_id: i64,
    snapshot_id: i64,
    fields: &[crate::sort::SortField],
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<()> {
    // Validate every sort key resolves to a live column (v1 supports bare column
    // keys only), so a bad SET fails here rather than silently producing unsorted
    // writes later. A key binds to its column ignoring case, as DuckDB's binder
    // binds it.
    let names: Vec<String> = sqlx::query_scalar(
        "SELECT column_name FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL AND parent_column IS NULL",
    )
    .bind(table_id)
    .fetch_all(&mut **tx)
    .await?;
    crate::sort::check_sort_key_columns(fields, &names)?;

    // End the currently-live spec generation (if any), then insert the new one
    // (sort_id is IDENTITY → RETURNING) and its per-key expressions.
    sqlx::query(
        "UPDATE ducklake_sort_info SET end_snapshot = $1
         WHERE table_id = $2 AND end_snapshot IS NULL",
    )
    .bind(snapshot_id)
    .bind(table_id)
    .execute(&mut **tx)
    .await?;
    let sort_id: i64 = sqlx::query(
        "INSERT INTO ducklake_sort_info (table_id, begin_snapshot, end_snapshot)
         VALUES ($1, $2, NULL) RETURNING sort_id",
    )
    .bind(table_id)
    .bind(snapshot_id)
    .fetch_one(&mut **tx)
    .await?
    .try_get(0)?;
    for field in fields {
        sqlx::query(
            "INSERT INTO ducklake_sort_expression
                 (sort_id, table_id, sort_key_index, expression, dialect,
                  sort_direction, null_order)
             VALUES ($1, $2, $3, $4, $5, $6, $7)",
        )
        .bind(sort_id)
        .bind(table_id)
        .bind(field.sort_key_index as i64)
        .bind(&field.expression)
        .bind(&field.dialect)
        .bind(field.direction.to_catalog_string())
        .bind(field.null_order.to_catalog_string())
        .execute(&mut **tx)
        .await?;
    }
    Ok(())
}

/// Persist a partitioned data file's partition metadata within the commit
/// transaction: set `ducklake_data_file.partition_id` and insert one
/// `ducklake_file_partition_value` row per partition key. A no-op for an
/// unpartitioned file.
async fn insert_partition_metadata(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    data_file_id: i64,
    file: &DataFileInfo,
) -> Result<()> {
    if let Some(partition_id) = file.partition_id {
        sqlx::query("UPDATE ducklake_data_file SET partition_id = $1 WHERE data_file_id = $2")
            .bind(partition_id)
            .bind(data_file_id)
            .execute(&mut **tx)
            .await?;
    }
    for (key_index, value) in &file.partition_values {
        sqlx::query(
            "INSERT INTO ducklake_file_partition_value
                 (data_file_id, table_id, partition_key_index, partition_value)
             VALUES ($1, $2, $3, $4)",
        )
        .bind(data_file_id)
        .bind(table_id)
        .bind(i64::from(*key_index))
        .bind(value.clone())
        .execute(&mut **tx)
        .await?;
    }
    Ok(())
}

/// The field ids and DuckLake types of the table's live columns and nested
/// fields, by which the table-wide statistics merge compares bounds.
async fn live_stat_fields(
    table_id: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<Vec<(i64, String)>> {
    Ok(sqlx::query_as(
        "SELECT column_id, column_type FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(table_id)
    .fetch_all(&mut **tx)
    .await?)
}

/// Merge the statistics of `files`, newly committed to the table, into its
/// `ducklake_table_column_stats` roll-up, as official DuckLake does when it
/// commits data files (see [`crate::stats_encode::merge_file_column_stats`]).
/// Called before the write advances `ducklake_table_stats`, which says whether
/// the table had statistics, and rows, before it. A file without statistics of
/// a live field leaves that field's bounds unknown.
pub(crate) async fn merge_file_table_column_stats(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    fields: &[(i64, String)],
    files: &[Vec<crate::stats_encode::FileColumnStat>],
) -> Result<()> {
    let live: Vec<i64> = fields.iter().map(|(id, _)| *id).collect();
    merge_new_file_column_stats(tx, table_id, fields, files, &live).await
}

/// [`merge_file_table_column_stats`] for files flushed from inlined rows. One
/// flushed from rows written before a column was added records no statistics
/// of it, and leaves its roll-up as it is, as official's flush does.
pub(crate) async fn merge_flushed_file_table_column_stats(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    fields: &[(i64, String)],
    files: &[Vec<crate::stats_encode::FileColumnStat>],
) -> Result<()> {
    merge_new_file_column_stats(tx, table_id, fields, files, &[]).await
}

async fn merge_new_file_column_stats(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    fields: &[(i64, String)],
    files: &[Vec<crate::stats_encode::FileColumnStat>],
    unknown_fields: &[i64],
) -> Result<()> {
    let stored = load_table_stats(tx, table_id).await?;
    let new = crate::stats_encode::new_file_column_stats(&stored, files, unknown_fields);
    let candidates = crate::stats_encode::null_only_candidates(&stored, &new);
    let null_only = null_only_columns(tx, table_id, candidates).await?;
    let merged = crate::stats_encode::merge_table_column_stats(stored, &null_only, &new, |id| {
        crate::metadata_writer::stat_kind_of(fields, id)
    });
    store_table_column_stats(tx, table_id, merged).await
}

/// The table's stored statistics, as a commit starts from them.
async fn load_table_stats(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
) -> Result<crate::stats_encode::StoredTableStats> {
    let initialized = table_stats_initialized(tx, table_id).await?;
    let record_count: Option<Option<i64>> =
        sqlx::query_scalar("SELECT record_count FROM ducklake_table_stats WHERE table_id = $1")
            .bind(table_id)
            .fetch_optional(&mut **tx)
            .await?;
    let mut columns = Vec::new();
    for row in sqlx::query(
        "SELECT column_id, contains_null, contains_nan, min_value, max_value, extra_stats
         FROM ducklake_table_column_stats WHERE table_id = $1",
    )
    .bind(table_id)
    .fetch_all(&mut **tx)
    .await?
    {
        columns.push(crate::stats_encode::GlobalColumnStat {
            column_id: row.try_get(0)?,
            contains_null: row.try_get(1)?,
            contains_nan: row.try_get(2)?,
            min_value: row.try_get(3)?,
            max_value: row.try_get(4)?,
            has_extra_stats: row.try_get::<Option<String>, _>(5)?.is_some(),
        });
    }
    Ok(crate::stats_encode::StoredTableStats {
        initialized,
        has_rows: record_count.is_some_and(|count| count.is_none_or(|count| count > 0)),
        columns,
    })
}

/// Rows of two integers, which every statistics check query returns.
async fn id_pairs(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    sql: String,
) -> Result<Vec<(i64, i64)>> {
    Ok(sqlx::query_as(AssertSqlSafe(sql))
        .fetch_all(&mut **tx)
        .await?)
}

/// The columns among `columns` no live row of the table may hold a value of,
/// as official's `RemoveColumnsWithValues` finds them: first by the live
/// files' statistics, then by the files without statistics of a column, then
/// by the live inlined rows.
async fn null_only_columns(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    mut columns: std::collections::BTreeSet<i64>,
) -> Result<std::collections::BTreeSet<i64>> {
    use crate::metadata_writer as shared;
    for sql in [shared::columns_with_recorded_values_sql, shared::columns_with_file_values_sql] {
        if columns.is_empty() {
            return Ok(columns);
        }
        for (column_id, _) in id_pairs(tx, sql(table_id, &columns)).await? {
            columns.remove(&column_id);
        }
    }
    if columns.is_empty() {
        return Ok(columns);
    }
    let ids = |rows: Vec<(i64, i64)>| rows.into_iter().map(|(id, _)| id).collect();
    let value_defaults: std::collections::BTreeSet<i64> =
        ids(id_pairs(tx, shared::column_defaults_sql(table_id, &columns, true)).await?);
    let top_level: std::collections::BTreeSet<i64> =
        ids(id_pairs(tx, shared::column_defaults_sql(table_id, &columns, false)).await?);
    let held: Vec<(String, String, i64, i64)> =
        sqlx::query_as(AssertSqlSafe(shared::inlined_table_columns_sql(table_id)))
            .fetch_all(&mut **tx)
            .await?;
    for (table_name, system) in inlined_tables(tx, table_id).await? {
        let checks =
            shared::inlined_value_checks(&table_name, &columns, &top_level, &value_defaults, &held);
        for check in checks {
            let sql = shared::inlined_value_count_sql(
                &quote_ident(&table_name),
                check.column_name.as_deref().map(quote_ident).as_deref(),
                system.begin_snapshot,
                system.end_snapshot,
            );
            if id_pairs(tx, sql)
                .await?
                .first()
                .is_some_and(|row| row.0 > 0)
            {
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
pub(crate) async fn apply_dropped_file_stats(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    dropped_rows: i64,
    dropped_bytes: i64,
) -> Result<()> {
    let stats: Option<(Option<i64>, Option<i64>)> = sqlx::query_as(
        "SELECT record_count, file_size_bytes FROM ducklake_table_stats WHERE table_id = $1",
    )
    .bind(table_id)
    .fetch_optional(&mut **tx)
    .await?;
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
    sqlx::query(
        "UPDATE ducklake_table_stats
         SET record_count = $1,
             file_size_bytes = COALESCE($2, (
                 SELECT COALESCE(SUM(file_size_bytes), 0) FROM ducklake_data_file
                 WHERE table_id = $3 AND end_snapshot IS NULL))
         WHERE table_id = $4",
    )
    .bind(after.record_count)
    .bind(after.file_size_bytes)
    .bind(table_id)
    .bind(table_id)
    .execute(&mut **tx)
    .await?;
    let stored = load_table_stats(tx, table_id).await?.columns;
    let columns =
        crate::stats_encode::column_stats_after_dropped_files(&stored, after.live_rows_remain);
    store_table_column_stats(tx, table_id, columns).await
}

/// Lower the table's statistics by `files`, which this commit drops, as
/// [`apply_dropped_file_stats`] does. Run before the commit registers its own
/// new data, as official applies the dropped files first: data that replaces
/// a table's last rows then sets the reset bounds.
pub(crate) async fn apply_dropped_data_file_stats(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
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
    let filter = format!("data_file_id IN ({ids}) AND begin_snapshot >= $2");
    let (_, rows, bytes) = dropped_file_totals(tx, table_id, &filter, 0).await?;
    apply_dropped_file_stats(tx, table_id, rows, bytes).await
}

/// The number, rows and bytes of the table's live data files `filter` (a
/// condition on `ducklake_data_file` with one parameter, `bound`) selects,
/// which a commit is about to drop.
pub(crate) async fn dropped_file_totals(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    filter: &str,
    bound: i64,
) -> Result<(i64, i64, i64)> {
    Ok(sqlx::query_as(AssertSqlSafe(format!(
        "SELECT COUNT(*), CAST(COALESCE(SUM(record_count), 0) AS BIGINT),
                CAST(COALESCE(SUM(file_size_bytes), 0) AS BIGINT)
         FROM ducklake_data_file
         WHERE table_id = $1 AND end_snapshot IS NULL AND {filter}"
    )))
    .bind(table_id)
    .bind(bound)
    .fetch_one(&mut **tx)
    .await?)
}

/// Replace the table's `ducklake_table_column_stats` rows with `globals`.
async fn store_table_column_stats(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    globals: Vec<crate::stats_encode::GlobalColumnStat>,
) -> Result<()> {
    // A kept row keeps its `extra_stats` (a `GEOMETRY` column's bounds), which
    // this crate does not compute.
    let extra: std::collections::HashMap<i64, String> = sqlx::query_as(
        "SELECT column_id, extra_stats FROM ducklake_table_column_stats
         WHERE table_id = $1 AND extra_stats IS NOT NULL",
    )
    .bind(table_id)
    .fetch_all(&mut **tx)
    .await?
    .into_iter()
    .collect();
    sqlx::query("DELETE FROM ducklake_table_column_stats WHERE table_id = $1")
        .bind(table_id)
        .execute(&mut **tx)
        .await?;
    if globals.is_empty() {
        return Ok(());
    }

    // One `UNNEST` insert rather than a statement per column, for the same
    // reason as the per-file stats above: this replace runs on every commit.
    let column_ids: Vec<i64> = globals.iter().map(|g| g.column_id).collect();
    let contains_null: Vec<Option<bool>> = globals.iter().map(|g| g.contains_null).collect();
    let contains_nan: Vec<Option<bool>> = globals.iter().map(|g| g.contains_nan).collect();
    let mins: Vec<Option<String>> = globals.iter().map(|g| g.min_value.clone()).collect();
    let maxes: Vec<Option<String>> = globals.iter().map(|g| g.max_value.clone()).collect();
    let extras: Vec<Option<String>> = globals
        .iter()
        .map(|g| {
            extra
                .get(&g.column_id)
                .filter(|_| g.has_extra_stats)
                .cloned()
        })
        .collect();

    sqlx::query(
        "INSERT INTO ducklake_table_column_stats
             (table_id, column_id, contains_null, contains_nan, min_value, max_value, extra_stats)
         SELECT $1, u.column_id, u.contains_null, u.contains_nan, u.min_value, u.max_value,
                u.extra_stats
         FROM UNNEST($2::bigint[], $3::boolean[], $4::boolean[], $5::text[], $6::text[],
                     $7::text[])
              AS u(column_id, contains_null, contains_nan, min_value, max_value, extra_stats)",
    )
    .bind(table_id)
    .bind(&column_ids)
    .bind(&contains_null)
    .bind(&contains_nan)
    .bind(&mins)
    .bind(&maxes)
    .bind(&extras)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Insert the `ducklake_table_column_stats` rows of fields `added` to a table
/// that has statistics and a known `record_count`, as official's
/// `WriteAddedFieldStats` does (see
/// [`crate::metadata_writer::added_field_stats`]).
pub(crate) async fn write_added_field_stats(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    columns: &[crate::metadata_writer::CatalogColumnDef],
    column_ids: &[i64],
    added: &std::collections::BTreeSet<i64>,
) -> Result<()> {
    if !table_stats_initialized(tx, table_id).await? {
        // The first insert writes the statistics of every column.
        return Ok(());
    }
    let record_count: Option<Option<i64>> =
        sqlx::query_scalar("SELECT record_count FROM ducklake_table_stats WHERE table_id = $1")
            .bind(table_id)
            .fetch_optional(&mut **tx)
            .await?;
    // Older rows of unknown count leave the fields without statistics.
    let Some(count) = record_count
        .flatten()
        .and_then(|count| u64::try_from(count).ok())
    else {
        return Ok(());
    };
    let mut rows = load_table_stats(tx, table_id).await?.columns;
    rows.retain(|row| !added.contains(&row.column_id));
    rows.extend(crate::metadata_writer::added_field_stats(
        columns, column_ids, added, count,
    ));
    store_table_column_stats(tx, table_id, rows).await
}

/// Rewrite the stored bounds of a `FLOAT` column being widened to `DOUBLE`,
/// in every file's statistics and the table's, as official's
/// `WriteFloatWidenedStats` does: each bound becomes the text of the double
/// its float value widens to. The bounds are cleared instead when the
/// column's initial default does not survive the widening, or the column had
/// another type before `FLOAT`, whose files read as `DOUBLE` without `FLOAT`
/// rounding. Called before the column's new version is written.
async fn widen_float_column_stats(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    column_id: i64,
    initial_default: Option<&str>,
) -> Result<()> {
    let types: Vec<String> = sqlx::query_scalar(
        "SELECT column_type FROM ducklake_column WHERE table_id = $1 AND column_id = $2",
    )
    .bind(table_id)
    .bind(column_id)
    .fetch_all(&mut **tx)
    .await?;
    let clear = !crate::stats_encode::default_survives_float_widening(initial_default)
        || types
            .iter()
            .any(|ty| !crate::types::types_equal_canonical(ty, "float32"));
    for (table, key) in [
        ("ducklake_file_column_stats", "data_file_id"),
        ("ducklake_table_column_stats", "column_id"),
    ] {
        let rows: Vec<(i64, Option<String>, Option<String>)> =
            sqlx::query_as(AssertSqlSafe(format!(
                "SELECT {key}, min_value, max_value FROM {table}
                 WHERE table_id = $1 AND column_id = $2"
            )))
            .bind(table_id)
            .bind(column_id)
            .fetch_all(&mut **tx)
            .await?;
        for (id, min_value, max_value) in rows {
            let widen = |bound: Option<String>| {
                bound
                    .filter(|_| !clear)
                    .and_then(|text| crate::stats_encode::widen_float_bound(&text))
            };
            sqlx::query(AssertSqlSafe(format!(
                "UPDATE {table} SET min_value = $1, max_value = $2
                 WHERE table_id = $3 AND column_id = $4 AND {key} = $5"
            )))
            .bind(widen(min_value))
            .bind(widen(max_value))
            .bind(table_id)
            .bind(column_id)
            .bind(id)
            .execute(&mut **tx)
            .await?;
        }
    }
    Ok(())
}

/// Whether the table's statistics were initialized before this write, as
/// official keys an inlined write's statistics on an existing
/// `ducklake_table_stats` row. This crate seeds that row with zeros when it
/// creates a table, so a seeded row counts once it has recorded a row
/// (`next_row_id > 0`) or the table has column statistics.
async fn table_stats_initialized(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
) -> Result<bool> {
    Ok(sqlx::query_scalar(
        "SELECT EXISTS (SELECT 1 FROM ducklake_table_stats WHERE table_id = $1 AND next_row_id > 0)
             OR EXISTS (SELECT 1 FROM ducklake_table_column_stats WHERE table_id = $1)",
    )
    .bind(table_id)
    .fetch_one(&mut **tx)
    .await?)
}

/// Merge the statistics of `batches`, written inline to the table, into its
/// `ducklake_table_column_stats`, as official DuckLake does on an inlined write
/// (see [`crate::stats_encode::merge_inlined_column_stats`]). A NULL in one of
/// `snapshot_id_columns` is stored as `snapshot_id`.
#[expect(
    clippy::too_many_arguments,
    reason = "the statistics merge needs the table, its fields, the rows and the stats state"
)]
pub(crate) async fn merge_inlined_table_column_stats(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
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
        ..load_table_stats(tx, table_id).await?
    };
    let new = [crate::stats_encode::new_inlined_column_stats(&inlined)];
    let candidates = crate::stats_encode::null_only_candidates(&stored, &new);
    let null_only = null_only_columns(tx, table_id, candidates).await?;
    let merged = crate::stats_encode::merge_table_column_stats(stored, &null_only, &new, |id| {
        crate::metadata_writer::stat_kind_of(&fields, id)
    });
    store_table_column_stats(tx, table_id, merged).await
}

/// The atomic commit point for a multicatalog Postgres write, shared by every
/// multicatalog commit path, with data files or without (`publish_snapshot`).
/// The caller already holds the catalog `FOR UPDATE` lock and an open tx.
///
/// All metadata (the snapshot row, get-or-create schema and table rows, the
/// column generation, the `schema_versions` row, the Replace retirement) is
/// written here, and nothing is visible until the caller's final
/// `advance_catalog_head` maps the snapshot. `snapshot_id` is a plain IDENTITY
/// insert, so per-catalog id order is commit order, which keeps
/// [`detect_replace_conflict`] and the dense schema_version exact. Ids reserved
/// at begin are inserted with `OVERRIDING SYSTEM VALUE`; reused column ids keep
/// parquet field ids stable.
///
/// Returns `(snapshot_id, schema_id, table_id)`. `table_id_hint` is the id
/// reserved at begin, used only on a table's first write. The schema id is
/// looked up, or freshly reserved, here, since nothing depends on the one
/// reserved at begin (the parquet path encodes the catalog id, not the schema).
#[allow(clippy::too_many_arguments)]
async fn finalize_snapshot(
    catalog_id: i64,
    schema_name: &str,
    table_name: &str,
    table_id_hint: i64,
    columns: &[ColumnDef],
    column_ids: &[i64],
    mode: WriteMode,
    base_snapshot: i64,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<(i64, i64, i64)> {
    crate::metadata_writer_postgres::utc_snapshot_time(tx).await?;
    let snapshot_id: i64 = sqlx::query(
        "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
         VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
    )
    .fetch_one(&mut **tx)
    .await?
    .try_get(0)?;
    let mut schema_version = 0;
    let mut schema_changed = false;
    let (schema_id, table_id) = finalize_table_snapshot(
        catalog_id,
        snapshot_id,
        &mut schema_version,
        &mut schema_changed,
        schema_name,
        table_name,
        table_id_hint,
        columns,
        column_ids,
        mode,
        base_snapshot,
        true,
        tx,
    )
    .await?;
    Ok((snapshot_id, schema_id, table_id))
}

#[allow(clippy::too_many_arguments)]
#[tracing::instrument(
    name = "ducklake.finalize_table_snapshot",
    level = "info",
    skip_all,
    fields(catalog_id, schema_name, table_name)
)]
async fn finalize_table_snapshot(
    catalog_id: i64,
    snapshot_id: i64,
    schema_version: &mut i64,
    schema_changed: &mut bool,
    schema_name: &str,
    table_name: &str,
    table_id_hint: i64,
    columns: &[ColumnDef],
    column_ids: &[i64],
    mode: WriteMode,
    base_snapshot: i64,
    inserts: bool,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<(i64, i64)> {
    // 1. Resolve the live schema id under the lock. Reuse it if present; else
    //    reserve a fresh id from the sequence (the row is inserted in step 4 once
    //    the snapshot id exists for begin_snapshot).
    let (schema_id, schema_was_created): (i64, bool) = {
        let existing = sqlx::query(
            "SELECT s.schema_id FROM ducklake_schema s
             JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
             WHERE m.catalog_id = $1 AND s.schema_name = $2 AND s.end_snapshot IS NULL",
        )
        .bind(catalog_id)
        .bind(schema_name)
        .fetch_optional(&mut **tx)
        .await?;
        if let Some(row) = existing {
            (row.try_get(0)?, false)
        } else {
            let id = reserve_ids("ducklake_schema", "schema_id", 1, tx).await?[0];
            (id, true)
        }
    };

    // 2. Conflict check for Replace, BEFORE inserting any of this writer's rows.
    //    Resolve the table id first; a brand-new table has no prior generation to
    //    conflict with, so skip the check (base == head, no rows exist yet).
    if mode == WriteMode::Replace && !schema_was_created {
        let existing_table_id: Option<i64> = sqlx::query(
            "SELECT table_id FROM ducklake_table
             WHERE schema_id = $1 AND table_name = $2 AND end_snapshot IS NULL",
        )
        .bind(schema_id)
        .bind(table_name)
        .fetch_optional(&mut **tx)
        .await?
        .map(|r| r.try_get(0))
        .transpose()?;
        if let Some(tid) = existing_table_id {
            detect_replace_conflict(tid, base_snapshot, ConflictScope::Table, tx).await?;
        }
    }

    // 3. Insert the schema row (with its reserved id) if it is new. The catalog id
    //    is encoded into the schema's *path* (not its name) so two catalogs holding
    //    their own `public` land in disjoint physical subtrees: the reader's
    //    resolution chain (`data_path + schema.path + table.path + file.path`) then
    //    puts files under `cat_{id}/{schema}/{table}/…`, matching the upload
    //    location.
    if schema_was_created {
        let scoped_schema_path = format!("cat_{catalog_id}/{schema_name}");
        sqlx::query(
            "INSERT INTO ducklake_schema
                 (schema_id, schema_name, path, path_is_relative, begin_snapshot)
             OVERRIDING SYSTEM VALUE
             VALUES ($1, $2, $3, TRUE, $4)",
        )
        .bind(schema_id)
        .bind(schema_name)
        .bind(&scoped_schema_path)
        .bind(snapshot_id)
        .execute(&mut **tx)
        .await?;
        sqlx::query(
            "INSERT INTO ducklake_catalog_schema_map (catalog_id, schema_id)
             VALUES ($1, $2)",
        )
        .bind(catalog_id)
        .bind(schema_id)
        .execute(&mut **tx)
        .await?;
    }

    // 4. Get or create the table under the lock.
    let (table_id, table_was_created): (i64, bool) = {
        let existing = sqlx::query(
            "SELECT table_id FROM ducklake_table
             WHERE schema_id = $1 AND table_name = $2 AND end_snapshot IS NULL",
        )
        .bind(schema_id)
        .bind(table_name)
        .fetch_optional(&mut **tx)
        .await?;
        if let Some(row) = existing {
            (row.try_get(0)?, false)
        } else {
            // The write began on a table a concurrent commit has since
            // dropped: its id is taken, and official refuses the insert.
            let dropped: bool = sqlx::query_scalar(
                "SELECT EXISTS(SELECT 1 FROM ducklake_table WHERE table_id = $1)",
            )
            .bind(table_id_hint)
            .fetch_one(&mut **tx)
            .await?;
            if dropped {
                check_table_conflicts(
                    tx,
                    table_id_hint,
                    base_snapshot,
                    TableChanges::append(),
                    &FileChanges::default(),
                )
                .await?;
                return Err(crate::DuckLakeError::Conflict(format!(
                    "Transaction conflict - attempting to insert into table with index \"{table_id_hint}\" \
                     - but another transaction has dropped it"
                )));
            }
            sqlx::query(
                "INSERT INTO ducklake_table
                     (table_id, schema_id, table_name, path, path_is_relative, begin_snapshot)
                 OVERRIDING SYSTEM VALUE
                 VALUES ($1, $2, $3, $4, TRUE, $5)",
            )
            .bind(table_id_hint)
            .bind(schema_id)
            .bind(table_name)
            .bind(table_name)
            .bind(snapshot_id)
            .execute(&mut **tx)
            .await?;
            (table_id_hint, true)
        }
    };

    // 5. Read the columns live at commit to classify DDL vs DML
    //    and drive the surgical column update below.
    let proposed = catalog_column_defs(columns)?;
    if proposed.len() != column_ids.len() {
        return Err(crate::DuckLakeError::InvalidConfig(format!(
            "column_ids has {} entries for {} catalog column nodes",
            column_ids.len(),
            proposed.len()
        )));
    }
    let existing_column_rows = sqlx::query(
        "SELECT column_name, column_type, nulls_allowed, column_order, column_id, parent_column
         FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL
         ORDER BY column_order",
    )
    .bind(table_id)
    .fetch_all(&mut **tx)
    .await?;
    let existing_catalog_columns = existing_column_rows
        .iter()
        .map(|row| {
            Ok::<_, sqlx::Error>(ExistingCatalogColumn {
                column_id: row.try_get(4)?,
                name: row.try_get(0)?,
                ducklake_type: row.try_get(1)?,
                parent_column: row.try_get(5)?,
            })
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let existing_nullability = existing_column_rows
        .iter()
        .map(|row| Ok::<_, sqlx::Error>(row.try_get::<Option<bool>, _>(2)?.unwrap_or(true)))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let committed_ids = assign_column_ids(&proposed, &existing_catalog_columns, column_ids)?;
    if committed_ids != column_ids {
        return Err(crate::DuckLakeError::Conflict(
            "table columns were created concurrently with different field ids; retry the write"
                .to_string(),
        ));
    }
    // column_id -> (column_order, nullable, type) for the surgical update. The
    // column_id is used to detect field-id drift: if the caller's staged parquet
    // baked a column_id (at begin) that no longer matches the committed column
    // (e.g. an Append whose table was created by a concurrent writer with
    // different ids), the file's field-ids would resolve to NULL — so we abort.
    let mut current_by_id: std::collections::HashMap<i64, (i64, bool, String)> =
        std::collections::HashMap::new();
    for row in &existing_column_rows {
        let nullable: bool = row.try_get::<Option<bool>, _>(2)?.unwrap_or(true);
        let order: i64 = row.try_get(3)?;
        let id: i64 = row.try_get(4)?;
        let ducklake_type: String = row.try_get(1)?;
        current_by_id.insert(id, (order, nullable, ducklake_type));
    }

    let is_ddl = table_was_created
        || catalog_columns_differ(
            &existing_catalog_columns,
            &existing_nullability,
            &proposed,
            column_ids,
        );
    if is_ddl {
        reject_new_reserved_columns(
            tx,
            Some(catalog_id),
            table_id,
            &existing_catalog_columns,
            &proposed,
        )
        .await?;
    }

    // No `< S` window: ids are commit-ordered, so MAX over mapped predecessors is
    // the immediately-preceding version. DDL bumps; DML carries forward (with a v1
    // floor for the very first write to the catalog).
    let prev_max: i64 = sqlx::query(
        "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
         JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
         WHERE m.catalog_id = $1",
    )
    .bind(catalog_id)
    .fetch_one(&mut **tx)
    .await?
    .try_get(0)?;
    if *schema_version == 0 {
        *schema_version = prev_max.max(1);
    }
    if is_ddl && !*schema_changed {
        *schema_version = prev_max + 1;
        *schema_changed = true;
    }
    sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
        .bind(*schema_version)
        .bind(snapshot_id)
        .execute(&mut **tx)
        .await?;

    // 6. Write the column generation surgically (mode-independent, matching the
    //    SQLite writer) so each kept column keeps a STABLE column_id (== parquet
    //    field_id). End only removed columns, insert only genuinely-new ones (with
    //    their reserved ids), and leave a data write's live columns untouched.
    //    Stable ids are required even for Replace: a concurrent in-flight Append
    //    baked the kept columns' ids into its parquet, so re-minting them would make
    //    that Append's rows read back as all-NULL. The prior generation's retired
    //    files keep their old ids for time travel. (The Replace conflict check does
    //    not depend on a column re-mint — see the data-file/column scan above.)
    {
        use std::collections::HashSet;
        // Official refuses to drop a column its sort order references.
        let dropped = crate::metadata_writer::dropped_top_level_columns(
            &existing_catalog_columns,
            column_ids,
        );
        if !dropped.is_empty() {
            let keys: Vec<(String, String)> = sqlx::query_as(crate::sort::LIVE_SORT_KEYS_SQL_PG)
                .bind(table_id)
                .fetch_all(&mut **tx)
                .await?;
            crate::sort::refuse_dropping_sort_columns(&keys, &dropped)?;
        }
        let proposed_ids = column_ids.iter().copied().collect::<HashSet<_>>();
        for column_id in current_by_id.keys() {
            if !proposed_ids.contains(column_id) {
                sqlx::query(
                    "UPDATE ducklake_column SET end_snapshot = $1
                     WHERE table_id = $2 AND column_id = $3 AND end_snapshot IS NULL",
                )
                .bind(snapshot_id)
                .bind(table_id)
                .bind(column_id)
                .execute(&mut **tx)
                .await?;
            }
        }
        let existing_orders = existing_column_rows
            .iter()
            .map(|row| row.try_get::<i64, _>(3))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let orders = crate::metadata_writer::proposed_column_orders(
            &existing_catalog_columns,
            &existing_orders,
            &proposed,
            column_ids,
        );
        for ((column, column_id), order) in proposed.iter().zip(column_ids).zip(orders) {
            let parent_id = column.parent_index.map(|index| column_ids[index]);
            match current_by_id.get(column_id) {
                // A data write leaves a live column's row as it is, as
                // official's does. A schema change that retypes it, changes
                // its top-level nullability or moves it records a new row
                // version, keeping the old one for time travel.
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
                    sqlx::query(
                        "UPDATE ducklake_column SET end_snapshot = $1
                         WHERE table_id = $2 AND column_id = $3 AND end_snapshot IS NULL",
                    )
                    .bind(snapshot_id)
                    .bind(table_id)
                    .bind(column_id)
                    .execute(&mut **tx)
                    .await?;
                    sqlx::query(
                        "INSERT INTO ducklake_column
                             (column_id, table_id, column_name, column_type, column_order,
                              nulls_allowed, parent_column, begin_snapshot, initial_default,
                              default_value, default_value_type, default_value_dialect)
                         OVERRIDING SYSTEM VALUE
                         SELECT column_id, table_id, column_name, $1, $2, $3, parent_column, $4,
                                initial_default, default_value, default_value_type,
                                default_value_dialect
                         FROM ducklake_column
                         WHERE table_id = $5 AND column_id = $6 AND end_snapshot = $4
                         LIMIT 1",
                    )
                    .bind(column_type)
                    .bind(order)
                    .bind(nullable)
                    .bind(snapshot_id)
                    .bind(table_id)
                    .bind(column_id)
                    .execute(&mut **tx)
                    .await?;
                },
                None => {
                    sqlx::query(
                        "INSERT INTO ducklake_column
                               (column_id, table_id, column_name, column_type, column_order,
                                nulls_allowed, parent_column, begin_snapshot, initial_default,
                                default_value, default_value_type, default_value_dialect)
                          OVERRIDING SYSTEM VALUE
                          VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)",
                    )
                    .bind(column_id)
                    .bind(table_id)
                    .bind(&column.name)
                    .bind(&column.ducklake_type)
                    .bind(order)
                    .bind(column.is_nullable)
                    .bind(parent_id)
                    .bind(snapshot_id)
                    .bind(&column.initial_default)
                    .bind(&column.default_value)
                    .bind(&column.default_value_type)
                    .bind(&column.default_value_dialect)
                    .execute(&mut **tx)
                    .await?;
                },
            }
        }
    }

    // 7. Write one schema-version row per DDL
    if is_ddl {
        sqlx::query(
            "INSERT INTO ducklake_schema_versions (begin_snapshot, schema_version, table_id)
             VALUES ($1, $2, $3)",
        )
        .bind(snapshot_id)
        .bind(*schema_version)
        .bind(table_id)
        .execute(&mut **tx)
        .await?;
        create_eager_inlined_table(tx, Some(catalog_id), table_id, *schema_version).await?;
    }

    let added_fields: std::collections::BTreeSet<i64> = column_ids
        .iter()
        .copied()
        .filter(|id| !current_by_id.contains_key(id))
        .collect();
    if !current_by_id.is_empty() && !added_fields.is_empty() {
        write_added_field_stats(tx, table_id, &proposed, column_ids, &added_fields).await?;
    }

    // 8. Retire the prior generation for Replace. The `begin_snapshot < S` guard
    //    spares this write's own files.
    //    A table gets its stats row with its first rows, as official's
    //    `CREATE TABLE` writes none.
    if mode == WriteMode::Replace {
        retire_prior_generation(table_id, snapshot_id, tx).await?;
    } else if inserts && !table_was_created {
        // An insert refuses a drop, alter or delete of the table since its
        // base snapshot, as official's does; a stage that only deletes is
        // checked by its own rules.
        check_table_conflicts(
            tx,
            table_id,
            base_snapshot,
            TableChanges::append(),
            &FileChanges::default(),
        )
        .await?;
    }

    let mut ddl_changes = Vec::new();
    if schema_was_created {
        let schema_entry = format!(
            "created_schema:{}",
            crate::metadata_writer::quote_snapshot_name(schema_name)
        );
        let recorded: Option<String> = sqlx::query_scalar(
            "SELECT changes_made FROM ducklake_snapshot_changes WHERE snapshot_id = $1",
        )
        .bind(snapshot_id)
        .fetch_optional(&mut **tx)
        .await?
        .flatten();
        if !snapshot_has_change(recorded.as_deref().unwrap_or_default(), &schema_entry) {
            ddl_changes.push(schema_entry);
        }
    }
    if table_was_created {
        ddl_changes.push(format!(
            "created_table:{}",
            crate::metadata_writer::quote_snapshot_table(schema_name, table_name),
        ));
    } else if is_ddl {
        ddl_changes.push(format!("altered_table:{table_id}"));
    }
    if !ddl_changes.is_empty() {
        record_snapshot_changes(
            tx,
            snapshot_id,
            &ddl_changes.join(","),
            &SnapshotCommitMetadata::default(),
        )
        .await?;
    }

    Ok((schema_id, table_id))
}

// The flags report retired Parquet files and inlined rows, respectively
pub(crate) async fn replaced_storage(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    snapshot_id: i64,
) -> Result<(bool, bool)> {
    let replaced: bool = sqlx::query_scalar(
        "SELECT EXISTS(
            SELECT 1 FROM ducklake_data_file
            WHERE table_id = $1 AND end_snapshot = $2
         )",
    )
    .bind(table_id)
    .bind(snapshot_id)
    .fetch_one(&mut **tx)
    .await?;
    for (table_name, system) in inlined_tables(tx, table_id).await? {
        let sql = format!(
            "SELECT EXISTS(SELECT 1 FROM {} WHERE {} = $1)",
            quote_ident(&table_name),
            system.end_snapshot,
        );
        if sqlx::query_scalar(AssertSqlSafe(sql))
            .bind(snapshot_id)
            .fetch_one(&mut **tx)
            .await?
        {
            return Ok((replaced, true));
        }
    }
    Ok((replaced, false))
}

async fn record_snapshot_changes(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    snapshot_id: i64,
    changes_made: &str,
    commit_metadata: &SnapshotCommitMetadata,
) -> Result<()> {
    sqlx::query(
        "INSERT INTO ducklake_snapshot_changes
             (snapshot_id, changes_made, author, commit_message, commit_extra_info)
         VALUES ($1, $2, $3, $4, $5)
         ON CONFLICT (snapshot_id) DO UPDATE SET
             changes_made = CASE
                 WHEN ducklake_snapshot_changes.changes_made IS NULL THEN EXCLUDED.changes_made
                 WHEN EXCLUDED.changes_made IS NULL THEN ducklake_snapshot_changes.changes_made
                 ELSE ducklake_snapshot_changes.changes_made || ',' || EXCLUDED.changes_made
             END,
             author = EXCLUDED.author,
             commit_message = EXCLUDED.commit_message,
             commit_extra_info = EXCLUDED.commit_extra_info",
    )
    .bind(snapshot_id)
    .bind((!changes_made.is_empty()).then_some(changes_made))
    .bind(commit_metadata.author())
    .bind(commit_metadata.message())
    .bind(commit_metadata.extra_info())
    .execute(&mut **tx)
    .await?;
    Ok(())
}

pub(crate) async fn validate_staged_table(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    write: &StagedTableWrite,
) -> Result<()> {
    let ended: Option<Option<i64>> =
        sqlx::query_scalar("SELECT end_snapshot FROM ducklake_table WHERE table_id = $1")
            .bind(write.table_id)
            .fetch_optional(&mut **tx)
            .await?;
    if matches!(ended, Some(Some(_))) {
        return Err(crate::DuckLakeError::Conflict(
            "staged table was dropped".to_string(),
        ));
    }
    let current = sqlx::query(
        "SELECT column_id, column_name, column_type, nulls_allowed, parent_column
         FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL
         ORDER BY column_order",
    )
    .bind(write.table_id)
    .fetch_all(&mut **tx)
    .await?;
    let proposed = catalog_column_defs(&write.columns)?;
    if current.is_empty() && proposed.len() == write.column_ids.len() {
        return Ok(());
    }
    let mut existing = Vec::with_capacity(current.len());
    let mut nullability = Vec::with_capacity(current.len());
    for row in &current {
        existing.push(ExistingCatalogColumn {
            column_id: row.try_get("column_id")?,
            name: row.try_get("column_name")?,
            ducklake_type: row.try_get("column_type")?,
            parent_column: row.try_get("parent_column")?,
        });
        nullability.push(
            row.try_get::<Option<bool>, _>("nulls_allowed")?
                .unwrap_or(true),
        );
    }
    let matches = crate::metadata_writer::staged_columns_match(
        &existing,
        &nullability,
        &proposed,
        &write.column_ids,
    );
    if !matches {
        return Err(crate::DuckLakeError::Conflict(
            "table schema changed after staging".to_string(),
        ));
    }
    Ok(())
}

/// Resolve a `df`-aliased file row's path relative to the catalog `data_path`
/// (file -> table -> schema), whichever of the directory paths carry a trailing
/// slash.
const FLUSH_RESOLVED_PATH: &str = "CASE
    WHEN NOT df.path_is_relative THEN df.path
    WHEN NOT t.path_is_relative THEN rtrim(t.path, '/') || '/' || ltrim(df.path, '/')
    ELSE rtrim(s.path, '/') || '/' || rtrim(t.path, '/') || '/' || ltrim(df.path, '/')
END";

/// Register each of `entries`, a delete file that records its positions'
/// snapshots, against its data file. One that replaces the file's live delete
/// file carries every position of it, so the replaced row is removed and its
/// object scheduled for deletion — under `catalog_id` on the multicatalog
/// layout — as official's `DeleteOverwrittenDeleteFiles` does. Fails with
/// `conflict()` when a data file's `end_snapshot` is not the entry's, or the
/// delete file it replaces (a live file's live one, a retired file's latest
/// one) is not the entry's.
async fn replace_delete_files_at_snapshot(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    catalog_id: Option<i64>,
    table_id: i64,
    entries: &[InlinedFlushFileDelete],
    conflict: impl Fn() -> crate::DuckLakeError,
) -> Result<()> {
    for entry in entries {
        let target_end: Option<Option<i64>> = sqlx::query_scalar(
            "SELECT end_snapshot FROM ducklake_data_file WHERE data_file_id = $1",
        )
        .bind(entry.data_file_id)
        .fetch_optional(&mut **tx)
        .await?;
        // A live file's live delete file, or a retired file's latest one.
        let current: Option<i64> = sqlx::query_scalar(
            "SELECT delete_file_id FROM ducklake_delete_file
             WHERE data_file_id = $1 AND (end_snapshot IS NULL OR $2)
             ORDER BY begin_snapshot DESC LIMIT 1",
        )
        .bind(entry.data_file_id)
        .bind(entry.data_file_end.is_some())
        .fetch_optional(&mut **tx)
        .await?;
        if target_end != Some(entry.data_file_end) || current != entry.expected_prev_delete_file {
            return Err(conflict());
        }
        if let Some(previous) = entry.expected_prev_delete_file {
            match catalog_id {
                Some(catalog_id) => {
                    let legacy = legacy_owner_columns(tx).await?;
                    let owned = delete_file_owned_sql(legacy);
                    let dead = sqlx::query(AssertSqlSafe(format!(
                        "SELECT df.delete_file_id, {FLUSH_RESOLVED_PATH} AS resolved_path,
                                {COMPACTION_REL_FLAG} AS rel, {owned} AS owned
                         FROM ducklake_delete_file df
                         JOIN ducklake_table t ON t.table_id = df.table_id
                         JOIN ducklake_schema s ON s.schema_id = t.schema_id
                         WHERE df.delete_file_id = $1"
                    )))
                    .bind(previous)
                    .fetch_all(&mut **tx)
                    .await?;
                    schedule_compaction_files(tx, catalog_id, dead).await?;
                    sqlx::query(
                        "DELETE FROM ducklake_catalog_delete_file_reference
                         WHERE delete_file_id = $1",
                    )
                    .bind(previous)
                    .execute(&mut **tx)
                    .await?;
                },
                None => {
                    sqlx::query(AssertSqlSafe(format!(
                        "INSERT INTO ducklake_files_scheduled_for_deletion
                             (data_file_id, path, path_is_relative, schedule_start)
                         SELECT df.delete_file_id, {FLUSH_RESOLVED_PATH},
                                {COMPACTION_REL_FLAG}, NOW()
                         FROM ducklake_delete_file df
                         JOIN ducklake_table t ON t.table_id = df.table_id
                         JOIN ducklake_schema s ON s.schema_id = t.schema_id
                         WHERE df.delete_file_id = $1"
                    )))
                    .bind(previous)
                    .execute(&mut **tx)
                    .await?;
                },
            }
            sqlx::query("DELETE FROM ducklake_delete_file WHERE delete_file_id = $1")
                .bind(previous)
                .execute(&mut **tx)
                .await?;
        }
        insert_flush_delete_file(tx, table_id, entry.data_file_id, &entry.delete).await?;
    }
    Ok(())
}

/// Apply an inlined-data flush at `snapshot_id` (see
/// [`MetadataWriter::commit_inlined_flush`]) inside the caller's transaction,
/// for both PostgreSQL layouts. `catalog_id` is the multicatalog catalog whose
/// files a replaced delete file is scheduled under; `None` on the
/// single-catalog layout. The caller allocates the snapshot, records the
/// ledger, and commits.
pub(crate) async fn apply_inlined_flush_at_snapshot(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    snapshot_id: i64,
    base_snapshot: i64,
    tables: &[InlinedFlushTable],
    catalog_id: Option<i64>,
) -> Result<()> {
    let changes: Vec<Option<String>> = sqlx::query_scalar(
        "SELECT changes_made FROM ducklake_snapshot_changes
         WHERE snapshot_id > $1 AND snapshot_id < $2",
    )
    .bind(base_snapshot)
    .bind(snapshot_id)
    .fetch_all(&mut **tx)
    .await?;
    let files = FileChanges::of_flush(tables);
    let other = other_file_changes(tx, None, base_snapshot, &files).await?;
    if let Some(conflict) =
        crate::metadata_writer::inlined_flush_table_conflict(tables, &changes, &other)
    {
        return Err(conflict);
    }
    for table in tables {
        let live: Option<i64> = sqlx::query_scalar(
            "SELECT table_id FROM ducklake_table WHERE table_id = $1 AND end_snapshot IS NULL",
        )
        .bind(table.table_id)
        .fetch_optional(&mut **tx)
        .await?;
        if live.is_none() {
            return Err(inlined_flush_conflict(table.table_id, base_snapshot));
        }
        sqlx::query(
            "INSERT INTO ducklake_table_stats
                 (table_id, record_count, next_row_id, file_size_bytes)
             VALUES ($1, 0, 0, 0) ON CONFLICT DO NOTHING",
        )
        .bind(table.table_id)
        .execute(&mut **tx)
        .await?;
        let mut added_bytes = 0;
        for out in &table.files {
            let data_file_id: i64 = sqlx::query_scalar(
                "INSERT INTO ducklake_data_file
                     (table_id, path, path_is_relative, file_size_bytes, footer_size,
                      record_count, row_id_start, begin_snapshot, partial_max)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                 RETURNING data_file_id",
            )
            .bind(table.table_id)
            .bind(&out.file.path)
            .bind(out.file.path_is_relative)
            .bind(out.file.file_size_bytes)
            .bind(out.file.footer_size)
            .bind(out.file.record_count)
            .bind(carried_row_id_start(&out.file))
            .bind(out.begin_snapshot)
            .bind(out.partial_max)
            .fetch_one(&mut **tx)
            .await?;
            insert_file_column_stats(tx, table.table_id, data_file_id, &out.file.column_stats)
                .await?;
            insert_partition_metadata(tx, table.table_id, data_file_id, &out.file).await?;
            if let Some(delete) = &out.delete {
                insert_flush_delete_file(tx, table.table_id, data_file_id, delete).await?;
            }
            added_bytes += out.file.file_size_bytes;
        }
        replace_delete_files_at_snapshot(
            tx,
            catalog_id,
            table.table_id,
            &table.file_deletes,
            || inlined_flush_conflict(table.table_id, base_snapshot),
        )
        .await?;
        if !table.file_deletes.is_empty() {
            let inlined_delete =
                crate::metadata_provider::inlined_delete_table_name(table.table_id)?;
            let ids = table
                .file_deletes
                .iter()
                .map(|entry| entry.data_file_id)
                .collect::<Vec<_>>();
            sqlx::query(AssertSqlSafe(format!(
                "DELETE FROM {} WHERE file_id = ANY($1) AND begin_snapshot <= $2",
                quote_ident(&inlined_delete)
            )))
            .bind(&ids)
            .bind(base_snapshot)
            .execute(&mut **tx)
            .await?;
        }
        for name in &table.inlined_tables {
            let system = inlined_table_layout(&mut **tx, name).await?.system;
            sqlx::query(AssertSqlSafe(format!(
                "DELETE FROM {} WHERE {} <= $1",
                quote_ident(name),
                system.begin_snapshot,
            )))
            .bind(base_snapshot)
            .execute(&mut **tx)
            .await?;
        }
        if !table.files.is_empty() {
            sqlx::query(
                "UPDATE ducklake_table_stats SET file_size_bytes = file_size_bytes + $1
                 WHERE table_id = $2",
            )
            .bind(added_bytes)
            .bind(table.table_id)
            .execute(&mut **tx)
            .await?;
            let fields = live_stat_fields(table.table_id, tx).await?;
            merge_flushed_file_table_column_stats(
                tx,
                table.table_id,
                &fields,
                &crate::metadata_writer::file_column_stats(
                    table.files.iter().map(|flushed| &flushed.file),
                ),
            )
            .await?;
        }
    }
    Ok(())
}

/// Register a delete file an inlined flush wrote for `data_file_id`.
async fn insert_flush_delete_file(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    data_file_id: i64,
    delete: &InlinedFlushDeleteFile,
) -> Result<()> {
    sqlx::query(
        "INSERT INTO ducklake_delete_file
             (data_file_id, table_id, path, path_is_relative, file_size_bytes,
              footer_size, delete_count, begin_snapshot, partial_max, end_snapshot)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
    )
    .bind(data_file_id)
    .bind(table_id)
    .bind(&delete.delete.path)
    .bind(delete.delete.path_is_relative)
    .bind(delete.delete.file_size_bytes)
    .bind(delete.delete.footer_size)
    .bind(delete.delete.delete_count)
    .bind(delete.begin_snapshot)
    .bind(delete.partial_max)
    .bind(delete.end_snapshot)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

pub(crate) async fn commit_files_at_snapshot(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    snapshot_id: i64,
    write: &StagedTableWrite,
    files: &[DataFileInfo],
) -> Result<()> {
    if files.is_empty() {
        return Err(crate::DuckLakeError::InvalidConfig(
            "multi-table file stage must contain at least one file".to_string(),
        ));
    }
    let live_partition_id: Option<i64> = sqlx::query_scalar(
        "SELECT partition_id FROM ducklake_partition_info
         WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(write.table_id)
    .fetch_optional(&mut **tx)
    .await?;
    for file in files {
        crate::metadata_writer::enforce_partition_fence(write.table_id, live_partition_id, file)?;
    }
    sqlx::query(
        "INSERT INTO ducklake_table_stats
             (table_id, record_count, next_row_id, file_size_bytes)
         VALUES ($1, 0, 0, 0) ON CONFLICT DO NOTHING",
    )
    .bind(write.table_id)
    .execute(&mut **tx)
    .await?;
    let mut next_row_id: i64 =
        sqlx::query_scalar("SELECT next_row_id FROM ducklake_table_stats WHERE table_id = $1")
            .bind(write.table_id)
            .fetch_one(&mut **tx)
            .await?;
    let mut total_records = 0;
    let mut total_bytes = 0;
    for file in files {
        let data_file_id: i64 = sqlx::query_scalar(
            "INSERT INTO ducklake_data_file
                 (table_id, path, path_is_relative, file_size_bytes, footer_size,
                  record_count, row_id_start, begin_snapshot)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
             RETURNING data_file_id",
        )
        .bind(write.table_id)
        .bind(&file.path)
        .bind(file.path_is_relative)
        .bind(file.file_size_bytes)
        .bind(file.footer_size)
        .bind(file.record_count)
        .bind(next_row_id)
        .bind(snapshot_id)
        .fetch_one(&mut **tx)
        .await?;
        insert_file_column_stats(tx, write.table_id, data_file_id, &file.column_stats).await?;
        insert_partition_metadata(tx, write.table_id, data_file_id, file).await?;
        next_row_id += file.record_count;
        total_records += file.record_count;
        total_bytes += file.file_size_bytes;
    }
    merge_file_table_column_stats(
        tx,
        write.table_id,
        &crate::metadata_writer::catalog_fields(&write.columns, &write.column_ids)?,
        &crate::metadata_writer::file_column_stats(files),
    )
    .await?;
    sqlx::query(
        "UPDATE ducklake_table_stats
         SET next_row_id = next_row_id + $1, record_count = record_count + $2,
             file_size_bytes = file_size_bytes + $3
         WHERE table_id = $4",
    )
    .bind(total_records)
    .bind(total_records)
    .bind(total_bytes)
    .bind(write.table_id)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// The live column rows of `table_id`, each with its parent column id.
async fn live_table_columns(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
) -> Result<Vec<(crate::metadata_provider::DuckLakeTableColumn, Option<i64>)>> {
    let rows = sqlx::query(
        "SELECT column_id, column_name, column_type, nulls_allowed, parent_column
         FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL
         ORDER BY column_order",
    )
    .bind(table_id)
    .fetch_all(&mut **tx)
    .await?;
    let rows = rows
        .into_iter()
        .map(|row| {
            let nullable: Option<bool> = row.try_get(3)?;
            Ok((
                crate::metadata_provider::DuckLakeTableColumn::new(
                    row.try_get(0)?,
                    row.try_get(1)?,
                    row.try_get(2)?,
                    nullable.unwrap_or(true),
                ),
                row.try_get::<Option<i64>, _>(4)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(rows)
}

/// Create the inlined data table `ducklake_inlined_data_{table_id}_{schema_version}`
/// holding `fields` after the system columns, as official's DDL does, and
/// register it. Returns its name.
async fn create_inlined_data_table(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    schema_version: i64,
    fields: &[(String, DataType, String)],
) -> Result<String> {
    let physical_name = format!("ducklake_inlined_data_{table_id}_{schema_version}");
    let system = catalog_inlined_system_columns(&mut **tx).await?;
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
        ddl.push_str(&inlined_postgres_type(data_type, ducklake_type));
    }
    ddl.push(')');
    sqlx::query(AssertSqlSafe(ddl)).execute(&mut **tx).await?;
    ensure_postgres_physical_indexes(tx, table_id, &physical_name).await?;
    sqlx::query(
        "INSERT INTO ducklake_inlined_data_tables (table_id, table_name, schema_version)
         SELECT $1, $2, $3
         WHERE NOT EXISTS (
             SELECT 1 FROM ducklake_inlined_data_tables
             WHERE table_id = $1 AND schema_version = $3
         )",
    )
    .bind(table_id)
    .bind(&physical_name)
    .bind(schema_version)
    .execute(&mut **tx)
    .await?;
    Ok(physical_name)
}

/// The `data_inlining_row_limit` in effect for the live table `table_id`;
/// `0` when it is not live. On the multi-catalog layout a setting of
/// `catalog_id` stands in for the catalog-wide one.
async fn table_inlining_limit(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    catalog_id: Option<i64>,
    table_id: i64,
) -> Result<usize> {
    let Some(schema_id): Option<i64> = sqlx::query_scalar(
        "SELECT schema_id FROM ducklake_table WHERE table_id = $1 AND end_snapshot IS NULL",
    )
    .bind(table_id)
    .fetch_optional(&mut **tx)
    .await?
    else {
        return Ok(0);
    };
    let rows: Vec<(Option<String>, Option<i64>, String)> = sqlx::query_as(
        "SELECT scope, scope_id, value FROM ducklake_metadata
         WHERE key = 'data_inlining_row_limit'
           AND (scope IS DISTINCT FROM 'catalog' OR scope_id = $1)
         ORDER BY CASE WHEN scope = 'catalog' THEN 0 ELSE 1 END",
    )
    .bind(catalog_id)
    .fetch_all(&mut **tx)
    .await?;
    let settings = rows
        .into_iter()
        .map(|(scope, scope_id, value)| match scope.as_deref() {
            Some("catalog") => (None, None, value),
            _ => (scope, scope_id, value),
        })
        .collect::<Vec<_>>();
    crate::metadata_writer::effective_inlining_limit(&settings, schema_id, table_id)
}

/// Refuse a `set_columns` that gives `table_id` a top-level column whose name
/// the catalog's DuckLake format reserves and the table does not have, by the
/// rule of [`reject_new_reserved_columns`]. It reads the live columns, so it
/// runs before they are ended.
pub(crate) async fn reject_reserved_set_columns(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    catalog_id: Option<i64>,
    table_id: i64,
    proposed: &[crate::metadata_writer::CatalogColumnDef],
) -> Result<()> {
    let system = catalog_inlined_system_columns(&mut **tx).await?;
    let live: Vec<String> = sqlx::query_scalar(
        "SELECT column_name FROM ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL AND parent_column IS NULL",
    )
    .bind(table_id)
    .fetch_all(&mut **tx)
    .await?;
    let Some(column) = crate::metadata_writer::new_reserved_name(&live, proposed, system) else {
        return Ok(());
    };
    if !system.reserves_prefix() && table_inlining_limit(tx, catalog_id, table_id).await? == 0 {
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
pub(crate) async fn reject_new_reserved_columns(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    catalog_id: Option<i64>,
    table_id: i64,
    existing: &[crate::metadata_writer::ExistingCatalogColumn],
    proposed: &[crate::metadata_writer::CatalogColumnDef],
) -> Result<()> {
    let system = catalog_inlined_system_columns(&mut **tx).await?;
    let Some(column) = crate::metadata_writer::new_reserved_column(existing, proposed, system)
    else {
        return Ok(());
    };
    if !system.reserves_prefix() && table_inlining_limit(tx, catalog_id, table_id).await? == 0 {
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
/// and its columns can be inlined (`WriteNewInlinedTables`). On the
/// multi-catalog layout a setting of `catalog_id` stands in for the
/// catalog-wide one.
pub(crate) async fn create_eager_inlined_table(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    catalog_id: Option<i64>,
    table_id: i64,
    schema_version: i64,
) -> Result<()> {
    if table_inlining_limit(tx, catalog_id, table_id).await? == 0 {
        return Ok(());
    }
    let columns = live_table_columns(tx, table_id).await?;
    let system = catalog_inlined_system_columns(&mut **tx).await?;
    if let Some(fields) = crate::metadata_writer::inlinable_columns(
        columns,
        system,
        Some(POSTGRES_MAX_IDENTIFIER_LENGTH),
        postgres_type_inlines,
    )? {
        create_inlined_data_table(tx, table_id, schema_version, &fields).await?;
    }
    Ok(())
}

/// PostgreSQL's identifier limit (`NAMEDATALEN - 1`), official's
/// `MaxIdentifierLength` for PostgreSQL metadata.
const POSTGRES_MAX_IDENTIFIER_LENGTH: usize = 63;

/// The inlined data table rows of `table_id` written at `snapshot_id` go to,
/// chosen and when needed created as official's `WriteNewInlinedData` does
/// (see [`crate::metadata_writer::inlined_insert_table`]). A latest table that
/// does not hold `fields` fails the insert, as official's insert into it fails.
/// On the multi-catalog layout the schema versions compared are those of
/// `catalog_id`'s snapshots.
async fn inlined_insert_table(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    catalog_id: Option<i64>,
    table_id: i64,
    snapshot_id: i64,
    fields: &[(String, DataType, String)],
) -> Result<String> {
    use crate::metadata_writer::{InlinedInsertState, InlinedInsertTable};
    let latest: Option<(String, i64)> = sqlx::query_as(
        "SELECT table_name::TEXT, schema_version FROM ducklake_inlined_data_tables
         WHERE table_id = $1 ORDER BY schema_version DESC LIMIT 1",
    )
    .bind(table_id)
    .fetch_optional(&mut **tx)
    .await?;
    let (creation, last_change, schema_changes, commit_schema_version): (
        Option<i64>,
        Option<i64>,
        bool,
        i64,
    ) = sqlx::query_as(
        "SELECT (SELECT MIN(schema_version) FROM ducklake_schema_versions
                 WHERE table_id = $1 AND begin_snapshot <= $2),
                (SELECT MAX(schema_version) FROM ducklake_schema_versions
                 WHERE table_id = $1 AND begin_snapshot <= $2),
                EXISTS(SELECT 1 FROM ducklake_schema_versions WHERE begin_snapshot = $2),
                (SELECT schema_version FROM ducklake_snapshot WHERE snapshot_id = $2)",
    )
    .bind(table_id)
    .bind(snapshot_id)
    .fetch_one(&mut **tx)
    .await?;
    let previous_schema_version: i64 = match catalog_id {
        Some(catalog_id) => {
            sqlx::query_scalar(
                "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1 AND s.snapshot_id <> $2",
            )
            .bind(catalog_id)
            .bind(snapshot_id)
            .fetch_one(&mut **tx)
            .await?
        },
        None => {
            sqlx::query_scalar(
                "SELECT COALESCE(MAX(schema_version), 0) FROM ducklake_snapshot
                 WHERE snapshot_id <> $1",
            )
            .bind(snapshot_id)
            .fetch_one(&mut **tx)
            .await?
        },
    };
    let target = crate::metadata_writer::inlined_insert_table(&InlinedInsertState {
        latest,
        creation,
        last_change,
        schema_changes,
        commit_schema_version,
        previous_schema_version,
    });
    match target {
        InlinedInsertTable::Latest(name) => {
            let present: Vec<String> = sqlx::query_scalar(
                "SELECT column_name::TEXT FROM information_schema.columns
                 WHERE table_schema = current_schema() AND table_name = $1
                 ORDER BY ordinal_position",
            )
            .bind(&name)
            .fetch_all(&mut **tx)
            .await?;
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
            ensure_postgres_physical_indexes(tx, table_id, &name).await?;
            Ok(name)
        },
        InlinedInsertTable::New {
            schema_version,
            snapshot_schema_version,
        } => {
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
                .bind(snapshot_schema_version)
                .bind(snapshot_id)
                .execute(&mut **tx)
                .await?;
            create_inlined_data_table(tx, table_id, schema_version, fields).await
        },
    }
}

pub(crate) async fn commit_inlined_at_snapshot(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    catalog_id: Option<i64>,
    snapshot_id: i64,
    write: &StagedTableWrite,
    batches: &[RecordBatch],
) -> Result<()> {
    enforce_inline_partition_fence(tx, write.table_id, write.base_snapshot_id).await?;
    let record_count: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if record_count == 0 {
        return Err(crate::DuckLakeError::InvalidConfig(
            "multi-table inline stage must contain at least one row".to_string(),
        ));
    }
    let fields = write
        .columns
        .iter()
        .zip(batches[0].schema().fields())
        .map(|(column, field)| {
            (
                column.name().to_string(),
                field.data_type().clone(),
                column.ducklake_type().to_string(),
            )
        })
        .collect::<Vec<_>>();
    let physical_name =
        inlined_insert_table(tx, catalog_id, write.table_id, snapshot_id, &fields).await?;
    let sql_types = fields
        .iter()
        .map(|(_, data_type, ducklake_type)| inlined_postgres_type(data_type, ducklake_type))
        .collect::<Vec<_>>();
    let system = inlined_table_layout(&mut **tx, &physical_name)
        .await?
        .system;
    let stats_initialized = table_stats_initialized(tx, write.table_id).await?;
    sqlx::query(
        "INSERT INTO ducklake_table_stats
             (table_id, record_count, next_row_id, file_size_bytes)
         VALUES ($1, 0, 0, 0) ON CONFLICT DO NOTHING",
    )
    .bind(write.table_id)
    .execute(&mut **tx)
    .await?;
    let mut row_id: i64 =
        sqlx::query_scalar("SELECT next_row_id FROM ducklake_table_stats WHERE table_id = $1")
            .bind(write.table_id)
            .fetch_one(&mut **tx)
            .await?;
    let column_list = write
        .columns
        .iter()
        .map(|column| quote_ident(column.name()))
        .collect::<Vec<_>>()
        .join(", ");
    let mut written = 0usize;
    for batch in batches {
        for batch_row in 0..batch.num_rows() {
            let mut query = QueryBuilder::<Postgres>::new(format!(
                "INSERT INTO {} ({}, {}, {}, {}) VALUES (",
                quote_ident(&physical_name),
                system.row_id,
                system.begin_snapshot,
                system.end_snapshot,
                column_list
            ));
            let stored_row_id = match write.kept_inlined_row_id(written) {
                Some(kept) => kept,
                None => {
                    row_id += 1;
                    row_id - 1
                },
            };
            query.push_bind(stored_row_id);
            query.push(", ").push_bind(snapshot_id);
            query.push(", NULL");
            for ((array, sql_type), column) in
                batch.columns().iter().zip(&sql_types).zip(&write.columns)
            {
                query.push(", ");
                if write
                    .snapshot_id_columns
                    .iter()
                    .any(|name| name == column.name())
                    && array.is_null(batch_row)
                {
                    query.push_bind(snapshot_id);
                } else {
                    push_inlined_postgres_value(&mut query, array.as_ref(), batch_row, sql_type)?;
                }
            }
            query.push(')');
            query.build().execute(&mut **tx).await?;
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
    )
    .await?;
    let record_count = i64::try_from(record_count).map_err(|_| {
        crate::DuckLakeError::InvalidConfig("multi-table inline row count exceeds i64".to_string())
    })?;
    // Kept row ids were drawn when the rows were first written.
    let advance = write.drawn_inlined_row_ids(record_count);
    sqlx::query(
        "UPDATE ducklake_table_stats
         SET next_row_id = next_row_id + $1, record_count = record_count + $2
         WHERE table_id = $3",
    )
    .bind(advance)
    .bind(record_count)
    .bind(write.table_id)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

pub(crate) async fn apply_positional_deletes_at_snapshot(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    snapshot_id: i64,
    base_snapshot: i64,
    deletes: &[DeleteFileEntry],
) -> Result<()> {
    for entry in deletes {
        let target_live: Option<i64> = sqlx::query_scalar(
            "SELECT data_file_id FROM ducklake_data_file
             WHERE data_file_id = $1 AND end_snapshot IS NULL",
        )
        .bind(entry.data_file_id)
        .fetch_optional(&mut **tx)
        .await?;
        if target_live.is_none() {
            return Err(crate::DuckLakeError::Conflict(format!(
                "DELETE on data file {} could not commit: the file is no longer live since snapshot {base_snapshot}",
                entry.data_file_id
            )));
        }
        let current_previous: Option<i64> = sqlx::query_scalar(
            "SELECT delete_file_id FROM ducklake_delete_file
             WHERE data_file_id = $1 AND end_snapshot IS NULL",
        )
        .bind(entry.data_file_id)
        .fetch_optional(&mut **tx)
        .await?;
        if current_previous != entry.expected_prev_delete_file {
            return Err(crate::DuckLakeError::Conflict(format!(
                "DELETE on data file {} could not commit: its live delete file changed from {:?} to {current_previous:?} since snapshot {base_snapshot}",
                entry.data_file_id, entry.expected_prev_delete_file
            )));
        }
        if let Some(previous) = entry.expected_prev_delete_file {
            sqlx::query(
                "UPDATE ducklake_delete_file SET end_snapshot = $1
                 WHERE delete_file_id = $2 AND end_snapshot IS NULL",
            )
            .bind(snapshot_id)
            .bind(previous)
            .execute(&mut **tx)
            .await?;
        }
        sqlx::query(
            "INSERT INTO ducklake_delete_file
                 (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                  footer_size, delete_count, begin_snapshot)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        )
        .bind(entry.data_file_id)
        .bind(table_id)
        .bind(&entry.delete.path)
        .bind(entry.delete.path_is_relative)
        .bind(entry.delete.file_size_bytes)
        .bind(entry.delete.footer_size)
        .bind(entry.delete.delete_count)
        .bind(snapshot_id)
        .execute(&mut **tx)
        .await?;
    }
    Ok(())
}

pub(crate) async fn apply_inlined_deletes_at_snapshot(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    snapshot_id: i64,
    base_snapshot: i64,
    deletes: &[InlinedRowRef],
) -> Result<()> {
    if deletes.is_empty() {
        return Ok(());
    }
    let registered = inlined_tables(tx, table_id).await?;
    for (name, system) in &registered {
        let sql = format!(
            "SELECT EXISTS(SELECT 1 FROM {} WHERE ({begin} > $1 AND {begin} < $2) OR ({end} > $1 AND {end} < $2))",
            quote_ident(name),
            begin = system.begin_snapshot,
            end = system.end_snapshot,
        );
        let changed: bool = sqlx::query_scalar(AssertSqlSafe(sql))
            .bind(base_snapshot)
            .bind(snapshot_id)
            .fetch_one(&mut **tx)
            .await?;
        if changed {
            return Err(crate::DuckLakeError::Conflict(
                "inlined rows changed since the delete snapshot".to_string(),
            ));
        }
    }
    for (name, row_ids) in inlined_delete_groups(deletes) {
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
            "UPDATE {} SET {end} = $1 WHERE {row_id} IN ({ids}) AND {end} IS NULL AND {begin} <> $2",
            quote_ident(name),
            end = system.end_snapshot,
            row_id = system.row_id,
            begin = system.begin_snapshot,
        );
        sqlx::query(AssertSqlSafe(sql))
            .bind(snapshot_id)
            .bind(snapshot_id)
            .execute(&mut **tx)
            .await?;
    }
    Ok(())
}

/// Record `deletes` in `ducklake_inlined_delete_<table_id>`, creating it as
/// official DuckLake does. Aborts when a target data file is no longer live;
/// the caller has checked the commit's conflicts ([`commit_conflict`]).
pub(crate) async fn apply_inlined_file_deletes_at_snapshot(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    snapshot_id: i64,
    base_snapshot: i64,
    deletes: &[InlinedFileDelete],
) -> Result<()> {
    if deletes.is_empty() {
        return Ok(());
    }
    for delete in deletes {
        let live: Option<i64> = sqlx::query_scalar(
            "SELECT data_file_id FROM ducklake_data_file
             WHERE data_file_id = $1 AND table_id = $2 AND end_snapshot IS NULL",
        )
        .bind(delete.data_file_id)
        .bind(table_id)
        .fetch_optional(&mut **tx)
        .await?;
        if live.is_none() {
            return Err(crate::DuckLakeError::Conflict(format!(
                "data file {} is no longer live since snapshot {base_snapshot}; re-open the \
                 catalog and retry the statement",
                delete.data_file_id
            )));
        }
    }
    let table = crate::metadata_provider::inlined_delete_table_name(table_id)?;
    sqlx::query(AssertSqlSafe(format!(
        "CREATE TABLE IF NOT EXISTS {} (file_id BIGINT, row_id BIGINT, begin_snapshot BIGINT)",
        quote_ident(&table)
    )))
    .execute(&mut **tx)
    .await?;
    let rows = deletes
        .iter()
        .flat_map(|delete| {
            delete
                .positions
                .iter()
                .map(move |position| (delete.data_file_id, *position))
        })
        .collect::<Vec<_>>();
    for chunk in rows.chunks(1000) {
        let mut query = QueryBuilder::<Postgres>::new(format!(
            "INSERT INTO {} (file_id, row_id, begin_snapshot) ",
            quote_ident(&table)
        ));
        query.push_values(chunk, |mut row, (file_id, position)| {
            row.push_bind(*file_id)
                .push_bind(*position)
                .push_bind(snapshot_id);
        });
        query.build().execute(&mut **tx).await?;
    }
    Ok(())
}

/// End each of `files` at `snapshot_id`, leaving its live delete file as it
/// is, as official's `DropDataFiles` does; the commit lowers the table's
/// statistics by them first (see [`apply_dropped_data_file_stats`]). Aborts when a file is no longer
/// live or its live delete file changed.
pub(crate) async fn drop_data_files_at_snapshot(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    snapshot_id: i64,
    base_snapshot: i64,
    files: &[DroppedDataFile],
) -> Result<()> {
    for file in files {
        let current: Option<i64> = sqlx::query_scalar(
            "SELECT delete_file_id FROM ducklake_delete_file
             WHERE data_file_id = $1 AND end_snapshot IS NULL",
        )
        .bind(file.data_file_id)
        .fetch_optional(&mut **tx)
        .await?;
        let ended = sqlx::query(
            "UPDATE ducklake_data_file SET end_snapshot = $1
             WHERE data_file_id = $2 AND table_id = $3 AND end_snapshot IS NULL",
        )
        .bind(snapshot_id)
        .bind(file.data_file_id)
        .bind(table_id)
        .execute(&mut **tx)
        .await?
        .rows_affected();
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

/// Official's conflict check for a staged insert, `DELETE` or `UPDATE`
/// against every snapshot committed after its base snapshot, and before
/// `before` when the commit's own snapshot exists already, per table and per
/// data file (see [`staged_conflict`]).
pub(crate) async fn check_staged_conflicts(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    write: &StagedTableWrite,
    before: Option<i64>,
) -> Result<()> {
    let changes = changes_between(tx, write.base_snapshot_id, before).await?;
    let files = FileChanges::of_staged(write);
    let other =
        other_file_changes(tx, Some(write.table_id), write.base_snapshot_id, &files).await?;
    staged_conflict(write, &changes, &other).map_or(Ok(()), Err)
}

/// The `changes_made` of every snapshot after `base_snapshot`, and before
/// `before` when given.
async fn changes_between(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    base_snapshot: i64,
    before: Option<i64>,
) -> Result<Vec<Option<String>>> {
    Ok(sqlx::query_scalar(
        "SELECT changes_made FROM ducklake_snapshot_changes
         WHERE snapshot_id > $1 AND ($2::BIGINT IS NULL OR snapshot_id < $2)",
    )
    .bind(base_snapshot)
    .bind(before)
    .fetch_all(&mut **tx)
    .await?)
}

/// The table the data files `deletes` delete from belong to: the table the
/// statement read, which a concurrent drop may have replaced under its name.
async fn deleted_files_table(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    deletes: &[DeleteFileEntry],
) -> Result<i64> {
    let Some(entry) = deletes.first() else {
        return Ok(table_id);
    };
    let source: Option<i64> =
        sqlx::query_scalar("SELECT table_id FROM ducklake_data_file WHERE data_file_id = $1")
            .bind(entry.data_file_id)
            .fetch_optional(&mut **tx)
            .await?;
    Ok(source.unwrap_or(table_id))
}

/// Official's conflict check for a commit, under the catalog lock and before
/// it allocates its snapshot, making `ours` to `table_id` and deleting from,
/// dropping or compacting its data files `files` (see [`commit_conflict`]).
pub(crate) async fn check_table_conflicts(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    base_snapshot: i64,
    ours: TableChanges,
    files: &FileChanges,
) -> Result<()> {
    let changes = changes_between(tx, base_snapshot, None).await?;
    let other = other_file_changes(tx, Some(table_id), base_snapshot, files).await?;
    let files = (!files.is_empty()).then_some((files, &other));
    commit_conflict(table_id, ours, files, &changes).map_or(Ok(()), Err)
}

/// The value the `ducklake_snapshot.snapshot_id` identity sequence hands out
/// next, without drawing it.
pub(crate) async fn next_snapshot_sequence_value(pool: &sqlx::PgPool) -> Result<Option<i64>> {
    let sequence: Option<String> =
        sqlx::query_scalar("SELECT pg_get_serial_sequence('ducklake_snapshot', 'snapshot_id')")
            .fetch_one(pool)
            .await?;
    let Some(sequence) = sequence else {
        return Ok(None);
    };
    let (last_value, is_called): (i64, bool) = sqlx::query_as(AssertSqlSafe(format!(
        "SELECT last_value, is_called FROM {sequence}"
    )))
    .fetch_one(pool)
    .await?;
    Ok(Some(if is_called {
        last_value + 1
    } else {
        last_value
    }))
}

/// The row-mutation parts of a staged write that follow its data and deletes:
/// rewritten delete files, inlined file deletes and dropped files, after the
/// inlined-delete fence of its source data files. `catalog_id` is the
/// multicatalog catalog the write commits to, or `None` on the single-catalog
/// layout.
pub(crate) async fn apply_row_mutation_at_snapshot(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    snapshot_id: i64,
    write: &StagedTableWrite,
    catalog_id: Option<i64>,
) -> Result<()> {
    // Snapshot ids come from a sequence, which a rolled-back commit and, on
    // the multi-catalog layout, every other catalog's commits advance too: the
    // deletions are dated right only when this snapshot took the id they are
    // dated to.
    if let Some(dated) = rewritten_deletes_snapshot(write)
        && dated != snapshot_id
    {
        return Err(rewritten_delete_conflict(write.table_id, dated));
    }
    replace_delete_files_at_snapshot(
        tx,
        catalog_id,
        write.table_id,
        &write.rewritten_deletes,
        || {
            crate::DuckLakeError::Conflict(format!(
                "a data file of table {} or its delete file changed since snapshot {}; \
                 re-open the catalog and retry the statement",
                write.table_id, write.base_snapshot_id
            ))
        },
    )
    .await?;
    apply_inlined_file_deletes_at_snapshot(
        tx,
        write.table_id,
        snapshot_id,
        write.base_snapshot_id,
        &write.inlined_file_deletes,
    )
    .await?;
    drop_data_files_at_snapshot(
        tx,
        write.table_id,
        snapshot_id,
        write.base_snapshot_id,
        &write.dropped_files,
    )
    .await
}

/// [`crate::metadata_writer::SQL_TABLE_INLINING_COLUMNS`] with PostgreSQL's
/// placeholder.
const SQL_TABLE_INLINING_COLUMNS_POSTGRES: &str = "SELECT t.table_name, c.column_name
     FROM ducklake_table t
     JOIN ducklake_column c ON c.table_id = t.table_id
     WHERE t.table_id = $1 AND t.end_snapshot IS NULL
       AND c.end_snapshot IS NULL AND c.parent_column IS NULL
     ORDER BY c.column_order";

/// The `data_inlining_row_limit` in effect for `table_name` in `schema_name`
/// ([`MetadataWriter::table_data_inlining_row_limit`]). On the multi-catalog
/// layout (`catalog_id`) the schema is looked up in that catalog and a setting
/// of the catalog stands in for the catalog-wide one.
pub(crate) async fn postgres_inlining_limit_by_name(
    pool: &PgPool,
    catalog_id: Option<i64>,
    schema_name: &str,
    table_name: &str,
) -> Result<usize> {
    let (settings, schema_id, table_id) = postgres_scoped_setting_rows(
        pool,
        catalog_id,
        schema_name,
        table_name,
        "data_inlining_row_limit",
    )
    .await?;
    crate::metadata_writer::effective_inlining_limit_of(&settings, schema_id, table_id)
}

/// [`MetadataWriter::table_setting`] on PostgreSQL: on the multi-catalog
/// layout (`catalog_id`), a catalog-scoped setting outranks a catalog-wide
/// one with no scope.
pub(crate) async fn postgres_table_setting_by_name(
    pool: &PgPool,
    catalog_id: Option<i64>,
    schema_name: &str,
    table_name: &str,
    key: &str,
) -> Result<Option<String>> {
    let (settings, schema_id, table_id) =
        postgres_scoped_setting_rows(pool, catalog_id, schema_name, table_name, key).await?;
    Ok(crate::metadata_writer::scoped_setting_of(
        &settings, schema_id, table_id,
    ))
}

/// The `(scope, scope_id, value)` rows storing option `key` (a
/// catalog-scoped one of `catalog_id` read as catalog-wide, ahead of one with
/// no scope), with the live ids of `schema_name` and its `table_name` when
/// they exist.
#[allow(clippy::type_complexity)]
async fn postgres_scoped_setting_rows(
    pool: &PgPool,
    catalog_id: Option<i64>,
    schema_name: &str,
    table_name: &str,
    key: &str,
) -> Result<(
    Vec<(Option<String>, Option<i64>, String)>,
    Option<i64>,
    Option<i64>,
)> {
    let schema_id: Option<i64> = match catalog_id {
        Some(catalog_id) => {
            sqlx::query_scalar(
                "SELECT s.schema_id FROM ducklake_schema s
                 JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
                 WHERE m.catalog_id = $1 AND s.schema_name = $2 AND s.end_snapshot IS NULL",
            )
            .bind(catalog_id)
            .bind(schema_name)
            .fetch_optional(pool)
            .await?
        },
        None => {
            sqlx::query_scalar(
                "SELECT schema_id FROM ducklake_schema
                 WHERE schema_name = $1 AND end_snapshot IS NULL",
            )
            .bind(schema_name)
            .fetch_optional(pool)
            .await?
        },
    };
    let table_id: Option<i64> = match schema_id {
        Some(schema_id) => {
            sqlx::query_scalar(
                "SELECT table_id FROM ducklake_table
                 WHERE schema_id = $1 AND table_name = $2 AND end_snapshot IS NULL",
            )
            .bind(schema_id)
            .bind(table_name)
            .fetch_optional(pool)
            .await?
        },
        None => None,
    };
    // Ordered as the commit path reads them (`table_inlining_limit`), so a
    // catalog-scoped setting outranks a catalog-wide one with no scope.
    let rows: Vec<(Option<String>, Option<i64>, String)> = sqlx::query_as(
        "SELECT scope, scope_id, value FROM ducklake_metadata
         WHERE key = $2
           AND (scope IS DISTINCT FROM 'catalog' OR scope_id = $1)
         ORDER BY CASE WHEN scope = 'catalog' THEN 0 ELSE 1 END",
    )
    .bind(catalog_id)
    .bind(key)
    .fetch_all(pool)
    .await?;
    let settings = rows
        .into_iter()
        .map(|(scope, scope_id, value)| match scope.as_deref() {
            Some("catalog") => (None, None, value),
            _ => (scope, scope_id, value),
        })
        .collect::<Vec<_>>();
    Ok((settings, schema_id, table_id))
}

/// [`MetadataWriter::set_schema_setting`] on PostgreSQL. On the multi-catalog
/// layout (`catalog_id`) the schema must belong to that catalog.
pub(crate) fn set_postgres_schema_setting(
    pool: &PgPool,
    guard: Option<&dyn PostgresCommitGuard>,
    catalog_id: Option<i64>,
    schema_id: i64,
    key: &str,
    value: &str,
) -> Result<()> {
    // Option names are case-insensitive; official stores them lowercased.
    let key = key.to_ascii_lowercase();
    let value = crate::metadata_writer::normalize_scoped_setting_value(&key, value)?;
    let value = value.as_str();
    block_on(async {
        let mut tx = pool.begin().await?;
        let live: Option<i64> = sqlx::query_scalar(
            "SELECT schema_id FROM ducklake_schema
             WHERE schema_id = $1 AND end_snapshot IS NULL FOR UPDATE",
        )
        .bind(schema_id)
        .fetch_optional(&mut *tx)
        .await?;
        if live.is_none() {
            return Err(crate::DuckLakeError::SchemaNotFound(schema_id.to_string()));
        }
        if let Some(catalog_id) = catalog_id {
            let owner: Option<i64> = sqlx::query_scalar(
                "SELECT catalog_id FROM ducklake_catalog_schema_map WHERE schema_id = $1",
            )
            .bind(schema_id)
            .fetch_optional(&mut *tx)
            .await?;
            if owner != Some(catalog_id) {
                return Err(crate::DuckLakeError::InvalidConfig(format!(
                    "schema_id {schema_id} does not belong to catalog_id {catalog_id}"
                )));
            }
        }
        if enables_inlining(&key, value) {
            let columns: Vec<(String, String)> = sqlx::query_as(
                "SELECT t.table_name, c.column_name
                 FROM ducklake_table t
                 JOIN ducklake_column c ON c.table_id = t.table_id
                 WHERE t.schema_id = $1 AND t.end_snapshot IS NULL
                   AND c.end_snapshot IS NULL AND c.parent_column IS NULL
                   AND NOT EXISTS (
                       SELECT 1 FROM ducklake_metadata md
                       WHERE md.key = 'data_inlining_row_limit' AND md.value = '0'
                         AND md.scope = 'table' AND md.scope_id = t.table_id)
                 ORDER BY t.table_id, c.column_order",
            )
            .bind(schema_id)
            .fetch_all(&mut *tx)
            .await?;
            let system =
                crate::metadata_provider_postgres::catalog_inlined_system_columns(&mut *tx).await?;
            reject_reserved_inlining_columns(&columns, system)?;
        }
        sqlx::query(
            "DELETE FROM ducklake_metadata WHERE key = $1 AND scope = 'schema' AND scope_id = $2",
        )
        .bind(&key)
        .bind(schema_id)
        .execute(&mut *tx)
        .await?;
        sqlx::query(
            "INSERT INTO ducklake_metadata (key, value, scope, scope_id)
             VALUES ($1, $2, 'schema', $3)",
        )
        .bind(&key)
        .bind(value)
        .bind(schema_id)
        .execute(&mut *tx)
        .await?;
        commit_guarded(tx, guard).await?;
        Ok(())
    })
}

pub(crate) fn set_postgres_table_setting(
    pool: &PgPool,
    guard: Option<&dyn PostgresCommitGuard>,
    catalog_id: Option<i64>,
    table_id: i64,
    key: &str,
    value: &str,
) -> Result<()> {
    // Option names are case-insensitive; official stores them lowercased.
    let key = key.to_ascii_lowercase();
    let value = crate::metadata_writer::normalize_scoped_setting_value(&key, value)?;
    let value = value.as_str();
    block_on(async {
        let mut tx = pool.begin().await?;
        if let Some(catalog_id) = catalog_id {
            assert_table_in_catalog(catalog_id, table_id, &mut tx).await?;
        }
        let live: Option<i64> = sqlx::query_scalar("SELECT table_id FROM ducklake_table WHERE table_id = $1 AND end_snapshot IS NULL FOR UPDATE").bind(table_id).fetch_optional(&mut *tx).await?;
        if live.is_none() {
            return Err(crate::DuckLakeError::TableNotFound(table_id.to_string()));
        }
        if enables_inlining(&key, value) {
            let columns: Vec<(String, String)> =
                sqlx::query_as(SQL_TABLE_INLINING_COLUMNS_POSTGRES)
                    .bind(table_id)
                    .fetch_all(&mut *tx)
                    .await?;
            let system =
                crate::metadata_provider_postgres::catalog_inlined_system_columns(&mut *tx).await?;
            reject_reserved_inlining_columns(&columns, system)?;
        }
        sqlx::query(
            "DELETE FROM ducklake_metadata WHERE key = $1 AND scope = 'table' AND scope_id = $2",
        )
        .bind(&key)
        .bind(table_id)
        .execute(&mut *tx)
        .await?;
        sqlx::query("INSERT INTO ducklake_metadata (key, value, scope, scope_id) VALUES ($1, $2, 'table', $3)").bind(&key).bind(value).bind(table_id).execute(&mut *tx).await?;
        commit_guarded(tx, guard).await?;
        Ok(())
    })
}

/// Unregister and drop the empty superseded inlined data tables
/// ([`MetadataWriter::drop_empty_superseded_inlined_tables`]) inside `tx`, so a
/// registry row and its physical table go together. `catalog_id` scopes the pass
/// to one catalog's tables on the multicatalog layout.
pub(crate) async fn drop_empty_superseded_inlined_tables_in(
    tx: &mut sqlx::Transaction<'_, Postgres>,
    catalog_id: Option<i64>,
) -> Result<()> {
    let targets = match catalog_id {
        Some(catalog_id) => {
            sqlx::query_as::<_, (i64, i64, String)>(AssertSqlSafe(format!(
                "{SUPERSEDED_INLINED_TABLES_SQL}
                 AND idt.table_id IN (
                     SELECT t.table_id FROM ducklake_table t
                     JOIN ducklake_catalog_schema_map m ON m.schema_id = t.schema_id
                     WHERE m.catalog_id = $1)"
            )))
            .bind(catalog_id)
            .fetch_all(&mut **tx)
            .await?
        },
        None => {
            sqlx::query_as::<_, (i64, i64, String)>(SUPERSEDED_INLINED_TABLES_SQL)
                .fetch_all(&mut **tx)
                .await?
        },
    };
    for (table_id, schema_version, table_name) in targets {
        let quoted = quote_ident(&table_name);
        let rows: i64 = sqlx::query_scalar(AssertSqlSafe(format!("SELECT COUNT(*) FROM {quoted}")))
            .fetch_one(&mut **tx)
            .await?;
        if rows != 0 {
            continue;
        }
        sqlx::query(
            "DELETE FROM ducklake_inlined_data_tables
             WHERE table_id = $1 AND schema_version = $2",
        )
        .bind(table_id)
        .bind(schema_version)
        .execute(&mut **tx)
        .await?;
        sqlx::query(AssertSqlSafe(format!("DROP TABLE IF EXISTS {quoted}")))
            .execute(&mut **tx)
            .await?;
    }
    Ok(())
}

pub(crate) fn with_postgres_commit_lock(
    pool: &PgPool,
    identity: &str,
    operation: Box<dyn FnOnce() -> Result<()> + '_>,
) -> Result<()> {
    // The operation runs between the two catalog calls, not inside one: it
    // is not `Send`, and a catalog call's future may be polled on another
    // thread. The transaction, and so the lock, ends on drop if it panics.
    // Held between the calls in a guard that drops it inside the catalog
    // runtime, as a transaction's drop needs one: the caller's thread may
    // have none, here or while unwinding a panic of the operation.
    let tx = crate::metadata_provider::OnCatalogRuntime::new(block_on(async {
        let mut tx = pool.begin().await?;
        sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
            .bind(identity)
            .execute(&mut *tx)
            .await?;
        Ok::<_, crate::DuckLakeError>(tx)
    })?);
    let result = operation();
    let tx = tx.take();
    let unlock = block_on(tx.rollback());
    match (result, unlock) {
        (Err(e), _) => Err(e),
        (Ok(()), Ok(())) => Ok(()),
        (Ok(()), Err(e)) => Err(e.into()),
    }
}

impl MetadataWriter for PostgresMetadataWriter {
    fn maintenance(&self) -> Option<&dyn crate::maintenance::CatalogMaintenance> {
        Some(self)
    }

    fn data_inlining_row_limit(&self) -> Option<usize> {
        self.data_inlining_row_limit
    }

    fn table_data_inlining_row_limit(&self, schema_name: &str, table_name: &str) -> Result<usize> {
        self.block_on(postgres_inlining_limit_by_name(
            &self.pool,
            Some(self.catalog_id),
            schema_name,
            table_name,
        ))
    }

    fn table_setting(
        &self,
        schema_name: &str,
        table_name: &str,
        key: &str,
    ) -> Result<Option<String>> {
        self.block_on(postgres_table_setting_by_name(
            &self.pool,
            Some(self.catalog_id),
            schema_name,
            table_name,
            key,
        ))
    }

    fn set_schema_setting(&self, schema_id: i64, key: &str, value: &str) -> Result<()> {
        set_postgres_schema_setting(
            &self.pool,
            self.commit_guard.as_deref(),
            Some(self.catalog_id),
            schema_id,
            key,
            value,
        )
    }

    fn set_table_setting(&self, table_id: i64, key: &str, value: &str) -> Result<()> {
        set_postgres_table_setting(
            &self.pool,
            self.commit_guard.as_deref(),
            Some(self.catalog_id),
            table_id,
            key,
            value,
        )
    }

    fn drop_empty_superseded_inlined_tables(&self) -> Result<()> {
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            drop_empty_superseded_inlined_tables_in(&mut tx, Some(self.catalog_id)).await?;
            self.commit(tx).await?;
            Ok(())
        })
    }

    fn set_inlined_index_columns(&self, table_id: i64, columns: &[String]) -> Result<()> {
        let value = encode_inlined_index_columns(columns)?;
        self.block_on(async {
            // Fast path without the catalog lock: callers re-declare the same
            // columns on every catalog open, and a matching stored value needs
            // neither the lock nor a DELETE+INSERT rewrite.
            let existing: Option<String> = sqlx::query_scalar(
                "SELECT value FROM ducklake_metadata
                 WHERE key = $1 AND scope = 'table' AND scope_id = $2",
            )
            .bind(INLINED_INDEX_COLUMNS_SETTING)
            .bind(table_id)
            .fetch_optional(&self.pool)
            .await?;
            if existing.as_deref() == Some(value.as_str()) {
                return Ok(());
            }
            let mut transaction = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut transaction).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut transaction).await?;
            let available = sqlx::query_scalar::<_, String>(
                "SELECT column_name FROM ducklake_column
                 WHERE table_id = $1 AND end_snapshot IS NULL AND parent_column IS NULL",
            )
            .bind(table_id)
            .fetch_all(&mut *transaction)
            .await?
            .into_iter()
            .collect::<std::collections::HashSet<_>>();
            validate_inlined_index_columns(columns, &available)?;
            sqlx::query(
                "DELETE FROM ducklake_metadata
                 WHERE key = $1 AND scope = 'table' AND scope_id = $2",
            )
            .bind(INLINED_INDEX_COLUMNS_SETTING)
            .bind(table_id)
            .execute(&mut *transaction)
            .await?;
            sqlx::query(
                "INSERT INTO ducklake_metadata (key, value, scope, scope_id)
                 VALUES ($1, $2, 'table', $3)",
            )
            .bind(INLINED_INDEX_COLUMNS_SETTING)
            .bind(value)
            .bind(table_id)
            .execute(&mut *transaction)
            .await?;
            self.commit(transaction).await?;
            Ok(())
        })
    }

    fn ensure_inlined_indexes(&self, table_id: i64) -> Result<()> {
        self.block_on(async {
            let mut transaction = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut transaction).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut transaction).await?;
            let physical_tables = sqlx::query_scalar::<_, String>(
                "SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id = $1",
            )
            .bind(table_id)
            .fetch_all(&mut *transaction)
            .await?;
            postgres_inlined_index_columns(&mut transaction, table_id).await?;
            for physical_table in physical_tables {
                ensure_postgres_physical_indexes(&mut transaction, table_id, &physical_table)
                    .await?;
            }
            self.commit(transaction).await?;
            Ok(())
        })
    }

    fn with_commit_lock(
        &self,
        identity: &str,
        operation: Box<dyn FnOnce() -> Result<()> + '_>,
    ) -> Result<()> {
        with_postgres_commit_lock(
            &self.pool,
            &format!("{}:{identity}", self.catalog_id),
            operation,
        )
    }

    fn catalog_encrypted(&self) -> Result<bool> {
        self.block_on(async {
            // The catalog's own setting is this layout's global one; it
            // overrides a store-wide row.
            let values: Vec<String> = sqlx::query_scalar(
                "SELECT value FROM ducklake_metadata
                 WHERE key = 'encrypted'
                   AND (scope IS NULL OR (scope = 'catalog' AND scope_id = $1))
                 ORDER BY scope IS NOT NULL",
            )
            .bind(self.catalog_id)
            .fetch_all(&self.pool)
            .await?;
            crate::metadata_writer::encrypted_option(&values)
        })
    }

    fn head_snapshot(&self) -> Result<Option<i64>> {
        self.block_on(async {
            Ok(sqlx::query_scalar(
                "SELECT MAX(snapshot_id) FROM ducklake_catalog_snapshot_map WHERE catalog_id = $1",
            )
            .bind(self.catalog_id)
            .fetch_one(&self.pool)
            .await?)
        })
    }

    /// The next value of the snapshot id sequence every catalog of the store
    /// draws from.
    fn next_snapshot_id(&self) -> Result<Option<i64>> {
        self.block_on(next_snapshot_sequence_value(&self.pool))
    }

    fn create_snapshot(&self) -> Result<i64> {
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;

            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let row = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?;
            let snapshot_id: i64 = row.try_get(0)?;

            sqlx::query(
                "INSERT INTO ducklake_catalog_snapshot_map (catalog_id, snapshot_id)
                 VALUES ($1, $2)",
            )
            .bind(self.catalog_id)
            .bind(snapshot_id)
            .execute(&mut *tx)
            .await?;

            record_snapshot_changes(&mut tx, snapshot_id, "", &SnapshotCommitMetadata::default())
                .await?;
            self.commit(tx).await?;
            Ok(snapshot_id)
        })
    }

    fn set_tag(&self, target: TagTarget, key: &str, value: Option<&str>) -> Result<i64> {
        validate_name(key, "Tag key")?;
        let change = tag_change(target, key)?;
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;

            match target {
                // Refused by `tag_change` above.
                TagTarget::Object {
                    object_type: TagObjectType::Schema,
                    ..
                } => {},
                TagTarget::Object {
                    object_type: TagObjectType::Table,
                    object_id,
                } => {
                    assert_table_in_catalog(self.catalog_id, object_id, &mut tx).await?;
                    assert_table_live(object_id, &mut tx).await?;
                },
                TagTarget::Object {
                    object_type: TagObjectType::View,
                    object_id,
                } => {
                    let exists: bool = sqlx::query_scalar(
                        "SELECT EXISTS(
                             SELECT 1 FROM ducklake_view v
                             JOIN ducklake_catalog_schema_map m ON m.schema_id = v.schema_id
                             WHERE m.catalog_id = $1 AND v.view_id = $2
                               AND v.end_snapshot IS NULL
                         )",
                    )
                    .bind(self.catalog_id)
                    .bind(object_id)
                    .fetch_one(&mut *tx)
                    .await?;
                    if !exists {
                        return Err(crate::DuckLakeError::InvalidConfig(format!(
                            "view_id {object_id} does not belong to catalog_id {}",
                            self.catalog_id
                        )));
                    }
                },
                TagTarget::Column {
                    table_id,
                    column_id,
                } => {
                    assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;
                    assert_table_live(table_id, &mut tx).await?;
                    let exists: bool = sqlx::query_scalar(
                        "SELECT EXISTS(
                             SELECT 1 FROM ducklake_column
                             WHERE table_id = $1 AND column_id = $2
                               AND end_snapshot IS NULL
                         )",
                    )
                    .bind(table_id)
                    .bind(column_id)
                    .fetch_one(&mut *tx)
                    .await?;
                    if !exists {
                        return Err(crate::DuckLakeError::InvalidConfig(format!(
                            "column_id {column_id} is not live in table_id {table_id}"
                        )));
                    }
                },
            }

            let snapshot_id = insert_metadata_snapshot(self.catalog_id, &mut tx).await?;
            // A comment is a schema change in official: it bumps `schema_version`, which
            // attached DuckDB sessions cache the loaded catalog by. Unlike a DDL commit it
            // writes no `ducklake_schema_versions` row.
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = schema_version + 1 WHERE snapshot_id = $1")
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;
            match target {
                TagTarget::Object {
                    object_type,
                    object_id,
                } => {
                    sqlx::query(
                        "UPDATE ducklake_catalog_tag SET end_snapshot = $1
                         WHERE catalog_id = $2 AND object_type = $3 AND object_id = $4
                           AND key = $5 AND end_snapshot IS NULL",
                    )
                    .bind(snapshot_id)
                    .bind(self.catalog_id)
                    .bind(object_type.as_str())
                    .bind(object_id)
                    .bind(key)
                    .execute(&mut *tx)
                    .await?;
                    sqlx::query(
                        "INSERT INTO ducklake_catalog_tag
                             (catalog_id, object_type, object_id, begin_snapshot,
                              end_snapshot, key, value)
                         VALUES ($1, $2, $3, $4, NULL, $5, $6)",
                    )
                    .bind(self.catalog_id)
                    .bind(object_type.as_str())
                    .bind(object_id)
                    .bind(snapshot_id)
                    .bind(key)
                    .bind(value)
                    .execute(&mut *tx)
                    .await?;
                },
                TagTarget::Column {
                    table_id,
                    column_id,
                } => {
                    sqlx::query(
                        "UPDATE ducklake_catalog_column_tag SET end_snapshot = $1
                         WHERE catalog_id = $2 AND table_id = $3 AND column_id = $4
                           AND key = $5 AND end_snapshot IS NULL",
                    )
                    .bind(snapshot_id)
                    .bind(self.catalog_id)
                    .bind(table_id)
                    .bind(column_id)
                    .bind(key)
                    .execute(&mut *tx)
                    .await?;
                    sqlx::query(
                        "INSERT INTO ducklake_catalog_column_tag
                             (catalog_id, table_id, column_id, begin_snapshot,
                              end_snapshot, key, value)
                         VALUES ($1, $2, $3, $4, NULL, $5, $6)",
                    )
                    .bind(self.catalog_id)
                    .bind(table_id)
                    .bind(column_id)
                    .bind(snapshot_id)
                    .bind(key)
                    .bind(value)
                    .execute(&mut *tx)
                    .await?;
                },
            }
            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &change,
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            self.commit(tx).await?;
            Ok(snapshot_id)
        })
    }

    fn promote_column_type(
        &self,
        table_id: i64,
        column_name: &str,
        new_ducklake_type: &str,
    ) -> Result<i64> {
        // Reject an unknown target type before opening a transaction.
        crate::types::ducklake_to_arrow_type(new_ducklake_type)?;
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            // Ownership guard (matches every other table_id-taking mutator,
            // e.g. set_columns / end_table_files): table_ids are global across the
            // multicatalog store, so refuse a table_id that belongs to a different
            // catalog — otherwise a promote scoped to this catalog could silently
            // mutate another catalog's column.
            assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;

            // Live version of the column.
            let row = sqlx::query(
                "SELECT column_id, column_type, column_order, nulls_allowed, parent_column,
                        initial_default, default_value, default_value_type, default_value_dialect
                  FROM ducklake_column
                 WHERE table_id = $1 AND column_name = $2 AND end_snapshot IS NULL
                   AND parent_column IS NULL",
            )
            .bind(table_id)
            .bind(column_name)
            .fetch_optional(&mut *tx)
            .await?
            .ok_or_else(|| {
                crate::DuckLakeError::InvalidConfig(format!(
                    "promote_column_type: no live column '{column_name}' in table {table_id}"
                ))
            })?;
            let column_id: i64 = row.try_get("column_id")?;
            let cur_type: String = row.try_get("column_type")?;
            let column_order: i64 = row.try_get("column_order")?;
            let nulls_allowed: bool = row
                .try_get::<Option<bool>, _>("nulls_allowed")?
                .unwrap_or(true);
            let parent_column: Option<i64> = row.try_get("parent_column")?;
            let initial_default: Option<String> = row.try_get("initial_default")?;
            let default_value: Option<String> = row.try_get("default_value")?;
            let default_value_type: Option<String> = row.try_get("default_value_type")?;
            let default_value_dialect: Option<String> = row.try_get("default_value_dialect")?;

            // No-op / not-a-widening guards (canonical first so an alias-only
            // restatement is "no change", not attempted).
            if crate::types::types_equal_canonical(&cur_type, new_ducklake_type) {
                return Err(crate::DuckLakeError::InvalidConfig(format!(
                    "promote_column_type: column '{column_name}' is already type '{cur_type}' (no change)"
                )));
            }
            if !crate::types::is_promotable(&cur_type, new_ducklake_type) {
                return Err(crate::DuckLakeError::UnsupportedTypeChange {
                    operation: TypeChangeOperation::PromoteColumnType,
                    column: column_name.to_string(),
                    from: cur_type,
                    to: new_ducklake_type.to_string(),
                });
            }

            // New snapshot + advance this catalog's head.
            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let snapshot_id: i64 = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            sqlx::query(
                "INSERT INTO ducklake_catalog_snapshot_map (catalog_id, snapshot_id) VALUES ($1, $2)",
            )
            .bind(self.catalog_id)
            .bind(snapshot_id)
            .execute(&mut *tx)
            .await?;

            // A promote IS schema evolution → bump schema_version (per-catalog dense)
            // and record the ledger row (same model as a DDL data-write commit).
            let prev_max: i64 = sqlx::query(
                "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1 AND s.snapshot_id <> $2",
            )
            .bind(self.catalog_id)
            .bind(snapshot_id)
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            let new_schema_version = prev_max + 1;
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
                .bind(new_schema_version)
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;
            sqlx::query(
                "INSERT INTO ducklake_schema_versions (begin_snapshot, schema_version, table_id)
                 VALUES ($1, $2, $3)",
            )
            .bind(snapshot_id)
            .bind(new_schema_version)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;
            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &format!("altered_table:{table_id}"),
                &SnapshotCommitMetadata::default(),
            )
            .await?;

            // Retire the live row, insert the new version with the SAME column_id
            // (OVERRIDING SYSTEM VALUE — column_id is IDENTITY). Retire-before-insert
            // keeps the live-version partial unique index satisfied at all times.
            if crate::types::types_equal_canonical(&cur_type, "float32")
                && crate::types::types_equal_canonical(new_ducklake_type, "float64")
            {
                widen_float_column_stats(&mut tx, table_id, column_id, initial_default.as_deref()).await?;
            }
            sqlx::query(
                "UPDATE ducklake_column SET end_snapshot = $1
                 WHERE table_id = $2 AND column_id = $3 AND end_snapshot IS NULL",
            )
            .bind(snapshot_id)
            .bind(table_id)
            .bind(column_id)
            .execute(&mut *tx)
            .await?;
            sqlx::query(
                "INSERT INTO ducklake_column
                     (column_id, table_id, column_name, column_type, column_order, nulls_allowed,
                      parent_column, begin_snapshot, initial_default, default_value,
                      default_value_type, default_value_dialect)
                 OVERRIDING SYSTEM VALUE
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)",
            )
            .bind(column_id)
            .bind(table_id)
            .bind(column_name)
            .bind(new_ducklake_type)
            .bind(column_order)
            .bind(nulls_allowed)
            .bind(parent_column)
            .bind(snapshot_id)
            .bind(initial_default)
            .bind(default_value)
            .bind(default_value_type)
            .bind(default_value_dialect)
            .execute(&mut *tx)
            .await?;
            // The new schema version's inlined table holds the widened type.
            create_eager_inlined_table(
                &mut tx,
                Some(self.catalog_id),
                table_id,
                new_schema_version,
            )
            .await?;

            self.commit(tx).await?;
            Ok(snapshot_id)
        })
    }

    fn set_global_setting(&self, key: &str, value: &str) -> Result<()> {
        // Option names are case-insensitive; official stores them lowercased.
        let key = key.to_ascii_lowercase();
        let key = key.as_str();
        let value = crate::metadata_writer::normalize_setting_value(key, value)?;
        let value = value.as_str();
        self.block_on(async {
            let mut transaction = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut transaction).await?;
            if enables_inlining(key, value) {
                // This catalog's live tables, less those that opted out.
                let columns: Vec<(String, String)> = sqlx::query_as(
                    "SELECT t.table_name, c.column_name
                     FROM ducklake_table t
                     JOIN ducklake_catalog_schema_map m ON m.schema_id = t.schema_id
                     JOIN ducklake_column c ON c.table_id = t.table_id
                     WHERE m.catalog_id = $1
                       AND t.end_snapshot IS NULL AND c.end_snapshot IS NULL
                       AND c.parent_column IS NULL
                       AND NOT EXISTS (
                           SELECT 1 FROM ducklake_metadata md
                           WHERE md.key = 'data_inlining_row_limit' AND md.value = '0'
                             AND ((md.scope = 'table' AND md.scope_id = t.table_id)
                                  OR (md.scope = 'schema' AND md.scope_id = t.schema_id)))
                     ORDER BY t.table_id, c.column_order",
                )
                .bind(self.catalog_id)
                .fetch_all(&mut *transaction)
                .await?;
                let system = crate::metadata_provider_postgres::catalog_inlined_system_columns(
                    &mut *transaction,
                )
                .await?;
                reject_reserved_inlining_columns(&columns, system)?;
            }
            sqlx::query(
                "DELETE FROM ducklake_metadata
                 WHERE key = $1 AND scope = 'catalog' AND scope_id = $2",
            )
            .bind(key)
            .bind(self.catalog_id)
            .execute(&mut *transaction)
            .await?;
            sqlx::query(
                "INSERT INTO ducklake_metadata (key, value, scope, scope_id)
                 VALUES ($1, $2, 'catalog', $3)",
            )
            .bind(key)
            .bind(value)
            .bind(self.catalog_id)
            .execute(&mut *transaction)
            .await?;
            self.commit(transaction).await?;
            Ok(())
        })
    }

    fn get_or_create_schema(
        &self,
        name: &str,
        path: Option<&str>,
        snapshot_id: i64,
    ) -> Result<(i64, bool)> {
        validate_name(name, "Schema")?;
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;

            let existing = sqlx::query(
                "SELECT s.schema_id FROM ducklake_schema s
                 JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
                 WHERE m.catalog_id = $1 AND s.schema_name = $2 AND s.end_snapshot IS NULL",
            )
            .bind(self.catalog_id)
            .bind(name)
            .fetch_optional(&mut *tx)
            .await?;

            if let Some(row) = existing {
                let id: i64 = row.try_get(0)?;
                self.commit(tx).await?;
                return Ok((id, false));
            }

            // Without an explicit path, the schema lives under the catalog's
            // own `cat_{id}` subtree, where this catalog's writes put its files
            // (as a schema a write creates does).
            let schema_path = path
                .map(str::to_string)
                .unwrap_or_else(|| format!("cat_{}/{name}", self.catalog_id));
            let row = sqlx::query(
                "INSERT INTO ducklake_schema (schema_name, path, path_is_relative, begin_snapshot)
                 VALUES ($1, $2, TRUE, $3) RETURNING schema_id",
            )
            .bind(name)
            .bind(&schema_path)
            .bind(snapshot_id)
            .fetch_one(&mut *tx)
            .await?;
            let schema_id: i64 = row.try_get(0)?;

            sqlx::query(
                "INSERT INTO ducklake_catalog_schema_map (catalog_id, schema_id)
                 VALUES ($1, $2)",
            )
            .bind(self.catalog_id)
            .bind(schema_id)
            .execute(&mut *tx)
            .await?;

            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &format!(
                    "created_schema:{}",
                    crate::metadata_writer::quote_snapshot_name(name),
                ),
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            self.commit(tx).await?;
            Ok((schema_id, true))
        })
    }

    fn get_or_create_table(
        &self,
        schema_id: i64,
        name: &str,
        path: Option<&str>,
        snapshot_id: i64,
    ) -> Result<(i64, bool)> {
        validate_name(name, "Table")?;
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_schema_in_catalog(self.catalog_id, schema_id, &mut tx).await?;

            let existing = sqlx::query(
                "SELECT table_id FROM ducklake_table
                 WHERE schema_id = $1 AND table_name = $2 AND end_snapshot IS NULL",
            )
            .bind(schema_id)
            .bind(name)
            .fetch_optional(&mut *tx)
            .await?;

            if let Some(row) = existing {
                let id: i64 = row.try_get(0)?;
                self.commit(tx).await?;
                return Ok((id, false));
            }

            let schema_name: String =
                sqlx::query_scalar("SELECT schema_name FROM ducklake_schema WHERE schema_id = $1")
                    .bind(schema_id)
                    .fetch_one(&mut *tx)
                    .await?;

            let table_path = path.unwrap_or(name);
            let row = sqlx::query(
                "INSERT INTO ducklake_table (schema_id, table_name, path, path_is_relative, begin_snapshot)
                 VALUES ($1, $2, $3, TRUE, $4) RETURNING table_id",
            )
            .bind(schema_id)
            .bind(name)
            .bind(table_path)
            .bind(snapshot_id)
            .fetch_one(&mut *tx)
            .await?;
            let id: i64 = row.try_get(0)?;

            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &format!(
                    "created_table:{}",
                    crate::metadata_writer::quote_snapshot_table(&schema_name, name),
                ),
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            self.commit(tx).await?;
            Ok((id, true))
        })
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
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;
            let table_begin_snapshot: i64 =
                sqlx::query_scalar("SELECT begin_snapshot FROM ducklake_table WHERE table_id = $1")
                    .bind(table_id)
                    .fetch_one(&mut *tx)
                    .await?;
            let catalog_columns = catalog_column_defs(columns)?;
            reject_reserved_set_columns(&mut tx, Some(self.catalog_id), table_id, &catalog_columns)
                .await?;

            sqlx::query(
                "UPDATE ducklake_column SET end_snapshot = $1
                 WHERE table_id = $2 AND end_snapshot IS NULL",
            )
            .bind(snapshot_id)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;

            let mut column_ids = Vec::with_capacity(catalog_columns.len());
            for (order, column) in catalog_columns.iter().enumerate() {
                let parent_id = column.parent_index.map(|index| column_ids[index]);
                let row = sqlx::query(
                    "INSERT INTO ducklake_column
                           (table_id, column_name, column_type, column_order, nulls_allowed,
                            parent_column, begin_snapshot, initial_default, default_value,
                            default_value_type, default_value_dialect)
                       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                       RETURNING column_id",
                )
                .bind(table_id)
                .bind(&column.name)
                .bind(&column.ducklake_type)
                .bind(order as i64)
                .bind(column.is_nullable)
                .bind(parent_id)
                .bind(snapshot_id)
                .bind(&column.initial_default)
                .bind(&column.default_value)
                .bind(&column.default_value_type)
                .bind(&column.default_value_dialect)
                .fetch_one(&mut *tx)
                .await?;
                column_ids.push(row.try_get(0)?);
            }
            // Official numbers a column it creates by its id, which the
            // insert assigns.
            sqlx::query(
                "UPDATE ducklake_column SET column_order = column_id
                 WHERE table_id = $1 AND begin_snapshot = $2",
            )
            .bind(table_id)
            .bind(snapshot_id)
            .execute(&mut *tx)
            .await?;

            if table_begin_snapshot != snapshot_id {
                record_snapshot_changes(
                    &mut tx,
                    snapshot_id,
                    &format!("altered_table:{table_id}"),
                    &SnapshotCommitMetadata::default(),
                )
                .await?;
            }
            self.commit(tx).await?;
            top_level_column_ids(&catalog_columns, &column_ids)
        })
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
        self.block_on(async {
            // Single atomic commit. finalize_snapshot writes ALL metadata (the
            // snapshot row, get-or-create schema/table, the column generation, the
            // schema_versions row, and the Replace retirement) and returns the
            // committed snapshot id + real table id. We then register the file and
            // advance the catalog head LAST, so nothing is visible until the head
            // maps the snapshot. row_id_start is drawn from the table's monotonic
            // counter under the catalog lock so concurrent writers hand out
            // non-overlapping ranges; the stats row is seeded for tables created
            // before this writer maintained it. The passed `table_id` is the id
            // reserved at begin (== the committed id); we tolerate it not existing
            // yet (first write) but reject another catalog's id.
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_not_in_other_catalog(self.catalog_id, table_id, &mut tx).await?;
            if mode != WriteMode::Replace
                && let Some(expected_base_snapshot_id) = expected_base_snapshot_id
            {
                detect_replace_conflict(
                    table_id,
                    expected_base_snapshot_id,
                    ConflictScope::Table,
                    &mut tx,
                )
                .await?;
            }
            let (snapshot_id, schema_id, table_id) = finalize_snapshot(
                self.catalog_id,
                schema_name,
                table_name,
                table_id,
                columns,
                column_ids,
                mode,
                base_snapshot,
                &mut tx,
            )
            .await?;

            // Partition-spec fence: this file must be consistent with the table's live
            // partition generation at commit time (both directions — see
            // enforce_partition_fence). Runs inside the lock_catalog-serialized tx;
            // rolls back on a Conflict.
            let live_partition_id: Option<i64> = sqlx::query_scalar(
                "SELECT partition_id FROM ducklake_partition_info
                 WHERE table_id = $1 AND end_snapshot IS NULL",
            )
            .bind(table_id)
            .fetch_optional(&mut *tx)
            .await?;
            crate::metadata_writer::enforce_partition_fence(table_id, live_partition_id, file)?;

            sqlx::query(
                "INSERT INTO ducklake_table_stats (table_id, record_count, next_row_id, file_size_bytes)
                 VALUES ($1, 0, 0, 0)
                 ON CONFLICT (table_id) DO NOTHING",
            )
            .bind(table_id)
            .execute(&mut *tx)
            .await?;

            let stats_row =
                sqlx::query("SELECT next_row_id FROM ducklake_table_stats WHERE table_id = $1")
                    .bind(table_id)
                    .fetch_one(&mut *tx)
                    .await?;
            let next_row_id: i64 = stats_row.try_get(0)?;
            let row_ids = crate::metadata_writer::allocate_row_id_start(next_row_id, file);

            let inserted = sqlx::query(
                "INSERT INTO ducklake_data_file
                     (table_id, path, path_is_relative, file_size_bytes,
                      footer_size, record_count, row_id_start, begin_snapshot)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING data_file_id",
            )
            .bind(table_id)
            .bind(&file.path)
            .bind(file.path_is_relative)
            .bind(file.file_size_bytes)
            .bind(file.footer_size)
            .bind(file.record_count)
            .bind(row_ids.stored)
            .bind(snapshot_id)
            .fetch_one(&mut *tx)
            .await?;
            let data_file_id: i64 = inserted.try_get(0)?;

            // Persist the file's per-column zone maps + refresh the table roll-up,
            // in the same commit as the data-file row.
            insert_file_column_stats(&mut tx, table_id, data_file_id, &file.column_stats).await?;
            insert_partition_metadata(&mut tx, table_id, data_file_id, file).await?;
            merge_file_table_column_stats(
                &mut tx,
                table_id,
                &crate::metadata_writer::catalog_fields(columns, column_ids)?,
                &crate::metadata_writer::file_column_stats([file]),
            )
            .await?;

            // Advance the counter and accumulate stats. `next_row_id`
            // monotonically increases over the table's lifetime — rowids
            // are never reused, even after end-snapshot. For Replace the
            // record/byte totals were just zeroed, so this leaves them at the
            // new file's values.
            sqlx::query(
                "UPDATE ducklake_table_stats
                 SET next_row_id     = next_row_id + $1,
                     record_count    = record_count + $2,
                     file_size_bytes = file_size_bytes + $3
                 WHERE table_id = $4",
            )
            .bind(row_ids.advance)
            .bind(file.record_count)
            .bind(file.file_size_bytes)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;

            let replaced_existing_data = replaced_storage(&mut tx, table_id, snapshot_id).await?;
            let changes_made = table_write_changes(table_id, mode, false, replaced_existing_data);
            record_snapshot_changes(&mut tx, snapshot_id, &changes_made, commit_metadata).await?;

            // advance_catalog_head MUST be the last write before commit.
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;

            self.commit_networked(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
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

    #[allow(clippy::too_many_arguments)]
    #[tracing::instrument(
        name = "ducklake.register_data_files",
        level = "info",
        skip_all,
        fields(table_id, schema_name, table_name, files = files.len(), columns = columns.len())
    )]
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
        if files.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "register_data_files: files must be non-empty".to_string(),
            ));
        }
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_not_in_other_catalog(self.catalog_id, table_id, &mut tx).await?;
            if mode != WriteMode::Replace
                && let Some(expected_base_snapshot_id) = expected_base_snapshot_id
            {
                detect_replace_conflict(
                    table_id,
                    expected_base_snapshot_id,
                    ConflictScope::Table,
                    &mut tx,
                )
                .await?;
            }
            let (snapshot_id, schema_id, table_id) = finalize_snapshot(
                self.catalog_id,
                schema_name,
                table_name,
                table_id,
                columns,
                column_ids,
                mode,
                base_snapshot,
                &mut tx,
            )
            .await?;
            // Partition-spec fence (both directions, every file): each file must be
            // consistent with the table's live partition generation at commit time.
            // Runs inside the lock_catalog-serialized tx; rolls back on a Conflict.
            // table_ids are global across the multicatalog store, so
            // ducklake_partition_info scopes by table_id alone.
            let live_partition_id: Option<i64> = sqlx::query_scalar(
                "SELECT partition_id FROM ducklake_partition_info
                 WHERE table_id = $1 AND end_snapshot IS NULL",
            )
            .bind(table_id)
            .fetch_optional(&mut *tx)
            .await?;
            for file in files {
                crate::metadata_writer::enforce_partition_fence(table_id, live_partition_id, file)?;
            }
            sqlx::query(
                "INSERT INTO ducklake_table_stats (table_id, record_count, next_row_id, file_size_bytes)
                 VALUES ($1, 0, 0, 0)
                 ON CONFLICT (table_id) DO NOTHING",
            )
            .bind(table_id)
            .execute(&mut *tx)
            .await?;
            let mut next_row_id: i64 =
                sqlx::query("SELECT next_row_id FROM ducklake_table_stats WHERE table_id = $1")
                    .bind(table_id)
                    .fetch_one(&mut *tx)
                    .await?
                    .try_get(0)?;
            let mut total_advance: i64 = 0;
            let mut total_records: i64 = 0;
            let mut total_bytes: i64 = 0;
            for file in files {
                let row_ids = crate::metadata_writer::allocate_row_id_start(next_row_id, file);
                let inserted = sqlx::query(
                    "INSERT INTO ducklake_data_file
                         (table_id, path, path_is_relative, file_size_bytes,
                          footer_size, record_count, row_id_start, begin_snapshot)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING data_file_id",
                )
                .bind(table_id)
                .bind(&file.path)
                .bind(file.path_is_relative)
                .bind(file.file_size_bytes)
                .bind(file.footer_size)
                .bind(file.record_count)
                .bind(row_ids.stored)
                .bind(snapshot_id)
                .fetch_one(&mut *tx)
                .await?;
                let data_file_id: i64 = inserted.try_get(0)?;
                insert_file_column_stats(&mut tx, table_id, data_file_id, &file.column_stats)
                    .await?;
                insert_partition_metadata(&mut tx, table_id, data_file_id, file).await?;
                next_row_id += row_ids.advance;
                total_advance += row_ids.advance;
                total_records += file.record_count;
                total_bytes += file.file_size_bytes;
            }
            merge_file_table_column_stats(
                &mut tx,
                table_id,
                &crate::metadata_writer::catalog_fields(columns, column_ids)?,
                &crate::metadata_writer::file_column_stats(files),
            )
            .await?;
            sqlx::query(
                "UPDATE ducklake_table_stats
                 SET next_row_id     = next_row_id + $1,
                     record_count    = record_count + $2,
                     file_size_bytes = file_size_bytes + $3
                 WHERE table_id = $4",
            )
            .bind(total_advance)
            .bind(total_records)
            .bind(total_bytes)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;
            let replaced_existing_data = replaced_storage(&mut tx, table_id, snapshot_id).await?;
            let changes_made = table_write_changes(table_id, mode, false, replaced_existing_data);
            record_snapshot_changes(&mut tx, snapshot_id, &changes_made, commit_metadata).await?;
            // advance_catalog_head MUST be the last write before commit.
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;
            self.commit_networked(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn reserved_inlining_column(&self, columns: &[String]) -> Result<Option<String>> {
        let system = self.block_on(catalog_inlined_system_columns(&self.pool))?;
        Ok(columns
            .iter()
            .find(|column| system.reserves(column))
            .cloned())
    }

    fn reserves_ducklake_prefix(&self) -> Result<bool> {
        let system = self.block_on(catalog_inlined_system_columns(&self.pool))?;
        Ok(system.reserves_prefix())
    }

    fn supports_data_inlining(&self, schema: &arrow::datatypes::Schema) -> bool {
        let Ok(system) = self.block_on(catalog_inlined_system_columns(&self.pool)) else {
            return false;
        };
        if schema
            .fields()
            .iter()
            .any(|field| system.conflicts_with(field.name()) || field.name().len() > 63)
        {
            return false;
        }
        schema
            .fields()
            .iter()
            .all(|field| postgres_type_inlines(field.data_type()))
    }

    fn supports_data_inlining_values(&self, batches: &[RecordBatch]) -> bool {
        batches
            .iter()
            .flat_map(RecordBatch::columns)
            .all(|array| crate::nested_inline::values_support_inlining(array.as_ref()))
    }

    fn table_types_support_inlining(&self, schema_name: &str, table_name: &str) -> Result<bool> {
        self.block_on(async {
            let refused: bool = sqlx::query_scalar(AssertSqlSafe(format!(
                "SELECT EXISTS(
                     SELECT 1 FROM ducklake_column c
                     JOIN ducklake_table t ON t.table_id = c.table_id
                     JOIN ducklake_schema s ON s.schema_id = t.schema_id
                     JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
                     WHERE m.catalog_id = $1 AND s.schema_name = $2 AND s.end_snapshot IS NULL
                       AND t.table_name = $3 AND t.end_snapshot IS NULL
                       AND c.end_snapshot IS NULL AND LOWER(c.column_type) IN ({}))",
                crate::types::sql_uninlinable_types()
            )))
            .bind(self.catalog_id)
            .bind(schema_name)
            .bind(table_name)
            .fetch_one(&self.pool)
            .await?;
            Ok(!refused)
        })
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

        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_not_in_other_catalog(self.catalog_id, table_id, &mut tx).await?;
            enforce_inline_partition_fence(&mut tx, table_id, base_snapshot).await?;
            let (snapshot_id, schema_id, table_id) = finalize_snapshot(
                self.catalog_id,
                schema_name,
                table_name,
                table_id,
                columns,
                column_ids,
                mode,
                base_snapshot,
                &mut tx,
            )
            .await?;
            if mode != WriteMode::Replace
                && let Some(expected_base_snapshot_id) = expected_base_snapshot_id
            {
                detect_replace_conflict(
                    table_id,
                    expected_base_snapshot_id,
                    ConflictScope::Table,
                    &mut tx,
                )
                .await?;
            }
            let fields = columns
                .iter()
                .zip(batches[0].schema().fields())
                .map(|(column, field)| {
                    (
                        column.name().to_string(),
                        field.data_type().clone(),
                        column.ducklake_type().to_string(),
                    )
                })
                .collect::<Vec<_>>();
            let sql_types = fields
                .iter()
                .map(|(_, data_type, ducklake_type)| {
                    inlined_postgres_type(data_type, ducklake_type)
                })
                .collect::<Vec<_>>();
            let physical_name = inlined_insert_table(
                &mut tx,
                Some(self.catalog_id),
                table_id,
                snapshot_id,
                &fields,
            )
            .await?;
            let system = inlined_table_layout(&mut *tx, &physical_name).await?.system;
            let stats_initialized = table_stats_initialized(&mut tx, table_id).await?;
            sqlx::query(
                "INSERT INTO ducklake_table_stats
                     (table_id, record_count, next_row_id, file_size_bytes)
                 VALUES ($1, 0, 0, 0)
                 ON CONFLICT (table_id) DO NOTHING",
            )
            .bind(table_id)
            .execute(&mut *tx)
            .await?;
            let mut row_id: i64 = sqlx::query_scalar(
                "SELECT next_row_id FROM ducklake_table_stats WHERE table_id = $1",
            )
            .bind(table_id)
            .fetch_one(&mut *tx)
            .await?;

            let column_list = columns
                .iter()
                .map(|column| quote_ident(column.name()))
                .collect::<Vec<_>>()
                .join(", ");
            for batch in batches {
                for batch_row in 0..batch.num_rows() {
                    let mut query = QueryBuilder::<Postgres>::new(format!(
                        "INSERT INTO {} ({}, {}, {}, {}) VALUES (",
                        quote_ident(&physical_name),
                        system.row_id,
                        system.begin_snapshot,
                        system.end_snapshot,
                        column_list
                    ));
                    query.push_bind(row_id);
                    query.push(", ").push_bind(snapshot_id);
                    query.push(", NULL");
                    for ((array, sql_type), _column) in
                        batch.columns().iter().zip(&sql_types).zip(columns)
                    {
                        query.push(", ");
                        push_inlined_postgres_value(
                            &mut query,
                            array.as_ref(),
                            batch_row,
                            sql_type,
                        )?;
                    }
                    query.push(')');
                    query.build().execute(&mut *tx).await?;
                    row_id += 1;
                }
            }

            merge_inlined_table_column_stats(
                &mut tx,
                table_id,
                columns,
                column_ids,
                batches,
                &[],
                snapshot_id,
                stats_initialized,
            )
            .await?;
            let record_count = i64::try_from(record_count).map_err(|_| {
                crate::DuckLakeError::InvalidConfig(
                    "register_inlined_data: record count exceeds i64".to_string(),
                )
            })?;
            sqlx::query(
                "UPDATE ducklake_table_stats
                 SET next_row_id = next_row_id + $1, record_count = record_count + $2
                 WHERE table_id = $3",
            )
            .bind(record_count)
            .bind(record_count)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;
            // Append to any ledger entries already recorded for this snapshot
            // (created_schema:/created_table:) instead of replacing them, and
            // record a Replace over prior data — Parquet or inlined — as delete
            // + insert, the same semantics the Parquet path records.
            let (replaced_files, replaced_inlined) =
                replaced_storage(&mut tx, table_id, snapshot_id).await?;
            let changes_made = table_storage_changes(
                table_id,
                Some(true),
                mode == WriteMode::Replace && replaced_files,
                mode == WriteMode::Replace && replaced_inlined,
            );
            record_snapshot_changes(&mut tx, snapshot_id, &changes_made, commit_metadata).await?;
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;
            self.commit(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
        })
    }

    fn commit_multi_table(
        &self,
        writes: &[StagedTableWrite],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<MultiTableCommit> {
        validate_multi_table_stages(writes)?;
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            self.commit_multi_table_locked(
                tx,
                None,
                writes,
                commit_metadata,
                expected_base_snapshot_id,
            )
            .await
        })
    }

    fn reserve_commit_snapshot(
        &self,
    ) -> Result<Option<Box<dyn crate::metadata_writer::ReservedCommitSnapshot + '_>>> {
        // Official DuckLake takes no lock here; the lock is an opt-in
        // divergence, see `with_reserved_retry_snapshots`.
        if !self.reserve_retry_snapshots {
            return Ok(None);
        }
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            // Every commit to this catalog draws its id under the lock, so the
            // id drawn here is past each of them, and no commit to this catalog
            // lands before the reservation commits or is dropped. Commits to
            // other catalogs draw later ids meanwhile, as they already may
            // between any commit's draw and its COMMIT.
            let snapshot_id: i64 = sqlx::query_scalar(
                "SELECT nextval(pg_get_serial_sequence('ducklake_snapshot', 'snapshot_id'))",
            )
            .fetch_one(&mut *tx)
            .await?;
            Ok(Some(Box::new(PostgresReservedSnapshot {
                writer: self,
                tx: Some(tx),
                snapshot_id,
            })
                as Box<
                    dyn crate::metadata_writer::ReservedCommitSnapshot + '_,
                >))
        })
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
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;

            // New snapshot + advance this catalog's head.
            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let snapshot_id: i64 = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            sqlx::query(
                "INSERT INTO ducklake_catalog_snapshot_map (catalog_id, snapshot_id) VALUES ($1, $2)",
            )
            .bind(self.catalog_id)
            .bind(snapshot_id)
            .execute(&mut *tx)
            .await?;

            // Setting a spec is DDL → bump the per-catalog schema_version + ledger.
            record_schema_version_bump(self.catalog_id, table_id, snapshot_id, &mut tx).await?;
            write_partition_generation(table_id, snapshot_id, columns, &mut tx).await?;

            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &format!("altered_table:{table_id}"),
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            self.commit(tx).await?;
            Ok(snapshot_id)
        })
    }

    fn live_partition_spec(
        &self,
        table_id: i64,
    ) -> Result<Option<crate::partition::PartitionSpec>> {
        self.block_on(async {
            let rows = sqlx::query(
                "SELECT pi.partition_id, pc.partition_key_index, pc.column_id, pc.transform
                 FROM ducklake_partition_info AS pi
                 JOIN ducklake_partition_column AS pc
                   ON pc.partition_id = pi.partition_id AND pc.table_id = pi.table_id
                 WHERE pi.table_id = $1 AND pi.end_snapshot IS NULL
                 ORDER BY pc.partition_key_index",
            )
            .bind(table_id)
            .fetch_all(&self.pool)
            .await?;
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
            // prune_safe = false: this spec is for laying out a write, never pruning.
            Ok(crate::partition::PartitionSpec::from_rows(parsed, false))
        })
    }

    fn reset_partition_spec(&self, table_id: i64) -> Result<i64> {
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;

            // Nothing to reset → report the current head without a new snapshot.
            let has_live: Option<i32> = sqlx::query_scalar(
                "SELECT 1 FROM ducklake_partition_info
                 WHERE table_id = $1 AND end_snapshot IS NULL LIMIT 1",
            )
            .bind(table_id)
            .fetch_optional(&mut *tx)
            .await?;
            if has_live.is_none() {
                let head: i64 = sqlx::query_scalar(
                    "SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_catalog_snapshot_map
                     WHERE catalog_id = $1",
                )
                .bind(self.catalog_id)
                .fetch_one(&mut *tx)
                .await?;
                return Ok(head);
            }

            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let snapshot_id: i64 = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            sqlx::query(
                "INSERT INTO ducklake_catalog_snapshot_map (catalog_id, snapshot_id) VALUES ($1, $2)",
            )
            .bind(self.catalog_id)
            .bind(snapshot_id)
            .execute(&mut *tx)
            .await?;
            let prev_max: i64 = sqlx::query(
                "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1 AND s.snapshot_id <> $2",
            )
            .bind(self.catalog_id)
            .bind(snapshot_id)
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            let new_schema_version = prev_max + 1;
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
                .bind(new_schema_version)
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;
            sqlx::query(
                "INSERT INTO ducklake_schema_versions (begin_snapshot, schema_version, table_id)
                 VALUES ($1, $2, $3)",
            )
            .bind(snapshot_id)
            .bind(new_schema_version)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;
            create_eager_inlined_table(
                &mut tx,
                Some(self.catalog_id),
                table_id,
                new_schema_version,
            )
            .await?;
            sqlx::query(
                "UPDATE ducklake_partition_info SET end_snapshot = $1
                 WHERE table_id = $2 AND end_snapshot IS NULL",
            )
            .bind(snapshot_id)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;

            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &format!("altered_table:{table_id}"),
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            self.commit(tx).await?;
            Ok(snapshot_id)
        })
    }

    fn live_sort_spec(&self, table_id: i64) -> Result<Option<crate::sort::SortSpec>> {
        self.block_on(async {
            let rows = sqlx::query(
                "SELECT si.sort_id, se.sort_key_index, se.expression, se.dialect,
                        se.sort_direction, se.null_order
                 FROM ducklake_sort_info AS si
                 JOIN ducklake_sort_expression AS se
                   ON se.sort_id = si.sort_id AND se.table_id = si.table_id
                 WHERE si.table_id = $1 AND si.end_snapshot IS NULL
                 ORDER BY se.sort_key_index",
            )
            .bind(table_id)
            .fetch_all(&self.pool)
            .await?;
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
            Ok(crate::sort::SortSpec::from_rows(parsed))
        })
    }

    fn set_sort_spec(&self, table_id: i64, fields: &[crate::sort::SortField]) -> Result<i64> {
        if fields.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "set_sort_spec: at least one sort key is required (use reset_sort_spec to clear)"
                    .to_string(),
            ));
        }
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;

            let snapshot_id = insert_metadata_snapshot(self.catalog_id, &mut tx).await?;
            // Official bumps the schema version on every sort-order change, with
            // no `ducklake_schema_versions` row (checked with the DuckDB CLI).
            sqlx::query(
                "UPDATE ducklake_snapshot SET schema_version = schema_version + 1
                 WHERE snapshot_id = $1",
            )
            .bind(snapshot_id)
            .execute(&mut *tx)
            .await?;
            write_sort_generation(table_id, snapshot_id, fields, &mut tx).await?;

            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &format!("altered_table:{table_id}"),
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            self.commit(tx).await?;
            Ok(snapshot_id)
        })
    }

    fn reset_sort_spec(&self, table_id: i64) -> Result<i64> {
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;

            let snapshot_id = insert_metadata_snapshot(self.catalog_id, &mut tx).await?;
            // Official bumps the schema version on every sort-order change, with
            // no `ducklake_schema_versions` row (checked with the DuckDB CLI).
            sqlx::query(
                "UPDATE ducklake_snapshot SET schema_version = schema_version + 1
                 WHERE snapshot_id = $1",
            )
            .bind(snapshot_id)
            .execute(&mut *tx)
            .await?;
            sqlx::query(
                "UPDATE ducklake_sort_info SET end_snapshot = $1
                 WHERE table_id = $2 AND end_snapshot IS NULL",
            )
            .bind(snapshot_id)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;
            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &format!("altered_table:{table_id}"),
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            self.commit(tx).await?;
            Ok(snapshot_id)
        })
    }

    fn register_existing_data_file_with_delete(
        &self,
        schema_name: &str,
        table_name: &str,
        columns: &[ColumnDef],
        column_ids: &[i64],
        file: &DataFileInfo,
        delete: Option<&DeleteFileInfo>,
        mode: WriteMode,
    ) -> Result<CommitIds> {
        // One file is the degenerate batch: same transaction, same checks, one
        // pass of the loop. Kept as a separate entry point because it is the
        // shape most callers want and predates the plural.
        let mut entry = PromotedFile::new(file.clone());
        entry.delete = delete.cloned();
        self.register_existing_data_files(
            schema_name,
            table_name,
            columns,
            column_ids,
            std::slice::from_ref(&entry),
            None,
            mode,
        )
    }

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
        self.register_existing_data_files_tagged(
            schema_name,
            table_name,
            columns,
            column_ids,
            files,
            layout,
            mode,
            None,
        )
    }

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
        self.register_existing_data_files_tagged(
            schema_name,
            table_name,
            columns,
            column_ids,
            files,
            layout,
            mode,
            Some(tags),
        )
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
        self.block_on(async {
            // Single atomic commit under the catalog lock: fence on
            // `base_snapshot`, compare-and-swap the currently-live delete file
            // for this data file, allocate the snapshot, retire the prior delete
            // file, insert the new cumulative one, and advance the catalog head
            // LAST — so at most one delete file is ever live per data file and
            // nothing is visible until the head maps the snapshot.
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_not_in_other_catalog(self.catalog_id, table_id, &mut tx).await?;
            // Official's check: a drop, alter or insert of the table since
            // `base_snapshot`, or another delete or a compaction of the data
            // file, refuses the delete.
            let ours = TableChanges {
                deleted_from: true,
                ..TableChanges::default()
            };
            let files = FileChanges::of_delete(data_file_id, expected_prev_delete_file);
            check_table_conflicts(&mut tx, table_id, base_snapshot, ours, &files).await?;

            // Target-file fence: the resolved positions are physical row indices
            // in `data_file_id`, and a parquet data file is immutable — so only a
            // concurrent write that RETIRED this file (a Replace/compaction) since
            // `base_snapshot` can invalidate them; a concurrent delete on THIS
            // file is caught by the compare-and-swap below. Abort iff the target
            // is no longer the live file.
            // Select the BIGINT `data_file_id` (not a literal `1`, which Postgres
            // types as INT4 and cannot decode into i64) — we only need existence.
            let target_live: Option<i64> = sqlx::query_scalar(
                "SELECT data_file_id FROM ducklake_data_file
                 WHERE data_file_id = $1 AND end_snapshot IS NULL",
            )
            .bind(data_file_id)
            .fetch_optional(&mut *tx)
            .await?;
            if target_live.is_none() {
                return Err(crate::DuckLakeError::Conflict(format!(
                    "delete targets data file {data_file_id}, which was retired by a \
                     concurrent write since snapshot {base_snapshot}; retry against the \
                     new generation"
                )));
            }

            // Compare-and-swap on the currently-live delete file for this data
            // file (`end_snapshot IS NULL`); a concurrent delete on the same data
            // file makes it differ from what the caller saw.
            let current_prev: Option<i64> = sqlx::query_scalar(
                "SELECT delete_file_id FROM ducklake_delete_file
                 WHERE data_file_id = $1 AND end_snapshot IS NULL",
            )
            .bind(data_file_id)
            .fetch_optional(&mut *tx)
            .await?;
            if current_prev != expected_prev_delete_file {
                return Err(crate::DuckLakeError::Conflict(format!(
                    "delete on data file {data_file_id} conflicts with a concurrent delete \
                     (expected live delete file {expected_prev_delete_file:?}, found \
                     {current_prev:?}); retry against the new generation"
                )));
            }

            // Allocate the snapshot (commit-ordered IDENTITY). A delete is
            // non-DDL, so carry the per-catalog `schema_version` forward.
            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let snapshot_id: i64 = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            let prev_max: i64 = sqlx::query(
                "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1",
            )
            .bind(self.catalog_id)
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
                .bind(prev_max.max(1))
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;

            // Retire the prior delete file (cumulative: the new file carries all
            // still-deleted positions, so the old one is superseded).
            if let Some(prev) = expected_prev_delete_file {
                sqlx::query(
                    "UPDATE ducklake_delete_file SET end_snapshot = $1
                     WHERE delete_file_id = $2 AND end_snapshot IS NULL",
                )
                .bind(snapshot_id)
                .bind(prev)
                .execute(&mut *tx)
                .await?;
            }

            sqlx::query(
                "INSERT INTO ducklake_delete_file
                     (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                      footer_size, delete_count, begin_snapshot)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            )
            .bind(data_file_id)
            .bind(table_id)
            .bind(&delete.path)
            .bind(delete.path_is_relative)
            .bind(delete.file_size_bytes)
            .bind(delete.footer_size)
            .bind(delete.delete_count)
            .bind(snapshot_id)
            .execute(&mut *tx)
            .await?;

            let schema_id: i64 =
                sqlx::query_scalar("SELECT schema_id FROM ducklake_table WHERE table_id = $1")
                    .bind(table_id)
                    .fetch_one(&mut *tx)
                    .await?;

            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &format!("deleted_from_table:{table_id}"),
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            // advance_catalog_head MUST be the last write before commit.
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;

            self.commit(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn register_data_file_with_deletes(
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
    ) -> Result<CommitIds> {
        self.register_data_file_with_deletes_and_commit_metadata(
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
            &SnapshotCommitMetadata::default(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn register_data_file_with_deletes_and_commit_metadata(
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
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<CommitIds> {
        validate_delete_entries(mode, deletes)?;
        self.block_on(async {
            // One atomic commit for a combined append + positional deletes (an
            // update/upsert). finalize_snapshot writes the snapshot + schema/columns
            // and returns the committed snapshot id; the new data file AND every
            // delete file are stamped with that one id, and advance_catalog_head runs
            // LAST — so the whole mutation becomes visible together, never a
            // half-applied intermediate.
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_not_in_other_catalog(self.catalog_id, table_id, &mut tx).await?;

            if mode != WriteMode::Replace
                && let Some(expected_base_snapshot_id) = expected_base_snapshot_id
            {
                detect_replace_conflict(
                    table_id,
                    expected_base_snapshot_id,
                    ConflictScope::Table,
                    &mut tx,
                )
                .await?;
            }
            if !deletes.is_empty() {
                let ours = TableChanges {
                    inserted_into: true,
                    deleted_from: true,
                    ..TableChanges::default()
                };
                let source = deleted_files_table(&mut tx, table_id, deletes).await?;
                let deleted = FileChanges::of_delete_entries(deletes);
                check_table_conflicts(&mut tx, source, base_snapshot, ours, &deleted).await?;
            }

            let (snapshot_id, schema_id, table_id) = finalize_snapshot(
                self.catalog_id,
                schema_name,
                table_name,
                table_id,
                columns,
                column_ids,
                mode,
                base_snapshot,
                &mut tx,
            )
            .await?;

            // Partition-spec fence: the new row versions are a NEW write, so they
            // must agree with the table's live partition generation exactly as
            // register_data_file's do.
            let live_partition_id: Option<i64> = sqlx::query_scalar(
                "SELECT partition_id FROM ducklake_partition_info
                 WHERE table_id = $1 AND end_snapshot IS NULL",
            )
            .bind(table_id)
            .fetch_optional(&mut *tx)
            .await?;
            crate::metadata_writer::enforce_partition_fence(table_id, live_partition_id, file)?;

            // Register the new data file (the inserted row versions), exactly as
            // register_data_file: seed stats, draw the row-id range, insert, and
            // accumulate. Deletes are accounted at read time (delete_count), so the
            // stats record_count stays gross — do not adjust it for the deletes.
            sqlx::query(
                "INSERT INTO ducklake_table_stats (table_id, record_count, next_row_id, file_size_bytes)
                 VALUES ($1, 0, 0, 0)
                 ON CONFLICT (table_id) DO NOTHING",
            )
            .bind(table_id)
            .execute(&mut *tx)
            .await?;

            let stats_row =
                sqlx::query("SELECT next_row_id FROM ducklake_table_stats WHERE table_id = $1")
                    .bind(table_id)
                    .fetch_one(&mut *tx)
                    .await?;
            let next_row_id: i64 = stats_row.try_get(0)?;
            let row_ids = crate::metadata_writer::allocate_row_id_start(next_row_id, file);

            let inserted = sqlx::query(
                "INSERT INTO ducklake_data_file
                     (table_id, path, path_is_relative, file_size_bytes,
                      footer_size, record_count, row_id_start, begin_snapshot)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING data_file_id",
            )
            .bind(table_id)
            .bind(&file.path)
            .bind(file.path_is_relative)
            .bind(file.file_size_bytes)
            .bind(file.footer_size)
            .bind(file.record_count)
            .bind(row_ids.stored)
            .bind(snapshot_id)
            .fetch_one(&mut *tx)
            .await?;
            let data_file_id: i64 = inserted.try_get(0)?;
            // Persist the file's partition assignment, exactly as every other commit
            // path does. Without this an append+delete commit — the update/upsert
            // path — silently drops `partition_id` and the per-key
            // `ducklake_file_partition_value` rows: the commit succeeds, the rows read
            // back correctly, and the file is simply unprunable forever, an island in
            // an otherwise partitioned table. The partition fence does not catch it,
            // because the `DataFileInfo` it validates DOES carry the assignment; only
            // the persistence was missing.
            insert_partition_metadata(&mut tx, table_id, data_file_id, file).await?;
            insert_file_column_stats(&mut tx, table_id, data_file_id, &file.column_stats).await?;
            merge_file_table_column_stats(
                &mut tx,
                table_id,
                &crate::metadata_writer::catalog_fields(columns, column_ids)?,
                &crate::metadata_writer::file_column_stats([file]),
            )
            .await?;

            sqlx::query(
                "UPDATE ducklake_table_stats
                 SET next_row_id     = next_row_id + $1,
                     record_count    = record_count + $2,
                     file_size_bytes = file_size_bytes + $3
                 WHERE table_id = $4",
            )
            .bind(row_ids.advance)
            .bind(file.record_count)
            .bind(file.file_size_bytes)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;

            // Apply each positional delete with the same fence + compare-and-swap as
            // set_delete_file, stamped with this snapshot. Each entry targets a
            // distinct data file, so there is no intra-transaction CAS contention.
            for entry in deletes {
                let target_live: Option<i64> = sqlx::query_scalar(
                    "SELECT data_file_id FROM ducklake_data_file
                     WHERE data_file_id = $1 AND end_snapshot IS NULL",
                )
                .bind(entry.data_file_id)
                .fetch_optional(&mut *tx)
                .await?;
                if target_live.is_none() {
                    return Err(crate::DuckLakeError::Conflict(format!(
                        "UPDATE/DELETE on data file {} could not commit: the file is no longer \
                         live as of the catalog's current head (retired since snapshot \
                         {base_snapshot}). This happens when another writer committed a \
                         Replace/compaction. Retry the statement.",
                        entry.data_file_id
                    )));
                }

                let current_prev: Option<i64> = sqlx::query_scalar(
                    "SELECT delete_file_id FROM ducklake_delete_file
                     WHERE data_file_id = $1 AND end_snapshot IS NULL",
                )
                .bind(entry.data_file_id)
                .fetch_optional(&mut *tx)
                .await?;
                if current_prev != entry.expected_prev_delete_file {
                    return Err(crate::DuckLakeError::Conflict(format!(
                        "UPDATE/DELETE on data file {} could not commit: its live delete file \
                         changed from {:?} to {current_prev:?} since snapshot {base_snapshot}. \
                         Another writer committed a delete on this file. Retry the statement.",
                        entry.data_file_id, entry.expected_prev_delete_file
                    )));
                }

                if let Some(prev) = entry.expected_prev_delete_file {
                    sqlx::query(
                        "UPDATE ducklake_delete_file SET end_snapshot = $1
                         WHERE delete_file_id = $2 AND end_snapshot IS NULL",
                    )
                    .bind(snapshot_id)
                    .bind(prev)
                    .execute(&mut *tx)
                    .await?;
                }

                sqlx::query(
                    "INSERT INTO ducklake_delete_file
                         (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                          footer_size, delete_count, begin_snapshot)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                )
                .bind(entry.data_file_id)
                .bind(table_id)
                .bind(&entry.delete.path)
                .bind(entry.delete.path_is_relative)
                .bind(entry.delete.file_size_bytes)
                .bind(entry.delete.footer_size)
                .bind(entry.delete.delete_count)
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;
            }

            let replaced_existing_data = replaced_storage(&mut tx, table_id, snapshot_id).await?;
            let changes_made =
                table_write_changes(table_id, mode, !deletes.is_empty(), replaced_existing_data);
            record_snapshot_changes(&mut tx, snapshot_id, &changes_made, commit_metadata).await?;

            // advance_catalog_head MUST be the last write before commit.
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;

            self.commit_networked(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn register_data_files_with_deletes(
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
    ) -> Result<CommitIds> {
        self.register_data_files_with_deletes_and_commit_metadata(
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
            &SnapshotCommitMetadata::default(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn register_data_files_with_deletes_and_commit_metadata(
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
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<CommitIds> {
        if files.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "register_data_files_with_deletes: files must be non-empty".to_string(),
            ));
        }
        validate_delete_entries(mode, deletes)?;
        self.block_on(async {
            // One atomic commit for a combined N-file append + positional deletes
            // (a keyed mutation whose new row versions span several partitions or
            // rolled files). finalize_snapshot writes the snapshot + schema/columns
            // and returns the committed snapshot id; EVERY appended data file AND
            // every delete file are stamped with that one id, and
            // advance_catalog_head runs LAST — so the whole mutation becomes visible
            // together, never a half-applied intermediate.
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_not_in_other_catalog(self.catalog_id, table_id, &mut tx).await?;

            if mode != WriteMode::Replace
                && let Some(expected_base_snapshot_id) = expected_base_snapshot_id
            {
                detect_replace_conflict(
                    table_id,
                    expected_base_snapshot_id,
                    ConflictScope::Table,
                    &mut tx,
                )
                .await?;
            }
            if !deletes.is_empty() {
                let ours = TableChanges {
                    inserted_into: !files.is_empty(),
                    deleted_from: true,
                    ..TableChanges::default()
                };
                let source = deleted_files_table(&mut tx, table_id, deletes).await?;
                let deleted = FileChanges::of_delete_entries(deletes);
                check_table_conflicts(&mut tx, source, base_snapshot, ours, &deleted).await?;
            }

            let (snapshot_id, schema_id, table_id) = finalize_snapshot(
                self.catalog_id,
                schema_name,
                table_name,
                table_id,
                columns,
                column_ids,
                mode,
                base_snapshot,
                &mut tx,
            )
            .await?;

            // Partition-spec fence (both directions, every file): the new row
            // versions are a NEW write, so each must agree with the table's live
            // partition generation exactly as register_data_files' do.
            let live_partition_id: Option<i64> = sqlx::query_scalar(
                "SELECT partition_id FROM ducklake_partition_info
                 WHERE table_id = $1 AND end_snapshot IS NULL",
            )
            .bind(table_id)
            .fetch_optional(&mut *tx)
            .await?;
            for file in files {
                crate::metadata_writer::enforce_partition_fence(table_id, live_partition_id, file)?;
            }

            // Register the new data files (the inserted row versions), exactly as
            // register_data_files: seed stats, draw a distinct row-id range per
            // file, insert, and accumulate. Deletes are accounted at read time
            // (delete_count), so the stats record_count stays gross — do not adjust
            // it for the deletes.
            sqlx::query(
                "INSERT INTO ducklake_table_stats (table_id, record_count, next_row_id, file_size_bytes)
                 VALUES ($1, 0, 0, 0)
                 ON CONFLICT (table_id) DO NOTHING",
            )
            .bind(table_id)
            .execute(&mut *tx)
            .await?;

            let mut next_row_id: i64 =
                sqlx::query("SELECT next_row_id FROM ducklake_table_stats WHERE table_id = $1")
                    .bind(table_id)
                    .fetch_one(&mut *tx)
                    .await?
                    .try_get(0)?;
            let mut total_advance: i64 = 0;
            let mut total_records: i64 = 0;
            let mut total_bytes: i64 = 0;
            for file in files {
                let row_ids = crate::metadata_writer::allocate_row_id_start(next_row_id, file);
                let inserted = sqlx::query(
                    "INSERT INTO ducklake_data_file
                         (table_id, path, path_is_relative, file_size_bytes,
                          footer_size, record_count, row_id_start, begin_snapshot)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING data_file_id",
                )
                .bind(table_id)
                .bind(&file.path)
                .bind(file.path_is_relative)
                .bind(file.file_size_bytes)
                .bind(file.footer_size)
                .bind(file.record_count)
                .bind(row_ids.stored)
                .bind(snapshot_id)
                .fetch_one(&mut *tx)
                .await?;
                let data_file_id: i64 = inserted.try_get(0)?;
                insert_partition_metadata(&mut tx, table_id, data_file_id, file).await?;
                insert_file_column_stats(&mut tx, table_id, data_file_id, &file.column_stats)
                    .await?;
                next_row_id += row_ids.advance;
                total_advance += row_ids.advance;
                total_records += file.record_count;
                total_bytes += file.file_size_bytes;
            }
            merge_file_table_column_stats(
                &mut tx,
                table_id,
                &crate::metadata_writer::catalog_fields(columns, column_ids)?,
                &crate::metadata_writer::file_column_stats(files),
            )
            .await?;

            sqlx::query(
                "UPDATE ducklake_table_stats
                 SET next_row_id     = next_row_id + $1,
                     record_count    = record_count + $2,
                     file_size_bytes = file_size_bytes + $3
                 WHERE table_id = $4",
            )
            .bind(total_advance)
            .bind(total_records)
            .bind(total_bytes)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;

            // Apply each positional delete with the same fence + compare-and-swap as
            // set_delete_file, stamped with this snapshot. Each entry targets a
            // distinct data file, so there is no intra-transaction CAS contention.
            for entry in deletes {
                let target_live: Option<i64> = sqlx::query_scalar(
                    "SELECT data_file_id FROM ducklake_data_file
                     WHERE data_file_id = $1 AND end_snapshot IS NULL",
                )
                .bind(entry.data_file_id)
                .fetch_optional(&mut *tx)
                .await?;
                if target_live.is_none() {
                    return Err(crate::DuckLakeError::Conflict(format!(
                        "UPDATE/DELETE on data file {} could not commit: the file is no longer \
                         live as of the catalog's current head (retired since snapshot \
                         {base_snapshot}). This happens when another writer committed a \
                         Replace/compaction. Retry the statement.",
                        entry.data_file_id
                    )));
                }

                let current_prev: Option<i64> = sqlx::query_scalar(
                    "SELECT delete_file_id FROM ducklake_delete_file
                     WHERE data_file_id = $1 AND end_snapshot IS NULL",
                )
                .bind(entry.data_file_id)
                .fetch_optional(&mut *tx)
                .await?;
                if current_prev != entry.expected_prev_delete_file {
                    return Err(crate::DuckLakeError::Conflict(format!(
                        "UPDATE/DELETE on data file {} could not commit: its live delete file \
                         changed from {:?} to {current_prev:?} since snapshot {base_snapshot}. \
                         Another writer committed a delete on this file. Retry the statement.",
                        entry.data_file_id, entry.expected_prev_delete_file
                    )));
                }

                if let Some(prev) = entry.expected_prev_delete_file {
                    sqlx::query(
                        "UPDATE ducklake_delete_file SET end_snapshot = $1
                         WHERE delete_file_id = $2 AND end_snapshot IS NULL",
                    )
                    .bind(snapshot_id)
                    .bind(prev)
                    .execute(&mut *tx)
                    .await?;
                }

                sqlx::query(
                    "INSERT INTO ducklake_delete_file
                         (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                          footer_size, delete_count, begin_snapshot)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                )
                .bind(entry.data_file_id)
                .bind(table_id)
                .bind(&entry.delete.path)
                .bind(entry.delete.path_is_relative)
                .bind(entry.delete.file_size_bytes)
                .bind(entry.delete.footer_size)
                .bind(entry.delete.delete_count)
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;
            }

            let replaced_existing_data = replaced_storage(&mut tx, table_id, snapshot_id).await?;
            let changes_made =
                table_write_changes(table_id, mode, !deletes.is_empty(), replaced_existing_data);
            record_snapshot_changes(&mut tx, snapshot_id, &changes_made, commit_metadata).await?;

            // advance_catalog_head MUST be the last write before commit.
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;

            self.commit_networked(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
        })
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
        // A positional delete never retires the data files it targets, so it is
        // Append-semantics for validation (also enforces distinct data files).
        validate_delete_entries(WriteMode::Append, deletes)?;
        self.block_on(async {
            // Single atomic commit under the catalog lock for an N-file positional
            // DELETE with no append: fence + compare-and-swap + retire + insert per
            // entry, all stamped with one snapshot; advance_catalog_head LAST so
            // the whole multi-file delete becomes visible together.
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_not_in_other_catalog(self.catalog_id, table_id, &mut tx).await?;
            let ours = TableChanges {
                deleted_from: true,
                ..TableChanges::default()
            };
            let files = FileChanges::of_delete_entries(deletes);
            check_table_conflicts(&mut tx, table_id, base_snapshot, ours, &files).await?;

            // Allocate the snapshot (commit-ordered IDENTITY). A delete is
            // non-DDL, so carry the per-catalog schema_version forward.
            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let snapshot_id: i64 = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            let prev_max: i64 = sqlx::query(
                "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1",
            )
            .bind(self.catalog_id)
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
                .bind(prev_max.max(1))
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;

            for entry in deletes {
                // Target-file fence: abort iff the data file is no longer live.
                // Select the BIGINT data_file_id (not literal 1, which Postgres
                // types as INT4 and cannot decode into i64) — existence only.
                let target_live: Option<i64> = sqlx::query_scalar(
                    "SELECT data_file_id FROM ducklake_data_file
                     WHERE data_file_id = $1 AND end_snapshot IS NULL",
                )
                .bind(entry.data_file_id)
                .fetch_optional(&mut *tx)
                .await?;
                if target_live.is_none() {
                    return Err(crate::DuckLakeError::Conflict(format!(
                        "DELETE on data file {} could not commit: the file is no longer live as \
                         of the catalog's current head (retired since snapshot {base_snapshot}). \
                         This happens when another writer committed a Replace/compaction. Retry the statement.",
                        entry.data_file_id
                    )));
                }

                // Compare-and-swap on the currently-live delete file.
                let current_prev: Option<i64> = sqlx::query_scalar(
                    "SELECT delete_file_id FROM ducklake_delete_file
                     WHERE data_file_id = $1 AND end_snapshot IS NULL",
                )
                .bind(entry.data_file_id)
                .fetch_optional(&mut *tx)
                .await?;
                if current_prev != entry.expected_prev_delete_file {
                    return Err(crate::DuckLakeError::Conflict(format!(
                        "DELETE on data file {} could not commit: its live delete file changed \
                         from {:?} to {current_prev:?} since snapshot {base_snapshot}. Another \
                         writer committed a delete on this file. Retry the statement.",
                        entry.data_file_id, entry.expected_prev_delete_file
                    )));
                }

                if let Some(prev) = entry.expected_prev_delete_file {
                    sqlx::query(
                        "UPDATE ducklake_delete_file SET end_snapshot = $1
                         WHERE delete_file_id = $2 AND end_snapshot IS NULL",
                    )
                    .bind(snapshot_id)
                    .bind(prev)
                    .execute(&mut *tx)
                    .await?;
                }

                sqlx::query(
                    "INSERT INTO ducklake_delete_file
                         (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                          footer_size, delete_count, begin_snapshot)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                )
                .bind(entry.data_file_id)
                .bind(table_id)
                .bind(&entry.delete.path)
                .bind(entry.delete.path_is_relative)
                .bind(entry.delete.file_size_bytes)
                .bind(entry.delete.footer_size)
                .bind(entry.delete.delete_count)
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;
            }

            let schema_id: i64 =
                sqlx::query_scalar("SELECT schema_id FROM ducklake_table WHERE table_id = $1")
                    .bind(table_id)
                    .fetch_one(&mut *tx)
                    .await?;

            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &format!("deleted_from_table:{table_id}"),
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            // advance_catalog_head MUST be the last write before commit.
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;

            self.commit(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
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
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;
            let ours = TableChanges {
                deleted_inlined: true,
                ..TableChanges::default()
            };
            check_table_conflicts(
                &mut tx,
                table_id,
                base_snapshot,
                ours,
                &FileChanges::default(),
            )
            .await?;
            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let snapshot_id: i64 = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            let schema_version: i64 = sqlx::query_scalar(
                "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1",
            )
            .bind(self.catalog_id)
            .fetch_one(&mut *tx)
            .await?;
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
                .bind(schema_version.max(1))
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;
            apply_inlined_deletes_at_snapshot(&mut tx, table_id, snapshot_id, base_snapshot, rows)
                .await?;
            sqlx::query(
                "INSERT INTO ducklake_snapshot_changes (snapshot_id, changes_made)
                 VALUES ($1, $2)",
            )
            .bind(snapshot_id)
            .bind(format!("inlined_delete:{table_id}"))
            .execute(&mut *tx)
            .await?;
            let schema_id: i64 =
                sqlx::query_scalar("SELECT schema_id FROM ducklake_table WHERE table_id = $1")
                    .bind(table_id)
                    .fetch_one(&mut *tx)
                    .await?;
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;
            self.commit(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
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
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;
            let ours = TableChanges {
                deleted_from: !positional.is_empty(),
                deleted_inlined: !inlined.is_empty(),
                ..TableChanges::default()
            };
            let files = FileChanges::of_delete_entries(positional);
            check_table_conflicts(&mut tx, table_id, base_snapshot, ours, &files).await?;
            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let snapshot_id: i64 = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            let schema_version: i64 = sqlx::query_scalar(
                "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1",
            )
            .bind(self.catalog_id)
            .fetch_one(&mut *tx)
            .await?;
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
                .bind(schema_version.max(1))
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;

            for entry in positional {
                let target_live: Option<i64> = sqlx::query_scalar(
                    "SELECT data_file_id FROM ducklake_data_file
                     WHERE data_file_id = $1 AND end_snapshot IS NULL",
                )
                .bind(entry.data_file_id)
                .fetch_optional(&mut *tx)
                .await?;
                if target_live.is_none() {
                    return Err(crate::DuckLakeError::Conflict(format!(
                        "DELETE on data file {} could not commit: the file is no longer live \
                         since snapshot {base_snapshot}",
                        entry.data_file_id
                    )));
                }
                let current_previous: Option<i64> = sqlx::query_scalar(
                    "SELECT delete_file_id FROM ducklake_delete_file
                     WHERE data_file_id = $1 AND end_snapshot IS NULL",
                )
                .bind(entry.data_file_id)
                .fetch_optional(&mut *tx)
                .await?;
                if current_previous != entry.expected_prev_delete_file {
                    return Err(crate::DuckLakeError::Conflict(format!(
                        "DELETE on data file {} could not commit: its live delete file changed \
                         from {:?} to {current_previous:?} since snapshot {base_snapshot}",
                        entry.data_file_id, entry.expected_prev_delete_file
                    )));
                }
                if let Some(previous) = entry.expected_prev_delete_file {
                    sqlx::query(
                        "UPDATE ducklake_delete_file SET end_snapshot = $1
                         WHERE delete_file_id = $2 AND end_snapshot IS NULL",
                    )
                    .bind(snapshot_id)
                    .bind(previous)
                    .execute(&mut *tx)
                    .await?;
                }
                sqlx::query(
                    "INSERT INTO ducklake_delete_file
                         (data_file_id, table_id, path, path_is_relative, file_size_bytes,
                          footer_size, delete_count, begin_snapshot)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                )
                .bind(entry.data_file_id)
                .bind(table_id)
                .bind(&entry.delete.path)
                .bind(entry.delete.path_is_relative)
                .bind(entry.delete.file_size_bytes)
                .bind(entry.delete.footer_size)
                .bind(entry.delete.delete_count)
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;
            }

            apply_inlined_deletes_at_snapshot(
                &mut tx,
                table_id,
                snapshot_id,
                base_snapshot,
                inlined,
            )
            .await?;
            sqlx::query(
                "INSERT INTO ducklake_snapshot_changes (snapshot_id, changes_made)
                 VALUES ($1, $2)",
            )
            .bind(snapshot_id)
            .bind(table_storage_changes(
                table_id,
                None,
                !positional.is_empty(),
                !inlined.is_empty(),
            ))
            .execute(&mut *tx)
            .await?;
            let schema_id: i64 =
                sqlx::query_scalar("SELECT schema_id FROM ducklake_table WHERE table_id = $1")
                    .bind(table_id)
                    .fetch_one(&mut *tx)
                    .await?;
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;
            self.commit_networked(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
        })
    }

    fn commit_inlined_flush(
        &self,
        base_snapshot: i64,
        tables: &[InlinedFlushTable],
    ) -> Result<i64> {
        validate_inlined_flush(tables)?;
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            for table in tables {
                assert_table_not_in_other_catalog(self.catalog_id, table.table_id, &mut tx).await?;
            }
            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let snapshot_id: i64 = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            // A flush is not DDL: carry this catalog's schema_version forward.
            let prev_max: i64 = sqlx::query(
                "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1",
            )
            .bind(self.catalog_id)
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
                .bind(prev_max.max(1))
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;
            apply_inlined_flush_at_snapshot(
                &mut tx,
                snapshot_id,
                base_snapshot,
                tables,
                Some(self.catalog_id),
            )
            .await?;
            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &inlined_flush_changes(tables),
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            // advance_catalog_head MUST be the last write before commit.
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;
            self.commit_networked(tx).await?;
            Ok(snapshot_id)
        })
    }

    fn commit_compaction(
        &self,
        table_id: i64,
        base_snapshot: i64,
        sources: &[crate::metadata_writer::CompactionSourceFile],
        outputs: &[crate::metadata_writer::CompactionOutputFile],
        retirement: crate::metadata_writer::SourceRetirement,
    ) -> Result<CommitIds> {
        use crate::metadata_writer::SourceRetirement;
        if sources.is_empty() {
            return Err(crate::DuckLakeError::InvalidConfig(
                "commit_compaction requires at least one source file".to_string(),
            ));
        }
        self.block_on(async {
            // One atomic commit under the catalog lock. Mirrors
            // commit_positional_deletes' shape (allocate snapshot, carry
            // schema_version forward, fence + CAS), plus: schedule + retire the
            // sources (and their delete files), register the outputs, recompute
            // stats, record the change ledger, and advance_catalog_head LAST.
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_not_in_other_catalog(self.catalog_id, table_id, &mut tx).await?;
            let source_data_ids = sources
                .iter()
                .map(|source| source.data_file_id)
                .collect::<Vec<_>>();
            // Official's check: a drop of the table, or another transaction's
            // delete from, or compaction of, a source file refuses the
            // compaction; changes to other files of the table do not.
            check_table_conflicts(
                &mut tx,
                table_id,
                base_snapshot,
                TableChanges::compaction(),
                &FileChanges::of_compaction(sources),
            )
            .await?;

            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let snapshot_id: i64 = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            let prev_max: i64 = sqlx::query(
                "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1",
            )
            .bind(self.catalog_id)
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
                .bind(prev_max.max(1))
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;

            // Fence + compare-and-swap per source (see commit_compaction on the
            // SQLite writer for the rationale): abort — never resurrect rows —
            // if a source was retired or its live delete file changed since read.
            for src in sources {
                let target_live: Option<i64> = sqlx::query_scalar(
                    "SELECT data_file_id FROM ducklake_data_file
                     WHERE data_file_id = $1 AND table_id = $2 AND end_snapshot IS NULL",
                )
                .bind(src.data_file_id)
                .bind(table_id)
                .fetch_optional(&mut *tx)
                .await?;
                if target_live.is_none() {
                    return Err(crate::DuckLakeError::Conflict(format!(
                        "compaction of table {table_id} could not commit: source data file {} is \
                         no longer live (retired by a concurrent Replace/compaction since snapshot \
                         {base_snapshot}). Re-open the catalog at the latest snapshot and re-plan.",
                        src.data_file_id
                    )));
                }
                let current_delete: Option<i64> = sqlx::query_scalar(
                    "SELECT delete_file_id FROM ducklake_delete_file
                     WHERE data_file_id = $1 AND end_snapshot IS NULL",
                )
                .bind(src.data_file_id)
                .fetch_optional(&mut *tx)
                .await?;
                if current_delete != src.delete_file_id {
                    return Err(crate::DuckLakeError::Conflict(format!(
                        "compaction of table {table_id} could not commit: the live delete file of \
                         source data file {} changed from {:?} to {current_delete:?} since snapshot \
                         {base_snapshot} (a concurrent DELETE/UPDATE). Re-open the catalog at the \
                         latest snapshot and re-plan.",
                        src.data_file_id, src.delete_file_id
                    )));
                }
            }

            match retirement {
                SourceRetirement::Remove => {
                    // Merge: the partial output serves every snapshot the sources
                    // did, so schedule their physical files (resolving paths as the
                    // multicatalog expire path does) and REMOVE their catalog rows.
                    let legacy = legacy_owner_columns(&mut tx).await?;
                    let data_owned = data_file_owned_sql(legacy);
                    let dead_data = sqlx::query(AssertSqlSafe(format!(
                        "SELECT df.data_file_id, {COMPACTION_RESOLVED_PATH} AS resolved_path,
                                {COMPACTION_REL_FLAG} AS rel,
                                {data_owned} AS owned
                         FROM ducklake_data_file df
                         JOIN ducklake_table t ON t.table_id = df.table_id
                         JOIN ducklake_schema s ON s.schema_id = t.schema_id
                         WHERE df.data_file_id = ANY($1)"
                    )))
                    .bind(&source_data_ids)
                    .fetch_all(&mut *tx)
                    .await?;
                    schedule_compaction_files(&mut tx, self.catalog_id, dead_data).await?;

                    let delete_owned = delete_file_owned_sql(legacy);
                    let dead_del = sqlx::query(AssertSqlSafe(format!(
                        "SELECT df.delete_file_id, {COMPACTION_RESOLVED_PATH} AS resolved_path,
                                {COMPACTION_REL_FLAG} AS rel,
                                {delete_owned} AS owned
                         FROM ducklake_delete_file df
                         JOIN ducklake_table t ON t.table_id = df.table_id
                         JOIN ducklake_schema s ON s.schema_id = t.schema_id
                         WHERE df.data_file_id = ANY($1)"
                    )))
                    .bind(&source_data_ids)
                    .fetch_all(&mut *tx)
                    .await?;
                    schedule_compaction_files(&mut tx, self.catalog_id, dead_del).await?;

                    // Reference rows go with their file rows, while those still
                    // exist to name the delete files.
                    sqlx::query(
                        "DELETE FROM ducklake_catalog_delete_file_reference
                         WHERE delete_file_id IN (
                             SELECT delete_file_id FROM ducklake_delete_file
                             WHERE data_file_id = ANY($1))",
                    )
                    .bind(&source_data_ids)
                    .execute(&mut *tx)
                    .await?;
                    sqlx::query(
                        "DELETE FROM ducklake_catalog_data_file_reference
                         WHERE data_file_id = ANY($1)",
                    )
                    .bind(&source_data_ids)
                    .execute(&mut *tx)
                    .await?;
                    sqlx::query("DELETE FROM ducklake_delete_file WHERE data_file_id = ANY($1)")
                        .bind(&source_data_ids)
                        .execute(&mut *tx)
                        .await?;
                    sqlx::query("DELETE FROM ducklake_data_file WHERE data_file_id = ANY($1)")
                        .bind(&source_data_ids)
                        .execute(&mut *tx)
                        .await?;
                    // Hard-delete the removed sources' per-column stats too, as
                    // official DuckLake does on merge (otherwise they orphan).
                    sqlx::query(
                        "DELETE FROM ducklake_file_column_stats WHERE data_file_id = ANY($1)",
                    )
                    .bind(&source_data_ids)
                    .execute(&mut *tx)
                    .await?;
                    // Likewise the removed sources' per-file partition values
                    // (mirrors the SQLite compaction path).
                    sqlx::query(
                        "DELETE FROM ducklake_file_partition_value WHERE data_file_id = ANY($1)",
                    )
                    .bind(&source_data_ids)
                    .execute(&mut *tx)
                    .await?;
                },
                SourceRetirement::Retire => {
                    // Rewrite: the sources still serve time travel to pre-compaction
                    // snapshots, so retire them (end_snapshot) but do NOT schedule
                    // them; expire_snapshots reclaims them once their snapshots are
                    // gone.
                    sqlx::query(
                        "UPDATE ducklake_data_file SET end_snapshot = $1
                         WHERE data_file_id = ANY($2) AND end_snapshot IS NULL",
                    )
                    .bind(snapshot_id)
                    .bind(&source_data_ids)
                    .execute(&mut *tx)
                    .await?;
                    sqlx::query(
                        "UPDATE ducklake_delete_file SET end_snapshot = $1
                         WHERE data_file_id = ANY($2) AND end_snapshot IS NULL",
                    )
                    .bind(snapshot_id)
                    .bind(&source_data_ids)
                    .execute(&mut *tx)
                    .await?;
                },
            }

            // Register each rewritten output. begin_snapshot = the file's min
            // origin snapshot for a merged partial file (so historical reads see
            // it), else this compaction snapshot; row_id_start the carried range
            // of a rowid-adjacent merge, else NULL (rowids come from the
            // embedded column); partial_max marks a merged partial file.
            for out in outputs {
                let begin = out.begin_snapshot.unwrap_or(snapshot_id);
                let inserted = sqlx::query(
                    "INSERT INTO ducklake_data_file
                         (table_id, path, path_is_relative, file_size_bytes,
                          footer_size, record_count, row_id_start, begin_snapshot, partial_max)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) RETURNING data_file_id",
                )
                .bind(table_id)
                .bind(&out.file.path)
                .bind(out.file.path_is_relative)
                .bind(out.file.file_size_bytes)
                .bind(out.file.footer_size)
                .bind(out.file.record_count)
                .bind(crate::metadata_writer::carried_row_id_start(&out.file))
                .bind(begin)
                .bind(out.partial_max)
                .fetch_one(&mut *tx)
                .await?;
                // Persist the compacted file's harvested zone maps (same tx),
                // mirroring official DuckLake's stats-recording for outputs.
                let data_file_id: i64 = inserted.try_get(0)?;
                insert_file_column_stats(&mut tx, table_id, data_file_id, &out.file.column_stats)
                    .await?;
                // Carry the output's partition assignment over from its sources.
                // Every file in a compaction group shares one partition, so the
                // output belongs to exactly that partition; without this the
                // merged file drops out of its partition and partition-value
                // pruning is lost for good.
                insert_partition_metadata(&mut tx, table_id, data_file_id, &out.file).await?;
            }

            // `record_count` is left as it is, as official's compaction leaves
            // it, and next_row_id does not move (no new logical rows). The
            // table's size is read back from its live files, as official's is.
            sqlx::query(AssertSqlSafe(
                crate::metadata_writer::refresh_table_size_sql(table_id),
            ))
            .execute(&mut *tx)
            .await?;

            sqlx::query(
                "INSERT INTO ducklake_snapshot_changes (snapshot_id, changes_made, commit_message)
                 VALUES ($1, $2, $3)",
            )
            .bind(snapshot_id)
            .bind(crate::metadata_writer::compaction_change(
                retirement, table_id,
            ))
            .bind(Option::<String>::None)
            .execute(&mut *tx)
            .await?;

            let schema_id: i64 =
                sqlx::query_scalar("SELECT schema_id FROM ducklake_table WHERE table_id = $1")
                    .bind(table_id)
                    .fetch_one(&mut *tx)
                    .await?;

            // advance_catalog_head MUST be the last write before commit.
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;

            self.commit(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
        })
    }

    fn commit_truncate(
        &self,
        table_id: i64,
        _schema_name: &str,
        _table_name: &str,
        base_snapshot: i64,
    ) -> Result<u64> {
        self.block_on(async {
            // Metadata-only truncate in one snapshot under the catalog lock: end
            // every live data file and its live delete file, and advance the head
            // LAST. `ducklake_table_stats` is left as official's `DELETE` leaves it.
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;

            // No-op guard: nothing to truncate if the table has no live data file.
            // Return Ok(0) BEFORE allocating a snapshot, so a repeated
            // `DELETE FROM t` under a pinned snapshot does not create a
            // content-free snapshot. lock_catalog above already serializes, so
            // this read is stable.
            let has_live_data: Option<i64> = sqlx::query_scalar(
                "SELECT data_file_id FROM ducklake_data_file
                 WHERE table_id = $1 AND end_snapshot IS NULL LIMIT 1",
            )
            .bind(table_id)
            .fetch_optional(&mut *tx)
            .await?;
            let inlined_tables = inlined_tables(&mut tx, table_id).await?;
            let mut live_inlined = 0i64;
            for (table_name, system) in &inlined_tables {
                let sql = format!(
                    "SELECT COUNT(*)::BIGINT FROM {} WHERE {} IS NULL",
                    quote_ident(table_name),
                    system.end_snapshot,
                );
                live_inlined += sqlx::query_scalar::<_, i64>(AssertSqlSafe(sql))
                    .fetch_one(&mut *tx)
                    .await?;
            }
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
                FileChanges::truncated(
                    sqlx::query_scalar::<_, i64>(AssertSqlSafe(FileChanges::truncated_sql(
                        table_id,
                        base_snapshot,
                    )))
                    .fetch_all(&mut *tx)
                    .await?,
                )
            } else {
                FileChanges::default()
            };
            check_table_conflicts(&mut tx, table_id, base_snapshot, ours, &files).await?;

            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let snapshot_id: i64 = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            let prev_max: i64 = sqlx::query(
                "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1",
            )
            .bind(self.catalog_id)
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
                .bind(prev_max.max(1))
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;

            // Rows removed = gross record_count minus still-live delete counts,
            // computed BEFORE ending anything (so it matches what we retire).
            // SUM(bigint) is NUMERIC in Postgres; cast back to BIGINT for i64.
            let gross: Option<i64> = sqlx::query_scalar(
                "SELECT COALESCE(SUM(record_count), 0)::BIGINT FROM ducklake_data_file WHERE table_id = $1 AND end_snapshot IS NULL",
            )
            .bind(table_id)
            .fetch_optional(&mut *tx)
            .await?;
            let deleted: i64 = sqlx::query_scalar(
                "SELECT COALESCE(SUM(delete_count), 0)::BIGINT FROM ducklake_delete_file
                 WHERE table_id = $1 AND end_snapshot IS NULL",
            )
            .bind(table_id)
            .fetch_one(&mut *tx)
            .await?;
            let inlined_table = crate::metadata_provider::inlined_delete_table_name(table_id)?;
            let inlined_exists: bool = sqlx::query_scalar("SELECT to_regclass($1) IS NOT NULL")
                .bind(&inlined_table)
                .fetch_one(&mut *tx)
                .await?;
            let inlined_deleted: i64 = if inlined_exists {
                sqlx::query(AssertSqlSafe(format!(
                    "LOCK TABLE \"{inlined_table}\" IN SHARE MODE"
                )))
                .execute(&mut *tx)
                .await?;
                sqlx::query_scalar(AssertSqlSafe(format!(
                    "SELECT COUNT(*)::BIGINT FROM (
                       SELECT DISTINCT d.file_id, d.row_id
                       FROM \"{inlined_table}\" d
                       JOIN ducklake_data_file f ON f.data_file_id = d.file_id
                       WHERE f.table_id = $1 AND f.end_snapshot IS NULL
                         AND d.begin_snapshot <= $2
                     ) counted"
                )))
                .bind(table_id)
                .bind(snapshot_id)
                .fetch_one(&mut *tx)
                .await?
            } else {
                0
            };
            let live_rows =
                (gross.unwrap_or(0) + live_inlined - deleted - inlined_deleted).max(0) as u64;

            // The ended files leave the statistics as official's dropped files do.
            let (files, rows, bytes) =
                dropped_file_totals(&mut tx, table_id, "begin_snapshot >= $2", 0).await?;
            if files > 0 {
                apply_dropped_file_stats(&mut tx, table_id, rows, bytes).await?;
            }
            sqlx::query(
                "UPDATE ducklake_data_file SET end_snapshot = $1
                 WHERE table_id = $2 AND end_snapshot IS NULL",
            )
            .bind(snapshot_id)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;
            for (table_name, system) in inlined_tables {
                let sql = format!(
                    "UPDATE {} SET {end} = $1 WHERE {end} IS NULL",
                    quote_ident(&table_name),
                    end = system.end_snapshot,
                );
                sqlx::query(AssertSqlSafe(sql))
                    .bind(snapshot_id)
                    .execute(&mut *tx)
                    .await?;
            }
            sqlx::query(
                "UPDATE ducklake_delete_file SET end_snapshot = $1
                 WHERE table_id = $2 AND end_snapshot IS NULL",
            )
            .bind(snapshot_id)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;
            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &crate::metadata_writer::table_storage_changes(
                    table_id,
                    None,
                    ours.deleted_from,
                    ours.deleted_inlined,
                ),
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            // advance_catalog_head MUST be the last write before commit.
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;

            self.commit(tx).await?;
            Ok(live_rows)
        })
    }

    fn retire_appends_since(&self, table_id: i64, base_snapshot: i64) -> Result<Option<i64>> {
        self.block_on(async {
            // Metadata-only rollback of a pure-append delta, in one snapshot under
            // the catalog lock: end every live data file added after base_snapshot,
            // recompute the visible totals from the survivors, advance the head LAST.
            // next_row_id is preserved (rowids never reused).
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;

            // Purity guard — the ONLY change since base may be appended data files.
            // Checked before the no-op return so a delete-only / schema-only orphan
            // surfaces as Conflict instead of a silent no-op. A post-base delete
            // file, a base-era data file ended after base (replace/delete/update),
            // or any post-base column version (schema promotion / add) all mean a
            // non-append mutation we cannot faithfully revert with forward-only file
            // retirement — refuse so the caller keeps its read freeze.
            // A delete file rewritten after base begins at its earliest deletion,
            // which may precede base; its `partial_max` is its latest one.
            let impure_delete: Option<i64> = sqlx::query_scalar(
                "SELECT 1::BIGINT FROM ducklake_delete_file
                 WHERE table_id = $1 AND (begin_snapshot > $2 OR partial_max > $2) LIMIT 1",
            )
            .bind(table_id)
            .bind(base_snapshot)
            .fetch_optional(&mut *tx)
            .await?;
            // A base-era file ended since, or a live file holding rows of both
            // sides of base (a flush's file begins at its earliest row).
            let impure_ended: Option<i64> = sqlx::query_scalar(
                "SELECT 1::BIGINT FROM ducklake_data_file
                 WHERE table_id = $1 AND begin_snapshot <= $2
                   AND ((end_snapshot IS NOT NULL AND end_snapshot > $2)
                        OR (end_snapshot IS NULL AND partial_max > $2)) LIMIT 1",
            )
            .bind(table_id)
            .bind(base_snapshot)
            .fetch_optional(&mut *tx)
            .await?;
            let impure_column: Option<i64> = sqlx::query_scalar(
                "SELECT 1::BIGINT FROM ducklake_column
                 WHERE table_id = $1 AND (begin_snapshot > $2 OR end_snapshot > $2) LIMIT 1",
            )
            .bind(table_id)
            .bind(base_snapshot)
            .fetch_optional(&mut *tx)
            .await?;
            // Inlined rows: a row ended after base is a deletion (or an update's
            // old version), as is any inlined deletion of a Parquet row.
            let has_registry: bool = sqlx::query_scalar(
                "SELECT to_regclass('ducklake_inlined_data_tables') IS NOT NULL",
            )
            .fetch_one(&mut *tx)
            .await?;
            let inlined = if has_registry {
                inlined_tables(&mut tx, table_id).await?
            } else {
                Vec::new()
            };
            let mut impure_inlined = false;
            for (name, system) in &inlined {
                let ended: Option<i64> = sqlx::query_scalar(AssertSqlSafe(format!(
                    "SELECT 1::BIGINT FROM {} WHERE {} > $1 LIMIT 1",
                    quote_ident(name),
                    system.end_snapshot,
                )))
                .bind(base_snapshot)
                .fetch_optional(&mut *tx)
                .await?;
                impure_inlined |= ended.is_some();
            }
            let inlined_deletes = crate::metadata_provider::inlined_delete_table_name(table_id)?;
            let has_inlined_deletes: bool =
                sqlx::query_scalar("SELECT to_regclass($1) IS NOT NULL")
                    .bind(quote_ident(&inlined_deletes))
                    .fetch_one(&mut *tx)
                    .await?;
            if has_inlined_deletes {
                let deleted: Option<i64> = sqlx::query_scalar(AssertSqlSafe(format!(
                    "SELECT 1::BIGINT FROM {} WHERE begin_snapshot > $1 LIMIT 1",
                    quote_ident(&inlined_deletes),
                )))
                .bind(base_snapshot)
                .fetch_optional(&mut *tx)
                .await?;
                impure_inlined |= deleted.is_some();
            }
            if impure_delete.is_some()
                || impure_ended.is_some()
                || impure_column.is_some()
                || impure_inlined
            {
                return Err(crate::DuckLakeError::Conflict(format!(
                    "table {table_id}: changes since snapshot {base_snapshot} are not a pure \
                     append (delete/replace/update or schema change present); refusing to retire"
                )));
            }

            // Appended files to retire (live, begin_snapshot > base). No-op → None
            // BEFORE allocating a snapshot, so repeated reconcile calls on a clean
            // table never mint a content-free snapshot.
            let appended_rows: Option<i64> = sqlx::query_scalar(
                "SELECT SUM(record_count)::BIGINT FROM ducklake_data_file
                 WHERE table_id = $1 AND end_snapshot IS NULL AND begin_snapshot > $2",
            )
            .bind(table_id)
            .bind(base_snapshot)
            .fetch_one(&mut *tx)
            .await?;
            let mut appended_inlined = 0_i64;
            for (name, system) in &inlined {
                appended_inlined += sqlx::query_scalar::<_, i64>(AssertSqlSafe(format!(
                    "SELECT COUNT(*) FROM {} WHERE {} > $1 AND {} IS NULL",
                    quote_ident(name),
                    system.begin_snapshot,
                    system.end_snapshot,
                )))
                .bind(base_snapshot)
                .fetch_one(&mut *tx)
                .await?;
            }
            if appended_rows.is_none() && appended_inlined == 0 {
                return Ok(None);
            }

            crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
            let snapshot_id: i64 = sqlx::query(
                "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                 VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
            )
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            let prev_max: i64 = sqlx::query(
                "SELECT COALESCE(MAX(s.schema_version), 0) FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1",
            )
            .bind(self.catalog_id)
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;
            sqlx::query("UPDATE ducklake_snapshot SET schema_version = $1 WHERE snapshot_id = $2")
                .bind(prev_max.max(1))
                .bind(snapshot_id)
                .execute(&mut *tx)
                .await?;

            // Retire the appended files and inlined rows (the purity guard above
            // rejected any deletion since base, so there is no delete to end).
            // The retired files leave the statistics as official's dropped
            // files do; retired inlined rows leave them as they are.
            if appended_rows.is_some() {
                let (_, rows, bytes) =
                    dropped_file_totals(&mut tx, table_id, "begin_snapshot > $2", base_snapshot)
                        .await?;
                apply_dropped_file_stats(&mut tx, table_id, rows, bytes).await?;
            }
            sqlx::query(
                "UPDATE ducklake_data_file SET end_snapshot = $1
                 WHERE table_id = $2 AND end_snapshot IS NULL AND begin_snapshot > $3",
            )
            .bind(snapshot_id)
            .bind(table_id)
            .bind(base_snapshot)
            .execute(&mut *tx)
            .await?;

            for (name, system) in &inlined {
                sqlx::query(AssertSqlSafe(format!(
                    "UPDATE {} SET {} = $1 WHERE {} > $2 AND {} IS NULL",
                    quote_ident(name),
                    system.end_snapshot,
                    system.begin_snapshot,
                    system.end_snapshot,
                )))
                .bind(snapshot_id)
                .bind(base_snapshot)
                .execute(&mut *tx)
                .await?;
            }

            // next_row_id is not touched.

            let changes_made = match (appended_rows.is_some(), appended_inlined > 0) {
                (true, true) => format!("deleted_from_table:{table_id},inlined_delete:{table_id}"),
                (false, true) => format!("inlined_delete:{table_id}"),
                _ => format!("deleted_from_table:{table_id}"),
            };
            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &changes_made,
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            // advance_catalog_head MUST be the last write before commit.
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;

            self.commit(tx).await?;
            Ok(Some(snapshot_id))
        })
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
        self.block_on(async {
            // Fileless commit point (CREATE TABLE, zero-row Replace). Same atomic
            // model as register_data_file minus the data-file insert: write all
            // metadata via finalize_snapshot, then advance the head LAST.
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_not_in_other_catalog(self.catalog_id, table_id, &mut tx).await?;

            let (snapshot_id, schema_id, table_id) = finalize_snapshot(
                self.catalog_id,
                schema_name,
                table_name,
                table_id,
                columns,
                column_ids,
                mode,
                base_snapshot,
                &mut tx,
            )
            .await?;

            let replaced_existing_data = replaced_storage(&mut tx, table_id, snapshot_id).await?;
            let changes_made = table_write_changes(table_id, mode, false, replaced_existing_data);
            record_snapshot_changes(
                &mut tx,
                snapshot_id,
                &changes_made,
                &SnapshotCommitMetadata::default(),
            )
            .await?;
            advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;

            self.commit(tx).await?;
            Ok(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            })
        })
    }

    fn end_table_files(&self, table_id: i64, snapshot_id: i64) -> Result<u64> {
        // End-snapshotting every visible file lowers the table's statistics
        // as official's dropped files do. `next_row_id` is deliberately NOT
        // reset: rowids must stay monotonic across the table's lifetime so
        // historical snapshots still resolve uniquely.
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;
            assert_table_in_catalog(self.catalog_id, table_id, &mut tx).await?;

            let (files, rows, bytes) =
                dropped_file_totals(&mut tx, table_id, "begin_snapshot >= $2", 0).await?;
            if files > 0 {
                apply_dropped_file_stats(&mut tx, table_id, rows, bytes).await?;
            }

            let result = sqlx::query(
                "UPDATE ducklake_data_file SET end_snapshot = $1
                 WHERE table_id = $2 AND end_snapshot IS NULL",
            )
            .bind(snapshot_id)
            .bind(table_id)
            .execute(&mut *tx)
            .await?;
            let n = result.rows_affected();

            self.commit(tx).await?;
            Ok(n)
        })
    }

    fn get_data_path(&self) -> Result<String> {
        self.block_on(async {
            let path: Option<String> =
                sqlx::query_scalar("SELECT data_path FROM ducklake_catalog WHERE catalog_id = $1")
                    .bind(self.catalog_id)
                    .fetch_one(&self.pool)
                    .await?;

            path.ok_or_else(|| {
                crate::error::DuckLakeError::InvalidConfig(
                    "Missing required catalog metadata: 'data_path' not configured.".to_string(),
                )
            })
        })
    }

    fn get_table_column_nullability(
        &self,
        schema_name: &str,
        table_name: &str,
    ) -> Result<Option<Vec<(String, bool)>>> {
        self.block_on(async {
            let rows = sqlx::query(
                "SELECT c.column_name, c.nulls_allowed
                 FROM ducklake_column c
                 JOIN ducklake_table t ON t.table_id = c.table_id
                 JOIN ducklake_schema s ON s.schema_id = t.schema_id
                 JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
                 WHERE m.catalog_id = $1 AND s.schema_name = $2 AND s.end_snapshot IS NULL
                   AND t.table_name = $3 AND t.end_snapshot IS NULL
                   AND c.end_snapshot IS NULL AND c.parent_column IS NULL
                 ORDER BY c.column_order",
            )
            .bind(self.catalog_id)
            .bind(schema_name)
            .bind(table_name)
            .fetch_all(&self.pool)
            .await?;
            if rows.is_empty() {
                return Ok(None);
            }
            rows.into_iter()
                .map(|row| {
                    let name: String = row.try_get(0)?;
                    let nullable = row.try_get::<Option<bool>, _>(1)?.unwrap_or(true);
                    Ok((name, nullable))
                })
                .collect::<std::result::Result<Vec<_>, sqlx::Error>>()
                .map(Some)
                .map_err(Into::into)
        })
    }

    fn set_data_path(&self, path: &str) -> Result<()> {
        self.block_on(async {
            let mut tx = self.pool.begin().await?;
            lock_catalog(self.catalog_id, self.lock_timeout_ms, &mut tx).await?;

            let existing: Option<String> =
                sqlx::query("SELECT data_path FROM ducklake_catalog WHERE catalog_id = $1")
                    .bind(self.catalog_id)
                    .fetch_optional(&mut *tx)
                    .await?
                    .map(|r| r.try_get(0))
                    .transpose()?
                    .flatten();

            match existing {
                Some(cur) if cur == path => {
                    self.commit(tx).await?;
                    return Ok(());
                },
                Some(cur) => {
                    return Err(crate::error::DuckLakeError::InvalidConfig(format!(
                        "data_path for catalog_id {} already set to {:?}, refusing to overwrite with {:?}",
                        self.catalog_id, cur, path
                    )));
                },
                None => {},
            }

            sqlx::query("UPDATE ducklake_catalog SET data_path = $1 WHERE catalog_id = $2")
                .bind(path)
                .bind(self.catalog_id)
                .execute(&mut *tx)
                .await?;

            self.commit(tx).await?;
            Ok(())
        })
    }

    fn initialize_schema(&self) -> Result<()> {
        self.block_on(initialize_multicatalog_layout(&self.pool))
    }

    #[tracing::instrument(
        name = "ducklake.begin_write_transaction",
        level = "info",
        skip_all,
        fields(schema_name, table_name, columns = columns.len())
    )]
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
        let catalog_id = self.catalog_id;
        let lock_timeout_ms = self.lock_timeout_ms;
        self.block_on(async {
            // RESERVE ONLY: this transaction inserts NOTHING into ducklake_snapshot
            // / ducklake_schema / ducklake_table / ducklake_column /
            // ducklake_schema_versions / either map table. All of that is written
            // atomically at the commit point (register_data_file /
            // publish_snapshot → finalize_snapshot) and assigned a commit-ordered
            // snapshot id there, so no metadata row is ever readable before its
            // write has published. Here we only reserve ids from the IDENTITY
            // sequences (gaps are fine) and capture the conflict base.
            //
            // The catalog FOR UPDATE lock is held so the existing-column read and
            // the id-reuse map are consistent and the returned field-ids are
            // stable; it is released at tx.commit (which commits only the
            // non-transactional sequence advances).
            let mut tx = self.pool.begin().await?;
            lock_catalog(catalog_id, lock_timeout_ms, &mut tx).await?;

            // Look up (do NOT create) the live schema; reserve a fresh id if
            // absent. setup.schema_id is informational (no caller bakes it into a
            // file — the parquet path encodes the catalog id, not the schema id),
            // so for a brand-new schema this reserved id is NOT the committed id:
            // finalize_snapshot re-derives/reserves the schema id at the commit.
            // The reservation here keeps setup.schema_id distinct & non-zero across
            // concurrent new schemas (sequence gaps from the unused reservation are
            // expected and harmless).
            let schema_id: i64 = {
                let existing = sqlx::query(
                    "SELECT s.schema_id FROM ducklake_schema s
                     JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
                     WHERE m.catalog_id = $1 AND s.schema_name = $2 AND s.end_snapshot IS NULL",
                )
                .bind(catalog_id)
                .bind(schema_name)
                .fetch_optional(&mut *tx)
                .await?;
                match existing {
                    Some(row) => row.try_get(0)?,
                    None => reserve_ids("ducklake_schema", "schema_id", 1, &mut tx).await?[0],
                }
            };

            // Look up (do NOT create) the live table; reserve an id if absent. The
            // reserved id IS used (threaded to finalize as table_id_hint).
            let table_id: i64 = {
                let existing = sqlx::query(
                    "SELECT table_id FROM ducklake_table
                     WHERE schema_id = $1 AND table_name = $2 AND end_snapshot IS NULL",
                )
                .bind(schema_id)
                .bind(table_name)
                .fetch_optional(&mut *tx)
                .await?;
                if let Some(row) = existing {
                    row.try_get(0)?
                } else {
                    reserve_ids("ducklake_table", "table_id", 1, &mut tx).await?[0]
                }
            };

            // Read existing columns (name, type, nullable, id) to drive (a) the
            // Append schema-evolution check and (b) id reuse: an unchanged column
            // keeps its column_id (== parquet field_id), so an already-written
            // file's field-ids stay valid.
            let rows = sqlx::query(
                "SELECT column_name, column_type, column_id, parent_column
                 FROM ducklake_column
                 WHERE table_id = $1 AND end_snapshot IS NULL
                 ORDER BY column_order",
            )
            .bind(table_id)
            .fetch_all(&mut *tx)
            .await?;
            let mut existing_catalog_columns = Vec::with_capacity(rows.len());
            for row in rows {
                let name: String = row.try_get(0)?;
                let ducklake_type: String = row.try_get(1)?;
                let column_id: i64 = row.try_get(2)?;
                let parent_column: Option<i64> = row.try_get(3)?;
                existing_catalog_columns.push(ExistingCatalogColumn {
                    column_id,
                    name,
                    ducklake_type,
                    parent_column,
                });
            }

            let catalog_columns = catalog_column_defs(columns)?;
            let fresh_ids = reserve_ids(
                "ducklake_column",
                "column_id",
                catalog_columns.len() as i64,
                &mut tx,
            )
            .await?;
            let field_ids =
                assign_column_ids(&catalog_columns, &existing_catalog_columns, &fresh_ids)?;

            // Data-write policy (§5, same rules as the SQLite writer): a data write
            // — Replace OR Append — must NOT change a column's type. A type change is
            // schema evolution and must go through `promote_column_type`, never a data
            // write; silently keeping the old catalog type (the "C" bug) corrupts
            // reads. Canonical comparison (`int64` ≡ `bigint`) so an alias-only
            // restatement is a no-op. Append additionally requires a genuinely new
            // column to be nullable (a Replace overwrites every row, so a new
            // non-nullable column is fine there).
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

            // Reserve N column ids, then compute the final per-column ids. These
            // are baked into the staged parquet's field_id metadata, so they must
            // equal what finalize_snapshot inserts at commit.
            //
            // Mode-independent (matching the SQLite writer): REUSE the existing id
            // for a column whose NAME already exists, consume a freshly-reserved id
            // only for a genuinely-new column. Stable ids are required for BOTH
            // modes — a concurrent in-flight Append bakes the kept columns' ids into
            // its parquet, so a Replace must NOT re-mint them (re-minting would make
            // that Append's rows read back as all-NULL). The Replace conflict check
            // does not rely on a column re-mint: a data Replace leaves a new data
            // file (begin > base) and a schema-changing Replace ends/inserts the
            // changed columns (begin/end > base); a fileless same-schema Replace
            // leaves no trace and resolves last-writer-wins, exactly like SQLite.
            // base = catalog head observed at begin. The Replace commit aborts if
            // any file/column of the table moved past it (a concurrent writer
            // committed a newer generation). Snapshot ids are commit-ordered, so
            // this scalar head is an exact conflict base.
            let base_snapshot_id: i64 = sqlx::query(
                "SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_catalog_snapshot_map
                 WHERE catalog_id = $1",
            )
            .bind(catalog_id)
            .fetch_one(&mut *tx)
            .await?
            .try_get(0)?;

            // Commit the (sequence-only) reservation transaction.
            self.commit(tx).await?;

            Ok(WriteSetupResult {
                // snapshot_id is vestigial here (like SQLite's): the real id is
                // assigned at the commit by finalize_snapshot.
                snapshot_id: 0,
                base_snapshot_id,
                schema_id,
                table_id,
                column_ids: top_level_column_ids(&catalog_columns, &field_ids)?,
                field_ids,
            })
        })
    }

    fn catalog_id(&self) -> Option<i64> {
        Some(self.catalog_id)
    }

    /// Multicatalog Postgres implements the atomic append-with-deletes commit,
    /// so it supports row-level `UPDATE`.
    fn supports_update(&self) -> bool {
        true
    }

    fn supports_inlined_row_mutations(&self) -> bool {
        true
    }
}

async fn enforce_inline_partition_fence(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    table_id: i64,
    base_snapshot: i64,
) -> Result<()> {
    let changed: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ducklake_partition_info WHERE table_id = $1 AND (begin_snapshot > $2 OR end_snapshot > $2)")
        .bind(table_id)
        .bind(base_snapshot)
        .fetch_one(&mut **tx).await?;
    if changed != 0 {
        return Err(crate::DuckLakeError::Conflict(format!(
            "partition spec for table {table_id} changed during inline write; retry the write"
        )));
    }
    Ok(())
}

/// [`MetadataWriter::commit_multi_table`]'s checks of its stages.
fn validate_multi_table_stages(writes: &[StagedTableWrite]) -> Result<()> {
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
    Ok(())
}

/// A snapshot id of a [`PostgresMetadataWriter`]'s catalog, drawn in `tx`
/// while it holds the catalog lock.
struct PostgresReservedSnapshot<'a> {
    writer: &'a PostgresMetadataWriter,
    /// `None` once committed.
    tx: Option<sqlx::Transaction<'static, Postgres>>,
    snapshot_id: i64,
}

impl crate::metadata_writer::ReservedCommitSnapshot for PostgresReservedSnapshot<'_> {
    fn snapshot_id(&self) -> i64 {
        self.snapshot_id
    }

    fn commit(
        mut self: Box<Self>,
        writes: &[StagedTableWrite],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<MultiTableCommit> {
        validate_multi_table_stages(writes)?;
        let tx = self.tx.take().ok_or_else(|| {
            crate::DuckLakeError::Internal("reserved snapshot committed twice".to_string())
        })?;
        let writer = self.writer;
        let snapshot_id = self.snapshot_id;
        writer.block_on(writer.commit_multi_table_locked(
            tx,
            Some(snapshot_id),
            writes,
            commit_metadata,
            expected_base_snapshot_id,
        ))
    }
}

impl Drop for PostgresReservedSnapshot<'_> {
    fn drop(&mut self) {
        // Roll back on the catalog runtime, which owns the connection: a
        // pooled connection dropped outside a runtime cannot return to its
        // pool.
        if let Some(tx) = self.tx.take() {
            crate::metadata_provider::block_on(async move {
                if let Err(error) = tx.rollback().await {
                    tracing::warn!(%error, "failed to roll back a reserved commit snapshot");
                }
            });
        }
    }
}

impl PostgresMetadataWriter {
    /// [`MetadataWriter::commit_multi_table`] in `tx`, which holds the catalog
    /// lock, at `reserved` when given (drawn under that lock), else at the
    /// next id of the snapshot sequence.
    async fn commit_multi_table_locked(
        &self,
        mut tx: sqlx::Transaction<'static, Postgres>,
        reserved: Option<i64>,
        writes: &[StagedTableWrite],
        commit_metadata: &SnapshotCommitMetadata,
        expected_base_snapshot_id: Option<i64>,
    ) -> Result<MultiTableCommit> {
        for write in writes {
            // Official checks its conflicts first.
            check_staged_conflicts(&mut tx, write, None).await?;
            validate_staged_table(&mut tx, write).await?;
            assert_table_not_in_other_catalog(self.catalog_id, write.table_id, &mut tx).await?;
            validate_row_mutation_stage(write)?;
        }
        if let Some(expected) = expected_base_snapshot_id {
            for write in writes {
                detect_replace_conflict(
                    write.table_id,
                    expected,
                    ConflictScope::of(write),
                    &mut tx,
                )
                .await?;
                detect_created_table_conflict(&mut tx, write.table_id, expected).await?;
            }
        }
        let mut had_live_data = Vec::with_capacity(writes.len());
        for write in writes {
            let files: bool = sqlx::query_scalar(
                "SELECT EXISTS(
                     SELECT 1 FROM ducklake_data_file
                     WHERE table_id = $1 AND end_snapshot IS NULL
                 )",
            )
            .bind(write.table_id)
            .fetch_one(&mut *tx)
            .await?;
            let mut inline_rows = 0i64;
            for (table_name, system) in inlined_tables(&mut tx, write.table_id).await? {
                let sql = format!(
                    "SELECT COUNT(*)::BIGINT FROM {} WHERE {} IS NULL",
                    quote_ident(&table_name),
                    system.end_snapshot,
                );
                inline_rows += sqlx::query_scalar::<_, i64>(AssertSqlSafe(sql))
                    .fetch_one(&mut *tx)
                    .await?;
            }
            had_live_data.push((files, inline_rows > 0));
        }
        crate::metadata_writer_postgres::utc_snapshot_time(&mut tx).await?;
        let snapshot_id: i64 = match reserved {
            None => {
                sqlx::query_scalar(
                    "INSERT INTO ducklake_snapshot (snapshot_time, schema_version)
                     VALUES (clock_timestamp(), 0) RETURNING snapshot_id",
                )
                .fetch_one(&mut *tx)
                .await?
            },
            // A reservation's transaction began before the caller wrote its
            // files: `clock_timestamp()` times the snapshot when it commits.
            Some(reserved) => {
                sqlx::query_scalar(
                    "INSERT INTO ducklake_snapshot (snapshot_id, snapshot_time, schema_version)
                     OVERRIDING SYSTEM VALUE VALUES ($1, clock_timestamp(), 0)
                     RETURNING snapshot_id",
                )
                .bind(reserved)
                .fetch_one(&mut *tx)
                .await?
            },
        };
        let mut schema_version = 0;
        let mut schema_changed = false;
        let mut committed_writes = Vec::with_capacity(writes.len());
        let mut tables = Vec::with_capacity(writes.len());
        for write in writes {
            let (schema_id, table_id) = finalize_table_snapshot(
                self.catalog_id,
                snapshot_id,
                &mut schema_version,
                &mut schema_changed,
                &write.schema_name,
                &write.table_name,
                write.table_id,
                &write.columns,
                &write.column_ids,
                write.mode,
                write.base_snapshot_id,
                write.inserts_rows(),
                &mut tx,
            )
            .await?;
            let mut committed_write = write.clone();
            committed_write.table_id = table_id;
            committed_writes.push(committed_write);
            tables.push(CommitIds {
                snapshot_id,
                schema_id,
                table_id,
            });
        }

        for (write, (had_files, had_inlined_rows)) in committed_writes.iter().zip(had_live_data) {
            apply_dropped_data_file_stats(&mut tx, write.table_id, &write.dropped_files).await?;
            // Files commit before inlined rows, so inlined rows draw their row
            // ids after every file's, as official's commit assigns them.
            if let StagedTableData::Files(files) = &write.data {
                commit_files_at_snapshot(&mut tx, snapshot_id, write, files).await?;
            }
            if !write.inserted_files.is_empty() {
                commit_files_at_snapshot(&mut tx, snapshot_id, write, &write.inserted_files)
                    .await?;
            }
            if let StagedTableData::Inlined(batches) = &write.data {
                commit_inlined_at_snapshot(
                    &mut tx,
                    Some(self.catalog_id),
                    snapshot_id,
                    write,
                    batches,
                )
                .await?;
            }
            apply_positional_deletes_at_snapshot(
                &mut tx,
                write.table_id,
                snapshot_id,
                write.base_snapshot_id,
                &write.positional_deletes,
            )
            .await?;
            apply_inlined_deletes_at_snapshot(
                &mut tx,
                write.table_id,
                snapshot_id,
                write.base_snapshot_id,
                &write.inlined_deletes,
            )
            .await?;
            apply_row_mutation_at_snapshot(&mut tx, snapshot_id, write, Some(self.catalog_id))
                .await?;
            let changes_made = staged_table_write_changes(write, had_files, had_inlined_rows);
            record_snapshot_changes(&mut tx, snapshot_id, &changes_made, commit_metadata).await?;
        }
        advance_catalog_head(self.catalog_id, snapshot_id, &mut tx).await?;
        self.commit_networked(tx).await?;
        Ok(MultiTableCommit {
            snapshot_id,
            tables,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{inlined_postgres_type, push_inlined_postgres_value};
    use crate::metadata_writer::{ColumnDef, columns_differ};
    use arrow::array::types::IntervalMonthDayNano;
    use arrow::array::{Array, FixedSizeBinaryArray, IntervalMonthDayNanoArray, UInt64Array};
    use arrow::datatypes::{DataType, Field, IntervalUnit};
    use sqlx::{Postgres, QueryBuilder};
    use std::sync::Arc;

    #[test]
    fn postgres_inlined_types_follow_ducklake_encodings() {
        assert_eq!(inlined_postgres_type(&DataType::Int8, "int8"), "SMALLINT");
        assert_eq!(inlined_postgres_type(&DataType::UInt32, "uint32"), "BIGINT");
        assert_eq!(
            inlined_postgres_type(&DataType::UInt64, "uint64"),
            "VARCHAR"
        );
        assert_eq!(inlined_postgres_type(&DataType::Utf8, "varchar"), "BYTEA");
        assert_eq!(
            inlined_postgres_type(&DataType::FixedSizeBinary(16), "uuid"),
            "UUID"
        );
        assert_eq!(
            inlined_postgres_type(&DataType::FixedSizeBinary(16), "fixed_size_binary(16)"),
            "BYTEA"
        );
        assert_eq!(
            inlined_postgres_type(&DataType::FixedSizeBinary(32), "fixed_size_binary(32)"),
            "BYTEA"
        );
        assert_eq!(inlined_postgres_type(&DataType::Date32, "date"), "VARCHAR");
        assert_eq!(
            inlined_postgres_type(
                &DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
                "timestamp_ns",
            ),
            "VARCHAR"
        );
        assert_eq!(
            inlined_postgres_type(
                &DataType::List(Arc::new(Field::new("item", DataType::Int32, true,))),
                "list"
            ),
            "VARCHAR"
        );
    }

    #[test]
    fn postgres_uint64_inline_insert_casts_the_parameter() {
        let values = UInt64Array::from(vec![u64::MAX]);
        let mut query = QueryBuilder::<Postgres>::new("VALUES (");
        push_inlined_postgres_value(&mut query, &values, 0, "VARCHAR").unwrap();
        query.push(')');

        assert_eq!(query.sql(), "VALUES (CAST($1 AS VARCHAR))");
    }

    #[test]
    fn postgres_rejects_submicrosecond_interval_inlining() {
        let values = IntervalMonthDayNanoArray::from(vec![IntervalMonthDayNano::new(0, 0, 1)]);
        let mut query = QueryBuilder::<Postgres>::new("VALUES (");
        let error = push_inlined_postgres_value(&mut query, &values, 0, "INTERVAL").unwrap_err();

        assert!(matches!(error, crate::DuckLakeError::Unsupported(_)));
        assert!(error.to_string().contains("sub-microsecond"));
        assert_eq!(
            values.data_type(),
            &DataType::Interval(IntervalUnit::MonthDayNano)
        );
    }

    #[test]
    fn postgres_non_uuid_fixed_16_binds_raw_bytes() {
        let bytes = [0x00_u8, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07];
        let bytes = [bytes.as_slice(), bytes.as_slice()].concat();
        let values = FixedSizeBinaryArray::try_from_iter([bytes.as_slice()].into_iter()).unwrap();
        let mut query = QueryBuilder::<Postgres>::new("VALUES (");
        push_inlined_postgres_value(&mut query, &values, 0, "BYTEA").unwrap();
        query.push(')');

        assert_eq!(query.sql(), "VALUES ($1)");
        assert_eq!(
            inlined_postgres_type(values.data_type(), "fixed_size_binary(16)"),
            "BYTEA"
        );
    }

    #[test]
    fn test_columns_differ_identical() {
        let existing =
            vec![("id".into(), "int64".into(), false), ("name".into(), "varchar".into(), true)];
        let proposed = vec![
            ColumnDef::new("id", "int64", false).unwrap(),
            ColumnDef::new("name", "varchar", true).unwrap(),
        ];
        assert!(!columns_differ(&existing, &proposed));
    }

    #[test]
    fn test_columns_differ_added_column() {
        let existing = vec![("id".into(), "int64".into(), false)];
        let proposed = vec![
            ColumnDef::new("id", "int64", false).unwrap(),
            ColumnDef::new("name", "varchar", true).unwrap(),
        ];
        assert!(columns_differ(&existing, &proposed));
    }

    #[test]
    fn test_columns_differ_renamed_column() {
        let existing = vec![("id".into(), "int64".into(), false)];
        let proposed = vec![ColumnDef::new("user_id", "int64", false).unwrap()];
        assert!(columns_differ(&existing, &proposed));
    }

    #[test]
    fn test_columns_differ_type_change() {
        let existing = vec![("id".into(), "int32".into(), false)];
        let proposed = vec![ColumnDef::new("id", "varchar", false).unwrap()];
        assert!(columns_differ(&existing, &proposed));
    }

    #[test]
    fn test_columns_differ_forward_widening_is_a_change() {
        // existing int32 -> proposed int64 is a forward widening. Since #149 this
        // is NOT "the same column": on a data write it's rejected at begin-time
        // (widenings must go through promote_column_type), and if it reaches
        // columns_differ it must classify as DDL. Only the benign promote-race
        // direction below is treated as same-type.
        let existing = vec![("id".into(), "int32".into(), false)];
        let proposed = vec![ColumnDef::new("id", "int64", false).unwrap()];
        assert!(columns_differ(&existing, &proposed));
    }

    #[test]
    fn test_columns_differ_benign_promote_race_is_not_ddl() {
        // The Append-vs-promote race: the committed column was already widened to
        // int64 by a concurrent promote, while this write staged the narrower
        // int32 (which passed the begin-time reject against the type AT BEGIN).
        // The staged int32 losslessly widens to the committed int64 and is served
        // via cast-on-read, so it is NOT a schema change and must not bump
        // schema_version.
        let existing = vec![("id".into(), "int64".into(), false)];
        let proposed = vec![ColumnDef::new("id", "int32", false).unwrap()];
        assert!(!columns_differ(&existing, &proposed));
    }

    #[test]
    fn test_columns_differ_nullability_change() {
        let existing = vec![("id".into(), "int64".into(), false)];
        let proposed = vec![ColumnDef::new("id", "int64", true).unwrap()];
        assert!(columns_differ(&existing, &proposed));
    }

    #[test]
    fn test_columns_differ_alias_canonical() {
        // bigint and int64 normalize to the same canonical type.
        let existing = vec![("id".into(), "bigint".into(), false)];
        let proposed = vec![ColumnDef::new("id", "int64", false).unwrap()];
        assert!(!columns_differ(&existing, &proposed));
    }
}
