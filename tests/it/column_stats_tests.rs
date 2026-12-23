//! End-to-end validation of the write-side column-statistics pipeline: write
//! real Parquet through the crate, then read `ducklake_file_column_stats` /
//! `ducklake_table_column_stats` back out of the SQLite catalog and assert the
//! stored values are byte-identical to DuckDB's canonical encodings.
//!
//! This exercises the whole chain — Parquet footer harvest
//! (`stats_collect`) → DuckDB-canonical encoding (`stats_encode`) → per-backend
//! persistence — that the in-crate unit tests only cover in pieces.
#![cfg(feature = "write-sqlite")]
// 3.14 etc. below are deliberate float test data, not approximations of π.
#![allow(clippy::approx_constant)]

use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow::array::{
    ArrayRef, BooleanArray, Date32Array, Decimal128Array, FixedSizeBinaryArray, Float64Array,
    Int32Array, Int64Array, StringArray, TimestampMicrosecondArray,
};
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use arrow::record_batch::RecordBatch;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, lit};
use datafusion::prelude::SessionContext;
use datafusion_ducklake::stats_filter::lower_predicate;
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeTableWriter, MetadataProvider, MetadataWriter, SqliteMetadataProvider,
    SqliteMetadataWriter,
};
use object_store::local::LocalFileSystem;
use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
use sqlx::{AssertSqlSafe, ConnectOptions, Row, SqlitePool};
use tempfile::TempDir;
use tracing::field::{Field as EventField, Visit};
use tracing::span;

/// (min_value, max_value, null_count, value_count) per column, ordered by
/// column_id (i.e. by declared column order).
type FileStatRow = (Option<String>, Option<String>, Option<i64>, Option<i64>);

#[tokio::test(flavor = "multi_thread")]
async fn crate_write_produces_duckdb_canonical_column_stats() {
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("stats.db");
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();

    let conn_str = format!("sqlite:{}?mode=rwc", db_path.display());
    let writer = SqliteMetadataWriter::new_with_init(&conn_str)
        .await
        .unwrap()
        .with_data_inlining_row_limit(0);
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();

    // id: 1..3 (no nulls); name: Alice/Bob/NULL; d: 2020-01-01/-05/-03 (day
    // numbers since the epoch: 18262 = 2020-01-01, 18266 = 2020-01-05).
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("d", DataType::Date32, true),
        Field::new(
            "tsz",
            DataType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into())),
            false,
        ),
        Field::new("object_uuid", DataType::FixedSizeBinary(16), true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec![Some("Alice"), Some("Bob"), None])),
            Arc::new(Date32Array::from(vec![
                Some(18262),
                Some(18266),
                Some(18264),
            ])),
            Arc::new(
                TimestampMicrosecondArray::from(vec![
                    -876_544,
                    1_705_321_800_123_456,
                    1_578_227_696_123_456,
                ])
                .with_timezone("America/New_York"),
            ),
            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    [Some([0xff; 16]), None, Some([0x01; 16])].into_iter(),
                    16,
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap();

    let table_writer =
        DuckLakeTableWriter::new(Arc::new(writer), Arc::new(LocalFileSystem::new())).unwrap();
    table_writer
        .write_table("main", "t", std::slice::from_ref(&batch))
        .await
        .unwrap();

    // Read the persisted stats straight out of the catalog.
    let pool = SqlitePool::connect(&format!("sqlite:{}", db_path.display()))
        .await
        .unwrap();

    let file_stats: Vec<FileStatRow> = sqlx::query(
        "SELECT min_value, max_value, null_count, value_count
         FROM ducklake_file_column_stats ORDER BY column_id",
    )
    .fetch_all(&pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| {
        (
            r.try_get(0).unwrap(),
            r.try_get(1).unwrap(),
            r.try_get(2).unwrap(),
            r.try_get(3).unwrap(),
        )
    })
    .collect();

    assert_eq!(
        file_stats,
        vec![
            (
                Some("1".to_string()),
                Some("3".to_string()),
                Some(0),
                Some(3)
            ),
            (
                Some("Alice".to_string()),
                Some("Bob".to_string()),
                Some(1),
                Some(2)
            ),
            (
                Some("2020-01-01".to_string()),
                Some("2020-01-05".to_string()),
                Some(0),
                Some(3)
            ),
            (
                Some("1969-12-31 23:59:59.123456+00".to_string()),
                Some("2024-01-15 12:30:00.123456+00".to_string()),
                Some(0),
                Some(3)
            ),
            (
                Some("01010101-0101-0101-0101-010101010101".to_string()),
                Some("ffffffff-ffff-ffff-ffff-ffffffffffff".to_string()),
                Some(1),
                Some(2),
            ),
        ],
        "per-file zone maps must match DuckDB-canonical encodings"
    );

    // column_size_bytes: compressed on-disk size per column, harvested from the
    // parquet footer like official DuckLake. Present and positive for every
    // written column. Sizes are data-dependent, so assert presence + positivity
    // rather than exact bytes.
    let sizes: Vec<Option<i64>> =
        sqlx::query("SELECT column_size_bytes FROM ducklake_file_column_stats ORDER BY column_id")
            .fetch_all(&pool)
            .await
            .unwrap()
            .into_iter()
            .map(|r| r.try_get(0).unwrap())
            .collect();
    assert_eq!(
        sizes.len(),
        5,
        "one column_size_bytes row per written column"
    );
    for (i, s) in sizes.iter().enumerate() {
        assert!(
            matches!(s, Some(n) if *n > 0),
            "column {i} must have a positive column_size_bytes, got {s:?}"
        );
    }

    // Global roll-up: one row per column, contains_null true for `name` and `object_uuid`.
    let table_stats: Vec<(Option<bool>, Option<String>, Option<String>)> = sqlx::query(
        "SELECT contains_null, min_value, max_value
         FROM ducklake_table_column_stats ORDER BY column_id",
    )
    .fetch_all(&pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| {
        (
            r.try_get(0).unwrap(),
            r.try_get(1).unwrap(),
            r.try_get(2).unwrap(),
        )
    })
    .collect();

    assert_eq!(
        table_stats,
        vec![
            (Some(false), Some("1".to_string()), Some("3".to_string())),
            (
                Some(true),
                Some("Alice".to_string()),
                Some("Bob".to_string())
            ),
            (
                Some(false),
                Some("2020-01-01".to_string()),
                Some("2020-01-05".to_string())
            ),
            (
                Some(false),
                Some("1969-12-31 23:59:59.123456+00".to_string()),
                Some("2024-01-15 12:30:00.123456+00".to_string())
            ),
            (
                Some(true),
                Some("01010101-0101-0101-0101-010101010101".to_string()),
                Some("ffffffff-ffff-ffff-ffff-ffffffffffff".to_string()),
            ),
        ],
        "table-wide roll-up must reflect the single file's bounds"
    );

    let mut columns = batch.slice(0, 1).columns().to_vec();
    let minimum_uuid = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x0a];
    columns[4] = Arc::new(
        FixedSizeBinaryArray::try_from_sparse_iter_with_size([Some(minimum_uuid)].into_iter(), 16)
            .unwrap(),
    );
    let second_file = RecordBatch::try_new(batch.schema(), columns).unwrap();
    table_writer
        .append_table("main", "t", &[second_file])
        .await
        .unwrap();

    let uuid_file_bounds: Vec<(String, String)> = sqlx::query_as(
        "SELECT stats.min_value, stats.max_value
         FROM ducklake_file_column_stats stats
         JOIN ducklake_column col USING (table_id, column_id)
         WHERE col.column_name = 'object_uuid'
         ORDER BY stats.data_file_id",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        uuid_file_bounds,
        [
            (
                "01010101-0101-0101-0101-010101010101".to_owned(),
                "ffffffff-ffff-ffff-ffff-ffffffffffff".to_owned(),
            ),
            (
                "00000000-0000-0000-0000-00000000000a".to_owned(),
                "00000000-0000-0000-0000-00000000000a".to_owned(),
            ),
        ]
    );
    let uuid_table_stats: (bool, String, String) = sqlx::query_as(
        "SELECT stats.contains_null, stats.min_value, stats.max_value
         FROM ducklake_table_column_stats stats
         JOIN ducklake_column col USING (table_id, column_id)
         WHERE col.column_name = 'object_uuid'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        uuid_table_stats,
        (
            true,
            "00000000-0000-0000-0000-00000000000a".to_owned(),
            "ffffffff-ffff-ffff-ffff-ffffffffffff".to_owned(),
        )
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn timestamptz_stats_prune_disjoint_file() {
    let (_temp, db_url, low_values, _) = write_timestamptz_files().await;
    let ctx = timestamptz_context(&db_url).await;
    let sql = "SELECT tsz FROM test.main.t WHERE tsz < TIMESTAMP '2025-01-01 00:00:00+00:00'";
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let display = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert_eq!(
        display.matches(".parquet").count(),
        1,
        "the disjoint 2030 file must be pruned:\n{display}",
    );

    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    assert_eq!(timestamp_values(&batches), low_values);
}

#[tokio::test(flavor = "multi_thread")]
async fn timestamptz_catalog_without_bounds_remains_readable() {
    let (_temp, db_url, low_values, high_values) = write_timestamptz_files().await;
    let pool = SqlitePool::connect(&db_url).await.unwrap();
    let file_rows = sqlx::query(
        "UPDATE ducklake_file_column_stats
         SET min_value = NULL, max_value = NULL
         WHERE column_id IN
             (SELECT column_id FROM ducklake_column WHERE column_name = 'tsz')",
    )
    .execute(&pool)
    .await
    .unwrap()
    .rows_affected();
    let table_rows = sqlx::query(
        "UPDATE ducklake_table_column_stats
         SET min_value = NULL, max_value = NULL
         WHERE column_id IN
             (SELECT column_id FROM ducklake_column WHERE column_name = 'tsz')",
    )
    .execute(&pool)
    .await
    .unwrap()
    .rows_affected();
    assert_eq!(file_rows, 2);
    assert_eq!(table_rows, 1);
    let file_bounds: Vec<(Option<String>, Option<String>)> = sqlx::query_as(
        "SELECT min_value, max_value
         FROM ducklake_file_column_stats
         WHERE column_id IN
             (SELECT column_id FROM ducklake_column WHERE column_name = 'tsz')
         ORDER BY data_file_id",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    let table_bounds: (Option<String>, Option<String>) = sqlx::query_as(
        "SELECT min_value, max_value
         FROM ducklake_table_column_stats
         WHERE column_id IN
             (SELECT column_id FROM ducklake_column WHERE column_name = 'tsz')",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(file_bounds, vec![(None, None), (None, None)]);
    assert_eq!(table_bounds, (None, None));

    let ctx = timestamptz_context(&db_url).await;
    let all = ctx
        .sql("SELECT tsz FROM test.main.t ORDER BY tsz")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut expected = low_values.clone();
    expected.extend(high_values);
    assert_eq!(timestamp_values(&all), expected);

    let sql = "SELECT tsz FROM test.main.t
               WHERE tsz < TIMESTAMP '2025-01-01 00:00:00+00:00'
               ORDER BY tsz";
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let display = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert_eq!(
        display.matches(".parquet").count(),
        2,
        "files without timestamp bounds must not be pruned:\n{display}",
    );
    let filtered = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    assert_eq!(timestamp_values(&filtered), low_values);
}

async fn write_timestamptz_files() -> (TempDir, String, Vec<i64>, Vec<i64>) {
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("stats.db");
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();

    let db_url = format!("sqlite:{}", db_path.display());
    let conn_str = format!("{db_url}?mode=rwc");
    let writer = SqliteMetadataWriter::new_with_init(&conn_str)
        .await
        .unwrap()
        .with_data_inlining_row_limit(0);
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();

    let schema = Arc::new(Schema::new(vec![Field::new(
        "tsz",
        DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        false,
    )]));
    let low_values = vec![1_705_321_800_123_456, 1_705_321_800_123_457];
    let low = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(TimestampMicrosecondArray::from(low_values.clone()).with_timezone("UTC"))],
    )
    .unwrap();
    let high_values = vec![1_894_710_600_000_000, 1_894_710_600_000_001];
    let high = RecordBatch::try_new(
        schema,
        vec![Arc::new(TimestampMicrosecondArray::from(high_values.clone()).with_timezone("UTC"))],
    )
    .unwrap();
    let table_writer =
        DuckLakeTableWriter::new(Arc::new(writer), Arc::new(LocalFileSystem::new())).unwrap();
    table_writer.write_table("main", "t", &[low]).await.unwrap();
    table_writer
        .append_table("main", "t", &[high])
        .await
        .unwrap();
    (temp, db_url, low_values, high_values)
}

async fn timestamptz_context(db_url: &str) -> SessionContext {
    let provider = SqliteMetadataProvider::new(db_url).await.unwrap();
    let catalog = DuckLakeCatalog::new(provider).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("test", Arc::new(catalog));
    ctx
}

fn timestamp_values(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect()
}

/// Differential dump vs official DuckLake: writes the SAME diverse-typed data
/// the `duckdb` CLI reference used, then prints the persisted per-file and
/// table-wide stats so they can be diffed against official. Run with:
///   cargo test --features write-sqlite --test it -- --nocapture column_stats_tests::differential_dump
#[tokio::test(flavor = "multi_thread")]
async fn differential_dump() {
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("stats.db");
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let conn_str = format!("sqlite:{}?mode=rwc", db_path.display());
    let writer = SqliteMetadataWriter::new_with_init(&conn_str)
        .await
        .unwrap();
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("big", DataType::Int64, false),
        Field::new("price", DataType::Float64, true),
        Field::new("amt", DataType::Decimal128(10, 2), true),
        Field::new("d", DataType::Date32, true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        Field::new("name", DataType::Utf8, true),
        Field::new("flag", DataType::Boolean, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Int64Array::from(vec![100000000000, -100000000000, 0])),
            Arc::new(Float64Array::from(vec![1.5, 3.14, -0.5])),
            Arc::new(
                Decimal128Array::from(vec![12345, 5, 10000])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(Date32Array::from(vec![18262, 18264, 18266])),
            Arc::new(TimestampMicrosecondArray::from(vec![
                1_578_227_696_123_456,
                1_578_268_800_000_000,
                1_578_125_700_000_000,
            ])),
            Arc::new(StringArray::from(vec![Some("Alice"), Some("Bob"), None])),
            Arc::new(BooleanArray::from(vec![true, false, true])),
        ],
    )
    .unwrap();

    DuckLakeTableWriter::new(Arc::new(writer), Arc::new(LocalFileSystem::new()))
        .unwrap()
        .write_table("main", "t", &[batch])
        .await
        .unwrap();

    let pool = SqlitePool::connect(&format!("sqlite:{}", db_path.display()))
        .await
        .unwrap();

    eprintln!("--- CRATE FILE_STATS (name|min|max|null|value|contains_nan) ---");
    for row in sqlx::query(
        "SELECT c.column_name, s.min_value, s.max_value, s.null_count, s.value_count, s.contains_nan
         FROM ducklake_file_column_stats s
         JOIN ducklake_column c ON c.column_id = s.column_id AND c.end_snapshot IS NULL
         ORDER BY c.column_order",
    )
    .fetch_all(&pool)
    .await
    .unwrap()
    {
        let name: String = row.try_get(0).unwrap();
        let mn: Option<String> = row.try_get(1).unwrap();
        let mx: Option<String> = row.try_get(2).unwrap();
        let nc: Option<i64> = row.try_get(3).unwrap();
        let vc: Option<i64> = row.try_get(4).unwrap();
        let nan: Option<bool> = row.try_get(5).unwrap();
        eprintln!("{name}|{mn:?}|{mx:?}|{nc:?}|{vc:?}|{nan:?}");
    }

    eprintln!("--- CRATE TABLE_STATS (name|min|max|contains_null|contains_nan) ---");
    for row in sqlx::query(
        "SELECT c.column_name, g.min_value, g.max_value, g.contains_null, g.contains_nan
         FROM ducklake_table_column_stats g
         JOIN ducklake_column c ON c.column_id = g.column_id AND c.end_snapshot IS NULL
         ORDER BY c.column_order",
    )
    .fetch_all(&pool)
    .await
    .unwrap()
    {
        let name: String = row.try_get(0).unwrap();
        let mn: Option<String> = row.try_get(1).unwrap();
        let mx: Option<String> = row.try_get(2).unwrap();
        let cn: Option<bool> = row.try_get(3).unwrap();
        let nan: Option<bool> = row.try_get(4).unwrap();
        eprintln!("{name}|{mn:?}|{mx:?}|{cn:?}|{nan:?}");
    }
}

/// Emit a crate-written catalog to $LAKE_OUT (skipped if unset) so an external
/// DuckDB can attach it — the reverse round-trip check.
#[tokio::test(flavor = "multi_thread")]
async fn emit_catalog_for_duckdb() {
    let Ok(out) = std::env::var("LAKE_OUT") else {
        return;
    };
    let data_path = format!("{out}/data");
    std::fs::create_dir_all(&data_path).unwrap();
    let conn_str = format!("sqlite:{out}/meta.sqlite?mode=rwc");
    let writer = SqliteMetadataWriter::new_with_init(&conn_str)
        .await
        .unwrap();
    writer.set_data_path(&data_path).unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("price", DataType::Float64, true),
        Field::new("amt", DataType::Decimal128(10, 2), true),
        Field::new("d", DataType::Date32, true),
        Field::new("name", DataType::Utf8, true),
        Field::new("flag", DataType::Boolean, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(Float64Array::from(vec![1.5, 3.14, -0.5, 9.0, 2.0])),
            Arc::new(
                Decimal128Array::from(vec![12345, 5, 10000, 200, 999])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(Date32Array::from(vec![18262, 18264, 18266, 18263, 18265])),
            Arc::new(StringArray::from(vec![
                Some("Alice"),
                Some("Bob"),
                None,
                Some("Dave"),
                Some("Eve"),
            ])),
            Arc::new(BooleanArray::from(vec![true, false, true, false, true])),
        ],
    )
    .unwrap();
    DuckLakeTableWriter::new(Arc::new(writer), Arc::new(LocalFileSystem::new()))
        .unwrap()
        .write_table("main", "t", &[batch])
        .await
        .unwrap();
    eprintln!("wrote crate catalog to {out}");
}

/// A float file containing NaN stores the bounds of its other values with
/// `contains_nan = true`, as official DuckLake does; a reader trusts a float
/// bound only when `contains_nan` is false.
#[tokio::test(flavor = "multi_thread")]
async fn float_with_nan_records_bounds_without_nan() {
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("stats.db");
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let conn_str = format!("sqlite:{}?mode=rwc", db_path.display());
    let writer = SqliteMetadataWriter::new_with_init(&conn_str)
        .await
        .unwrap()
        .with_data_inlining_row_limit(0);
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();

    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, true)]));
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(Float64Array::from(vec![f64::NAN, 1.0, 2.0]))],
    )
    .unwrap();
    DuckLakeTableWriter::new(Arc::new(writer), Arc::new(LocalFileSystem::new()))
        .unwrap()
        .write_table("main", "t", &[batch])
        .await
        .unwrap();

    let pool = SqlitePool::connect(&format!("sqlite:{}", db_path.display()))
        .await
        .unwrap();
    let row = sqlx::query(
        "SELECT min_value, max_value, contains_nan, value_count
         FROM ducklake_file_column_stats",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    let mn: Option<String> = row.try_get(0).unwrap();
    let mx: Option<String> = row.try_get(1).unwrap();
    let nan: Option<bool> = row.try_get(2).unwrap();
    let vc: Option<i64> = row.try_get(3).unwrap();
    assert_eq!(mn.as_deref(), Some("1.0"), "min leaves NaN out");
    assert_eq!(mx.as_deref(), Some("2.0"), "max leaves NaN out");
    assert_eq!(nan, Some(true), "contains_nan must be true");
    assert_eq!(vc, Some(3), "NaN counts as a non-null value");
}

// ---------------------------------------------------------------------------
// NaN pruning-safety scenarios
//
// Parquet footer float bounds exclude NaN while DataFusion evaluates `NaN > C`
// as true (IEEE totalOrder), so any pruning that trusts a NaN-blind max can
// silently drop NaN rows. Two guards exist: the catalog gate (`contains_nan`
// must be false for a float max to drive plan-time file pruning) and
// `NanPruningBarrierExec` (float predicates must not reach the parquet
// reader's row-group pruning unless every scanned file is known NaN-free).
// These tests pin the behavior for each writer/NaN combination end-to-end,
// asserting query RESULTS first and plan shape second.
// ---------------------------------------------------------------------------

/// Write `t(id INT, x DOUBLE)` with one data file per `files` element (first
/// is a Replace, the rest Append) and return the query context. The returned
/// sqlite path allows tests to doctor catalog stats before querying.
async fn setup_float_table(
    files: &[(Vec<i32>, Vec<f64>)],
) -> (TempDir, String, datafusion::prelude::SessionContext) {
    use datafusion::prelude::SessionContext;
    use datafusion_ducklake::{DuckLakeCatalog, SqliteMetadataProvider};

    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("stats.db");
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let conn_str = format!("sqlite:{}?mode=rwc", db_path.display());
    let writer = SqliteMetadataWriter::new_with_init(&conn_str)
        .await
        .unwrap()
        .with_data_inlining_row_limit(0);
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("x", DataType::Float64, true),
    ]));
    let table_writer =
        DuckLakeTableWriter::new(Arc::new(writer), Arc::new(LocalFileSystem::new())).unwrap();
    for (index, (ids, xs)) in files.iter().enumerate() {
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(ids.clone())), Arc::new(Float64Array::from(xs.clone()))],
        )
        .unwrap();
        if index == 0 {
            table_writer
                .write_table("main", "t", &[batch])
                .await
                .unwrap();
        } else {
            table_writer
                .append_table("main", "t", &[batch])
                .await
                .unwrap();
        }
    }

    let db_url = format!("sqlite:{}", db_path.display());
    let provider = SqliteMetadataProvider::new(&db_url).await.unwrap();
    let catalog = DuckLakeCatalog::new(provider).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("test", Arc::new(catalog));
    (temp, db_url, ctx)
}

async fn row_count(ctx: &datafusion::prelude::SessionContext, sql: &str) -> usize {
    ctx.sql(sql)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap()
        .iter()
        .map(|batch| batch.num_rows())
        .sum()
}

async fn physical_plan(ctx: &datafusion::prelude::SessionContext, sql: &str) -> String {
    let batches = ctx
        .sql(&format!("EXPLAIN {sql}"))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    datafusion::arrow::util::pretty::pretty_format_batches(&batches)
        .unwrap()
        .to_string()
}

/// The original wrong-results repro: a write-through file containing NaN.
/// NaN rows must survive filtered scans — the footer max must not row-group-
/// prune them away.
#[tokio::test(flavor = "multi_thread")]
async fn nan_rows_survive_filtered_scan() {
    let (_temp, _db, ctx) = setup_float_table(&[(vec![7, 8, 9], vec![f64::NAN, 1.0, 2.0])]).await;

    // NaN sorts above every value, so it matches any `>` bound the finite
    // values fail; the footer max (2.0) must not prune it away.
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x > 100").await,
        1,
        "the NaN row must not be pruned by footer max"
    );
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x > 1.5").await,
        2
    );
    // Equality probes for NaN itself: min <= NaN always holds, so the file
    // must be kept and the row found.
    assert_eq!(
        row_count(
            &ctx,
            "SELECT x FROM test.main.t WHERE x = CAST('NaN' AS DOUBLE)"
        )
        .await,
        1
    );
    // `<` predicates never match NaN; finite semantics unchanged.
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x < 1.5").await,
        1
    );
    assert_eq!(row_count(&ctx, "SELECT x FROM test.main.t").await, 3);

    // The barrier must be present in the plan for the NaN-unsafe column.
    let plan = physical_plan(&ctx, "SELECT x FROM test.main.t WHERE x > 100").await;
    assert!(
        plan.contains("NanPruningBarrierExec: unsafe_columns=[x]"),
        "expected NaN pruning barrier in plan:\n{plan}"
    );
}

/// NaN-free floats must keep BOTH pruning levels — the fix must not tax the
/// common case. File-level: a `>` predicate above the max prunes the file
/// outright. Row-group level: an in-range predicate is pushed into the
/// parquet scan, with no barrier in the plan.
#[tokio::test(flavor = "multi_thread")]
async fn nan_free_floats_keep_full_pruning() {
    let (_temp, _db, ctx) = setup_float_table(&[(vec![1, 2], vec![1.0, 2.0])]).await;

    // contains_nan = false was recorded, so the catalog float max is trusted
    // and the single file is pruned at plan time.
    let plan = physical_plan(&ctx, "SELECT x FROM test.main.t WHERE x > 100").await;
    assert!(
        plan.contains("EmptyExec"),
        "NaN-free file should be pruned via its float max:\n{plan}"
    );
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x > 100").await,
        0
    );

    // An in-range predicate keeps the file but reaches the parquet reader
    // unimpeded: no barrier, predicate attached to the scan.
    let plan = physical_plan(&ctx, "SELECT x FROM test.main.t WHERE x >= 1.5").await;
    assert!(
        !plan.contains("NanPruningBarrierExec"),
        "no barrier expected for a NaN-free file:\n{plan}"
    );
    assert!(
        plan.contains("predicate="),
        "float predicate should be pushed into the parquet scan:\n{plan}"
    );
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x >= 1.5").await,
        1
    );
}

/// The barrier is per-column: predicates on non-float columns keep full
/// parquet pushdown even when a float column in the same file is NaN-unsafe.
#[tokio::test(flavor = "multi_thread")]
async fn barrier_blocks_only_float_predicates() {
    let (_temp, _db, ctx) = setup_float_table(&[(vec![7, 8, 9], vec![f64::NAN, 1.0, 2.0])]).await;

    // Integer predicate: barrier present (x is unsafe) but the predicate
    // passes through it into the scan.
    let plan = physical_plan(&ctx, "SELECT id FROM test.main.t WHERE id >= 8").await;
    assert!(
        plan.contains("NanPruningBarrierExec: unsafe_columns=[x]"),
        "barrier expected while x is NaN-unsafe:\n{plan}"
    );
    assert!(
        plan.contains("predicate="),
        "integer predicate should pass the barrier into the scan:\n{plan}"
    );
    assert_eq!(
        row_count(&ctx, "SELECT id FROM test.main.t WHERE id >= 8").await,
        2
    );

    // Float predicate: rejected by the barrier — no predicate on the scan.
    let plan = physical_plan(&ctx, "SELECT x FROM test.main.t WHERE x > 100").await;
    assert!(
        !plan.contains("predicate="),
        "float predicate must not reach the parquet scan:\n{plan}"
    );

    // Mixed conjunction still finds the NaN row (id 7).
    assert_eq!(
        row_count(&ctx, "SELECT id FROM test.main.t WHERE id >= 0 AND x > 100").await,
        1
    );
}

/// Catalog rows shaped like official DuckLake's `ducklake_add_data_files`
/// (register-by-reference): float min/max present, contains_nan NULL. **Neither**
/// bound may be trusted at either pruning level.
///
/// DataFusion orders floats with `total_cmp`, which is signed on NaN: positive
/// NaN sorts above every value, negative NaN below every value — below
/// `-Infinity` included. `contains_nan` does not record the sign, so an unknown
/// NaN state invalidates the min exactly as it invalidates the max.
#[tokio::test(flavor = "multi_thread")]
async fn nan_unknown_bounds_are_untrusted_in_both_directions() {
    let (_temp, db_url, ctx) =
        setup_float_table(&[(vec![7, 8, 9], vec![f64::NAN, 1.0, 2.0])]).await;

    // The crate's write path blanked the bounds and set contains_nan = true.
    // Rewrite the row to the official add_data_files shape: footer bounds
    // present (they exclude the NaN), NaN state unknown.
    let pool = SqlitePool::connect(&db_url).await.unwrap();
    sqlx::query(
        "UPDATE ducklake_file_column_stats
         SET min_value = '1.0', max_value = '2.0', contains_nan = NULL
         WHERE column_id IN
             (SELECT column_id FROM ducklake_column WHERE column_name = 'x')",
    )
    .execute(&pool)
    .await
    .unwrap();

    // max present but NaN unknown: `x > 100` must keep the file AND keep the
    // predicate away from the parquet reader — the NaN row survives.
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x > 100").await,
        1,
        "catalog max with unknown NaN state must not prune the NaN row"
    );
    let plan = physical_plan(&ctx, "SELECT x FROM test.main.t WHERE x > 100").await;
    assert!(
        plan.contains("NanPruningBarrierExec: unsafe_columns=[x]"),
        "barrier expected while NaN state is unknown:\n{plan}"
    );

    // The min is equally untrustworthy: a negative NaN would sit beneath it, so
    // the file must NOT be pruned away on `x < 0.5`. (This file holds a positive
    // NaN, so the answer is still zero rows — but by evaluating the predicate,
    // not by discarding the file unread.)
    let plan = physical_plan(&ctx, "SELECT x FROM test.main.t WHERE x < 0.5").await;
    assert!(
        !plan.contains("EmptyExec"),
        "a float min must not prune a file whose NaN state is unknown:\n{plan}"
    );
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x < 0.5").await,
        0
    );
}

/// One NaN-unsafe file poisons float pushdown for the whole multi-file scan
/// group (the unsafe set is a union), and NaN rows still surface from the
/// unsafe file while finite rows come from both.
#[tokio::test(flavor = "multi_thread")]
async fn nan_multi_file_scan_blocks_float_pruning() {
    let (_temp, _db, ctx) =
        setup_float_table(&[(vec![1, 2], vec![1.0, 2.0]), (vec![3, 4], vec![f64::NAN, 5.0])]).await;

    assert_eq!(row_count(&ctx, "SELECT x FROM test.main.t").await, 4);
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x > 100").await,
        1,
        "the NaN row in the second file must survive"
    );
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x > 4").await,
        2
    );
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x < 1.5").await,
        1
    );

    let plan = physical_plan(&ctx, "SELECT x FROM test.main.t WHERE x > 100").await;
    assert!(
        plan.contains("NanPruningBarrierExec: unsafe_columns=[x]"),
        "one unsafe file must make x unsafe for the scan group:\n{plan}"
    );
}

/// A recorded float `min` is NOT a lower bound when the file may hold NaN.
///
/// The max side is gated on `contains_nan` because NaN sorts above every value.
/// The min side was left ungated on the reasoning that "NaN can never sit below
/// it" — but that only holds for *positive* NaN. DataFusion compares floats with
/// `total_cmp`, under which **negative** NaN sorts below every value, including
/// `-Infinity`:
///
/// ```text
/// SELECT (-CAST('NaN' AS DOUBLE)) < CAST('-Infinity' AS DOUBLE)  -- true
/// ```
///
/// So for a catalog whose stats came from a writer that records bounds alongside
/// `contains_nan = true` (official DuckLake's INSERT does), plan-time file
/// pruning on the min can drop a file that really does contain matching rows.
/// This crate's own writer suppresses both bounds when NaN is present, so the
/// exposure is foreign catalogs — exactly the population the gate exists for.
#[tokio::test(flavor = "multi_thread")]
async fn negative_nan_rows_survive_min_based_file_pruning() {
    let (_temp, db_url, ctx) =
        setup_float_table(&[(vec![1, 2, 3], vec![-f64::NAN, 1.0, 2.0])]).await;

    // Record bounds the way a foreign writer does: finite min/max computed with
    // NaN excluded, plus contains_nan = true.
    let pool = SqlitePool::connect(&db_url).await.unwrap();
    sqlx::query(
        "UPDATE ducklake_file_column_stats
         SET min_value = '1.0', max_value = '2.0', contains_nan = true
         WHERE column_id IN
             (SELECT column_id FROM ducklake_column WHERE column_name = 'x')",
    )
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "UPDATE ducklake_table_column_stats
         SET min_value = '1.0', max_value = '2.0', contains_nan = true
         WHERE column_id IN
             (SELECT column_id FROM ducklake_column WHERE column_name = 'x')",
    )
    .execute(&pool)
    .await
    .unwrap();
    pool.close().await;

    // -NaN sorts below every finite value, so it matches a bound they all fail.
    // Pruning the file on min = 1.0 would silently lose it.
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x < -1e300").await,
        1,
        "the -NaN row must not be pruned away by a recorded min"
    );
    // The max side is already gated; assert it stays that way.
    assert_eq!(
        row_count(&ctx, "SELECT x FROM test.main.t WHERE x > 1e300").await,
        0,
        "-NaN does not match a greater-than bound"
    );
}

/// A Parquet file written outside the crate, with its own field ids: `s
/// STRUCT(x)` as field 1 with `x` as field 2, then `a` = 3 and `b` = 4.
fn foreign_nested_file(path: &std::path::Path) {
    use arrow::array::StructArray;
    use arrow::datatypes::Fields;
    use std::collections::HashMap;
    let id = |id: &str| HashMap::from([("PARQUET:field_id".to_string(), id.to_string())]);
    let x = Field::new("x", DataType::Int64, true).with_metadata(id("2"));
    let schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Struct(Fields::from(vec![x.clone()])), true)
            .with_metadata(id("1")),
        Field::new("a", DataType::Int64, true).with_metadata(id("3")),
        Field::new("b", DataType::Int64, true).with_metadata(id("4")),
    ]));
    let xs: arrow::array::ArrayRef = Arc::new(Int64Array::from(vec![1000, 1001, 1002]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StructArray::from(vec![(Arc::new(x), xs)])),
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(Int64Array::from(vec![10, 11, 12])),
        ],
    )
    .unwrap();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(std::fs::File::create(path).unwrap(), schema, None)
            .unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

/// `compute_column_stats` labels a file's columns by the caller's
/// `column_ids` alone: the field ids a foreign file embeds name no catalog
/// column, so a nested column's leaves get no statistics.
#[test]
fn compute_column_stats_ignores_a_foreign_files_field_ids() {
    use parquet::arrow::arrow_reader::ArrowReaderMetadata;
    let temp = TempDir::new().unwrap();
    let path = temp.path().join("foreign.parquet");
    foreign_nested_file(&path);
    let metadata =
        ArrowReaderMetadata::load(&std::fs::File::open(&path).unwrap(), Default::default())
            .unwrap();
    let stats = datafusion_ducklake::stats_collect::compute_column_stats(
        metadata.schema(),
        metadata.metadata(),
        &[10, 11, 12],
        3,
        &[],
    );
    let got = stats
        .iter()
        .map(|stat| {
            (
                stat.column_id,
                stat.min_value.clone(),
                stat.max_value.clone(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        got,
        vec![
            (11, Some("1".to_string()), Some("3".to_string())),
            (12, Some("10".to_string()), Some("12".to_string())),
        ]
    );

    // With the caller's id for the nested leaf, it gets its row too.
    let stats = datafusion_ducklake::stats_collect::compute_column_stats_with_leaf_ids(
        metadata.schema(),
        metadata.metadata(),
        &[10, 11, 12],
        &[Some(20)],
        3,
        &[],
    );
    let got = stats
        .iter()
        .map(|stat| {
            (
                stat.column_id,
                stat.min_value.clone(),
                stat.max_value.clone(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        got,
        vec![
            (20, Some("1000".to_string()), Some("1002".to_string())),
            (11, Some("1".to_string()), Some("3".to_string())),
            (12, Some("10".to_string()), Some("12".to_string())),
        ]
    );
}

/// A caller registering a foreign file labels its columns by file index and
/// maps them to the table's column ids, as the stats' contract says: the
/// registered statistics describe the right columns and a filtered query finds
/// the row.
#[tokio::test(flavor = "multi_thread")]
async fn a_foreign_nested_file_registers_with_correct_stats() {
    use datafusion_ducklake::metadata_writer::{ColumnDef, DataFileInfo, WriteMode};
    use parquet::arrow::arrow_reader::ArrowReaderMetadata;
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("c.db");
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let url = format!("sqlite:{}?mode=rwc", db_path.display());
    let writer = SqliteMetadataWriter::new_with_init(&url).await.unwrap();
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();

    let file_path = temp.path().join("foreign.parquet");
    foreign_nested_file(&file_path);
    let metadata = ArrowReaderMetadata::load(
        &std::fs::File::open(&file_path).unwrap(),
        Default::default(),
    )
    .unwrap();
    let columns = metadata
        .schema()
        .fields()
        .iter()
        .map(|f| ColumnDef::from_arrow(f.name(), f.data_type(), f.is_nullable()).unwrap())
        .collect::<Vec<_>>();
    let setup = writer
        .begin_write_transaction("main", "t", &columns, WriteMode::Replace)
        .unwrap();
    // Statistics labelled by file column index, then mapped to the table's ids.
    let by_index = datafusion_ducklake::stats_collect::compute_column_stats(
        metadata.schema(),
        metadata.metadata(),
        &[0, 1, 2],
        3,
        &[],
    );
    let stats = by_index
        .into_iter()
        .map(|mut stat| {
            stat.column_id = setup.column_ids[stat.column_id as usize];
            stat
        })
        .collect::<Vec<_>>();
    let size = std::fs::metadata(&file_path).unwrap().len() as i64;
    writer
        .register_data_file(
            setup.table_id,
            "main",
            "t",
            setup.snapshot_id,
            &DataFileInfo::new(file_path.to_str().unwrap(), size, 3)
                .with_absolute_path()
                .with_column_stats(stats),
            WriteMode::Replace,
            setup.base_snapshot_id,
            &columns,
            &setup.field_ids,
        )
        .unwrap();

    let pool = SqlitePool::connect(&url).await.unwrap();
    let rows: Vec<(String, Option<String>, Option<String>)> = sqlx::query_as(
        "SELECT c.column_name, s.min_value, s.max_value
         FROM ducklake_file_column_stats s
         JOIN ducklake_column c ON c.column_id = s.column_id AND c.table_id = s.table_id
         ORDER BY s.column_id",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        rows,
        vec![
            (
                "a".to_string(),
                Some("1".to_string()),
                Some("3".to_string())
            ),
            (
                "b".to_string(),
                Some("10".to_string()),
                Some("12".to_string())
            ),
        ]
    );

    let provider = SqliteMetadataProvider::new(&url).await.unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(DuckLakeCatalog::new(provider).unwrap()));
    let batches = ctx
        .sql("SELECT a, s.x FROM lake.main.t WHERE b = 11")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, 1);
}

/// A register refuses statistics that describe one column twice in one file.
#[tokio::test(flavor = "multi_thread")]
async fn register_refuses_duplicate_column_stats() {
    use datafusion_ducklake::metadata_writer::{ColumnDef, ColumnStat, DataFileInfo, WriteMode};
    let temp = TempDir::new().unwrap();
    let url = format!("sqlite:{}?mode=rwc", temp.path().join("c.db").display());
    let writer = SqliteMetadataWriter::new_with_init(&url).await.unwrap();
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();
    let columns = vec![ColumnDef::from_arrow("a", &DataType::Int64, true).unwrap()];
    let setup = writer
        .begin_write_transaction("main", "t", &columns, WriteMode::Replace)
        .unwrap();
    let stat = |min: &str, max: &str| ColumnStat {
        column_id: setup.column_ids[0],
        min_value: Some(min.to_string()),
        max_value: Some(max.to_string()),
        null_count: Some(0),
        value_count: Some(3),
        contains_nan: None,
        column_size_bytes: None,
    };
    let error = writer
        .register_data_file(
            setup.table_id,
            "main",
            "t",
            setup.snapshot_id,
            &DataFileInfo::new("f.parquet", 100, 3)
                .with_column_stats(vec![stat("1", "3"), stat("1000", "1002")]),
            WriteMode::Replace,
            setup.base_snapshot_id,
            &columns,
            &setup.field_ids,
        )
        .unwrap_err();
    assert!(
        matches!(error, datafusion_ducklake::DuckLakeError::InvalidConfig(_)),
        "{error}"
    );
    let pool = SqlitePool::connect(&url).await.unwrap();
    let stored: i64 = sqlx::query_scalar("SELECT count(*) FROM ducklake_file_column_stats")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(stored, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn struct_leaf_stats_prune_non_matching_files() {
    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("stats.db");
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let conn_str = format!("sqlite:{}?mode=rwc", db_path.display());
    let writer = SqliteMetadataWriter::new_with_init(&conn_str)
        .await
        .unwrap()
        .with_data_inlining_row_limit(0);
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let table_writer =
        DuckLakeTableWriter::new(Arc::new(writer), Arc::new(LocalFileSystem::new())).unwrap();
    table_writer
        .write_table("main", "t", &[struct_score_batch(vec![10, 20])])
        .await
        .unwrap();
    table_writer
        .append_table("main", "t", &[struct_score_batch(vec![100, 200])])
        .await
        .unwrap();

    let pool = SqlitePool::connect(&format!("sqlite:{}", db_path.display()))
        .await
        .unwrap();
    let files: Vec<(i64, String)> = sqlx::query(
        "SELECT data_file_id, path FROM ducklake_data_file
         WHERE end_snapshot IS NULL ORDER BY data_file_id",
    )
    .fetch_all(&pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.try_get(0).unwrap(), row.try_get(1).unwrap()))
    .collect();
    assert_eq!(files.len(), 2);

    let provider = SqliteMetadataProvider::new(&format!("sqlite:{}", db_path.display()))
        .await
        .unwrap();
    let catalog = DuckLakeCatalog::new(provider).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("test", Arc::new(catalog));
    let sql = "SELECT payload.score FROM test.main.t WHERE payload.score < 50";

    assert_eq!(row_count(&ctx, sql).await, 2);
    let plan = physical_plan(&ctx, sql).await;
    assert!(
        plan.contains(&files[0].1),
        "matching file must remain in the plan:\n{plan}"
    );
    assert!(
        !plan.contains(&files[1].1),
        "non-matching file must be pruned by the struct leaf bound:\n{plan}"
    );

    sqlx::query(
        "INSERT INTO ducklake_file_column_stats
             (data_file_id, table_id, column_id, column_size_bytes,
              value_count, null_count, min_value, max_value, contains_nan, extra_stats)
         SELECT data_file_id, table_id, column_id, column_size_bytes,
                value_count, null_count, '0', '50', contains_nan, extra_stats
         FROM ducklake_file_column_stats
         WHERE data_file_id = ?",
    )
    .bind(files[1].0)
    .execute(&pool)
    .await
    .unwrap();
    let duplicate_plan = physical_plan(
        &ctx,
        "SELECT payload.score FROM test.main.t WHERE payload.score > 150",
    )
    .await;
    assert!(
        duplicate_plan.contains(&files[1].1),
        "ambiguous duplicate leaf stats must keep the file:\n{duplicate_plan}"
    );

    sqlx::query(
        "UPDATE ducklake_file_column_stats
         SET min_value = '30', max_value = '0'
         WHERE data_file_id = ?",
    )
    .bind(files[0].0)
    .execute(&pool)
    .await
    .unwrap();
    let inverted_plan = physical_plan(&ctx, sql).await;
    assert!(
        inverted_plan.contains(&files[0].1),
        "inverted leaf bounds must keep the file:\n{inverted_plan}"
    );
    assert_eq!(row_count(&ctx, sql).await, 2);

    sqlx::query(
        "UPDATE ducklake_file_column_stats
         SET min_value = '150', max_value = '200', value_count = 3, null_count = 0
         WHERE data_file_id = ?",
    )
    .bind(files[0].0)
    .execute(&pool)
    .await
    .unwrap();
    let invalid_count_plan = physical_plan(&ctx, sql).await;
    assert!(
        invalid_count_plan.contains(&files[0].1),
        "inconsistent leaf counts must keep the file:\n{invalid_count_plan}"
    );
    assert_eq!(row_count(&ctx, sql).await, 2);
}

fn struct_score_batch(scores: Vec<i32>) -> RecordBatch {
    let fields = vec![Arc::new(Field::new("score", DataType::Int32, true))];
    let values = arrow::array::StructArray::new(
        fields.clone().into(),
        vec![Arc::new(Int32Array::from(scores))],
        None,
    );
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "payload",
            DataType::Struct(fields.into()),
            true,
        )])),
        vec![Arc::new(values)],
    )
    .unwrap()
}

/// A filtered listing reads file statistics through an index, both in the
/// listing query and in the read of the page's statistics. The plans are those
/// of the statements the provider runs, on a catalog with no `ANALYZE`.
#[tokio::test(flavor = "multi_thread")]
async fn a_filtered_listing_reads_file_statistics_through_indexes() {
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();
    let conn_str = format!("sqlite:{}?mode=rwc", temp.path().join("stats.db").display());
    let writer = SqliteMetadataWriter::new_with_init(&conn_str)
        .await
        .unwrap()
        .with_data_inlining_row_limit(0);
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    let ids: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
    let batch = RecordBatch::try_from_iter([("id", ids)]).unwrap();
    DuckLakeTableWriter::new(Arc::new(writer), Arc::new(LocalFileSystem::new()))
        .unwrap()
        .write_table("main", "t", std::slice::from_ref(&batch))
        .await
        .unwrap();

    // sqlx logs each statement on the connection's own thread, which only a
    // global subscriber hears. No other pool logs at the error level.
    tracing::subscriber::set_global_default(StatementLog).unwrap();
    let error = "error".parse().unwrap();
    let options = SqliteConnectOptions::from_str(&conn_str)
        .unwrap()
        .log_statements(error)
        .log_slow_statements(error, Duration::from_secs(1));
    let pool = SqlitePoolOptions::new()
        .connect_with(options)
        .await
        .unwrap();
    let provider = SqliteMetadataProvider::from_pool(pool.clone());
    let snapshot = provider.get_current_snapshot().unwrap();
    let schema = provider
        .get_schema_by_name("main", snapshot)
        .unwrap()
        .unwrap();
    let table = provider
        .get_table_by_name(schema.schema_id, "t", snapshot)
        .unwrap()
        .unwrap();
    let columns = provider
        .get_table_structure(table.table_id, snapshot)
        .unwrap();
    let predicate = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("id", 0)),
        Operator::Eq,
        lit(2i32),
    )) as Arc<dyn PhysicalExpr>;
    let filter = lower_predicate(&predicate, &batch.schema(), &columns).unwrap();

    let files = provider
        .get_table_file_metadata_page_filtered(table.table_id, snapshot, None, 10, Some(&filter))
        .unwrap();
    assert_eq!(files.len(), 1);

    let statements: Vec<String> = STATEMENTS
        .lock()
        .unwrap()
        .iter()
        .filter(|sql| sql.contains("FROM ducklake_file_column_stats"))
        .cloned()
        .collect();
    let mut reads = Vec::new();
    for statement in statements {
        // Unbound parameters are NULL, and the plan does not depend on them.
        let plan = sqlx::raw_sql(AssertSqlSafe(format!("EXPLAIN QUERY PLAN {statement}")))
            .fetch_all(&pool)
            .await
            .unwrap();
        reads.extend(
            plan.iter()
                .map(|row| row.get::<String, _>("detail"))
                .filter(|step| {
                    matches!(
                        step.split(' ').nth(1),
                        Some("ducklake_file_column_stats" | "stats")
                    )
                }),
        );
    }
    assert_eq!(
        reads,
        [
            "SEARCH ducklake_file_column_stats USING INDEX idx_file_column_stats_table_column \
             (table_id=? AND column_id=?)",
            "SEARCH stats USING INDEX idx_file_column_stats_table_file_column \
             (table_id=? AND data_file_id=?)",
        ]
    );
}

/// The text of each statement [`StatementLog`] heard.
static STATEMENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// A subscriber that records the statements sqlx logs at the error level.
struct StatementLog;

impl tracing::Subscriber for StatementLog {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == "sqlx::query" && *metadata.level() == tracing::Level::ERROR
    }

    fn event(&self, event: &tracing::Event<'_>) {
        event.record(&mut StatementField);
    }

    fn new_span(&self, _span: &span::Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }

    fn record(&self, _span: &span::Id, _values: &span::Record<'_>) {}

    fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

    fn enter(&self, _span: &span::Id) {}

    fn exit(&self, _span: &span::Id) {}
}

/// Records the `db.statement` field of a statement's log event.
struct StatementField;

impl Visit for StatementField {
    fn record_str(&mut self, field: &EventField, value: &str) {
        if field.name() == "db.statement" {
            STATEMENTS.lock().unwrap().push(value.to_string());
        }
    }

    fn record_debug(&mut self, _field: &EventField, _value: &dyn std::fmt::Debug) {}
}
