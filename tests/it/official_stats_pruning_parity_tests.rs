#![cfg(feature = "metadata-duckdb")]
//! Which data files a filter keeps, against official DuckLake's own answer.
//!
//! `official_pushdown_parity_tests` pins the nine file counts official's test
//! asserts. This suite asks official itself: every predicate runs through the
//! official extension with `EXPLAIN (ANALYZE, FORMAT JSON)`, whose table scan
//! names the data files its file-list query returned, and through this crate,
//! whose physical plan names the files its scan keeps. The two sets are
//! compared file by file, and so are the rows both return.
//!
//! The fixtures are written by official, one `INSERT` per data file, and hold
//! what its statistics filter treats specially: NaN beside ordinary values and
//! alone, files of nothing but NULLs, `FLOAT` values that print with an
//! exponent, `DOUBLE` values whose shortest text is fixed-point, statistics
//! rows whose counts are both zero, a column added after a file was written,
//! nested columns, a widened column, `TIMESTAMPTZ` bounds at another offset,
//! and a bucket partition. Official names at most five files of a scan, so no
//! table here has more.
//!
//! A case is one of five things. `Same`: both keep exactly the same files.
//! `Looser`: this crate also keeps the named files, which costs a read and
//! never a row; `docs/stats-filter.md` argues each. `Tighter`: official pushes
//! nothing down for the predicate and lists every file, and this crate's
//! in-memory pruning drops the named ones, none of which holds a matching row.
//! `Folded`: official's optimizer proves the filter false from table-level
//! statistics and plans no scan at all, so there is no file list to compare.
//! `OfficialOmits`: official prunes a file holding a row its own unfiltered
//! scan returns. Every case asserts the rows; a file official keeps and this
//! crate's catalog query drops fails the test whatever the case says.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Array, Int64Array};
use arrow::datatypes::DataType;
use datafusion::catalog::CatalogProvider;
use datafusion::common::DFSchema;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::displayable;
use datafusion::prelude::*;
use datafusion_ducklake::stats_filter::lower_predicate;
use datafusion_ducklake::{DuckLakeCatalog, MetadataProvider};
use tempfile::TempDir;

use crate::common;
use crate::official_pushdown_parity_tests::pushed_down_filters;

/// One page holds every file of any fixture here.
const PAGE_LIMIT: usize = 1024;

/// The most files official's `EXPLAIN ANALYZE` names for one scan.
const OFFICIAL_NAMED_FILES: usize = 5;

/// How this crate's kept files relate to official's for one predicate. Files
/// are named by the ordinal of the `INSERT` that wrote them.
#[derive(Clone, Copy, Debug)]
enum Verdict {
    /// Both keep the same files and return the same rows.
    Same,
    /// This crate also keeps these files; the rows agree.
    Looser(&'static [usize]),
    /// Official lists these files and this crate's in-memory pruning drops
    /// them; the catalog query keeps them, and the rows agree.
    Tighter(&'static [usize]),
    /// Official plans no scan; this crate keeps these files. The rows agree.
    Folded(&'static [usize]),
    /// Official prunes these files although they hold rows the predicate
    /// matches, and returns fewer rows; this crate keeps them.
    #[allow(dead_code)]
    OfficialOmits(&'static [usize]),
}

struct Fixture {
    table: &'static str,
    /// Run through official, in order. Each `INSERT` writes one data file.
    setup: &'static [&'static str],
    /// Run through official against the catalog's own tables, after `setup`.
    /// `{meta}` is the metadata database, `{table_id}` this table's id and
    /// `{file:N}` the `data_file_id` of the table's Nth file.
    doctor: &'static [&'static str],
    /// Predicates, in SQL both engines read. `{many}` stands for 10,000 values
    /// no row holds.
    cases: Vec<String>,
    /// The cases that are not `Same`, by predicate.
    verdicts: &'static [(&'static str, Verdict)],
    /// Cases a backend decides differently, as `(backend, predicate, verdict)`.
    backend_verdicts: &'static [(&'static str, &'static str, Verdict)],
}

impl Fixture {
    fn verdict(&self, backend: &str, sql: &str) -> Verdict {
        self.backend_verdicts
            .iter()
            .find(|(name, case, _)| *name == backend && *case == sql)
            .map(|(_, _, verdict)| *verdict)
            .or_else(|| {
                self.verdicts
                    .iter()
                    .find(|(case, _)| *case == sql)
                    .map(|(_, verdict)| *verdict)
            })
            .unwrap_or(Verdict::Same)
    }
}

/// Every comparison, `isnan` and NULL test on a float column `x` of `kind`.
fn float_cases(x: &str, kind: &str) -> Vec<String> {
    let mut cases: Vec<String> = [
        "{x} > 50",
        "{x} >= 100",
        "{x} < 0",
        "{x} <= 1.5",
        "{x} = 10.5",
        "{x} <> 10.5",
        "{x} = 'NaN'::{kind}",
        "{x} <> 'NaN'::{kind}",
        "{x} > 'NaN'::{kind}",
        "{x} >= 'NaN'::{kind}",
        "{x} < 'NaN'::{kind}",
        "{x} <= 'NaN'::{kind}",
        "{x} IN (1.5, 'NaN'::{kind})",
        "isnan({x})",
        "NOT isnan({x})",
        "{x} IS NULL",
        "{x} IS NOT NULL",
        "{x} IN (1.5, 100)",
        "{x} > 50 OR {x} IS NULL",
        "{x} BETWEEN 2 AND 20",
        "{x} = 'Infinity'::{kind}",
        "{x} < 'Infinity'::{kind}",
        "{x} > '-Infinity'::{kind}",
    ]
    .iter()
    .map(|case| case.replace("{x}", x).replace("{kind}", kind))
    .collect();
    cases.sort();
    cases
}

fn both_floats() -> Vec<String> {
    let mut cases = float_cases("f", "FLOAT");
    cases.extend(float_cases("d", "DOUBLE"));
    cases
}

fn strings(cases: &[&str]) -> Vec<String> {
    cases.iter().map(|case| case.to_string()).collect()
}

fn fixtures() -> Vec<Fixture> {
    vec![
        Fixture {
            table: "floats_a",
            setup: &[
                "CREATE TABLE lake.floats_a(id INTEGER, f FLOAT, d DOUBLE)",
                "INSERT INTO lake.floats_a VALUES (1, 1.5, 1.5), (2, 2.5, 2.5)",
                "INSERT INTO lake.floats_a VALUES (3, 'nan', 'nan'), (4, 10.5, 10.5)",
                "INSERT INTO lake.floats_a VALUES (5, NULL, NULL), (6, NULL, NULL)",
                "INSERT INTO lake.floats_a VALUES (7, 'nan', 'nan')",
                "INSERT INTO lake.floats_a VALUES (8, 100, 100), (9, 200, 200)",
            ],
            doctor: &[],
            cases: both_floats(),
            verdicts: &[
                // File 1 holds a NaN beside 10.5. `total_cmp` orders a negative NaN
                // below every value, so its minimum bounds nothing here.
                ("f < 0", Verdict::Looser(&[1])),
                ("f <= 1.5", Verdict::Looser(&[1])),
                ("d < 0", Verdict::Looser(&[1])),
                ("d <= 1.5", Verdict::Looser(&[1])),
                // An infinite constant is not pushed down, and the in-memory
                // pruning does not read the bounds of a file holding a NaN.
                ("f = 'Infinity'::FLOAT", Verdict::Looser(&[1])),
                ("d = 'Infinity'::DOUBLE", Verdict::Looser(&[1])),
                // Official pushes nothing down for these and lists every file.
                // No NULL passes a comparison (file 2), and under `total_cmp`
                // only a NaN is at or above NaN (files 0 and 4 hold none).
                ("f < 'NaN'::FLOAT", Verdict::Tighter(&[2])),
                ("f <= 'NaN'::FLOAT", Verdict::Tighter(&[2])),
                ("f <> 'NaN'::FLOAT", Verdict::Tighter(&[2])),
                ("f > 'NaN'::FLOAT", Verdict::Tighter(&[0, 2, 4])),
                ("f >= 'NaN'::FLOAT", Verdict::Tighter(&[0, 2, 4])),
                ("d < 'NaN'::DOUBLE", Verdict::Tighter(&[2])),
                ("d <= 'NaN'::DOUBLE", Verdict::Tighter(&[2])),
                ("d <> 'NaN'::DOUBLE", Verdict::Tighter(&[2])),
                ("d > 'NaN'::DOUBLE", Verdict::Tighter(&[0, 2, 4])),
                ("d >= 'NaN'::DOUBLE", Verdict::Tighter(&[0, 2, 4])),
            ],
            backend_verdicts: &[
                // For PostgreSQL official declines a non-finite constant too and
                // lists every file; the in-memory pruning drops the files whose
                // bounds or NULLs rule the comparison out.
                (
                    "postgres",
                    "f = 'Infinity'::FLOAT",
                    Verdict::Tighter(&[0, 2, 4]),
                ),
                ("postgres", "f < 'Infinity'::FLOAT", Verdict::Tighter(&[2])),
                ("postgres", "f > '-Infinity'::FLOAT", Verdict::Tighter(&[2])),
                (
                    "postgres",
                    "d = 'Infinity'::DOUBLE",
                    Verdict::Tighter(&[0, 2, 4]),
                ),
                ("postgres", "d < 'Infinity'::DOUBLE", Verdict::Tighter(&[2])),
                (
                    "postgres",
                    "d > '-Infinity'::DOUBLE",
                    Verdict::Tighter(&[2]),
                ),
            ],
        },
        Fixture {
            table: "floats_b",
            setup: &[
                "CREATE TABLE lake.floats_b(id INTEGER, f FLOAT, d DOUBLE)",
                "INSERT INTO lake.floats_b VALUES (10, '-inf', '-inf'), (11, 0, 0)",
                "INSERT INTO lake.floats_b VALUES (12, 300, 300), (13, 'inf', 'inf')",
                "INSERT INTO lake.floats_b VALUES (14, -5.5, -5.5), (15, -1.5, -1.5)",
                "INSERT INTO lake.floats_b VALUES (16, 10.5, 10.5)",
                "INSERT INTO lake.floats_b VALUES (17, NULL, NULL), (18, 'nan', 'nan')",
            ],
            doctor: &[],
            cases: both_floats(),
            verdicts: &[
                // File 0's minimum is `-inf`, which the in-memory pruning has no
                // value for, so it keeps the file.
                ("f = 'Infinity'::FLOAT", Verdict::Looser(&[0])),
                ("d = 'Infinity'::DOUBLE", Verdict::Looser(&[0])),
                // Official pushes nothing down for these; files 1, 2 and 3 hold
                // no NaN.
                ("f > 'NaN'::FLOAT", Verdict::Tighter(&[1, 2, 3])),
                ("f >= 'NaN'::FLOAT", Verdict::Tighter(&[1, 2, 3])),
                ("d > 'NaN'::DOUBLE", Verdict::Tighter(&[1, 2, 3])),
                ("d >= 'NaN'::DOUBLE", Verdict::Tighter(&[1, 2, 3])),
            ],
            backend_verdicts: &[
                // For PostgreSQL official declines a non-finite constant too and
                // lists every file; the in-memory pruning drops the files whose
                // bounds or NULLs rule the comparison out.
                (
                    "postgres",
                    "f = 'Infinity'::FLOAT",
                    Verdict::Tighter(&[2, 3]),
                ),
                (
                    "postgres",
                    "d = 'Infinity'::DOUBLE",
                    Verdict::Tighter(&[2, 3]),
                ),
            ],
        },
        Fixture {
            table: "fexp",
            setup: &[
                "CREATE TABLE lake.fexp(id INTEGER, f FLOAT)",
                "INSERT INTO lake.fexp VALUES (1, 1e20)",
                "INSERT INTO lake.fexp VALUES (2, 1e-7)",
                "INSERT INTO lake.fexp VALUES (3, 3.4028235e38)",
                "INSERT INTO lake.fexp VALUES (4, 1.5e-10)",
                "INSERT INTO lake.fexp VALUES (5, 16777216), (6, 0.1), (7, 1e20), (8, 1e-7)",
            ],
            doctor: &[],
            cases: strings(&[
                "f = 1e20::FLOAT",
                "f <> 1e20::FLOAT",
                "f > 1e20::FLOAT",
                "f >= 1e20::FLOAT",
                "f < 1e20::FLOAT",
                "f <= 1e20::FLOAT",
                "f = 1e-7::FLOAT",
                "f < 1e-7::FLOAT",
                "f <= 1e-7::FLOAT",
                "f > 1e-7::FLOAT",
                "f = 3.4028235e38::FLOAT",
                "f >= 3.4028235e38::FLOAT",
                "f = 1.5e-10::FLOAT",
                "f <> 1.5e-10::FLOAT",
                "f IN (1e20::FLOAT, 1.5e-10::FLOAT)",
                "f = 0.1::FLOAT",
                "f = 16777216::FLOAT",
                "f > 1e30",
                "f = 1e20",
            ]),
            verdicts: &[
                // No `FLOAT` widens to these `DOUBLE` constants, so official
                // compares the column cast to `DOUBLE` and pushes nothing down.
                // The in-memory pruning compares the bounds as doubles.
                ("f > 1e30", Verdict::Tighter(&[0, 1, 3, 4])),
                ("f = 1e20", Verdict::Tighter(&[0, 1, 2, 3])),
            ],
            backend_verdicts: &[],
        },
        Fixture {
            table: "dfix",
            setup: &[
                "CREATE TABLE lake.dfix(id INTEGER, d DOUBLE)",
                "INSERT INTO lake.dfix VALUES (1, 0.48024702758086213)",
                "INSERT INTO lake.dfix VALUES (2, 123456.78901234567)",
                "INSERT INTO lake.dfix VALUES (3, 9.999999999999998)",
                "INSERT INTO lake.dfix VALUES (4, 1234567890123456.8)",
                "INSERT INTO lake.dfix VALUES (5, 0.00012345678901234567), (6, 0.1)",
            ],
            doctor: &[],
            cases: strings(&[
                "d = 0.48024702758086213",
                "d <> 0.48024702758086213",
                "d >= 0.48024702758086213",
                "d > 0.48024702758086213",
                "d <= 0.48024702758086213",
                "d < 0.48024702758086213",
                "d = 123456.78901234567",
                "d = 9.999999999999998",
                "d > 9.999999999999998",
                "d = 0.1",
                "d = 1234567890123456.8",
                "d >= 1234567890123456.8",
                "d = 0.00012345678901234567",
                "d < 0.00012345678901234567",
                "d IN (0.48024702758086213, 9.999999999999998)",
            ]),
            verdicts: &[("d < 0.00012345678901234567", Verdict::Folded(&[]))],
            backend_verdicts: &[],
        },
        Fixture {
            table: "counts",
            setup: &[
                "CREATE TABLE lake.counts(id INTEGER, v INTEGER, s VARCHAR)",
                "INSERT INTO lake.counts VALUES (1, 5, 'a'), (2, 6, 'b')",
                "INSERT INTO lake.counts VALUES (3, NULL, NULL), (4, NULL, NULL)",
                "INSERT INTO lake.counts VALUES (5, 50, 'x'), (6, NULL, NULL)",
                "INSERT INTO lake.counts VALUES (7, 500, 'y'), (8, 600, 'z')",
                "INSERT INTO lake.counts VALUES (9, 5, 'a'), (10, NULL, 'b')",
            ],
            // Files 3 and 4 lose their counts for `v` and `s`: both zero, as a
            // writer that collected none stores them.
            doctor: &[
                "UPDATE {meta}.ducklake_file_column_stats SET value_count = 0, null_count = 0 \
                 WHERE table_id = {table_id} AND column_id IN (2, 3) \
                 AND data_file_id IN ({file:3}, {file:4})",
            ],
            cases: strings(&[
                "v = 5",
                "v = 6",
                "v = 500",
                "v > 100",
                "v < 0",
                "v <> 5",
                "v IS NULL",
                "v IS NOT NULL",
                "v = 5 OR v IS NULL",
                "v IN (5, 500)",
                "v IN (5, 500, {many})",
                "s = 'a'",
                "s > 'm'",
                "s IS NULL",
                "s IS NOT NULL",
                "v = 6 OR s = 'x'",
                "v = 6 OR s IS NULL",
                "(v = 6 AND s = 'b') OR (v = 50 AND s = 'x')",
                "v = 6 OR id = 9",
            ]),
            verdicts: &[("v < 0", Verdict::Folded(&[]))],
            backend_verdicts: &[
                // The list is past the branches the SQLite provider renders.
                ("sqlite", "v IN (5, 500, {many})", Verdict::Looser(&[1, 2])),
            ],
        },
        Fixture {
            table: "added",
            setup: &[
                "CREATE TABLE lake.added(id INTEGER, v INTEGER)",
                "INSERT INTO lake.added VALUES (1, 5), (2, 6)",
                "INSERT INTO lake.added VALUES (3, 50), (4, 60)",
                "INSERT INTO lake.added VALUES (5, 500), (6, 600)",
                "ALTER TABLE lake.added ADD COLUMN n INTEGER",
                "ALTER TABLE lake.added ADD COLUMN m INTEGER DEFAULT 7",
                "INSERT INTO lake.added VALUES (7, 5000, 1, 2)",
                "INSERT INTO lake.added VALUES (8, 6000, NULL, 7)",
            ],
            // File 2 keeps its counts for `v` and loses its bounds.
            doctor: &[
                "UPDATE {meta}.ducklake_file_column_stats SET min_value = NULL, max_value = NULL \
                 WHERE table_id = {table_id} AND column_id = 2 AND data_file_id = {file:2}",
            ],
            cases: strings(&[
                "v = 5",
                "v > 1000",
                "v < 0",
                "v IS NULL",
                "n = 1",
                "n IS NULL",
                "n IS NOT NULL",
                "n > 5",
                "m = 7",
                "m = 2",
                "m IS NULL",
                "m IS NOT NULL",
                "m > 100",
            ]),
            verdicts: &[
                // File 2 has no bounds for `v`; files 0 to 2 have no statistics
                // for the columns added after them.
                ("v < 0", Verdict::Folded(&[2])),
                ("v IS NULL", Verdict::Folded(&[])),
                ("n > 5", Verdict::Folded(&[0, 1, 2])),
                ("m IS NULL", Verdict::Folded(&[0, 1, 2])),
                ("m > 100", Verdict::Folded(&[0, 1, 2])),
            ],
            backend_verdicts: &[],
        },
        Fixture {
            table: "nested",
            setup: &[
                "CREATE TABLE lake.nested(id INTEGER, s STRUCT(a INTEGER, b VARCHAR), \
                 l INTEGER[], m MAP(VARCHAR, INTEGER))",
                "INSERT INTO lake.nested VALUES (1, {'a': 1, 'b': 'x'}, [1, 2], MAP {'k': 1}), \
                 (2, {'a': 2, 'b': 'y'}, [3], MAP {'k': 2})",
                "INSERT INTO lake.nested VALUES (3, NULL, NULL, NULL), (4, NULL, NULL, NULL)",
                "INSERT INTO lake.nested VALUES (5, {'a': NULL, 'b': NULL}, [NULL], MAP {'k': NULL}), \
                 (6, {'a': 100, 'b': 'z'}, [], MAP {})",
                "INSERT INTO lake.nested VALUES (7, {'a': 1000, 'b': 'zz'}, [1000], MAP {'q': 1000})",
                "INSERT INTO lake.nested VALUES (8, NULL, [7], MAP {'k': 7}), \
                 (9, {'a': 9, 'b': 'n'}, NULL, NULL)",
            ],
            doctor: &[],
            cases: strings(&[
                "s.a = 1",
                "s.a > 500",
                "s.a < 0",
                "s.a IS NULL",
                "s.a IS NOT NULL",
                "s.b = 'x'",
                "s.b >= 'z'",
                "s.a = 1 AND s.b = 'x'",
                "s.a = 1000 OR s.b = 'x'",
                "s.a = 1000 OR id = 1",
                "s IS NULL",
                "s IS NOT NULL",
                "l IS NULL",
                "l IS NOT NULL",
                "m IS NULL",
                "m IS NOT NULL",
            ]),
            verdicts: &[
                // Statistics of a struct field are applied in memory, to bounds
                // only. File 1 holds NULL structs and so has no bounds for the
                // fields; official drops it on the field's `value_count`.
                ("s.a = 1", Verdict::Looser(&[1])),
                ("s.a > 500", Verdict::Looser(&[1])),
                ("s.a < 0", Verdict::Folded(&[1])),
                ("s.b = 'x'", Verdict::Looser(&[1])),
                ("s.b >= 'z'", Verdict::Looser(&[1])),
                ("s.a = 1 AND s.b = 'x'", Verdict::Looser(&[1])),
                ("s.a = 1000 OR s.b = 'x'", Verdict::Looser(&[1])),
                // A NULL test on a field, and a disjunction of a field with
                // another column, prune nothing here.
                ("s.a IS NULL", Verdict::Looser(&[0, 3])),
                ("s.a IS NOT NULL", Verdict::Looser(&[1])),
                ("s.a = 1000 OR id = 1", Verdict::Looser(&[1, 2, 4])),
            ],
            backend_verdicts: &[],
        },
        Fixture {
            table: "widened",
            setup: &[
                "CREATE TABLE lake.widened(id INTEGER, v TINYINT, w FLOAT)",
                "INSERT INTO lake.widened VALUES (1, 1, 0.1), (2, 100, 0.5)",
                "INSERT INTO lake.widened VALUES (3, -100, 1e20), (4, -1, 2e20)",
                "ALTER TABLE lake.widened ALTER COLUMN v SET DATA TYPE INTEGER",
                "INSERT INTO lake.widened VALUES (5, 1000, 16777216), (6, 100000, 16777218)",
                "ALTER TABLE lake.widened ALTER COLUMN v SET DATA TYPE BIGINT",
                "ALTER TABLE lake.widened ALTER COLUMN w SET DATA TYPE DOUBLE",
                "INSERT INTO lake.widened VALUES (7, 5000000000, 0.1), (8, 6000000000, 1e20)",
            ],
            doctor: &[],
            cases: strings(&[
                "v = 50",
                "v = 100",
                "v > 200",
                "v < 0",
                "v = 5000000000",
                "v >= 100000",
                "v <> 1",
                "v IN (1, 1000)",
                "w = 0.1",
                "w = 0.5",
                "w = 0.10000000149011612",
                "w > 0.1",
                "w >= 0.10000000149011612",
                "w <= 0.1",
                "w < 0.10000000149011612",
                "w = 1e20",
                "w = 100000002004087734272",
                "w > 1e20",
                "w < 1e20",
                "w = 16777216",
            ]),
            verdicts: &[],
            backend_verdicts: &[],
        },
        Fixture {
            table: "zoned",
            setup: &[
                "CREATE TABLE lake.zoned(id INTEGER, t TIMESTAMPTZ, d DATE)",
                "INSERT INTO lake.zoned VALUES \
                 (1, '2024-01-01 00:00:00+00', DATE '2024-01-01'), \
                 (2, '2024-01-31 12:00:00+00', DATE '2024-01-31')",
                "INSERT INTO lake.zoned VALUES \
                 (3, '2024-06-01 00:00:00+00', DATE '2024-06-01'), \
                 (4, '2024-06-30 12:00:00+00', DATE '2024-06-30')",
                "INSERT INTO lake.zoned VALUES \
                 (5, '2025-01-01 00:00:00+00', DATE '2025-01-01'), \
                 (6, '2025-01-31 12:00:00+00', DATE '2025-01-31')",
                "INSERT INTO lake.zoned VALUES \
                 (7, '2026-01-01 00:00:00+00', DATE '2026-01-01'), \
                 (8, '2026-01-31 12:00:00+00', DATE '2026-01-31')",
            ],
            // File 3's bounds name the same instants at another offset.
            doctor: &["UPDATE {meta}.ducklake_file_column_stats \
                 SET min_value = '2026-01-01 02:00:00+02', max_value = '2026-01-31 14:00:00+02' \
                 WHERE table_id = {table_id} AND column_id = 2 AND data_file_id = {file:3}"],
            cases: strings(&[
                "t = TIMESTAMPTZ '2024-01-31 12:00:00+00'",
                "t > TIMESTAMPTZ '2024-07-01 00:00:00+00'",
                "t < TIMESTAMPTZ '2024-01-15 00:00:00+00'",
                "t >= TIMESTAMPTZ '2026-01-31 12:00:00+00'",
                "t > TIMESTAMPTZ '2026-01-31 12:00:00+00'",
                "t <> TIMESTAMPTZ '2024-01-31 12:00:00+00'",
                "d = DATE '2024-06-30'",
                "d > DATE '2025-06-01'",
            ]),
            verdicts: &[(
                "t > TIMESTAMPTZ '2026-01-31 12:00:00+00'",
                Verdict::Folded(&[]),
            )],
            backend_verdicts: &[],
        },
        Fixture {
            table: "bucketed",
            setup: &[
                "CREATE TABLE lake.bucketed(id INTEGER, k INTEGER)",
                "ALTER TABLE lake.bucketed SET PARTITIONED BY (bucket(4, k))",
                "INSERT INTO lake.bucketed SELECT i, i FROM range(64) t(i)",
            ],
            doctor: &[],
            cases: strings(&["k = 7", "k IN (7, 8)", "k > 60", "k = 7 OR k = 9"]),
            verdicts: &[
                // A bucket partition is not pruned here.
                ("k = 7", Verdict::Looser(&[0, 1, 2])),
            ],
            backend_verdicts: &[],
        },
    ]
}

/// Open official DuckLake on `attach_target`.
fn open_official(
    attach_target: &str,
    extensions: &[&str],
    data_path: &Path,
) -> anyhow::Result<duckdb::Connection> {
    common::ensure_ducklake_installed();
    for extension in extensions {
        common::ensure_extension_installed(extension);
    }
    std::fs::create_dir_all(data_path)?;
    let conn = duckdb::Connection::open_in_memory()?;
    for extension in extensions {
        conn.execute(&format!("LOAD {extension};"), [])?;
    }
    conn.execute("LOAD ducklake;", [])?;
    conn.execute("SET TimeZone='UTC';", [])?;
    conn.execute(
        &format!(
            "ATTACH '{attach_target}' AS lake (DATA_PATH '{}', DATA_INLINING_ROW_LIMIT 0);",
            data_path.display()
        ),
        [],
    )?;
    Ok(conn)
}

/// Write every fixture through official, then apply its catalog edits.
fn build(attach_target: &str, extensions: &[&str], data_path: &Path) -> anyhow::Result<()> {
    let conn = open_official(attach_target, extensions, data_path)?;
    for fixture in fixtures() {
        for statement in fixture.setup {
            conn.execute(statement, [])
                .map_err(|e| anyhow::anyhow!("{statement}: {e}"))?;
        }
        let table_id: i64 = conn.query_row(
            &format!(
                "SELECT table_id FROM __ducklake_metadata_lake.ducklake_table \
                 WHERE table_name = '{}' AND end_snapshot IS NULL",
                fixture.table
            ),
            [],
            |row| row.get(0),
        )?;
        let file_ids: Vec<i64> = {
            let mut statement = conn.prepare(&format!(
                "SELECT data_file_id FROM __ducklake_metadata_lake.ducklake_data_file \
                 WHERE table_id = {table_id} ORDER BY data_file_id"
            ))?;
            let rows = statement.query_map([], |row| row.get::<_, i64>(0))?;
            rows.collect::<Result<_, _>>()?
        };
        anyhow::ensure!(
            file_ids.len() <= OFFICIAL_NAMED_FILES,
            "{}: {} files, and official names only {OFFICIAL_NAMED_FILES}",
            fixture.table,
            file_ids.len()
        );
        for statement in fixture.doctor {
            let mut statement = statement
                .replace("{meta}", "__ducklake_metadata_lake")
                .replace("{table_id}", &table_id.to_string());
            for (ordinal, file_id) in file_ids.iter().enumerate() {
                statement = statement.replace(&format!("{{file:{ordinal}}}"), &file_id.to_string());
            }
            conn.execute(&statement, [])
                .map_err(|e| anyhow::anyhow!("{statement}: {e}"))?;
        }
    }
    conn.execute("DETACH lake;", [])?;
    Ok(())
}

fn basename(path: &str) -> String {
    path.rsplit('/').next().unwrap_or(path).to_string()
}

/// What official does with one predicate.
struct OfficialAnswer {
    /// The files its file-list query returned, or `None` when the plan holds
    /// no scan of the table at all.
    listed: Option<BTreeSet<String>>,
    /// Listed files the scan skipped when it opened them.
    skipped: usize,
    ids: Vec<i64>,
}

fn official_answer(
    conn: &duckdb::Connection,
    table: &str,
    predicate: &str,
) -> anyhow::Result<OfficialAnswer> {
    let plan: String = conn.query_row(
        &format!("EXPLAIN (ANALYZE, FORMAT JSON) SELECT id FROM lake.{table} WHERE {predicate}"),
        [],
        |row| row.get(1),
    )?;
    let number = |key: &str| -> anyhow::Result<Option<usize>> {
        let pattern = regex::Regex::new(&format!(r#""{key}":\s*"(\d+)""#))?;
        let mut found = None;
        for capture in pattern.captures_iter(&plan) {
            anyhow::ensure!(
                found.is_none(),
                "`{predicate}`: two scans in one plan:\n{plan}"
            );
            found = Some(capture[1].parse::<usize>()?);
        }
        Ok(found)
    };
    let read = number("Total Files Read")?;
    let skipped = number("Total Files Skipped")?.unwrap_or(0);
    let names = regex::Regex::new(r#""Filename\(s\)":\s*"([^"]*)""#)?;
    let listed = match read {
        None => None,
        Some(read) => {
            let mut files = BTreeSet::new();
            for capture in names.captures_iter(&plan) {
                for name in capture[1].split(", ").filter(|name| !name.is_empty()) {
                    anyhow::ensure!(name != "...", "`{predicate}`: official elided file names");
                    files.insert(basename(name));
                }
            }
            anyhow::ensure!(
                files.len() == read + skipped,
                "`{predicate}`: official names {} files, read {read} and skipped {skipped}:\n{plan}",
                files.len()
            );
            Some(files)
        },
    };

    let mut statement = conn.prepare(&format!(
        "SELECT id::BIGINT FROM lake.{table} WHERE {predicate} ORDER BY id"
    ))?;
    let ids = statement
        .query_map([], |row| row.get::<_, i64>(0))?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(OfficialAnswer {
        listed,
        skipped,
        ids,
    })
}

/// What this crate does with one predicate.
struct CrateAnswer {
    /// The predicate as the planner pushes it into the scan.
    pushed: String,
    /// Files the catalog query returns, before any in-memory pruning.
    listed: BTreeSet<String>,
    /// Files the planned scan names.
    kept: BTreeSet<String>,
    ids: Vec<i64>,
}

async fn crate_answer(
    ctx: &SessionContext,
    provider: &Arc<dyn MetadataProvider>,
    table_name: &str,
    predicate: &str,
) -> Result<CrateAnswer, String> {
    let snapshot_id = provider.get_current_snapshot().map_err(|e| e.to_string())?;
    let schema_metadata = provider
        .get_schema_by_name("main", snapshot_id)
        .map_err(|e| e.to_string())?
        .ok_or("no `main` schema")?;
    let table_metadata = provider
        .get_table_by_name(schema_metadata.schema_id, table_name, snapshot_id)
        .map_err(|e| e.to_string())?
        .ok_or("no such table")?;
    let table_id = table_metadata.table_id;
    let columns = provider
        .get_table_structure(table_id, snapshot_id)
        .map_err(|e| e.to_string())?;
    let provider_table = ctx
        .catalog("lake")
        .ok_or("no catalog")?
        .schema("main")
        .ok_or("no schema")?
        .table(table_name)
        .await
        .map_err(|e| e.to_string())?
        .ok_or("no table provider")?;
    let schema = provider_table.schema();
    let df_schema = DFSchema::try_from(schema.as_ref().clone()).map_err(|e| e.to_string())?;

    let all: BTreeSet<String> = provider
        .get_table_file_metadata_page_filtered(table_id, snapshot_id, None, PAGE_LIMIT, None)
        .map_err(|e| e.to_string())?
        .iter()
        .map(|file| basename(&file.file.file.path))
        .collect();

    let query = format!("SELECT id FROM lake.main.{table_name} WHERE {predicate} ORDER BY id");
    let state = ctx.state();
    let planned: Vec<Arc<dyn PhysicalExpr>> = pushed_down_filters(ctx, &query)
        .await
        .into_iter()
        .map(|expr| state.create_physical_expr(expr, &df_schema))
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    let (pushed, listed) = match datafusion::physical_expr::conjunction_opt(planned) {
        // The planner pushed nothing into the scan, so every file is listed.
        None => ("nothing".to_string(), all.clone()),
        Some(planned) => {
            let listed = match lower_predicate(&planned, schema.as_ref(), &columns) {
                None => all.clone(),
                Some(filter) => provider
                    .get_table_file_metadata_page_filtered(
                        table_id,
                        snapshot_id,
                        None,
                        PAGE_LIMIT,
                        Some(&filter),
                    )
                    .map_err(|e| e.to_string())?
                    .iter()
                    .map(|file| basename(&file.file.file.path))
                    .collect(),
            };
            (planned.to_string(), listed)
        },
    };

    let frame = ctx.sql(&query).await.map_err(|e| format!("plan: {e}"))?;
    let plan = frame
        .clone()
        .create_physical_plan()
        .await
        .map_err(|e| format!("physical plan: {e}"))?;
    // Verbose, so that no file name is elided.
    let plan = displayable(plan.as_ref()).indent(true).to_string();
    let kept = all
        .iter()
        .filter(|file| plan.contains(file.as_str()))
        .cloned()
        .collect();
    let batches = frame.collect().await.map_err(|e| format!("execute: {e}"))?;
    let mut ids = Vec::new();
    for batch in &batches {
        let column =
            arrow::compute::cast(batch.column(0), &DataType::Int64).map_err(|e| e.to_string())?;
        let column = column
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or("id is not an integer")?;
        ids.extend((0..column.len()).map(|row| column.value(row)));
    }
    ids.sort_unstable();
    Ok(CrateAnswer {
        pushed,
        listed,
        kept,
        ids,
    })
}

/// The files of `table` in the order they were written, by base name.
fn file_ordinals(provider: &Arc<dyn MetadataProvider>, table: &str) -> Vec<String> {
    let snapshot_id = provider.get_current_snapshot().expect("current snapshot");
    let schema = provider
        .get_schema_by_name("main", snapshot_id)
        .expect("schema lookup")
        .expect("`main` exists");
    let table = provider
        .get_table_by_name(schema.schema_id, table, snapshot_id)
        .expect("table lookup")
        .expect("table exists");
    let mut files = provider
        .get_table_file_metadata_page_filtered(table.table_id, snapshot_id, None, PAGE_LIMIT, None)
        .expect("unfiltered listing");
    files.sort_by_key(|file| file.file.data_file_id);
    files
        .iter()
        .map(|file| basename(&file.file.file.path))
        .collect()
}

fn ordinals(files: &BTreeSet<String>, order: &[String]) -> Result<Vec<usize>, String> {
    let mut out = Vec::with_capacity(files.len());
    for file in files {
        out.push(
            order
                .iter()
                .position(|known| known == file)
                .ok_or_else(|| format!("`{file}` is not a file of the table"))?,
        );
    }
    out.sort_unstable();
    Ok(out)
}

/// Compare every case of every fixture on one backend.
///
/// `official` reads the catalog official wrote; `provider` reads the same
/// catalog, or a copy of it, through this crate.
async fn assert_parity(
    backend: &str,
    official: &duckdb::Connection,
    provider: Arc<dyn MetadataProvider>,
) {
    let snapshot_id = provider.get_current_snapshot().expect("current snapshot");
    let catalog =
        DuckLakeCatalog::with_snapshot(Arc::clone(&provider), snapshot_id).expect("catalog opens");
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(catalog) as Arc<dyn CatalogProvider>);

    let many = (1_000..11_000)
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    let mut report = Vec::new();
    let mut failures = Vec::new();
    for fixture in fixtures() {
        let order = file_ordinals(&provider, fixture.table);
        report.push(format!("{} ({} files)", fixture.table, order.len()));
        for (case, _) in fixture.verdicts {
            assert!(
                fixture.cases.iter().any(|sql| sql == case),
                "{}: a verdict names `{case}`, which is not a case",
                fixture.table
            );
        }
        for sql in &fixture.cases {
            let label = format!("{backend}: {}: `{sql}`", fixture.table);
            let predicate = sql.replace("{many}", &many);
            let theirs = match official_answer(official, fixture.table, &predicate) {
                Ok(answer) => answer,
                Err(error) => {
                    failures.push(format!("{label}: official: {error}"));
                    continue;
                },
            };
            let ours = match crate_answer(&ctx, &provider, fixture.table, &predicate).await {
                Ok(answer) => answer,
                Err(error) => {
                    failures.push(format!("{label}: crate: {error}"));
                    continue;
                },
            };
            let sets = (|| {
                Ok::<_, String>((
                    theirs
                        .listed
                        .as_ref()
                        .map(|files| ordinals(files, &order))
                        .transpose()?,
                    ordinals(&ours.listed, &order)?,
                    ordinals(&ours.kept, &order)?,
                ))
            })();
            let (official_set, listed, kept) = match sets {
                Ok(sets) => sets,
                Err(error) => {
                    failures.push(format!("{label}: {error}"));
                    continue;
                },
            };
            let verdict = fixture.verdict(backend, sql);
            report.push(format!(
                "  {:<44} official {}  listed {:?}  kept {:?}  ids {}  [{}]",
                sql,
                match &official_set {
                    Some(files) if theirs.skipped > 0 =>
                        format!("{files:?} ({} skipped at open)", theirs.skipped),
                    Some(files) => format!("{files:?}"),
                    None => "no scan".to_string(),
                },
                listed,
                kept,
                if theirs.ids == ours.ids {
                    "equal".to_string()
                } else {
                    format!("official {:?} crate {:?}", theirs.ids, ours.ids)
                },
                ours.pushed.replace(&many, "{many}"),
            ));

            let official_omits = matches!(verdict, Verdict::OfficialOmits(_));
            if official_omits && theirs.ids == ours.ids {
                failures.push(format!(
                    "{label}: recorded as rows official omits, but the rows agree"
                ));
            }
            if !official_omits && theirs.ids != ours.ids {
                failures.push(format!(
                    "{label}: official returns ids {:?}, this crate {:?}",
                    theirs.ids, ours.ids
                ));
            }
            let official_files = official_set.clone().unwrap_or_default();
            let missing: Vec<_> = official_files
                .iter()
                .filter(|file| !listed.contains(file))
                .collect();
            if !missing.is_empty() {
                failures.push(format!(
                    "{label}: the catalog query drops {missing:?}, which official lists"
                ));
            }
            let expected = match (verdict, &official_set) {
                (Verdict::Folded(files), None) => files.to_vec(),
                (Verdict::Folded(_), Some(_)) => {
                    failures.push(format!("{label}: recorded as folded, but official scans"));
                    continue;
                },
                (_, None) => {
                    failures.push(format!(
                        "{label}: official plans no scan; this crate keeps {kept:?}"
                    ));
                    continue;
                },
                (Verdict::Same, Some(files)) => files.clone(),
                (Verdict::Tighter(dropped), Some(files)) => {
                    if let Some(file) = dropped.iter().find(|file| !files.contains(file)) {
                        failures.push(format!(
                            "{label}: file {file} is recorded as dropped, but official drops it too"
                        ));
                    }
                    files
                        .iter()
                        .copied()
                        .filter(|file| !dropped.contains(file))
                        .collect()
                },
                (Verdict::Looser(extra) | Verdict::OfficialOmits(extra), Some(files)) => {
                    if let Some(file) = extra.iter().find(|file| files.contains(file)) {
                        failures.push(format!(
                            "{label}: file {file} is recorded as extra, but official keeps it"
                        ));
                    }
                    let mut expected = files.clone();
                    expected.extend_from_slice(extra);
                    expected.sort_unstable();
                    expected.dedup();
                    expected
                },
            };
            if kept != expected {
                failures.push(format!(
                    "{label}: keeps files {kept:?}, expected {expected:?} under {verdict:?}"
                ));
            }
        }
    }

    println!(
        "{backend} against official DuckLake:\n{}",
        report.join("\n")
    );
    assert!(
        failures.is_empty(),
        "{backend} against official DuckLake:\n{}\n\n{}",
        report.join("\n"),
        failures.join("\n")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn duckdb_catalog_keeps_the_files_official_keeps() {
    use datafusion_ducklake::DuckdbMetadataProvider;

    let temp = TempDir::new().unwrap();
    let catalog_path = temp.path().join("pruning.ducklake");
    let data_path = temp.path().join("data");
    let target = format!("ducklake:{}", catalog_path.display());

    build(&target, &[], &data_path).unwrap();
    let official = open_official(&target, &[], &data_path).unwrap();
    let provider = Arc::new(
        DuckdbMetadataProvider::new(catalog_path.to_string_lossy().to_string())
            .expect("duckdb provider"),
    ) as Arc<dyn MetadataProvider>;
    assert_parity("duckdb", &official, provider).await;
}

#[cfg(feature = "metadata-sqlite")]
#[tokio::test(flavor = "multi_thread")]
async fn sqlite_catalog_keeps_the_files_official_keeps() {
    use datafusion_ducklake::SqliteMetadataProvider;

    let temp = TempDir::new().unwrap();
    let catalog_path = temp.path().join("pruning.db");
    let data_path = temp.path().join("data");
    let target = format!("ducklake:sqlite:{}", catalog_path.display());
    let url = format!("sqlite:{}", catalog_path.display());

    build(&target, &["sqlite"], &data_path).unwrap();
    let official = open_official(&target, &["sqlite"], &data_path).unwrap();
    let provider =
        Arc::new(SqliteMetadataProvider::new(&url).await.unwrap()) as Arc<dyn MetadataProvider>;
    assert_parity("sqlite", &official, provider).await;
}

/// A PostgreSQL catalog, which official reads through `postgres_query()` with
/// its PostgreSQL-specific casts and this crate through its own dialect.
#[cfg(feature = "metadata-postgres")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn postgres_catalog_keeps_the_files_official_keeps() {
    use datafusion_ducklake::PostgresMetadataProvider;
    use testcontainers::ImageExt;
    use testcontainers::runners::AsyncRunner;
    use testcontainers_modules::postgres::Postgres;

    // Official declares two or more statistics CTEs `AS MATERIALIZED`, which
    // PostgreSQL accepts from version 12; the default image is 11.
    let container = Postgres::default()
        .with_tag("16-alpine")
        .start()
        .await
        .unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
    let target = format!(
        "ducklake:postgres:host=127.0.0.1 port={port} dbname=postgres \
         user=postgres password=postgres"
    );
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");

    build(&target, &["postgres"], &data_path).unwrap();
    let official = open_official(&target, &["postgres"], &data_path).unwrap();
    let provider =
        Arc::new(PostgresMetadataProvider::new(&url).await.unwrap()) as Arc<dyn MetadataProvider>;
    assert_parity("postgres", &official, provider).await;
}

/// A MySQL catalog. Official cannot write one (see
/// `pushdown_row_preservation_tests::transport_catalog_to_mysql`), so its
/// answers come from the DuckDB catalog the MySQL one is copied from.
#[cfg(feature = "metadata-mysql")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn mysql_catalog_keeps_the_files_official_keeps() {
    use datafusion_ducklake::MySqlMetadataProvider;
    use testcontainers::runners::AsyncRunner;
    use testcontainers_modules::mysql::Mysql;

    use crate::pushdown_row_preservation_tests::transport_catalog_to_mysql;

    let container = Mysql::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let url = format!("mysql://root@127.0.0.1:{port}/test");
    let dsn = format!("host=127.0.0.1 port={port} user=root database=test");
    let temp = TempDir::new().unwrap();
    let catalog_path = temp.path().join("pruning.ducklake");
    let data_path = temp.path().join("data");
    let target = format!("ducklake:{}", catalog_path.display());

    build(&target, &[], &data_path).unwrap();
    transport_catalog_to_mysql(&catalog_path, &dsn).unwrap();
    let official = open_official(&target, &[], &data_path).unwrap();
    let provider =
        Arc::new(MySqlMetadataProvider::new(&url).await.unwrap()) as Arc<dyn MetadataProvider>;
    assert_parity("mysql", &official, provider).await;
}
