# Statistics pruning in the catalog query

`src/stats_filter.rs` lowers a pushed-down predicate into SQL that narrows the data-file
listing against `ducklake_file_column_stats`, as official DuckLake does in
`ConvertFilterPushdownToSQL` (`ducklake_metadata_manager.cpp`). This page says what official's
query does, what this crate's does the same way, and where the two differ and why. Official is
described as of commit `08089b16`, the `ducklake` extension DuckDB 2.0.1 installs.

The rule the differences are held to: this crate may keep a file official prunes, when that is
argued here; it may not prune a file official keeps unless that file provably holds no
matching row. `tests/it/official_stats_pruning_parity_tests.rs` asks official which files it
lists for each predicate and compares them with the files this crate scans, on all four
catalog backends; every difference below that changes a file set is a recorded case there.

## Official's query

`GenerateFileListQuery` builds one statement:

```sql
WITH col_2_stats AS (
  SELECT data_file_id, max_value,
         CASE WHEN value_count = 0 AND null_count = 0 THEN NULL ELSE value_count END AS value_count
  FROM ducklake_file_column_stats
  WHERE column_id = 2 AND table_id = 1
)
SELECT ...
FROM ducklake_data_file data
LEFT JOIN col_2_stats ON col_2_stats.data_file_id = data.data_file_id
LEFT JOIN (...) del ON del.data_file_id = data.data_file_id
WHERE data.table_id = 1 AND <snapshot range>
AND (col_2_stats.data_file_id IS NULL
     OR ((col_2_stats.value_count IS NULL OR col_2_stats.value_count > 0)
         AND (col_2_stats.max_value IS NULL
              OR (TRY_CAST(col_2_stats.max_value AS INTEGER) > 100))))
```

- **One CTE per filtered column**, joined once with a `LEFT JOIN` (`GenerateStatsJoinList`).
  A file with no statistics row for the column joins to NULL and is kept.
- **Counts.** A statistics row whose `value_count` and `null_count` are both zero reads as
  NULL for both (`GenerateFileColumnStatsCTEBody`): every row of a file is a value or a NULL,
  so two zeros count nothing. DuckDB up to 1.5 stores them for an `INTERVAL` column.
- **Guards.** Each statistic the condition reads gets an `IS NULL OR` disjunct. A condition
  that reads a bound or `contains_nan`, and not `null_count`, is also guarded by
  `value_count IS NULL OR value_count > 0`, so a file of nothing but NULLs is pruned.
- **Conditions.** `=` is `C BETWEEN min AND max`, `<>` is `NOT (min = C AND max = C)`, the four
  range operators read one bound, `IS NULL` is `null_count > 0`, `IS NOT NULL` is
  `value_count > 0`, `IN` is the `OR` of its equalities. A `null_count` filter on a nested
  column is declined: its file statistics do not show its NULL rows.
- **NaN.** On a floating column, a filter a NaN row can satisfy (`FilterMayMatchNaN`: `>`,
  `>=`, `<>` and `= NaN` in DuckDB's ordering, where NaN is the largest value) is followed by
  `OR contains_nan IS NULL OR contains_nan`. `x = NaN` itself renders `false`, so that guard
  alone decides it. Every other comparison with NaN pushes down nothing.
- **Constants.** A finite numeric is spliced as its text, a `FLOAT` as
  `CAST(<text> AS FLOAT)`; everything else, a non-finite float included, as a quoted literal.
- **Bounds.** Numeric, temporal and boolean bounds go through `TRY_CAST` to the constant's
  type (`CastStatsToTarget`); other types compare as text. A `TIMESTAMPTZ` bound is used only
  if its text carries a UTC offset, and reads as an infinity otherwise.
- **Disjunctions and struct fields.** A disjunction over several columns becomes a tree of
  per-column conditions (`GenerateFilterTreeCondition`), and a filter on a struct field reads
  the statistics of that field's own column id.
- **Bucket partitions.** For a `bucket(N, col)` key and an equality or `IN` on `col`,
  `BuildBucketPartitionPruningClause` adds `(data.partition_id IS DISTINCT FROM <current> OR
  data.data_file_id IN (SELECT data_file_id FROM ducklake_file_partition_value WHERE ...
  partition_value IN (...)))`.
- **PostgreSQL.** For a PostgreSQL catalog the whole statement is sent to the server inside
  `postgres_query(...)`, with PostgreSQL's own spellings (`PostgresMetadataManager`): numeric
  bounds cast with `::`, temporal bounds behind a shape and calendar test, text under
  `COLLATE "C"`, a non-finite constant declined. There, and only there, two or more CTEs are
  declared `AS MATERIALIZED`. Catalogs of every other kind are filtered by DuckDB.

## What this crate does the same way

The statement has the same parts: one CTE per filtered column restricted to
`(column_id, table_id)`, one `LEFT JOIN` per CTE, the no-row case read off a NULL
`data_file_id`, the per-statistic `IS NULL` disjuncts, the `value_count` guard under the same
condition, and the same seven conditions. Zero counts read as NULL, in the CTE and in the
statistics the listing returns for in-memory pruning (`known_count_sql`). `x = NaN` keeps the
files whose `contains_nan` is true or unknown, and other comparisons with NaN push down
nothing. A `null_count` filter on a nested column is declined.

The planner compares a `FLOAT` column with a `DOUBLE` constant as
`CAST(f AS Float64) <= 1.5`. Official's binder narrows the constant instead and pushes the
comparison down, so this crate lowers that form too, when a `FLOAT` widens to exactly the
constant (`Subject::WidenedFloat`).

## Deliberate deviations from official DuckLake

The list is meant to be exhaustive. Each entry says which way it moves the set of files. None
of them makes the catalog query drop a file official's keeps.

**1. The SQL runs in the catalog engine on every backend, so each dialect supplies its own
`TRY_CAST`.** Official filters in DuckDB except for a PostgreSQL catalog. This crate sends SQL
natively to all four engines, where `TRY_CAST` does not exist and a plain `CAST` of a malformed
statistic either aborts the query (PostgreSQL) or silently returns zero (SQLite, MySQL), the
second of which would prune a matching file. Each dialect supplies a NULL-on-unparseable
construct through `StatsSqlDialect::try_cast`, and may decline a type it cannot handle safely,
which drops that comparison. *Keeps more files where a dialect declines:* SQLite declines
`DECIMAL`, whose only fractional type there is a double.

**2. Raw string comparisons force a binary collation.** DuckDB compares text byte-wise and
official adds `COLLATE "C"` for PostgreSQL. A native MySQL catalog defaults to
`utf8mb4_0900_ai_ci`, which is case- and accent-insensitive and would drop files that match.
DataFusion compares `Utf8` byte-wise, so raw comparisons go through
`StatsSqlDialect::collate_binary`. *Same files.*

**3. A float bound is gated on `contains_nan` for every comparison but equality.** Catalog
bounds for a float column exclude NaN. DuckDB normalizes NaN, so there a NaN can only hide
*above* a recorded max, and official's guard covers the filters that reach above it.
DataFusion compares floats with arrow's `total_cmp`, which is sign-sensitive: `-NaN <
-Infinity` is true here and false in DuckDB. A negative NaN therefore sits *below* a recorded
min, and `contains_nan` does not record the sign, so neither bound can be trusted.
`float_bound_is_usable` in `table.rs` gates both bounds for that reason, and
`nan_pruning_barrier` keeps such predicates out of the parquet scan for the same one. A
condition reading a bound on a float column is rendered as
`(contains_nan IS NULL OR contains_nan <> false) OR (<condition>)`. For `>`, `>=` and `<>`
that is official's own guard. Equality is left ungated, as official leaves it: no NaN equals a
finite value under `total_cmp`. *Keeps more files for `<` and `<=`:* a file holding a NaN is
kept whatever its minimum.

**4. A statistic is validated against its encoding before it is used.** Official hands the
stored text to `TRY_CAST`, or to PostgreSQL's input function. An input function is permissive
by design: DuckDB reads `nan`, `epoch` and `0x10` into real values, and PostgreSQL's
`pg_input_is_valid` additionally accepts `today`, `now`, `infinity` and `NaN`. Each casts to
something that then prunes files: a `nan` bound makes `x = 5.0` false for a file whose other
rows match, and a `today` bound would make pruning depend on the wall clock. That is safe
while DuckDB wrote every statistic; a catalog this crate opens may have been written by
anything, including `ducklake_add_files` over a pre-1.11 parquet-mr file whose float min/max
hold NaN. So every dialect admits only the shapes `crate::stats_encode` writes. *Keeps more
files:* a `TIMESTAMPTZ` bound at an offset other than `+00` is one official reads and this
query does not.

**5. A condition that evaluates to SQL `NULL` keeps its file.** Official has no counterpart;
`StatsSqlDialect::keep_when_unknown` wraps every per-column condition. The per-statistic
`IS NULL` disjuncts cannot cover this on their own, because a statistic that is present but
malformed is not NULL while the cast of it is, and the condition sits under `WHERE ... AND`,
where `NULL` excludes the row. Pruning happens only on a definite `false`. *Keeps more files.*

**6. Temporal comparisons happen in the text domain on some dialects.** Official casts. For
PostgreSQL it floors a nanosecond constant to microseconds and widens the bounds by one to
match, because PostgreSQL stores microseconds and *rounds* a longer fraction; SQLite has no
temporal type at all. The canonical encoding is chronologically ordered byte-wise, so
comparing the two strings answers the same question exactly, at full precision, and parses
nothing, so an impossible date cannot raise. It is sound only for that one encoding with a
four-digit year: a year past 9999 has five digits (`12345-01-01` sorts below `2024-01-01`),
one before the common era is marked ` (BC)` after the date, and `.50` sorts above `.5` while
naming the same instant. Anything else is declined. *Same files for the canonical encoding,
more otherwise.*

**7. A non-finite constant pushes down nothing.** Official emits a real comparison for
`x < inf` in DuckDB, and declines it for PostgreSQL. `StatsLiteral::new` refuses it
everywhere: a non-finite constant renders as a quoted literal, which a dialect that coerces
text to numbers reads as zero, and `x < inf` would then prune every file with a non-negative
minimum. *Keeps more files:* `x = 'Infinity'` lists every file.

**8. A constant whose type differs from its column's pushes down nothing when the conversion
could round.** Official casts each bound to the constant's type
(`type ? *type : constant.type()`, with `type` always null from its entry point), which is
exact in practice because DuckDB's binder has already given the constant the column's type.
A `PhysicalExpr` handed to `crate::DuckLakeTable::files_matching` carries no such guarantee.
A constant whose type differs from a float column's, or a float constant on a column of
another type, is refused: the cast would round a bound, and a rounded bound can land on the
constant and fail a strict comparison its file satisfies (an `INTEGER` past 2^53 read as a
`DOUBLE`). The same holds for a `DECIMAL` constant of smaller scale than its column. *Keeps
more files.*

**9. A dialect's conversion of a bound is computed once per file, in the CTE body.** *A
consequence of divergence 1.* Official's CTE is a plain projection of the stored text and its
cast sits in the conditions, so an `IN` list of n values converts the same two strings n times
per file. That is nearly free in DuckDB, where the condition runs over a vectorized column,
and it is not free in a catalog engine evaluating it row by row. Each conversion this crate
needs is therefore emitted once as a CTE output column and the condition names that column.
Measured on PostgreSQL 18 over a synthetic catalog of 8192 files carrying one statistics row
each, with a 32-value `IN` predicate: **roughly twenty times faster**, 2703 ms with the
conversion in the join filter against 127 ms with it in the CTE body, the same 32 rows from
both. Read the ratio, not the milliseconds: every PostgreSQL figure on this page is bound to
that fixture. The raw statistics stay in the projection because the fail-open `IS NULL`
disjuncts read them, so inlining the CTE reproduces the statement with the conversions in the
conditions. *Same files.*

**10. An identity partition key pre-filters the listing.** *Also a consequence of divergence
1.* Official narrows a listing against `ducklake_file_partition_value` only for `BUCKET`
transforms, because hashing destroys ordering so statistics cannot prune a bucket partition,
while for `identity` the statistics path suffices in DuckDB. It does not suffice here: the
statistics path costs one conversion per file however few files a query probes. Extending
official's mechanism to identity keys measured, on the fixture of divergence 9, **roughly
twenty times again**: 127 ms with divergence 9 alone against 6.8 ms with the pre-filter. The
conjunct goes on the outer `WHERE` *and* inside each statistics CTE body, because a
materialized CTE is an optimization fence the outer conjunct cannot reach into: with it only
on the outer `WHERE` the same query still takes 122 ms.

The comparison is on the stored *text*, not on a converted value, and that is the whole of why
it is fast: converting the partition value instead lands back at 117 ms. Text comparison is
sound only while no other spelling of a listed value exists, so four things narrow it. It is
an anti-join rather than `data_file_id IN (...)`, so a file with no row for the key is kept. A
NULL partition value is kept. Only types whose value has one rendering are pushed down at all:
integer and string columns (`PartitionTextMatch`); a float, decimal, boolean or temporal key
pre-filters nothing. And an integer value refutes only once
`StatsSqlDialect::canonical_integer_text` has *positively* proven the stored text is the
canonical spelling, because integer parsers are lenient in ways no blocklist covers: DuckDB
reads `2.0`, `0x2`, `2e0` and whitespace-padded text all as 2, and each of those must keep its
file. A dialect with no way to prove that declines. The values compared against are the
encoding this crate's own write path stored (`split_batches_by_partition` calls
`stats_encode::encode_scalar`, the same function that produces `StatsLiteral::text`). *Same
files as the statistics conditions alone.*

**11. A `FLOAT` constant is compared in the double domain, through the range of doubles that
name it.** Official compares in `FLOAT`: `TRY_CAST(min_value AS FLOAT)` against
`CAST(1e+20 AS FLOAT)`. Not every catalog engine has a single-precision type to cast to, and
every one has a double, so this crate uses one rendering for all four. A `FLOAT` bound read as
a double is not the float it names: `1e+20` is 10^20 as a double, while the `FLOAT` closest to
it, widened, is 1.0000000200408773e+20, and another writer's `1.00000002e+20` reads as a
different double again. Every correctly rounded spelling of a float does read as a double
between the two midpoints to its neighbours, so each comparison is made against a midpoint
instead of the constant: `min < C` becomes `min <= lo(C)`, `max >= C` becomes `max >= lo(C)`,
and so on, see `FloatWindow`. A bound that lies exactly on a midpoint could name either
neighbour, so every edge comparison is non-strict. *Same files, except that a file whose
bound sits exactly on a midpoint is kept.*

A zero constant, `FLOAT` or `DOUBLE`, gets the window around both zeros. DataFusion's
`total_cmp` orders `-0.0` below `0.0`, so `c < 0.0` matches a `-0.0` row and `c <> 0.0` a
`-0.0` one; the catalog engines compare the two zeros equal, and a bound need not carry the
sign of the zero it stands for (a writer records a largest `-0.0` as `0.0`, as the Parquet
specification has it). So `<` and `>` against a zero keep every file with a zero bound, and
`<>` pushes down nothing. *Keeps more files.*

A `DOUBLE` constant other than zero is compared exactly, as official compares it, and is
spliced with an exponent (`4.8024702758086213e-1`) where official splices DuckDB's shortest
text. A literal with an exponent is a double to DuckDB and MySQL and converts to the correctly
rounded double on PostgreSQL, where a fixed-point literal is a numeric; SQLite reads both
spellings alike. *Same files.*

**12. A bucket partition is not pruned.** Official's clause folds each constant through
DuckDB's `bucket()` and compares the result with the stored partition value. This crate does
not compute that hash, and reads a `bucket` partition without pruning on it. *Keeps more
files:* an equality on a bucket key lists every file whose statistics admit the value.

**13. Only a conjunct on one bare column reaches the catalog query.** A disjunction over
several columns and a filter on a struct field are both left to the in-memory pruning that
runs over every listed file. For a disjunction that stage reaches official's answer. For a
struct field it reads the field's bounds only: a file whose structs are all NULL has no bounds
and is kept where official's `value_count` guard drops it, and a NULL test on a field prunes
nothing. *Keeps more files for struct fields.*

**14. The statistics CTE is declared `MATERIALIZED` wherever the engine re-runs an inlined
one.** See the next section. *Same files.*

**15. A disjunction of more than two branches is rendered as a balanced tree of `OR`s.**
Official joins the branches in one flat chain. SQLite parses a flat chain one level deeper per
branch and refuses an expression deeper than 1,000 levels, so an `IN` list of about 1,000 values
would fall back to listing every file. The SQLite provider also leaves out a disjunction of more
than 10,000 branches, because the time to prepare the statement grows faster than linearly with
them. Conditions joined to it with `AND`, and other columns, still prune. *Same files, except that
SQLite keeps more for an `IN` list or `OR` chain of more than 10,000 values.*

## Why the statistics CTE is materialized

The CTE selects the raw `min_value` / `max_value` text and one column per conversion a
condition needs (divergence 9). An engine that inlines the CTE into the join evaluates those
columns wherever the condition names them, so an `IN` list of n values runs the validity test
and the cast of the same two strings n times per file, and the cost of pruning grows with the
product of the table's file count and the predicate's width. `StatsSqlDialect::cte_materialization`
asks for one evaluation per file where that happens.

Official's rule is about a different cost. Its CTE body is a plain projection, and it
materializes only for PostgreSQL and only with two or more CTEs, because PostgreSQL misplans
several inlined statistics joins and rescans the statistics for every surviving file. So the
decision here is made per dialect, on measurement:

- **PostgreSQL** (12 or later, which is where the modifier exists and where a CTE read once
  stopped being a fence): materialized for any number of CTEs. With two or more this is what
  official emits. With one, official inlines and this crate does not, because the conversion
  columns are what inlining multiplies.
- **SQLite** (3.35 or later): materialized. A CTE read once is otherwise flattened into the
  join. On SQLite 3.53 over 8192 files with one statistics row each and a 32-value `IN`
  predicate, the listing takes 8.4 ms materialized and 40.1 ms inlined, best of five runs each.
- **DuckDB**: no modifier, as in official. On DuckDB 2.0.1 the same listing takes 2 ms either
  way over 8192 files and 10 ms either way over 131072.
- **MySQL**: no modifier; the engine has none.

## Pruning outside the catalog query

The files a scan reads are also decided after the listing, and official decides some before
it. The parity test records these as well.

- **In-memory pruning** runs over every listed file with DataFusion's `PruningPredicate`. It
  drops files official lists when official pushes nothing down at all: a comparison with NaN
  other than `=` (no NULL row passes one, and under `total_cmp` only a NaN is at or above
  NaN), and a `FLOAT` column compared with a `DOUBLE` constant no `FLOAT` widens to, which
  official evaluates on the column cast to `DOUBLE`. It also keeps files the catalog query
  could have dropped on a `-inf` or `inf` bound, which it has no value for.
- **Table-level statistics.** DuckDB's optimizer proves some filters false from the table's
  own minimum, maximum and null count and plans no scan, so no file list is built. This crate
  lists the files whose statistics do not rule the filter out, typically those written before
  a column was added.
- **Top-N.** Official orders its file list by the bound a Top-N reads and skips files at open
  against the boundary found so far. Here DataFusion does both; see
  `tests/it/topn_file_pruning_tests.rs`.
