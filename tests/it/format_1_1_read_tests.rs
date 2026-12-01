//! Reads of what official DuckDB stores only in a DuckLake 1.1 catalog.
//!
//! Official writes each catalog here. The crate reads it, and the values must
//! be the ones official reads.

#![cfg(feature = "metadata-duckdb")]

use std::path::Path;
use std::sync::Arc;

use arrow::util::display::{ArrayFormatter, FormatOptions};
use datafusion::prelude::SessionContext;
use datafusion_ducklake::{DuckLakeCatalog, DuckdbMetadataProvider};
use tempfile::TempDir;

use crate::common;

/// Official DuckDB over a new 1.1 catalog at `catalog`, attached as `lake`.
fn official(catalog: &Path, inlining_row_limit: u32) -> duckdb::Connection {
    common::ensure_ducklake_installed();
    let connection = duckdb::Connection::open_in_memory().unwrap();
    connection
        .execute_batch(&format!(
            "LOAD ducklake;
             ATTACH 'ducklake:{}' AS lake
                 (DATA_PATH '{}', DATA_INLINING_ROW_LIMIT {inlining_row_limit});",
            catalog.display(),
            catalog.with_extension("data").display(),
        ))
        .unwrap();
    connection
}

/// The crate over the catalog at `catalog`, registered as `lake`.
fn crate_context(catalog: &Path) -> SessionContext {
    let provider = DuckdbMetadataProvider::new(catalog.to_string_lossy().to_string()).unwrap();
    let context = SessionContext::new();
    context.register_catalog("lake", Arc::new(DuckLakeCatalog::new(provider).unwrap()));
    context
}

/// Every row `sql` returns through the crate, its values as text and `NULL`
/// for a null.
async fn crate_rows(context: &SessionContext, sql: &str) -> Vec<Vec<String>> {
    let batches = context.sql(sql).await.unwrap().collect().await.unwrap();
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = Vec::new();
    for batch in &batches {
        let columns: Vec<_> = batch
            .columns()
            .iter()
            .map(|column| ArrayFormatter::try_new(column, &options).unwrap())
            .collect();
        for row in 0..batch.num_rows() {
            rows.push(
                columns
                    .iter()
                    .map(|column| column.value(row).to_string())
                    .collect(),
            );
        }
    }
    rows
}

fn row(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| value.to_string()).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_null_typed_column_reads_as_nulls() {
    for inlining_row_limit in [0, 10] {
        let directory = TempDir::new().unwrap();
        let catalog = directory.path().join("lake.ducklake");
        let connection = official(&catalog, inlining_row_limit);
        connection
            .execute_batch(
                r#"CREATE TABLE lake.plain AS SELECT NULL AS x, 1 AS y;
                   INSERT INTO lake.plain VALUES (NULL, 2);
                   CREATE TABLE lake.nested (id INT, st STRUCT(n "NULL", v INT), li "NULL"[]);
                   INSERT INTO lake.nested VALUES (1, {'n': NULL, 'v': 7}, [NULL, NULL]);"#,
            )
            .unwrap();
        let stored: String = connection
            .query_row(
                "SELECT column_type FROM __ducklake_metadata_lake.ducklake_column
                 WHERE column_name = 'x'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(stored, "null");
        drop(connection);

        let context = crate_context(&catalog);
        assert_eq!(
            crate_rows(&context, "SELECT x, y FROM lake.main.plain ORDER BY y").await,
            vec![row(&["NULL", "1"]), row(&["NULL", "2"])],
            "inlining row limit {inlining_row_limit}"
        );
        assert_eq!(
            crate_rows(
                &context,
                "SELECT id, st['n'], st['v'], array_length(li) FROM lake.main.nested"
            )
            .await,
            vec![row(&["1", "NULL", "7", "2"])],
            "inlining row limit {inlining_row_limit}"
        );
        assert_eq!(
            crate_rows(&context, "SELECT count(*), count(x) FROM lake.main.plain").await,
            vec![row(&["2", "0"])],
            "inlining row limit {inlining_row_limit}"
        );
    }
}

/// A catalog whose schema `a` holds `b`, which holds `c`, beside a top-level
/// `b`, each with a table `t` of one distinct row.
fn nested_schema_catalog(catalog: &Path) {
    let connection = official(catalog, 0);
    connection
        .execute_batch(
            "CREATE SCHEMA lake.a;
             CREATE SCHEMA lake.a.b;
             CREATE TABLE lake.a.b.t AS SELECT 1 AS x;
             CREATE TABLE lake.a.t AS SELECT 2 AS x;
             CREATE SCHEMA lake.b;
             CREATE TABLE lake.b.t AS SELECT 3 AS x;
             CREATE SCHEMA lake.a.b.c;
             CREATE TABLE lake.a.b.c.t AS SELECT 4 AS x;",
        )
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_nested_schema_reads_by_its_path() {
    let directory = TempDir::new().unwrap();
    let catalog = directory.path().join("lake.ducklake");
    nested_schema_catalog(&catalog);

    let context = crate_context(&catalog);
    let mut schemas = context.catalog("lake").unwrap().schema_names();
    schemas.retain(|schema| schema != "information_schema");
    schemas.sort();
    assert_eq!(schemas, ["a", "a.b", "a.b.c", "b", "main"]);

    for (schema, expected) in [("a", "2"), ("b", "3"), ("\"a.b\"", "1"), ("\"a.b.c\"", "4")] {
        assert_eq!(
            crate_rows(&context, &format!("SELECT x FROM lake.{schema}.t")).await,
            vec![row(&[expected])],
            "schema {schema}"
        );
    }
    // A nested schema is not reachable by its own name alone.
    assert!(context.sql("SELECT x FROM lake.c.t").await.is_err());
}

/// Official DuckDB nests a schema in a catalog this crate created. The crate
/// reads it, and commits nothing while the catalog holds it.
#[cfg(all(feature = "write-duckdb", feature = "write-sqlite"))]
#[tokio::test(flavor = "multi_thread")]
async fn a_writer_refuses_a_catalog_that_holds_a_nested_schema() {
    use datafusion_ducklake::{
        DuckdbMetadataWriter, MetadataWriter, SqliteMetadataProvider, SqliteMetadataWriter,
    };

    common::ensure_ducklake_installed();
    common::ensure_extension_installed("sqlite");
    for sqlite in [false, true] {
        let directory = TempDir::new().unwrap();
        let data = directory.path().join("data");
        let path = directory.path().join("catalog.db");
        let url = format!("sqlite:{}?mode=rwc", path.display());
        if sqlite {
            common::crate_sqlite_catalog(&url, &data).await;
        } else {
            common::crate_duckdb_catalog(&path, &data);
        }
        let official = |sql: &str| {
            let connection = duckdb::Connection::open_in_memory().unwrap();
            connection
                .execute_batch(&format!(
                    "LOAD ducklake; LOAD sqlite;
                     ATTACH 'ducklake:{}{}' AS lake (DATA_PATH '{}', DATA_INLINING_ROW_LIMIT 0);
                     {sql}",
                    if sqlite {
                        "sqlite:"
                    } else {
                        ""
                    },
                    path.display(),
                    data.display(),
                ))
                .unwrap();
        };
        official(
            "CREATE SCHEMA lake.a; CREATE SCHEMA lake.a.b;
             CREATE TABLE lake.a.b.t AS SELECT 1 AS x;",
        );

        {
            let catalog = if sqlite {
                DuckLakeCatalog::new(SqliteMetadataProvider::new(&url).await.unwrap())
            } else {
                DuckLakeCatalog::new(
                    DuckdbMetadataProvider::new(path.display().to_string()).unwrap(),
                )
            };
            let context = SessionContext::new();
            context.register_catalog("lake", Arc::new(catalog.unwrap()));
            assert_eq!(
                crate_rows(&context, "SELECT x FROM lake.\"a.b\".t").await,
                vec![row(&["1"])],
                "sqlite {sqlite}"
            );
        }

        let commit = || async {
            let writer: Arc<dyn MetadataWriter> = if sqlite {
                Arc::new(SqliteMetadataWriter::new(&url).await.unwrap())
            } else {
                Arc::new(DuckdbMetadataWriter::new(path.display().to_string()).unwrap())
            };
            writer.create_snapshot()
        };
        let refused = commit().await.unwrap_err().to_string();
        assert!(
            refused.contains("nested schema"),
            "sqlite {sqlite}: {refused}"
        );

        official("DROP SCHEMA lake.a.b CASCADE;");
        commit().await.unwrap();
    }
}

/// Official merges files written under different schema versions into one
/// file of the latest schema, in a 1.1 catalog only. The merged file reads
/// the same now and at each snapshot before the merge.
#[tokio::test(flavor = "multi_thread")]
async fn a_file_merged_across_schema_versions_reads_at_every_snapshot() {
    let directory = TempDir::new().unwrap();
    let catalog = directory.path().join("lake.ducklake");
    let connection = official(&catalog, 0);
    connection
        .execute_batch(
            "CREATE TABLE lake.t AS SELECT range::INT AS id FROM range(5);
             INSERT INTO lake.t VALUES (5), (6);
             ALTER TABLE lake.t ADD COLUMN label VARCHAR;
             INSERT INTO lake.t VALUES (7, 'seven'), (8, 'eight');",
        )
        .unwrap();
    let merged: (i64, i64) = connection
        .query_row(
            "SELECT files_processed, files_created
             FROM ducklake_merge_adjacent_files('lake', 't')",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(merged, (3, 1));
    let head: i64 = connection
        .query_row("SELECT max(snapshot_id) FROM lake.snapshots()", [], |row| {
            row.get(0)
        })
        .unwrap();

    for snapshot in 1..=head {
        let mut statement = connection
            .prepare(&format!(
                "SELECT COLUMNS(*)::VARCHAR FROM lake.t AT (VERSION => {snapshot}) ORDER BY id"
            ))
            .unwrap();
        let columns = statement
            .query([])
            .unwrap()
            .as_ref()
            .unwrap()
            .column_count();
        let expected: Vec<Vec<String>> = statement
            .query_map([], |row| {
                (0..columns)
                    .map(|column| {
                        row.get::<_, Option<String>>(column)
                            .map(|value| value.unwrap_or_else(|| "NULL".to_string()))
                    })
                    .collect()
            })
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();

        let provider = DuckdbMetadataProvider::new(catalog.to_string_lossy().to_string()).unwrap();
        let context = SessionContext::new();
        context.register_catalog(
            "lake",
            Arc::new(DuckLakeCatalog::with_snapshot(Arc::new(provider), snapshot).unwrap()),
        );
        assert_eq!(
            crate_rows(&context, "SELECT * FROM lake.main.t ORDER BY id").await,
            expected,
            "snapshot {snapshot}"
        );
    }
}

/// The data files of `lake.t` that official's scan for `filter` lists, by
/// base name. Official must read every file it lists.
fn official_files(connection: &duckdb::Connection, filter: &str) -> Vec<String> {
    let plan: String = connection
        .query_row(
            &format!("EXPLAIN (ANALYZE, FORMAT JSON) SELECT id FROM lake.t WHERE {filter}"),
            [],
            |row| row.get(1),
        )
        .unwrap();
    let number = |key: &str| -> usize {
        regex::Regex::new(&format!(r#""{key}":\s*"(\d+)""#))
            .unwrap()
            .captures(&plan)
            .map_or(0, |found| found[1].parse().unwrap())
    };
    let mut files: Vec<String> = regex::Regex::new(r#""Filename\(s\)":\s*"([^"]*)""#)
        .unwrap()
        .captures_iter(&plan)
        .flat_map(|found| {
            found[1]
                .split(", ")
                .filter(|name| !name.is_empty())
                .map(|name| name.rsplit('/').next().unwrap().to_string())
                .collect::<Vec<_>>()
        })
        .collect();
    files.sort();
    assert_eq!(number("Total Files Skipped"), 0, "{filter}:\n{plan}");
    assert_eq!(number("Total Files Read"), files.len(), "{filter}:\n{plan}");
    files
}

/// A file written while its column was `TIMESTAMP` keeps bounds without a UTC
/// offset after the column becomes `TIMESTAMPTZ`. The instant such a bound
/// names depends on the time zone of whoever reads it, so official leaves it
/// unknown and reads the file for every filter on the column. The crate keeps
/// the files official keeps.
///
/// The values of that file depend on the reader's zone too: official converts
/// them at its session's `TimeZone`. The crate has no session time zone and
/// reads them as UTC, so official's session is UTC here and the counts are
/// compared with that session only. The time zone the file was written in
/// changes nothing: a `TIMESTAMP` is stored without one.
#[tokio::test(flavor = "multi_thread")]
async fn bounds_written_before_a_retype_to_timestamptz_prune_no_row() {
    let directory = TempDir::new().unwrap();
    let catalog = directory.path().join("lake.ducklake");
    let connection = official(&catalog, 0);
    connection
        .execute_batch(
            "SET TimeZone = 'UTC';
             CREATE TABLE lake.t (id INTEGER, v TIMESTAMP);
             INSERT INTO lake.t
                 SELECT i, TIMESTAMP '2020-06-15 12:00:00' + INTERVAL (i) SECOND
                 FROM range(4096) r(i);
             BEGIN;
             ALTER TABLE lake.t ALTER COLUMN v TYPE TIMESTAMPTZ;
             INSERT INTO lake.t
                 SELECT 100000 + i, TIMESTAMPTZ '2019-01-01 00:00:00+00' + INTERVAL (i) SECOND
                 FROM range(4096) r(i);
             COMMIT;",
        )
        .unwrap();
    // The data files in the order they were written, by base name.
    let written: Vec<String> = connection
        .prepare(
            "SELECT path FROM __ducklake_metadata_lake.ducklake_data_file ORDER BY data_file_id",
        )
        .unwrap()
        .query_map([], |row| row.get::<_, String>(0))
        .unwrap()
        .map(|path| path.unwrap().rsplit('/').next().unwrap().to_string())
        .collect();
    assert_eq!(written.len(), 2);
    let bounds: (String, String) = connection
        .query_row(
            "SELECT min_value, max_value FROM __ducklake_metadata_lake.ducklake_file_column_stats
             WHERE data_file_id = 0 AND column_id = 2",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(
        bounds,
        (
            "2020-06-15 12:00:00".to_string(),
            "2020-06-15 13:08:15".to_string()
        )
    );

    // Each filter, its row count, and the written files (by position) a scan
    // keeps. The offset-less bounds of the first file, read as UTC, would
    // exclude it from the second and the last filter; it is kept because they
    // are unknown.
    let cases: [(&str, &str, &[usize]); 5] = [
        ("v > TIMESTAMPTZ '2020-06-15 13:00:00+00'", "495", &[0]),
        ("v < TIMESTAMPTZ '2020-06-15 05:00:00+00'", "4096", &[0, 1]),
        ("v > TIMESTAMPTZ '2020-01-01 00:00:00+00'", "4096", &[0]),
        (
            "v >= TIMESTAMPTZ '2020-06-15 12:00:00+00' AND v < TIMESTAMPTZ '2020-06-15 12:00:10+00'",
            "10",
            &[0],
        ),
        ("v < TIMESTAMPTZ '2019-06-01 00:00:00+00'", "4096", &[0, 1]),
    ];
    let kept_files = |kept: &[usize]| {
        let mut files: Vec<String> = kept.iter().map(|file| written[*file].clone()).collect();
        files.sort();
        files
    };
    for (filter, count, kept) in cases {
        let official_count: String = connection
            .query_row(
                &format!("SELECT count(*)::VARCHAR FROM lake.t WHERE {filter}"),
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(official_count, count, "official: {filter}");
        assert_eq!(
            official_files(&connection, filter),
            kept_files(kept),
            "official: {filter}"
        );
    }
    drop(connection);

    let context = crate_context(&catalog);
    for (filter, count, kept) in cases {
        let filter = filter.replace("TIMESTAMPTZ '", "TIMESTAMP WITH TIME ZONE '");
        assert_eq!(
            crate_rows(
                &context,
                &format!("SELECT count(*) FROM lake.main.t WHERE {filter}")
            )
            .await,
            vec![row(&[count])],
            "{filter}"
        );
        let plan = context
            .sql(&format!("SELECT id FROM lake.main.t WHERE {filter}"))
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        // Verbose, so that no file name is elided.
        let plan = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        let mut scanned: Vec<String> = written
            .iter()
            .filter(|file| plan.contains(file.as_str()))
            .cloned()
            .collect();
        scanned.sort();
        assert_eq!(scanned, kept_files(kept), "{filter}:\n{plan}");
    }
}
