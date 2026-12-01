#![cfg(all(feature = "write-duckdb", feature = "write-sqlite"))]
//! Converting a catalog this crate created to a newer DuckLake format gives
//! the catalog official DuckDB's own migration gives, a catalog an earlier
//! release left converts and still reads, and the guards of a catalog's
//! format hold on every single-catalog backend.

use std::path::Path;
use std::sync::Arc;

use arrow::array::{Int32Array, TimestampMicrosecondArray};
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use arrow::record_batch::RecordBatch;
use datafusion_ducklake::catalog_version::DUCKLAKE_FORMAT;
use datafusion_ducklake::{
    DuckLakeFormat, DuckLakeTableWriter, DuckLakeWriteOptions, DuckdbMetadataWriter,
    MetadataWriter, SqliteMetadataWriter,
};
use object_store::local::LocalFileSystem;
use tempfile::TempDir;

use crate::common::{ensure_ducklake_installed, ensure_extension_installed};

/// What DuckLake 1.1 adds to a 1.0 catalog.
const FORMAT_1_1_COLUMNS: [(&str, &str); 7] = [
    ("ducklake_data_file", "row_group_count"),
    ("ducklake_delete_file", "row_group_count"),
    ("ducklake_file_column_stats", "min_is_exact"),
    ("ducklake_file_column_stats", "max_is_exact"),
    ("ducklake_table_column_stats", "min_is_exact"),
    ("ducklake_table_column_stats", "max_is_exact"),
    ("ducklake_schema", "parent_schema_id"),
];

/// A DuckDB connection whose current database is the catalog database at
/// `path`: a DuckDB file, or a SQLite file when `sqlite`.
fn open(path: &Path, sqlite: bool) -> duckdb::Connection {
    if !sqlite {
        return duckdb::Connection::open(path).unwrap();
    }
    open_scanned("sqlite", &path.display().to_string())
}

/// A DuckDB connection whose current database is `target`, attached through
/// the scanner `extension`.
fn open_scanned(extension: &str, target: &str) -> duckdb::Connection {
    let connection = duckdb::Connection::open_in_memory().unwrap();
    connection
        .execute_batch(&format!(
            "LOAD {extension}; ATTACH '{target}' AS catalog (TYPE {extension}); USE catalog;"
        ))
        .unwrap();
    connection
}

async fn write(writer: &Arc<dyn MetadataWriter>, table: &str, ids: Vec<i32>, inline: bool) {
    let instants = ids
        .iter()
        .map(|id| 1_577_836_800_000_000 + i64::from(*id))
        .collect::<Vec<_>>();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new(
            "at",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            true,
        ),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(TimestampMicrosecondArray::from(instants).with_timezone("UTC")),
        ],
    )
    .unwrap();
    let limit = if inline {
        100
    } else {
        0
    };
    DuckLakeTableWriter::new(Arc::clone(writer), Arc::new(LocalFileSystem::new()))
        .unwrap()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(limit))
        .append_table("main", table, &[batch])
        .await
        .unwrap();
}

/// Every table of the catalog at `path`: its columns as `name type`, then its
/// rows, in a fixed order.
fn dump(path: &Path, sqlite: bool) -> Vec<String> {
    dump_catalog(&open(path, sqlite))
}

/// [`dump`] of the current database of `connection`.
fn dump_catalog(connection: &duckdb::Connection) -> Vec<String> {
    let strings = |sql: &str| -> Vec<String> {
        let mut statement = connection.prepare(sql).unwrap();
        statement
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    let mut out = Vec::new();
    for table in strings(
        "SELECT table_name FROM duckdb_tables()
         WHERE database_name = current_database() AND table_name LIKE 'ducklake_%'
         ORDER BY table_name",
    ) {
        out.push(format!("== {table}"));
        out.extend(strings(&format!(
            "SELECT column_name || ' ' || data_type FROM duckdb_columns()
             WHERE database_name = current_database() AND table_name = '{table}'
             ORDER BY column_index"
        )));
        out.extend(strings(&format!(
            "SELECT CAST(t AS VARCHAR) FROM \"{table}\" t ORDER BY ALL"
        )));
    }
    out
}

/// The indexes on the inlined data tables of the catalog at `path`, by name.
fn indexes(path: &Path) -> Vec<String> {
    let connection = duckdb::Connection::open(path).unwrap();
    let mut statement = connection
        .prepare(
            "SELECT index_name FROM duckdb_indexes()
             WHERE table_name LIKE 'ducklake_inlined_data_%' ORDER BY index_name",
        )
        .unwrap();
    statement
        .query_map([], |row| row.get::<_, String>(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

/// Has official DuckDB write, into the DuckLake 1.0 catalog at `target`
/// (attached with `options` after `load`), the tables official's conversion to
/// 1.1 has data to change in, with files under `dir`:
///
/// - `fields`: a struct field added with a default, then renamed;
/// - `widened`: a `FLOAT` column widened to `DOUBLE`, with a file from before
///   and one from after;
/// - `added`: files registered with `ducklake_add_data_files`, which carry a
///   `mapping_id`, holding `DOUBLE`, `TIMESTAMP` and `TIMESTAMPTZ` columns;
/// - `retimed`: a `TIMESTAMP_S` column retyped to `TIMESTAMP`, with a
///   registered file from before and one from after;
/// - `m` and `r`: altered and given inlined rows in one commit, the last.
fn official_writes_history(load: &str, target: &str, options: &str, dir: &Path) {
    let dir = dir.display();
    let run = |limit: usize, sql: &str| {
        duckdb::Connection::open_in_memory()
            .unwrap()
            .execute_batch(&format!(
                "LOAD ducklake; {load} SET TimeZone = 'UTC';
                 ATTACH '{target}' AS lake (DATA_INLINING_ROW_LIMIT {limit}{options});
                 {sql}"
            ))
            .unwrap();
    };
    run(
        10,
        "CREATE TABLE lake.fields (id INT, s STRUCT(a INT));
         INSERT INTO lake.fields VALUES (1, {'a': 1});
         ALTER TABLE lake.fields ADD COLUMN s.z INT DEFAULT 7;
         ALTER TABLE lake.fields RENAME COLUMN s.z TO y;
         INSERT INTO lake.fields VALUES (2, {'a': 2, 'y': 3});",
    );
    run(
        0,
        &format!(
            "COPY (SELECT 1::INT AS id, 0.1::FLOAT AS f,
                          TIMESTAMP_NS '2020-01-01 00:00:00.123456789' AS ts,
                          TIMESTAMPTZ '2020-01-01 00:00:00.123456+00' AS tz)
                 TO '{dir}/added_1.parquet';
             COPY (SELECT 2::INT AS id, 0.7::DOUBLE AS f,
                          TIMESTAMP '2020-01-02 00:00:00.5' AS ts,
                          TIMESTAMPTZ '2020-01-02 00:00:00.5+00' AS tz)
                 TO '{dir}/added_2.parquet';
             COPY (SELECT 1::INT AS id, TIMESTAMP_S '2020-01-01 00:00:01' AS ts)
                 TO '{dir}/seconds.parquet';
             COPY (SELECT 2::INT AS id, TIMESTAMP '2020-01-02 00:00:00.25' AS ts)
                 TO '{dir}/micros.parquet';
             CREATE TABLE lake.widened (id INT, f FLOAT);
             INSERT INTO lake.widened VALUES (1, 0.1), (2, 0.5);
             ALTER TABLE lake.widened ALTER COLUMN f TYPE DOUBLE;
             INSERT INTO lake.widened VALUES (3, 0.7), (4, 0.75);
             CREATE TABLE lake.added (id INT, f DOUBLE, ts TIMESTAMP, tz TIMESTAMPTZ);
             CALL ducklake_add_data_files('lake', 'added', '{dir}/added_1.parquet');
             CALL ducklake_add_data_files('lake', 'added', '{dir}/added_2.parquet');
             INSERT INTO lake.added VALUES
                 (3, 0.25, TIMESTAMP '2020-01-03 00:00:00', TIMESTAMPTZ '2020-01-03 00:00:00+00');
             CREATE TABLE lake.retimed (id INT, ts TIMESTAMP_S);
             CALL ducklake_add_data_files('lake', 'retimed', '{dir}/seconds.parquet');
             ALTER TABLE lake.retimed ALTER COLUMN ts TYPE TIMESTAMP;
             CALL ducklake_add_data_files('lake', 'retimed', '{dir}/micros.parquet');"
        ),
    );
    run(
        10,
        "CREATE TABLE lake.m (a INT);
         CREATE TABLE lake.r (a INT);
         BEGIN;
         ALTER TABLE lake.m ADD COLUMN b INT;
         ALTER TABLE lake.r ADD COLUMN b INT;
         INSERT INTO lake.m VALUES (100, 5);
         INSERT INTO lake.r VALUES (100, 5);
         COMMIT;",
    );
}

/// Edit the catalog [`official_writes_history`] wrote, the current database
/// of `metadata`, into a shape DuckDB 2.0.1 does not write in a 1.0 catalog and
/// DuckLake's 1.0 releases did, which a step of the conversion repairs: a
/// renamed struct field without the defaults it had. DuckDB 1.5.5 writes
/// `NULL, NULL, ''` for `fields.s.y`.
fn drop_renamed_field_defaults(metadata: &duckdb::Connection) {
    metadata
        .execute_batch(
            "UPDATE ducklake_column
             SET initial_default = NULL, default_value = NULL, default_value_type = ''
             WHERE column_name = 'y'",
        )
        .unwrap();
}

/// Edit the catalog [`official_writes_history`] wrote, the current database
/// of `metadata`, into the other such shape: inlined data tables whose schema
/// version has no `ducklake_schema_versions` row. The last commit raises the
/// schema version by two and records the higher one for `m` and `r`, whose
/// inlined data tables are at the lower. That is the catalog of official's
/// `v10_inlined_schema_versions.test`, which DuckDB 1.5.6 wrote; neither
/// DuckDB 1.5.5 nor 2.0.1 writes it.
fn unrecord_inlined_schema_versions(metadata: &duckdb::Connection) {
    let last: i64 = metadata
        .query_row(
            "SELECT max(snapshot_id) FROM ducklake_snapshot",
            [],
            |row| row.get(0),
        )
        .unwrap();
    metadata
        .execute_batch(&format!(
            "UPDATE ducklake_snapshot SET schema_version = schema_version + 1
             WHERE snapshot_id = {last};
             UPDATE ducklake_schema_versions SET schema_version = schema_version + 1
             WHERE begin_snapshot = {last};"
        ))
        .unwrap();
}

/// Give the catalog [`official_writes_history`] wrote the shapes of a
/// DuckLake 1.0 release: [`drop_renamed_field_defaults`], and
/// [`unrecord_inlined_schema_versions`] when `unrecorded`.
fn shape_as_ducklake_1_0_releases(metadata: &duckdb::Connection, unrecorded: bool) {
    drop_renamed_field_defaults(metadata);
    if unrecorded {
        unrecord_inlined_schema_versions(metadata);
    }
}

/// The rows of `table` in a [`dump`].
fn section<'a>(dump: &'a [String], table: &str) -> Vec<&'a str> {
    dump.iter()
        .skip_while(|line| **line != format!("== {table}"))
        .skip(1)
        .take_while(|line| !line.starts_with("== "))
        .filter(|line| line.starts_with('{'))
        .map(String::as_str)
        .collect()
}

/// Panics unless each data step of the conversion changed a row between the
/// dumps `before` and `converted` of the catalog [`official_writes_history`]
/// and [`shape_as_ducklake_1_0_releases`] made; the schema-version step when
/// `unrecorded`.
fn assert_every_data_step_changed_rows(before: &[String], converted: &[String], unrecorded: bool) {
    let count = |dump: &[String], table: &str, needles: &[&str]| {
        section(dump, table)
            .iter()
            .filter(|row| needles.iter().all(|needle| row.contains(needle)))
            .count()
    };
    let added = |table: &str, needles: &[&str]| {
        count(converted, table, needles) as i64 - count(before, table, needles) as i64
    };
    // The schema versions of the inlined data tables of `m` and `r`.
    let recorded = if unrecorded {
        2
    } else {
        0
    };
    assert_eq!(
        added("ducklake_schema_versions", &[]),
        recorded,
        "{converted:#?}"
    );
    // The defaults of the renamed field.
    let renamed = ["ducklake_column", "'column_name': y"];
    let lost = ["'initial_default': NULL", "'default_value': NULL"];
    let restored = ["'initial_default': 7", "'default_value': 7", "'default_value_type': literal"];
    assert_eq!(count(before, renamed[0], &renamed[1..]), 1, "{before:#?}");
    assert_eq!(
        count(before, renamed[0], &[renamed[1], lost[0], lost[1]]),
        1,
        "{before:#?}"
    );
    assert_eq!(
        count(
            converted,
            renamed[0],
            &[renamed[1], restored[0], restored[1], restored[2]]
        ),
        1,
        "{converted:#?}"
    );
    // File bounds: the minimum of the widened column's later file, both of
    // the registered `DOUBLE` file's, both of each registered `TIMESTAMPTZ`
    // file's, and both of the `TIMESTAMP` file registered after the retype.
    assert_eq!(
        added("ducklake_file_column_stats", &["'min_value': NULL"]),
        5,
        "{converted:#?}"
    );
    assert_eq!(
        added("ducklake_file_column_stats", &["'max_value': NULL"]),
        4,
        "{converted:#?}"
    );
    // Table bounds merged from them: `widened.f`, and `added`'s `f`, `ts`, `tz`.
    assert_eq!(
        added(
            "ducklake_table_column_stats",
            &["'min_value': NULL", "'max_value': NULL"]
        ),
        4,
        "{converted:#?}"
    );
}

/// Create `table` with one column of `data_type` and no rows.
async fn create(
    writer: &Arc<dyn MetadataWriter>,
    table: &str,
    data_type: DataType,
) -> datafusion_ducklake::Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new("value", data_type, true)]));
    DuckLakeTableWriter::new(Arc::clone(writer), Arc::new(LocalFileSystem::new()))
        .unwrap()
        .append_table("main", table, &[RecordBatch::new_empty(schema)])
        .await
        .map(|_| ())
}

/// Official creates a `TIMESTAMPTZ_NS` column only in a 1.1 catalog. A 1.0
/// catalog refuses a new one, top-level or nested, until it is converted.
#[tokio::test(flavor = "multi_thread")]
async fn a_format_1_0_catalog_refuses_a_new_timestamptz_ns_column() {
    ensure_extension_installed("sqlite");
    let zoned_ns = || DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into()));
    let nested = || DataType::Struct(vec![Field::new("at", zoned_ns(), true)].into());
    for sqlite in [false, true] {
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("catalog.db");
        let data_path = temp.path().join("data");
        let location = if sqlite {
            format!("sqlite:{}?mode=rwc", path.display())
        } else {
            path.display().to_string()
        };
        let open = |init: bool| {
            let location = location.clone();
            async move {
                let writer: Arc<dyn MetadataWriter> = match (sqlite, init) {
                    (true, true) => Arc::new(
                        SqliteMetadataWriter::new_with_init_format(&location, DuckLakeFormat::V1_0)
                            .await
                            .unwrap(),
                    ),
                    (true, false) => Arc::new(SqliteMetadataWriter::new(&location).await.unwrap()),
                    (false, true) => Arc::new(
                        DuckdbMetadataWriter::new_with_init_format(location, DuckLakeFormat::V1_0)
                            .unwrap(),
                    ),
                    (false, false) => Arc::new(DuckdbMetadataWriter::new(location).unwrap()),
                };
                writer
            }
        };
        open(true)
            .await
            .set_data_path(data_path.to_str().unwrap())
            .unwrap();

        {
            let writer = open(false).await;
            for (table, data_type) in [("top", zoned_ns()), ("inside", nested())] {
                let refused = create(&writer, table, data_type)
                    .await
                    .unwrap_err()
                    .to_string();
                assert!(
                    refused.contains("DuckLake 1.0 does not support the TIMESTAMPTZ_NS type"),
                    "sqlite {sqlite}: {refused}"
                );
            }
            create(
                &writer,
                "unzoned",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
            )
            .await
            .unwrap();
        }

        if sqlite {
            SqliteMetadataWriter::migrate_to_ducklake_format(&location)
                .await
                .unwrap();
        } else {
            DuckdbMetadataWriter::migrate_to_ducklake_format(location.as_str()).unwrap();
        }
        let writer = open(false).await;
        create(&writer, "top", zoned_ns()).await.unwrap();
        create(&writer, "inside", nested()).await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_crate_converts_a_duckdb_catalog_as_official_does() {
    converts_a_duckdb_catalog_as_official_does(false).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_crate_records_unrecorded_schema_versions_of_a_duckdb_catalog_as_official_does() {
    converts_a_duckdb_catalog_as_official_does(true).await;
}

/// The crate converts a 1.0 catalog holding its own tables and
/// [`official_writes_history`]'s, shaped as a DuckLake 1.0 release left them,
/// to the catalog official's migration makes of a copy, table by table.
/// `unrecorded` adds the shape of [`unrecord_inlined_schema_versions`].
async fn converts_a_duckdb_catalog_as_official_does(unrecorded: bool) {
    ensure_ducklake_installed();
    let temp = TempDir::new().unwrap();
    let crate_path = temp.path().join("crate.db");
    let official_path = temp.path().join("official.db");
    let data_path = temp.path().join("data");
    let location = crate_path.to_str().unwrap();

    {
        let writer =
            DuckdbMetadataWriter::new_with_init_format(location, DuckLakeFormat::V1_0).unwrap();
        writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    }
    {
        let writer: Arc<dyn MetadataWriter> =
            Arc::new(DuckdbMetadataWriter::new(location).unwrap());
        write(&writer, "inlined", vec![1, 2, 3], true).await;
        write(&writer, "inlined", vec![4], true).await;
        write(&writer, "filed", vec![5, 6], false).await;
        writer
            .set_inlined_index_columns(1, &["id".to_string()])
            .unwrap();
        write(&writer, "inlined", vec![7], true).await;
    }
    official_writes_history("", &format!("ducklake:{location}"), "", temp.path());
    shape_as_ducklake_1_0_releases(&open(&crate_path, false), unrecorded);
    std::fs::copy(&crate_path, &official_path).unwrap();
    let before = dump(&crate_path, false);
    assert!(before.contains(&"row_id BIGINT".to_string()), "{before:#?}");

    for _ in 0..2 {
        DuckdbMetadataWriter::migrate_to_ducklake_format(location).unwrap();
    }
    // Official's migration alters no table an index depends on, so its copy
    // gives the indexes up; the crate's conversion keeps them.
    let indexed = indexes(&crate_path);
    assert_eq!(indexed.len(), 1, "{indexed:?}");
    {
        let connection = duckdb::Connection::open(&official_path).unwrap();
        for index in indexes(&official_path) {
            connection
                .execute_batch(&format!("DROP INDEX \"{index}\""))
                .unwrap();
        }
    }
    {
        let official = duckdb::Connection::open_in_memory().unwrap();
        official
            .execute_batch(&format!(
                "LOAD ducklake;
                 ATTACH 'ducklake:{}' AS lake (AUTOMATIC_MIGRATION true);
                 DETACH lake;",
                official_path.display()
            ))
            .unwrap();
    }

    let converted = dump(&crate_path, false);
    assert!(converted.contains(&"_ducklake_row_id BIGINT".to_string()));
    assert!(converted.contains(&format!(
        "{{'key': version, 'value': {DUCKLAKE_FORMAT}, 'scope': NULL, 'scope_id': NULL}}"
    )));
    assert_eq!(converted, dump(&official_path, false));
    assert_every_data_step_changed_rows(&before, &converted, unrecorded);
    assert_eq!(indexes(&crate_path), indexed);

    // The converted catalog is written in its new format.
    let writer: Arc<dyn MetadataWriter> = Arc::new(DuckdbMetadataWriter::new(location).unwrap());
    write(&writer, "inlined", vec![8], true).await;
}

/// A SQLite catalog in the DuckLake 1.0 shape under `dir`, holding tables
/// the crate wrote, then [`official_writes_history`]'s, shaped by
/// [`shape_as_ducklake_1_0_releases`]. Returns its file.
async fn sqlite_catalog_with_history(dir: &Path, unrecorded: bool) -> std::path::PathBuf {
    let path = dir.join("crate.db");
    let data_path = dir.join("data");
    let location = format!("sqlite:{}?mode=rwc", path.display());
    {
        let writer = SqliteMetadataWriter::new_with_init_format(&location, DuckLakeFormat::V1_0)
            .await
            .unwrap();
        writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    }
    {
        let writer: Arc<dyn MetadataWriter> =
            Arc::new(SqliteMetadataWriter::new(&location).await.unwrap());
        write(&writer, "inlined", vec![1, 2, 3], true).await;
        write(&writer, "inlined", vec![4], true).await;
        write(&writer, "filed", vec![5, 6], false).await;
        writer
            .set_inlined_index_columns(1, &["id".to_string()])
            .unwrap();
        write(&writer, "inlined", vec![7], true).await;
    }
    official_writes_history(
        "LOAD sqlite;",
        &format!("ducklake:sqlite:{}", path.display()),
        "",
        dir,
    );
    shape_as_ducklake_1_0_releases(&open(&path, true), unrecorded);
    path
}

/// Official DuckDB's own conversion of the SQLite catalog at `path`.
fn official_converts_sqlite(path: &Path) {
    duckdb::Connection::open_in_memory()
        .unwrap()
        .execute_batch(&format!(
            "LOAD ducklake; LOAD sqlite;
             ATTACH 'ducklake:sqlite:{}' AS lake (AUTOMATIC_MIGRATION true);
             DETACH lake;",
            path.display()
        ))
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn the_crate_converts_a_sqlite_catalog_as_official_does() {
    converts_a_sqlite_catalog_as_official_does(false).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_crate_records_unrecorded_schema_versions_of_a_sqlite_catalog_as_official_does() {
    converts_a_sqlite_catalog_as_official_does(true).await;
}

/// The crate converts a 1.0 catalog holding its own tables and
/// [`official_writes_history`]'s, shaped as a DuckLake 1.0 release left them,
/// to the catalog official's migration makes of a copy, table by table.
/// `unrecorded` adds the shape of [`unrecord_inlined_schema_versions`].
async fn converts_a_sqlite_catalog_as_official_does(unrecorded: bool) {
    ensure_ducklake_installed();
    ensure_extension_installed("sqlite");
    let temp = TempDir::new().unwrap();
    let crate_path = sqlite_catalog_with_history(temp.path(), unrecorded).await;
    let official_path = temp.path().join("official.db");
    let location = format!("sqlite:{}?mode=rwc", crate_path.display());
    std::fs::copy(&crate_path, &official_path).unwrap();
    let before = dump(&crate_path, true);
    assert!(before.contains(&"row_id BIGINT".to_string()), "{before:#?}");

    for _ in 0..2 {
        SqliteMetadataWriter::migrate_to_ducklake_format(&location)
            .await
            .unwrap();
    }
    official_converts_sqlite(&official_path);

    let converted = dump(&crate_path, true);
    assert!(converted.contains(&"_ducklake_row_id BIGINT".to_string()));
    assert_eq!(converted, dump(&official_path, true));
    assert_every_data_step_changed_rows(&before, &converted, unrecorded);

    let writer: Arc<dyn MetadataWriter> =
        Arc::new(SqliteMetadataWriter::new(&location).await.unwrap());
    write(&writer, "inlined", vec![8], true).await;
}

#[cfg(feature = "write-postgres")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn the_crate_converts_a_postgres_catalog_as_official_does() {
    converts_a_postgres_catalog_as_official_does(false).await;
}

#[cfg(feature = "write-postgres")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn the_crate_records_unrecorded_schema_versions_of_a_postgres_catalog_as_official_does() {
    converts_a_postgres_catalog_as_official_does(true).await;
}

/// The crate converts a 1.0 catalog holding its own tables and
/// [`official_writes_history`]'s, shaped as a DuckLake 1.0 release left them,
/// to the catalog official's migration makes of a copy, table by table.
/// `unrecorded` adds the shape of [`unrecord_inlined_schema_versions`].
#[cfg(feature = "write-postgres")]
async fn converts_a_postgres_catalog_as_official_does(unrecorded: bool) {
    use datafusion_ducklake::PostgresSingleCatalogMetadataWriter;
    use sqlx::{Connection, PgConnection};
    use testcontainers::runners::AsyncRunner;
    use testcontainers_modules::postgres::Postgres;

    ensure_ducklake_installed();
    ensure_extension_installed("postgres");
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    let container = Postgres::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let url =
        |database: &str| format!("postgresql://postgres:postgres@127.0.0.1:{port}/{database}");
    let scanned = |database: &str| {
        open_scanned(
            "postgres",
            &format!(
                "host=127.0.0.1 port={port} user=postgres password=postgres dbname={database}"
            ),
        )
    };
    let location = url("postgres");

    {
        let writer = PostgresSingleCatalogMetadataWriter::new_with_init_format(
            &location,
            DuckLakeFormat::V1_0,
        )
        .await
        .unwrap();
        writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    }
    {
        let writer: Arc<dyn MetadataWriter> = Arc::new(
            PostgresSingleCatalogMetadataWriter::new(&location)
                .await
                .unwrap(),
        );
        write(&writer, "inlined", vec![1, 2, 3], true).await;
        write(&writer, "inlined", vec![4], true).await;
        write(&writer, "filed", vec![5, 6], false).await;
        write(&writer, "inlined", vec![7], true).await;
    }
    official_writes_history(
        "LOAD postgres;",
        &format!(
            "ducklake:postgres:host=127.0.0.1 port={port} user=postgres password=postgres \
             dbname=postgres"
        ),
        "",
        temp.path(),
    );
    shape_as_ducklake_1_0_releases(&scanned("postgres"), unrecorded);
    // Official migrates a copy of the database.
    {
        let mut admin = PgConnection::connect(&url("template1")).await.unwrap();
        sqlx::query(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity
             WHERE datname = 'postgres' AND pid <> pg_backend_pid()",
        )
        .execute(&mut admin)
        .await
        .unwrap();
        sqlx::query("CREATE DATABASE official TEMPLATE postgres")
            .execute(&mut admin)
            .await
            .unwrap();
    }
    let before = dump_catalog(&scanned("postgres"));
    assert!(before.contains(&"row_id BIGINT".to_string()), "{before:#?}");

    for _ in 0..2 {
        PostgresSingleCatalogMetadataWriter::migrate_to_ducklake_format(&location)
            .await
            .unwrap();
    }
    {
        let official = duckdb::Connection::open_in_memory().unwrap();
        official
            .execute_batch(&format!(
                "LOAD ducklake; LOAD postgres;
                 ATTACH 'ducklake:postgres:host=127.0.0.1 port={port} user=postgres \
                         password=postgres dbname=official' AS lake (AUTOMATIC_MIGRATION true);
                 DETACH lake;"
            ))
            .unwrap();
    }

    let converted = dump_catalog(&scanned("postgres"));
    assert!(converted.contains(&"_ducklake_row_id BIGINT".to_string()));
    assert_eq!(converted, dump_catalog(&scanned("official")));
    assert_every_data_step_changed_rows(&before, &converted, unrecorded);

    let writer: Arc<dyn MetadataWriter> = Arc::new(
        PostgresSingleCatalogMetadataWriter::new(&location)
            .await
            .unwrap(),
    );
    write(&writer, "inlined", vec![8], true).await;
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn the_crate_converts_a_mysql_catalog_as_official_does() {
    use datafusion_ducklake::MySqlMetadataWriter;
    use sqlx::{AssertSqlSafe, Connection, MySqlConnection};
    use testcontainers::runners::AsyncRunner;
    use testcontainers_modules::mysql::Mysql;

    ensure_ducklake_installed();
    ensure_extension_installed("mysql");
    let temp = TempDir::new().unwrap();
    let data_path = temp.path().join("data");
    let container = Mysql::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let location = format!("mysql://root@127.0.0.1:{port}/test");
    let scanned = |database: &str| {
        open_scanned(
            "mysql",
            &format!("host=127.0.0.1 port={port} user=root database={database}"),
        )
    };

    {
        let writer = MySqlMetadataWriter::new_with_init_format(&location, DuckLakeFormat::V1_0)
            .await
            .unwrap();
        writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    }
    let mut connection = MySqlConnection::connect(&location).await.unwrap();
    {
        let writer: Arc<dyn MetadataWriter> =
            Arc::new(MySqlMetadataWriter::new(&location).await.unwrap());
        write(&writer, "inlined", vec![1, 2, 3], true).await;
        write(&writer, "inlined", vec![4], true).await;
        write(&writer, "filed", vec![5, 6], false).await;
        writer
            .set_inlined_index_columns(1, &["id".to_string()])
            .unwrap();
        write(&writer, "inlined", vec![7], true).await;
    }
    // Official migrates a copy of the database.
    sqlx::query("CREATE DATABASE official")
        .execute(&mut connection)
        .await
        .unwrap();
    let tables: Vec<String> = sqlx::query_scalar(
        "SELECT CAST(table_name AS CHAR) FROM information_schema.tables
         WHERE table_schema = 'test'",
    )
    .fetch_all(&mut connection)
    .await
    .unwrap();
    for table in tables {
        for statement in [
            format!("CREATE TABLE official.`{table}` LIKE test.`{table}`"),
            format!("INSERT INTO official.`{table}` SELECT * FROM test.`{table}`"),
        ] {
            sqlx::query(AssertSqlSafe(statement))
                .execute(&mut connection)
                .await
                .unwrap();
        }
    }
    let before = dump_catalog(&scanned("test"));
    assert!(before.contains(&"row_id BIGINT".to_string()), "{before:#?}");

    for _ in 0..2 {
        MySqlMetadataWriter::migrate_to_ducklake_format(&location)
            .await
            .unwrap();
    }
    let official = duckdb::Connection::open_in_memory()
        .unwrap()
        .execute_batch(&format!(
            "LOAD ducklake; LOAD mysql;
             ATTACH 'ducklake:mysql:host=127.0.0.1 port={port} user=root database=official'
                 AS lake (AUTOMATIC_MIGRATION true, METADATA_SCHEMA 'official');
             DETACH lake;"
        ));

    let converted = dump_catalog(&scanned("test"));
    for column in ["_ducklake_row_id BIGINT", "row_group_count BIGINT", "parent_schema_id BIGINT"] {
        assert!(
            converted.contains(&column.to_string()),
            "{column}: {converted:#?}"
        );
    }
    assert!(converted.contains(&"== ducklake_view_column_tag".to_string()));
    assert!(!converted.contains(&"row_id BIGINT".to_string()));
    match official {
        Ok(()) => assert_eq!(converted, dump_catalog(&scanned("official"))),
        // DuckDB 2.0.1 cannot convert a MySQL catalog. One statement of its
        // migration is not MySQL's `UPDATE`: "Failed to prepare MySQL query:
        // Column 'initial_default' in field list is ambiguous". The rows are
        // compared with official's in
        // `the_crate_converts_a_mysql_catalog_as_official_converts_its_sqlite_copy`.
        Err(error) => assert!(
            error
                .to_string()
                .contains("Failed to restore the defaults of renamed struct fields"),
            "{error}"
        ),
    }

    let writer: Arc<dyn MetadataWriter> =
        Arc::new(MySqlMetadataWriter::new(&location).await.unwrap());
    write(&writer, "inlined", vec![8], true).await;
}

/// Every catalog table of the current database of `connection` as its column
/// names and its rows, each value as text and a boolean as `0` or `1`, so
/// catalogs on two backends compare. The columns that hold a time are left
/// out, and an inlined data table gives its column names and row count.
#[cfg(feature = "write-mysql")]
fn comparable(connection: &duckdb::Connection) -> Vec<String> {
    let strings = |sql: &str| -> Vec<String> {
        let mut statement = connection.prepare(sql).unwrap();
        statement
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    let mut out = Vec::new();
    for table in strings(
        "SELECT table_name FROM duckdb_tables()
         WHERE database_name = current_database() AND table_name LIKE 'ducklake_%'
         ORDER BY table_name",
    ) {
        let columns = strings(&format!(
            "SELECT column_name FROM duckdb_columns()
             WHERE database_name = current_database() AND table_name = '{table}'
             AND column_name NOT IN ('snapshot_time', 'schedule_start')
             ORDER BY column_name"
        ));
        out.push(format!("== {table}"));
        out.push(columns.join(" "));
        if table.starts_with("ducklake_inlined_data_") && table != "ducklake_inlined_data_tables" {
            out.extend(strings(&format!(
                "SELECT CAST(count(*) AS VARCHAR) FROM \"{table}\""
            )));
            continue;
        }
        let values = columns
            .iter()
            .map(|column| {
                format!(
                    "CASE CAST(\"{column}\" AS VARCHAR) WHEN 'true' THEN '1' WHEN 'false' \
                     THEN '0' ELSE CAST(\"{column}\" AS VARCHAR) END AS \"{column}\""
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        out.extend(strings(&format!(
            "SELECT CAST(t AS VARCHAR) FROM (SELECT {values} FROM \"{table}\") t ORDER BY ALL"
        )));
    }
    out
}

/// Official DuckDB neither writes [`official_writes_history`] to a MySQL
/// catalog (its connector refuses the `UPDATE` a write to an existing table
/// runs) nor converts one, so the rows the conversion's data steps change
/// reach MySQL another way: every row of the SQLite catalog of
/// [`sqlite_catalog_with_history`] is copied into a 1.0 catalog the crate
/// created on MySQL, and each inlined data table is created there from its
/// SQLite one. The crate converts that MySQL catalog and official the SQLite
/// one, and the two then hold the same rows in every catalog table.
///
/// Not what a MySQL writer leaves: the inlined data tables have the column
/// types DuckDB's MySQL connector gives a copied table.
#[cfg(feature = "write-mysql")]
async fn converts_a_mysql_catalog_as_official_converts_its_sqlite_copy(unrecorded: bool) {
    ensure_ducklake_installed();
    ensure_extension_installed("sqlite");
    let temp = TempDir::new().unwrap();
    let sqlite_path = sqlite_catalog_with_history(temp.path(), unrecorded).await;
    let store = Store::start(Kind::Mysql).await;
    drop(
        datafusion_ducklake::MySqlMetadataWriter::new_with_init_format(
            &store.url(),
            DuckLakeFormat::V1_0,
        )
        .await
        .unwrap(),
    );
    {
        let both = store.metadata();
        both.execute_batch(&format!(
            "LOAD sqlite; ATTACH '{}' AS source (TYPE sqlite, READ_ONLY);",
            sqlite_path.display()
        ))
        .unwrap();
        let names = |database: &str| -> Vec<String> {
            let mut statement = both
                .prepare(&format!(
                    "SELECT table_name FROM duckdb_tables()
                     WHERE database_name = {database} AND table_name LIKE 'ducklake_%'
                     ORDER BY table_name"
                ))
                .unwrap();
            statement
                .query_map([], |row| row.get(0))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap()
        };
        let created = names("current_database()");
        for table in names("'source'") {
            let copy = if created.contains(&table) {
                format!(
                    "DELETE FROM \"{table}\";
                     INSERT INTO \"{table}\" BY NAME SELECT * FROM source.\"{table}\";"
                )
            } else {
                format!("CREATE TABLE \"{table}\" AS SELECT * FROM source.\"{table}\";")
            };
            both.execute_batch(&copy)
                .unwrap_or_else(|error| panic!("{table}: {error}"));
        }
    }
    let before = comparable(&store.metadata());
    assert_eq!(before, comparable(&open(&sqlite_path, true)));

    for _ in 0..2 {
        store.migrate_format().await.unwrap();
    }
    official_converts_sqlite(&sqlite_path);

    let converted = comparable(&store.metadata());
    assert_eq!(converted, comparable(&open(&sqlite_path, true)));
    assert_every_data_step_changed_rows(&before, &converted, unrecorded);
    assert_eq!(store.metadata_values("version"), [DUCKLAKE_FORMAT]);
}

/// Several conversions of one MySQL catalog at once all succeed: each runs
/// alone, and one that finds the catalog converted leaves it alone.
#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn concurrent_conversions_of_a_mysql_catalog_all_succeed() {
    let store = Store::start(Kind::Mysql).await;
    datafusion_ducklake::MySqlMetadataWriter::new_with_init_format(
        &store.url(),
        DuckLakeFormat::V1_0,
    )
    .await
    .unwrap()
    .set_data_path(&store.data_path())
    .unwrap();
    let tables = ["a", "b", "c", "d", "e", "f"];
    for (id, table) in (1..).zip(tables) {
        store.append(table, &[id, id + 100], true).await;
    }
    let url = store.url();
    let runs = (0..4)
        .map(|_| datafusion_ducklake::MySqlMetadataWriter::migrate_to_ducklake_format(&url))
        .collect::<Vec<_>>();
    for result in futures::future::join_all(runs).await {
        result.unwrap();
    }
    assert_eq!(store.metadata_values("version"), [DUCKLAKE_FORMAT]);
    for (id, table) in (1..).zip(tables) {
        let ids = store
            .crate_rows(table, "")
            .await
            .into_iter()
            .map(|row| row.0)
            .collect::<Vec<_>>();
        assert_eq!(ids, [id, id + 100], "{table}");
    }
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn the_crate_converts_a_mysql_catalog_as_official_converts_its_sqlite_copy() {
    converts_a_mysql_catalog_as_official_converts_its_sqlite_copy(false).await;
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn the_crate_records_unrecorded_schema_versions_of_a_mysql_catalog_as_official_does() {
    converts_a_mysql_catalog_as_official_converts_its_sqlite_copy(true).await;
}

/// A metadata backend of the single-catalog layout.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    DuckDb,
    Sqlite,
    #[cfg(feature = "write-postgres")]
    Postgres,
    #[cfg(feature = "write-mysql")]
    Mysql,
}

/// What keeps a [`Store`]'s metadata database alive.
enum Server {
    File,
    #[cfg(feature = "write-postgres")]
    Postgres {
        _container: testcontainers::ContainerAsync<testcontainers_modules::postgres::Postgres>,
    },
    #[cfg(feature = "write-mysql")]
    Mysql {
        _container: testcontainers::ContainerAsync<testcontainers_modules::mysql::Mysql>,
    },
}

/// One metadata database of `kind` and a data directory, holding whatever
/// catalog a test puts there.
struct Store {
    kind: Kind,
    temp: TempDir,
    port: u16,
    _server: Server,
}

/// `id`, `at` in microseconds since the epoch, `ratio` widened, `name`.
type Row = (i32, i64, f64, Option<String>);

/// The row [`rows_batch`] writes for `id`.
fn row(id: i32) -> Row {
    (
        id,
        1_577_836_800_000_000 + i64::from(id) * 1_000_001,
        f64::from(id as f32 + 0.1),
        (id % 3 != 0).then(|| format!("n{id}")),
    )
}

/// `(id INT, at TIMESTAMPTZ, ratio FLOAT, name VARCHAR)` rows, one per id.
fn rows_batch(ids: &[i32]) -> RecordBatch {
    use arrow::array::{Float32Array, StringArray};
    let rows = ids.iter().map(|id| row(*id)).collect::<Vec<_>>();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new(
            "at",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            true,
        ),
        Field::new("ratio", DataType::Float32, true),
        Field::new("name", DataType::Utf8, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids.to_vec())),
            Arc::new(
                TimestampMicrosecondArray::from(rows.iter().map(|row| row.1).collect::<Vec<_>>())
                    .with_timezone("UTC"),
            ),
            Arc::new(Float32Array::from(
                ids.iter().map(|id| *id as f32 + 0.1).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|row| row.3.clone()).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
}

impl Store {
    async fn start(kind: Kind) -> Self {
        let (port, server) = match kind {
            Kind::DuckDb | Kind::Sqlite => (0, Server::File),
            #[cfg(feature = "write-postgres")]
            Kind::Postgres => {
                use testcontainers::runners::AsyncRunner;
                let container = testcontainers_modules::postgres::Postgres::default()
                    .start()
                    .await
                    .unwrap();
                (
                    container.get_host_port_ipv4(5432).await.unwrap(),
                    Server::Postgres {
                        _container: container,
                    },
                )
            },
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => {
                use testcontainers::runners::AsyncRunner;
                let container = testcontainers_modules::mysql::Mysql::default()
                    .start()
                    .await
                    .unwrap();
                (
                    container.get_host_port_ipv4(3306).await.unwrap(),
                    Server::Mysql {
                        _container: container,
                    },
                )
            },
        };
        let store = Self {
            kind,
            temp: TempDir::new().unwrap(),
            port,
            _server: server,
        };
        std::fs::create_dir_all(store.data_path()).unwrap();
        ensure_ducklake_installed();
        if let Some(extension) = store.scanner() {
            ensure_extension_installed(extension);
        }
        store
    }

    fn data_path(&self) -> String {
        self.temp.path().join("data").display().to_string()
    }

    fn file(&self) -> String {
        self.temp.path().join("catalog.db").display().to_string()
    }

    /// The DuckDB extension that reads the metadata database, for a server
    /// or SQLite one.
    fn scanner(&self) -> Option<&'static str> {
        match self.kind {
            Kind::DuckDb => None,
            Kind::Sqlite => Some("sqlite"),
            #[cfg(feature = "write-postgres")]
            Kind::Postgres => Some("postgres"),
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => Some("mysql"),
        }
    }

    /// What the crate's writers and providers connect to.
    fn url(&self) -> String {
        match self.kind {
            Kind::DuckDb => self.file(),
            Kind::Sqlite => format!("sqlite:{}?mode=rwc", self.file()),
            #[cfg(feature = "write-postgres")]
            Kind::Postgres => format!(
                "postgresql://postgres:postgres@127.0.0.1:{}/postgres",
                self.port
            ),
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => format!("mysql://root@127.0.0.1:{}/test", self.port),
        }
    }

    /// What a DuckDB scanner attaches.
    fn scanner_target(&self) -> String {
        match self.kind {
            Kind::DuckDb | Kind::Sqlite => self.file(),
            #[cfg(feature = "write-postgres")]
            Kind::Postgres => format!(
                "host=127.0.0.1 port={} user=postgres password=postgres dbname=postgres",
                self.port
            ),
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => format!("host=127.0.0.1 port={} user=root database=test", self.port),
        }
    }

    /// A DuckDB connection whose current database is the metadata database.
    fn metadata(&self) -> duckdb::Connection {
        match self.scanner() {
            None => duckdb::Connection::open(self.file()).unwrap(),
            Some(extension) => open_scanned(extension, &self.scanner_target()),
        }
    }

    /// Run `;`-separated statements on the metadata database itself.
    async fn execute(&self, sql: &str) {
        let statements = sql
            .split(';')
            .map(str::trim)
            .filter(|statement| !statement.is_empty());
        match self.kind {
            Kind::DuckDb => duckdb::Connection::open(self.file())
                .unwrap()
                .execute_batch(sql)
                .unwrap(),
            Kind::Sqlite => {
                let pool = sqlx::SqlitePool::connect(&self.url()).await.unwrap();
                sqlx::raw_sql(sqlx::AssertSqlSafe(sql.to_string()))
                    .execute(&pool)
                    .await
                    .unwrap();
                pool.close().await;
            },
            #[cfg(feature = "write-postgres")]
            Kind::Postgres => {
                let pool = sqlx::PgPool::connect(&self.url()).await.unwrap();
                for statement in statements {
                    sqlx::query(sqlx::AssertSqlSafe(statement.to_string()))
                        .execute(&pool)
                        .await
                        .unwrap();
                }
                pool.close().await;
            },
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => {
                let pool = sqlx::MySqlPool::connect(&self.url()).await.unwrap();
                for statement in statements {
                    sqlx::query(sqlx::AssertSqlSafe(statement.to_string()))
                        .execute(&pool)
                        .await
                        .unwrap();
                }
                pool.close().await;
            },
        }
    }

    /// The crate's writer, creating the catalog when `init`.
    async fn writer(&self, init: bool) -> datafusion_ducklake::Result<Arc<dyn MetadataWriter>> {
        let url = self.url();
        Ok(match (self.kind, init) {
            (Kind::DuckDb, true) => Arc::new(DuckdbMetadataWriter::new_with_init(url)?),
            (Kind::DuckDb, false) => Arc::new(DuckdbMetadataWriter::new(url)?),
            (Kind::Sqlite, true) => Arc::new(SqliteMetadataWriter::new_with_init(&url).await?),
            (Kind::Sqlite, false) => Arc::new(SqliteMetadataWriter::new(&url).await?),
            #[cfg(feature = "write-postgres")]
            (Kind::Postgres, true) => Arc::new(
                datafusion_ducklake::PostgresSingleCatalogMetadataWriter::new_with_init(&url)
                    .await?,
            ),
            #[cfg(feature = "write-postgres")]
            (Kind::Postgres, false) => {
                Arc::new(datafusion_ducklake::PostgresSingleCatalogMetadataWriter::new(&url).await?)
            },
            #[cfg(feature = "write-mysql")]
            (Kind::Mysql, true) => {
                Arc::new(datafusion_ducklake::MySqlMetadataWriter::new_with_init(&url).await?)
            },
            #[cfg(feature = "write-mysql")]
            (Kind::Mysql, false) => {
                Arc::new(datafusion_ducklake::MySqlMetadataWriter::new(&url).await?)
            },
        })
    }

    /// The writer's `migrate`: the crate's own layout version.
    async fn migrate_layout(&self) -> datafusion_ducklake::Result<()> {
        let url = self.url();
        match self.kind {
            Kind::DuckDb => DuckdbMetadataWriter::migrate(url),
            Kind::Sqlite => SqliteMetadataWriter::migrate(&url).await,
            #[cfg(feature = "write-postgres")]
            Kind::Postgres => {
                datafusion_ducklake::PostgresSingleCatalogMetadataWriter::migrate(&url).await
            },
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => datafusion_ducklake::MySqlMetadataWriter::migrate(&url).await,
        }
    }

    /// The writer's `migrate_to_ducklake_format`.
    async fn migrate_format(&self) -> datafusion_ducklake::Result<()> {
        let url = self.url();
        match self.kind {
            Kind::DuckDb => DuckdbMetadataWriter::migrate_to_ducklake_format(url),
            Kind::Sqlite => SqliteMetadataWriter::migrate_to_ducklake_format(&url).await,
            #[cfg(feature = "write-postgres")]
            Kind::Postgres => {
                datafusion_ducklake::PostgresSingleCatalogMetadataWriter::migrate_to_ducklake_format(
                    &url,
                )
                .await
            },
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => {
                datafusion_ducklake::MySqlMetadataWriter::migrate_to_ducklake_format(&url).await
            },
        }
    }

    /// The crate's provider for the catalog.
    async fn provider(&self) -> Arc<dyn datafusion_ducklake::MetadataProvider> {
        let url = self.url();
        match self.kind {
            Kind::DuckDb => {
                Arc::new(datafusion_ducklake::DuckdbMetadataProvider::new(url).unwrap())
            },
            Kind::Sqlite => Arc::new(
                datafusion_ducklake::SqliteMetadataProvider::new(&url)
                    .await
                    .unwrap(),
            ),
            #[cfg(feature = "write-postgres")]
            Kind::Postgres => Arc::new(
                datafusion_ducklake::PostgresMetadataProvider::new(&url)
                    .await
                    .unwrap(),
            ),
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => Arc::new(
                datafusion_ducklake::MySqlMetadataProvider::new(&url)
                    .await
                    .unwrap(),
            ),
        }
    }

    /// A session whose `lake` is the catalog through the crate, writable when
    /// `writable`.
    async fn session(&self, writable: bool) -> datafusion::prelude::SessionContext {
        let provider = self.provider().await;
        let catalog = if writable {
            datafusion_ducklake::DuckLakeCatalog::with_writer(
                provider,
                self.writer(false).await.unwrap(),
            )
        } else {
            datafusion_ducklake::DuckLakeCatalog::with_snapshot(
                Arc::clone(&provider),
                provider.get_current_snapshot().unwrap(),
            )
        }
        .unwrap();
        let context = datafusion::prelude::SessionContext::new();
        context.register_catalog("lake", Arc::new(catalog));
        context
    }

    /// The rows of `main.<table>` under `filter` (a `WHERE` clause or nothing)
    /// as the crate reads them through `DuckLakeCatalog`, by id.
    async fn crate_rows(&self, table: &str, filter: &str) -> Vec<Row> {
        use arrow::array::{Array, Float64Array, Int64Array, StringArray};
        let batches = self
            .session(false)
            .await
            .sql(&format!(
                "SELECT id, arrow_cast(at, 'Int64') AS at, CAST(ratio AS DOUBLE) AS ratio,
                        arrow_cast(name, 'Utf8') AS name
                 FROM lake.main.{table} {filter} ORDER BY id"
            ))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let mut rows = Vec::new();
        for batch in &batches {
            let column = |index: usize| batch.column(index).as_any();
            let ids = column(0).downcast_ref::<Int32Array>().unwrap();
            let at = column(1).downcast_ref::<Int64Array>().unwrap();
            let ratio = column(2).downcast_ref::<Float64Array>().unwrap();
            let name = column(3).downcast_ref::<StringArray>().unwrap();
            for index in 0..batch.num_rows() {
                rows.push((
                    ids.value(index),
                    at.value(index),
                    ratio.value(index),
                    (!name.is_null(index)).then(|| name.value(index).to_string()),
                ));
            }
        }
        rows
    }

    /// Run one statement through the crate's SQL path.
    async fn crate_sql(&self, sql: &str) {
        self.session(true)
            .await
            .sql(sql)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
    }

    /// Append the rows of `ids` to `main.<table>` through the crate: inlined
    /// where the backend's writer inlines when `inline`, else to a Parquet file.
    async fn append(&self, table: &str, ids: &[i32], inline: bool) {
        let limit = if inline {
            100
        } else {
            0
        };
        DuckLakeTableWriter::new(
            self.writer(false).await.unwrap(),
            Arc::new(LocalFileSystem::new()),
        )
        .unwrap()
        .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(limit))
        .append_table("main", table, &[rows_batch(ids)])
        .await
        .unwrap();
    }

    /// Official DuckDB with the catalog attached as `lake`, `options` being
    /// further `ATTACH` options.
    fn official(&self, options: &[&str]) -> duckdb::Result<duckdb::Connection> {
        self.official_in("UTC", options)
    }

    /// [`Self::official`] in a session whose time zone is `zone`.
    fn official_in(&self, zone: &str, options: &[&str]) -> duckdb::Result<duckdb::Connection> {
        let target = match self.scanner() {
            None => format!("ducklake:{}", self.file()),
            Some(extension) => format!("ducklake:{extension}:{}", self.scanner_target()),
        };
        let mut options = options.to_vec();
        // DuckDB looks for a MySQL catalog in a schema named `main` unless
        // `METADATA_SCHEMA` names the database.
        #[cfg(feature = "write-mysql")]
        if self.kind == Kind::Mysql {
            options.push("METADATA_SCHEMA 'test'");
        }
        let options = if options.is_empty() {
            String::new()
        } else {
            format!(" ({})", options.join(", "))
        };
        let load = self
            .scanner()
            .map(|extension| format!("LOAD {extension};"))
            .unwrap_or_default();
        let connection = duckdb::Connection::open_in_memory()?;
        connection.execute_batch(&format!(
            "LOAD ducklake; {load} SET TimeZone = '{zone}'; ATTACH '{target}' AS lake{options};"
        ))?;
        Ok(connection)
    }

    /// The rows of `main.<table>` under `filter` as official DuckDB reads
    /// them, by id.
    fn official_rows(&self, table: &str, filter: &str) -> Vec<Row> {
        let official = self.official(&[]).unwrap();
        let mut statement = official
            .prepare(&format!(
                "SELECT id, epoch_us(\"at\"), ratio::DOUBLE, name
                 FROM lake.main.{table} {filter} ORDER BY id"
            ))
            .unwrap();
        statement
            .query_map([], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    /// The values of `ducklake_metadata` under `key`.
    fn metadata_values(&self, key: &str) -> Vec<String> {
        let metadata = self.metadata();
        let mut statement = metadata
            .prepare("SELECT value FROM ducklake_metadata WHERE key = ? ORDER BY ALL")
            .unwrap();
        statement
            .query_map([key], |row| row.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    /// The column names of every inlined data table, sorted and deduplicated.
    fn inlined_columns(&self) -> Vec<String> {
        let metadata = self.metadata();
        let mut statement = metadata
            .prepare(
                "SELECT DISTINCT column_name FROM duckdb_columns()
                 WHERE database_name = current_database()
                 AND table_name LIKE 'ducklake_inlined_data_%'
                 AND table_name <> 'ducklake_inlined_data_tables' ORDER BY 1",
            )
            .unwrap();
        statement
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }
}

/// The rows of `ids`, as a table holds them.
fn rows(ids: &[i32]) -> Vec<Row> {
    ids.iter().map(|id| row(*id)).collect()
}

/// How the crate's and, when `official`, official DuckDB's reads of
/// `main.<table>` differ from `expected`: every row, and the ids under a
/// filter on `id`, which official answers with the catalog's statistics.
/// Empty when they agree; each difference names `stage`.
async fn read_differences(
    store: &Store,
    stage: &str,
    table: &str,
    expected: &[Row],
    official: bool,
) -> Vec<String> {
    let mut differences = Vec::new();
    let mut compare = |reader: &str, read: String, expected: String| {
        if read != expected {
            differences.push(format!(
                "{stage}: {reader} reads {table} as {read}, not {expected}"
            ));
        }
    };
    let below = expected
        .iter()
        .map(|row| row.0)
        .filter(|id| *id < 10)
        .collect::<Vec<_>>();
    let ids = |rows: Vec<Row>| rows.iter().map(|row| row.0).collect::<Vec<_>>();
    compare(
        "the crate",
        format!("{:?}", store.crate_rows(table, "").await),
        format!("{expected:?}"),
    );
    compare(
        "the crate, where id < 10,",
        format!("{:?}", ids(store.crate_rows(table, "WHERE id < 10").await)),
        format!("{below:?}"),
    );
    if official {
        compare(
            "official",
            format!("{:?}", store.official_rows(table, "")),
            format!("{expected:?}"),
        );
        compare(
            "official, where id < 10,",
            format!("{:?}", ids(store.official_rows(table, "WHERE id < 10"))),
            format!("{below:?}"),
        );
    }
    differences
}

/// Panics unless the crate and official DuckDB both read the rows of the ids
/// `inlined` and `filed` from the tables of those names.
async fn agree(store: &Store, inlined: &[i32], filed: &[i32]) {
    for (table, ids) in [("inlined", inlined), ("filed", filed)] {
        let differences = read_differences(store, "now", table, &rows(ids), true).await;
        assert!(differences.is_empty(), "{:?}: {differences:#?}", store.kind);
    }
}

/// A catalog an earlier release left has no `version` row. It goes through
/// the writer's `migrate`, then `migrate_to_ducklake_format`, and the crate and
/// official DuckDB read the same rows from it at each step and after each
/// writes to it again.
///
/// What is the earlier release's: the catalog tables, keys, defaults and id
/// allocators, loaded from the dump of a catalog release 0.9.0 initialized on
/// this backend. What is not: that release wrote no table into the dump, so
/// this release writes them after `migrate`, in the DuckLake 1.0 shape it
/// writes a catalog that records no format in.
/// [`a_catalog_release_0_9_0_wrote_converts_and_reads`] converts rows that
/// release wrote.
async fn an_earlier_release_catalog_converts_and_reads(kind: Kind) {
    let store = Store::start(kind).await;
    store
        .execute(match kind {
            Kind::DuckDb => include_str!("fixtures/release_0_9_0/duckdb.sql"),
            Kind::Sqlite => include_str!("fixtures/release_0_9_0/sqlite.sql"),
            #[cfg(feature = "write-postgres")]
            Kind::Postgres => include_str!("fixtures/release_0_9_0/postgres.sql"),
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => include_str!("fixtures/release_0_9_0/mysql.sql"),
        })
        .await;
    // Two commits of that release, each creating a schema, in snapshots
    // without the id watermarks it did not keep.
    store
        .execute(
            "INSERT INTO ducklake_snapshot (snapshot_id, schema_version) VALUES (1, 1), (2, 2);
             INSERT INTO ducklake_schema (schema_name, path, path_is_relative, begin_snapshot)
                 VALUES ('main', 'main/', 1 = 1, 1);
             INSERT INTO ducklake_schema (schema_name, path, path_is_relative, begin_snapshot)
                 VALUES ('other', 'other/', 1 = 1, 2);
             INSERT INTO ducklake_snapshot_changes (snapshot_id, changes_made)
                 VALUES (1, 'created_schema:\"main\"'), (2, 'created_schema:\"other\"')",
        )
        .await;
    let refused = store.writer(false).await.map(|_| ());
    assert!(
        matches!(
            refused,
            Err(datafusion_ducklake::DuckLakeError::MigrationRequired(_))
        ),
        "{kind:?}: {refused:?}"
    );
    store.migrate_layout().await.unwrap();
    store
        .writer(false)
        .await
        .unwrap()
        .set_data_path(&store.data_path())
        .unwrap();
    assert_eq!(store.metadata_values("version"), Vec::<String>::new());
    store.official_reads_every_snapshot().await;

    // The single-catalog PostgreSQL writer has no SQL `DELETE`.
    #[cfg(feature = "write-postgres")]
    let deletes = kind != Kind::Postgres;
    #[cfg(not(feature = "write-postgres"))]
    let deletes = true;
    store.append("inlined", &[1, 2, 3], true).await;
    store.append("inlined", &[4], true).await;
    store.append("filed", &[5, 6], false).await;
    store.append("filed", &[7, 8, 9], false).await;
    let mut inlined = vec![1, 2, 3, 4];
    let mut filed = vec![5, 6, 7, 8, 9];
    if deletes {
        store
            .crate_sql("DELETE FROM lake.main.inlined WHERE id = 2")
            .await;
        store
            .crate_sql("DELETE FROM lake.main.filed WHERE id = 8")
            .await;
        inlined.retain(|id| *id != 2);
        filed.retain(|id| *id != 8);
    }
    let system_columns = |prefix: &str| {
        ["begin_snapshot", "end_snapshot", "row_id"]
            .iter()
            .any(|column| {
                store
                    .inlined_columns()
                    .contains(&format!("{prefix}{column}"))
            })
    };
    assert!(
        !system_columns("_ducklake_"),
        "{:?}",
        store.inlined_columns()
    );
    // Official reads a catalog with no `version` row as DuckLake 1.0.
    agree(&store, &inlined, &filed).await;

    for _ in 0..2 {
        store.migrate_format().await.unwrap();
    }
    assert_eq!(store.metadata_values("version"), [DUCKLAKE_FORMAT]);
    assert!(!system_columns(""), "{:?}", store.inlined_columns());
    agree(&store, &inlined, &filed).await;

    // Both write the converted catalog and read what the other wrote.
    store.append("inlined", &[10], true).await;
    store.append("filed", &[11], false).await;
    inlined.push(10);
    filed.push(11);
    if deletes {
        store
            .crate_sql("DELETE FROM lake.main.inlined WHERE id = 3")
            .await;
        inlined.retain(|id| *id != 3);
    }
    let official_wrote = store.official(&[]).unwrap().execute_batch(
        "INSERT INTO lake.main.inlined
             VALUES (13, make_timestamptz(1577836813000013), 13.1::FLOAT, 'n13');
         DELETE FROM lake.main.filed WHERE id = 6;",
    );
    match official_wrote {
        Ok(()) => {
            inlined.push(13);
            filed.retain(|id| *id != 6);
        },
        // DuckDB's MySQL connector refuses the `UPDATE` official runs to
        // write to an existing table, so official only reads there.
        Err(error) => assert!(
            store.scanner() == Some("mysql")
                && error.to_string().contains("UPDATE syntax not supported"),
            "{kind:?}: {error}"
        ),
    }
    assert_eq!(store.metadata_values("version"), [DUCKLAKE_FORMAT]);
    agree(&store, &inlined, &filed).await;
    store.official_reads_every_snapshot().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_earlier_release_duckdb_catalog_converts_and_reads() {
    an_earlier_release_catalog_converts_and_reads(Kind::DuckDb).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_earlier_release_sqlite_catalog_converts_and_reads() {
    an_earlier_release_catalog_converts_and_reads(Kind::Sqlite).await;
}

#[cfg(feature = "write-postgres")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_earlier_release_postgres_catalog_converts_and_reads() {
    an_earlier_release_catalog_converts_and_reads(Kind::Postgres).await;
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_earlier_release_mysql_catalog_converts_and_reads() {
    an_earlier_release_catalog_converts_and_reads(Kind::Mysql).await;
}

/// Release 0.9.0 wrote this SQLite catalog and its files, rows included:
/// `fixtures/release_0_9_0/sqlite_written.sql` is the `.dump` of the catalog
/// `sqlite_written_generator.rs` produced when built against tag `v0.9.0`
/// (`--no-default-features --features write-sqlite`), and
/// `sqlite_written_data/` its data directory. Two inlined appends, two Parquet
/// appends, an inlined delete, a delete file, an `UPDATE` and an `INSERT`.
/// The one edit: the dump's `data_path` value is a placeholder for the
/// directory the files are copied to.
#[tokio::test(flavor = "multi_thread")]
async fn a_catalog_release_0_9_0_wrote_converts_and_reads() {
    let store = Store::start(Kind::Sqlite).await;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/it/fixtures/release_0_9_0");
    for table in ["inlined", "filed"] {
        let from = fixtures.join("sqlite_written_data/main").join(table);
        let to = Path::new(&store.data_path()).join("main").join(table);
        std::fs::create_dir_all(&to).unwrap();
        for file in std::fs::read_dir(from).unwrap() {
            let file = file.unwrap();
            std::fs::copy(file.path(), to.join(file.file_name())).unwrap();
        }
    }
    store
        .execute(
            &include_str!("fixtures/release_0_9_0/sqlite_written.sql")
                .replace("{DATA_PATH}", &format!("{}/", store.data_path())),
        )
        .await;
    assert_eq!(store.metadata_values("version"), Vec::<String>::new());
    let ten = (10, 1_609_459_200_500_000, 2.5, Some("ten".to_string()));
    let updated = |mut rows: Vec<Row>| {
        rows[0].3 = Some("updated".to_string());
        rows
    };
    let mut inlined = rows(&[1, 3, 4]);
    inlined.push(ten);
    let mut filed = updated(rows(&[5, 6, 7, 9]));

    let refused = store.writer(false).await.map(|_| ());
    assert!(
        matches!(
            refused,
            Err(datafusion_ducklake::DuckLakeError::MigrationRequired(_))
        ),
        "{refused:?}"
    );
    // Every stage is read, and what differs is reported at the end.
    let mut differences = Vec::new();
    // A reader needs no migration. Official does not attach this layout.
    for (table, expected) in [("inlined", &inlined), ("filed", &filed)] {
        differences.extend(read_differences(&store, "as released", table, expected, false).await);
    }

    store.migrate_layout().await.unwrap();
    assert_eq!(store.metadata_values("version"), Vec::<String>::new());
    store.official_reads_every_snapshot().await;
    for (table, expected) in [("inlined", &inlined), ("filed", &filed)] {
        differences.extend(read_differences(&store, "after migrate", table, expected, true).await);
    }

    // The migrated catalog is written in the DuckLake 1.0 shape.
    store.append("inlined", &[14], true).await;
    store
        .crate_sql("DELETE FROM lake.main.inlined WHERE id = 3")
        .await;
    inlined.retain(|row| row.0 != 3);
    inlined.extend(rows(&[14]));
    inlined.sort_by_key(|row| row.0);
    assert!(store.inlined_columns().contains(&"row_id".to_string()));
    differences.extend(
        read_differences(
            &store,
            "after a write in the 1.0 shape",
            "inlined",
            &inlined,
            true,
        )
        .await,
    );

    for _ in 0..2 {
        store.migrate_format().await.unwrap();
    }
    assert_eq!(store.metadata_values("version"), [DUCKLAKE_FORMAT]);
    assert!(
        store
            .inlined_columns()
            .contains(&"_ducklake_row_id".to_string())
    );
    assert!(!store.inlined_columns().contains(&"row_id".to_string()));
    for (table, expected) in [("inlined", &inlined), ("filed", &filed)] {
        differences
            .extend(read_differences(&store, "after the conversion", table, expected, true).await);
    }

    store.append("inlined", &[16], true).await;
    store.append("filed", &[17], false).await;
    store
        .crate_sql("DELETE FROM lake.main.inlined WHERE id = 1")
        .await;
    store
        .official(&[])
        .unwrap()
        .execute_batch(
            "INSERT INTO lake.main.inlined
                 VALUES (19, make_timestamptz(1577836819000019), 19.1::FLOAT, 'n19');
             DELETE FROM lake.main.filed WHERE id = 6;",
        )
        .unwrap();
    inlined.retain(|row| row.0 != 1);
    inlined.extend(rows(&[16, 19]));
    inlined.sort_by_key(|row| row.0);
    filed.retain(|row| row.0 != 6);
    filed.extend(rows(&[17]));
    for (table, expected) in [("inlined", &inlined), ("filed", &filed)] {
        differences.extend(
            read_differences(
                &store,
                "after writes to the converted catalog",
                table,
                expected,
                true,
            )
            .await,
        );
    }
    assert!(differences.is_empty(), "{differences:#?}");
}

impl Store {
    /// Official DuckDB attaches the catalog at each of its snapshots, and
    /// lists the snapshots expiry by age would expire: it reads every
    /// snapshot's id watermarks there.
    async fn official_reads_every_snapshot(&self) {
        let snapshots = self.provider().await.list_snapshots().unwrap();
        assert!(!snapshots.is_empty(), "{:?}", self.kind);
        for snapshot in &snapshots {
            let version = format!("SNAPSHOT_VERSION {}", snapshot.snapshot_id);
            let tables: duckdb::Result<i64> =
                self.official(&[version.as_str()]).and_then(|official| {
                    official.query_row(
                        "SELECT count(*) FROM duckdb_tables() WHERE database_name = 'lake'",
                        [],
                        |row| row.get(0),
                    )
                });
            if let Err(error) = tables {
                panic!(
                    "{:?}: official at snapshot {}: {error}",
                    self.kind, snapshot.snapshot_id
                );
            }
        }
        let expirable: duckdb::Result<i64> = self.official(&[]).and_then(|official| {
            official.query_row(
                "SELECT count(*) FROM ducklake_expire_snapshots(
                     'lake', dry_run => true, older_than => now() + INTERVAL 1 DAY)",
                [],
                |row| row.get(0),
            )
        });
        match expirable {
            Ok(expirable) => assert_eq!(
                expirable as usize,
                snapshots.len() - 1,
                "{:?}: official expires every snapshot but the newest",
                self.kind
            ),
            Err(error) => panic!("{:?}: official expiry by age: {error}", self.kind),
        }
    }

    /// Give the catalog the DuckLake 1.0 shape, keeping its rows.
    async fn to_format_1_0(&self) {
        let mut statements = FORMAT_1_1_COLUMNS
            .iter()
            .map(|(table, column)| format!("ALTER TABLE {table} DROP COLUMN {column}"))
            .collect::<Vec<_>>();
        statements.push("DROP TABLE ducklake_view_column_tag".to_string());
        self.execute(&statements.join(";")).await;
        self.metadata()
            .execute_batch("UPDATE ducklake_metadata SET value = '1.0' WHERE key = 'version'")
            .unwrap();
    }

    /// Append one batch to `main.<table>` through the crate, to a Parquet file.
    async fn append_batch(
        &self,
        table: &str,
        batch: RecordBatch,
    ) -> datafusion_ducklake::Result<()> {
        DuckLakeTableWriter::new(self.writer(false).await?, Arc::new(LocalFileSystem::new()))?
            .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(0))
            .append_table("main", table, &[batch])
            .await
            .map(|_| ())
    }

    /// The number of rows the crate reads from `main.<table>`.
    async fn crate_count(&self, table: &str) -> i64 {
        use arrow::array::Int64Array;
        let batches = self
            .session(false)
            .await
            .sql(&format!("SELECT count(*) FROM lake.main.{table}"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0)
    }
}

/// One row of `id` and the columns `extra`, each all null.
fn ids_with(id: i32, extra: &[(&str, DataType)]) -> RecordBatch {
    let mut fields = vec![Field::new("id", DataType::Int32, true)];
    let mut columns: Vec<arrow::array::ArrayRef> = vec![Arc::new(Int32Array::from(vec![id]))];
    for (name, data_type) in extra {
        fields.push(Field::new(*name, data_type.clone(), true));
        columns.push(arrow::array::new_null_array(data_type, 1));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// A catalog that records DuckLake 1.0 takes no new `TIMESTAMPTZ_NS` column,
/// which official creates only in a 1.1 catalog: not in a new table, not
/// added to a table by a write, not through the low-level `publish_snapshot`
/// and `set_columns`. A table that already has such a column, as a
/// catalog an earlier release wrote may, keeps taking writes. After the
/// conversion every one of them is accepted.
///
/// The table with the column is created while the catalog is in the 1.1
/// shape, which is then cut back to 1.0: no writer of this release creates
/// the column in a 1.0 catalog.
async fn a_format_1_0_catalog_refuses_only_new_timestamptz_ns_columns(kind: Kind) {
    use datafusion_ducklake::ColumnDef;
    let zoned_ns = DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into()));
    let store = Store::start(kind).await;
    store
        .writer(true)
        .await
        .unwrap()
        .set_data_path(&store.data_path())
        .unwrap();
    store
        .append_batch("kept", ids_with(1, &[("at_ns", zoned_ns.clone())]))
        .await
        .unwrap();
    store.append_batch("plain", ids_with(1, &[])).await.unwrap();
    store.to_format_1_0().await;

    let refusal = |result: datafusion_ducklake::Result<()>, feature: &str, case: &str| {
        let error = result
            .expect_err(&format!("{kind:?}, {feature}, {case}"))
            .to_string();
        assert!(
            error.contains(&format!("DuckLake 1.0 does not support {feature}")),
            "{kind:?}, {case}: {error}"
        );
    };
    let feature = "the TIMESTAMPTZ_NS type";
    let new_column = || ColumnDef::from_arrow("at_ns", &zoned_ns, true).unwrap();
    let set_columns = |table: &'static str, column: ColumnDef| {
        let store = &store;
        async move {
            let writer = store.writer(false).await?;
            let snapshot = writer.create_snapshot()?;
            let (schema, _) = writer.get_or_create_schema("main", None, snapshot)?;
            let (table, _) = writer.get_or_create_table(schema, table, None, snapshot)?;
            let columns = [ColumnDef::from_arrow("id", &DataType::Int32, true)?, column];
            writer.set_columns(table, &columns, snapshot).map(|_| ())
        }
    };
    // A write transaction, begun and published with no file.
    let publish = |table: &'static str, column: ColumnDef| {
        let store = &store;
        async move {
            use datafusion_ducklake::WriteMode;
            let columns = [ColumnDef::from_arrow("id", &DataType::Int32, true)?, column];
            let writer = store.writer(false).await?;
            let setup =
                writer.begin_write_transaction("main", table, &columns, WriteMode::Append)?;
            writer
                .publish_snapshot(
                    setup.table_id,
                    "main",
                    table,
                    setup.snapshot_id,
                    WriteMode::Append,
                    setup.base_snapshot_id,
                    &columns,
                    &setup.field_ids,
                )
                .map(|_| ())
        }
    };
    let with_zoned_ns = |id: i32| ids_with(id, &[("at_ns", zoned_ns.clone())]);
    refusal(
        store.append_batch("created", with_zoned_ns(2)).await,
        feature,
        "a write creating a table",
    );
    refusal(
        store.append_batch("plain", with_zoned_ns(2)).await,
        feature,
        "a write adding a column",
    );
    refusal(
        publish("begun", new_column()).await,
        feature,
        "a published transaction creating a table",
    );
    refusal(
        publish("plain", new_column()).await,
        feature,
        "a published transaction adding a column",
    );
    refusal(
        set_columns("plain", new_column()).await,
        feature,
        "set_columns on a table",
    );
    refusal(
        set_columns("low_level", new_column()).await,
        feature,
        "set_columns on a new table",
    );
    // The table that has the column takes rows.
    store.append_batch("kept", with_zoned_ns(2)).await.unwrap();
    assert_eq!(store.crate_count("kept").await, 2, "{kind:?}");
    assert_eq!(store.crate_count("plain").await, 1, "{kind:?}");
    assert_eq!(store.metadata_values("version"), ["1.0"]);

    store.migrate_format().await.unwrap();
    store
        .append_batch("created", with_zoned_ns(2))
        .await
        .unwrap();
    publish("plain", new_column()).await.unwrap();
    set_columns("converted", new_column()).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_format_1_0_duckdb_catalog_refuses_only_new_timestamptz_ns_columns() {
    a_format_1_0_catalog_refuses_only_new_timestamptz_ns_columns(Kind::DuckDb).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_format_1_0_sqlite_catalog_refuses_only_new_timestamptz_ns_columns() {
    a_format_1_0_catalog_refuses_only_new_timestamptz_ns_columns(Kind::Sqlite).await;
}

#[cfg(feature = "write-postgres")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_format_1_0_postgres_catalog_refuses_only_new_timestamptz_ns_columns() {
    a_format_1_0_catalog_refuses_only_new_timestamptz_ns_columns(Kind::Postgres).await;
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_format_1_0_mysql_catalog_refuses_only_new_timestamptz_ns_columns() {
    a_format_1_0_catalog_refuses_only_new_timestamptz_ns_columns(Kind::Mysql).await;
}

/// Official DuckDB nests a schema in a catalog the crate created. The crate
/// reads the table in it by the schema's path, and while the catalog holds
/// it every way to commit is refused: a bare snapshot, a table write, SQL
/// `INSERT`, and SQL `DELETE` where the backend has one. Once official drops
/// the nested schema the crate commits again.
async fn a_nested_schema_reads_and_refuses_every_commit(kind: Kind) {
    let store = Store::start(kind).await;
    store
        .writer(true)
        .await
        .unwrap()
        .set_data_path(&store.data_path())
        .unwrap();
    store.append("filed", &[1, 2], false).await;
    store
        .official(&["DATA_INLINING_ROW_LIMIT 0"])
        .unwrap()
        .execute_batch(
            "CREATE SCHEMA lake.a; CREATE SCHEMA lake.a.b;
             CREATE TABLE lake.a.b.t AS SELECT 1 AS x;",
        )
        .unwrap();

    {
        use arrow::array::Int32Array;
        let batches = store
            .session(false)
            .await
            .sql("SELECT x FROM lake.\"a.b\".t")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let values = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect::<Vec<_>>();
        assert_eq!(values, [1], "{kind:?}");
    }
    assert_eq!(store.crate_rows("filed", "").await, rows(&[1, 2]));

    let refused = |error: String, case: &str| {
        assert!(error.contains("nested schema"), "{kind:?}, {case}: {error}");
    };
    let sql = |statement: &'static str| {
        let store = &store;
        async move {
            let frame = store.session(true).await.sql(statement).await?;
            frame.collect().await.map(|_| ())
        }
    };
    refused(
        store
            .writer(false)
            .await
            .unwrap()
            .create_snapshot()
            .unwrap_err()
            .to_string(),
        "create_snapshot",
    );
    refused(
        store
            .append_batch("filed", rows_batch(&[3]))
            .await
            .unwrap_err()
            .to_string(),
        "a table write",
    );
    refused(
        store
            .append_batch("created", rows_batch(&[3]))
            .await
            .unwrap_err()
            .to_string(),
        "a write creating a table",
    );
    refused(
        sql("INSERT INTO lake.main.filed SELECT * FROM lake.main.filed")
            .await
            .unwrap_err()
            .to_string(),
        "INSERT",
    );
    // The single-catalog PostgreSQL writer has no SQL `DELETE`.
    #[cfg(feature = "write-postgres")]
    let deletes = kind != Kind::Postgres;
    #[cfg(not(feature = "write-postgres"))]
    let deletes = true;
    if deletes {
        refused(
            sql("DELETE FROM lake.main.filed WHERE id = 1")
                .await
                .unwrap_err()
                .to_string(),
            "DELETE",
        );
    }
    assert_eq!(store.crate_rows("filed", "").await, rows(&[1, 2]));

    store
        .official(&[])
        .unwrap()
        .execute_batch("DROP SCHEMA lake.a.b CASCADE;")
        .unwrap();
    store.append("filed", &[3], false).await;
    assert_eq!(store.crate_rows("filed", "").await, rows(&[1, 2, 3]));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_nested_schema_in_a_duckdb_catalog_reads_and_refuses_every_commit() {
    a_nested_schema_reads_and_refuses_every_commit(Kind::DuckDb).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_nested_schema_in_a_sqlite_catalog_reads_and_refuses_every_commit() {
    a_nested_schema_reads_and_refuses_every_commit(Kind::Sqlite).await;
}

#[cfg(feature = "write-postgres")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_nested_schema_in_a_postgres_catalog_reads_and_refuses_every_commit() {
    a_nested_schema_reads_and_refuses_every_commit(Kind::Postgres).await;
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_nested_schema_in_a_mysql_catalog_reads_and_refuses_every_commit() {
    a_nested_schema_reads_and_refuses_every_commit(Kind::Mysql).await;
}

/// `DuckLakeCatalog::with_snapshot_at` refuses a timestamp after the current
/// time, as official DuckDB refuses `AT (TIMESTAMP => ...)` for one, and takes
/// the current time.
#[tokio::test(flavor = "multi_thread")]
async fn a_catalog_at_a_future_timestamp_is_refused_as_official_refuses_it() {
    let store = Store::start(Kind::Sqlite).await;
    store
        .writer(true)
        .await
        .unwrap()
        .set_data_path(&store.data_path())
        .unwrap();
    store.append("filed", &[1], false).await;
    let future = chrono::Utc::now() + chrono::Duration::hours(1);
    let message = "Cannot time travel to a future timestamp";

    let official = store
        .official(&[])
        .unwrap()
        .query_row(
            &format!(
                "SELECT count(*) FROM lake.main.filed
                 AT (TIMESTAMP => TIMESTAMPTZ '{}')",
                future.format("%Y-%m-%d %H:%M:%S%.6f+00")
            ),
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_err()
        .to_string();
    assert!(official.contains(message), "{official}");

    let provider = store.provider().await;
    let refused =
        datafusion_ducklake::DuckLakeCatalog::with_snapshot_at(Arc::clone(&provider), future)
            .map(|_| ())
            .unwrap_err();
    assert!(
        matches!(&refused, datafusion_ducklake::DuckLakeError::InvalidSnapshot(text)
            if text.contains(message)),
        "{refused}"
    );
    datafusion_ducklake::DuckLakeCatalog::with_snapshot_at(provider, chrono::Utc::now()).unwrap();
}

/// Microseconds since the epoch, now.
fn now_us() -> i64 {
    chrono::Utc::now().timestamp_micros()
}

/// The instant a snapshot time the crate lists names, in microseconds since
/// the epoch. The crate lists a time without an offset as UTC.
fn instant_us(listed: &str) -> i64 {
    let connection = duckdb::Connection::open_in_memory().unwrap();
    connection.execute_batch("SET TimeZone = 'UTC'").unwrap();
    connection
        .query_row("SELECT epoch_us(CAST(? AS TIMESTAMPTZ))", [listed], |row| {
            row.get(0)
        })
        .unwrap_or_else(|error| panic!("{listed}: {error}"))
}

impl Store {
    /// Every snapshot with its time in microseconds since the epoch, as the
    /// crate's provider lists them.
    async fn crate_snapshot_times(&self) -> Vec<(i64, i64)> {
        self.provider()
            .await
            .list_snapshots()
            .unwrap()
            .into_iter()
            .map(|snapshot| {
                (
                    snapshot.snapshot_id,
                    instant_us(&snapshot.timestamp.unwrap()),
                )
            })
            .collect()
    }

    /// Every snapshot with its time in microseconds since the epoch, as
    /// official DuckDB reads them in a session of time zone `zone`.
    fn official_snapshot_times(&self, zone: &str) -> Vec<(i64, i64)> {
        let official = self.official_in(zone, &[]).unwrap();
        let mut statement = official
            .prepare(
                "SELECT snapshot_id, epoch_us(snapshot_time) FROM lake.snapshots()
                 ORDER BY snapshot_id",
            )
            .unwrap();
        statement
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    /// The type DuckDB reads `table.column` of the metadata database as.
    fn declared(&self, table: &str, column: &str) -> String {
        self.metadata()
            .query_row(
                "SELECT data_type FROM duckdb_columns()
                 WHERE database_name = current_database() AND table_name = ?
                 AND column_name = ?",
                [table, column],
                |row| row.get(0),
            )
            .unwrap()
    }

    /// Record layout version 2 in the catalog, as a release before this one
    /// left it.
    async fn record_layout_version_2(&self) {
        let key = if self.scanner() == Some("mysql") {
            "`key`"
        } else {
            "key"
        };
        self.execute(&format!(
            "UPDATE ducklake_metadata SET value = '2'
             WHERE {key} = 'datafusion_ducklake_version'"
        ))
        .await;
        let refused = self.writer(false).await.map(|_| ());
        assert!(
            matches!(
                refused,
                Err(datafusion_ducklake::DuckLakeError::MigrationRequired(_))
            ),
            "{:?}: {refused:?}",
            self.kind
        );
    }

    /// The session time zone official's snapshot times are read and written
    /// in. A MySQL catalog holds them in `DATETIME(6)` columns, in official's
    /// own catalog too: official writes its session's wall time there and
    /// reads it back in the reading session's zone, so a time means the same
    /// instant to two readers only in sessions of one zone. The crate writes
    /// and reads UTC there, which is what official does in a UTC session.
    fn official_zone(&self) -> &'static str {
        if self.scanner() == Some("mysql") {
            "UTC"
        } else {
            "Asia/Kolkata"
        }
    }
}

/// How far a clock a snapshot time was taken from may be from this one: a
/// server in a container keeps its own.
const CLOCK_SLACK_US: i64 = 120_000_000;

/// Official DuckDB, in a session that is not in UTC, reads the snapshot times
/// the crate wrote as the instants they were written at, and the crate reads
/// the ones official wrote there as theirs. The crate then selects and
/// expires snapshots by those instants.
async fn snapshot_times_are_the_instants_official_reads_and_writes(kind: Kind) {
    use datafusion::catalog::CatalogProvider;
    let store = Store::start(kind).await;
    let zone = store.official_zone();
    let created = now_us();
    store
        .writer(true)
        .await
        .unwrap()
        .set_data_path(&store.data_path())
        .unwrap();
    store.append("crate_wrote", &[1], false).await;
    store.append("crate_wrote", &[2], false).await;
    let crate_wrote = now_us();
    let by_crate = store.crate_snapshot_times().await;
    assert!(by_crate.len() >= 2, "{kind:?}: {by_crate:?}");
    for (snapshot, at) in &by_crate {
        assert!(
            (created - CLOCK_SLACK_US..=crate_wrote + CLOCK_SLACK_US).contains(at),
            "{kind:?}: snapshot {snapshot} at {at}, written between {created} and {crate_wrote}"
        );
    }
    assert_eq!(by_crate, store.official_snapshot_times(zone), "{kind:?}");

    store
        .official_in(zone, &[])
        .unwrap()
        .execute_batch("CREATE TABLE lake.main.official_wrote AS SELECT 1 AS id")
        .unwrap();
    let official_wrote = now_us();
    let all = store.crate_snapshot_times().await;
    assert_eq!(all, store.official_snapshot_times(zone), "{kind:?}");
    assert_eq!(all[..by_crate.len()], by_crate[..], "{kind:?}");
    let by_official = &all[by_crate.len()..];
    assert!(!by_official.is_empty(), "{kind:?}: {all:?}");
    for (snapshot, at) in by_official {
        assert!(
            (crate_wrote - CLOCK_SLACK_US..=official_wrote + CLOCK_SLACK_US).contains(at),
            "{kind:?}: snapshot {snapshot} at {at}, written between {crate_wrote} and \
             {official_wrote}"
        );
    }

    // The crate's last snapshot, selected by its time, is the catalog before
    // official's table.
    let (_, last_by_crate) = by_crate[by_crate.len() - 1];
    let at_crate = datafusion_ducklake::DuckLakeCatalog::with_snapshot_at(
        store.provider().await,
        chrono::DateTime::from_timestamp_micros(last_by_crate).unwrap(),
    )
    .unwrap();
    let mut tables = at_crate.schema("main").unwrap().table_names();
    tables.sort();
    assert_eq!(tables, ["crate_wrote"], "{kind:?}");

    // Expiring what is older than official's first snapshot expires the
    // crate's snapshots and none of official's.
    let writer = store.writer(false).await.unwrap();
    let Some(maintenance) = writer.maintenance() else {
        return;
    };
    let (first_by_official, cutoff) = by_official[0];
    let expired = maintenance
        .expire_snapshots(datafusion_ducklake::maintenance::ExpireCriteria::OlderThan(
            chrono::DateTime::from_timestamp_micros(cutoff).unwrap(),
        ))
        .await
        .unwrap()
        .into_iter()
        .map(|snapshot| snapshot.snapshot_id)
        .collect::<Vec<_>>();
    let older = by_crate
        .iter()
        .filter(|(snapshot, at)| *at < cutoff && *snapshot != 0)
        .map(|(snapshot, _)| *snapshot)
        .collect::<Vec<_>>();
    assert!(!older.is_empty(), "{kind:?}: {by_crate:?}");
    assert_eq!(expired, older, "{kind:?}");
    let left = store.crate_snapshot_times().await;
    assert!(
        left.iter()
            .any(|(snapshot, _)| *snapshot == first_by_official),
        "{kind:?}: {left:?}"
    );
    assert_eq!(left, store.official_snapshot_times(zone), "{kind:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn snapshot_times_of_a_duckdb_catalog_are_the_instants_official_reads_and_writes() {
    snapshot_times_are_the_instants_official_reads_and_writes(Kind::DuckDb).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn snapshot_times_of_a_sqlite_catalog_are_the_instants_official_reads_and_writes() {
    snapshot_times_are_the_instants_official_reads_and_writes(Kind::Sqlite).await;
}

#[cfg(feature = "write-postgres")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn snapshot_times_of_a_postgres_catalog_are_the_instants_official_reads_and_writes() {
    snapshot_times_are_the_instants_official_reads_and_writes(Kind::Postgres).await;
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn snapshot_times_of_a_mysql_catalog_are_the_instants_official_reads_and_writes() {
    snapshot_times_are_the_instants_official_reads_and_writes(Kind::Mysql).await;
}

/// `list_snapshots`, `list_snapshot_changes` and the snapshots expiry returns
/// give a snapshot time as its UTC time `YYYY-MM-DD HH:MM:SS.ffffff`, on every
/// backend, whatever zone the stored time was written in and whether or not
/// its fraction is zero.
async fn snapshot_times_are_listed_and_expired_as_utc_text(kind: Kind) {
    const OLDER: &str = "2026-01-02 03:04:05.000000";
    const HEAD: &str = "2026-01-02 03:04:06.500000";
    let store = Store::start(kind).await;
    store
        .writer(true)
        .await
        .unwrap()
        .set_data_path(&store.data_path())
        .unwrap();
    for id in 1..=3 {
        store.append("t", &[id], false).await;
    }
    let head = store.provider().await.get_current_snapshot().unwrap();
    // The stored times, written from a session at +05:30 where the column
    // holds an offset.
    let (older, newest) = match kind {
        Kind::DuckDb => (
            "TIMESTAMPTZ '2026-01-02 08:34:05+05:30'",
            "TIMESTAMPTZ '2026-01-02 08:34:06.5+05:30'",
        ),
        Kind::Sqlite => (
            "'2026-01-02 08:34:05+05:30'",
            "'2026-01-02 08:34:06.5+05:30'",
        ),
        #[cfg(feature = "write-postgres")]
        Kind::Postgres => (
            "TIMESTAMPTZ '2026-01-02 08:34:05+05:30'",
            "TIMESTAMPTZ '2026-01-02 08:34:06.5+05:30'",
        ),
        #[cfg(feature = "write-mysql")]
        Kind::Mysql => ("'2026-01-02 03:04:05'", "'2026-01-02 03:04:06.5'"),
    };
    store
        .execute(&format!(
            "UPDATE ducklake_snapshot SET snapshot_time = {older};
             UPDATE ducklake_snapshot SET snapshot_time = {newest} WHERE snapshot_id = {head}"
        ))
        .await;
    let expected = |snapshot: i64| {
        if snapshot == head {
            HEAD
        } else {
            OLDER
        }
    };

    let provider = store.provider().await;
    let listed = provider.list_snapshots().unwrap();
    assert!(listed.len() >= 3, "{kind:?}: {listed:?}");
    for snapshot in &listed {
        assert_eq!(
            snapshot.timestamp.as_deref(),
            Some(expected(snapshot.snapshot_id)),
            "{kind:?}: list_snapshots"
        );
    }
    let changes = provider.list_snapshot_changes().unwrap();
    assert_eq!(changes.len(), listed.len(), "{kind:?}");
    for change in &changes {
        assert_eq!(
            change.timestamp.as_deref(),
            Some(expected(change.snapshot_id)),
            "{kind:?}: list_snapshot_changes"
        );
    }

    let writer = store.writer(false).await.unwrap();
    let Some(maintenance) = writer.maintenance() else {
        // PostgreSQL's single-catalog writer has no expiry.
        #[cfg(feature = "write-postgres")]
        assert_eq!(kind, Kind::Postgres);
        return;
    };
    let expired = maintenance
        .expire_snapshots(datafusion_ducklake::maintenance::ExpireCriteria::OlderThan(
            "2026-01-02T03:04:06Z".parse().unwrap(),
        ))
        .await
        .unwrap();
    assert!(!expired.is_empty(), "{kind:?}: {expired:?}");
    for snapshot in &expired {
        assert_ne!(snapshot.snapshot_id, head);
        assert_eq!(snapshot.snapshot_time, OLDER, "{kind:?}: expire_snapshots");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn snapshot_times_of_a_duckdb_catalog_are_listed_and_expired_as_utc_text() {
    snapshot_times_are_listed_and_expired_as_utc_text(Kind::DuckDb).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn snapshot_times_of_a_sqlite_catalog_are_listed_and_expired_as_utc_text() {
    snapshot_times_are_listed_and_expired_as_utc_text(Kind::Sqlite).await;
}

#[cfg(feature = "write-postgres")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn snapshot_times_of_a_postgres_catalog_are_listed_and_expired_as_utc_text() {
    snapshot_times_are_listed_and_expired_as_utc_text(Kind::Postgres).await;
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn snapshot_times_of_a_mysql_catalog_are_listed_and_expired_as_utc_text() {
    snapshot_times_are_listed_and_expired_as_utc_text(Kind::Mysql).await;
}

/// The statements that give a catalog this release created the declarations
/// of layout version 2: the two time columns without a time zone, holding UTC
/// times, and `ducklake_schema_versions` with its unique constraint.
fn layout_2_declarations(kind: Kind) -> &'static str {
    match kind {
        Kind::DuckDb => {
            "ALTER TABLE ducklake_snapshot ALTER COLUMN snapshot_time SET DATA TYPE TIMESTAMP;
             ALTER TABLE ducklake_files_scheduled_for_deletion
                 ALTER COLUMN schedule_start SET DATA TYPE TIMESTAMP;
             CREATE TABLE schema_versions_rows AS SELECT * FROM ducklake_schema_versions;
             DROP TABLE ducklake_schema_versions;
             CREATE TABLE ducklake_schema_versions (
                 begin_snapshot BIGINT NOT NULL, schema_version BIGINT NOT NULL,
                 table_id BIGINT NOT NULL, UNIQUE (table_id, begin_snapshot));
             INSERT INTO ducklake_schema_versions SELECT * FROM schema_versions_rows;
             DROP TABLE schema_versions_rows"
        },
        Kind::Sqlite => {
            "ALTER TABLE ducklake_snapshot RENAME TO snapshot_rows;
             CREATE TABLE ducklake_snapshot (
                 snapshot_id INTEGER PRIMARY KEY,
                 snapshot_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                 schema_version INTEGER NOT NULL DEFAULT 0,
                 next_catalog_id INTEGER, next_file_id INTEGER);
             INSERT INTO ducklake_snapshot
                 SELECT snapshot_id, replace(snapshot_time, '+00', ''), schema_version,
                        next_catalog_id, next_file_id FROM snapshot_rows;
             DROP TABLE snapshot_rows;
             DROP INDEX idx_files_scheduled_for_deletion_file_id;
             ALTER TABLE ducklake_files_scheduled_for_deletion RENAME TO scheduled_rows;
             CREATE TABLE ducklake_files_scheduled_for_deletion (
                 data_file_id INTEGER NOT NULL, path VARCHAR NOT NULL,
                 path_is_relative BOOLEAN NOT NULL DEFAULT 1,
                 schedule_start TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
             INSERT INTO ducklake_files_scheduled_for_deletion
                 SELECT data_file_id, path, path_is_relative,
                        replace(schedule_start, '+00', '') FROM scheduled_rows;
             DROP TABLE scheduled_rows;
             CREATE INDEX idx_files_scheduled_for_deletion_file_id
                 ON ducklake_files_scheduled_for_deletion (data_file_id);
             ALTER TABLE ducklake_schema_versions RENAME TO schema_versions_rows;
             CREATE TABLE ducklake_schema_versions (
                 begin_snapshot INTEGER NOT NULL, schema_version INTEGER NOT NULL,
                 table_id INTEGER NOT NULL, UNIQUE (table_id, begin_snapshot));
             INSERT INTO ducklake_schema_versions SELECT * FROM schema_versions_rows;
             DROP TABLE schema_versions_rows"
        },
        #[cfg(feature = "write-postgres")]
        Kind::Postgres => {
            "ALTER TABLE ducklake_snapshot ALTER COLUMN snapshot_time
                 TYPE TIMESTAMP USING snapshot_time AT TIME ZONE 'UTC';
             ALTER TABLE ducklake_files_scheduled_for_deletion ALTER COLUMN schedule_start
                 TYPE TIMESTAMP USING schedule_start AT TIME ZONE 'UTC';
             ALTER TABLE ducklake_schema_versions ADD UNIQUE (table_id, begin_snapshot);
             ALTER DATABASE postgres SET timezone TO 'Asia/Kolkata'"
        },
        #[cfg(feature = "write-mysql")]
        Kind::Mysql => "ALTER TABLE ducklake_schema_versions ADD UNIQUE (table_id, begin_snapshot)",
    }
}

/// `migrate` brings a catalog at layout version 2 to this release's
/// declarations: the two time columns as official declares them on the
/// backend, every snapshot at the instant it had, read alike by the crate and
/// by official in a session that is not in UTC, and `ducklake_schema_versions`
/// without its unique constraint. Running it again changes nothing.
async fn migrate_keeps_snapshot_instants_and_drops_the_unique_constraint(kind: Kind) {
    let store = Store::start(kind).await;
    let zone = store.official_zone();
    store
        .writer(true)
        .await
        .unwrap()
        .set_data_path(&store.data_path())
        .unwrap();
    store.append("filed", &[1, 2], false).await;
    store.append("filed", &[3], false).await;
    let fresh = [
        store.declared("ducklake_snapshot", "snapshot_time"),
        store.declared("ducklake_files_scheduled_for_deletion", "schedule_start"),
    ];
    // What DuckDB reads the columns of official's own catalog as.
    let official = match store.scanner() {
        None | Some("postgres") => "TIMESTAMP WITH TIME ZONE",
        Some("sqlite") => "VARCHAR",
        _ => "TIMESTAMP",
    };
    assert_eq!(fresh, [official, official], "{kind:?}");
    let instants = store.crate_snapshot_times().await;
    assert_eq!(instants, store.official_snapshot_times(zone), "{kind:?}");

    store.execute(layout_2_declarations(kind)).await;
    store.record_layout_version_2().await;
    if !matches!(store.scanner(), Some("mysql")) {
        assert_ne!(
            store.declared("ducklake_snapshot", "snapshot_time"),
            official,
            "{kind:?}"
        );
    }
    let duplicate = "INSERT INTO ducklake_schema_versions VALUES (1000001, 1, 1000001);
                     INSERT INTO ducklake_schema_versions VALUES (1000001, 2, 1000001);
                     DELETE FROM ducklake_schema_versions WHERE table_id = 1000001";

    for _ in 0..2 {
        store.migrate_layout().await.unwrap();
        assert_eq!(
            [
                store.declared("ducklake_snapshot", "snapshot_time"),
                store.declared("ducklake_files_scheduled_for_deletion", "schedule_start"),
            ],
            [official, official],
            "{kind:?}"
        );
        assert_eq!(store.crate_snapshot_times().await, instants, "{kind:?}");
        assert_eq!(store.official_snapshot_times(zone), instants, "{kind:?}");
        // A second row for one table and snapshot is refused by the constraint.
        store.execute(duplicate).await;
    }
    // The migrated catalog is written and read as a new one is.
    store.append("filed", &[4], false).await;
    let written = store.crate_snapshot_times().await;
    assert_eq!(written[..instants.len()], instants[..], "{kind:?}");
    assert_eq!(written, store.official_snapshot_times(zone), "{kind:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn migrate_keeps_snapshot_instants_of_a_duckdb_catalog() {
    migrate_keeps_snapshot_instants_and_drops_the_unique_constraint(Kind::DuckDb).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn migrate_keeps_snapshot_instants_of_a_sqlite_catalog() {
    migrate_keeps_snapshot_instants_and_drops_the_unique_constraint(Kind::Sqlite).await;
}

#[cfg(feature = "write-postgres")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn migrate_keeps_snapshot_instants_of_a_postgres_catalog() {
    migrate_keeps_snapshot_instants_and_drops_the_unique_constraint(Kind::Postgres).await;
}

/// Several `migrate` runs at once on a PostgreSQL catalog at layout version 2,
/// in sessions whose `TimeZone` is not UTC, all succeed and convert the time
/// columns once: every snapshot keeps its instant.
#[cfg(feature = "write-postgres")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn concurrent_migrations_of_a_postgres_catalog_keep_snapshot_instants() {
    use datafusion_ducklake::PostgresSingleCatalogMetadataWriter;
    let store = Store::start(Kind::Postgres).await;
    store
        .writer(true)
        .await
        .unwrap()
        .set_data_path(&store.data_path())
        .unwrap();
    for round in 0..3 {
        store.append("filed", &[round], false).await;
        let instants = store.crate_snapshot_times().await;
        store.execute(layout_2_declarations(Kind::Postgres)).await;
        store.record_layout_version_2().await;
        // sqlx starts every session in UTC; these are in Asia/Kolkata.
        let mut pools = Vec::new();
        for _ in 0..4 {
            pools.push(
                sqlx::postgres::PgPoolOptions::new()
                    .after_connect(|connection, _| {
                        Box::pin(async move {
                            sqlx::Executor::execute(connection, "SET TimeZone = 'Asia/Kolkata'")
                                .await
                                .map(|_| ())
                        })
                    })
                    .connect(&store.url())
                    .await
                    .unwrap(),
            );
        }
        for pool in &pools {
            let zone: String = sqlx::query_scalar("SHOW TimeZone")
                .fetch_one(pool)
                .await
                .unwrap();
            assert_eq!(zone, "Asia/Kolkata");
        }
        let runs = pools
            .iter()
            .map(PostgresSingleCatalogMetadataWriter::migrate_pool)
            .collect::<Vec<_>>();
        for result in futures::future::join_all(runs).await {
            result.unwrap();
        }
        for pool in pools {
            pool.close().await;
        }
        assert_eq!(
            store.declared("ducklake_snapshot", "snapshot_time"),
            "TIMESTAMP WITH TIME ZONE"
        );
        assert_eq!(
            store.crate_snapshot_times().await,
            instants,
            "round {round}"
        );
    }
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn migrate_keeps_snapshot_instants_of_a_mysql_catalog() {
    migrate_keeps_snapshot_instants_and_drops_the_unique_constraint(Kind::Mysql).await;
}

/// A release before layout version 3 gathered a table's column statistics from
/// its data files alone. Official trusts them to cover the inlined rows too,
/// and prunes with them. `migrate` merges the inlined rows in, so official and
/// the crate read every row, filtered or not; a table whose rows are all
/// inlined gets the statistics a first write of them records.
async fn migrate_merges_inlined_rows_into_table_statistics(kind: Kind) {
    let store = Store::start(kind).await;
    store
        .writer(true)
        .await
        .unwrap()
        .set_data_path(&store.data_path())
        .unwrap();
    store.append("mixed", &[1, 3, 4], true).await;
    store.append("mixed", &[13], false).await;
    store.append("inlined_only", &[1, 3], true).await;
    // The statistics as release 0.9.0 recorded them.
    store
        .execute(
            "DELETE FROM ducklake_table_column_stats;
             INSERT INTO ducklake_table_column_stats
                 (table_id, column_id, contains_null, contains_nan, min_value, max_value)
             SELECT table_id, column_id, null_count > 0, contains_nan, min_value, max_value
             FROM ducklake_file_column_stats",
        )
        .await;
    store.record_layout_version_2().await;
    let below_10 = |table: &str| {
        store
            .official_rows(table, "WHERE id < 10")
            .iter()
            .map(|row| row.0)
            .collect::<Vec<_>>()
    };
    assert_eq!(below_10("mixed"), Vec::<i32>::new(), "{kind:?}");
    let recorded = |table: &str, column: &str| -> (Option<String>, Option<String>, Option<i64>) {
        store
            .metadata()
            .query_row(
                "SELECT stats.min_value, stats.max_value, CAST(stats.contains_null AS BIGINT)
                 FROM ducklake_table_column_stats stats
                 JOIN ducklake_column col
                   ON col.table_id = stats.table_id AND col.column_id = stats.column_id
                 JOIN ducklake_table tbl ON tbl.table_id = stats.table_id
                 WHERE tbl.table_name = ? AND col.column_name = ?",
                [table, column],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap()
    };
    let bounds = |min: &str, max: &str, null: i64| {
        (Some(min.to_string()), Some(max.to_string()), Some(null))
    };

    for _ in 0..2 {
        store.migrate_layout().await.unwrap();
        let mut differences = Vec::new();
        for (table, ids) in [("mixed", &[1, 3, 4, 13][..]), ("inlined_only", &[1, 3][..])] {
            differences
                .extend(read_differences(&store, "after migrate", table, &rows(ids), true).await);
        }
        assert!(differences.is_empty(), "{kind:?}: {differences:#?}");
        assert_eq!(recorded("mixed", "id"), bounds("1", "13", 0), "{kind:?}");
        assert_eq!(recorded("mixed", "name"), bounds("n1", "n4", 1), "{kind:?}");
        assert_eq!(
            recorded("inlined_only", "id"),
            bounds("1", "3", 0),
            "{kind:?}"
        );
        assert_eq!(
            recorded("inlined_only", "name"),
            bounds("n1", "n1", 1),
            "{kind:?}"
        );
    }
    // Later writes widen the merged statistics as they do a new catalog's.
    store.append("mixed", &[14], true).await;
    assert_eq!(recorded("mixed", "id"), bounds("1", "14", 0), "{kind:?}");
    let differences = read_differences(
        &store,
        "after a write",
        "mixed",
        &rows(&[1, 3, 4, 13, 14]),
        true,
    )
    .await;
    assert!(differences.is_empty(), "{kind:?}: {differences:#?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn migrate_merges_inlined_rows_into_table_statistics_of_a_duckdb_catalog() {
    migrate_merges_inlined_rows_into_table_statistics(Kind::DuckDb).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn migrate_merges_inlined_rows_into_table_statistics_of_a_sqlite_catalog() {
    migrate_merges_inlined_rows_into_table_statistics(Kind::Sqlite).await;
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn migrate_merges_inlined_rows_into_table_statistics_of_a_mysql_catalog() {
    migrate_merges_inlined_rows_into_table_statistics(Kind::Mysql).await;
}

/// `(id INT, d DECIMAL(10, 2), s STRUCT(a INT, b VARCHAR), l INT[])` rows,
/// one per id, the last of `ids` all NULL but its id.
fn nested_batch(ids: &[i32]) -> RecordBatch {
    use arrow::array::{ArrayRef, Decimal128Array, ListArray, StringArray, StructArray};
    use arrow::datatypes::Int32Type;
    let last = ids.len() - 1;
    let valid = |at: usize| at != last;
    let struct_fields = vec![
        Arc::new(Field::new("a", DataType::Int32, true)),
        Arc::new(Field::new("b", DataType::Utf8, true)),
    ];
    let list_field = Arc::new(Field::new("item", DataType::Int32, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("d", DataType::Decimal128(10, 2), true),
        Field::new("s", DataType::Struct(struct_fields.clone().into()), true),
        Field::new("l", DataType::List(Arc::clone(&list_field)), true),
    ]));
    let decimals = ids
        .iter()
        .enumerate()
        .map(|(at, id)| valid(at).then(|| i128::from(*id) * 125 - 1_000))
        .collect::<Decimal128Array>()
        .with_precision_and_scale(10, 2)
        .unwrap();
    let a: ArrayRef = Arc::new(Int32Array::from(
        ids.iter().map(|id| id * 3 - 20).collect::<Vec<_>>(),
    ));
    let b: ArrayRef = Arc::new(StringArray::from(
        ids.iter().map(|id| format!("s{id}")).collect::<Vec<_>>(),
    ));
    let structs = StructArray::try_new(
        struct_fields.into(),
        vec![a, b],
        Some((0..ids.len()).map(valid).collect::<Vec<_>>().into()),
    )
    .unwrap();
    let lists = ListArray::from_iter_primitive::<Int32Type, _, _>(
        ids.iter()
            .enumerate()
            .map(|(at, id)| valid(at).then(|| vec![Some(*id), Some(-id)])),
    );
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids.to_vec())),
            Arc::new(decimals),
            Arc::new(structs),
            Arc::new(lists),
        ],
    )
    .unwrap()
}

/// `(column_id, contains_null, min_value, max_value)` of a
/// `ducklake_table_column_stats` row, as text.
type ColumnStatsRow = (i64, Option<String>, Option<String>, Option<String>);

/// [`migrate_merges_inlined_rows_into_table_statistics`] for decimal, struct
/// and list columns: after `migrate`, a table's statistics are those this
/// release records when it writes the same rows. A table whose inlined rows
/// the merge cannot read does not stop `migrate`: its statistics become
/// unknown, which official reads as no bounds, and the other tables are
/// merged.
async fn migrate_merges_nested_and_decimal_inlined_rows(kind: Kind) {
    let store = Store::start(kind).await;
    store
        .writer(true)
        .await
        .unwrap()
        .set_data_path(&store.data_path())
        .unwrap();
    let write = |table: &'static str, ids: &'static [i32], inline: bool| {
        let store = &store;
        async move {
            DuckLakeTableWriter::new(
                store.writer(false).await.unwrap(),
                Arc::new(LocalFileSystem::new()),
            )
            .unwrap()
            .with_options(
                &DuckLakeWriteOptions::default().with_data_inlining_row_limit(if inline {
                    100
                } else {
                    0
                }),
            )
            .append_table("main", table, &[nested_batch(ids)])
            .await
            .unwrap();
        }
    };
    write("inlined_only", &[1, 2, 3], true).await;
    write("mixed", &[40, 41], false).await;
    write("mixed", &[1, 2, 3], true).await;
    write("unreadable", &[5, 6], true).await;
    let stats = |table: &str| -> Vec<ColumnStatsRow> {
        let metadata = store.metadata();
        let mut statement = metadata
            .prepare(
                "SELECT stats.column_id, CAST(stats.contains_null AS VARCHAR),
                        stats.min_value, stats.max_value
                 FROM ducklake_table_column_stats stats
                 JOIN ducklake_table tbl ON tbl.table_id = stats.table_id
                 WHERE tbl.table_name = ? ORDER BY stats.column_id",
            )
            .unwrap();
        statement
            .query_map([table], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    let written = [stats("inlined_only"), stats("mixed")];
    // Nested fields have rows too, and the decimal column has bounds.
    assert!(written[0].len() > 4, "{kind:?}: {:?}", written[0]);
    assert!(
        written[0]
            .iter()
            .any(|row| row.2.as_deref() == Some("-8.75")),
        "{kind:?}: {:?}",
        written[0]
    );
    // The statistics as release 0.9.0 recorded them, and a table whose
    // inlined rows the merge cannot read: a column of a type this release
    // does not know.
    store
        .execute(
            "DELETE FROM ducklake_table_column_stats;
             INSERT INTO ducklake_table_column_stats
                 (table_id, column_id, contains_null, contains_nan, min_value, max_value)
             SELECT table_id, column_id, null_count > 0, contains_nan, min_value, max_value
             FROM ducklake_file_column_stats",
        )
        .await;
    store
        .execute(
            "UPDATE ducklake_column SET column_type = 'no_such_type'
             WHERE column_name = 'd' AND table_id = (
                 SELECT table_id FROM ducklake_table WHERE table_name = 'unreadable')",
        )
        .await;
    store
        .execute(
            "INSERT INTO ducklake_table_column_stats
                 (table_id, column_id, contains_null, contains_nan, min_value, max_value)
             SELECT table_id, column_id, 1 = 0, NULL, '0', '1' FROM ducklake_column
             WHERE table_id = (SELECT table_id FROM ducklake_table
                               WHERE table_name = 'unreadable')",
        )
        .await;
    assert_ne!(stats("inlined_only"), written[0], "{kind:?}");
    store.record_layout_version_2().await;

    for _ in 0..2 {
        store.migrate_layout().await.unwrap();
        assert_eq!(stats("inlined_only"), written[0], "{kind:?}");
        assert_eq!(stats("mixed"), written[1], "{kind:?}");
        let unknown = stats("unreadable");
        assert!(!unknown.is_empty(), "{kind:?}");
        for (column, contains_null, min, max) in unknown {
            assert_eq!(
                (contains_null, min, max),
                (None, None, None),
                "{kind:?}: column {column} of the unreadable table"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn migrate_merges_nested_and_decimal_inlined_rows_of_a_duckdb_catalog() {
    migrate_merges_nested_and_decimal_inlined_rows(Kind::DuckDb).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn migrate_merges_nested_and_decimal_inlined_rows_of_a_sqlite_catalog() {
    migrate_merges_nested_and_decimal_inlined_rows(Kind::Sqlite).await;
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn migrate_merges_nested_and_decimal_inlined_rows_of_a_mysql_catalog() {
    migrate_merges_nested_and_decimal_inlined_rows(Kind::Mysql).await;
}

/// An inlined data table holds the columns of the schema version it was
/// created for. `migrate` finds them after the snapshot that began the
/// version was expired and a column was renamed: the `timestamptz` column a
/// release at layout version 2 declared `TIMESTAMP` is declared `TIMESTAMPTZ`,
/// at the instants it held.
#[tokio::test(flavor = "multi_thread")]
async fn migrate_declares_an_inlined_timestamptz_column_of_an_expired_snapshot() {
    let store = Store::start(Kind::DuckDb).await;
    store
        .writer(true)
        .await
        .unwrap()
        .set_data_path(&store.data_path())
        .unwrap();
    store.append("inlined", &[1, 3], true).await;
    let (physical, created): (String, i64) = store
        .metadata()
        .query_row(
            "SELECT (SELECT table_name FROM ducklake_inlined_data_tables),
                    (SELECT MAX(snapshot_id) FROM ducklake_snapshot)",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    store
        .official(&[])
        .unwrap()
        .execute_batch(
            "ALTER TABLE lake.main.inlined RENAME COLUMN \"at\" TO moment;
             CALL ducklake_expire_snapshots('lake', older_than => now());",
        )
        .unwrap();
    // Only the snapshot of the rename is left, and the inlined data table of
    // the expired one still holds its rows.
    let (oldest, held): (i64, i64) = store
        .metadata()
        .query_row(
            &format!(
                "SELECT (SELECT MIN(snapshot_id) FROM ducklake_snapshot),
                        (SELECT COUNT(*) FROM {physical})"
            ),
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert!(oldest > created, "{oldest} {created}");
    assert_eq!(held, 2);
    assert_eq!(store.declared(&physical, "at"), "TIMESTAMP WITH TIME ZONE");
    // A release at layout version 2 declared the column `TIMESTAMP` and
    // stored its UTC instant.
    store
        .execute(&format!(
            "ALTER TABLE {physical} ALTER COLUMN \"at\" SET DATA TYPE TIMESTAMP"
        ))
        .await;
    store.record_layout_version_2().await;

    for _ in 0..2 {
        store.migrate_layout().await.unwrap();
        assert_eq!(store.declared(&physical, "at"), "TIMESTAMP WITH TIME ZONE");
        let official = store.official_in("Asia/Kolkata", &[]).unwrap();
        let mut statement = official
            .prepare("SELECT id, epoch_us(moment) FROM lake.main.inlined ORDER BY id")
            .unwrap();
        let read: Vec<(i32, i64)> = statement
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(read, [(1, row(1).1), (3, row(3).1)]);
    }
}

/// `(table, column, type)` of every catalog table in `schema` of the database
/// `connection` has open, as DuckDB reads them; an inlined data table is not
/// a catalog table.
fn catalog_columns(connection: &duckdb::Connection, schema: &str) -> Vec<String> {
    let mut statement = connection
        .prepare(
            "SELECT table_name || '.' || column_name || ' ' || data_type FROM duckdb_columns()
             WHERE database_name = current_database() AND schema_name = ?
             AND table_name LIKE 'ducklake_%'
             AND NOT regexp_matches(table_name, '^ducklake_inlined_(data|delete)_[0-9]')
             ORDER BY table_name, column_index",
        )
        .unwrap();
    statement
        .query_map([schema], |row| row.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

/// A catalog the crate creates in a DuckLake format has the tables, columns
/// and column types of the catalog official DuckDB creates in that format on
/// the same backend, and records the same `version`. Official and the crate
/// then write it in turn and read the same rows, and it keeps its format.
async fn a_new_catalog_has_the_shape_official_creates(kind: Kind, format: DuckLakeFormat) {
    let store = Store::start(kind).await;
    let url = store.url();
    let writer: Arc<dyn MetadataWriter> = match kind {
        Kind::DuckDb => Arc::new(DuckdbMetadataWriter::new_with_init_format(url, format).unwrap()),
        Kind::Sqlite => Arc::new(
            SqliteMetadataWriter::new_with_init_format(&url, format)
                .await
                .unwrap(),
        ),
        #[cfg(feature = "write-postgres")]
        Kind::Postgres => Arc::new(
            datafusion_ducklake::PostgresSingleCatalogMetadataWriter::new_with_init_format(
                &url, format,
            )
            .await
            .unwrap(),
        ),
        #[cfg(feature = "write-mysql")]
        Kind::Mysql => Arc::new(
            datafusion_ducklake::MySqlMetadataWriter::new_with_init_format(&url, format)
                .await
                .unwrap(),
        ),
    };
    writer.set_data_path(&store.data_path()).unwrap();
    drop(writer);
    assert_eq!(store.metadata_values("version"), [format.as_str()]);

    // Official's own catalog of the format, beside the crate's.
    let official_file = store.temp.path().join("official.db").display().to_string();
    let official_data = store
        .temp
        .path()
        .join("official_data")
        .display()
        .to_string();
    let (target, scanned, schema, crate_schema, metadata_schema) = match store.scanner() {
        None => (
            format!("ducklake:{official_file}"),
            official_file.clone(),
            "main",
            "main",
            "",
        ),
        Some("sqlite") => (
            format!("ducklake:sqlite:{official_file}"),
            official_file.clone(),
            "main",
            "main",
            "",
        ),
        Some("postgres") => {
            store.execute("CREATE DATABASE official").await;
            let target = store
                .scanner_target()
                .replace("dbname=postgres", "dbname=official");
            (
                format!("ducklake:postgres:{target}"),
                target,
                "public",
                "public",
                "",
            )
        },
        _ => (
            format!("ducklake:mysql:{}", store.scanner_target()),
            store
                .scanner_target()
                .replace("database=test", "database=official"),
            "official",
            "test",
            ", METADATA_SCHEMA 'official'",
        ),
    };
    let version = match format {
        DuckLakeFormat::V1_0 => ", DUCKLAKE_VERSION '1.0'",
        DuckLakeFormat::V1_1 => "",
    };
    let load = store
        .scanner()
        .map(|extension| format!("LOAD {extension};"))
        .unwrap_or_default();
    duckdb::Connection::open_in_memory()
        .unwrap()
        .execute_batch(&format!(
            "LOAD ducklake; {load}
             ATTACH '{target}' AS lake (DATA_PATH '{official_data}'{version}{metadata_schema});
             DETACH lake;"
        ))
        .unwrap();
    let official = match store.scanner() {
        None => duckdb::Connection::open(&scanned).unwrap(),
        Some(extension) => open_scanned(extension, &scanned),
    };
    assert_eq!(
        catalog_columns(&store.metadata(), crate_schema),
        catalog_columns(&official, schema),
        "{kind:?} {format}"
    );
    let official_version: String = official
        .query_row(
            &format!("SELECT value FROM {schema}.ducklake_metadata WHERE key = 'version'"),
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(official_version, format.as_str(), "{kind:?}");
    drop(official);

    store.append("inlined", &[1, 3], true).await;
    store.append("filed", &[5, 6], false).await;
    let official_wrote = store
        .official_in(store.official_zone(), &[])
        .unwrap()
        .execute_batch(
            "INSERT INTO lake.main.inlined
             VALUES (13, make_timestamptz(1577836813000013), 13.1::FLOAT, 'n13');
         INSERT INTO lake.main.filed
             VALUES (17, make_timestamptz(1577836817000017), 17.1::FLOAT, 'n17');",
        );
    let (mut inlined, mut filed) = (vec![1, 3], vec![5, 6]);
    match official_wrote {
        Ok(()) => {
            inlined.push(13);
            filed.push(17);
        },
        // DuckDB's MySQL connector refuses the `UPDATE` official runs to
        // write to an existing table, so official only reads there.
        Err(error) => assert!(
            store.scanner() == Some("mysql")
                && error.to_string().contains("UPDATE syntax not supported"),
            "{kind:?}: {error}"
        ),
    }
    store.append("inlined", &[14], true).await;
    inlined.push(14);
    agree(&store, &inlined, &filed).await;
    assert_eq!(store.metadata_values("version"), [format.as_str()]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_duckdb_catalog_has_the_shape_official_creates() {
    for format in [DuckLakeFormat::V1_0, DuckLakeFormat::V1_1] {
        a_new_catalog_has_the_shape_official_creates(Kind::DuckDb, format).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_sqlite_catalog_has_the_shape_official_creates() {
    for format in [DuckLakeFormat::V1_0, DuckLakeFormat::V1_1] {
        a_new_catalog_has_the_shape_official_creates(Kind::Sqlite, format).await;
    }
}

#[cfg(feature = "write-postgres")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_new_postgres_catalog_has_the_shape_official_creates() {
    for format in [DuckLakeFormat::V1_0, DuckLakeFormat::V1_1] {
        a_new_catalog_has_the_shape_official_creates(Kind::Postgres, format).await;
    }
}

#[cfg(feature = "write-mysql")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_new_mysql_catalog_has_the_shape_official_creates() {
    for format in [DuckLakeFormat::V1_0, DuckLakeFormat::V1_1] {
        a_new_catalog_has_the_shape_official_creates(Kind::Mysql, format).await;
    }
}
