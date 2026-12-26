//! `UPDATE` and `DELETE` under data inlining, differential against official
//! DuckLake (DuckDB 2.0.1).
//!
//! Each scenario builds the same table twice — with DuckDB in an official
//! catalog and with this crate in its own — then applies one statement history
//! to each. Afterwards both catalogs must hold the same snapshot ledger, inlined
//! data and inlined deletion rows, data and delete files and table record count,
//! and read the same values with the same row ids at every snapshot the
//! statements made. Snapshot, table and data file ids are compared relative to
//! the setup, since each implementation allocates them from its own counters.

#![cfg(all(feature = "write", feature = "metadata-duckdb"))]
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Int32Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion::prelude::SessionContext;
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeTableWriter, DuckLakeWriteOptions, MetadataProvider, MetadataWriter,
    execute_ducklake_sql,
};
use duckdb::arrow::array::Array as _;
use object_store::local::LocalFileSystem;

/// Where a catalog's metadata lives.
#[derive(Clone)]
pub(crate) enum Metadata {
    Sqlite(PathBuf),
    Duckdb(PathBuf),
    Mysql {
        host: String,
        port: u16,
        database: String,
    },
    /// A PostgreSQL database, read only through `attach_raw`.
    Postgres(String),
}

impl Metadata {
    /// The `ducklake:` attach string official DuckLake opens it with.
    pub(crate) fn ducklake_uri(&self) -> String {
        match self {
            Self::Sqlite(path) => format!("ducklake:sqlite:{}", path.display()),
            Self::Duckdb(path) => format!("ducklake:{}", path.display()),
            Self::Mysql {
                host,
                port,
                database,
            } => format!("ducklake:mysql:db={database} host={host} port={port} user=root"),
            Self::Postgres(dsn) => format!("ducklake:postgres:{dsn}"),
        }
    }

    /// The `ATTACH` options official DuckLake needs to find this catalog.
    /// DuckDB 2.0.1 looks for a MySQL catalog in a schema named `main` unless
    /// `METADATA_SCHEMA` names the database.
    pub(crate) fn ducklake_attach_options(&self) -> String {
        match self {
            Self::Mysql {
                database,
                ..
            } => format!(", METADATA_SCHEMA '{database}'"),
            _ => String::new(),
        }
    }

    /// Attach the metadata database itself as `m` in a DuckDB connection.
    pub(crate) fn attach_raw(&self, connection: &duckdb::Connection) {
        let sql = match self {
            Self::Sqlite(path) => {
                format!("ATTACH '{}' AS m (TYPE sqlite, READ_ONLY)", path.display())
            },
            Self::Duckdb(path) => format!("ATTACH '{}' AS m (READ_ONLY)", path.display()),
            Self::Mysql {
                host,
                port,
                database,
            } => format!(
                "ATTACH 'db={database} host={host} port={port} user=root' AS m \
                 (TYPE mysql, READ_ONLY)"
            ),
            Self::Postgres(dsn) => format!("ATTACH '{dsn}' AS m (TYPE postgres, READ_ONLY)"),
        };
        connection.execute_batch(&sql).unwrap();
        connection.execute_batch("USE m").unwrap();
    }
}

pub(crate) fn duckdb_connection() -> duckdb::Connection {
    crate::common::ensure_ducklake_installed();
    crate::common::ensure_extension_installed("sqlite");
    crate::common::ensure_extension_installed("mysql");
    crate::common::ensure_extension_installed("postgres");
    let connection = duckdb::Connection::open_in_memory().unwrap();
    connection
        .execute_batch("LOAD ducklake; LOAD sqlite; LOAD mysql; LOAD postgres;")
        .unwrap();
    connection
}

pub(crate) fn attach_lake(
    connection: &duckdb::Connection,
    metadata: &Metadata,
    data: &Path,
    read_only: bool,
) {
    connection
        .execute_batch(&format!(
            "ATTACH '{}' AS lake (DATA_PATH '{}/'{}{})",
            metadata.ducklake_uri(),
            data.display(),
            metadata.ducklake_attach_options(),
            if read_only {
                ", READ_ONLY"
            } else {
                ""
            }
        ))
        .unwrap();
}

/// Run `statements` with official DuckLake, one transaction each.
pub(crate) fn official(metadata: &Metadata, data: &Path, statements: &[String]) {
    let connection = duckdb_connection();
    attach_lake(&connection, metadata, data, false);
    for statement in statements {
        connection
            .execute_batch(statement)
            .unwrap_or_else(|e| panic!("official `{statement}`: {e}"));
    }
}

fn duckdb_lines(batches: &[duckdb::arrow::record_batch::RecordBatch]) -> Vec<String> {
    let mut lines = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            let cells = (0..batch.num_columns())
                .map(|column| {
                    let array = batch.column(column);
                    if array.is_null(row) {
                        "NULL".to_string()
                    } else {
                        duckdb::arrow::util::display::array_value_to_string(array, row).unwrap()
                    }
                })
                .collect::<Vec<_>>();
            lines.push(cells.join(","));
        }
    }
    lines
}

pub(crate) fn query_lines(connection: &duckdb::Connection, sql: &str) -> Vec<String> {
    let mut statement = connection
        .prepare(sql)
        .unwrap_or_else(|e| panic!("`{sql}`: {e}"));
    let batches = statement.query_arrow([]).unwrap().collect::<Vec<_>>();
    duckdb_lines(&batches)
}

/// Rows of `sql` run by DuckDB over the lake `metadata` describes, read-only.
pub(crate) fn duckdb_query(metadata: &Metadata, data: &Path, sql: &str) -> Vec<String> {
    let connection = duckdb_connection();
    attach_lake(&connection, metadata, data, true);
    query_lines(&connection, sql)
}

/// `rowid, *` of `main.t` at each of `snapshots`, read by DuckDB.
fn official_values(metadata: &Metadata, data: &Path, snapshots: &[i64]) -> Vec<Vec<String>> {
    let connection = duckdb_connection();
    attach_lake(&connection, metadata, data, true);
    snapshots
        .iter()
        .map(|snapshot| {
            query_lines(
                &connection,
                &format!(
                    "SELECT * FROM (SELECT rowid AS __rowid, * FROM lake.main.t \
                     AT (VERSION => {snapshot})) ORDER BY __rowid"
                ),
            )
        })
        .collect()
}

/// `(data_file_id, delete_count, begin_snapshot, end_snapshot, partial_max)`.
type DeleteFileRow = (i64, i64, i64, Option<i64>, Option<i64>);

/// The raw catalog rows of a lake, before normalization.
#[derive(Default)]
pub(crate) struct RawDump {
    head: i64,
    table_id: i64,
    changes: Vec<(i64, String)>,
    /// Inlined data tables in schema-version order: rows `(row_id, begin, end,
    /// values...)`.
    inlined: Vec<Vec<Vec<String>>>,
    /// `(file_id, row_id, begin_snapshot)`.
    inlined_deletes: Vec<(i64, i64, i64)>,
    /// `(data_file_id, record_count, begin_snapshot, end_snapshot)`.
    data_files: Vec<(i64, i64, i64, Option<i64>)>,
    delete_files: Vec<DeleteFileRow>,
    record_count: i64,
    /// Rows of `ducklake_files_scheduled_for_deletion`.
    scheduled: i64,
    /// `ducklake_table_column_stats` rows: `column rank, contains_null,
    /// contains_nan, min_value, max_value`.
    column_stats: Vec<String>,
}

/// Read a catalog through `query`, which renders each row as comma-separated
/// cells with NULL as `NULL`, over its metadata attached as `m`.
fn raw_dump_with(query: impl Fn(&str) -> Vec<String>) -> RawDump {
    let int = |s: &str| s.parse::<i64>().unwrap();
    let opt = |s: &str| (s != "NULL").then(|| s.parse::<i64>().unwrap());
    let mut dump = RawDump {
        head: int(&query("SELECT max(snapshot_id) FROM m.ducklake_snapshot")[0]),
        table_id: int(&query(
            "SELECT table_id FROM m.ducklake_table WHERE table_name = 't' AND end_snapshot IS NULL",
        )[0]),
        ..RawDump::default()
    };
    for line in query(
        "SELECT snapshot_id, coalesce(CAST(changes_made AS VARCHAR), '') \
         FROM m.ducklake_snapshot_changes ORDER BY snapshot_id",
    ) {
        let (id, changes) = line.split_once(',').unwrap();
        dump.changes.push((int(id), changes.to_string()));
    }
    for name in query(&format!(
        "SELECT table_name FROM m.ducklake_inlined_data_tables WHERE table_id = {} \
         ORDER BY schema_version",
        dump.table_id
    )) {
        let rows = query(&format!("SELECT COLUMNS(*)::VARCHAR FROM m.\"{name}\""))
            .into_iter()
            .map(|line| line.split(',').map(str::to_string).collect())
            .collect::<Vec<Vec<String>>>();
        if !rows.is_empty() {
            dump.inlined.push(rows);
        }
    }
    let deletes = format!("ducklake_inlined_delete_{}", dump.table_id);
    // A MySQL attachment lists the tables of every database on the server, so
    // the lookup is confined to the schema `m.<table>` resolves to.
    if !query(&format!(
        "SELECT table_name FROM duckdb_tables() WHERE database_name = 'm' \
         AND schema_name = current_schema() AND table_name = '{deletes}'"
    ))
    .is_empty()
    {
        for line in query(&format!(
            "SELECT file_id, row_id, begin_snapshot FROM m.\"{deletes}\""
        )) {
            let cells = line.split(',').map(int).collect::<Vec<_>>();
            dump.inlined_deletes.push((cells[0], cells[1], cells[2]));
        }
    }
    for line in query(&format!(
        "SELECT data_file_id, record_count, begin_snapshot, end_snapshot \
         FROM m.ducklake_data_file WHERE table_id = {} AND record_count > 0",
        dump.table_id
    )) {
        let cells = line.split(',').collect::<Vec<_>>();
        dump.data_files
            .push((int(cells[0]), int(cells[1]), int(cells[2]), opt(cells[3])));
    }
    for line in query(&format!(
        "SELECT data_file_id, delete_count, begin_snapshot, end_snapshot, partial_max \
         FROM m.ducklake_delete_file WHERE table_id = {}",
        dump.table_id
    )) {
        let cells = line.split(',').collect::<Vec<_>>();
        dump.delete_files.push((
            int(cells[0]),
            int(cells[1]),
            int(cells[2]),
            opt(cells[3]),
            opt(cells[4]),
        ));
    }
    dump.scheduled = int(&query("SELECT count(*) FROM m.ducklake_files_scheduled_for_deletion")[0]);
    dump.record_count = query(&format!(
        "SELECT max(record_count) FROM m.ducklake_table_stats WHERE table_id = {}",
        dump.table_id
    ))
    .first()
    .map_or(0, |s| int(s));
    // Columns are named by their rank among the table's column ids, since each
    // implementation allocates ids from its own counter.
    dump.column_stats = query(&format!(
        "SELECT (SELECT count(DISTINCT c.column_id) FROM m.ducklake_column c \
                 WHERE c.table_id = s.table_id AND c.column_id < s.column_id), \
                contains_null, contains_nan, min_value, max_value \
         FROM m.ducklake_table_column_stats s WHERE table_id = {} ORDER BY column_id",
        dump.table_id
    ));
    dump
}

/// A catalog dump with ids made relative to the setup: snapshot `s` is `S`
/// when the setup made it and `+n` for the statements' `n`th; a data file is
/// named by its rank among the files holding setup rows, or `new`; the table
/// id is `T`.
fn normalize(dump: &RawDump, setup_head: i64) -> BTreeMap<String, Vec<String>> {
    let snap = |s: i64| {
        if s <= setup_head {
            "S".to_string()
        } else {
            format!("+{}", s - setup_head)
        }
    };
    let opt_snap = |s: Option<i64>| s.map_or("NULL".to_string(), snap);
    // Files whose rows the setup wrote, ranked by first snapshot and size: a
    // flush registers its files under the snapshots of their rows, in an order
    // each implementation picks.
    let mut ranked = dump
        .data_files
        .iter()
        .filter(|f| f.2 <= setup_head)
        .map(|f| (f.2, f.1, f.0))
        .collect::<Vec<_>>();
    ranked.sort_unstable();
    let setup_files = ranked.into_iter().map(|f| f.2).collect::<Vec<_>>();
    let file = |id: i64| {
        setup_files
            .iter()
            .position(|f| *f == id)
            .map_or("new".to_string(), |rank| format!("f{rank}"))
    };
    let table = format!(":{}", dump.table_id);
    let mut out = BTreeMap::new();
    out.insert(
        "changes".to_string(),
        dump.changes
            .iter()
            .filter(|(s, _)| *s > setup_head)
            .map(|(s, c)| {
                let tokens = c
                    .split(',')
                    .map(|token| match token.strip_suffix(&table) {
                        Some(kind) => format!("{kind}:T"),
                        None => token.to_string(),
                    })
                    .collect::<Vec<_>>();
                format!("{} {}", snap(*s), tokens.join(","))
            })
            .collect(),
    );
    let mut inlined = Vec::new();
    for (index, rows) in dump.inlined.iter().enumerate() {
        for row in rows {
            let begin = snap(row[1].parse().unwrap());
            let end = if row[2] == "NULL" {
                "NULL".to_string()
            } else {
                snap(row[2].parse().unwrap())
            };
            inlined.push(format!(
                "table{index} rowid={} {begin}..{end} [{}]",
                row[0],
                row[3..].join(",")
            ));
        }
    }
    inlined.sort();
    out.insert("inlined data".to_string(), inlined);
    let mut deletes = dump
        .inlined_deletes
        .iter()
        .map(|(f, r, b)| format!("{} pos={r} {}", file(*f), snap(*b)))
        .collect::<Vec<_>>();
    deletes.sort();
    out.insert("inlined deletes".to_string(), deletes);
    let mut files = dump
        .data_files
        .iter()
        .map(|(f, n, b, e)| format!("{} rows={n} {}..{}", file(*f), snap(*b), opt_snap(*e)))
        .collect::<Vec<_>>();
    files.sort();
    out.insert("data files".to_string(), files);
    let mut delete_files = dump
        .delete_files
        .iter()
        .map(|(f, n, b, e, max)| {
            format!(
                "{} deletes={n} {}..{} max={}",
                file(*f),
                snap(*b),
                opt_snap(*e),
                opt_snap(*max)
            )
        })
        .collect::<Vec<_>>();
    delete_files.sort();
    out.insert("delete files".to_string(), delete_files);
    out.insert(
        "scheduled for deletion".to_string(),
        vec![dump.scheduled.to_string()],
    );
    out.insert(
        "record count".to_string(),
        vec![dump.record_count.to_string()],
    );
    // A row of all-NULL statistics says no more than no row: neither lets a
    // reader prune. Official never adds a row for a column added once the
    // table's statistics exist; this crate records it as unknown.
    out.insert(
        "table column stats".to_string(),
        dump.column_stats
            .iter()
            .filter(|row| !row.ends_with(",NULL,NULL,NULL,NULL"))
            .map(|row| {
                // Booleans render as `0`/`1` or `false`/`true` by backend.
                row.split(',')
                    .map(|cell| match cell {
                        "false" => "0",
                        "true" => "1",
                        cell => cell,
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .collect(),
    );
    out
}

/// One step of building a scenario's table with this crate.
#[derive(Clone)]
pub(crate) enum CrateStep {
    /// Append rows through `DuckLakeTableWriter` (creating the table first).
    Append(RecordBatch),
    /// Append rows to another table of `main`, creating the schema.
    AppendOther(&'static str, RecordBatch),
    /// Run a statement through `execute_ducklake_sql`.
    Sql(String),
}

/// The crate's writer and provider for one backend.
pub(crate) struct CrateSide {
    pub(crate) writer: Arc<dyn MetadataWriter>,
    pub(crate) provider: Arc<dyn MetadataProvider>,
}

/// The scoped inlining limit most scenarios use.
const LIMIT: usize = 5;

async fn run_crate_sql(side: &CrateSide, statement: &str) {
    if let Some(directive) = statement
        .strip_prefix("/* api ")
        .and_then(|rest| rest.split_once(" */"))
        .map(|(directive, _)| directive)
    {
        run_crate_api(side, directive).await;
        return;
    }
    let ctx = SessionContext::new();
    let catalog =
        DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer)).unwrap();
    DuckLakeCatalog::register(&ctx, "lake", catalog);
    let handle =
        DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer)).unwrap();
    execute_ducklake_sql(&ctx, &handle, statement)
        .await
        .unwrap_or_else(|e| panic!("crate `{statement}`: {e}"))
        .collect()
        .await
        .unwrap_or_else(|e| panic!("crate `{statement}`: {e}"));
}

/// Run a statement's row-level API equivalent: `/* api <op> <query> */` before
/// the SQL official runs. `<query>`, run by this crate against `lake`, gives the
/// staged rows (or, for `delete_rowids`, the row ids); `<op>` is `delete`,
/// `update` or `upsert` (keyed on `id`), `stream` (a streaming write session),
/// `delete_rowids`, `delete_rowids_from` (the row ids as a plan), or
/// `update_rowids` (every column, then `rowid`).
async fn run_crate_api(side: &CrateSide, directive: &str) {
    let (op, query) = directive.split_once(' ').unwrap();
    let ctx = SessionContext::new();
    let catalog =
        DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer)).unwrap();
    DuckLakeCatalog::register(&ctx, "w", catalog);
    let reads = DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer))
        .unwrap()
        .with_row_lineage(true);
    DuckLakeCatalog::register(&ctx, "lake", reads);
    let staged = ctx
        .sql(query)
        .await
        .unwrap_or_else(|e| panic!("crate api `{query}`: {e}"))
        .collect()
        .await
        .unwrap_or_else(|e| panic!("crate api `{query}`: {e}"));
    let provider = ctx
        .catalog("w")
        .unwrap()
        .schema("main")
        .unwrap()
        .table("t")
        .await
        .unwrap()
        .unwrap();
    let table = (provider.as_ref() as &dyn std::any::Any)
        .downcast_ref::<datafusion_ducklake::DuckLakeTable>()
        .unwrap()
        .clone();
    let state = ctx.state();
    let keyed = table.keyed_mutation(&["id"]);
    match op {
        "delete" => {
            keyed.delete_by_keys(&state, staged).await.unwrap();
        },
        "update" => {
            keyed.update_by_keys(&state, staged).await.unwrap();
        },
        "upsert" => {
            keyed.upsert_by_keys(&state, staged).await.unwrap();
        },
        "delete_rowids" => {
            let ids = staged
                .iter()
                .flat_map(|batch| {
                    batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<arrow::array::Int64Array>()
                        .unwrap()
                        .values()
                        .to_vec()
                })
                .collect::<Vec<_>>();
            table.delete_rowids(&state, &ids).await.unwrap();
        },
        "update_rowids" => {
            table.update_rowids(&state, staged).await.unwrap();
        },
        "delete_rowids_from" => {
            let plan = datafusion::datasource::memory::MemorySourceConfig::try_new_exec(
                std::slice::from_ref(&staged),
                staged[0].schema(),
                None,
            )
            .unwrap();
            // One-id chunks and a spilling position log, so each id is
            // located on its own.
            let options = datafusion_ducklake::KeyedMutationOptions::default()
                .with_key_chunk_bytes(1)
                .with_position_buffer_bytes(1);
            table
                .keyed_mutation(&[])
                .with_options(options)
                .delete_rowids_from(&state, plan)
                .await
                .unwrap();
        },
        "stream" => {
            let schema = datafusion::catalog::TableProvider::schema(&table);
            let mut session = DuckLakeTableWriter::new(
                Arc::clone(&side.writer),
                Arc::new(LocalFileSystem::new()),
            )
            .unwrap()
            .begin_write("main", "t", &schema, datafusion_ducklake::WriteMode::Append)
            .unwrap();
            for batch in &staged {
                let columns = schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(index, field)| {
                        arrow::compute::cast(batch.column(index), field.data_type()).unwrap()
                    })
                    .collect::<Vec<_>>();
                session
                    .write_batch(&RecordBatch::try_new(Arc::clone(&schema), columns).unwrap())
                    .unwrap();
            }
            session.finish().await.unwrap();
        },
        other => panic!("unknown api directive `{other}`"),
    }
}

async fn crate_setup(side: &CrateSide, steps: &[CrateStep], limit: usize) {
    // A writer without global settings (MySQL) takes the limit at table scope
    // once the table exists.
    let mut table_scoped = side
        .writer
        .set_global_setting("data_inlining_row_limit", &limit.to_string())
        .is_err();
    for step in steps {
        match step {
            CrateStep::Append(batch) => {
                DuckLakeTableWriter::new(
                    Arc::clone(&side.writer),
                    Arc::new(LocalFileSystem::new()),
                )
                .unwrap()
                .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(limit))
                .append_table("main", "t", std::slice::from_ref(batch))
                .await
                .unwrap();
                if table_scoped {
                    let snapshot = side.provider.get_current_snapshot().unwrap();
                    let schema = side
                        .provider
                        .get_schema_by_name("main", snapshot)
                        .unwrap()
                        .unwrap();
                    let table = side
                        .provider
                        .get_table_by_name(schema.schema_id, "t", snapshot)
                        .unwrap()
                        .unwrap();
                    side.writer
                        .set_table_setting(
                            table.table_id,
                            "data_inlining_row_limit",
                            &limit.to_string(),
                        )
                        .unwrap();
                    table_scoped = false;
                }
            },
            CrateStep::AppendOther(table, batch) => {
                DuckLakeTableWriter::new(
                    Arc::clone(&side.writer),
                    Arc::new(LocalFileSystem::new()),
                )
                .unwrap()
                .append_table("main", table, std::slice::from_ref(batch))
                .await
                .unwrap();
            },
            CrateStep::Sql(statement) => run_crate_sql(side, statement).await,
        }
    }
}

/// `rowid, *` of `main.t` at each of `snapshots`, read by this crate.
async fn crate_values(provider: &Arc<dyn MetadataProvider>, snapshots: &[i64]) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for snapshot in snapshots {
        let ctx = SessionContext::new();
        let catalog = DuckLakeCatalog::with_snapshot(Arc::clone(provider), *snapshot)
            .unwrap()
            .with_row_lineage(true);
        ctx.register_catalog("tt", Arc::new(catalog));
        let batches = ctx
            .sql("SELECT * FROM tt.main.t ORDER BY rowid")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let mut lines = Vec::new();
        for batch in &batches {
            let schema = batch.schema();
            let rowid = schema.index_of("rowid").unwrap();
            let mut order = vec![rowid];
            order.extend((0..batch.num_columns()).filter(|i| *i != rowid));
            for row in 0..batch.num_rows() {
                let cells = order
                    .iter()
                    .map(|column| {
                        let array = batch.column(*column);
                        if arrow::array::Array::is_null(array, row) {
                            "NULL".to_string()
                        } else {
                            arrow::util::display::array_value_to_string(array, row).unwrap()
                        }
                    })
                    .collect::<Vec<_>>();
                lines.push(cells.join(","));
            }
        }
        out.push(lines);
    }
    out
}

/// The change-feed windows compared after `previous`: every single snapshot,
/// and their whole range.
pub(crate) fn change_windows(previous: i64, head: i64) -> Vec<(i64, i64)> {
    let mut windows = (previous + 1..=head).map(|s| (s, s)).collect::<Vec<_>>();
    if head > previous + 1 {
        windows.push((previous + 1, head));
    }
    windows
}

/// Statement indices at which change feeds are compared: before each flush and
/// at the end. After a flush has moved deleted inlined rows to Parquet, neither
/// implementation's feed reports them as official's single-snapshot windows did
/// before the flush; official's own multi-snapshot window over such rows also
/// repeats rows and reports updates as inserts.
fn phases(statements: &[String]) -> Vec<usize> {
    let mut checkpoints = statements
        .iter()
        .enumerate()
        .filter(|(index, statement)| {
            *index > 0 && statement.contains("ducklake_flush_inlined_data")
        })
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    checkpoints.push(statements.len());
    checkpoints
}

/// Change-feed rows with the leading snapshot id made relative to the setup.
fn relative_changes(lines: Vec<String>, setup_head: i64) -> Vec<String> {
    lines
        .into_iter()
        .map(|line| {
            let (snapshot, rest) = line.split_once(',').unwrap();
            format!("+{},{rest}", snapshot.parse::<i64>().unwrap() - setup_head)
        })
        .collect()
}

/// Rows of arrow-rs batches as comma-separated cells, NULL as `NULL`.
pub(crate) fn arrow_lines(batches: &[RecordBatch]) -> Vec<String> {
    let mut lines = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            let cells = (0..batch.num_columns())
                .map(|column| {
                    let array = batch.column(column);
                    if arrow::array::Array::is_null(array, row) {
                        "NULL".to_string()
                    } else {
                        arrow::util::display::array_value_to_string(array, row).unwrap()
                    }
                })
                .collect::<Vec<_>>();
            lines.push(cells.join(","));
        }
    }
    lines
}

/// A differential scenario.
pub(crate) struct Scenario {
    pub(crate) name: &'static str,
    /// The table built by official DuckLake.
    pub(crate) official_setup: Vec<String>,
    /// The same table built by this crate.
    pub(crate) crate_setup: Vec<CrateStep>,
    /// Statements both sides apply, one snapshot each.
    pub(crate) statements: Vec<String>,
    /// The scoped `data_inlining_row_limit` the crate's side sets; the official
    /// setup sets the same.
    pub(crate) limit: usize,
    /// Sections whose difference from official is documented: reported, not
    /// asserted.
    pub(crate) known_differences: Vec<&'static str>,
}

/// A crate catalog dump, taken by a backend-specific reader once the crate's
/// handles are dropped (a DuckDB metadata file admits one process lock).
/// Runs one catalog query, rendering each row as comma-separated cells.
type QueryFn = Box<dyn Fn(&str) -> Vec<String>>;

pub(crate) struct RawDumpRows(QueryFn);

/// Dump a catalog whose metadata DuckDB can attach as `m`.
pub(crate) fn duckdb_attached_rows(metadata: Metadata) -> RawDumpRows {
    let connection = duckdb_connection();
    metadata.attach_raw(&connection);
    RawDumpRows(Box::new(move |sql| query_lines(&connection, sql)))
}

/// Run `scenario`: official on `official_metadata`, the crate on the fresh
/// catalog `open_crate` initializes, then compare.
pub(crate) async fn run_scenario<F, Fut>(
    scenario: &Scenario,
    official_metadata: &Metadata,
    dir: &Path,
    open_crate: F,
    crate_dump: impl FnOnce() -> RawDumpRows,
) -> Checked
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = CrateSide>,
{
    let official_data = dir.join("official_data");
    std::fs::create_dir_all(&official_data).unwrap();
    official(official_metadata, &official_data, &scenario.official_setup);
    let raw = |metadata: &Metadata| {
        let connection = duckdb_connection();
        metadata.attach_raw(&connection);
        raw_dump_with(|sql| query_lines(&connection, sql))
    };
    let official_setup_head = raw(official_metadata).head;
    // Change feeds are compared at checkpoints before each flush and at the
    // end, over the snapshots made since the previous checkpoint: a window that
    // reaches back across a flush reads rows the flush moved, which the feeds
    // of both implementations report inconsistently (see `phases`).
    let checkpoints = phases(&scenario.statements);
    let mut expected_changes = Vec::new();
    let mut previous = official_setup_head;
    let mut done = 0;
    for checkpoint in &checkpoints {
        official(
            official_metadata,
            &official_data,
            &scenario.statements[done..*checkpoint],
        );
        done = *checkpoint;
        let head = raw(official_metadata).head;
        let connection = duckdb_connection();
        attach_lake(&connection, official_metadata, &official_data, true);
        for (a, b) in change_windows(previous, head) {
            expected_changes.push(relative_changes(
                query_lines(
                    &connection,
                    &format!(
                        "SELECT * FROM ducklake_table_changes('lake', 'main', 't', {a}, {b}) \
                         ORDER BY snapshot_id, rowid, change_type"
                    ),
                ),
                official_setup_head,
            ));
        }
        previous = head;
    }
    let official_dump = raw(official_metadata);
    let official_snapshots = (official_setup_head..=official_dump.head).collect::<Vec<_>>();
    let expected = official_values(official_metadata, &official_data, &official_snapshots);

    let (crate_setup_head, crate_head, got, got_changes) = {
        let side = open_crate().await;
        crate_setup(&side, &scenario.crate_setup, scenario.limit).await;
        let setup_head = side.provider.get_current_snapshot().unwrap();
        let ctx = SessionContext::new();
        datafusion_ducklake::register_ducklake_functions(&ctx, Arc::clone(&side.provider));
        let mut changes = Vec::new();
        let mut previous = setup_head;
        let mut done = 0;
        for checkpoint in &checkpoints {
            for statement in &scenario.statements[done..*checkpoint] {
                run_crate_sql(&side, statement).await;
            }
            done = *checkpoint;
            let head = side.provider.get_current_snapshot().unwrap();
            for (a, b) in change_windows(previous, head) {
                let batches = ctx
                    .sql(&format!(
                        "SELECT * FROM ducklake_table_changes('main.t', {a}, {b}) \
                         ORDER BY snapshot_id, rowid, change_type"
                    ))
                    .await
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                changes.push(relative_changes(arrow_lines(&batches), setup_head));
            }
            previous = head;
        }
        let head = side.provider.get_current_snapshot().unwrap();
        let snapshots = (setup_head..=head).collect::<Vec<_>>();
        (
            setup_head,
            head,
            crate_values(&side.provider, &snapshots).await,
            changes,
        )
    };
    assert_eq!(
        expected_changes.len(),
        got_changes.len(),
        "{}: change-feed windows differ",
        scenario.name
    );
    for (index, (want, got)) in expected_changes.iter().zip(&got_changes).enumerate() {
        assert_eq!(
            want, got,
            "{}: ducklake_table_changes differs in window {index}",
            scenario.name
        );
    }
    assert_eq!(
        official_dump.head - official_setup_head,
        crate_head - crate_setup_head,
        "{}: the statements made a different number of snapshots",
        scenario.name
    );
    for (index, (want, got)) in expected.iter().zip(&got).enumerate() {
        assert_eq!(
            want, got,
            "{}: values differ at snapshot +{index}",
            scenario.name
        );
    }
    assert!(
        expected.iter().any(|rows| !rows.is_empty()),
        "{}: no rows were read",
        scenario.name
    );

    let want = normalize(&official_dump, official_setup_head);
    let rows = crate_dump();
    let got = normalize(&raw_dump_with(|sql| (rows.0)(sql)), crate_setup_head);
    let mut failures = Vec::new();
    for (name, want_rows) in &want {
        let got_rows = &got[name];
        if want_rows == got_rows {
            continue;
        }
        let message = format!(
            "{}: `{name}` differs\nofficial:\n  {}\ncrate:\n  {}",
            scenario.name,
            want_rows.join("\n  "),
            got_rows.join("\n  ")
        );
        if scenario.known_differences.contains(&name.as_str()) {
            eprintln!("known difference — {message}");
        } else {
            failures.push(message);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
    Checked {
        expected,
        crate_snapshots: (crate_setup_head..=crate_head).collect(),
    }
}

/// What a scenario established: official's values at each snapshot the
/// statements made (setup head first), and the crate's matching snapshots.
pub(crate) struct Checked {
    pub(crate) expected: Vec<Vec<String>>,
    pub(crate) crate_snapshots: Vec<i64>,
}

impl Checked {
    /// Require DuckDB to read `metadata` (the crate's catalog over `data`) as
    /// official's own catalog reads.
    fn duckdb_reads(&self, metadata: &Metadata, data: &Path, name: &str) {
        let got = official_values(metadata, data, &self.crate_snapshots);
        for (index, (want, got)) in self.expected.iter().zip(&got).enumerate() {
            assert_eq!(
                want, got,
                "{name}: DuckDB reads the crate's catalog differently at snapshot +{index}"
            );
        }
    }
}

fn s(statements: &[&str]) -> Vec<String> {
    statements.iter().map(|s| (*s).to_string()).collect()
}

fn id_value(ids: impl IntoIterator<Item = i32>, value: impl Fn(i32) -> String) -> RecordBatch {
    let ids = ids.into_iter().collect::<Vec<_>>();
    let values = ids.iter().map(|id| value(*id)).collect::<Vec<_>>();
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("v", DataType::Utf8, true),
        ])),
        vec![Arc::new(Int32Array::from(ids)), Arc::new(StringArray::from(values))],
    )
    .unwrap()
}

/// Inlined and Parquet rows updated together under and over the limit, inlined
/// rows deleted, the same row updated repeatedly, a flush between updates, and
/// a final `DELETE` without `WHERE`.
pub(crate) fn scenario_basic() -> Scenario {
    Scenario {
        name: "basic",
        official_setup: s(&[
            "CALL lake.set_option('data_inlining_row_limit', 5)",
            "CREATE TABLE lake.main.t (id INTEGER, v VARCHAR)",
            "INSERT INTO lake.main.t VALUES (1, 'a'), (2, 'b'), (3, 'c')",
            "INSERT INTO lake.main.t SELECT i, 'x' || i FROM range(10, 30) r(i)",
        ]),
        crate_setup: vec![
            CrateStep::Append(id_value([1, 2, 3], |id| {
                ["a", "b", "c"][id as usize - 1].to_string()
            })),
            CrateStep::Append(id_value(10..30, |id| format!("x{id}"))),
        ],
        statements: s(&[
            "UPDATE lake.main.t SET v = 'u' WHERE id IN (2, 11, 12)",
            "UPDATE lake.main.t SET v = 'w' WHERE id >= 15",
            "DELETE FROM lake.main.t WHERE id = 13",
            "DELETE FROM lake.main.t WHERE id = 1",
            "UPDATE lake.main.t SET id = id + 100 WHERE id = 3",
            "UPDATE lake.main.t SET v = 'again' WHERE id = 103",
            "UPDATE lake.main.t SET v = 'third' WHERE id = 103",
            "CALL ducklake_flush_inlined_data('lake')",
            "UPDATE lake.main.t SET v = 'post' WHERE id IN (2, 103, 14)",
            "DELETE FROM lake.main.t WHERE id = 10",
            "DELETE FROM lake.main.t",
        ]),
        limit: LIMIT,
        known_differences: vec![],
    }
}

/// A table larger than one batch: inlined deletions spread over row groups, a
/// small update re-inlined, a large one rewritten to Parquet.
pub(crate) fn scenario_large() -> Scenario {
    Scenario {
        name: "large",
        official_setup: s(&[
            "CALL lake.set_option('data_inlining_row_limit', 5)",
            "CREATE TABLE lake.main.t (id INTEGER, v VARCHAR)",
            "INSERT INTO lake.main.t SELECT i, 'x' || i FROM range(0, 20000) r(i)",
        ]),
        crate_setup: vec![CrateStep::Append(id_value(0..20000, |id| format!("x{id}")))],
        statements: s(&[
            "DELETE FROM lake.main.t WHERE id % 5000 = 7",
            "UPDATE lake.main.t SET v = 'small' WHERE id BETWEEN 10000 AND 10003",
            "UPDATE lake.main.t SET v = 'big' WHERE id < 9000 AND id % 2 = 0",
            "DELETE FROM lake.main.t WHERE id BETWEEN 15000 AND 15002",
            "UPDATE lake.main.t SET v = 'again' WHERE id IN (10000, 2, 19999)",
        ]),
        limit: LIMIT,
        known_differences: vec![],
    }
}

/// A partitioned table: deletions per file under the limit, then updates that
/// move rows across partitions, from inlined and Parquet rows together.
pub(crate) fn scenario_partitioned() -> Scenario {
    let rows = |ids: Vec<i32>, value: &dyn Fn(i32) -> String| {
        let values = ids.iter().map(|id| value(*id)).collect::<Vec<_>>();
        let parts = ids.iter().map(|id| id % 2).collect::<Vec<_>>();
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, true),
                Field::new("p", DataType::Int32, true),
                Field::new("v", DataType::Utf8, true),
            ])),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(parts)),
                Arc::new(StringArray::from(values)),
            ],
        )
        .unwrap()
    };
    Scenario {
        name: "partitioned",
        official_setup: s(&[
            "CALL lake.set_option('data_inlining_row_limit', 5)",
            "CREATE TABLE lake.main.t (id INTEGER, p INTEGER, v VARCHAR)",
            "ALTER TABLE lake.main.t SET PARTITIONED BY (p)",
            "INSERT INTO lake.main.t SELECT i, i % 2, 'y' || i FROM range(0, 20) r(i)",
            "INSERT INTO lake.main.t VALUES (101, 1, 'i')",
        ]),
        crate_setup: vec![
            // `CREATE TABLE` needs the schema, and an empty append would
            // write an empty data file official's `CREATE TABLE` does not. The
            // seed holds more rows than the limit, so it is Parquet and the
            // flush has nothing of it to move.
            CrateStep::AppendOther("seed", id_value(0..6, |_| "seed".to_string())),
            CrateStep::Sql(
                "CREATE TABLE lake.main.t (id INTEGER, p INTEGER, v VARCHAR)".to_string(),
            ),
            CrateStep::Sql("ALTER TABLE lake.main.t SET PARTITIONED BY (p)".to_string()),
            CrateStep::Append(rows((0..20).collect(), &|id| format!("y{id}"))),
            CrateStep::Append(rows(vec![101], &|_| "i".to_string())),
        ],
        statements: s(&[
            "DELETE FROM lake.main.t WHERE id >= 12 AND id < 20",
            "DELETE FROM lake.main.t WHERE id = 0",
            "UPDATE lake.main.t SET v = 'u', p = 1 - p WHERE id IN (1, 2, 101)",
            "UPDATE lake.main.t SET v = 'many' WHERE id < 12",
            "CALL ducklake_flush_inlined_data('lake')",
        ]),
        limit: LIMIT,
        known_differences: vec![],
    }
}

/// Updates across a schema change: old inlined rows in the previous schema
/// version's table, their new versions in the current one.
pub(crate) fn scenario_schema_evolution() -> Scenario {
    let three = |ids: Vec<i32>, v: Vec<&str>, w: Vec<Option<i32>>| {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, true),
                Field::new("v", DataType::Utf8, true),
                Field::new("w", DataType::Int32, true),
            ])),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(v)),
                Arc::new(Int32Array::from(w)),
            ],
        )
        .unwrap()
    };
    Scenario {
        name: "schema evolution",
        official_setup: s(&[
            "CALL lake.set_option('data_inlining_row_limit', 5)",
            "CREATE TABLE lake.main.t (id INTEGER, v VARCHAR)",
            "INSERT INTO lake.main.t VALUES (1, 'a'), (2, 'b')",
            "INSERT INTO lake.main.t SELECT i, 'x' || i FROM range(10, 20) r(i)",
            "BEGIN; ALTER TABLE lake.main.t ADD COLUMN w INTEGER; \
             INSERT INTO lake.main.t VALUES (3, 'c', 30); COMMIT",
        ]),
        crate_setup: vec![
            CrateStep::Append(id_value([1, 2], |id| {
                ["a", "b"][id as usize - 1].to_string()
            })),
            CrateStep::Append(id_value(10..20, |id| format!("x{id}"))),
            CrateStep::Append(three(vec![3], vec!["c"], vec![Some(30)])),
        ],
        statements: s(&[
            "UPDATE lake.main.t SET w = id * 10 WHERE id IN (1, 3, 11)",
            "DELETE FROM lake.main.t WHERE id IN (2, 12)",
            "UPDATE lake.main.t SET v = 'z' WHERE w IS NULL",
            "CALL ducklake_flush_inlined_data('lake')",
            "DELETE FROM lake.main.t WHERE id = 3",
        ]),
        limit: LIMIT,
        known_differences: vec![],
    }
}

/// Data files over the limit through their lifecycle under `DELETE` and
/// `UPDATE`, as official's `DuckLakeDelete::FlushDelete` handles them: a
/// filtered `DELETE` or `UPDATE` that empties a file drops it, with or without
/// a delete file; a second delete from a file with a delete file rewrites it
/// with each position's snapshot and removes the old one; and a `DELETE`
/// without `WHERE` writes a delete file for a file with inlined deletions
/// rather than dropping it. Under a limit of `0` the inlined steps write delete
/// files instead.
pub(crate) fn scenario_file_lifecycle(limit: usize) -> Scenario {
    let ranges = [(0, 20), (20, 40), (40, 80), (80, 100), (100, 120), (120, 140)];
    let mut official_setup = s(&[
        &format!("CALL lake.set_option('data_inlining_row_limit', {limit})"),
        "CREATE TABLE lake.main.t (id INTEGER, v VARCHAR)",
    ]);
    official_setup.extend(ranges.iter().map(|(from, to)| {
        format!("INSERT INTO lake.main.t SELECT i, 'x' || i FROM range({from}, {to}) r(i)")
    }));
    Scenario {
        name: if limit == 0 {
            "file lifecycle, limit 0"
        } else {
            "file lifecycle"
        },
        official_setup,
        crate_setup: ranges
            .iter()
            .map(|(from, to)| CrateStep::Append(id_value(*from..*to, |id| format!("x{id}"))))
            .collect(),
        statements: s(&[
            // Empties the first file, which has no delete file.
            "DELETE FROM lake.main.t WHERE id < 20",
            "DELETE FROM lake.main.t WHERE id BETWEEN 20 AND 29",
            // Empties the second file through its delete file.
            "DELETE FROM lake.main.t WHERE id BETWEEN 30 AND 39",
            "DELETE FROM lake.main.t WHERE id BETWEEN 40 AND 49",
            // Deletes from a file with a delete file, twice.
            "DELETE FROM lake.main.t WHERE id BETWEEN 50 AND 59",
            "UPDATE lake.main.t SET v = 'u' WHERE id BETWEEN 60 AND 69",
            // An UPDATE that empties a file.
            "UPDATE lake.main.t SET v = 'z' WHERE id >= 80 AND id < 100",
            "DELETE FROM lake.main.t WHERE id = 70",
            "DELETE FROM lake.main.t WHERE id = 100",
            "DELETE FROM lake.main.t WHERE id = 120",
            "DELETE FROM lake.main.t WHERE id BETWEEN 121 AND 130",
            "DELETE FROM lake.main.t",
        ]),
        limit,
        known_differences: vec![],
    }
}

/// The row-level APIs where official has an equivalent statement: a keyed
/// delete, update and upsert (official's `DELETE`, `UPDATE`, and a `DELETE`
/// with an `INSERT` in one transaction), a streaming write session (an
/// `INSERT`) and a delete by row id, over inlined and Parquet rows, under and
/// over the limit, around a flush.
pub(crate) fn scenario_row_apis() -> Scenario {
    let values = |ids: std::ops::RangeInclusive<i32>, prefix: &str| {
        ids.map(|id| format!("({id}, '{prefix}{id}')"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let upsert = |ids: &[i32], prefix: &str| {
        let list = ids
            .iter()
            .map(i32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let rows = ids
            .iter()
            .map(|id| format!("({id}, '{prefix}{id}')"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "/* api upsert SELECT CAST(column1 AS INT) AS id, column2 AS v FROM (VALUES {rows}) */ \
             BEGIN; DELETE FROM lake.main.t WHERE id IN ({list}); \
             INSERT INTO lake.main.t VALUES {rows}; COMMIT;"
        )
    };
    Scenario {
        name: "row_apis",
        official_setup: s(&[
            "CALL lake.set_option('data_inlining_row_limit', 5)",
            "CREATE TABLE lake.main.t (id INTEGER, v VARCHAR)",
            "INSERT INTO lake.main.t VALUES (1, 'a'), (2, 'b'), (3, 'c')",
            "INSERT INTO lake.main.t SELECT i, 'x' || i FROM range(10, 30) r(i)",
        ]),
        crate_setup: vec![
            CrateStep::Append(id_value([1, 2, 3], |id| {
                ["a", "b", "c"][id as usize - 1].to_string()
            })),
            CrateStep::Append(id_value(10..30, |id| format!("x{id}"))),
        ],
        statements: vec![
            "/* api delete SELECT id FROM lake.main.t WHERE id IN (2, 11, 12) */ \
             DELETE FROM lake.main.t WHERE id IN (2, 11, 12)"
                .to_string(),
            "/* api update SELECT id, 'u' || CAST(id AS VARCHAR) AS v FROM lake.main.t \
             WHERE id IN (1, 13) */ UPDATE lake.main.t SET v = 'u' || id WHERE id IN (1, 13)"
                .to_string(),
            "/* api update SELECT id, 'w' AS v FROM lake.main.t WHERE id >= 20 */ \
             UPDATE lake.main.t SET v = 'w' WHERE id >= 20"
                .to_string(),
            upsert(&[3, 14, 40], "n"),
            upsert(&[15, 16, 17, 18, 19, 50, 51, 52], "m"),
            format!(
                "/* api stream SELECT CAST(column1 AS INT) AS id, column2 AS v FROM (VALUES {}) */ \
                 INSERT INTO lake.main.t VALUES {}",
                values(60..=61, "s"),
                values(60..=61, "s")
            ),
            format!(
                "/* api stream SELECT CAST(column1 AS INT) AS id, column2 AS v FROM (VALUES {}) */ \
                 INSERT INTO lake.main.t VALUES {}",
                values(70..=79, "l"),
                values(70..=79, "l")
            ),
            "CALL ducklake_flush_inlined_data('lake')".to_string(),
            "/* api delete_rowids SELECT rowid FROM lake.main.t WHERE id IN (40, 60, 21) */ \
             DELETE FROM lake.main.t WHERE id IN (40, 60, 21)"
                .to_string(),
            upsert(&[61, 22], "z"),
            "/* api delete SELECT id FROM lake.main.t WHERE id >= 70 */ \
             DELETE FROM lake.main.t WHERE id >= 70"
                .to_string(),
        ],
        limit: LIMIT,
        known_differences: vec![],
    }
}

/// Keyed mutations of more keys than an `IN` list prunes with, which prune
/// by ranges around the keys' clusters: keys in two far-apart clusters, more
/// keys than ranges, and keys spread over every file, against official's
/// `DELETE`, `UPDATE` and `DELETE` with `INSERT`, over Parquet files only.
pub(crate) fn scenario_clustered_keys() -> Scenario {
    let ranges = [(0, 100), (100, 200), (200, 300), (300, 400), (400, 500)];
    let mut official_setup = s(&[
        "CALL lake.set_option('data_inlining_row_limit', 0)",
        "CREATE TABLE lake.main.t (id INTEGER, v VARCHAR)",
    ]);
    official_setup.extend(ranges.iter().map(|(from, to)| {
        format!("INSERT INTO lake.main.t SELECT i, 'x' || i FROM range({from}, {to}) r(i)")
    }));
    let list = |ids: &[i32]| {
        ids.iter()
            .map(i32::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };
    // 30 keys: 15 at each end of the table.
    let two_clusters: Vec<i32> = (5..20).chain(480..495).collect();
    // 80 keys, more than the ranges: 40 in each of two clusters.
    let many: Vec<i32> = (110..150).chain(310..350).collect();
    // 70 keys spread over every file.
    let spread: Vec<i32> = (0..70).map(|i| 3 + i * 7).collect();
    // 25 keys, 20 present and 5 new, in two clusters.
    let upserted: Vec<i32> = (200..210).chain(390..400).chain(600..605).collect();
    let rows = upserted
        .iter()
        .map(|id| format!("({id}, 'n{id}')"))
        .collect::<Vec<_>>()
        .join(", ");
    Scenario {
        name: "clustered keys",
        official_setup,
        crate_setup: ranges
            .iter()
            .map(|(from, to)| CrateStep::Append(id_value(*from..*to, |id| format!("x{id}"))))
            .collect(),
        statements: vec![
            format!(
                "/* api delete SELECT id FROM lake.main.t WHERE id IN ({0}) */ \
                 DELETE FROM lake.main.t WHERE id IN ({0})",
                list(&two_clusters)
            ),
            format!(
                "/* api update SELECT id, 'u' || CAST(id AS VARCHAR) AS v FROM lake.main.t \
                 WHERE id IN ({0}) */ UPDATE lake.main.t SET v = 'u' || id WHERE id IN ({0})",
                list(&many)
            ),
            format!(
                "/* api delete SELECT id FROM lake.main.t WHERE id IN ({0}) */ \
                 DELETE FROM lake.main.t WHERE id IN ({0})",
                list(&spread)
            ),
            format!(
                "/* api upsert SELECT CAST(column1 AS INT) AS id, column2 AS v FROM (VALUES {rows}) */ \
                 BEGIN; DELETE FROM lake.main.t WHERE id IN ({}); \
                 INSERT INTO lake.main.t VALUES {rows}; COMMIT;",
                list(&upserted)
            ),
        ],
        limit: 0,
        known_differences: vec![],
    }
}

/// `update_rowids` against official's `UPDATE ... WHERE rowid IN (...)`: on
/// inlined rows, a positional Parquet file, a file with inlined deletions and
/// a live delete file, a file of new versions with embedded rowids, rows a
/// flush moved to Parquet, and inlined and Parquet rows together; one row
/// (under the limit) and many (over it).
pub(crate) fn scenario_update_rowids() -> Scenario {
    let update = |set: &str, row_ids: &str| {
        format!(
            "/* api update_rowids SELECT id, {set} AS v, rowid FROM lake.main.t \
             WHERE rowid IN ({row_ids}) */ \
             UPDATE lake.main.t SET v = {set} WHERE rowid IN ({row_ids})"
        )
    };
    Scenario {
        name: "update_rowids",
        official_setup: s(&[
            "CALL lake.set_option('data_inlining_row_limit', 5)",
            "CREATE TABLE lake.main.t (id INTEGER, v VARCHAR)",
            "INSERT INTO lake.main.t VALUES (1, 'a'), (2, 'b'), (3, 'c')",
            "INSERT INTO lake.main.t SELECT i, 'x' || i FROM range(10, 30) r(i)",
        ]),
        crate_setup: vec![
            CrateStep::Append(id_value([1, 2, 3], |id| {
                ["a", "b", "c"][id as usize - 1].to_string()
            })),
            CrateStep::Append(id_value(10..30, |id| format!("x{id}"))),
        ],
        // Rowids: 0..=2 inlined (ids 1..=3), 3..=22 in one Parquet file (ids
        // 10..=29).
        statements: vec![
            update("'one inlined'", "0"),
            update("'one parquet'", "3"),
            update("'c' || CAST(id AS VARCHAR)", "1, 4, 5"),
            "/* api delete_rowids SELECT rowid FROM lake.main.t WHERE rowid BETWEEN 6 AND 11 */ \
             DELETE FROM lake.main.t WHERE rowid BETWEEN 6 AND 11"
                .to_string(),
            update("'many'", "12, 13, 14, 15, 16, 17, 18, 19"),
            update("'again'", "13, 14"),
            // A join that matches rowid 20 twice updates it once.
            "/* api update_rowids SELECT t.id, src.v AS v, t.rowid FROM lake.main.t t \
             JOIN (VALUES (20, 'dup'), (20, 'dup'), (21, 'dup')) AS src(rid, v) \
             ON t.rowid = src.rid */ \
             UPDATE lake.main.t SET v = src.v \
             FROM (VALUES (20, 'dup'), (20, 'dup'), (21, 'dup')) AS src(rid, v) \
             WHERE t.rowid = src.rid"
                .to_string(),
            "CALL ducklake_flush_inlined_data('lake')".to_string(),
            update("'flushed'", "0, 3, 20"),
            update("'after flush'", "1, 2, 4, 5, 12, 15, 21, 22"),
            update("'mixed'", "0, 3, 20, 16, 17, 18"),
            // Last: a delete by rowid of every row the last update wrote,
            // so the positions it deletes do not depend on the order that
            // update wrote its rows in, given twice and with ids no row has
            // (7 is deleted, 99 never assigned).
            "/* api delete_rowids_from SELECT CAST(column1 AS BIGINT) AS rid FROM (VALUES (0), \
             (3), (16), (17), (18), (20), (20), (7), (99)) */ \
             DELETE FROM lake.main.t WHERE rowid IN (0, 3, 16, 17, 18, 20, 7, 99)"
                .to_string(),
        ],
        limit: LIMIT,
        known_differences: vec![],
    }
}

/// [`scenario_partitioned`]'s table, updated by rowid: a changed partition
/// value moves the row.
pub(crate) fn scenario_update_rowids_partitioned() -> Scenario {
    let base = scenario_partitioned();
    let update = |p: &str, v: &str, predicate: &str| {
        format!(
            "/* api update_rowids SELECT id, {p} AS p, {v} AS v, rowid FROM lake.main.t \
             WHERE {predicate} */ UPDATE lake.main.t SET p = {p}, v = {v} WHERE {predicate}"
        )
    };
    Scenario {
        name: "update_rowids_partitioned",
        official_setup: base.official_setup,
        crate_setup: base.crate_setup,
        statements: vec![
            update("CAST(1 - p AS INTEGER)", "'moved'", "id IN (1, 2, 101)"),
            update("p", "'stay'", "id = 3"),
            update("CAST(1 - p AS INTEGER)", "'many'", "id < 12 AND id > 3"),
            "CALL ducklake_flush_inlined_data('lake')".to_string(),
            update("CAST(1 - p AS INTEGER)", "'back'", "id IN (1, 2, 5, 101)"),
        ],
        limit: LIMIT,
        known_differences: base.known_differences,
    }
}

/// [`scenario_schema_evolution`]'s table, updated by rowid: inlined rows of
/// the table's first schema and of its second, and Parquet rows.
pub(crate) fn scenario_update_rowids_schema_evolution() -> Scenario {
    let base = scenario_schema_evolution();
    let update = |v: &str, w: &str, predicate: &str| {
        format!(
            "/* api update_rowids SELECT id, {v} AS v, {w} AS w, rowid FROM lake.main.t \
             WHERE {predicate} */ UPDATE lake.main.t SET v = {v}, w = {w} WHERE {predicate}"
        )
    };
    Scenario {
        name: "update_rowids_schema_evolution",
        official_setup: base.official_setup,
        crate_setup: base.crate_setup,
        statements: vec![
            update("v", "CAST(id * 10 AS INTEGER)", "id IN (1, 3, 11)"),
            update("'y'", "w", "id = 2"),
            "CALL ducklake_flush_inlined_data('lake')".to_string(),
            update("'z'", "w", "id IN (1, 2)"),
            // Last: the rows come from several files.
            update("'last'", "CAST(id AS INTEGER)", "w IS NULL OR id = 3"),
        ],
        limit: LIMIT,
        known_differences: base.known_differences,
    }
}

pub(crate) fn scenarios() -> Vec<Scenario> {
    vec![
        scenario_basic(),
        scenario_large(),
        scenario_partitioned(),
        scenario_schema_evolution(),
        scenario_file_lifecycle(LIMIT),
        scenario_file_lifecycle(0),
        scenario_row_apis(),
        scenario_clustered_keys(),
        scenario_update_rowids(),
        scenario_update_rowids_partitioned(),
        scenario_update_rowids_schema_evolution(),
    ]
}

/// A scratch directory, kept after the test when `DUCKLAKE_DIFF_DEBUG` is set.
fn scratch_dir() -> (Option<tempfile::TempDir>, PathBuf) {
    let temp = tempfile::TempDir::new().unwrap();
    if std::env::var_os("DUCKLAKE_DIFF_DEBUG").is_some() {
        let path = temp.keep();
        eprintln!("scratch directory {}", path.display());
        (None, path)
    } else {
        let path = temp.path().to_path_buf();
        (Some(temp), path)
    }
}

#[cfg(feature = "write-sqlite")]
mod sqlite {
    use super::*;
    use datafusion_ducklake::{SqliteMetadataProvider, SqliteMetadataWriter};

    async fn run(scenario: Scenario) {
        run_in(scenario).await;
    }

    /// Run `scenario`, returning its scratch directory: the crate's catalog is
    /// `crate.db` over `crate_data`, readable by DuckDB.
    async fn run_in(scenario: Scenario) -> (Option<tempfile::TempDir>, PathBuf) {
        let (temp, dir) = scratch_dir();
        let crate_path = dir.join("crate.db");
        let data = dir.join("crate_data");
        std::fs::create_dir_all(&data).unwrap();
        let url = format!("sqlite:{}?mode=rwc", crate_path.display());
        let checked = run_scenario(
            &scenario,
            &Metadata::Sqlite(dir.join("official.db")),
            &dir,
            || async move {
                let writer = SqliteMetadataWriter::new_with_init(&url).await.unwrap();
                writer.set_data_path(data.to_str().unwrap()).unwrap();
                CrateSide {
                    writer: Arc::new(writer),
                    provider: Arc::new(SqliteMetadataProvider::new(&url).await.unwrap()),
                }
            },
            || duckdb_attached_rows(Metadata::Sqlite(crate_path.clone())),
        )
        .await;
        checked.duckdb_reads(
            &Metadata::Sqlite(crate_path.clone()),
            &dir.join("crate_data"),
            scenario.name,
        );
        (temp, dir)
    }

    /// DuckDB prunes files and inlined tables by `ducklake_table_column_stats`,
    /// so the statistics of inlined rows must cover their values.
    #[tokio::test(flavor = "multi_thread")]
    async fn duckdb_finds_inlined_update_values() {
        let (_temp, dir) = run_in(scenario_large()).await;
        let rows = duckdb_query(
            &Metadata::Sqlite(dir.join("crate.db")),
            &dir.join("crate_data"),
            "SELECT count(*) FROM lake.main.t WHERE v = 'again'",
        );
        assert_eq!(rows, vec!["3".to_string()]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn basic() {
        run(scenario_basic()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn large() {
        run(scenario_large()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn partitioned() {
        run(scenario_partitioned()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn schema_evolution() {
        run(scenario_schema_evolution()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn file_lifecycle() {
        run(scenario_file_lifecycle(LIMIT)).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn file_lifecycle_zero_limit() {
        run(scenario_file_lifecycle(0)).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn row_apis() {
        run(scenario_row_apis()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn clustered_keys() {
        run(scenario_clustered_keys()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn update_rowids() {
        run(scenario_update_rowids()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn update_rowids_partitioned() {
        run(scenario_update_rowids_partitioned()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn update_rowids_schema_evolution() {
        run(scenario_update_rowids_schema_evolution()).await;
    }
}

/// Statements planned at one snapshot and executed one after another, as two
/// sessions would race.
#[cfg(feature = "write-sqlite")]
mod conflicts {
    use super::*;
    use datafusion::physical_plan::{ExecutionPlan, collect};
    use datafusion_ducklake::{SqliteMetadataProvider, SqliteMetadataWriter};

    async fn side(dir: &Path) -> CrateSide {
        let url = format!("sqlite:{}?mode=rwc", dir.join("c.db").display());
        let data = dir.join("data");
        std::fs::create_dir_all(&data).unwrap();
        let writer = SqliteMetadataWriter::new_with_init(&url).await.unwrap();
        writer.set_data_path(data.to_str().unwrap()).unwrap();
        let side = CrateSide {
            writer: Arc::new(writer),
            provider: Arc::new(SqliteMetadataProvider::new(&url).await.unwrap()),
        };
        crate_setup(
            &side,
            &[
                CrateStep::Append(id_value([1, 2, 3], |id| format!("i{id}"))),
                CrateStep::Append(id_value(10..30, |id| format!("x{id}"))),
            ],
            LIMIT,
        )
        .await;
        side
    }

    async fn plan(side: &CrateSide, sql: &str) -> (SessionContext, Arc<dyn ExecutionPlan>) {
        let ctx = SessionContext::new();
        let catalog =
            DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer))
                .unwrap();
        DuckLakeCatalog::register(&ctx, "lake", catalog);
        let plan = ctx
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        (ctx, plan)
    }

    /// The second of two statements that record inlined deletions — of Parquet
    /// rows or by updating inlined rows — conflicts, as official's
    /// `inlined_delete` check does, and leaves the catalog as the first left it.
    #[tokio::test(flavor = "multi_thread")]
    async fn concurrent_inlined_deletions_conflict() {
        for (first, second) in [
            (
                "DELETE FROM lake.main.t WHERE id = 11",
                "DELETE FROM lake.main.t WHERE id = 12",
            ),
            (
                "UPDATE lake.main.t SET v = 'a' WHERE id = 1",
                "UPDATE lake.main.t SET v = 'b' WHERE id = 11",
            ),
            (
                "DELETE FROM lake.main.t WHERE id = 2",
                "DELETE FROM lake.main.t",
            ),
        ] {
            let temp = tempfile::TempDir::new().unwrap();
            let side = side(temp.path()).await;
            let (ctx_a, plan_a) = plan(&side, first).await;
            let (ctx_b, plan_b) = plan(&side, second).await;
            collect(plan_a, ctx_a.task_ctx()).await.unwrap();
            let head = side.provider.get_current_snapshot().unwrap();
            let error = collect(plan_b, ctx_b.task_ctx()).await.unwrap_err();
            assert!(
                error.to_string().contains("conflict") || error.to_string().contains("changed"),
                "`{second}` after `{first}`: {error}"
            );
            assert_eq!(side.provider.get_current_snapshot().unwrap(), head);
        }
    }

    /// Without a scoped inlining limit, `DELETE` and `UPDATE` keep writing
    /// delete files and Parquet, and inlined rows are still updated in place.
    #[tokio::test(flavor = "multi_thread")]
    async fn zero_limit_writes_delete_files() {
        let temp = tempfile::TempDir::new().unwrap();
        let side = side(temp.path()).await;
        side.writer
            .set_global_setting("data_inlining_row_limit", "0")
            .unwrap();
        run_crate_sql(&side, "DELETE FROM lake.main.t WHERE id = 11").await;
        run_crate_sql(&side, "UPDATE lake.main.t SET v = 'u' WHERE id IN (1, 12)").await;
        let pool =
            sqlx::SqlitePool::connect(&format!("sqlite:{}", temp.path().join("c.db").display()))
                .await
                .unwrap();
        let inlined_deletes: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM sqlite_master WHERE name LIKE 'ducklake_inlined_delete_%'",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(inlined_deletes, 0);
        let delete_files: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM ducklake_delete_file WHERE end_snapshot IS NULL",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(delete_files, 1);
        let head = side.provider.get_current_snapshot().unwrap();
        let rows = crate_values(&side.provider, &[head]).await.remove(0);
        assert!(rows.contains(&"0,1,u".to_string()), "{rows:?}");
        assert!(rows.contains(&"5,12,u".to_string()), "{rows:?}");
        assert!(!rows.iter().any(|row| row.starts_with("4,")), "{rows:?}");
    }
}

/// A `DELETE` that rewrites a delete file dates its deletions to the snapshot
/// after the one it read. When other snapshots commit first, it re-dates them
/// to its actual commit snapshot and retries; a concurrent rewrite of the same
/// delete file still conflicts. Official DuckLake dates the deletions to its
/// commit snapshot too.
pub(crate) mod redate {
    use super::*;
    use datafusion::physical_plan::{ExecutionPlan, collect};

    async fn plan(side: &CrateSide, sql: &str) -> (SessionContext, Arc<dyn ExecutionPlan>) {
        let ctx = SessionContext::new();
        let catalog =
            DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer))
                .unwrap();
        DuckLakeCatalog::register(&ctx, "lake", catalog);
        let plan = ctx
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        (ctx, plan)
    }

    /// `main.t`: ids 1..3 inlined, 10..29 in one Parquet file, and a delete
    /// file of 10..16 on it.
    pub(crate) async fn setup(side: &CrateSide) {
        crate_setup(
            side,
            &[
                CrateStep::Append(id_value([1, 2, 3], |id| format!("i{id}"))),
                CrateStep::Append(id_value(10..30, |id| format!("x{id}"))),
                CrateStep::Sql("DELETE FROM lake.main.t WHERE id BETWEEN 10 AND 16".to_string()),
            ],
            LIMIT,
        )
        .await;
    }

    fn ids(rows: &[String]) -> Vec<i64> {
        rows.iter()
            .map(|row| row.split(',').nth(1).unwrap().parse().unwrap())
            .collect()
    }

    fn live_delete_files(side: &CrateSide) -> usize {
        let head = side.provider.get_current_snapshot().unwrap();
        let snapshot = side
            .provider
            .get_schema_by_name("main", head)
            .unwrap()
            .unwrap();
        let table = side
            .provider
            .get_table_by_name(snapshot.schema_id, "t", head)
            .unwrap()
            .unwrap();
        side.provider
            .get_table_files_for_select(table.table_id, head)
            .unwrap()
            .iter()
            .filter(|file| file.delete_file.is_some())
            .count()
    }

    /// A commit to another table between the statement's read and its commit:
    /// the statement commits, its deletions dated to its commit snapshot.
    pub(crate) async fn interleaved_commit_to_another_table(side: &CrateSide) {
        setup(side).await;
        let (ctx, plan) = plan(side, "DELETE FROM lake.main.t WHERE id BETWEEN 20 AND 26").await;
        DuckLakeTableWriter::new(Arc::clone(&side.writer), Arc::new(LocalFileSystem::new()))
            .unwrap()
            .append_table("main", "u", &[id_value([1], |_| "u".to_string())])
            .await
            .unwrap();
        let between = side.provider.get_current_snapshot().unwrap();
        collect(plan, ctx.task_ctx()).await.unwrap();
        let head = side.provider.get_current_snapshot().unwrap();
        assert!(head > between);
        let values = crate_values(&side.provider, &[between, head]).await;
        let mut kept = vec![1, 2, 3];
        kept.extend(17..30);
        assert_eq!(ids(&values[0]), kept, "before the DELETE committed");
        kept.retain(|id| !(20..=26).contains(id));
        assert_eq!(ids(&values[1]), kept, "after the DELETE committed");
        assert_eq!(live_delete_files(side), 1);
    }

    /// A change another transaction commits to `main.t` between a statement's
    /// read and its commit.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum SameTableChange {
        /// Rows inlined into it.
        InlinedInsert,
        /// A Parquet file appended to it.
        ParquetInsert,
        /// A partition spec set on it.
        Alter,
        /// A sort order set on it.
        AlterSort,
        /// Its file with deletes rewritten.
        Compaction,
        /// Its Parquet files merged.
        Merge,
    }

    /// The table a conflict scenario starts from.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum ConflictSetup {
        /// [`setup`]: inlined rows, and a Parquet file with a delete file,
        /// under the limit [`LIMIT`].
        Inlined,
        /// Two Parquet files of ids 10..49, no deletions, under `limit`.
        Plain(usize),
        /// [`ConflictSetup::Plain`] with ids 10..16 deleted.
        WithDeleteFile(usize),
    }

    async fn conflict_setup(side: &CrateSide, setup_kind: ConflictSetup) {
        let (limit, delete) = match setup_kind {
            ConflictSetup::Inlined => return setup(side).await,
            ConflictSetup::Plain(limit) => (limit, false),
            ConflictSetup::WithDeleteFile(limit) => (limit, true),
        };
        let mut steps = vec![
            CrateStep::Append(id_value(10..30, |id| format!("x{id}"))),
            CrateStep::Append(id_value(30..50, |id| format!("x{id}"))),
        ];
        if delete {
            steps.push(CrateStep::Sql(
                "DELETE FROM lake.main.t WHERE id BETWEEN 10 AND 16".to_string(),
            ));
        }
        crate_setup(side, &steps, limit).await;
    }

    /// Official's conflict check (`CheckForConflicts`): a `DELETE` or `UPDATE`
    /// of a table another transaction inserted into or altered, or whose data
    /// file it rewrote, since the statement read it aborts, without retrying
    /// or committing; one official lets through commits.
    pub(crate) async fn conflicting_change_to_the_same_table(
        side: &CrateSide,
        statement: &str,
        change: SameTableChange,
        conflicts: bool,
    ) {
        conflicting_change_after(side, ConflictSetup::Inlined, statement, change, conflicts).await;
    }

    /// [`conflicting_change_to_the_same_table`] from `setup_kind`.
    pub(crate) async fn conflicting_change_after(
        side: &CrateSide,
        setup_kind: ConflictSetup,
        statement: &str,
        change: SameTableChange,
        conflicts: bool,
    ) {
        conflict_setup(side, setup_kind).await;
        let (ctx, plan) = plan(side, statement).await;
        apply_change(side, change).await;
        let head = side.provider.get_current_snapshot().unwrap();
        let before = crate_values(&side.provider, &[head]).await;
        let result = collect(plan, ctx.task_ctx()).await;
        if !conflicts {
            result.unwrap_or_else(|e| panic!("{statement} after {change:?}: {e}"));
            assert_eq!(side.provider.get_current_snapshot().unwrap(), head + 1);
            return;
        }
        let error = match result {
            Ok(_) => panic!("{statement} after {change:?} from {setup_kind:?} committed"),
            Err(error) => error.to_string(),
        };
        assert!(
            error.to_lowercase().contains("conflict"),
            "{statement} after {change:?}: {error}"
        );
        assert!(
            !error.contains("Exceeded the maximum retry count"),
            "{statement} after {change:?} was retried: {error}"
        );
        if !matches!(change, SameTableChange::Compaction | SameTableChange::Merge) {
            // Official checks an UPDATE's insert before its deletion.
            let action = if statement.starts_with("UPDATE")
                && matches!(change, SameTableChange::Alter | SameTableChange::AlterSort)
            {
                "insert into table"
            } else {
                "delete from table"
            };
            assert!(
                error.contains(&format!("Transaction conflict - attempting to {action}")),
                "{statement} after {change:?} from {setup_kind:?}: {error}"
            );
        }
        assert_eq!(side.provider.get_current_snapshot().unwrap(), head);
        assert_eq!(crate_values(&side.provider, &[head]).await, before);
    }

    /// Commit `change` to `main.t`, as another transaction.
    pub(crate) async fn apply_change(side: &CrateSide, change: SameTableChange) {
        match change {
            SameTableChange::InlinedInsert => {
                DuckLakeTableWriter::new(
                    Arc::clone(&side.writer),
                    Arc::new(LocalFileSystem::new()),
                )
                .unwrap()
                .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(LIMIT))
                .append_table("main", "t", &[id_value([90], |_| "n".to_string())])
                .await
                .unwrap();
            },
            SameTableChange::ParquetInsert => {
                DuckLakeTableWriter::new(
                    Arc::clone(&side.writer),
                    Arc::new(LocalFileSystem::new()),
                )
                .unwrap()
                .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(0))
                .append_table("main", "t", &[id_value(90..100, |_| "n".to_string())])
                .await
                .unwrap();
            },
            SameTableChange::Alter => {
                run_crate_sql(side, "ALTER TABLE lake.main.t SET PARTITIONED BY (id)").await;
            },
            SameTableChange::AlterSort => {
                run_crate_sql(side, "ALTER TABLE lake.main.t SET SORTED BY (id)").await;
            },
            SameTableChange::Compaction => {
                let compact = SessionContext::new();
                let catalog = DuckLakeCatalog::with_writer(
                    Arc::clone(&side.provider),
                    Arc::clone(&side.writer),
                )
                .unwrap();
                DuckLakeCatalog::register(&compact, "lake", catalog);
                let provider = compact
                    .catalog("lake")
                    .unwrap()
                    .schema("main")
                    .unwrap()
                    .table("t")
                    .await
                    .unwrap()
                    .unwrap();
                let table = (provider.as_ref() as &dyn std::any::Any)
                    .downcast_ref::<datafusion_ducklake::DuckLakeTable>()
                    .unwrap()
                    .clone();
                let rewritten = table
                    .rewrite_data_files(
                        &compact.state(),
                        datafusion_ducklake::RewriteOptions {
                            delete_threshold: 0.0,
                            data_file_ids: None,
                            sort: None,
                            target_file_size: None,
                        },
                    )
                    .await
                    .unwrap();
                assert!(rewritten.did_work());
            },
            SameTableChange::Merge => {
                let compact = SessionContext::new();
                let catalog = DuckLakeCatalog::with_writer(
                    Arc::clone(&side.provider),
                    Arc::clone(&side.writer),
                )
                .unwrap();
                DuckLakeCatalog::register(&compact, "lake", catalog);
                let provider = compact
                    .catalog("lake")
                    .unwrap()
                    .schema("main")
                    .unwrap()
                    .table("t")
                    .await
                    .unwrap()
                    .unwrap();
                let table = (provider.as_ref() as &dyn std::any::Any)
                    .downcast_ref::<datafusion_ducklake::DuckLakeTable>()
                    .unwrap()
                    .clone();
                let merged = table
                    .merge_adjacent_files(
                        &compact.state(),
                        datafusion_ducklake::MergeOptions::default(),
                    )
                    .await
                    .unwrap();
                assert!(merged.did_work());
            },
        }
    }

    /// An inlined-data flush that `change` interleaves with: the change commits
    /// while the flush writes its first object. With `file_deletion`, the flush
    /// moves an inlined deletion of a Parquet row into a delete file, which
    /// deletes from the table as official's flush does (`AddDeletes`), so a
    /// change official's `delete from table` check refuses aborts it, worded as
    /// `conflict` (`None` when it commits, as beside a merge of the table's
    /// other data files). Otherwise it moves inlined rows.
    pub(crate) async fn flush_after_concurrent_change(
        side: &CrateSide,
        file_deletion: bool,
        change: SameTableChange,
        conflict: Option<&str>,
    ) {
        conflict_setup(side, ConflictSetup::Plain(LIMIT)).await;
        if matches!(change, SameTableChange::Merge) {
            // Files without deletions to merge.
            DuckLakeTableWriter::new(Arc::clone(&side.writer), Arc::new(LocalFileSystem::new()))
                .unwrap()
                .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(LIMIT))
                .append_table("main", "t", &[id_value(50..70, |id| format!("x{id}"))])
                .await
                .unwrap();
        }
        if file_deletion {
            run_crate_sql(side, "DELETE FROM lake.main.t WHERE id = 12").await;
        } else {
            DuckLakeTableWriter::new(Arc::clone(&side.writer), Arc::new(LocalFileSystem::new()))
                .unwrap()
                .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(LIMIT))
                .append_table("main", "t", &[id_value([1, 2], |id| format!("i{id}"))])
                .await
                .unwrap();
        }
        let other = Arc::new(CrateSide {
            writer: Arc::clone(&side.writer),
            provider: Arc::clone(&side.provider),
        });
        let fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hook_fired = Arc::clone(&fired);
        let store = Arc::new(EveryPutStore {
            inner: LocalFileSystem::new(),
            armed: std::sync::atomic::AtomicBool::new(true),
            puts: std::sync::atomic::AtomicUsize::new(0),
            hook: Box::new(move || {
                let other = Arc::clone(&other);
                let fired = Arc::clone(&hook_fired);
                Box::pin(async move {
                    if !fired.swap(true, std::sync::atomic::Ordering::SeqCst) {
                        apply_change(&other, change).await;
                    }
                })
            }),
        });
        let ctx = SessionContext::new();
        ctx.register_object_store(
            &url::Url::parse("file:///").unwrap(),
            Arc::clone(&store) as _,
        );
        let catalog =
            DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer))
                .unwrap();
        DuckLakeCatalog::register(&ctx, "lake", catalog);
        datafusion_ducklake::register_ducklake_maintenance_functions(&ctx);
        let handle =
            DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer))
                .unwrap();
        let result =
            match execute_ducklake_sql(&ctx, &handle, "CALL ducklake_flush_inlined_data('lake')")
                .await
            {
                Ok(frame) => frame.collect().await.map(|_| ()),
                Err(error) => Err(error),
            };
        store
            .armed
            .store(false, std::sync::atomic::Ordering::SeqCst);
        assert!(
            fired.load(std::sync::atomic::Ordering::SeqCst),
            "{change:?} was not interleaved"
        );
        let head = side.provider.get_current_snapshot().unwrap();
        let changes = side
            .provider
            .list_snapshot_changes()
            .unwrap()
            .into_iter()
            .find(|snapshot| snapshot.snapshot_id == head)
            .and_then(|snapshot| snapshot.changes_made)
            .unwrap_or_default();
        match conflict {
            None => {
                result.unwrap_or_else(|e| panic!("flush after {change:?}: {e}"));
                let recorded = if file_deletion {
                    "deleted_from_table:"
                } else {
                    "inline_flush:"
                };
                assert!(changes.contains(recorded), "{changes}");
            },
            Some(described) => {
                let error = result.unwrap_err().to_string();
                assert!(
                    error.contains("Transaction conflict - attempting to delete from table")
                        && error.contains(&format!("but another transaction has {described}")),
                    "flush after {change:?}: {error}"
                );
                assert!(!changes.contains("deleted_from_table:"), "{changes}");
            },
        }
    }

    /// [`flush_after_concurrent_change`]'s cases: official's `delete from
    /// table` check refuses a concurrent insert or alter, and a merge of other
    /// data files of the table refuses nothing; its flush check refuses none
    /// of the inserts.
    pub(crate) const FLUSH_CASES: [(bool, SameTableChange, Option<&str>); 6] = [
        (
            true,
            SameTableChange::InlinedInsert,
            Some("inserted into it"),
        ),
        (
            true,
            SameTableChange::ParquetInsert,
            Some("inserted into it"),
        ),
        (true, SameTableChange::Alter, Some("altered it")),
        (true, SameTableChange::Merge, None),
        (false, SameTableChange::InlinedInsert, None),
        (false, SameTableChange::ParquetInsert, None),
    ];

    /// Statements and same-table changes, and whether official's check
    /// conflicts on them: deleting Parquet rows (here, rewriting a delete file)
    /// conflicts with all four, the compaction being of its data file;
    /// deleting inlined rows with all but compaction.
    pub(crate) const SAME_TABLE_CASES: [(&str, SameTableChange, bool); 10] = [
        (
            "DELETE FROM lake.main.t WHERE id BETWEEN 20 AND 26",
            SameTableChange::InlinedInsert,
            true,
        ),
        (
            "DELETE FROM lake.main.t WHERE id BETWEEN 20 AND 26",
            SameTableChange::ParquetInsert,
            true,
        ),
        (
            "DELETE FROM lake.main.t WHERE id BETWEEN 20 AND 26",
            SameTableChange::Alter,
            true,
        ),
        (
            "DELETE FROM lake.main.t WHERE id BETWEEN 20 AND 26",
            SameTableChange::Compaction,
            true,
        ),
        (
            "DELETE FROM lake.main.t WHERE id = 2",
            SameTableChange::InlinedInsert,
            true,
        ),
        (
            "DELETE FROM lake.main.t WHERE id = 2",
            SameTableChange::ParquetInsert,
            true,
        ),
        (
            "DELETE FROM lake.main.t WHERE id = 2",
            SameTableChange::Alter,
            true,
        ),
        (
            "DELETE FROM lake.main.t WHERE id = 2",
            SameTableChange::Compaction,
            false,
        ),
        (
            "UPDATE lake.main.t SET v = 'u' WHERE id = 20",
            SameTableChange::InlinedInsert,
            true,
        ),
        (
            "UPDATE lake.main.t SET v = 'u' WHERE id = 20",
            SameTableChange::Alter,
            true,
        ),
    ];

    /// Same-table changes against statements that commit without staging —
    /// the first deletion from a file over the limit, or with the limit 0 —
    /// and against ones rewriting a delete file under the limit 0: official's
    /// check conflicts on every one.
    pub(crate) const DIRECT_CASES: [(ConflictSetup, &str, SameTableChange); 14] = [
        (
            ConflictSetup::Plain(0),
            DELETE_RANGE,
            SameTableChange::InlinedInsert,
        ),
        (
            ConflictSetup::Plain(0),
            DELETE_RANGE,
            SameTableChange::ParquetInsert,
        ),
        (
            ConflictSetup::Plain(0),
            DELETE_RANGE,
            SameTableChange::Alter,
        ),
        (
            ConflictSetup::Plain(0),
            DELETE_RANGE,
            SameTableChange::Merge,
        ),
        (
            ConflictSetup::Plain(LIMIT),
            DELETE_RANGE,
            SameTableChange::ParquetInsert,
        ),
        (
            ConflictSetup::Plain(LIMIT),
            DELETE_RANGE,
            SameTableChange::AlterSort,
        ),
        (
            ConflictSetup::WithDeleteFile(0),
            DELETE_RANGE,
            SameTableChange::ParquetInsert,
        ),
        (
            ConflictSetup::WithDeleteFile(0),
            DELETE_RANGE,
            SameTableChange::Compaction,
        ),
        (
            ConflictSetup::Plain(0),
            UPDATE_RANGE,
            SameTableChange::InlinedInsert,
        ),
        (
            ConflictSetup::Plain(0),
            UPDATE_RANGE,
            SameTableChange::ParquetInsert,
        ),
        (
            ConflictSetup::Plain(0),
            UPDATE_RANGE,
            SameTableChange::AlterSort,
        ),
        (
            ConflictSetup::Plain(LIMIT),
            UPDATE_RANGE,
            SameTableChange::ParquetInsert,
        ),
        (
            ConflictSetup::WithDeleteFile(0),
            UPDATE_RANGE,
            SameTableChange::AlterSort,
        ),
        (
            ConflictSetup::WithDeleteFile(LIMIT),
            UPDATE_RANGE,
            SameTableChange::InlinedInsert,
        ),
    ];

    /// Two `DELETE`s of different Parquet files of one table, both reading
    /// the same snapshot: official's conflict check applies its insert rules
    /// only to a transaction that inserts and compares deletions per data
    /// file, so both commit. With `delete_files`, each file has a delete file
    /// the statement rewrites.
    pub(crate) async fn concurrent_deletes_of_different_files(
        side: &CrateSide,
        delete_files: bool,
    ) {
        conflict_setup(side, ConflictSetup::Plain(0)).await;
        let mut kept: Vec<i64> = (10..50).collect();
        if delete_files {
            run_crate_sql(side, "DELETE FROM lake.main.t WHERE id = 10").await;
            run_crate_sql(side, "DELETE FROM lake.main.t WHERE id = 30").await;
            kept.retain(|id| *id != 10 && *id != 30);
        }
        let (first_ctx, first) = plan(side, "DELETE FROM lake.main.t WHERE id = 12").await;
        let (second_ctx, second) = plan(side, "DELETE FROM lake.main.t WHERE id = 40").await;
        let before = side.provider.list_snapshots().unwrap().len();
        collect(first, first_ctx.task_ctx()).await.unwrap();
        collect(second, second_ctx.task_ctx())
            .await
            .expect("a DELETE of another file of the table commits");
        let head = side.provider.get_current_snapshot().unwrap();
        assert_eq!(
            side.provider.list_snapshots().unwrap().len(),
            before + 2,
            "both statements committed"
        );
        kept.retain(|id| *id != 12 && *id != 40);
        let values = crate_values(&side.provider, &[head]).await;
        assert_eq!(ids(&values[0]), kept);
        assert_eq!(live_delete_files(side), 2);
    }

    /// `snapshot:id` (and `change_type:` first, for `ducklake_table_changes`)
    /// of the rows `function` returns over `[a, b]`, read by this crate, sorted.
    async fn feed(side: &CrateSide, function: &str, a: i64, b: i64) -> Vec<String> {
        let ctx = SessionContext::new();
        datafusion_ducklake::register_ducklake_functions(&ctx, Arc::clone(&side.provider));
        let column = if function == "ducklake_table_changes" {
            "concat(change_type, ':', snapshot_id, ':', id)"
        } else {
            "concat(snapshot_id, ':', id)"
        };
        let batches = ctx
            .sql(&format!(
                "SELECT {column} FROM {function}('main.t', {a}, {b}) ORDER BY 1"
            ))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        arrow_lines(&batches)
    }

    /// `MetadataWriter::commit_deletes` with a delete file
    /// `DuckLakeTableWriter::write_delete_file` wrote for a data file another
    /// transaction recorded an inlined deletion of since `base`: it conflicts
    /// on that data file, as official's commit does, whether the inlined
    /// deletion is of a row the delete file deletes too (`overlap`) and
    /// whether the delete file records its positions (`positions`).
    pub(crate) async fn direct_delete_beside_concurrent_inlined_deletion(
        side: &CrateSide,
        overlap: bool,
        positions: bool,
    ) {
        conflict_setup(side, ConflictSetup::Plain(LIMIT)).await;
        let base = side.provider.get_current_snapshot().unwrap();
        let schema = side
            .provider
            .get_schema_by_name("main", base)
            .unwrap()
            .unwrap();
        let table = side
            .provider
            .get_table_by_name(schema.schema_id, "t", base)
            .unwrap()
            .unwrap();
        let file = side
            .provider
            .get_table_files_for_select(table.table_id, base)
            .unwrap()
            .into_iter()
            .min_by_key(|file| file.data_file_id)
            .unwrap();
        run_crate_sql(
            side,
            if overlap {
                "DELETE FROM lake.main.t WHERE id IN (22, 40)"
            } else {
                "DELETE FROM lake.main.t WHERE id IN (28, 40)"
            },
        )
        .await;
        let between = side.provider.get_current_snapshot().unwrap();
        // Ids 20..=26 sit at positions 10..=16 of the file of ids 10..29.
        let written =
            DuckLakeTableWriter::new(Arc::clone(&side.writer), Arc::new(LocalFileSystem::new()))
                .unwrap()
                .write_delete_file("main", "t", &file.file.path, &(10..17).collect::<Vec<_>>())
                .await
                .unwrap();
        let name = written.path.clone();
        let delete = if positions {
            written
        } else {
            datafusion_ducklake::DeleteFileInfo::new(
                written.path.clone(),
                written.file_size_bytes,
                written.delete_count,
            )
        };
        let error = side
            .writer
            .commit_deletes(
                table.table_id,
                "main",
                "t",
                base,
                &[datafusion_ducklake::DeleteFileEntry {
                    data_file_id: file.data_file_id,
                    expected_prev_delete_file: None,
                    delete,
                }],
                &[],
            )
            .unwrap_err();
        assert!(
            matches!(error, datafusion_ducklake::DuckLakeError::Conflict(_)),
            "{error:?}"
        );
        assert!(
            error.to_string().contains(&format!(
                "Transaction conflict - attempting to delete from file with index \"{}\" - but \
                 another transaction has deleted from it",
                file.data_file_id
            )),
            "{error}"
        );
        assert_eq!(side.provider.get_current_snapshot().unwrap(), between);
        // The caller owns the object of a delete file its commit refused.
        let mut pending = vec![PathBuf::from(side.writer.get_data_path().unwrap())];
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.file_name().is_some_and(|file| file == name.as_str()) {
                    std::fs::remove_file(path).unwrap();
                }
            }
        }
        let values = crate_values(&side.provider, &[between]).await;
        let kept: Vec<i64> = (10..50)
            .filter(|id| {
                *id != 40
                    && *id
                        != if overlap {
                            22
                        } else {
                            28
                        }
            })
            .collect();
        assert_eq!(ids(&values[0]), kept);
    }

    /// An `UPDATE` of a Parquet file another transaction recorded an inlined
    /// deletion of since the statement read it conflicts, as official's insert
    /// check refuses it: committing both would bring back the deleted row as
    /// a new row version.
    pub(crate) async fn update_after_concurrent_inlined_deletion(side: &CrateSide) {
        conflict_setup(side, ConflictSetup::Plain(LIMIT)).await;
        let (ctx, plan) = plan(side, UPDATE_RANGE).await;
        run_crate_sql(side, "DELETE FROM lake.main.t WHERE id IN (22, 40)").await;
        let head = side.provider.get_current_snapshot().unwrap();
        let before = crate_values(&side.provider, &[head]).await;
        let error = collect(plan, ctx.task_ctx()).await.unwrap_err().to_string();
        assert!(
            error.contains("Transaction conflict - attempting to insert into table")
                && error.contains("but another transaction has deleted inlined data from it"),
            "{error}"
        );
        assert_eq!(side.provider.get_current_snapshot().unwrap(), head);
        assert_eq!(crate_values(&side.provider, &[head]).await, before);
    }

    /// One side of a race on `main.t`: a statement, or a maintenance call.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Racer {
        Sql(&'static str),
        /// `ducklake_merge_adjacent_files`.
        Merge,
        /// `ducklake_rewrite_data_files` of every file with deletions.
        Rewrite,
        /// `ducklake_flush_inlined_data`.
        Flush,
    }

    impl Racer {
        /// What official DuckLake runs for it.
        fn official(self) -> String {
            match self {
                Self::Sql(sql) => sql.to_string(),
                Self::Merge => "CALL ducklake_merge_adjacent_files('lake')".to_string(),
                Self::Rewrite => {
                    "CALL ducklake_rewrite_data_files('lake', 't', delete_threshold => 0)"
                        .to_string()
                },
                Self::Flush => "CALL ducklake_flush_inlined_data('lake')".to_string(),
            }
        }

        /// Whether it reads no object before it commits, so that nothing
        /// marks the moment it has read the catalog.
        fn reads_no_object(self) -> bool {
            matches!(self, Self::Sql(sql) if !sql.contains("WHERE"))
        }
    }

    /// What builds a race's table beyond its two Parquet files.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum RaceSetup {
        /// Ids `.0..<.1` inserted in one statement, `v` being `x<id>`.
        Rows(i32, i32),
        Sql(&'static str),
    }

    /// Two transactions on `main.t`, a table of two Parquet files (ids 10..29
    /// and 30..49) under the inlining limit `limit`, then `setup`: `first`
    /// reads, `second` reads and commits, then `first` commits.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Race {
        pub(crate) limit: usize,
        pub(crate) setup: &'static [RaceSetup],
        pub(crate) first: Racer,
        pub(crate) second: Racer,
    }

    /// How the transaction that commits last ended.
    #[derive(Debug, PartialEq, Eq)]
    enum RaceOutcome {
        Committed,
        /// Official's `Transaction conflict - attempting to <action> with
        /// index "<id>" - but another transaction has <other>`. `file` is
        /// the position of a data file's id among the ids of the table's data
        /// files when the race began (each implementation numbers files from
        /// its own counter), or `None` when the id is the table's.
        Conflict {
            action: String,
            file: Option<usize>,
            other: String,
        },
    }

    impl RaceOutcome {
        /// The conflict `error` reports, given the table's data file ids when
        /// the race began, or `None` when it reports another error.
        fn conflict(error: &str, files: &[i64]) -> Option<Self> {
            let (_, rest) = error.split_once("Transaction conflict - attempting to ")?;
            let (action, rest) = rest.split_once(" with index \"")?;
            let (index, rest) = rest.split_once("\" - but another transaction has ")?;
            let index: i64 = index.parse().ok()?;
            let file = if action.ends_with("file") {
                Some(files.iter().position(|file| *file == index)?)
            } else {
                None
            };
            Some(Self::Conflict {
                action: action.to_string(),
                file,
                other: rest.lines().next()?.trim().to_string(),
            })
        }
    }

    /// Run `race` with official DuckLake, as two connections to one catalog
    /// under `dir`: how `first` ended, and the table's rows afterwards.
    fn official_race(race: &Race, dir: &Path) -> (RaceOutcome, Vec<String>) {
        let metadata = Metadata::Duckdb(dir.join("official.duckdb"));
        let data = dir.join("official_data");
        std::fs::create_dir_all(&data).unwrap();
        let first = duckdb_connection();
        attach_lake(&first, &metadata, &data, false);
        let run = |connection: &duckdb::Connection, sql: &str| {
            connection
                .execute_batch(sql)
                .unwrap_or_else(|e| panic!("official `{sql}` in {race:?}: {e}"));
        };
        let rows = |from: i32, to: i32| {
            format!("INSERT INTO lake.main.t SELECT i, 'x' || i FROM range({from}, {to}) r(i)")
        };
        run(
            &first,
            &format!(
                "CALL lake.set_option('data_inlining_row_limit', {})",
                race.limit
            ),
        );
        run(&first, "CREATE TABLE lake.main.t (id INTEGER, v VARCHAR)");
        run(&first, &rows(10, 30));
        run(&first, &rows(30, 50));
        for step in race.setup {
            match step {
                RaceSetup::Rows(from, to) => run(&first, &rows(*from, *to)),
                RaceSetup::Sql(sql) => run(&first, sql),
            }
        }
        let files: Vec<i64> = query_lines(
            &first,
            "SELECT data_file_id FROM __ducklake_metadata_lake.ducklake_data_file ORDER BY 1",
        )
        .iter()
        .map(|id| id.parse().unwrap())
        .collect();
        let second = first.try_clone().unwrap();
        run(&first, "BEGIN");
        run(&first, &race.first.official());
        run(&second, &race.second.official());
        let outcome = match first.execute_batch("COMMIT") {
            Ok(()) => RaceOutcome::Committed,
            Err(error) => {
                let error = error.to_string();
                // A failed commit may leave the transaction to roll back.
                let _ = first.execute_batch("ROLLBACK");
                RaceOutcome::conflict(&error, &files)
                    .unwrap_or_else(|| panic!("official {race:?}: {error}"))
            },
        };
        let rows = query_lines(&first, "SELECT id, v FROM lake.main.t ORDER BY id");
        (outcome, rows)
    }

    /// Every Parquet object under `dir`.
    fn parquet_objects(dir: &Path) -> Vec<PathBuf> {
        let mut objects = Vec::new();
        let mut pending = vec![dir.to_path_buf()];
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.extension().is_some_and(|ext| ext == "parquet") {
                    objects.push(path);
                }
            }
        }
        objects
    }

    /// This crate's `main.t` as a [`datafusion_ducklake::DuckLakeTable`] of `ctx`.
    async fn lake_table(ctx: &SessionContext) -> datafusion_ducklake::DuckLakeTable {
        let provider = ctx
            .catalog("lake")
            .unwrap()
            .schema("main")
            .unwrap()
            .table("t")
            .await
            .unwrap()
            .unwrap();
        (provider.as_ref() as &dyn std::any::Any)
            .downcast_ref::<datafusion_ducklake::DuckLakeTable>()
            .unwrap()
            .clone()
    }

    /// Commit `racer` to `main.t` with this crate, as another transaction.
    async fn run_racer(side: &CrateSide, racer: Racer) {
        match racer {
            Racer::Sql(sql) => run_crate_sql(side, sql).await,
            Racer::Flush => run_crate_sql(side, &racer.official()).await,
            Racer::Merge => apply_change(side, SameTableChange::Merge).await,
            Racer::Rewrite => apply_change(side, SameTableChange::Compaction).await,
        }
    }

    /// `race` through this crate against the same race through official
    /// DuckLake 2.0.1: the transaction that commits last ends the same way —
    /// committed, or the same conflict naming the same data file — and the
    /// table holds the same rows afterwards.
    ///
    /// On this crate's side `second` commits when `first` reads its first
    /// object, which is after `first` listed the table's files; a statement
    /// that reads none (a `DELETE` of every row) is planned, then `second`
    /// commits, then it runs.
    pub(crate) async fn race(side: &CrateSide, race: Race) {
        let official_dir = tempfile::TempDir::new().unwrap();
        let (expected, expected_rows) = official_race(&race, official_dir.path());

        let rows =
            |from: i32, to: i32| CrateStep::Append(id_value(from..to, |id| format!("x{id}")));
        let mut steps = vec![rows(10, 30), rows(30, 50)];
        for step in race.setup {
            steps.push(match step {
                RaceSetup::Rows(from, to) => rows(*from, *to),
                RaceSetup::Sql(sql) => CrateStep::Sql((*sql).to_string()),
            });
        }
        crate_setup(side, &steps, race.limit).await;
        let base = side.provider.get_current_snapshot().unwrap();
        let schema = side
            .provider
            .get_schema_by_name("main", base)
            .unwrap()
            .unwrap();
        let table = side
            .provider
            .get_table_by_name(schema.schema_id, "t", base)
            .unwrap()
            .unwrap();
        let mut files: Vec<i64> = side
            .provider
            .get_table_files_for_select(table.table_id, base)
            .unwrap()
            .iter()
            .map(|file| file.data_file_id)
            .collect();
        files.sort_unstable();

        let other = CrateSide {
            writer: Arc::clone(&side.writer),
            provider: Arc::clone(&side.provider),
        };
        let second = race.second;
        let data_path = PathBuf::from(side.writer.get_data_path().unwrap());
        let objects_after_second = Arc::new(std::sync::Mutex::new(Vec::new()));
        let hook: futures::future::BoxFuture<'static, ()> = {
            let data_path = data_path.clone();
            let objects = Arc::clone(&objects_after_second);
            Box::pin(async move {
                run_racer(&other, second).await;
                *objects.lock().unwrap() = parquet_objects(&data_path);
            })
        };
        let store = Arc::new(HookStore {
            inner: LocalFileSystem::new(),
            hook: tokio::sync::Mutex::new(None),
            on_read: true,
        });
        let ctx = SessionContext::new();
        ctx.register_object_store(
            &url::Url::parse("file:///").unwrap(),
            Arc::clone(&store) as _,
        );
        let catalog =
            DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer))
                .unwrap();
        DuckLakeCatalog::register(&ctx, "lake", catalog);
        let result: Result<(), String> = match race.first {
            Racer::Sql(sql) => {
                let plan = ctx
                    .sql(sql)
                    .await
                    .unwrap()
                    .create_physical_plan()
                    .await
                    .unwrap();
                if race.first.reads_no_object() {
                    hook.await;
                } else {
                    *store.hook.lock().await = Some(hook);
                }
                collect(plan, ctx.task_ctx())
                    .await
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            },
            Racer::Merge => {
                *store.hook.lock().await = Some(hook);
                lake_table(&ctx)
                    .await
                    .merge_adjacent_files(
                        &ctx.state(),
                        datafusion_ducklake::MergeOptions::default(),
                    )
                    .await
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            },
            Racer::Rewrite => {
                *store.hook.lock().await = Some(hook);
                lake_table(&ctx)
                    .await
                    .rewrite_data_files(
                        &ctx.state(),
                        datafusion_ducklake::RewriteOptions {
                            delete_threshold: 0.0,
                            data_file_ids: None,
                            sort: None,
                            target_file_size: None,
                        },
                    )
                    .await
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            },
            Racer::Flush => {
                *store.hook.lock().await = Some(hook);
                let handle = DuckLakeCatalog::with_writer(
                    Arc::clone(&side.provider),
                    Arc::clone(&side.writer),
                )
                .unwrap();
                match execute_ducklake_sql(&ctx, &handle, &race.first.official()).await {
                    Ok(frame) => frame.collect().await.map(|_| ()),
                    Err(error) => Err(error),
                }
                .map_err(|e| e.to_string())
            },
        };
        assert!(
            store.hook.lock().await.is_none(),
            "{race:?}: the second transaction never ran"
        );
        let outcome = match result {
            Ok(()) => RaceOutcome::Committed,
            Err(error) => {
                RaceOutcome::conflict(&error, &files).unwrap_or_else(|| panic!("{race:?}: {error}"))
            },
        };
        assert_eq!(outcome, expected, "{race:?}");
        if outcome != RaceOutcome::Committed && matches!(race.first, Racer::Merge | Racer::Rewrite)
        {
            // A refused compaction leaves its outputs to the orphan sweep.
            let kept = objects_after_second.lock().unwrap().clone();
            for object in parquet_objects(&data_path) {
                if !kept.contains(&object) {
                    std::fs::remove_file(object).unwrap();
                }
            }
        }

        let read = SessionContext::new();
        let catalog =
            DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer))
                .unwrap();
        DuckLakeCatalog::register(&read, "lake", catalog);
        let rows = read
            .sql("SELECT id, v FROM lake.main.t ORDER BY id")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(arrow_lines(&rows), expected_rows, "{race:?}");
    }

    const INLINED_20: Racer = Racer::Sql("DELETE FROM lake.main.t WHERE id = 20");
    const INLINED_28: Racer = Racer::Sql("DELETE FROM lake.main.t WHERE id = 28");
    const INLINED_40: Racer = Racer::Sql("DELETE FROM lake.main.t WHERE id = 40");
    const FILE_20_26: Racer = Racer::Sql(DELETE_RANGE);
    const FILE_22_28: Racer = Racer::Sql("DELETE FROM lake.main.t WHERE id BETWEEN 22 AND 28");
    const FILE_40_46: Racer = Racer::Sql("DELETE FROM lake.main.t WHERE id BETWEEN 40 AND 46");
    const DROP_FIRST: Racer = Racer::Sql("DELETE FROM lake.main.t WHERE id < 30");
    const TRUNCATE: Racer = Racer::Sql("DELETE FROM lake.main.t");
    const UPDATE_20: Racer = Racer::Sql("UPDATE lake.main.t SET v = 'u' WHERE id = 20");
    const UPDATE_40: Racer = Racer::Sql("UPDATE lake.main.t SET v = 'u' WHERE id = 40");
    const UPDATE_20_26: Racer = Racer::Sql(UPDATE_RANGE);

    /// Ids 10..16 of the first file deleted through a delete file.
    const WITH_DELETE_FILE: &[RaceSetup] =
        &[RaceSetup::Sql("DELETE FROM lake.main.t WHERE id BETWEEN 10 AND 16")];
    /// Id 11 of the first file deleted inline.
    const WITH_INLINED_DELETION: &[RaceSetup] =
        &[RaceSetup::Sql("DELETE FROM lake.main.t WHERE id = 11")];
    /// A third Parquet file, and id 11 of the first deleted inline.
    const THREE_FILES_WITH_INLINED_DELETION: &[RaceSetup] =
        &[RaceSetup::Rows(50, 70), RaceSetup::Sql("DELETE FROM lake.main.t WHERE id = 11")];

    const fn race_of(
        limit: usize,
        setup: &'static [RaceSetup],
        first: Racer,
        second: Racer,
    ) -> Race {
        Race {
            limit,
            setup,
            first,
            second,
        }
    }

    /// Official 2.0.1's per-file conflict rule (`CheckFileConflicts`), one
    /// race per pair: deletes of one data file conflict whether written to a
    /// delete file or inlined and whichever rows they delete; deletes of
    /// different data files do not; a compaction conflicts with a delete of a
    /// file it rewrites, in both orders; a flush's delete file conflicts with
    /// another delete file but not with an inlined deletion recorded since;
    /// and an `UPDATE`, which also inserts, conflicts with any deletion from
    /// its table.
    pub(crate) const RACES: [Race; 51] = [
        // Deletes of one data file: inlined against a delete file, of the
        // same row and of different rows, in both orders.
        race_of(LIMIT, &[], INLINED_20, FILE_20_26),
        race_of(LIMIT, &[], FILE_20_26, INLINED_20),
        race_of(LIMIT, &[], INLINED_28, FILE_20_26),
        race_of(LIMIT, &[], FILE_20_26, INLINED_28),
        // Two inlined deletions, two delete files, two rewrites of one delete
        // file.
        race_of(LIMIT, &[], INLINED_20, INLINED_28),
        race_of(LIMIT, &[], INLINED_20, INLINED_20),
        race_of(0, &[], INLINED_20, INLINED_28),
        race_of(LIMIT, &[], FILE_20_26, FILE_22_28),
        race_of(LIMIT, WITH_DELETE_FILE, FILE_20_26, INLINED_28),
        race_of(LIMIT, WITH_DELETE_FILE, INLINED_28, FILE_20_26),
        // Deletes of different data files.
        race_of(LIMIT, &[], INLINED_20, INLINED_40),
        race_of(0, &[], INLINED_20, INLINED_40),
        race_of(LIMIT, &[], INLINED_20, FILE_40_46),
        race_of(LIMIT, &[], FILE_20_26, INLINED_40),
        race_of(LIMIT, &[], FILE_20_26, FILE_40_46),
        // A dropped data file.
        race_of(LIMIT, &[], DROP_FIRST, INLINED_20),
        race_of(LIMIT, &[], INLINED_20, DROP_FIRST),
        race_of(LIMIT, &[], DROP_FIRST, INLINED_40),
        race_of(0, &[], TRUNCATE, INLINED_20),
        race_of(0, &[], INLINED_20, TRUNCATE),
        // A delete against a merge.
        race_of(LIMIT, &[], INLINED_20, Racer::Merge),
        race_of(0, &[], INLINED_20, Racer::Merge),
        race_of(LIMIT, &[], Racer::Merge, INLINED_20),
        race_of(0, &[], Racer::Merge, INLINED_20),
        // A merge of the table's other data files.
        race_of(
            LIMIT,
            THREE_FILES_WITH_INLINED_DELETION,
            INLINED_20,
            Racer::Merge,
        ),
        race_of(
            LIMIT,
            THREE_FILES_WITH_INLINED_DELETION,
            FILE_20_26,
            Racer::Merge,
        ),
        // A delete against a rewrite of the first file.
        race_of(LIMIT, WITH_DELETE_FILE, INLINED_28, Racer::Rewrite),
        race_of(LIMIT, WITH_DELETE_FILE, FILE_20_26, Racer::Rewrite),
        race_of(LIMIT, WITH_DELETE_FILE, INLINED_40, Racer::Rewrite),
        race_of(LIMIT, WITH_DELETE_FILE, FILE_40_46, Racer::Rewrite),
        race_of(LIMIT, WITH_DELETE_FILE, Racer::Rewrite, INLINED_28),
        race_of(LIMIT, WITH_DELETE_FILE, Racer::Rewrite, FILE_20_26),
        race_of(LIMIT, WITH_DELETE_FILE, Racer::Rewrite, INLINED_40),
        race_of(LIMIT, WITH_DELETE_FILE, Racer::Rewrite, FILE_40_46),
        // A delete against a flush of the first file's inlined deletion.
        race_of(LIMIT, WITH_INLINED_DELETION, INLINED_20, Racer::Flush),
        race_of(LIMIT, WITH_INLINED_DELETION, FILE_20_26, Racer::Flush),
        race_of(LIMIT, WITH_INLINED_DELETION, INLINED_40, Racer::Flush),
        race_of(LIMIT, WITH_INLINED_DELETION, FILE_40_46, Racer::Flush),
        race_of(LIMIT, WITH_INLINED_DELETION, Racer::Flush, INLINED_20),
        race_of(LIMIT, WITH_INLINED_DELETION, Racer::Flush, FILE_20_26),
        race_of(LIMIT, WITH_INLINED_DELETION, Racer::Flush, INLINED_40),
        race_of(LIMIT, WITH_INLINED_DELETION, Racer::Flush, FILE_40_46),
        race_of(LIMIT, WITH_INLINED_DELETION, Racer::Flush, Racer::Flush),
        // An `UPDATE` against each.
        race_of(LIMIT, &[], UPDATE_20, INLINED_40),
        race_of(LIMIT, &[], INLINED_40, UPDATE_20),
        race_of(LIMIT, &[], UPDATE_20_26, UPDATE_40),
        race_of(LIMIT, &[], UPDATE_20, Racer::Merge),
        race_of(LIMIT, &[], Racer::Merge, UPDATE_20),
        race_of(LIMIT, WITH_DELETE_FILE, UPDATE_40, Racer::Rewrite),
        race_of(LIMIT, WITH_DELETE_FILE, Racer::Rewrite, UPDATE_20),
        race_of(
            LIMIT,
            THREE_FILES_WITH_INLINED_DELETION,
            Racer::Flush,
            UPDATE_40,
        ),
    ];

    const DELETE_RANGE: &str = "DELETE FROM lake.main.t WHERE id BETWEEN 20 AND 26";
    const UPDATE_RANGE: &str = "UPDATE lake.main.t SET v = 'u' WHERE id BETWEEN 20 AND 26";

    /// One scenario of this module, run on a fresh catalog.
    pub(crate) type RedateScenario =
        Box<dyn for<'a> Fn(&'a CrateSide) -> futures::future::BoxFuture<'a, ()> + Send + Sync>;

    /// Every scenario of this module. Every layout records each snapshot's
    /// `next_file_id`, by which a statement planned before a merge and run
    /// after it is told from one planned after it.
    pub(crate) fn scenarios() -> Vec<RedateScenario> {
        let mut scenarios: Vec<RedateScenario> = vec![
            Box::new(|side| Box::pin(interleaved_commit_to_another_table(side))),
            Box::new(|side| Box::pin(concurrent_rewrites_of_one_delete_file(side))),
            Box::new(|side| Box::pin(concurrent_deletes_of_different_files(side, false))),
            Box::new(|side| Box::pin(concurrent_deletes_of_different_files(side, true))),
            Box::new(|side| Box::pin(update_after_concurrent_inlined_deletion(side))),
        ];
        for case in RACES {
            scenarios.push(Box::new(move |side| Box::pin(race(side, case))));
        }
        for (overlap, positions) in [(false, true), (true, true), (false, false)] {
            scenarios.push(Box::new(move |side| {
                Box::pin(direct_delete_beside_concurrent_inlined_deletion(
                    side, overlap, positions,
                ))
            }));
        }
        for (statement, change, conflicts) in SAME_TABLE_CASES {
            scenarios.push(Box::new(move |side| {
                Box::pin(conflicting_change_to_the_same_table(
                    side, statement, change, conflicts,
                ))
            }));
        }
        for (setup_kind, statement, change) in DIRECT_CASES {
            scenarios.push(Box::new(move |side| {
                Box::pin(conflicting_change_after(
                    side, setup_kind, statement, change, true,
                ))
            }));
        }
        for (file_deletion, change, conflict) in FLUSH_CASES {
            scenarios.push(Box::new(move |side| {
                Box::pin(flush_after_concurrent_change(
                    side,
                    file_deletion,
                    change,
                    conflict,
                ))
            }));
        }
        scenarios
    }

    /// A local store that runs `hook` before every object written through it
    /// while armed: each attempt of a statement's commit then loses to a commit
    /// the hook makes.
    struct EveryPutStore {
        inner: object_store::local::LocalFileSystem,
        armed: std::sync::atomic::AtomicBool,
        puts: std::sync::atomic::AtomicUsize,
        hook: Box<dyn Fn() -> futures::future::BoxFuture<'static, ()> + Send + Sync>,
    }

    impl std::fmt::Debug for EveryPutStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "EveryPutStore")
        }
    }

    impl std::fmt::Display for EveryPutStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "EveryPutStore({})", self.inner)
        }
    }

    impl EveryPutStore {
        async fn before_put(&self) {
            if self.armed.load(std::sync::atomic::Ordering::SeqCst) {
                self.puts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                (self.hook)().await;
            }
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for EveryPutStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.before_put().await;
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.before_put().await;
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> object_store::Result<Vec<bytes::Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    /// A statement whose every commit attempt loses to a commit to another
    /// table re-dates and retries for official's 10 attempts, then fails with
    /// official's error, leaving no object behind.
    pub(crate) async fn retries_stop_after_ten_attempts(side: &CrateSide) {
        setup(side).await;
        let other = CrateSide {
            writer: Arc::clone(&side.writer),
            provider: Arc::clone(&side.provider),
        };
        let other = Arc::new(other);
        let store = Arc::new(EveryPutStore {
            inner: LocalFileSystem::new(),
            armed: std::sync::atomic::AtomicBool::new(true),
            puts: std::sync::atomic::AtomicUsize::new(0),
            hook: Box::new(move || {
                let other = Arc::clone(&other);
                Box::pin(async move {
                    DuckLakeTableWriter::new(
                        Arc::clone(&other.writer),
                        Arc::new(LocalFileSystem::new()),
                    )
                    .unwrap()
                    .with_options(
                        &DuckLakeWriteOptions::default().with_data_inlining_row_limit(LIMIT),
                    )
                    .append_table("main", "u", &[id_value([1], |_| "u".to_string())])
                    .await
                    .unwrap();
                })
            }),
        });
        let ctx = SessionContext::new();
        ctx.register_object_store(
            &url::Url::parse("file:///").unwrap(),
            Arc::clone(&store) as _,
        );
        let catalog =
            DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer))
                .unwrap();
        DuckLakeCatalog::register(&ctx, "lake", catalog);
        let error = ctx
            .sql("DELETE FROM lake.main.t WHERE id BETWEEN 20 AND 26")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        store
            .armed
            .store(false, std::sync::atomic::Ordering::SeqCst);
        assert!(
            error.contains(
                "Failed to commit DuckLake transaction.\nExceeded the maximum retry count of 10 \
                 set by the ducklake_max_retry_count setting.\n. Consider increasing the value \
                 with: e.g., \"SET ducklake_max_retry_count = 100;\"\n"
            ),
            "{error}"
        );
        assert_eq!(
            store.puts.load(std::sync::atomic::Ordering::SeqCst),
            10,
            "one delete file per attempt"
        );
        assert_eq!(live_delete_files(side), 1);
    }

    /// A local store that, at the first object written through it, runs
    /// `hook` before the write: a statement whose write is held there has read
    /// the catalog and not yet committed. With `on_read`, the first object
    /// read through it runs the hook too: a statement reading a data file has
    /// listed its table's files.
    struct HookStore {
        inner: object_store::local::LocalFileSystem,
        hook: tokio::sync::Mutex<Option<futures::future::BoxFuture<'static, ()>>>,
        on_read: bool,
    }

    impl HookStore {
        async fn before_read(&self) {
            if !self.on_read {
                return;
            }
            let hook = self.hook.lock().await.take();
            if let Some(hook) = hook {
                hook.await;
            }
        }
    }

    impl std::fmt::Debug for HookStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "HookStore")
        }
    }

    impl std::fmt::Display for HookStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "HookStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for HookStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            let hook = self.hook.lock().await.take();
            if let Some(hook) = hook {
                hook.await;
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            let hook = self.hook.lock().await.take();
            if let Some(hook) = hook {
                hook.await;
            }
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.before_read().await;
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> object_store::Result<Vec<bytes::Bytes>> {
            self.before_read().await;
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    /// Two statements rewriting the same delete file: the second reads it,
    /// the first commits its own rewrite, then the second commits. The second
    /// conflicts, and one live delete file holds the first's deletions with
    /// every earlier one.
    pub(crate) async fn concurrent_rewrites_of_one_delete_file(side: &CrateSide) {
        setup(side).await;
        let first = CrateSide {
            writer: Arc::clone(&side.writer),
            provider: Arc::clone(&side.provider),
        };
        let store = Arc::new(HookStore {
            inner: LocalFileSystem::new(),
            hook: tokio::sync::Mutex::new(Some(Box::pin(async move {
                run_crate_sql(&first, "DELETE FROM lake.main.t WHERE id BETWEEN 20 AND 26").await;
            }))),
            on_read: false,
        });
        let ctx = SessionContext::new();
        ctx.register_object_store(&url::Url::parse("file:///").unwrap(), store);
        let catalog =
            DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer))
                .unwrap();
        DuckLakeCatalog::register(&ctx, "lake", catalog);
        let before = side.provider.get_current_snapshot().unwrap();
        let error = ctx
            .sql("DELETE FROM lake.main.t WHERE id BETWEEN 17 AND 19 OR id BETWEEN 27 AND 29")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("conflict"), "{error}");
        let head = side.provider.get_current_snapshot().unwrap();
        assert_eq!(head, before + 1, "only the first statement committed");
        assert_eq!(live_delete_files(side), 1);
        let values = crate_values(&side.provider, &[head]).await;
        let mut kept = vec![1, 2, 3, 17, 18, 19];
        kept.extend(27..30);
        assert_eq!(ids(&values[0]), kept);
    }

    /// Every Parquet object under `data` is a data or delete file the catalog
    /// lists or has scheduled for deletion: a refused attempt left none.
    pub(crate) fn no_orphaned_objects(rows: RawDumpRows, data: &Path) {
        let count = |sql: &str| (rows.0)(sql)[0].parse::<usize>().unwrap();
        let listed = count("SELECT count(*) FROM m.ducklake_data_file")
            + count("SELECT count(*) FROM m.ducklake_delete_file")
            + count("SELECT count(*) FROM m.ducklake_files_scheduled_for_deletion");
        let mut objects = 0;
        let mut pending = vec![data.to_path_buf()];
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.extension().is_some_and(|ext| ext == "parquet") {
                    objects += 1;
                }
            }
        }
        assert_eq!(objects, listed);
    }

    #[cfg(feature = "write-sqlite")]
    mod sqlite {
        use super::*;
        use datafusion_ducklake::{SqliteMetadataProvider, SqliteMetadataWriter};

        async fn run(
            scenario: impl for<'a> Fn(&'a CrateSide) -> futures::future::BoxFuture<'a, ()>,
        ) {
            let temp = tempfile::TempDir::new().unwrap();
            let path = temp.path().join("c.db");
            let url = format!("sqlite:{}?mode=rwc", path.display());
            let data = temp.path().join("data");
            std::fs::create_dir_all(&data).unwrap();
            {
                let writer = SqliteMetadataWriter::new_with_init(&url).await.unwrap();
                writer.set_data_path(data.to_str().unwrap()).unwrap();
                let side = CrateSide {
                    writer: Arc::new(writer),
                    provider: Arc::new(SqliteMetadataProvider::new(&url).await.unwrap()),
                };
                scenario(&side).await;
            }
            no_orphaned_objects(duckdb_attached_rows(Metadata::Sqlite(path)), &data);
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn interleaved_commit_to_another_table() {
            run(|side| Box::pin(super::interleaved_commit_to_another_table(side))).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn concurrent_rewrites_of_one_delete_file() {
            run(|side| Box::pin(super::concurrent_rewrites_of_one_delete_file(side))).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn retries_stop_after_ten_attempts() {
            run(|side| Box::pin(super::retries_stop_after_ten_attempts(side))).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn concurrent_deletes_of_different_files() {
            for delete_files in [false, true] {
                run(move |side| {
                    Box::pin(super::concurrent_deletes_of_different_files(
                        side,
                        delete_files,
                    ))
                })
                .await;
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn races_match_official() {
            for case in super::RACES {
                run(move |side| Box::pin(super::race(side, case))).await;
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn update_after_concurrent_inlined_deletion() {
            run(|side| Box::pin(super::update_after_concurrent_inlined_deletion(side))).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn direct_delete_beside_concurrent_inlined_deletion() {
            for (overlap, positions) in [(false, true), (true, true), (false, false)] {
                run(move |side| {
                    Box::pin(super::direct_delete_beside_concurrent_inlined_deletion(
                        side, overlap, positions,
                    ))
                })
                .await;
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn same_table_changes_conflict() {
            for (statement, change, conflicts) in super::SAME_TABLE_CASES {
                run(move |side| {
                    Box::pin(super::conflicting_change_to_the_same_table(
                        side, statement, change, conflicts,
                    ))
                })
                .await;
            }
        }

        /// A `DELETE` or `UPDATE` of a table another transaction dropped since
        /// the statement read it conflicts, an `UPDATE` reporting its insert
        /// first, as official checks it.
        #[tokio::test(flavor = "multi_thread")]
        async fn dropped_table_conflicts() {
            use datafusion::physical_plan::collect;
            let cases = [
                (ConflictSetup::Plain(0), DELETE_RANGE, "delete from table"),
                (ConflictSetup::Plain(0), UPDATE_RANGE, "insert into table"),
                (
                    ConflictSetup::WithDeleteFile(0),
                    DELETE_RANGE,
                    "delete from table",
                ),
                (
                    ConflictSetup::Inlined,
                    "DELETE FROM lake.main.t WHERE id = 2",
                    "delete from table",
                ),
                (
                    ConflictSetup::Inlined,
                    "UPDATE lake.main.t SET v = 'u' WHERE id = 20",
                    "insert into table",
                ),
            ];
            for (setup_kind, statement, action) in cases {
                let temp = tempfile::TempDir::new().unwrap();
                let url = format!("sqlite:{}?mode=rwc", temp.path().join("c.db").display());
                let data = temp.path().join("data");
                std::fs::create_dir_all(&data).unwrap();
                let writer = Arc::new(SqliteMetadataWriter::new_with_init(&url).await.unwrap());
                writer.set_data_path(data.to_str().unwrap()).unwrap();
                let side = CrateSide {
                    writer: Arc::clone(&writer) as Arc<dyn MetadataWriter>,
                    provider: Arc::new(SqliteMetadataProvider::new(&url).await.unwrap()),
                };
                super::conflict_setup(&side, setup_kind).await;
                let (ctx, plan) = super::plan(&side, statement).await;
                assert!(writer.drop_table("main", "t").unwrap());
                let head = side.provider.get_current_snapshot().unwrap();
                let error = collect(plan, ctx.task_ctx())
                    .await
                    .map(|_| ())
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains(&format!("Transaction conflict - attempting to {action}"))
                        && error.contains("but another transaction has dropped it"),
                    "{statement} from {setup_kind:?}: {error}"
                );
                assert_eq!(side.provider.get_current_snapshot().unwrap(), head);
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn same_table_changes_conflict_without_staging() {
            for (setup_kind, statement, change) in super::DIRECT_CASES {
                run(move |side| {
                    Box::pin(super::conflicting_change_after(
                        side, setup_kind, statement, change, true,
                    ))
                })
                .await;
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn flush_conflicts_with_concurrent_changes() {
            for (file_deletion, change, conflict) in super::FLUSH_CASES {
                run(move |side| {
                    Box::pin(super::flush_after_concurrent_change(
                        side,
                        file_deletion,
                        change,
                        conflict,
                    ))
                })
                .await;
            }
        }
    }

    #[cfg(feature = "write-duckdb")]
    mod duckdb_backend {
        use super::*;
        use datafusion_ducklake::DuckdbMetadataWriter;

        async fn run(
            scenario: impl for<'a> Fn(&'a CrateSide) -> futures::future::BoxFuture<'a, ()>,
        ) {
            let temp = tempfile::TempDir::new().unwrap();
            let path = temp.path().join("c.duckdb");
            let data = temp.path().join("data");
            std::fs::create_dir_all(&data).unwrap();
            {
                let writer =
                    DuckdbMetadataWriter::new_with_init(path.display().to_string()).unwrap();
                writer.set_data_path(data.to_str().unwrap()).unwrap();
                let provider = writer.metadata_provider();
                let side = CrateSide {
                    writer: Arc::new(writer),
                    provider: Arc::new(provider),
                };
                scenario(&side).await;
            }
            no_orphaned_objects(duckdb_attached_rows(Metadata::Duckdb(path)), &data);
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn interleaved_commit_to_another_table() {
            run(|side| Box::pin(super::interleaved_commit_to_another_table(side))).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn concurrent_rewrites_of_one_delete_file() {
            run(|side| Box::pin(super::concurrent_rewrites_of_one_delete_file(side))).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn retries_stop_after_ten_attempts() {
            run(|side| Box::pin(super::retries_stop_after_ten_attempts(side))).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn concurrent_deletes_of_different_files() {
            for delete_files in [false, true] {
                run(move |side| {
                    Box::pin(super::concurrent_deletes_of_different_files(
                        side,
                        delete_files,
                    ))
                })
                .await;
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn races_match_official() {
            for case in super::RACES {
                run(move |side| Box::pin(super::race(side, case))).await;
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn update_after_concurrent_inlined_deletion() {
            run(|side| Box::pin(super::update_after_concurrent_inlined_deletion(side))).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn direct_delete_beside_concurrent_inlined_deletion() {
            for (overlap, positions) in [(false, true), (true, true), (false, false)] {
                run(move |side| {
                    Box::pin(super::direct_delete_beside_concurrent_inlined_deletion(
                        side, overlap, positions,
                    ))
                })
                .await;
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn same_table_changes_conflict() {
            for (statement, change, conflicts) in super::SAME_TABLE_CASES {
                run(move |side| {
                    Box::pin(super::conflicting_change_to_the_same_table(
                        side, statement, change, conflicts,
                    ))
                })
                .await;
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn same_table_changes_conflict_without_staging() {
            for (setup_kind, statement, change) in super::DIRECT_CASES {
                run(move |side| {
                    Box::pin(super::conflicting_change_after(
                        side, setup_kind, statement, change, true,
                    ))
                })
                .await;
            }
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn flush_conflicts_with_concurrent_changes() {
            for (file_deletion, change, conflict) in super::FLUSH_CASES {
                run(move |side| {
                    Box::pin(super::flush_after_concurrent_change(
                        side,
                        file_deletion,
                        change,
                        conflict,
                    ))
                })
                .await;
            }
        }
    }

    #[cfg(feature = "write-mysql")]
    mod mysql_backend {
        use super::*;
        use datafusion_ducklake::{MySqlMetadataProvider, MySqlMetadataWriter};
        use testcontainers::runners::AsyncRunner;
        use testcontainers_modules::mysql::Mysql;

        #[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
        #[tokio::test(flavor = "multi_thread")]
        async fn scenarios() {
            let container = Mysql::default().start().await.unwrap();
            let port = container.get_host_port_ipv4(3306).await.unwrap();
            let admin = format!("mysql://root@127.0.0.1:{port}/test");
            let pool = sqlx::MySqlPool::connect(&admin).await.unwrap();
            let scenarios = super::scenarios();
            for (index, scenario) in scenarios.into_iter().enumerate() {
                let database = format!("redate_{index}");
                sqlx::query(sqlx::AssertSqlSafe(format!("CREATE DATABASE {database}")))
                    .execute(&pool)
                    .await
                    .unwrap();
                let url = format!("mysql://root@127.0.0.1:{port}/{database}");
                let temp = tempfile::TempDir::new().unwrap();
                let data = temp.path().join("data");
                std::fs::create_dir_all(&data).unwrap();
                {
                    let writer = MySqlMetadataWriter::new_with_init(&url).await.unwrap();
                    writer.set_data_path(data.to_str().unwrap()).unwrap();
                    let side = CrateSide {
                        writer: Arc::new(writer),
                        provider: Arc::new(MySqlMetadataProvider::new(&url).await.unwrap()),
                    };
                    scenario(&side).await;
                }
                no_orphaned_objects(
                    duckdb_attached_rows(Metadata::Mysql {
                        host: "127.0.0.1".to_string(),
                        port,
                        database,
                    }),
                    &data,
                );
            }
        }
    }

    #[cfg(feature = "multicatalog-postgres")]
    mod multicatalog_backend {
        use super::*;
        use datafusion_ducklake::{
            MulticatalogManager, MulticatalogProvider, PostgresMetadataWriter,
        };
        use testcontainers::runners::AsyncRunner;
        use testcontainers_modules::postgres::Postgres;

        #[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
        #[tokio::test(flavor = "multi_thread")]
        async fn scenarios() {
            let container = Postgres::default().start().await.unwrap();
            let port = container.get_host_port_ipv4(5432).await.unwrap();
            let admin = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
            let admin_pool = sqlx::PgPool::connect(&admin).await.unwrap();
            let scenarios = super::scenarios();
            for (index, scenario) in scenarios.into_iter().enumerate() {
                let database = format!("redate_{index}");
                sqlx::query(sqlx::AssertSqlSafe(format!("CREATE DATABASE {database}")))
                    .execute(&admin_pool)
                    .await
                    .unwrap();
                let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/{database}");
                let temp = tempfile::TempDir::new().unwrap();
                let data = temp.path().join("data");
                std::fs::create_dir_all(&data).unwrap();
                {
                    let pool = sqlx::PgPool::connect(&url).await.unwrap();
                    datafusion_ducklake::initialize_multicatalog_schema(&pool)
                        .await
                        .unwrap();
                    let manager = MulticatalogManager::new(pool.clone());
                    // Another catalog's snapshots take ids from the same
                    // sequence as this one's.
                    manager.create_catalog("other").await.unwrap();
                    let catalog = manager.create_catalog("lake").await.unwrap();
                    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog)
                        .await
                        .unwrap();
                    writer.set_data_path(data.to_str().unwrap()).unwrap();
                    let side = CrateSide {
                        writer: Arc::new(writer),
                        provider: Arc::new(
                            MulticatalogProvider::with_pool(pool, "lake").await.unwrap(),
                        ),
                    };
                    scenario(&side).await;
                }
                no_orphaned_objects(
                    duckdb_attached_rows(Metadata::Postgres(format!(
                        "host=127.0.0.1 port={port} user=postgres password=postgres \
                         dbname={database}"
                    ))),
                    &data,
                );
            }
        }

        /// Two catalogs of one store, `lake` with [`ConflictSetup::Plain`]
        /// under the limit 0 and `other`, each with a writer and a provider.
        async fn two_catalogs(
            pool: &sqlx::PgPool,
            data: &std::path::Path,
        ) -> (CrateSide, CrateSide) {
            datafusion_ducklake::initialize_multicatalog_schema(pool)
                .await
                .unwrap();
            let manager = MulticatalogManager::new(pool.clone());
            let other_catalog = manager.create_catalog("other").await.unwrap();
            let catalog = manager.create_catalog("lake").await.unwrap();
            let side_for = async |catalog, name| {
                let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog)
                    .await
                    .unwrap();
                writer.set_data_path(data.to_str().unwrap()).unwrap();
                CrateSide {
                    writer: Arc::new(writer),
                    provider: Arc::new(
                        MulticatalogProvider::with_pool(pool.clone(), name)
                            .await
                            .unwrap(),
                    ),
                }
            };
            let side = side_for(catalog, "lake").await;
            let other = side_for(other_catalog, "other").await;
            super::conflict_setup(&side, ConflictSetup::Plain(0)).await;
            (side, other)
        }

        /// Write `files` Parquet files to `main.u` of `other`, each taking a
        /// data file id from the sequence the store's catalogs share.
        async fn write_files(other: &CrateSide, files: i32) {
            for id in 0..files {
                DuckLakeTableWriter::new(
                    Arc::clone(&other.writer),
                    Arc::new(LocalFileSystem::new()),
                )
                .unwrap()
                .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(0))
                .append_table("main", "u", &[id_value([id], |_| "u".to_string())])
                .await
                .unwrap();
            }
        }

        /// The `next_file_id` the store records for `snapshot`.
        async fn watermark(pool: &sqlx::PgPool, snapshot: i64) -> Option<i64> {
            sqlx::query_scalar("SELECT next_file_id FROM ducklake_snapshot WHERE snapshot_id = $1")
                .bind(snapshot)
                .fetch_one(pool)
                .await
                .unwrap()
        }

        /// A `DELETE` planned before a merge of its table and run after it
        /// conflicts, where another catalog of the store writes data files
        /// between the statement's base snapshot and the merge, and again
        /// after it. The base snapshot's watermark is the position of the
        /// data file id sequence the catalogs share, read when the snapshot
        /// committed: it is above every file `lake` held then and at or below
        /// the merged file, whatever ids `other` took on either side.
        #[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
        #[tokio::test(flavor = "multi_thread")]
        async fn a_delete_planned_before_a_merge_conflicts_beside_another_catalogs_files() {
            let container = Postgres::default().start().await.unwrap();
            let port = container.get_host_port_ipv4(5432).await.unwrap();
            let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
            let temp = tempfile::TempDir::new().unwrap();
            let data = temp.path().join("data");
            std::fs::create_dir_all(&data).unwrap();
            let pool = sqlx::PgPool::connect(&url).await.unwrap();
            let (side, other) = two_catalogs(&pool, &data).await;
            let base = side.provider.get_current_snapshot().unwrap();
            let held: i64 = sqlx::query_scalar("SELECT MAX(data_file_id) FROM ducklake_data_file")
                .fetch_one(&pool)
                .await
                .unwrap();
            assert_eq!(watermark(&pool, base).await, Some(held + 1));

            let (ctx, plan) = super::plan(&side, DELETE_RANGE).await;
            write_files(&other, 3).await;
            super::apply_change(&side, SameTableChange::Merge).await;
            write_files(&other, 2).await;
            // The other catalog's commits leave the base snapshot's watermark.
            assert_eq!(watermark(&pool, base).await, Some(held + 1));
            let merged: Vec<i64> = sqlx::query_scalar(
                "SELECT f.data_file_id FROM ducklake_data_file f
                 JOIN ducklake_table t ON t.table_id = f.table_id
                 WHERE t.table_name = 't' AND f.end_snapshot IS NULL",
            )
            .fetch_all(&pool)
            .await
            .unwrap();
            assert_eq!(merged.len(), 1, "{merged:?}");
            assert!(
                merged[0] > held + 3,
                "{merged:?} after the other catalog's files"
            );
            let head = side.provider.get_current_snapshot().unwrap();
            let before = crate_values(&side.provider, &[head]).await;

            let error = collect(plan, ctx.task_ctx()).await.unwrap_err().to_string();

            assert!(
                error.contains("Transaction conflict - attempting to delete from file")
                    && error.contains("but another transaction has compacted it"),
                "{error}"
            );
            assert_eq!(side.provider.get_current_snapshot().unwrap(), head);
            assert_eq!(crate_values(&side.provider, &[head]).await, before);
        }

        /// A `DELETE` planned after a merge commits, though another catalog
        /// of the store wrote data files on both sides of the merge and after
        /// the statement's base snapshot: that snapshot's watermark is above
        /// the merged file. So does a later `DELETE` whose table nothing
        /// changed since it was planned: the other catalog's files are at or
        /// above its watermark, and are not files of its table.
        #[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
        #[tokio::test(flavor = "multi_thread")]
        async fn another_catalogs_files_are_not_a_conflict() {
            let container = Postgres::default().start().await.unwrap();
            let port = container.get_host_port_ipv4(5432).await.unwrap();
            let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
            let temp = tempfile::TempDir::new().unwrap();
            let data = temp.path().join("data");
            std::fs::create_dir_all(&data).unwrap();
            let pool = sqlx::PgPool::connect(&url).await.unwrap();
            let (side, other) = two_catalogs(&pool, &data).await;

            write_files(&other, 1).await;
            super::apply_change(&side, SameTableChange::Merge).await;
            write_files(&other, 1).await;
            let (ctx, plan) = super::plan(&side, "DELETE FROM lake.main.t WHERE id = 30").await;
            write_files(&other, 1).await;
            collect(plan, ctx.task_ctx()).await.unwrap();
            let head = side.provider.get_current_snapshot().unwrap();
            assert!(!ids(&crate_values(&side.provider, &[head]).await[0]).contains(&30));

            let (ctx, plan) = super::plan(&side, DELETE_RANGE).await;
            write_files(&other, 3).await;
            collect(plan, ctx.task_ctx()).await.unwrap();
            let head = side.provider.get_current_snapshot().unwrap();
            assert!(!ids(&crate_values(&side.provider, &[head]).await[0]).contains(&20));
        }

        /// Another catalog of the store commits while a `DELETE` rewriting a
        /// delete file runs: the `DELETE` dates its deletions to the id its
        /// snapshot takes, so time travel and the change feed of that
        /// snapshot hold them.
        #[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
        #[tokio::test(flavor = "multi_thread")]
        async fn rewritten_deletions_take_the_snapshot_id_another_catalog_left() {
            let container = Postgres::default().start().await.unwrap();
            let port = container.get_host_port_ipv4(5432).await.unwrap();
            let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
            let temp = tempfile::TempDir::new().unwrap();
            let data = temp.path().join("data");
            std::fs::create_dir_all(&data).unwrap();
            let pool = sqlx::PgPool::connect(&url).await.unwrap();
            datafusion_ducklake::initialize_multicatalog_schema(&pool)
                .await
                .unwrap();
            let manager = MulticatalogManager::new(pool.clone());
            let other_catalog = manager.create_catalog("other").await.unwrap();
            let catalog = manager.create_catalog("lake").await.unwrap();
            let side_for = async |catalog, name| {
                let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog)
                    .await
                    .unwrap();
                writer.set_data_path(data.to_str().unwrap()).unwrap();
                CrateSide {
                    writer: Arc::new(writer),
                    provider: Arc::new(
                        MulticatalogProvider::with_pool(pool.clone(), name)
                            .await
                            .unwrap(),
                    ),
                }
            };
            let side = side_for(catalog, "lake").await;
            let other = side_for(other_catalog, "other").await;
            super::conflict_setup(&side, ConflictSetup::WithDeleteFile(LIMIT)).await;
            let (ctx, plan) = super::plan(&side, DELETE_RANGE).await;
            DuckLakeTableWriter::new(Arc::clone(&other.writer), Arc::new(LocalFileSystem::new()))
                .unwrap()
                .append_table("main", "u", &[id_value([1], |_| "u".to_string())])
                .await
                .unwrap();
            collect(plan, ctx.task_ctx()).await.unwrap();
            let head = side.provider.get_current_snapshot().unwrap();
            let expected: Vec<String> = (20..=26).map(|id| format!("{head}:{id}")).collect();
            assert_eq!(
                super::feed(&side, "ducklake_table_deletions", head, head).await,
                expected
            );
            let previous = side
                .provider
                .list_snapshots()
                .unwrap()
                .iter()
                .map(|snapshot| snapshot.snapshot_id)
                .filter(|id| *id < head)
                .max()
                .unwrap();
            let values = crate_values(&side.provider, &[previous, head]).await;
            assert!(ids(&values[0]).contains(&20));
            assert!(!ids(&values[1]).contains(&20));
        }

        /// A `DELETE` rewriting a delete file after another catalog of the
        /// store took snapshot ids dates its deletions to the id its snapshot
        /// takes on the first attempt: it writes one delete file and commits
        /// without a retry.
        #[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
        #[tokio::test(flavor = "multi_thread")]
        async fn rewritten_deletions_take_the_next_snapshot_id_first() {
            let container = Postgres::default().start().await.unwrap();
            let port = container.get_host_port_ipv4(5432).await.unwrap();
            let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
            let temp = tempfile::TempDir::new().unwrap();
            let data = temp.path().join("data");
            std::fs::create_dir_all(&data).unwrap();
            let pool = sqlx::PgPool::connect(&url).await.unwrap();
            datafusion_ducklake::initialize_multicatalog_schema(&pool)
                .await
                .unwrap();
            let manager = MulticatalogManager::new(pool.clone());
            let other_catalog = manager.create_catalog("other").await.unwrap();
            let catalog = manager.create_catalog("lake").await.unwrap();
            let side_for = async |catalog, name| {
                let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog)
                    .await
                    .unwrap();
                writer.set_data_path(data.to_str().unwrap()).unwrap();
                CrateSide {
                    writer: Arc::new(writer),
                    provider: Arc::new(
                        MulticatalogProvider::with_pool(pool.clone(), name)
                            .await
                            .unwrap(),
                    ),
                }
            };
            let side = side_for(catalog, "lake").await;
            let other = side_for(other_catalog, "other").await;
            super::conflict_setup(&side, ConflictSetup::WithDeleteFile(LIMIT)).await;
            for id in 0..3 {
                DuckLakeTableWriter::new(
                    Arc::clone(&other.writer),
                    Arc::new(LocalFileSystem::new()),
                )
                .unwrap()
                .append_table("main", "u", &[id_value([id], |_| "u".to_string())])
                .await
                .unwrap();
            }
            let store = Arc::new(super::EveryPutStore {
                inner: LocalFileSystem::new(),
                armed: std::sync::atomic::AtomicBool::new(true),
                puts: std::sync::atomic::AtomicUsize::new(0),
                hook: Box::new(|| Box::pin(async {})),
            });
            let ctx = SessionContext::new();
            ctx.register_object_store(
                &url::Url::parse("file:///").unwrap(),
                Arc::clone(&store) as _,
            );
            let lake =
                DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer))
                    .unwrap();
            DuckLakeCatalog::register(&ctx, "lake", lake);
            ctx.sql(DELETE_RANGE)
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            assert_eq!(
                store.puts.load(std::sync::atomic::Ordering::SeqCst),
                1,
                "one delete file, written once"
            );
            let head = side.provider.get_current_snapshot().unwrap();
            let expected: Vec<String> = (20..=26).map(|id| format!("{head}:{id}")).collect();
            assert_eq!(
                super::feed(&side, "ducklake_table_deletions", head, head).await,
                expected
            );
        }

        /// While each delete file of a `DELETE` uploads, another catalog of
        /// the store and another table of the statement's own catalog both
        /// commit, as on a busy store. The first attempt loses its date. With
        /// `with_reserved_retry_snapshots`, the retry locks the catalog and
        /// draws its id before it uploads, so the same catalog's commit during
        /// the re-upload waits for the lock, and the second attempt commits.
        /// Without it, every attempt loses its id until the retries run out
        /// (#471).
        #[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
        #[tokio::test(flavor = "multi_thread")]
        async fn a_retried_rewrite_reserves_its_snapshot_id() {
            retry_under_a_commit_per_upload(true).await;
        }

        /// By default the retry takes no lock, as official DuckLake's does: a
        /// commit made during every upload takes every attempt's id, and the
        /// retries run out with official's error.
        #[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
        #[tokio::test(flavor = "multi_thread")]
        async fn a_retried_rewrite_takes_no_lock_by_default() {
            retry_under_a_commit_per_upload(false).await;
        }

        async fn retry_under_a_commit_per_upload(reserve: bool) {
            let container = Postgres::default().start().await.unwrap();
            let port = container.get_host_port_ipv4(5432).await.unwrap();
            let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
            let temp = tempfile::TempDir::new().unwrap();
            let data = temp.path().join("data");
            std::fs::create_dir_all(&data).unwrap();
            let pool = sqlx::PgPool::connect(&url).await.unwrap();
            datafusion_ducklake::initialize_multicatalog_schema(&pool)
                .await
                .unwrap();
            let manager = MulticatalogManager::new(pool.clone());
            let other_catalog = manager.create_catalog("other").await.unwrap();
            let catalog = manager.create_catalog("lake").await.unwrap();
            let side_for = async |catalog, name| {
                let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog)
                    .await
                    .unwrap()
                    .with_reserved_retry_snapshots(reserve);
                writer.set_data_path(data.to_str().unwrap()).unwrap();
                CrateSide {
                    writer: Arc::new(writer),
                    provider: Arc::new(
                        MulticatalogProvider::with_pool(pool.clone(), name)
                            .await
                            .unwrap(),
                    ),
                }
            };
            let side = side_for(catalog, "lake").await;
            let other = side_for(other_catalog, "other").await;
            super::conflict_setup(&side, ConflictSetup::WithDeleteFile(LIMIT)).await;
            let append = |writer: Arc<dyn datafusion_ducklake::MetadataWriter>| async move {
                DuckLakeTableWriter::new(writer, Arc::new(LocalFileSystem::new()))
                    .unwrap()
                    .append_table("main", "u", &[id_value([1], |_| "u".to_string())])
                    .await
                    .unwrap();
            };
            // `main.u` exists in both catalogs before the statement runs.
            append(Arc::clone(&other.writer)).await;
            append(Arc::clone(&side.writer)).await;

            // Per upload: whether the same catalog's commit waited for the
            // catalog lock (rather than landing during the upload), and the
            // task that makes it.
            let same_catalog = Arc::new(std::sync::Mutex::new(Vec::new()));
            let store = Arc::new(super::EveryPutStore {
                inner: LocalFileSystem::new(),
                armed: std::sync::atomic::AtomicBool::new(true),
                puts: std::sync::atomic::AtomicUsize::new(0),
                hook: Box::new({
                    let other = Arc::clone(&other.writer);
                    let lake = Arc::clone(&side.writer);
                    let pool = pool.clone();
                    let same_catalog = Arc::clone(&same_catalog);
                    move || {
                        let other = Arc::clone(&other);
                        let lake = Arc::clone(&lake);
                        let pool = pool.clone();
                        let same_catalog = Arc::clone(&same_catalog);
                        Box::pin(async move {
                            append(other).await;
                            let commit = tokio::spawn(append(lake));
                            // Go on once the commit has landed, or waits for a
                            // lock.
                            let deadline =
                                std::time::Instant::now() + std::time::Duration::from_secs(30);
                            let waited = loop {
                                if commit.is_finished() {
                                    break false;
                                }
                                let waiting: i64 = sqlx::query_scalar(
                                    "SELECT COUNT(*) FROM pg_stat_activity
                                     WHERE wait_event_type = 'Lock'",
                                )
                                .fetch_one(&pool)
                                .await
                                .unwrap();
                                if waiting > 0 {
                                    break true;
                                }
                                assert!(
                                    std::time::Instant::now() < deadline,
                                    "the same catalog's commit neither landed nor waited"
                                );
                                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                            };
                            same_catalog.lock().unwrap().push((waited, commit));
                        })
                    }
                }),
            });
            let ctx = SessionContext::new();
            ctx.register_object_store(
                &url::Url::parse("file:///").unwrap(),
                Arc::clone(&store) as _,
            );
            let lake =
                DuckLakeCatalog::with_writer(Arc::clone(&side.provider), Arc::clone(&side.writer))
                    .unwrap();
            DuckLakeCatalog::register(&ctx, "lake", lake);
            let deleted = ctx.sql(DELETE_RANGE).await.unwrap().collect().await;
            store
                .armed
                .store(false, std::sync::atomic::Ordering::SeqCst);
            if !reserve {
                let error = deleted.unwrap_err().to_string();
                assert!(
                    error.contains("Exceeded the maximum retry count of 10"),
                    "{error}"
                );
                assert_eq!(store.puts.load(std::sync::atomic::Ordering::SeqCst), 10);
                let commits = std::mem::take(&mut *same_catalog.lock().unwrap());
                for (did_wait, commit) in commits {
                    assert!(!did_wait, "no attempt holds the catalog lock");
                    commit.await.unwrap();
                }
                return;
            }
            deleted.unwrap();
            assert_eq!(
                store.puts.load(std::sync::atomic::Ordering::SeqCst),
                2,
                "the first attempt's delete file and the reserved retry's"
            );
            let commits = std::mem::take(&mut *same_catalog.lock().unwrap());
            let mut waited = Vec::new();
            for (did_wait, commit) in commits {
                waited.push(did_wait);
                commit.await.unwrap();
            }
            assert_eq!(
                waited,
                [false, true],
                "the first upload holds no lock; the reserved retry's holds the catalog lock"
            );
            // The same catalog's commit that waited is the head, and the
            // `DELETE` the snapshot before it.
            let snapshots = side
                .provider
                .list_snapshots()
                .unwrap()
                .iter()
                .map(|snapshot| snapshot.snapshot_id)
                .collect::<Vec<_>>();
            let before = |snapshot: i64| {
                snapshots
                    .iter()
                    .copied()
                    .filter(|id| *id < snapshot)
                    .max()
                    .unwrap()
            };
            let deleted = before(side.provider.get_current_snapshot().unwrap());
            let expected: Vec<String> = (20..=26).map(|id| format!("{deleted}:{id}")).collect();
            assert_eq!(
                super::feed(&side, "ducklake_table_deletions", deleted, deleted).await,
                expected
            );
            let previous = before(deleted);
            let values = crate_values(&side.provider, &[previous, deleted]).await;
            assert!(ids(&values[0]).contains(&20));
            assert!(!ids(&values[1]).contains(&20));
        }
    }
}

#[cfg(feature = "write-duckdb")]
mod duckdb_backend {
    use super::*;
    use datafusion_ducklake::DuckdbMetadataWriter;

    async fn run(scenario: Scenario) {
        run_in(scenario).await;
    }

    /// Run `scenario`, returning its scratch directory: the crate's catalog is
    /// `crate.duckdb` over `crate_data`.
    async fn run_in(scenario: Scenario) -> (Option<tempfile::TempDir>, PathBuf) {
        let (temp, dir) = scratch_dir();
        let crate_path = dir.join("crate.duckdb");
        let data = dir.join("crate_data");
        std::fs::create_dir_all(&data).unwrap();
        let path = crate_path.clone();
        let checked = run_scenario(
            &scenario,
            &Metadata::Duckdb(dir.join("official.ducklake")),
            &dir,
            || async move {
                let writer =
                    DuckdbMetadataWriter::new_with_init(path.display().to_string()).unwrap();
                writer.set_data_path(data.to_str().unwrap()).unwrap();
                let provider = writer.metadata_provider();
                CrateSide {
                    writer: Arc::new(writer),
                    provider: Arc::new(provider),
                }
            },
            || duckdb_attached_rows(Metadata::Duckdb(crate_path.clone())),
        )
        .await;
        checked.duckdb_reads(
            &Metadata::Duckdb(crate_path.clone()),
            &dir.join("crate_data"),
            scenario.name,
        );
        (temp, dir)
    }

    /// See `sqlite::duckdb_finds_inlined_update_values`.
    #[tokio::test(flavor = "multi_thread")]
    async fn duckdb_finds_inlined_update_values() {
        let (_temp, dir) = run_in(scenario_large()).await;
        let rows = duckdb_query(
            &Metadata::Duckdb(dir.join("crate.duckdb")),
            &dir.join("crate_data"),
            "SELECT count(*) FROM lake.main.t WHERE v = 'again'",
        );
        assert_eq!(rows, vec!["3".to_string()]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn basic() {
        run(scenario_basic()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn large() {
        run(scenario_large()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn partitioned() {
        run(scenario_partitioned()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn schema_evolution() {
        run(scenario_schema_evolution()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn file_lifecycle() {
        run(scenario_file_lifecycle(LIMIT)).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn file_lifecycle_zero_limit() {
        run(scenario_file_lifecycle(0)).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn row_apis() {
        run(scenario_row_apis()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn clustered_keys() {
        run(scenario_clustered_keys()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn update_rowids() {
        run(scenario_update_rowids()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn update_rowids_partitioned() {
        run(scenario_update_rowids_partitioned()).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn update_rowids_schema_evolution() {
        run(scenario_update_rowids_schema_evolution()).await;
    }
}

#[cfg(feature = "write-mysql")]
mod mysql_backend {
    use super::*;
    use datafusion_ducklake::{MySqlMetadataProvider, MySqlMetadataWriter};
    use testcontainers::runners::AsyncRunner;
    use testcontainers_modules::mysql::Mysql;

    #[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
    #[tokio::test(flavor = "multi_thread")]
    async fn scenarios_match_official() {
        let container = Mysql::default().start().await.unwrap();
        let port = container.get_host_port_ipv4(3306).await.unwrap();
        let admin = format!("mysql://root@127.0.0.1:{port}/test");
        let pool = sqlx::MySqlPool::connect(&admin).await.unwrap();
        for (index, scenario) in scenarios().into_iter().enumerate() {
            let (_temp, dir) = scratch_dir();
            let crate_db = format!("crate_{index}");
            sqlx::query(sqlx::AssertSqlSafe(format!("CREATE DATABASE {crate_db}")))
                .execute(&pool)
                .await
                .unwrap();
            let data = dir.join("crate_data");
            std::fs::create_dir_all(&data).unwrap();
            let url = format!("mysql://root@127.0.0.1:{port}/{crate_db}");
            let crate_metadata = Metadata::Mysql {
                host: "127.0.0.1".to_string(),
                port,
                database: crate_db.clone(),
            };
            // DuckDB's MySQL connector cannot commit DuckLake's metadata updates
            // ("only simple deletes ... are supported"), so the oracle runs on
            // SQLite metadata.
            run_scenario(
                &scenario,
                &Metadata::Sqlite(dir.join("official.db")),
                &dir,
                || async move {
                    let writer = MySqlMetadataWriter::new_with_init(&url).await.unwrap();
                    writer.set_data_path(data.to_str().unwrap()).unwrap();
                    CrateSide {
                        writer: Arc::new(writer),
                        provider: Arc::new(MySqlMetadataProvider::new(&url).await.unwrap()),
                    }
                },
                || duckdb_attached_rows(crate_metadata),
            )
            .await;
        }
    }
}

#[cfg(feature = "multicatalog-postgres")]
mod multicatalog_backend {
    use super::*;
    use datafusion_ducklake::{MulticatalogManager, MulticatalogProvider, PostgresMetadataWriter};
    use testcontainers::runners::AsyncRunner;
    use testcontainers_modules::postgres::Postgres;

    /// The multi-catalog layout has no official reader, so official runs on
    /// SQLite metadata and the crate's catalog is compared through DuckDB's
    /// PostgreSQL scanner.
    #[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
    #[tokio::test(flavor = "multi_thread")]
    async fn scenarios_match_official() {
        let container = Postgres::default().start().await.unwrap();
        let port = container.get_host_port_ipv4(5432).await.unwrap();
        for (index, scenario) in scenarios().into_iter().enumerate() {
            let admin = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
            let admin_pool = sqlx::PgPool::connect(&admin).await.unwrap();
            let database = format!("lake_{index}");
            sqlx::query(sqlx::AssertSqlSafe(format!("CREATE DATABASE {database}")))
                .execute(&admin_pool)
                .await
                .unwrap();
            let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/{database}");
            let dsn = format!(
                "host=127.0.0.1 port={port} user=postgres password=postgres dbname={database}"
            );
            let (_temp, dir) = scratch_dir();
            let data = dir.join("crate_data");
            std::fs::create_dir_all(&data).unwrap();
            run_scenario(
                &scenario,
                &Metadata::Sqlite(dir.join("official.db")),
                &dir,
                || async move {
                    let pool = sqlx::PgPool::connect(&url).await.unwrap();
                    datafusion_ducklake::initialize_multicatalog_schema(&pool)
                        .await
                        .unwrap();
                    let catalog = MulticatalogManager::new(pool.clone())
                        .create_catalog("lake")
                        .await
                        .unwrap();
                    let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog)
                        .await
                        .unwrap();
                    writer.set_data_path(data.to_str().unwrap()).unwrap();
                    CrateSide {
                        writer: Arc::new(writer),
                        provider: Arc::new(
                            MulticatalogProvider::with_pool(pool, "lake").await.unwrap(),
                        ),
                    }
                },
                || duckdb_attached_rows(Metadata::Postgres(dsn)),
            )
            .await;
        }
    }
}
