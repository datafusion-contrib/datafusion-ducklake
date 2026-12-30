//! Only a top-level column can be `NOT NULL`, as in official DuckLake.
//!
//! Official records every nested field (struct field, list element, map key
//! and value) with `nulls_allowed = true` and reads a nested field as nullable
//! whatever its row records. A write here records them the same way, and a read
//! ignores a nested field's `nulls_allowed`, so a catalog that recorded one as
//! `false` reads its rows, accepts NULLs inside its nested values, and reads
//! them back, inlined or in Parquet.
//!
//! The refusals a `NOT NULL` top-level column raises are typed: a NULL written
//! into one, and an append adding one.
//!
//! Each scenario runs on SQLite and DuckDB, and with Docker on single-catalog
//! and multi-catalog PostgreSQL and on MySQL.

#![cfg(all(feature = "write-sqlite", feature = "write-duckdb"))]

use std::sync::Arc;

use arrow::array::{
    ArrayRef, Int64Array, ListArray, MapArray, RecordBatch, StringArray, StructArray,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use arrow::util::display::{ArrayFormatter, FormatOptions};
use datafusion::catalog::TableProvider;
use datafusion::prelude::SessionContext;
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeError, DuckLakeTable, DuckLakeTableWriter, DuckLakeWriteOptions,
    MetadataProvider, MetadataWriter, WriteMode, WriteResult,
};
use object_store::local::LocalFileSystem;
use tempfile::TempDir;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Sqlite,
    Duckdb,
    #[cfg(feature = "write-postgres")]
    PostgresSingle,
    #[cfg(feature = "write-postgres")]
    PostgresMulticatalog,
    #[cfg(feature = "write-mysql")]
    Mysql,
}

/// A catalog database and data directory. The writer and provider are opened
/// per step and dropped before the catalog is edited by hand, since a process
/// opens a DuckDB file once at a time.
struct Store {
    kind: Kind,
    dir: TempDir,
    /// Server port for a PostgreSQL or MySQL catalog.
    port: u16,
    /// The database this store's catalog lives in, on a server.
    database: String,
    /// Name of the multi-catalog store's catalog.
    catalog_name: String,
}

struct Lake {
    writer: Arc<dyn MetadataWriter>,
    provider: Arc<dyn MetadataProvider>,
}

impl Store {
    async fn new(kind: Kind, port: u16, database: &str) -> Self {
        let store = Self {
            kind,
            dir: TempDir::new().unwrap(),
            port,
            database: database.to_string(),
            catalog_name: "lake".to_string(),
        };
        std::fs::create_dir_all(store.data_path()).unwrap();
        store.create().await;
        store
    }

    fn data_path(&self) -> String {
        self.dir.path().join("data").display().to_string()
    }

    fn file(&self) -> String {
        self.dir.path().join("catalog.db").display().to_string()
    }

    fn url(&self) -> String {
        match self.kind {
            Kind::Sqlite => format!("sqlite:{}?mode=rwc", self.file()),
            Kind::Duckdb => self.file(),
            #[cfg(feature = "write-postgres")]
            Kind::PostgresSingle | Kind::PostgresMulticatalog => format!(
                "postgresql://postgres:postgres@127.0.0.1:{}/{}",
                self.port, self.database
            ),
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => format!("mysql://root@127.0.0.1:{}/{}", self.port, self.database),
        }
    }

    /// Whether the backend's writer inlines small writes (every one but
    /// single-catalog PostgreSQL).
    fn inlines(&self) -> bool {
        #[cfg(feature = "write-postgres")]
        if self.kind == Kind::PostgresSingle {
            return false;
        }
        true
    }

    /// Create the database and an empty catalog in it.
    async fn create(&self) {
        match self.kind {
            Kind::Sqlite => {
                datafusion_ducklake::SqliteMetadataWriter::new_with_init(&self.url())
                    .await
                    .unwrap();
            },
            Kind::Duckdb => {
                datafusion_ducklake::DuckdbMetadataWriter::new_with_init(self.url()).unwrap();
            },
            #[cfg(feature = "write-postgres")]
            Kind::PostgresSingle | Kind::PostgresMulticatalog => {
                let admin = sqlx::PgPool::connect(&format!(
                    "postgresql://postgres:postgres@127.0.0.1:{}/postgres",
                    self.port
                ))
                .await
                .unwrap();
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "CREATE DATABASE {}",
                    self.database
                )))
                .execute(&admin)
                .await
                .unwrap();
                admin.close().await;
                if self.kind == Kind::PostgresSingle {
                    datafusion_ducklake::PostgresSingleCatalogMetadataWriter::new_with_init(
                        &self.url(),
                    )
                    .await
                    .unwrap();
                } else {
                    let pool = sqlx::PgPool::connect(&self.url()).await.unwrap();
                    datafusion_ducklake::initialize_multicatalog_schema(&pool)
                        .await
                        .unwrap();
                    datafusion_ducklake::MulticatalogManager::new(pool.clone())
                        .create_catalog(&self.catalog_name)
                        .await
                        .unwrap();
                    pool.close().await;
                }
            },
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => {
                let admin =
                    sqlx::MySqlPool::connect(&format!("mysql://root@127.0.0.1:{}/test", self.port))
                        .await
                        .unwrap();
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "CREATE DATABASE {}",
                    self.database
                )))
                .execute(&admin)
                .await
                .unwrap();
                admin.close().await;
                datafusion_ducklake::MySqlMetadataWriter::new_with_init(&self.url())
                    .await
                    .unwrap();
            },
        }
    }

    async fn open(&self) -> Lake {
        let url = self.url();
        let (writer, provider): (Arc<dyn MetadataWriter>, Arc<dyn MetadataProvider>) =
            match self.kind {
                Kind::Sqlite => (
                    Arc::new(
                        datafusion_ducklake::SqliteMetadataWriter::new(&url)
                            .await
                            .unwrap(),
                    ),
                    Arc::new(
                        datafusion_ducklake::SqliteMetadataProvider::new(&url)
                            .await
                            .unwrap(),
                    ),
                ),
                Kind::Duckdb => {
                    let writer = datafusion_ducklake::DuckdbMetadataWriter::new(url).unwrap();
                    let provider = writer.metadata_provider();
                    (Arc::new(writer), Arc::new(provider))
                },
                #[cfg(feature = "write-postgres")]
                Kind::PostgresSingle => (
                    Arc::new(
                        datafusion_ducklake::PostgresSingleCatalogMetadataWriter::new(&url)
                            .await
                            .unwrap(),
                    ),
                    Arc::new(
                        datafusion_ducklake::PostgresMetadataProvider::new(&url)
                            .await
                            .unwrap(),
                    ),
                ),
                #[cfg(feature = "write-postgres")]
                Kind::PostgresMulticatalog => {
                    let pool = sqlx::PgPool::connect(&url).await.unwrap();
                    let catalog_id = datafusion_ducklake::MulticatalogManager::new(pool.clone())
                        .list_catalogs()
                        .await
                        .unwrap()
                        .into_iter()
                        .find(|(_, name)| *name == self.catalog_name)
                        .unwrap()
                        .0;
                    (
                        Arc::new(
                            datafusion_ducklake::PostgresMetadataWriter::with_pool(
                                pool.clone(),
                                catalog_id,
                            )
                            .await
                            .unwrap(),
                        ),
                        Arc::new(
                            datafusion_ducklake::MulticatalogProvider::with_pool(
                                pool,
                                &self.catalog_name,
                            )
                            .await
                            .unwrap(),
                        ),
                    )
                },
                #[cfg(feature = "write-mysql")]
                Kind::Mysql => (
                    Arc::new(
                        datafusion_ducklake::MySqlMetadataWriter::new(&url)
                            .await
                            .unwrap(),
                    ),
                    Arc::new(
                        datafusion_ducklake::MySqlMetadataProvider::new(&url)
                            .await
                            .unwrap(),
                    ),
                ),
            };
        writer.set_data_path(&self.data_path()).unwrap();
        Lake {
            writer,
            provider,
        }
    }

    /// Run one statement on the catalog database itself.
    async fn execute(&self, sql: &str) {
        match self.kind {
            Kind::Sqlite => {
                let pool = sqlx::SqlitePool::connect(&self.url()).await.unwrap();
                sqlx::query(sqlx::AssertSqlSafe(sql.to_string()))
                    .execute(&pool)
                    .await
                    .unwrap();
                pool.close().await;
            },
            Kind::Duckdb => {
                duckdb::Connection::open(self.file())
                    .unwrap()
                    .execute_batch(sql)
                    .unwrap();
            },
            #[cfg(feature = "write-postgres")]
            Kind::PostgresSingle | Kind::PostgresMulticatalog => {
                let pool = sqlx::PgPool::connect(&self.url()).await.unwrap();
                sqlx::query(sqlx::AssertSqlSafe(sql.to_string()))
                    .execute(&pool)
                    .await
                    .unwrap();
                pool.close().await;
            },
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => {
                let pool = sqlx::MySqlPool::connect(&self.url()).await.unwrap();
                sqlx::query(sqlx::AssertSqlSafe(sql.to_string()))
                    .execute(&pool)
                    .await
                    .unwrap();
                pool.close().await;
            },
        }
    }

    /// `(column_name, nulls_allowed)` of the live catalog rows of every
    /// column, nested fields included, in `column_id` order.
    async fn nulls_allowed(&self) -> Vec<(String, bool)> {
        let sql = "SELECT column_name, nulls_allowed FROM ducklake_column
                   WHERE end_snapshot IS NULL ORDER BY column_id";
        match self.kind {
            Kind::Sqlite => {
                let pool = sqlx::SqlitePool::connect(&self.url()).await.unwrap();
                let rows = sqlx::query_as(sql).fetch_all(&pool).await.unwrap();
                pool.close().await;
                rows
            },
            Kind::Duckdb => {
                let conn = duckdb::Connection::open(self.file()).unwrap();
                let mut statement = conn.prepare(sql).unwrap();
                statement
                    .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
                    .unwrap()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap()
            },
            #[cfg(feature = "write-postgres")]
            Kind::PostgresSingle | Kind::PostgresMulticatalog => {
                let pool = sqlx::PgPool::connect(&self.url()).await.unwrap();
                let rows = sqlx::query_as(sql).fetch_all(&pool).await.unwrap();
                pool.close().await;
                rows
            },
            #[cfg(feature = "write-mysql")]
            Kind::Mysql => {
                let pool = sqlx::MySqlPool::connect(&self.url()).await.unwrap();
                let rows = sqlx::query_as(sql).fetch_all(&pool).await.unwrap();
                pool.close().await;
                rows
            },
        }
    }
}

impl Lake {
    fn table_writer(&self, inlining_row_limit: usize) -> DuckLakeTableWriter {
        DuckLakeTableWriter::new(Arc::clone(&self.writer), Arc::new(LocalFileSystem::new()))
            .unwrap()
            .with_options(
                &DuckLakeWriteOptions::default().with_data_inlining_row_limit(inlining_row_limit),
            )
    }

    fn catalog(&self) -> DuckLakeCatalog {
        DuckLakeCatalog::with_writer(Arc::clone(&self.provider), Arc::clone(&self.writer)).unwrap()
    }

    fn context(&self) -> SessionContext {
        let ctx = SessionContext::new();
        ctx.register_catalog("lake", Arc::new(self.catalog()));
        ctx
    }

    async fn table(&self) -> (SessionContext, DuckLakeTable) {
        let ctx = self.context();
        let provider = ctx
            .catalog("lake")
            .unwrap()
            .schema("main")
            .unwrap()
            .table("t")
            .await
            .unwrap()
            .unwrap();
        let table = (provider.as_ref() as &dyn std::any::Any)
            .downcast_ref::<DuckLakeTable>()
            .expect("a DuckLakeTable")
            .clone();
        (ctx, table)
    }

    /// Every row of `main.t`, one line per row, ordered by `id`.
    async fn rows(&self) -> Vec<String> {
        let batches = self
            .context()
            .sql("SELECT * FROM lake.main.t ORDER BY id")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        lines(&batches)
    }
}

fn lines(batches: &[RecordBatch]) -> Vec<String> {
    let options = FormatOptions::default().with_null("NULL");
    let mut lines = Vec::new();
    for batch in batches {
        let formatters = batch
            .columns()
            .iter()
            .map(|column| ArrayFormatter::try_new(column.as_ref(), &options).unwrap())
            .collect::<Vec<_>>();
        for row in 0..batch.num_rows() {
            lines.push(
                formatters
                    .iter()
                    .map(|formatter| formatter.value(row).to_string())
                    .collect::<Vec<_>>()
                    .join(" | "),
            );
        }
    }
    lines
}

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

/// `id BIGINT, s STRUCT(a BIGINT, b VARCHAR), l BIGINT[], m MAP(VARCHAR,
/// BIGINT)`, with `id` NOT NULL. When `nested_not_null`, the batch declares
/// `s.a`, the list element and the map value non-nullable, as a writer whose
/// values hold no NULL there would; otherwise it declares them nullable.
fn schema(nested_not_null: bool) -> SchemaRef {
    let nullable = !nested_not_null;
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("s", DataType::Struct(struct_fields(nullable)), true),
        Field::new(
            "l",
            DataType::List(Arc::new(Field::new("item", DataType::Int64, nullable))),
            true,
        ),
        Field::new("m", DataType::Map(map_entries(nullable), false), true),
    ]))
}

fn struct_fields(a_nullable: bool) -> Fields {
    Fields::from(vec![
        Field::new("a", DataType::Int64, a_nullable),
        Field::new("b", DataType::Utf8, true),
    ])
}

fn map_entries(value_nullable: bool) -> Arc<Field> {
    Arc::new(Field::new(
        "entries",
        DataType::Struct(Fields::from(vec![
            Field::new("key", DataType::Utf8, false),
            Field::new("value", DataType::Int64, value_nullable),
        ])),
        false,
    ))
}

/// One row per id: `s = {a: id, b: 'x'}`, `l = [id, 2]`, `m = {k: id}`.
fn full_rows(ids: &[i64]) -> RecordBatch {
    rows_of(ids, true, ids.iter().map(|id| Some(*id)).collect())
}

/// One row per id with a NULL inside each nested value: `s = {a: NULL, b:
/// 'x'}`, `l = [NULL, 2]`, `m = {k: NULL}`.
fn null_child_rows(ids: &[i64]) -> RecordBatch {
    rows_of(ids, false, vec![None; ids.len()])
}

fn rows_of(ids: &[i64], nested_not_null: bool, inner: Vec<Option<i64>>) -> RecordBatch {
    let schema = schema(nested_not_null);
    let rows = ids.len();
    let nullable = !nested_not_null;
    let s = StructArray::new(
        struct_fields(nullable),
        vec![
            Arc::new(Int64Array::from(inner.clone())) as ArrayRef,
            Arc::new(StringArray::from(vec!["x"; rows])),
        ],
        None,
    );
    let list_values: Vec<Option<i64>> = inner.iter().flat_map(|v| [*v, Some(2)]).collect();
    let l = ListArray::new(
        Arc::new(Field::new("item", DataType::Int64, nullable)),
        OffsetBuffer::from_lengths(vec![2; rows]),
        Arc::new(Int64Array::from(list_values)),
        None,
    );
    let DataType::Struct(entry_fields) = map_entries(nullable).data_type().clone() else {
        unreachable!()
    };
    let entries = StructArray::new(
        entry_fields,
        vec![
            Arc::new(StringArray::from(vec!["k"; rows])) as ArrayRef,
            Arc::new(Int64Array::from(inner)),
        ],
        None,
    );
    let m = MapArray::try_new(
        map_entries(nullable),
        OffsetBuffer::from_lengths(vec![1; rows]),
        entries,
        None::<NullBuffer>,
        false,
    )
    .unwrap();
    RecordBatch::try_new(
        schema,
        vec![Arc::new(Int64Array::from(ids.to_vec())), Arc::new(s), Arc::new(l), Arc::new(m)],
    )
    .unwrap()
}

fn full_line(id: i64) -> String {
    format!("{id} | {{a: {id}, b: x}} | [{id}, 2] | {{k: {id}}}")
}

fn null_child_line(id: i64) -> String {
    format!("{id} | {{a: NULL, b: x}} | [NULL, 2] | {{k: NULL}}")
}

/// `nulls_allowed` of `main.t`'s catalog rows as official records them: only
/// the top-level `id` is NOT NULL.
fn official_nulls_allowed() -> Vec<(String, bool)> {
    [
        ("id", false),
        ("s", true),
        ("a", true),
        ("b", true),
        ("l", true),
        ("element", true),
        ("m", true),
        ("key", true),
        ("value", true),
    ]
    .into_iter()
    .map(|(name, allowed)| (name.to_string(), allowed))
    .collect()
}

/// The table's own schema: `id` NOT NULL, every nested field nullable but the
/// map's key and entries.
fn assert_read_schema(schema: &Schema) {
    assert!(!schema.field_with_name("id").unwrap().is_nullable());
    let DataType::Struct(fields) = schema.field_with_name("s").unwrap().data_type() else {
        panic!("s is a struct");
    };
    assert!(fields.iter().all(|field| field.is_nullable()), "{fields:?}");
    let DataType::List(element) = schema.field_with_name("l").unwrap().data_type() else {
        panic!("l is a list");
    };
    assert!(element.is_nullable());
    let DataType::Map(entries, _) = schema.field_with_name("m").unwrap().data_type() else {
        panic!("m is a map");
    };
    assert!(!entries.is_nullable());
    let DataType::Struct(kv) = entries.data_type() else {
        panic!("map entries are a struct");
    };
    assert!(!kv[0].is_nullable(), "map key stays non-nullable");
    assert!(kv[1].is_nullable(), "map value is nullable");
}

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

/// Append rows with NULLs inside their nested values, through every write path
/// the backend has: inlined (where it inlines), Parquet, and SQL `INSERT`,
/// reading the table back after each. `expected` is what the table holds
/// before; returns what it holds after.
async fn append_null_children(
    store: &Store,
    lake: &Lake,
    first_id: i64,
    mut expected: Vec<String>,
) -> Vec<String> {
    let inlined: WriteResult = lake
        .table_writer(10)
        .append_table("main", "t", &[null_child_rows(&[first_id])])
        .await
        .unwrap();
    if store.inlines() {
        assert_eq!(inlined.files_written, 0, "the small append is inlined");
    }
    expected.push(null_child_line(first_id));
    assert_eq!(lake.rows().await, expected);

    let parquet = lake
        .table_writer(0)
        .append_table(
            "main",
            "t",
            &[null_child_rows(&[first_id + 1, first_id + 2])],
        )
        .await
        .unwrap();
    assert_eq!(parquet.files_written, 1, "the append goes to Parquet");
    expected.push(null_child_line(first_id + 1));
    expected.push(null_child_line(first_id + 2));
    assert_eq!(lake.rows().await, expected);

    let ctx = lake.context();
    ctx.register_batch("src", null_child_rows(&[first_id + 3]))
        .unwrap();
    ctx.sql("INSERT INTO lake.main.t SELECT * FROM src")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    expected.push(null_child_line(first_id + 3));
    assert_eq!(lake.rows().await, expected);
    expected
}

/// A first write that declares nested fields non-nullable records them
/// nullable, as official does, and the table then takes NULLs inside its
/// nested values and reads them back. Before, the first write recorded the
/// nested fields NOT NULL; an append of NULLs inside them committed, and the
/// table could no longer be read.
async fn first_write_records_nested_fields_nullable(store: &Store) {
    let lake = store.open().await;
    lake.table_writer(10)
        .write_table("main", "t", &[full_rows(&[1])])
        .await
        .unwrap();
    assert_eq!(store.nulls_allowed().await, official_nulls_allowed());

    append_null_children(store, &lake, 2, vec![full_line(1)]).await;
    assert_read_schema(lake.table().await.1.schema().as_ref());
    // The appends recorded no new catalog row version.
    assert_eq!(store.nulls_allowed().await, official_nulls_allowed());
}

/// A catalog an earlier release wrote, which records nested fields NOT NULL,
/// reads its rows, accepts NULLs inside its nested values on every write path,
/// and reads them back, with no migration.
async fn nested_not_null_rows_are_ignored(store: &Store) {
    {
        let lake = store.open().await;
        lake.table_writer(10)
            .write_table("main", "t", &[full_rows(&[1])])
            .await
            .unwrap();
        lake.table_writer(0)
            .append_table("main", "t", &[full_rows(&[2])])
            .await
            .unwrap();
    }
    store
        .execute("UPDATE ducklake_column SET nulls_allowed = false WHERE parent_column IS NOT NULL")
        .await;

    let lake = store.open().await;
    let expected = vec![full_line(1), full_line(2)];
    assert_eq!(lake.rows().await, expected);
    assert_read_schema(lake.table().await.1.schema().as_ref());

    let expected = append_null_children(store, &lake, 3, expected).await;

    // A fresh catalog handle reads the same.
    drop(lake);
    assert_eq!(store.open().await.rows().await, expected);
}

/// A NULL written into a top-level NOT NULL column, by an append, a write
/// session or SQL `INSERT`, is refused with `NotNullViolation`, and its
/// message is the one this refusal always had.
async fn not_null_violation_is_typed(store: &Store) {
    let lake = store.open().await;
    lake.table_writer(10)
        .write_table("main", "t", &[full_rows(&[1])])
        .await
        .unwrap();
    // The rows of `full_rows`, every top-level column declared nullable and
    // `id` NULL.
    let template = full_rows(&[2]);
    let null_id = RecordBatch::try_new(
        Arc::new(Schema::new(
            template
                .schema()
                .fields()
                .iter()
                .map(|field| field.as_ref().clone().with_nullable(true))
                .collect::<Vec<_>>(),
        )),
        std::iter::once(Arc::new(Int64Array::from(vec![None::<i64>])) as ArrayRef)
            .chain(template.columns()[1..].iter().cloned())
            .collect(),
    )
    .unwrap();

    let assert_violation = |error: DuckLakeError| {
        assert_eq!(
            error.to_string(),
            "Invalid configuration: NOT NULL constraint failed: id"
        );
        assert!(
            matches!(&error, DuckLakeError::NotNullViolation { column } if column == "id"),
            "{error:?}"
        );
    };

    for limit in [10, 0] {
        let error = lake
            .table_writer(limit)
            .append_table("main", "t", std::slice::from_ref(&null_id))
            .await
            .unwrap_err();
        assert_violation(error);
    }

    let error = match lake.table_writer(10).begin_write(
        "main",
        "t",
        null_id.schema().as_ref(),
        WriteMode::Append,
    ) {
        Ok(mut session) => match session.write_batch(&null_id) {
            Err(error) => error,
            Ok(()) => session.finish().await.unwrap_err(),
        },
        Err(error) => error,
    };
    assert_violation(error);

    let ctx = lake.context();
    ctx.register_batch("src", null_id.clone()).unwrap();
    let error = match ctx.sql("INSERT INTO lake.main.t SELECT * FROM src").await {
        Ok(frame) => frame.collect().await.unwrap_err(),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("NOT NULL constraint failed: id"),
        "{error}"
    );
    assert!(
        error
            .find_root()
            .to_string()
            .ends_with("NOT NULL constraint failed: id")
    );

    assert_eq!(lake.rows().await, vec![full_line(1)]);
}

/// A keyed upsert that writes a NULL into a top-level NOT NULL column is
/// refused with `NotNullViolation`.
async fn keyed_upsert_not_null_violation_is_typed(store: &Store) {
    let lake = store.open().await;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]));
    // A table with a nullable key and a NOT NULL value column.
    let keyed = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("v", DataType::Int64, false),
    ]));
    lake.table_writer(10)
        .write_table(
            "main",
            "k",
            &[RecordBatch::try_new(
                keyed,
                vec![Arc::new(Int64Array::from(vec![1])), Arc::new(Int64Array::from(vec![10]))],
            )
            .unwrap()],
        )
        .await
        .unwrap();
    let ctx = lake.context();
    let provider = ctx
        .catalog("lake")
        .unwrap()
        .schema("main")
        .unwrap()
        .table("k")
        .await
        .unwrap()
        .unwrap();
    let table = (provider.as_ref() as &dyn std::any::Any)
        .downcast_ref::<DuckLakeTable>()
        .unwrap()
        .clone();
    let rows = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(Int64Array::from(vec![Some(11), None])),
        ],
    )
    .unwrap();
    let error = table
        .keyed_mutation(&["id"])
        .upsert_by_keys(&ctx.state(), vec![rows])
        .await
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Invalid configuration: NOT NULL constraint failed: v"
    );
    assert!(
        matches!(&error, DuckLakeError::NotNullViolation { column } if column == "v"),
        "{error:?}"
    );
}

/// An append that adds a top-level NOT NULL column is refused with
/// `NonNullableColumnAdded`, and its message is the one this refusal always
/// had. A nested field is not refused, and records what official records: a
/// field added to an existing struct `false` (official's `ADD COLUMN s.f`), the
/// fields of a new struct column `true`.
async fn non_nullable_column_added_is_typed(store: &Store) {
    let lake = store.open().await;
    lake.table_writer(10)
        .write_table("main", "t", &[full_rows(&[1])])
        .await
        .unwrap();
    let base = full_rows(&[2]);
    let mut fields = base.schema().fields().iter().cloned().collect::<Vec<_>>();
    fields.push(Arc::new(Field::new("extra", DataType::Int64, false)));
    let mut columns = base.columns().to_vec();
    columns.push(Arc::new(Int64Array::from(vec![5])));
    let widened = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();

    for limit in [10, 0] {
        let error = lake
            .table_writer(limit)
            .append_table("main", "t", std::slice::from_ref(&widened))
            .await
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "Invalid configuration: Schema evolution error: new column 'extra' must be \
             nullable. Adding non-nullable columns is not allowed."
        );
        assert!(
            matches!(&error, DuckLakeError::NonNullableColumnAdded { column } if column == "extra"),
            "{error:?}"
        );
    }

    // The struct gains `c` and the table gains the struct `t2`, all declared
    // nullable but `t2.x`.
    let gained = Fields::from(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Utf8, true),
        Field::new("c", DataType::Int64, true),
    ]);
    let t2_fields = Fields::from(vec![
        Field::new("x", DataType::Int64, false),
        Field::new(
            "y",
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
            true,
        ),
    ]);
    let evolved = |id: i64, c: Option<i64>| {
        let s = StructArray::new(
            gained.clone(),
            vec![
                Arc::new(Int64Array::from(vec![id])) as ArrayRef,
                Arc::new(StringArray::from(vec!["x"])),
                Arc::new(Int64Array::from(vec![c])),
            ],
            None,
        );
        let t2 = StructArray::new(
            t2_fields.clone(),
            vec![
                Arc::new(Int64Array::from(vec![id])) as ArrayRef,
                Arc::new(ListArray::new(
                    Arc::new(Field::new("item", DataType::Int64, true)),
                    OffsetBuffer::from_lengths(vec![1]),
                    Arc::new(Int64Array::from(vec![None::<i64>])),
                    None,
                )),
            ],
            None,
        );
        let base = full_rows(&[id]);
        let mut fields = base.schema().fields().iter().cloned().collect::<Vec<_>>();
        fields[1] = Arc::new(Field::new("s", DataType::Struct(gained.clone()), true));
        fields.push(Arc::new(Field::new(
            "t2",
            DataType::Struct(t2_fields.clone()),
            true,
        )));
        let mut columns = base.columns().to_vec();
        columns[1] = Arc::new(s);
        columns.push(Arc::new(t2));
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    lake.table_writer(0)
        .append_table("main", "t", &[evolved(3, Some(7))])
        .await
        .unwrap();
    let recorded = store.nulls_allowed().await;
    let added = recorded[recorded.len() - 5..].to_vec();
    assert_eq!(
        added,
        [("c", false), ("t2", true), ("x", true), ("y", true), ("element", true),]
            .map(|(name, allowed)| (name.to_string(), allowed))
            .to_vec(),
    );
    // `c`'s flag constrains nothing: a NULL there commits and reads back.
    lake.table_writer(10)
        .append_table("main", "t", &[evolved(4, None)])
        .await
        .unwrap();
    let rows = lake.rows().await;
    assert_eq!(rows.len(), 3, "{rows:?}");
    assert!(rows[2].starts_with("4 | {a: 4, b: x, c: NULL}"), "{rows:?}");
}

async fn all_scenarios(make: impl AsyncFn(&str) -> Store) {
    first_write_records_nested_fields_nullable(&make("first_write").await).await;
    nested_not_null_rows_are_ignored(&make("legacy_rows").await).await;
    not_null_violation_is_typed(&make("not_null").await).await;
    non_nullable_column_added_is_typed(&make("added_column").await).await;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn sqlite() {
    all_scenarios(async |name: &str| Store::new(Kind::Sqlite, 0, name).await).await;
    keyed_upsert_not_null_violation_is_typed(&Store::new(Kind::Sqlite, 0, "keyed").await).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn duckdb() {
    all_scenarios(async |name: &str| Store::new(Kind::Duckdb, 0, name).await).await;
    keyed_upsert_not_null_violation_is_typed(&Store::new(Kind::Duckdb, 0, "keyed").await).await;
}

#[cfg(feature = "write-postgres")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn postgres() {
    use testcontainers::runners::AsyncRunner;
    let container = testcontainers_modules::postgres::Postgres::default()
        .start()
        .await
        .unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    all_scenarios(async |name: &str| {
        Store::new(Kind::PostgresSingle, port, &format!("single_{name}")).await
    })
    .await;
    all_scenarios(async |name: &str| {
        Store::new(Kind::PostgresMulticatalog, port, &format!("multi_{name}")).await
    })
    .await;
    keyed_upsert_not_null_violation_is_typed(
        &Store::new(Kind::PostgresMulticatalog, port, "multi_keyed").await,
    )
    .await;
}

#[cfg(feature = "write-mysql")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn mysql() {
    use testcontainers::runners::AsyncRunner;
    let container = testcontainers_modules::mysql::Mysql::default()
        .start()
        .await
        .unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    all_scenarios(async |name: &str| Store::new(Kind::Mysql, port, name).await).await;
    keyed_upsert_not_null_violation_is_typed(&Store::new(Kind::Mysql, port, "keyed").await).await;
}
