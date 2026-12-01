//! Column names official DuckLake reserves
//! (`DuckLakeUtil::ValidateNoInlinedSystemColumns`,
//! `ValidateInlinedSystemColumn`), by the catalog's DuckLake format.
//!
//! In 1.0 the names are the inlined system columns (`row_id`,
//! `begin_snapshot`, `end_snapshot`) and DuckDB's two internal names, and
//! creating or adding such a top-level column is refused only while inlining
//! is on. In 1.1 every top-level name starting with `_ducklake_` is refused,
//! with inlining on or off. A nested field's name is never checked. Enabling
//! inlining over a table that has an inlined system column's name is refused
//! in both (`ValidateCanEnableInlining`).

#![cfg(feature = "write-sqlite")]

use std::sync::Arc;

use arrow::array::{Int32Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion::prelude::SessionContext;
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeTableWriter, DuckLakeWriteOptions, MetadataProvider, MetadataWriter,
    SqliteMetadataProvider, SqliteMetadataWriter, execute_ducklake_sql,
};
use object_store::local::LocalFileSystem;
use rstest::rstest;
use tempfile::TempDir;

/// The DuckLake format of a test catalog.
#[derive(Clone, Copy, Debug)]
enum Format {
    /// Records no `version`; the inlined system columns are bare.
    V1_0,
    /// What a new catalog is; the inlined system columns are prefixed.
    V1_1,
}

impl Format {
    /// This format's name for the inlined system column 1.0 calls `bare`.
    fn system(self, bare: &str) -> String {
        match self {
            Format::V1_0 => bare.to_string(),
            Format::V1_1 => format!("_ducklake_{bare}"),
        }
    }

    fn other(self) -> Self {
        match self {
            Format::V1_0 => Format::V1_1,
            Format::V1_1 => Format::V1_0,
        }
    }

    /// Official's refusal of a reserved column name in this format.
    fn refusal(self) -> &'static str {
        match self {
            Format::V1_0 => RESERVED_WHILE_INLINING,
            Format::V1_1 => RESERVED_PREFIX,
        }
    }

    /// Whether the format refuses a reserved name with inlining off.
    fn reserves_without_inlining(self) -> bool {
        matches!(self, Format::V1_1)
    }
}

struct Lake {
    _temp: TempDir,
    format: Format,
    url: String,
    writer: Arc<SqliteMetadataWriter>,
    provider: Arc<dyn MetadataProvider>,
}

async fn lake(format: Format) -> Lake {
    let temp = TempDir::new().unwrap();
    let url = format!("sqlite:{}?mode=rwc", temp.path().join("c.db").display());
    let data = temp.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    let writer = SqliteMetadataWriter::new_with_init(&url).await.unwrap();
    writer.set_data_path(data.to_str().unwrap()).unwrap();
    if matches!(format, Format::V1_0) {
        let pool = sqlx::SqlitePool::connect(&url).await.unwrap();
        sqlx::query("DELETE FROM ducklake_metadata WHERE key = 'version'")
            .execute(&pool)
            .await
            .unwrap();
    }
    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();
    let provider = Arc::new(SqliteMetadataProvider::new(&url).await.unwrap());
    Lake {
        _temp: temp,
        format,
        url,
        writer: Arc::new(writer),
        provider,
    }
}

impl Lake {
    /// The catalog format's name for the inlined system column 1.0 calls
    /// `bare`, which is reserved while inlining is on.
    fn reserved(&self, bare: &str) -> String {
        self.format.system(bare)
    }

    /// The other format's name for that column, which is not reserved here.
    fn unreserved(&self, bare: &str) -> String {
        self.format.other().system(bare)
    }

    async fn sql(&self, statement: &str) -> datafusion::error::Result<()> {
        let ctx = SessionContext::new();
        let writer: Arc<dyn MetadataWriter> = self.writer.clone();
        let catalog =
            DuckLakeCatalog::with_writer(Arc::clone(&self.provider), Arc::clone(&writer)).unwrap();
        DuckLakeCatalog::register(&ctx, "lake", catalog);
        let handle = DuckLakeCatalog::with_writer(Arc::clone(&self.provider), writer).unwrap();
        execute_ducklake_sql(&ctx, &handle, statement)
            .await?
            .collect()
            .await
            .map(|_| ())
    }

    fn table_id(&self, name: &str) -> i64 {
        let snapshot = self.provider.get_current_snapshot().unwrap();
        let schema = self
            .provider
            .get_schema_by_name("main", snapshot)
            .unwrap()
            .unwrap();
        self.provider
            .get_table_by_name(schema.schema_id, name, snapshot)
            .unwrap()
            .unwrap()
            .table_id
    }

    async fn append(
        &self,
        table: &str,
        columns: &[&str],
        limit: usize,
    ) -> datafusion_ducklake::Result<()> {
        let schema = Arc::new(Schema::new(
            columns
                .iter()
                .map(|name| Field::new(*name, DataType::Int32, true))
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            columns
                .iter()
                .map(|_| Arc::new(Int32Array::from(vec![1])) as _)
                .collect(),
        )
        .unwrap();
        let writer: Arc<dyn MetadataWriter> = self.writer.clone();
        DuckLakeTableWriter::new(writer, Arc::new(LocalFileSystem::new()))?
            .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(limit))
            .append_table("main", table, &[batch])
            .await
            .map(|_| ())
    }

    async fn set_version(&self, version: &str) {
        let pool = sqlx::SqlitePool::connect(&self.url).await.unwrap();
        sqlx::query(
            "UPDATE ducklake_metadata SET value = ? WHERE key = 'version' AND scope IS NULL",
        )
        .bind(version)
        .execute(&pool)
        .await
        .unwrap();
        let updated: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM ducklake_metadata WHERE key = 'version' AND value = ?",
        )
        .bind(version)
        .fetch_one(&pool)
        .await
        .unwrap();
        if updated == 0 {
            sqlx::query(
                "INSERT INTO ducklake_metadata (key, value, scope, scope_id) \
                 VALUES ('version', ?, NULL, NULL)",
            )
            .bind(version)
            .execute(&pool)
            .await
            .unwrap();
        }
    }
}

/// Official's DuckLake 1.0 refusal.
const RESERVED_WHILE_INLINING: &str = "is reserved by DuckLake for internal use when data \
    inlining is enabled. If you must use this column name, disable inlining by calling \
    ducklake_set_option('data_inlining_row_limit', 0).";
/// Official's DuckLake 1.1 refusal.
const RESERVED_PREFIX: &str = "is reserved by DuckLake for internal use: column names \
    starting with \"_ducklake_\" are not allowed.";

/// `CREATE TABLE` with a reserved column name fails while inlining is on (the
/// default limit is 10), as official's does. With inlining off it succeeds in
/// a 1.0 catalog and still fails in a 1.1 one.
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[tokio::test(flavor = "multi_thread")]
async fn create_table_refuses_reserved_names_while_inlining(#[case] format: Format) {
    let lake = lake(format).await;
    for column in [
        lake.reserved("row_id"),
        lake.reserved("begin_snapshot"),
        lake.reserved("END_SNAPSHOT"),
        "_ducklake_internal_row_id".to_string(),
        "_ducklake_internal_snapshot_id".to_string(),
    ] {
        let error = lake
            .sql(&format!(
                "CREATE TABLE lake.main.t (id INT, \"{column}\" INT)"
            ))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(format.refusal()), "{column}: {error}");
        assert!(
            error.contains(&format!("Column name \"{column}\" is reserved")),
            "{error}"
        );
    }
    // The other format's inlined system column names are not reserved: a 1.0
    // catalog takes the `_ducklake_` ones, a 1.1 catalog the bare ones.
    lake.sql(&format!(
        "CREATE TABLE lake.main.ok (id INT, \"{}\" INT, \"{}\" INT, \"{}\" INT)",
        lake.unreserved("row_id"),
        lake.unreserved("begin_snapshot"),
        lake.unreserved("end_snapshot"),
    ))
    .await
    .unwrap();

    lake.writer
        .set_global_setting("data_inlining_row_limit", "0")
        .unwrap();
    let created = lake
        .sql(&format!(
            "CREATE TABLE lake.main.t (id INT, \"{}\" INT)",
            lake.reserved("row_id")
        ))
        .await;
    if format.reserves_without_inlining() {
        let error = created.unwrap_err().to_string();
        assert!(error.contains(RESERVED_PREFIX), "{error}");
    } else {
        created.unwrap();
    }
}

/// Enabling inlining over a table with a reserved column name fails, at
/// table scope and catalog-wide, unless that table opted out; inserting into
/// it with inlining off keeps working.
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[tokio::test(flavor = "multi_thread")]
async fn enabling_inlining_refuses_tables_with_reserved_names(#[case] format: Format) {
    // A 1.1 catalog creates no such table. One converted from 1.0 has it:
    // `_ducklake_row_id` is a free name there.
    let lake = lake(Format::V1_0).await;
    let row_id = format.system("row_id");
    lake.writer
        .set_global_setting("data_inlining_row_limit", "0")
        .unwrap();
    lake.sql(&format!(
        "CREATE TABLE lake.main.t (id INT, \"{row_id}\" INT)"
    ))
    .await
    .unwrap();
    if matches!(format, Format::V1_1) {
        lake.set_version("1.1").await;
    }
    let table = lake.table_id("t");

    let error = lake
        .writer
        .set_table_setting(table, "data_inlining_row_limit", "10")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&format!(
            "Cannot enable data inlining for table \"t\". Column \"{row_id}\" conflicts with a \
             reserved DuckLake internal column name used for inlining"
        )),
        "{error}"
    );
    let error = lake
        .writer
        .set_global_setting("data_inlining_row_limit", "10")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Cannot enable data inlining for table \"t\""),
        "{error}"
    );

    // Disabling stays allowed; a table opted out at table scope is skipped.
    lake.writer
        .set_table_setting(table, "data_inlining_row_limit", "0")
        .unwrap();
    lake.writer
        .set_global_setting("data_inlining_row_limit", "10")
        .unwrap();
    lake.sql("INSERT INTO lake.main.t VALUES (1, 2)")
        .await
        .unwrap();
}

/// A write that adds a reserved column while the table's inlining limit is
/// above `0` fails, as official's `ADD COLUMN` does: the stored limit when the
/// catalog has one, else the writer's own. With the table's limit at `0` a
/// 1.0 catalog takes the column, and writing it again is no new column; a
/// 1.1 catalog still refuses it.
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[tokio::test(flavor = "multi_thread")]
async fn adding_a_reserved_column_while_inlining_fails(#[case] format: Format) {
    let lake = lake(format).await;
    let begin_snapshot = lake.reserved("begin_snapshot");
    let begin_snapshot = begin_snapshot.as_str();
    lake.append("t", &["id"], 10).await.unwrap();
    let error = lake
        .append("t", &["id", begin_snapshot], 10)
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains(format.refusal()), "{error}");
    lake.writer
        .set_table_setting(lake.table_id("t"), "data_inlining_row_limit", "10")
        .unwrap();
    let error = lake
        .append("t", &["id", begin_snapshot], 0)
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains(format.refusal()), "stored limit: {error}");
    lake.writer
        .set_table_setting(lake.table_id("t"), "data_inlining_row_limit", "0")
        .unwrap();
    if format.reserves_without_inlining() {
        let error = lake
            .append("t", &["id", begin_snapshot], 10)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(RESERVED_PREFIX), "inlining off: {error}");
        return;
    }
    lake.append("t", &["id", begin_snapshot], 10).await.unwrap();
    lake.append("t", &["id", begin_snapshot], 10).await.unwrap();
}

/// A catalog whose `version` is set to 1.1 reserves the `_ducklake_` prefix,
/// the names that are no inlined system column included, and the bare names
/// are free.
#[tokio::test(flavor = "multi_thread")]
async fn a_1_1_catalog_reserves_the_prefixed_names() {
    let lake = lake(Format::V1_0).await;
    lake.set_version("1.1").await;
    lake.sql("CREATE TABLE lake.main.t (id INT, row_id INT, end_snapshot INT)")
        .await
        .unwrap();
    for column in [
        "_ducklake_row_id",
        "_ducklake_begin_snapshot",
        "_ducklake_internal_row_id",
        "_ducklake_foo",
        "_ducklake_",
    ] {
        let error = lake
            .sql(&format!(
                "CREATE TABLE lake.main.u (id INT, \"{column}\" INT)"
            ))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(RESERVED_PREFIX), "{column}: {error}");
    }
    // The prefix needs its trailing underscore.
    lake.sql("CREATE TABLE lake.main.u (id INT, \"_ducklake\" INT)")
        .await
        .unwrap();
}

/// The single-catalog PostgreSQL writer refuses a reserved column on `CREATE
/// TABLE` and on a write that adds one, as the other writers do.
#[cfg(feature = "write-postgres")]
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn postgres_single_catalog_refuses_reserved_columns(#[case] format: Format) {
    use datafusion_ducklake::{PostgresMetadataProvider, PostgresSingleCatalogMetadataWriter};
    use testcontainers::runners::AsyncRunner;
    use testcontainers_modules::postgres::Postgres;
    let container = Postgres::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
    let temp = TempDir::new().unwrap();
    let writer: Arc<dyn MetadataWriter> = Arc::new(
        PostgresSingleCatalogMetadataWriter::new_with_init(&url)
            .await
            .unwrap(),
    );
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    if matches!(format, Format::V1_0) {
        let pool = sqlx::PgPool::connect(&url).await.unwrap();
        sqlx::query("DELETE FROM ducklake_metadata WHERE key = 'version'")
            .execute(&pool)
            .await
            .unwrap();
    }
    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();
    let provider: Arc<dyn MetadataProvider> =
        Arc::new(PostgresMetadataProvider::new(&url).await.unwrap());
    let ctx = SessionContext::new();
    DuckLakeCatalog::register(
        &ctx,
        "lake",
        DuckLakeCatalog::with_writer(Arc::clone(&provider), Arc::clone(&writer)).unwrap(),
    );
    let handle = DuckLakeCatalog::with_writer(Arc::clone(&provider), Arc::clone(&writer)).unwrap();
    let error = execute_ducklake_sql(
        &ctx,
        &handle,
        &format!(
            "CREATE TABLE lake.main.u (id INT, \"{}\" INT)",
            format.system("row_id")
        ),
    )
    .await
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(error.contains(format.refusal()), "{error}");
    // The other format's name is not reserved.
    execute_ducklake_sql(
        &ctx,
        &handle,
        &format!(
            "CREATE TABLE lake.main.ok (id INT, \"{}\" INT)",
            format.other().system("row_id")
        ),
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    let batch = |columns: &[&str]| {
        RecordBatch::try_new(
            Arc::new(Schema::new(
                columns
                    .iter()
                    .map(|name| Field::new(*name, DataType::Int32, true))
                    .collect::<Vec<_>>(),
            )),
            columns
                .iter()
                .map(|_| Arc::new(Int32Array::from(vec![1])) as _)
                .collect(),
        )
        .unwrap()
    };
    let table_writer =
        DuckLakeTableWriter::new(Arc::clone(&writer), Arc::new(LocalFileSystem::new()))
            .unwrap()
            .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(10));
    table_writer
        .append_table("main", "t", &[batch(&["id"])])
        .await
        .unwrap();
    let error = table_writer
        .append_table(
            "main",
            "t",
            &[batch(&["id", &format.system("end_snapshot")])],
        )
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains(format.refusal()), "{error}");
}

impl Lake {
    /// An append through a `DuckLakeTableWriter` built without options.
    async fn append_default(
        &self,
        table: &str,
        columns: &[&str],
    ) -> datafusion_ducklake::Result<()> {
        let schema = Arc::new(Schema::new(
            columns
                .iter()
                .map(|name| Field::new(*name, DataType::Int32, true))
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            columns
                .iter()
                .map(|_| Arc::new(Int32Array::from(vec![1])) as _)
                .collect(),
        )
        .unwrap();
        let writer: Arc<dyn MetadataWriter> = self.writer.clone();
        DuckLakeTableWriter::new(writer, Arc::new(LocalFileSystem::new()))?
            .append_table("main", table, &[batch])
            .await
            .map(|_| ())
    }

    /// Registered inlined data tables of `table`.
    async fn inlined_tables(&self, table: &str) -> i64 {
        let pool = sqlx::SqlitePool::connect(&self.url).await.unwrap();
        sqlx::query_scalar("SELECT count(*) FROM ducklake_inlined_data_tables WHERE table_id = ?")
            .bind(self.table_id(table))
            .fetch_one(&pool)
            .await
            .unwrap()
    }

    /// Data files of `table`.
    async fn data_files(&self, table: &str) -> i64 {
        let pool = sqlx::SqlitePool::connect(&self.url).await.unwrap();
        sqlx::query_scalar("SELECT count(*) FROM ducklake_data_file WHERE table_id = ?")
            .bind(self.table_id(table))
            .fetch_one(&pool)
            .await
            .unwrap()
    }

    /// Store `data_inlining_row_limit` at the scope of schema `main`.
    async fn set_schema_limit(&self, limit: &str) {
        let snapshot = self.provider.get_current_snapshot().unwrap();
        let schema_id = self
            .provider
            .get_schema_by_name("main", snapshot)
            .unwrap()
            .unwrap()
            .schema_id;
        let pool = sqlx::SqlitePool::connect(&self.url).await.unwrap();
        sqlx::query(
            "INSERT INTO ducklake_metadata (key, value, scope, scope_id) \
             VALUES ('data_inlining_row_limit', ?, 'schema', ?)",
        )
        .bind(limit)
        .bind(schema_id)
        .execute(&pool)
        .await
        .unwrap();
    }
}

/// A `DuckLakeTableWriter` built without options applies the default limit of
/// `10` where neither the catalog nor the metadata writer sets one: it refuses
/// a reserved name and inlines a small write. Its explicit limit of `0`, as
/// official's `DATA_INLINING_ROW_LIMIT 0` attach option, writes Parquet and
/// creates no inlined data table; a 1.0 catalog then accepts a reserved name,
/// and a 1.1 catalog refuses it all the same.
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[tokio::test(flavor = "multi_thread")]
async fn default_table_writer_inlines_on_an_unconfigured_catalog(#[case] format: Format) {
    let lake = lake(format).await;
    let (row_id, end_snapshot) = (lake.reserved("row_id"), lake.reserved("end_snapshot"));
    let (row_id, end_snapshot) = (row_id.as_str(), end_snapshot.as_str());
    let error = lake
        .append_default("t", &["id", row_id])
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains(format.refusal()), "{error}");
    lake.append_default("t", &["id"]).await.unwrap();
    assert_eq!(lake.inlined_tables("t").await, 1);
    assert_eq!(lake.data_files("t").await, 0);

    if format.reserves_without_inlining() {
        for columns in [&["id", row_id][..], &["id", "_ducklake_other"]] {
            let error = lake.append("u", columns, 0).await.unwrap_err().to_string();
            assert!(error.contains(RESERVED_PREFIX), "{columns:?}: {error}");
        }
        lake.append("u", &["id", "v"], 0).await.unwrap();
        assert_eq!(lake.inlined_tables("u").await, 0);
        assert_eq!(lake.data_files("u").await, 1);
        return;
    }
    lake.append("u", &["id", row_id], 0).await.unwrap();
    assert_eq!(lake.inlined_tables("u").await, 0);
    assert_eq!(lake.data_files("u").await, 1);
    lake.append("u", &["id", row_id, end_snapshot], 0)
        .await
        .unwrap();
    assert_eq!(lake.inlined_tables("u").await, 0);
    assert_eq!(lake.data_files("u").await, 2);
}

/// A positive limit the catalog stores, catalog-wide or at schema scope,
/// outranks a table writer's limit of `0`: a reserved name is refused, a new
/// table gets its inlined data table, and a small write is inlined.
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[tokio::test(flavor = "multi_thread")]
async fn a_stored_limit_outranks_a_table_writer_limit_of_zero(#[case] format: Format) {
    for scope in ["catalog", "schema"] {
        let lake = lake(format).await;
        match scope {
            "catalog" => lake
                .writer
                .set_global_setting("data_inlining_row_limit", "5")
                .unwrap(),
            _ => lake.set_schema_limit("5").await,
        }
        let error = lake
            .append("u", &["id", &lake.reserved("row_id")], 0)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(format.refusal()), "{scope}: {error}");
        lake.append("t", &["id"], 0).await.unwrap();
        assert_eq!(lake.inlined_tables("t").await, 1, "{scope}");
        assert_eq!(lake.data_files("t").await, 0, "{scope}");
    }
}

/// A table-scoped positive limit outranks a table writer's limit of `0` on a
/// later write: it refuses a new reserved column and creates the inlined data
/// table of the new schema version.
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[tokio::test(flavor = "multi_thread")]
async fn a_table_limit_outranks_a_table_writer_limit_of_zero(#[case] format: Format) {
    let lake = lake(format).await;
    lake.append("t", &["id"], 0).await.unwrap();
    assert_eq!(lake.inlined_tables("t").await, 0);
    lake.writer
        .set_table_setting(lake.table_id("t"), "data_inlining_row_limit", "5")
        .unwrap();
    let error = lake
        .append("t", &["id", &lake.reserved("begin_snapshot")], 0)
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains(format.refusal()), "{error}");
    lake.append("t", &["id", "v"], 0).await.unwrap();
    assert!(lake.inlined_tables("t").await >= 1);
}

/// A stored `0` outranks a writer's positive limit: no inlined data table is
/// created, and a 1.0 catalog accepts the reserved name. A 1.1 catalog
/// refuses it at any limit.
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[tokio::test(flavor = "multi_thread")]
async fn a_stored_zero_outranks_a_positive_writer_limit(#[case] format: Format) {
    let lake = lake(format).await;
    lake.writer
        .set_global_setting("data_inlining_row_limit", "0")
        .unwrap();
    let written = lake
        .append("t", &["id", &lake.reserved("row_id")], 10)
        .await;
    if format.reserves_without_inlining() {
        let error = written.unwrap_err().to_string();
        assert!(error.contains(RESERVED_PREFIX), "{error}");
        lake.append("t", &["id", "v"], 10).await.unwrap();
    } else {
        written.unwrap();
    }
    assert_eq!(lake.inlined_tables("t").await, 0);
    assert_eq!(lake.data_files("t").await, 1);
}

/// SQL through `DuckLakeCatalog` keeps official's default of `10` where the
/// catalog stores no limit: `CREATE TABLE` creates the inlined data table.
#[tokio::test(flavor = "multi_thread")]
async fn sql_create_table_keeps_the_default_limit() {
    let lake = lake(Format::V1_1).await;
    lake.sql("CREATE TABLE lake.main.t (id INT)").await.unwrap();
    assert_eq!(lake.inlined_tables("t").await, 1);
    lake.sql("INSERT INTO lake.main.t VALUES (1)")
        .await
        .unwrap();
    assert_eq!(lake.data_files("t").await, 0);
}

/// Files under the catalog's data directory.
fn data_objects(lake: &Lake) -> usize {
    fn walk(dir: &std::path::Path) -> usize {
        std::fs::read_dir(dir)
            .map(|entries| {
                entries
                    .flatten()
                    .map(|entry| {
                        let path = entry.path();
                        if path.is_dir() {
                            walk(&path)
                        } else {
                            1
                        }
                    })
                    .sum()
            })
            .unwrap_or(0)
    }
    walk(&lake._temp.path().join("data"))
}

/// A write refused for a reserved column name is refused before it creates
/// the table or uploads anything, as official refuses at `CREATE TABLE`: no
/// `ducklake_table` row (which a later commit's snapshot would reveal), no
/// `information_schema` entry, no data object; a streaming session refuses at
/// `begin_write`, not after its rows are streamed.
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_write_creates_and_uploads_nothing(#[case] format: Format) {
    use arrow::datatypes::SchemaRef;
    use datafusion_ducklake::WriteMode;
    let lake = lake(format).await;
    let (row_id, begin_snapshot, end_snapshot) = (
        lake.reserved("row_id"),
        lake.reserved("begin_snapshot"),
        lake.reserved("end_snapshot"),
    );
    let (row_id, begin_snapshot) = (row_id.as_str(), begin_snapshot.as_str());
    let schema = |columns: &[&str]| -> SchemaRef {
        Arc::new(Schema::new(
            columns
                .iter()
                .map(|name| Field::new(*name, DataType::Int32, true))
                .collect::<Vec<_>>(),
        ))
    };
    let writer: Arc<dyn MetadataWriter> = lake.writer.clone();
    let table_writer = DuckLakeTableWriter::new(writer, Arc::new(LocalFileSystem::new())).unwrap();

    // One-shot writes of a new table: append, and SQL CREATE TABLE.
    let error = lake
        .append_default("t", &["id", row_id])
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains(format.refusal()), "{error}");
    let error = lake
        .sql(&format!(
            "CREATE TABLE lake.main.c (id INT, \"{end_snapshot}\" INT)"
        ))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains(format.refusal()), "{error}");
    // Sessions refuse up front, for a new table and for a new column.
    for (table, columns) in [("s", &["id", begin_snapshot][..]), ("e", &["id", row_id])] {
        if table == "e" {
            lake.append_default("e", &["id"]).await.unwrap();
        }
        for single_file in [false, true] {
            let begun = if single_file {
                table_writer.begin_write_single_file(
                    "main",
                    table,
                    &schema(columns),
                    WriteMode::Append,
                )
            } else {
                table_writer.begin_write("main", table, &schema(columns), WriteMode::Append)
            };
            let Err(error) = begun else {
                panic!("{table}: begin_write accepted a reserved column");
            };
            let error = error.to_string();
            assert!(error.contains(format.refusal()), "{table}: {error}");
        }
    }

    // A later commit reveals no refused table, and `e` gained no column.
    lake.append_default("e", &["id"]).await.unwrap();
    let pool = sqlx::SqlitePool::connect(&lake.url).await.unwrap();
    let tables: Vec<String> = sqlx::query_scalar("SELECT table_name FROM ducklake_table")
        .fetch_all(&pool)
        .await
        .unwrap();
    assert_eq!(tables, vec!["e".to_string()]);
    let columns: Vec<String> = sqlx::query_scalar(
        "SELECT column_name FROM ducklake_column WHERE end_snapshot IS NULL ORDER BY column_id",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(columns, vec!["id".to_string()]);
    let ctx = SessionContext::new();
    let writer: Arc<dyn MetadataWriter> = lake.writer.clone();
    DuckLakeCatalog::register(
        &ctx,
        "lake",
        DuckLakeCatalog::with_writer(Arc::clone(&lake.provider), writer).unwrap(),
    );
    let listed = ctx
        .sql("SELECT table_name FROM lake.information_schema.tables")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap()
        .iter()
        .map(|batch| batch.num_rows())
        .sum::<usize>();
    assert_eq!(listed, 1);
    // `e`'s rows are inlined; nothing else was uploaded.
    assert_eq!(data_objects(&lake), 0);
}

/// A writer of one backend over a new catalog of a format, with schema `main`.
struct Backend {
    format: Format,
    writer: Arc<dyn MetadataWriter>,
    provider: Arc<dyn MetadataProvider>,
}

impl Backend {
    async fn sql(&self, statement: &str) -> datafusion::error::Result<()> {
        let ctx = SessionContext::new();
        DuckLakeCatalog::register(
            &ctx,
            "lake",
            DuckLakeCatalog::with_writer(Arc::clone(&self.provider), Arc::clone(&self.writer))
                .unwrap(),
        );
        let handle =
            DuckLakeCatalog::with_writer(Arc::clone(&self.provider), Arc::clone(&self.writer))
                .unwrap();
        execute_ducklake_sql(&ctx, &handle, statement)
            .await?
            .collect()
            .await
            .map(|_| ())
    }

    fn table_writer(&self) -> DuckLakeTableWriter {
        DuckLakeTableWriter::new(Arc::clone(&self.writer), Arc::new(LocalFileSystem::new()))
            .unwrap()
    }

    async fn append(&self, table: &str, batch: RecordBatch) -> datafusion_ducklake::Result<()> {
        self.table_writer()
            .append_table("main", table, &[batch])
            .await
            .map(|_| ())
    }

    fn table_id(&self, name: &str) -> i64 {
        let snapshot = self.provider.get_current_snapshot().unwrap();
        let schema = self
            .provider
            .get_schema_by_name("main", snapshot)
            .unwrap()
            .unwrap();
        self.provider
            .get_table_by_name(schema.schema_id, name, snapshot)
            .unwrap()
            .unwrap()
            .table_id
    }
}

fn int_batch(columns: &[&str]) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(
            columns
                .iter()
                .map(|name| Field::new(*name, DataType::Int32, true))
                .collect::<Vec<_>>(),
        )),
        columns
            .iter()
            .map(|_| Arc::new(Int32Array::from(vec![1])) as _)
            .collect(),
    )
    .unwrap()
}

/// One row of `(id, s)`, `s` a struct whose fields carry reserved names.
fn nested_batch() -> RecordBatch {
    use arrow::array::StructArray;
    let fields = arrow::datatypes::Fields::from(vec![
        Field::new("_ducklake_foo", DataType::Int32, true),
        Field::new("row_id", DataType::Int32, true),
        Field::new("_ducklake_row_id", DataType::Int32, true),
    ]);
    let nested = StructArray::new(
        fields.clone(),
        (0..3)
            .map(|_| Arc::new(Int32Array::from(vec![1])) as _)
            .collect(),
        None,
    );
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("s", DataType::Struct(fields), true),
        ])),
        vec![Arc::new(Int32Array::from(vec![1])), Arc::new(nested)],
    )
    .unwrap()
}

/// The rule for a `_ducklake_` name that is no inlined system column, as
/// official applies it on `CREATE TABLE`, `CREATE TABLE AS`, `ADD COLUMN` and
/// `RENAME COLUMN`, through every way this crate gives a table a column: SQL
/// `CREATE TABLE` and `CREATE TABLE AS`, a write that creates a table, a write
/// that adds a column, a streaming session, and `set_columns`. A 1.1 catalog
/// refuses the name with inlining on and off; a 1.0 catalog takes it either
/// way. A nested field of that name is taken in both, as official takes it.
async fn check_ducklake_prefix_rule(backend: &Backend) {
    use datafusion_ducklake::{ColumnDef, WriteMode};
    let format = backend.format;
    let refused = |outcome: Result<(), String>, what: &str, column: &str| match format {
        Format::V1_1 => {
            let error = outcome.expect_err(what);
            assert!(error.contains(RESERVED_PREFIX), "{what}: {error}");
            assert!(
                error.contains(&format!("Column name \"{column}\" is reserved")),
                "{what}: {error}"
            );
        },
        Format::V1_0 => outcome.unwrap_or_else(|error| panic!("{what}: {error}")),
    };
    for limit in ["10", "0"] {
        backend
            .writer
            .set_global_setting("data_inlining_row_limit", limit)
            .unwrap();
        let what = |entry: &str| format!("{entry}, inlining limit {limit}, {format:?}");
        refused(
            backend
                .sql(&format!(
                    "CREATE TABLE lake.main.created_{limit} (id INT, \"_ducklake_foo\" INT)"
                ))
                .await
                .map_err(|error| error.to_string()),
            &what("CREATE TABLE"),
            "_ducklake_foo",
        );
        refused(
            backend
                .sql(&format!(
                    "CREATE TABLE lake.main.upper_{limit} (id INT, \"_DUCKLAKE_Upper\" INT)"
                ))
                .await
                .map_err(|error| error.to_string()),
            &what("CREATE TABLE, upper case"),
            "_DUCKLAKE_Upper",
        );
        refused(
            backend
                .sql(&format!(
                    "CREATE TABLE lake.main.ctas_{limit} AS \
                     SELECT 1 AS id, 2 AS \"_ducklake_ctas\""
                ))
                .await
                .map_err(|error| error.to_string()),
            &what("CREATE TABLE AS"),
            "_ducklake_ctas",
        );
        refused(
            backend
                .append(
                    &format!("written_{limit}"),
                    int_batch(&["id", "_ducklake_bar"]),
                )
                .await
                .map_err(|error| error.to_string()),
            &what("a write that creates the table"),
            "_ducklake_bar",
        );
        let grown = format!("grown_{limit}");
        backend.append(&grown, int_batch(&["id"])).await.unwrap();
        refused(
            backend
                .append(&grown, int_batch(&["id", "_ducklake_added"]))
                .await
                .map_err(|error| error.to_string()),
            &what("a write that adds the column"),
            "_ducklake_added",
        );
        let streamed = format!("streamed_{limit}");
        backend.append(&streamed, int_batch(&["id"])).await.unwrap();
        refused(
            backend
                .table_writer()
                .begin_write(
                    "main",
                    &streamed,
                    &int_batch(&["id", "_ducklake_streamed"]).schema(),
                    WriteMode::Append,
                )
                .map(|_| ())
                .map_err(|error| error.to_string()),
            &what("begin_write"),
            "_ducklake_streamed",
        );
        // A nested field is no top-level column.
        backend
            .append(&format!("nested_{limit}"), nested_batch())
            .await
            .unwrap_or_else(|error| panic!("{}: {error}", what("a nested field")));
        // `set_columns`, last: it replaces the table's column generation.
        let replaced = format!("replaced_{limit}");
        backend.append(&replaced, int_batch(&["id"])).await.unwrap();
        let table_id = backend.table_id(&replaced);
        let snapshot = backend.writer.create_snapshot().unwrap();
        refused(
            backend
                .writer
                .set_columns(
                    table_id,
                    &[
                        ColumnDef::new("id", "int32", true).unwrap(),
                        ColumnDef::new("_ducklake_set", "int32", true).unwrap(),
                    ],
                    snapshot,
                )
                .map(|_| ())
                .map_err(|error| error.to_string()),
            &what("set_columns"),
            "_ducklake_set",
        );
    }
}

/// SQLite: [`check_ducklake_prefix_rule`].
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[tokio::test(flavor = "multi_thread")]
async fn sqlite_applies_the_prefix_rule_of_the_catalog_format(#[case] format: Format) {
    let lake = lake(format).await;
    let writer: Arc<dyn MetadataWriter> = lake.writer.clone();
    check_ducklake_prefix_rule(&Backend {
        format,
        writer,
        provider: Arc::clone(&lake.provider),
    })
    .await;
}

/// DuckDB: [`check_ducklake_prefix_rule`].
#[cfg(feature = "write-duckdb")]
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[tokio::test(flavor = "multi_thread")]
async fn duckdb_applies_the_prefix_rule_of_the_catalog_format(#[case] format: Format) {
    use datafusion_ducklake::DuckdbMetadataWriter;
    let temp = TempDir::new().unwrap();
    let path = temp.path().join("c.ducklake").display().to_string();
    let data = temp.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    let writer = DuckdbMetadataWriter::new_with_init(path.clone()).unwrap();
    writer.set_data_path(data.to_str().unwrap()).unwrap();
    drop(writer);
    if matches!(format, Format::V1_0) {
        duckdb::Connection::open(&path)
            .unwrap()
            .execute_batch("DELETE FROM ducklake_metadata WHERE key = 'version'")
            .unwrap();
    }
    let writer = DuckdbMetadataWriter::new(path).unwrap();
    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();
    let provider: Arc<dyn MetadataProvider> = Arc::new(writer.metadata_provider());
    check_ducklake_prefix_rule(&Backend {
        format,
        writer: Arc::new(writer),
        provider,
    })
    .await;
}

/// Single-catalog PostgreSQL: [`check_ducklake_prefix_rule`].
#[cfg(feature = "write-postgres")]
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn postgres_applies_the_prefix_rule_of_the_catalog_format(#[case] format: Format) {
    use datafusion_ducklake::{PostgresMetadataProvider, PostgresSingleCatalogMetadataWriter};
    use testcontainers::runners::AsyncRunner;
    use testcontainers_modules::postgres::Postgres;
    let container = Postgres::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
    let temp = TempDir::new().unwrap();
    let writer: Arc<dyn MetadataWriter> = Arc::new(
        PostgresSingleCatalogMetadataWriter::new_with_init(&url)
            .await
            .unwrap(),
    );
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    if matches!(format, Format::V1_0) {
        let pool = sqlx::PgPool::connect(&url).await.unwrap();
        sqlx::query("DELETE FROM ducklake_metadata WHERE key = 'version'")
            .execute(&pool)
            .await
            .unwrap();
    }
    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();
    let provider: Arc<dyn MetadataProvider> =
        Arc::new(PostgresMetadataProvider::new(&url).await.unwrap());
    check_ducklake_prefix_rule(&Backend {
        format,
        writer,
        provider,
    })
    .await;
}

/// MySQL: [`check_ducklake_prefix_rule`].
#[cfg(feature = "write-mysql")]
#[rstest]
#[case::ducklake_1_0(Format::V1_0)]
#[case::ducklake_1_1(Format::V1_1)]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
#[tokio::test(flavor = "multi_thread")]
async fn mysql_applies_the_prefix_rule_of_the_catalog_format(#[case] format: Format) {
    use datafusion_ducklake::{MySqlMetadataProvider, MySqlMetadataWriter};
    use testcontainers::runners::AsyncRunner;
    use testcontainers_modules::mysql::Mysql;
    let container = Mysql::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(3306).await.unwrap();
    let url = format!("mysql://root@127.0.0.1:{port}/test");
    let temp = TempDir::new().unwrap();
    let writer: Arc<dyn MetadataWriter> =
        Arc::new(MySqlMetadataWriter::new_with_init(&url).await.unwrap());
    writer.set_data_path(temp.path().to_str().unwrap()).unwrap();
    if matches!(format, Format::V1_0) {
        let pool = sqlx::MySqlPool::connect(&url).await.unwrap();
        sqlx::query("DELETE FROM ducklake_metadata WHERE `key` = 'version'")
            .execute(&pool)
            .await
            .unwrap();
    }
    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();
    let provider: Arc<dyn MetadataProvider> =
        Arc::new(MySqlMetadataProvider::new(&url).await.unwrap());
    check_ducklake_prefix_rule(&Backend {
        format,
        writer,
        provider,
    })
    .await;
}
