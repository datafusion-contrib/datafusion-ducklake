# DataFusion-DuckLake

[![crates.io](https://img.shields.io/crates/v/datafusion-ducklake.svg)](https://crates.io/crates/datafusion-ducklake)
[![docs.rs](https://img.shields.io/docsrs/datafusion-ducklake)](https://docs.rs/datafusion-ducklake)
[![CI](https://github.com/datafusion-contrib/datafusion-ducklake/actions/workflows/ci.yml/badge.svg)](https://github.com/datafusion-contrib/datafusion-ducklake/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Discord](https://img.shields.io/badge/Discord-DataFusion%2BDuckLake-5865F2?logo=discord&logoColor=white)](https://discord.com/channels/885562378132000778/1492192627666321452)

A [DataFusion](https://datafusion.apache.org/) extension for reading and writing
[DuckLake](https://ducklake.select) catalogs. DuckLake is an integrated data lake and
catalog format that stores metadata in a SQL database and data as Parquet files on disk
or object storage.

The goal of this project is to make DuckLake a first-class, Arrow-native lakehouse
format inside DataFusion.

This project is maintained by [Hotdata](https://www.hotdata.dev) with support from the
community.

- 📖 **API docs:** <https://docs.rs/datafusion-ducklake>
- 🧩 **Feature & backend support:** [COMPATIBILITY.md](COMPATIBILITY.md)
- 💬 **Project chat:** [DataFusion+DuckLake Discord](https://discord.com/channels/885562378132000778/1492192627666321452)
- 🧡 **Meet the team:** [Hotdata Discord](https://discord.gg/cdHczfxxBc)

---

## Quick start

This example creates a catalog in a local SQLite file, writes a table and reads it back.
It needs no database server and no object store.

```bash
cargo add datafusion-ducklake --features write-sqlite
cargo add datafusion@56
cargo add tokio --features macros,rt-multi-thread
```

```rust,ignore
use datafusion::prelude::*;
use datafusion_ducklake::metadata_writer::MetadataWriter; // set_data_path
use datafusion_ducklake::{DuckLakeCatalog, SqliteMetadataProvider, SqliteMetadataWriter};
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The catalog is one SQLite file. The data files go in a directory next to it.
    std::fs::create_dir_all("lake/data")?;
    let url = "sqlite:lake/catalog.db?mode=rwc";
    let writer = SqliteMetadataWriter::new_with_init(url).await?;
    writer.set_data_path(std::fs::canonicalize("lake/data")?.to_str().unwrap())?;

    // SQL planning requires the target schema to exist
    let snapshot = writer.create_snapshot()?;
    writer.get_or_create_schema("main", None, snapshot)?;

    let provider = SqliteMetadataProvider::new(url).await?;
    let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer))?;
    let ctx = SessionContext::new();
    DuckLakeCatalog::register(&ctx, "ducklake", catalog);

    ctx.sql("CREATE TABLE ducklake.main.events (id BIGINT, name VARCHAR)").await?.collect().await?;
    ctx.sql("INSERT INTO ducklake.main.events VALUES (1, 'a'), (2, 'b')").await?.collect().await?;
    ctx.sql("SELECT * FROM ducklake.main.events").await?.show().await?;
    Ok(())
}
```

SQLite suits local and single-process use. For a catalog that several writers share, use
PostgreSQL.

## Backends and feature flags

The default build reads SQLite catalogs. Every other backend, and all write support, is a
feature flag:

| Backend    | Read                | Write            |
| ---------- | ------------------- | ---------------- |
| SQLite     | `metadata-sqlite` (default) | `write-sqlite`   |
| DuckDB     | `duckdb-bundled`    | `write-duckdb`   |
| PostgreSQL | `metadata-postgres` | `write-postgres` |
| MySQL      | `metadata-mysql`    | `write-mysql`    |

- `duckdb-bundled` compiles DuckDB from source. It is the slowest dependency to build, so it
  is not a default.
- The PostgreSQL features do not select a TLS provider. For TLS, also enable one of
  `tls-native-tls`, `tls-rustls-aws-lc-rs` or `tls-rustls-ring`.
- This crate does not re-export `datafusion`, `object_store` or `sqlx`. Add the ones your
  code uses to your `[dependencies]`.

See the [full feature list](COMPATIBILITY.md#feature-flags).

---

## Reading a catalog

Register a `DuckLakeCatalog` with a `SessionContext` and query it as `catalog.schema.table`.
This example reads a PostgreSQL catalog whose data files are in S3 or MinIO:

```rust,ignore
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::prelude::*;
use datafusion_ducklake::{DuckLakeCatalog, PostgresMetadataProvider};
use object_store::ObjectStore;
use object_store::aws::AmazonS3Builder;
use std::sync::Arc;
use url::Url;

// (inside an async fn)
let provider = PostgresMetadataProvider::new("postgresql://user:pass@localhost:5432/db").await?;

// Register an object store for data that is not on the local filesystem
let runtime = Arc::new(RuntimeEnv::default());
let s3: Arc<dyn ObjectStore> = Arc::new(
    AmazonS3Builder::new()
        .with_endpoint("http://localhost:9000") // MinIO endpoint
        .with_bucket_name("ducklake-data")
        .with_access_key_id("minioadmin")
        .with_secret_access_key("minioadmin")
        .with_region("us-west-2") // any region works for MinIO
        .with_allow_http(true)    // required for http:// endpoints
        .build()?,
);
runtime.register_object_store(&Url::parse("s3://ducklake-data/")?, s3);

let catalog = DuckLakeCatalog::new(provider)?;
let ctx = SessionContext::new_with_config_rt(
    SessionConfig::new().with_default_catalog_and_schema("ducklake", "main"),
    runtime,
);
DuckLakeCatalog::register(&ctx, "ducklake", catalog);

ctx.sql("SELECT * FROM ducklake.main.my_table").await?.show().await?;
```

- **Object stores:** the local filesystem works without setup. For S3 or MinIO, enable
  `object_store/aws` in your own crate. Any other `object_store` backend works when it is
  registered under the catalog's `data_path` scheme (`gs://`, `az://`, ...).
- **Snapshots:** `DuckLakeCatalog::new` reads the latest snapshot. `with_snapshot` and
  `with_snapshot_at` read a fixed one, and `ducklake_table_at` selects one per query.
  DataFusion has no `AS OF` syntax.
- **Try it:** [`examples/basic_query.rs`](examples/basic_query.rs) runs one query against a
  DuckDB, SQLite, PostgreSQL or MySQL catalog:

  ```bash
  cargo run --example basic_query --features metadata-postgres -- \
    "postgresql://user:password@localhost:5432/database" "SELECT * FROM main.users"
  ```

---

## Writing a catalog

Each backend has a writer for the standard DuckLake layout: `SqliteMetadataWriter`,
`DuckdbMetadataWriter`, `MySqlMetadataWriter` and `PostgresSingleCatalogMetadataWriter`.
Open one as the [quick start](#quick-start) does, then use SQL:

- `CREATE TABLE` and `INSERT INTO` run through `SessionContext::sql`.
- `UPDATE` and `DELETE` work on every writer except `PostgresSingleCatalogMetadataWriter`.
- `CREATE TABLE … AS SELECT`, `ALTER TABLE … SET PARTITIONED BY` and
  `ALTER TABLE … SET SORTED BY` run through `execute_ducklake_sql`:

  ```rust,ignore
  use datafusion_ducklake::execute_ducklake_sql;

  execute_ducklake_sql(&ctx, &catalog,
      "CREATE TABLE ducklake.main.recent AS SELECT * FROM ducklake.main.events WHERE id > 100",
  ).await?;
  ```

For writes from Rust, `DuckLakeTableWriter` writes Arrow batches to Parquet, with options
for compression and row-group size. `DuckLakeTable::keyed_mutation` deletes, updates and
upserts rows by key.

A write of at most `data_inlining_row_limit` rows (default `10`, as in official DuckLake) is
stored in the catalog, not in Parquet. Set the limit to `0` to write every insert to
Parquet. See [inlined storage](COMPATIBILITY.md#inlined-physical-storage).

### Partitioning

```rust,ignore
execute_ducklake_sql(&ctx, &catalog,
    "ALTER TABLE ducklake.main.sales SET PARTITIONED BY (region, year(sale_date))",
).await?;
```

Declare the partitioning before you load data. Writes then produce one Parquet file per
partition value, and reads skip the files that cannot match a filter. The transforms are
`identity`, `year`, `month`, `day` and `hour`. Only `identity` and `year` prune files today.
`RESET PARTITIONED BY` turns partitioning off.

### Sort order

```rust,ignore
execute_ducklake_sql(&ctx, &catalog,
    "ALTER TABLE ducklake.main.sales SET SORTED BY (sale_date DESC NULLS LAST)",
).await?;
```

Inserts and compaction then sort the rows inside each file, so file statistics stay tight
and range filters skip more files. `UPDATE` rewrites are not sorted, as in official
DuckLake. `RESET SORTED BY` turns sorting off.

---

## Multi-catalog (PostgreSQL, experimental)

One PostgreSQL database can hold many independent DuckLake catalogs, for example one per
tenant.

> ⚠️ **Experimental and library-specific.** This layout is **not part of the DuckLake
> specification**. Only this crate can read these catalogs, and the API and layout may
> change. For a standard PostgreSQL catalog, use `PostgresSingleCatalogMetadataWriter`.

- **Manage** catalogs with `initialize_multicatalog_schema` and `MulticatalogManager`
  (feature `write-postgres`).
- **Write** with `PostgresMetadataWriter`. The first write of a table goes through
  `DuckLakeTableWriter`, because this layout has no SQL `CREATE TABLE`. After that,
  `INSERT INTO` works.
- **Read** one catalog with `MulticatalogProvider::with_pool(pool, "name")` (feature
  `multicatalog-postgres`).

[`examples/multicatalog_write.rs`](examples/multicatalog_write.rs) shows the full sequence.

---

## Maintenance

The `maintenance` module expires old snapshots, deletes superseded files and reclaims
orphaned files. See [`examples/maintenance_demo.rs`](examples/maintenance_demo.rs) and
[`examples/orphan_cleanup_demo.rs`](examples/orphan_cleanup_demo.rs).

Two operations on `DuckLakeTable` rewrite data files without changing the table's rows:

- `merge_adjacent_files` combines small files into larger ones. Time travel and change
  feeds still work on the merged rows.
- `rewrite_data_files` rewrites a file when most of its rows are deleted (default
  threshold `0.95`), and drops the deleted rows.

Each commits in one snapshot and can run during concurrent appends. `cleanup_old_files`
deletes the replaced files later. See
[`examples/compaction_demo.rs`](examples/compaction_demo.rs).

---

## More features

- **Table functions:** `register_ducklake_functions` adds `ducklake_snapshots()`,
  `ducklake_table_info()`, `ducklake_list_files()` and `ducklake_table_at()`.
- **Change feeds:** `ducklake_table_changes()`, `ducklake_table_insertions()` and
  `ducklake_table_deletions()` return the rows that changed between two snapshots.
- **`information_schema`:** snapshots, schemas, tables, views, columns, files, comments and
  tags.
- **Row lineage:** `DuckLakeCatalog::with_row_lineage(true)` adds a `rowid` column that
  identifies a row. Compaction keeps each row's `rowid`.
- **Encryption:** the `encryption` feature reads files written with Parquet Modular
  Encryption.
- **Cached reads:** `CatalogReadMemo` and `DuckLakeReadOptions` let a caller that keeps
  tables across queries reuse catalog and delete-file reads. Both are off by default, and
  the first is not DuckLake behavior. Read
  [its limits](COMPATIBILITY.md#limitations) before you use it.

---

## Compatibility

[COMPATIBILITY.md](COMPATIBILITY.md) has the full matrix of backends, types, capabilities
and limitations. The main points:

- Official DuckDB can attach and write a catalog that the DuckDB, SQLite, MySQL or
  single-catalog PostgreSQL writer creates.
- New catalogs have the DuckLake 1.1 format. Existing catalogs keep their format.
- A writer never migrates a catalog when it opens it. A catalog that an earlier release
  created must be migrated once before this release writes it. See
  [catalog migration](COMPATIBILITY.md#catalog-layout-version-and-migration).
- Writers refuse a catalog that official DuckDB created. Readers accept it.
- Rows that DuckDB inlined in the catalog are read on every backend.

---

## Running the tests

Most test fixtures are built with a bundled DuckDB. A bare `cargo test` therefore compiles
only a small part of the suite:

```bash
cargo test --features duckdb-bundled            # the suite as CI runs it, minus Docker
cargo test --features "duckdb-bundled write-sqlite metadata-postgres metadata-mysql"
```

The PostgreSQL, MySQL and multi-catalog suites need Docker (via `testcontainers`).
`--all-features` enables `skip-tests-with-docker`, which *ignores* those suites. A green
`--all-features` run does not show that they passed.

## Project status

This project is in alpha and evolving alongside DataFusion and DuckLake. APIs may change
as core abstractions are refined. See [CHANGELOG.md](CHANGELOG.md) for release history.
Feedback, issues, and contributions are welcome.
