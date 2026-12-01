# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DataFusion-DuckLake is a DataFusion extension that provides read and write access to DuckLake catalogs. DuckLake is an integrated data lake and catalog format that stores:
- **Metadata**: In SQL databases (DuckDB, SQLite, PostgreSQL, MySQL) as structured catalog tables
- **Data**: As Apache Parquet files on disk or object storage (S3, MinIO)

The extension integrates DuckLake with Apache DataFusion by implementing DataFusion's catalog and table provider interfaces.

Reads are supported on all four catalog backends. Writes are feature-gated and implemented for SQLite (`write-sqlite`), PostgreSQL (`write-postgres`), DuckDB (`write-duckdb`) and MySQL (`write-mysql`). Each has a **standard single-catalog** writer (`SqliteMetadataWriter`, `DuckdbMetadataWriter`, `MySqlMetadataWriter`, `PostgresSingleCatalogMetadataWriter`) that produces the spec-compliant layout and supports SQL `CREATE TABLE` + `INSERT INTO`. PostgreSQL additionally has `PostgresMetadataWriter`, the **experimental, library-specific multi-catalog layout** (not part of the DuckLake spec) where tables are created via `DuckLakeTableWriter` and appended to with `INSERT INTO`. See `COMPATIBILITY.md` for the full backend/feature matrix.

## Commands

### Build and Test
```bash
# Build the project
cargo build

# Run all tests
cargo test

# Run a specific test
cargo test test_name

# Build and run the basic query example
cargo run --example basic_query -- <catalog.db> <sql>
```

## Architecture

### Core Components

The codebase follows a layered architecture with clear separation of concerns:

1. **MetadataProvider Layer** (`src/metadata_provider.rs` + per-backend impls)
   - Abstraction for querying DuckLake catalog metadata
   - `MetadataProvider` trait defines interface for listing schemas, tables, columns, and data files
   - Also provides individual lookup methods: `get_schema_by_name()`, `get_table_by_name()`, and `table_exists()`
   - Four feature-gated implementations: `DuckdbMetadataProvider` (`metadata_provider_duckdb.rs`), `SqliteMetadataProvider` (`metadata_provider_sqlite.rs`), `PostgresMetadataProvider` (`metadata_provider_postgres.rs`), `MySqlMetadataProvider` (`metadata_provider_mysql.rs`)
   - Executes SQL queries against standard DuckLake catalog tables (`ducklake_snapshot`, `ducklake_schema`, `ducklake_table`, `ducklake_column`, `ducklake_data_file`, `ducklake_delete_file`, `ducklake_metadata`)
   - Thread-safe: DuckDB uses a single shared connection protected by Mutex; the sqlx-based backends (sqlite/postgres/mysql) use async connection pools
   - Supports delete files: `get_table_files_for_select()` returns data files with associated delete files

2. **DataFusion Integration Layer** (`src/catalog.rs`, `src/schema.rs`, `src/table.rs`)
   - Bridges DuckLake concepts to DataFusion's catalog system
   - `DuckLakeCatalog`: Implements `CatalogProvider`, uses dynamic metadata lookup (queries on every call to `schema()` and `schema_names()`)
   - `DuckLakeSchema`: Implements `SchemaProvider`, uses dynamic metadata lookup (queries on every call to `table()` and `table_names()`)
   - `DuckLakeTable`: Implements `TableProvider`, caches table structure at creation time and reads the
     file list at each scan
   - **No HashMaps**: Catalog and schema providers query metadata on-demand rather than caching

3. **Write Layer** (feature-gated, `write` / `write-sqlite` / `write-postgres` / `write-duckdb` / `write-mysql`)
   - `MetadataWriter` trait (`metadata_writer.rs`) defines catalog mutations; implemented by `SqliteMetadataWriter` (`metadata_writer_sqlite.rs`), `DuckdbMetadataWriter` (`metadata_writer_duckdb.rs`), `MySqlMetadataWriter` (`metadata_writer_mysql.rs`), `PostgresSingleCatalogMetadataWriter` (`metadata_writer_postgres_single.rs`, standard spec layout), and `PostgresMetadataWriter` (`metadata_writer_postgres.rs`, multi-catalog layout)
   - `DuckLakeTableWriter` / `TableWriteSession` (`table_writer.rs`): write Arrow batches to Parquet with configurable compression and row-group sizing
   - `DuckLakeInsertExec` (`insert_exec.rs`): DataFusion execution plan backing `INSERT INTO`. Declares `required_input_distribution() == SinglePartition` so multi-partition inputs are coalesced before writing (guards against silently dropping rows; see `tests/it/insert_partitioning_tests.rs`)
   - A catalog becomes writable via `DuckLakeCatalog::with_writer(provider, writer)`
   - `maintenance.rs`: expire snapshots, clean up superseded files, reclaim orphaned files (Rust API, not SQL DDL)
   - Multi-catalog (PostgreSQL, **experimental & library-specific** — not part of the DuckLake spec, not accepted upstream): `MulticatalogManager` (`multicatalog.rs`) creates/manages many catalogs in one store; `MulticatalogProvider` (`multicatalog_provider.rs`, feature `multicatalog-postgres`) reads them. SQL CTAS is unsupported here (first write of a table goes through `DuckLakeTableWriter`); `INSERT INTO` works once the table exists. PostgreSQL writes no longer require this path — use `PostgresSingleCatalogMetadataWriter` for the spec-compliant layout.

4. **Additional capabilities**
   - `information_schema.rs`: SQL-queryable catalog metadata (snapshots, schemata, tables, columns, files)
   - `catalog_read_memo.rs`: `CatalogReadMemo` (opt-in) keeps a table's scan-time catalog reads (listing,
     inlined deletions, inlined rows) across queries. `memo.bind(provider)` reads the catalog head once per
     query. It returns a `MemoizedMetadataProvider`, which serves those reads while the head stays the same
     and forwards every other call. **This is not DuckLake behavior**: official lists a scan's files in
     every transaction. The memo is correct only because every commit that changes a listing (insert,
     delete, update, merge, rewrite, flush) moves the head. Expire, cleanup and the low-level
     `MetadataWriter` calls after `create_snapshot` do not move it. `scan()` has
     no memo code. Keep it that way, and put memo logic in the wrapper. Forward every new
     `MetadataProvider` method in `MemoizedMetadataProvider` too. Otherwise the memo runs the trait
     default without notice. A unit test checks this
   - `delete_memo.rs`: `DuckLakeReadOptions` (opt-in) lets a table keep the delete positions its scans read.
     A delete file never changes after it is written, so this memo needs no catalog check
   - `table_functions.rs`: `ducklake_snapshots()`, `ducklake_table_info()`, `ducklake_list_files()`, `ducklake_table_changes()`, `ducklake_table_deletions()`, `ducklake_table_insertions()`; registered via `register_ducklake_functions()`
   - `row_id.rs`: DuckLake row lineage (`rowid` virtual column), opt-in via `DuckLakeCatalog::with_row_lineage(true)`
   - `encryption.rs`: Parquet Modular Encryption (PME) reads (feature `encryption`)
   - `column_rename.rs`: reads Parquet files whose physical column names predate a rename
   - `table_changes.rs` / `table_deletions.rs`: change-data-capture between snapshots
   - `keyed_mutation.rs`: delete / update / upsert by key from a staged batch, and
     `delete_positions` / `delete_rowids` / `update_rowids`, over Parquet and inlined rows alike
   - `rowid_lookup.rs`: find rows by `rowid` (inlined, positional, or embedded row ids)
   - `change_detection.rs`: whether a table's rows changed between snapshots (the `changes_made`
     ledger, falling back to the change feed for flush and compaction snapshots)
   - `fork.rs`: fork a table into another catalog of a multi-catalog PostgreSQL store
   - physical row positions (used by rowid and delete filtering) come from the parquet
     reader's `row_number` virtual column — see `row_id.rs::positional_table_schema` and
     `docs/physical-row-positions.md`

5. **Path Resolution** (`src/path_resolver.rs`)
   - Centralized utilities for parsing object store URLs and resolving hierarchical paths
   - `parse_object_store_url()`: Parses S3, file://, or local paths into ObjectStoreUrl and path components
   - `resolve_path()`: Resolves relative or absolute paths in the catalog hierarchy
   - `PathResolver`: Maintains base URL and path for hierarchical resolution (catalog -> schema -> table -> file)
   - Handles S3, MinIO, and local filesystem paths uniformly

6. **Open-Time Scan and Delete Filtering** (`src/field_id_adapter.rs`, `src/lazy_delete_filter.rs`, `src/row_lineage.rs`, `src/open_time_filter_barrier.rs`)
   - `FieldIdExprAdapterFactory`: binds each file's columns by field id as the parquet opener opens it, so planning reads no footer
   - `LazyDeleteFilterExec`: Merge-On-Read deletes over a multi-file scan; reads a file's delete set when the scan first returns its rows, reading the next files' sets ahead
   - `RowLineageExec`: `rowid` per file (embedded row id, else `row_id_start` + position)
   - `OpenTimeFilterBarrierExec`: keeps a filter above the scan unless the reader is guaranteed to apply it in every file
   - Delete files contain `(file_path: VARCHAR, pos: INT64)` schema
   - `DeleteFilterExec` (`src/delete_filter.rs`, one file, positions read at planning) remains for the UPDATE source scan and name-mapped partial files

7. **Type Mapping** (`src/types.rs`)
   - Converts DuckLake type strings to Arrow DataTypes
   - Handles basic types (integers, floats, strings, dates, timestamps)
   - Supports decimals with precision/scale parsing
   - Maps nested types (lists, structs, maps) recursively
   - `build_arrow_schema()` constructs Arrow schemas from DuckLake column metadata

### Dynamic Metadata Lookup

The catalog uses a **pure dynamic lookup** approach with no caching at the catalog/schema level:

- **DuckLakeCatalog** (`catalog.rs`):
  - `schema_names()`: Queries `list_schemas()` on every call
  - `schema()`: Queries `get_schema_by_name()` on every call
  - `new()`: O(1) - only fetches snapshot ID and data_path

- **DuckLakeSchema** (`schema.rs`):
  - `table_names()`: Queries `list_tables()` on every call
  - `table()`: Queries `get_table_by_name()` on every call
  - `table_exist()`: Queries `table_exists()` on every call
  - `new()`: O(1) - just stores IDs and paths

- **DuckLakeTable** (`table.rs`):
  - Caches table structure at creation time, which query planning needs
  - Reads the file list at each scan, unless its provider is bound to a `CatalogReadMemo`

**Benefits**:
- O(1) memory usage regardless of catalog size
- Fast catalog startup (no upfront schema/table listing)
- Always fresh metadata (no stale cache issues)
- Simple implementation (no cache invalidation logic)

**Trade-offs**:
- Small query overhead per metadata lookup (acceptable for typical catalog sizes)
- `CatalogReadMemo` (`catalog_read_memo.rs`) is an optional wrapper that keeps a table's scan-time
  reads across queries. Catalog and schema lookups have no caching layer

### Data Flow

When querying a DuckLake table:
1. User creates a `SessionContext` with a `RuntimeEnv` and registers a `DuckLakeCatalog`
2. User registers required object stores (S3, MinIO, etc.) with the `RuntimeEnv`
3. SQL query references table as `catalog.schema.table`
4. DataFusion resolves path: catalog -> schema -> table (queries metadata on-demand)
5. `DuckLakeTable` reads table structure from the metadata provider at creation, and the data files at each scan
6. Paths are resolved hierarchically using `path_resolver` utilities:
   - Global `data_path` from `ducklake_metadata` table
   - Schema path (relative to `data_path` or absolute)
   - Table path (relative to schema path or absolute)
   - File paths (relative to table path or absolute)
7. `DuckLakeTable` resolves file paths to ObjectStoreUrl and relative paths
8. For each file, check if delete file exists (from metadata join)
9. Files are grouped by read layout (with/without deletes, rowid, name mapping); each group is one scan, its files bound by field id as they open
10. A positional scan carries each row's position and its file's id; `LazyDeleteFilterExec` and `RowLineageExec` apply deletes and `rowid` per file
11. All execution plans are combined with `UnionExec` if multiple plans exist
12. DataFusion scans Parquet files using registered object stores
13. Delete sets are read when the scan reaches their data file, not at planning

### Path Resolution Hierarchy

DuckLake supports hierarchical path resolution with relative and absolute paths:
- **data_path** (from `ducklake_metadata` table): Root path for all data
- **schema.path**: May be relative to `data_path` or absolute
- **table.path**: May be relative to resolved schema path or absolute
- **file.path**: May be relative to resolved table path or absolute

See `path_resolver.rs` for centralized path resolution logic, particularly:
- `parse_object_store_url()`: Converts paths to ObjectStoreUrl + key path
- `resolve_path()`: Handles relative/absolute path resolution
- `PathResolver`: Hierarchical resolver with `child_resolver()` for multi-level paths

### Object Store Registration

Object stores must be registered with DataFusion's `RuntimeEnv` before querying:
- **Local filesystem**: Automatically available via DataFusion's default object store
- **S3/MinIO**: Must be explicitly registered using `AmazonS3Builder` and `RuntimeEnv::register_object_store()`
- Object stores are registered per-bucket (S3) or globally (local filesystem)
- See `examples/basic_query.rs` for S3/MinIO configuration examples

The `DuckLakeTable` provider handles URL resolution by:
- Using `path_resolver::resolve_path()` to resolve file paths hierarchically
- Passing resolved absolute paths to DataFusion's `PartitionedFile`
- Leveraging the `ObjectStoreUrl` from catalog initialization for all file operations

## Key Implementation Details

### Snapshot Isolation
- DuckLake uses snapshot IDs for temporal consistency
- `new()` and `with_writer()` catalogs read the latest snapshot at each lookup; `with_snapshot()` and `with_snapshot_at()` stay fixed
- Tables and schemas are filtered by snapshot validity ranges

### Parquet File Scanning
- Uses DataFusion's `FileScanConfigBuilder` and `ParquetFormat`
- Files are organized into `FileGroup` for parallel scanning
- **Footer Size Optimization**: Parquet footer sizes stored in metadata and passed via `with_metadata_size_hint()`
  - Reduces I/O from 2 reads to 1 read per file (especially beneficial for S3/MinIO)
  - Applied to both data files and delete files
- One scan per read layout; files are bound by field id at open, so planning reads no data or delete file
  (except name-mapped partial files read below `partial_max`, which keep a per-file read)
- Per-row nodes (`LazyDeleteFilterExec`, `RowLineageExec`, `SnapshotFilterExec`) decline repartitioning below them, so a `LIMIT` stops early; their scan is split into file groups instead

### Delete File Implementation
- **Delete files** contain row positions to exclude: `(file_path: VARCHAR, pos: INT64)`
- Metadata join in `SQL_GET_DATA_FILES` associates delete files with data files
- `LazyDeleteFilterExec` filters rows by physical position, reading each delete set lazily (fresh delete-file scan per attempt)
- At the current snapshot, `count(*)` is answered from catalog counts (`record_count` − `delete_count` − inlined), reading no delete file
- Handles edge cases: empty batches, all rows deleted, missing delete file (fails when rows are read)
- See `lazy_delete_filter.rs`, `docs/physical-row-positions.md` and `tests/it/open_time_field_id_tests.rs`

### Filter Pushdown
- Implements `supports_filters_pushdown()` returning `Inexact` for all filters
- Allows DataFusion to push filters to Parquet for:
  - Row group pruning via statistics
  - Page-level filtering with late materialization
  - Bloom filter lookups (if available)
- Marks filters as `Inexact` because delete filtering happens after Parquet scan
- A filter kept above the scan is reapplied after the delete filter; one pushed below it removes the
  same rows either way, since deletes are keyed by physical row position

### Type System

- DuckLake types are stored as strings in catalog
- Type mapping handles SQL type aliases (e.g., "bigint" -> Int64,
  "text" -> Utf8)
- Geometry types are mapped to Binary (WKB format)
- Nested types (lists, structs, maps) are supported, including inlining; their
  statistics do not prune files
- Inlined writers preserve DuckLake encodings. SQLite uses text for temporal values;
  PostgreSQL uses text for dates, timestamps, and `UInt64`. See `COMPATIBILITY.md`.
- `MetadataWriter::set_inlined_index_columns()` declares optional physical indexes.
  Creating indexes never changes existing column types.

## Development Notes

### Testing with MinIO
The example in `examples/basic_query.rs` shows object store registration for MinIO:
```rust
let runtime = Arc::new(RuntimeEnv::default());
let s3: Arc<dyn ObjectStore> = Arc::new(
    AmazonS3Builder::new()
        .with_endpoint("http://localhost:9000")
        .with_bucket_name("ducklake-data")
        .with_access_key_id("minioadmin")
        .with_secret_access_key("minioadmin")
        .with_region("us-west-2")
        .with_allow_http(true)
        .build()?,
);
runtime.register_object_store(&Url::parse("s3://ducklake-data/")?, s3);
```

### Current Limitations

- Non-empty `CREATE TABLE AS SELECT` through `SessionContext::sql` is rejected before publishing
  metadata; run it through `execute_ducklake_sql`.
- Writes, including SQL `UPDATE` and `DELETE`, are supported on SQLite, DuckDB, MySQL and
  PostgreSQL; the single-catalog PostgreSQL writer supports neither `UPDATE` nor `DELETE`
  (see `COMPATIBILITY.md`)
- No SQL `AS OF` syntax; use `DuckLakeCatalog::with_snapshot`,
  `DuckLakeCatalog::with_snapshot_at`, or `ducklake_table_at` for snapshot selection
- Nested types (lists, structs, maps) are not pruned by statistics (see `COMPATIBILITY.md`)
- Partitioning (`identity` + temporal `year`/`month`/`day`/`hour`) is supported: read + pruning on
  all backends, and partitioned writes on every writable backend, declared via
  `set_partition_spec`/`reset_partition_spec` or the `ALTER TABLE … SET/RESET PARTITIONED BY` SQL
  hook `execute_ducklake_sql`. `bucket(N)` is tolerated on read but not pruned or produced (a
  partitioned write to a `bucket` spec is refused rather than silently unpartitioned).
  Every write path honours the spec: SQL `INSERT`, the low-level `write_rows`/`write_table`/
  `append_table`, the streaming `begin_write` session (one open file per partition, capped by
  `max_open_partitions`), compaction (merges only within a partition, preserving each output's
  generation), and promote (`register_existing_data_file`, which carries caller-supplied values —
  see its docs for the contract; its plural sibling `register_existing_data_files` promotes N
  files in one commit and can establish the spec on that same snapshot). `enforce_partition_fence`
  guards every commit path, so a file can never land inconsistent with the table's live spec.
  See `src/partition.rs`.
  An `UPDATE` of a partitioned table writes one file per partition and commits them with its
  deletions in one snapshot (`finish_with_deletes`). `begin_write_to_path`, which writes one
  caller-determined file, refuses a partitioned table with a typed error.
- DuckDB-encrypted (non-PME) Parquet files are not supported
- Inlined rows participate in scans, `COUNT(*)`, mutations, `rowid` and change feeds; see
  `COMPATIBILITY.md` for the remaining differences from official DuckLake.
- One `data_inlining_row_limit` governs every write path: stored table > schema >
  catalog-wide setting > the writer's limit (`with_write_options` / `with_data_inlining_row_limit`)
  > `10`.
- Catalog and schema lookups are dynamic. Only a table's scan-time reads can be kept, through the
  opt-in `CatalogReadMemo` wrapper, which is not DuckLake behavior (see `COMPATIBILITY.md`)

### Testing
The project includes comprehensive tests (`tests/it/`, ~125 integration modules plus unit
tests in `src/`). Many are feature-gated — e.g. write tests need `write-sqlite`, and
the postgres/mysql provider and multicatalog tests require Docker (`testcontainers`).

The integration tests are a **single binary**, `tests/it/main.rs`, with one module per
file rather than one `tests/*.rs` target each (`autotests = false` plus an explicit
`[[test]] name = "it"`). Cargo links one binary per test target, and with
`duckdb-bundled` enabled each statically linked its own copy of DuckDB, so ~50
targets meant several GB of linker output per build. Practical consequences: a test's
name now carries its module as a prefix (`write_tests::test_append_semantics`), so
substring filters still work; and targeting one former file is
`cargo test --test it <module>::` rather than `--test <file>`.

Representative groups:
- **Reads & deletes**: `delete_filter_tests.rs`, `missing_delete_file_tests.rs`, `table_tests.rs`, `row_count_tests.rs`
- **Writes**: `write_tests.rs`, `sql_write_tests.rs`, `concurrent_write_tests.rs`, `insert_partitioning_tests.rs`, `postgres_single_catalog_write_tests.rs`
- **Backends**: `sqlite_metadata_provider_test.rs`, `postgres_metadata_provider_test.rs`, `mysql_metadata_provider_test.rs`, `hybrid_asyncdb.rs`
- **Multicatalog**: `multicatalog_provider_tests.rs`, `multicatalog_postgres_tests.rs`, `multicatalog_hardening_tests.rs`
- **Capabilities**: `information_schema_test.rs`, `catalog_read_memo_tests.rs`, `row_id_tests.rs`, `rowid_physical_position_tests.rs`, `renamed_columns_tests.rs`, `table_changes_tests.rs`, `encryption_tests.rs`, `maintenance_sqlite_tests.rs`
- **Concurrency & object store**: `concurrent_tests.rs`, `object_store_integration_test.rs`
- **SQL logic tests**: `sqllogictest_runner.rs` driving `tests/sqllogictests/`
- **Test data generation**: helpers in `tests/it/common/mod.rs` — each test builds its own
  DuckLake catalog in a temp directory on the fly; no external shell scripts required

Run tests with:
```bash
cargo test --features duckdb-bundled   # Most fixtures are built by DuckDB, so they need this
                                       # postgres/mysql/multicatalog tests also need Docker
cargo test delete_filter      # Delete file tests only
cargo test concurrent         # Concurrency tests only
cargo test --ignored          # Performance benchmarks
cargo test --test it foo::     # One former test file, by module prefix
```

### Catalog format and migration

Read `docs/catalog-format-and-migration.md` before changing a catalog table, adding a migration
or raising the DuckDB pin. The rules that matter most:

- A catalog has two version numbers. `version` is official's **DuckLake format** (`1.0`, `1.1`):
  the shape of the spec tables. `datafusion_ducklake_version` is **this crate's layout
  version**: which of our own migrations the catalog has had. Both are in
  `src/catalog_version.rs`.
- Writers follow the catalog's format, as official does, and never change it on their own. No
  `version` row means `1.0`. A new catalog is created in `DUCKLAKE_FORMAT` and records it,
  unless `new_with_init_format` names another of `WRITABLE_DUCKLAKE_FORMATS`.
- `migrate` raises the layout version only. Converting a catalog to a newer DuckLake format is
  the separate opt-in `migrate_to_ducklake_format`, which reproduces official's migration.
- A format is all or nothing: a catalog records `version = X` only when every table, column and
  name of format `X` is in place, and the readers already read everything official can store
  under `X`.
- We choose when to adopt a format and which of its features to build. We do not choose a
  different shape for the spec tables.
- A migration loads no DuckDB extension: the bundled engine has no `icu`, and a statement that
  needs it downloads it.
- The multicatalog layout has no 1.0 form: its `migrate` also brings it to the newest format's
  shape.

### CHANGELOG entries

Keep `CHANGELOG.md` short. One entry is one line — the user-visible change plus its issue
refs, wrapping at the file's ~95-column width. Two lines is the ceiling.

- No mechanism, no root-cause narrative, no "why this was quiet", no code blocks. That
  belongs in the PR body and the commit message, which is where it is already written.
- A **BREAKING** entry may add one sentence naming the migration (what to change, and
  whether a catalog or data migration is needed) — not a rationale for the design.
- Open questions and maintainer decisions do not go here. File an issue.
- Group entries under `Added` / `Changed` / `Fixed` as now. Several entries from one PR are
  fine when each is a distinct user-visible fact; don't restate the same fact per surface.

A reader scans a changelog to find whether a release affects them. Anything they cannot act
on makes that slower.
