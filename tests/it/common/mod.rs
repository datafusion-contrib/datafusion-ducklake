#![cfg(feature = "metadata-duckdb")]
//! Common test utilities for integration tests
//!
//! This module provides helper functions to generate DuckLake catalogs
//! for testing purposes. Each function creates a persistent DuckDB database
//! file with DuckLake extension, populates it with test data, and returns
//! the path for use with DuckdbMetadataProvider.

#![allow(dead_code)]

pub mod s3;

use anyhow::Result;
use std::collections::HashSet;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

/// Extensions this process has already installed. The mutex also serializes the
/// `INSTALL` itself, so only one thread ever writes the extension directory.
static INSTALLED_EXTENSIONS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

/// Install DuckDB extension `name` at most once per process, serialized across threads.
///
/// `INSTALL` writes into the shared `~/.duckdb/extensions/<version>/<platform>/`
/// directory that every connection in this binary reads. The integration tests are a
/// single binary (see `main.rs`) whose tests run as parallel threads, so two threads
/// installing at the same time race on the same files — observed in CI as
/// `IO Error: Could not remove file ".../parquet.duckdb_extension": No such file or
/// directory`. Serializing here removes the race while still downloading once.
///
/// `LOAD` stays per-connection: it is cheap, reads the already-installed file, and
/// every connection needs its own.
pub fn ensure_extension_installed(name: &str) {
    let installed = INSTALLED_EXTENSIONS.get_or_init(|| Mutex::new(HashSet::new()));
    let mut installed = installed.lock().expect("extension-install lock poisoned");
    if installed.contains(name) {
        return;
    }
    let conn = duckdb::Connection::open_in_memory().expect("open in-memory duckdb");
    conn.execute(&format!("INSTALL {name};"), [])
        .unwrap_or_else(|e| panic!("install {name} extension: {e}"));
    installed.insert(name.to_string());
}

/// Install the `ducklake` and `parquet` extensions once per process.
///
/// Pre-installing parquet avoids races when several tests trigger DuckDB's
/// auto-install simultaneously (observed on macOS CI).
pub fn ensure_ducklake_installed() {
    ensure_extension_installed("ducklake");
    ensure_extension_installed("parquet");
}

pub fn attach_catalog_without_inlining(
    connection: &duckdb::Connection,
    path: &Path,
    catalog: &str,
) -> duckdb::Result<()> {
    connection.execute(
        &format!(
            "ATTACH 'ducklake:{}' AS {catalog} (DATA_INLINING_ROW_LIMIT 0);",
            path.display()
        ),
        [],
    )?;
    Ok(())
}

/// Creates a catalog with a simple table (no deletes)
///
/// Table schema:
/// - users (id INT, name VARCHAR, email VARCHAR)
/// - 4 rows: Alice, Bob, Charlie, Diana
///
/// # Example
///
/// ```
/// use tempfile::TempDir;
/// let temp_dir = TempDir::new()?;
/// let catalog_path = temp_dir.path().join("no_deletes.ducklake");
/// create_catalog_no_deletes(&catalog_path)?;
/// ```
pub fn create_catalog_no_deletes(catalog_path: &Path) -> Result<()> {
    // Use in-memory database to avoid file locking issues
    let conn = duckdb::Connection::open_in_memory()?;

    ensure_ducklake_installed();
    conn.execute("LOAD ducklake;", [])?;

    attach_catalog_without_inlining(&conn, catalog_path, "test_catalog")?;

    conn.execute(
        "CREATE TABLE test_catalog.users (
            id INT,
            name VARCHAR,
            email VARCHAR
        );",
        [],
    )?;

    conn.execute(
        "INSERT INTO test_catalog.users VALUES
            (1, 'Alice', 'alice@example.com'),
            (2, 'Bob', 'bob@example.com'),
            (3, 'Charlie', 'charlie@example.com'),
            (4, 'Diana', 'diana@example.com');",
        [],
    )?;

    Ok(())
}

/// Creates a catalog with DELETE operations
///
/// Table schema:
/// - products (id INT, name VARCHAR, price DECIMAL(10,2), in_stock BOOLEAN)
/// - 5 rows inserted, 2 deleted (ids 2 and 4)
/// - Final result: 3 rows (ids 1, 3, 5)
///
/// This catalog demonstrates delete file functionality where some rows
/// are marked as deleted via DuckLake's delete files.
pub fn create_catalog_with_deletes(catalog_path: &Path) -> Result<()> {
    // Use in-memory database to avoid file locking issues
    let conn = duckdb::Connection::open_in_memory()?;

    ensure_ducklake_installed();
    conn.execute("LOAD ducklake;", [])?;

    attach_catalog_without_inlining(&conn, catalog_path, "test_catalog")?;

    conn.execute(
        "CREATE TABLE test_catalog.products (
            id INT,
            name VARCHAR,
            price DECIMAL(10,2),
            in_stock BOOLEAN
        );",
        [],
    )?;

    conn.execute(
        "INSERT INTO test_catalog.products VALUES
            (1, 'Laptop', 999.99, true),
            (2, 'Mouse', 25.50, true),
            (3, 'Keyboard', 75.00, true),
            (4, 'Monitor', 299.99, false),
            (5, 'Webcam', 89.99, true);",
        [],
    )?;

    // Create delete files
    conn.execute("DELETE FROM test_catalog.products WHERE id = 2;", [])?;
    conn.execute("DELETE FROM test_catalog.products WHERE id = 4;", [])?;

    Ok(())
}

/// Creates a catalog with UPDATE operations
///
/// Table schema:
/// - inventory (id INT, product_name VARCHAR, quantity INT, last_updated TIMESTAMP)
/// - 3 rows inserted, 2 updated (ids 1 and 3)
/// - Updates create delete files for old versions
///
/// This demonstrates the MOR (Merge-On-Read) pattern where UPDATEs
/// create delete files for old row versions.
pub fn create_catalog_with_updates(catalog_path: &Path) -> Result<()> {
    // Use in-memory database to avoid file locking issues
    let conn = duckdb::Connection::open_in_memory()?;

    ensure_ducklake_installed();
    conn.execute("LOAD ducklake;", [])?;

    attach_catalog_without_inlining(&conn, catalog_path, "test_catalog")?;

    conn.execute(
        "CREATE TABLE test_catalog.inventory (
            id INT,
            product_name VARCHAR,
            quantity INT,
            last_updated TIMESTAMP
        );",
        [],
    )?;

    conn.execute(
        "INSERT INTO test_catalog.inventory VALUES
            (1, 'Widget A', 100, '2024-01-01 10:00:00'),
            (2, 'Widget B', 200, '2024-01-01 10:00:00'),
            (3, 'Widget C', 150, '2024-01-01 10:00:00');",
        [],
    )?;

    // Create delete files via updates
    conn.execute(
        "UPDATE test_catalog.inventory
         SET quantity = 120, last_updated = '2024-01-02 15:30:00'
         WHERE id = 1;",
        [],
    )?;

    conn.execute(
        "UPDATE test_catalog.inventory
         SET quantity = 180, last_updated = '2024-01-02 16:00:00'
         WHERE id = 3;",
        [],
    )?;

    Ok(())
}

/// Creates a catalog for filter pushdown correctness testing
///
/// Table schema:
/// - items (id INT, value VARCHAR)
/// - 5 rows: [1,2,3,4,5]
/// - Row with id=3 deleted
///
/// This tests that WHERE filters are applied AFTER delete filtering,
/// ensuring correct query semantics.
pub fn create_catalog_filter_pushdown(catalog_path: &Path) -> Result<()> {
    // Use in-memory database to avoid file locking issues
    let conn = duckdb::Connection::open_in_memory()?;

    ensure_ducklake_installed();
    conn.execute("LOAD ducklake;", [])?;

    attach_catalog_without_inlining(&conn, catalog_path, "test_catalog")?;

    conn.execute(
        "CREATE TABLE test_catalog.items (
            id INT,
            value VARCHAR
        );",
        [],
    )?;

    conn.execute(
        "INSERT INTO test_catalog.items VALUES
            (1, 'one'),
            (2, 'two'),
            (3, 'three'),
            (4, 'four'),
            (5, 'five');",
        [],
    )?;

    // Delete id=3 to test filter application order
    conn.execute("DELETE FROM test_catalog.items WHERE id = 3;", [])?;

    Ok(())
}

/// Creates a catalog with an empty table (no data)
///
/// Table schema:
/// - tbl (i INT)
/// - 0 rows (after inserting and deleting)
pub fn create_catalog_empty_table(catalog_path: &Path) -> Result<()> {
    let conn = duckdb::Connection::open_in_memory()?;

    ensure_ducklake_installed();
    conn.execute("LOAD ducklake;", [])?;

    attach_catalog_without_inlining(&conn, catalog_path, "test_catalog")?;

    conn.execute(
        "CREATE TABLE test_catalog.tbl (
            i INTEGER
        );",
        [],
    )?;

    // Insert a dummy row to create the file structure
    conn.execute("INSERT INTO test_catalog.tbl VALUES (1);", [])?;

    // Delete it to make the table effectively empty
    conn.execute("DELETE FROM test_catalog.tbl WHERE i = 1;", [])?;

    Ok(())
}

/// Creates a catalog matching ducklake_basic.test scenario
///
/// Tables:
/// - test (i INT, j INT) with 4 rows: (1,2), (NULL,3), (4,5), (6,7)
/// - test2 (j VARCHAR, date DATE) with 1 row: ('hello world', '1992-01-01')
pub fn create_catalog_basic_test(catalog_path: &Path) -> Result<()> {
    let conn = duckdb::Connection::open_in_memory()?;

    ensure_ducklake_installed();
    conn.execute("LOAD ducklake;", [])?;

    attach_catalog_without_inlining(&conn, catalog_path, "test_catalog")?;

    // Create first table: test(i INTEGER, j INTEGER)
    conn.execute(
        "CREATE TABLE test_catalog.test (
            i INTEGER,
            j INTEGER
        );",
        [],
    )?;

    // Insert data in two batches (as in original test)
    conn.execute(
        "INSERT INTO test_catalog.test VALUES (1, 2), (NULL, 3);",
        [],
    )?;

    conn.execute("INSERT INTO test_catalog.test VALUES (4, 5), (6, 7);", [])?;

    // Create second table: test2 with VARCHAR and DATE
    conn.execute(
        "CREATE TABLE test_catalog.test2 AS
         SELECT 'hello world' AS j, DATE '1992-01-01' AS date;",
        [],
    )?;

    Ok(())
}

/// Helper to convert anyhow errors to DataFusion errors
///
/// This is useful for converting anyhow::Error to DataFusionError in test code.
pub fn to_datafusion_error(e: anyhow::Error) -> datafusion::error::DataFusionError {
    datafusion::error::DataFusionError::External(e.into())
}

/// Creates a catalog with complex deletion scenario for testing table_deletions
///
/// This creates a table and performs:
/// - Insert initial rows (1, 2, 3)
/// - Delete all rows
/// - Insert more rows (4, 5, 6, 7)
/// - Delete some rows (5, 6)
///
/// Total deletions: 5 rows (1, 2, 3, 5, 6)
pub fn create_catalog_complex_deletions(catalog_path: &Path) -> Result<()> {
    let conn = duckdb::Connection::open_in_memory()?;

    ensure_ducklake_installed();
    conn.execute("LOAD ducklake;", [])?;

    attach_catalog_without_inlining(&conn, catalog_path, "test_catalog")?;

    // Create table
    conn.execute(
        "CREATE TABLE test_catalog.items (
            id INT
        );",
        [],
    )?;

    // Insert initial rows (1, 2, 3)
    conn.execute("INSERT INTO test_catalog.items VALUES (1), (2), (3);", [])?;

    // Delete all rows
    conn.execute("DELETE FROM test_catalog.items;", [])?;

    // Insert more rows (4, 5, 6, 7)
    conn.execute(
        "INSERT INTO test_catalog.items VALUES (4), (5), (6), (7);",
        [],
    )?;

    // Delete some rows (5, 6)
    conn.execute("DELETE FROM test_catalog.items WHERE id IN (5, 6);", [])?;

    Ok(())
}

/// Creates a catalog with multiple snapshots for testing table_changes
///
/// This creates a table and performs operations across multiple snapshots:
/// - Snapshot 1: Initial table creation + first batch insert (rows 1-3)
/// - Snapshot 2: Second batch insert (rows 4-5)
/// - Snapshot 3: Delete row 2
///
/// This allows testing ducklake_table_changes() to see:
/// - Files added between snapshots 0-1 (initial insert)
/// - Files added between snapshots 1-2 (second insert)
/// - Files added between snapshots 2-3 (delete file)
pub fn create_catalog_multiple_snapshots(catalog_path: &Path) -> Result<()> {
    let conn = duckdb::Connection::open_in_memory()?;

    ensure_ducklake_installed();
    conn.execute("LOAD ducklake;", [])?;

    attach_catalog_without_inlining(&conn, catalog_path, "test_catalog")?;

    // Snapshot 1: Create table and insert first batch
    conn.execute(
        "CREATE TABLE test_catalog.events (
            id INT,
            event_type VARCHAR,
            value INT
        );",
        [],
    )?;

    conn.execute(
        "INSERT INTO test_catalog.events VALUES
            (1, 'click', 100),
            (2, 'view', 50),
            (3, 'purchase', 500);",
        [],
    )?;

    // Snapshot 2: Insert second batch
    conn.execute(
        "INSERT INTO test_catalog.events VALUES
            (4, 'click', 75),
            (5, 'view', 25);",
        [],
    )?;

    // Snapshot 3: Delete a row
    conn.execute("DELETE FROM test_catalog.events WHERE id = 2;", [])?;

    Ok(())
}

/// Create an empty catalog with this crate's SQLite writer at `url`, its data
/// under `data_path`, for official DuckDB to attach (with the same
/// `DATA_PATH`) and write. The crate writes only catalogs it created. Like a
/// catalog official creates, it starts with a snapshot holding schema `main`,
/// which official needs to attach it.
#[cfg(feature = "write-sqlite")]
pub async fn crate_sqlite_catalog(url: &str, data_path: &Path) {
    use datafusion_ducklake::MetadataWriter;
    let writer = datafusion_ducklake::SqliteMetadataWriter::new_with_init(url)
        .await
        .unwrap();
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    start_with_main(&writer);
}

/// [`crate_sqlite_catalog`] for this crate's DuckDB writer, with the catalog
/// file at `path`. The writer is closed on return, so official DuckDB can open
/// the file.
#[cfg(feature = "write-duckdb")]
pub fn crate_duckdb_catalog(path: &Path, data_path: &Path) {
    use datafusion_ducklake::MetadataWriter;
    let writer =
        datafusion_ducklake::DuckdbMetadataWriter::new_with_init(path.display().to_string())
            .unwrap();
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    start_with_main(&writer);
}

/// [`crate_sqlite_catalog`] for this crate's single-catalog PostgreSQL writer.
#[cfg(feature = "write-postgres")]
pub async fn crate_postgres_catalog(url: &str, data_path: &Path) {
    use datafusion_ducklake::MetadataWriter;
    let writer = datafusion_ducklake::PostgresSingleCatalogMetadataWriter::new_with_init(url)
        .await
        .unwrap();
    writer.set_data_path(data_path.to_str().unwrap()).unwrap();
    start_with_main(&writer);
}

/// Commit the first snapshot, holding schema `main`, as official's own
/// initialization does.
#[cfg(any(feature = "write-sqlite", feature = "write-duckdb", feature = "write-postgres"))]
fn start_with_main(writer: &dyn datafusion_ducklake::MetadataWriter) {
    let snapshot = writer.create_snapshot().unwrap();
    writer.get_or_create_schema("main", None, snapshot).unwrap();
}

/// `first_snapshot_from` answers as a search of the full listing does, from
/// before the first snapshot to past the last, gaps included.
#[allow(dead_code)]
pub fn assert_first_snapshot_from_matches_listing(
    provider: &dyn datafusion_ducklake::MetadataProvider,
) {
    let listed = provider.list_snapshots().unwrap();
    let last = listed.last().expect("a snapshot").snapshot_id;
    for snapshot in -1..=last + 2 {
        let expected = listed.iter().find(|s| s.snapshot_id >= snapshot);
        let found = provider.first_snapshot_from(snapshot).unwrap();
        assert_eq!(
            found.map(|s| (s.snapshot_id, s.timestamp, s.schema_version)),
            expected.map(|s| (s.snapshot_id, s.timestamp.clone(), s.schema_version)),
            "from {snapshot}"
        );
    }
}
