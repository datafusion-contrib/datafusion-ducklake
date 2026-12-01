#![cfg(feature = "metadata-duckdb")]
//! Integration tests for ducklake_table_changes() and ducklake_table_deletions() functions
//!
//! These tests verify that the table_changes function correctly returns
//! files added between snapshots for CDC (Change Data Capture) queries,
//! and that table_deletions correctly returns deleted rows.

use crate::common;

use std::sync::Arc;

use arrow::array::{Array, Int32Array, StringArray};
use arrow::record_batch::RecordBatch;
use datafusion::error::Result as DataFusionResult;
use datafusion::prelude::*;
use datafusion_ducklake::{DuckLakeCatalog, DuckdbMetadataProvider, register_ducklake_functions};
use tempfile::TempDir;

/// The catalog's newest snapshot, the latest version a change feed window
/// can end at.
async fn head_snapshot(ctx: &SessionContext) -> i64 {
    let batches = ctx
        .sql("SELECT max(snapshot_id) FROM ducklake_snapshots()")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow::array::Int64Array>()
        .expect("snapshot_id is an Int64")
        .value(0)
}

/// Helper to get i32 values from a column
fn get_int32_column(batch: &RecordBatch, col_idx: usize) -> Vec<i32> {
    let column = batch.column(col_idx);
    let array = column
        .as_any()
        .downcast_ref::<Int32Array>()
        .expect("Expected Int32Array");

    (0..array.len())
        .filter_map(|i| {
            if array.is_null(i) {
                None
            } else {
                Some(array.value(i))
            }
        })
        .collect()
}

/// Helper to get string values from a column (supports both Utf8 and LargeUtf8)
fn get_string_column(batch: &RecordBatch, col_idx: usize) -> Vec<String> {
    let column = batch.column(col_idx);

    // Try StringArray (Utf8) first
    if let Some(array) = column.as_any().downcast_ref::<StringArray>() {
        return (0..array.len())
            .filter_map(|i| {
                if array.is_null(i) {
                    None
                } else {
                    Some(array.value(i).to_string())
                }
            })
            .collect();
    }

    // Try LargeStringArray (LargeUtf8)
    if let Some(array) = column
        .as_any()
        .downcast_ref::<arrow::array::LargeStringArray>()
    {
        return (0..array.len())
            .filter_map(|i| {
                if array.is_null(i) {
                    None
                } else {
                    Some(array.value(i).to_string())
                }
            })
            .collect();
    }

    // Try StringViewArray (Utf8View) — the layout scanned user string columns use.
    if let Some(array) = column
        .as_any()
        .downcast_ref::<arrow::array::StringViewArray>()
    {
        return (0..array.len())
            .filter_map(|i| {
                if array.is_null(i) {
                    None
                } else {
                    Some(array.value(i).to_string())
                }
            })
            .collect();
    }

    panic!(
        "Expected StringArray, LargeStringArray, or StringViewArray, got {:?}",
        column.data_type()
    );
}

#[cfg(test)]
mod integration_tests {
    use super::*;

    /// Helper to create a context with catalog and register functions
    async fn create_context_with_functions(path: &str) -> DataFusionResult<SessionContext> {
        let provider = DuckdbMetadataProvider::new(path)?;
        let provider_arc: Arc<dyn datafusion_ducklake::MetadataProvider> =
            Arc::new(DuckdbMetadataProvider::new(path)?);

        let catalog = DuckLakeCatalog::new(provider)?;

        let ctx = SessionContext::new();
        ctx.register_catalog("ducklake", Arc::new(catalog));

        // Register the table functions including ducklake_table_changes
        register_ducklake_functions(&ctx, provider_arc);

        Ok(ctx)
    }

    /// Test that ducklake_table_changes returns empty when no changes between snapshots
    #[tokio::test]
    async fn test_table_changes_no_changes() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("multi_snapshot.ducklake");

        common::create_catalog_multiple_snapshots(&catalog_path)
            .map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        // Query changes between same snapshot (should be empty)
        let df = ctx
            .sql("SELECT * FROM ducklake_table_changes('main.events', 1, 1)")
            .await?;

        let batches: Vec<RecordBatch> = df.collect().await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();

        assert_eq!(total_rows, 0, "No changes expected between same snapshot");

        Ok(())
    }

    /// Test that ducklake_table_changes returns insert changes with actual row data
    #[tokio::test]
    async fn test_table_changes_inserts() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("multi_snapshot.ducklake");

        common::create_catalog_multiple_snapshots(&catalog_path)
            .map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        // Query all columns including table data + CDC metadata; the fixture's
        // final snapshot also deletes id=2, so filter to the insert rows.
        let df = ctx
            .sql(
                "SELECT id, event_type, value, snapshot_id, change_type \
                 FROM ducklake_table_changes('main.events', 0, 4) \
                 WHERE change_type = 'insert' ORDER BY id",
            )
            .await?;

        let batches: Vec<RecordBatch> = df.collect().await?;

        // Should have rows from both inserts (5 total rows inserted)
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 5, "Should have 5 inserted rows");

        // Verify actual row data
        let mut all_ids: Vec<i32> = Vec::new();
        let mut all_change_types: Vec<String> = Vec::new();
        for batch in &batches {
            all_ids.extend(get_int32_column(batch, 0)); // id column
            all_change_types.extend(get_string_column(batch, 4)); // change_type column
        }

        // All rows should have ids 1-5
        assert_eq!(all_ids, vec![1, 2, 3, 4, 5], "Should have ids 1-5");

        for change_type in all_change_types {
            assert_eq!(change_type, "insert", "filtered to insert rows");
        }

        Ok(())
    }

    /// An `ObjectStore` over the local filesystem that records each `head()` and
    /// each ranged read's length and end offset, so a test can see how a cold
    /// footer was fetched.
    #[derive(Debug)]
    struct RequestLog {
        inner: object_store::local::LocalFileSystem,
        heads: std::sync::atomic::AtomicUsize,
        // (range length, bytes between the range's end and the file's end)
        reads: std::sync::Mutex<Vec<(u64, u64)>>,
    }

    impl std::fmt::Display for RequestLog {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "RequestLog({})", self.inner)
        }
    }

    impl RequestLog {
        /// Record any kind of ranged read — bounded, offset or suffix — resolved
        /// against the file's size, so a length probe of any shape is seen.
        async fn record(&self, location: &object_store::path::Path, range: object_store::GetRange) {
            use object_store::ObjectStoreExt;
            let size = self.inner.head(location).await.map(|m| m.size).unwrap_or(0);
            let range = range.as_range(size).expect("a ranged read within the file");
            self.reads
                .lock()
                .unwrap()
                .push((range.end - range.start, size.saturating_sub(range.end)));
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for RequestLog {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if options.head {
                self.heads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            } else if let Some(range) = &options.range {
                self.record(location, range.clone()).await;
            }
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> object_store::Result<Vec<bytes::Bytes>> {
            for range in ranges {
                self.record(location, range.clone().into()).await;
            }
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

    /// The change feeds read each file's footer with the catalog's recorded file
    /// size and footer size: no `head()` to learn the size, and no 8-byte probe of
    /// the footer's length before the footer itself. The fixture is written by
    /// DuckDB, so its `footer_size` is the spec's thrift-length-only value.
    #[tokio::test]
    async fn test_change_feeds_read_cold_footers_with_catalog_sizes() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("multi_snapshot.ducklake");
        common::create_catalog_multiple_snapshots(&catalog_path)
            .map_err(common::to_datafusion_error)?;

        for sql in [
            "SELECT * FROM ducklake_table_changes('main.events', 0, 4)",
            "SELECT * FROM ducklake_table_deletions('main.events', 0, 4)",
        ] {
            let log = Arc::new(RequestLog {
                inner: object_store::local::LocalFileSystem::new(),
                heads: Default::default(),
                reads: Default::default(),
            });
            // A fresh context per feed, so every footer read is cold.
            let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;
            ctx.runtime_env().register_object_store(
                &url::Url::parse("file:///").unwrap(),
                Arc::clone(&log) as Arc<dyn object_store::ObjectStore>,
            );

            let batches = ctx.sql(sql).await?.collect().await?;
            assert!(
                batches.iter().map(|b| b.num_rows()).sum::<usize>() > 0,
                "{sql}: sanity, the feed returns rows"
            );

            assert_eq!(
                log.heads.load(std::sync::atomic::Ordering::SeqCst),
                0,
                "{sql}: a footer read must take the file size from the catalog, not head()"
            );
            let reads = log.reads.lock().unwrap().clone();
            assert!(!reads.is_empty(), "{sql}: sanity, footers were read");
            assert!(
                !reads.contains(&(8, 0)),
                "{sql}: no 8-byte footer-length probe; reads were {reads:?}"
            );
        }

        Ok(())
    }

    /// Test that ducklake_table_changes returns pure deletes as `delete` rows
    /// carrying the deleted rows' old values, matching official DuckLake.
    ///
    /// The fixture deletes the row with id=2 ('view', 50) in its final snapshot.
    #[tokio::test]
    async fn test_table_changes_deletes() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("multi_snapshot.ducklake");

        common::create_catalog_multiple_snapshots(&catalog_path)
            .map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        let df = ctx
            .sql(
                "SELECT id, event_type, value FROM \
                 ducklake_table_changes('main.events', 0, 4) \
                 WHERE change_type = 'delete'",
            )
            .await?;

        let batches: Vec<RecordBatch> = df.collect().await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 1, "exactly the one deleted row surfaces");

        let b = batches.iter().find(|b| b.num_rows() > 0).unwrap();
        let ids = b
            .column(0)
            .as_any()
            .downcast_ref::<arrow::array::Int32Array>()
            .unwrap();
        assert_eq!(ids.value(0), 2, "the delete carries the old row's values");

        Ok(())
    }

    /// Test that ducklake_table_changes works with table name without schema
    #[tokio::test]
    async fn test_table_changes_default_schema() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("multi_snapshot.ducklake");

        common::create_catalog_multiple_snapshots(&catalog_path)
            .map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        // Query using just table name (should default to 'main' schema)
        let df = ctx
            .sql("SELECT * FROM ducklake_table_changes('events', 0, 4)")
            .await?;

        let batches: Vec<RecordBatch> = df.collect().await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();

        assert!(total_rows > 0, "Should find changes using default schema");

        Ok(())
    }

    /// Test that ducklake_table_changes returns correct schema
    #[tokio::test]
    async fn test_table_changes_schema() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("multi_snapshot.ducklake");

        common::create_catalog_multiple_snapshots(&catalog_path)
            .map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        let df = ctx
            .sql("SELECT * FROM ducklake_table_changes('main.events', 0, 4)")
            .await?;

        let schema = df.schema();

        // Verify the expected columns are present (Phase 2: table columns + CDC columns)
        let field_names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();

        // Table columns (from events table)
        assert!(
            field_names.contains(&"id"),
            "Schema should contain 'id' table column"
        );
        assert!(
            field_names.contains(&"event_type"),
            "Schema should contain 'event_type' table column"
        );
        assert!(
            field_names.contains(&"value"),
            "Schema should contain 'value' table column"
        );

        // CDC metadata columns
        assert!(
            field_names.contains(&"rowid"),
            "Schema should contain 'rowid' CDC column"
        );
        assert!(
            field_names.contains(&"snapshot_id"),
            "Schema should contain 'snapshot_id' CDC column"
        );
        assert!(
            field_names.contains(&"change_type"),
            "Schema should contain 'change_type' CDC column"
        );

        // Verify column order: CDC columns leading (official DuckLake order),
        // then table columns.
        assert_eq!(field_names.len(), 6, "Should have 6 columns total");
        assert_eq!(
            field_names,
            vec!["snapshot_id", "rowid", "change_type", "id", "event_type", "value"],
            "Columns should be in order: CDC columns (official order), then table columns"
        );

        Ok(())
    }

    /// Test error handling for non-existent table
    #[tokio::test]
    async fn test_table_changes_nonexistent_table() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("multi_snapshot.ducklake");

        common::create_catalog_multiple_snapshots(&catalog_path)
            .map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        // Query a non-existent table
        let result = ctx
            .sql("SELECT * FROM ducklake_table_changes('main.nonexistent', 0, 4)")
            .await;

        assert!(result.is_err(), "Should error for non-existent table");

        Ok(())
    }

    /// Test error handling for non-existent schema
    #[tokio::test]
    async fn test_table_changes_nonexistent_schema() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("multi_snapshot.ducklake");

        common::create_catalog_multiple_snapshots(&catalog_path)
            .map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        // Query a non-existent schema
        let result = ctx
            .sql("SELECT * FROM ducklake_table_changes('nonexistent.events', 0, 4)")
            .await;

        assert!(result.is_err(), "Should error for non-existent schema");

        Ok(())
    }

    /// A window whose start is after its end holds no change when both
    /// snapshots exist, as official `ducklake_table_changes(…, 2, 1)` returns
    /// no rows. One that names a snapshot the catalog does not hold is
    /// refused, as official refuses `(10, 5)`.
    #[tokio::test]
    async fn test_table_changes_reversed_snapshot_range_is_empty() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("multi_snapshot.ducklake");

        common::create_catalog_multiple_snapshots(&catalog_path)
            .map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        let batches = ctx
            .sql("SELECT * FROM ducklake_table_changes('main.events', 2, 1)")
            .await?
            .collect()
            .await?;
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 0);

        let error = ctx
            .sql("SELECT * FROM ducklake_table_changes('main.events', 10, 5)")
            .await
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(error.contains("No snapshot found at version 5"), "{error}");

        Ok(())
    }

    /// What a change feed call gives: its row count, or the first line of its
    /// error without the error class.
    type FeedOutcome = Result<i64, String>;

    /// The windows of [`change_feeds_check_snapshot_versions_as_official_does`]
    /// over a catalog whose snapshots are 0 to 4: bounds past the head,
    /// negative, NULL, reversed, and whole.
    const WINDOWS: [(&str, &str); 18] = [
        ("2", "99"),
        ("99", "100"),
        ("5", "5"),
        ("5", "4"),
        ("4", "5"),
        ("10", "5"),
        ("-1", "4"),
        ("2", "-1"),
        ("-1", "99"),
        ("99", "-1"),
        ("NULL", "4"),
        ("2", "NULL"),
        ("3", "2"),
        ("4", "1"),
        ("0", "4"),
        ("1", "4"),
        ("2", "4"),
        ("4", "4"),
    ];

    /// The windows after snapshot 2 is expired: starting at it, ending at it,
    /// reversed onto it, and around it.
    const WINDOWS_AFTER_EXPIRY: [(&str, &str); 5] =
        [("2", "4"), ("1", "2"), ("3", "2"), ("2", "2"), ("3", "4")];

    const FEEDS: [&str; 3] =
        ["ducklake_table_changes", "ducklake_table_insertions", "ducklake_table_deletions"];

    /// Official's outcome of every feed over every window, in order.
    fn official_feed_outcomes(
        catalog_path: &std::path::Path,
        windows: &[(&str, &str)],
        expire: Option<i64>,
    ) -> Vec<FeedOutcome> {
        let conn = duckdb::Connection::open_in_memory().unwrap();
        common::ensure_ducklake_installed();
        conn.execute_batch(&format!(
            "LOAD ducklake; ATTACH 'ducklake:{}' AS lake;",
            catalog_path.display()
        ))
        .unwrap();
        if let Some(version) = expire {
            conn.execute_batch(&format!(
                "CALL ducklake_expire_snapshots('lake', versions => [{version}]);"
            ))
            .unwrap();
        }
        let mut outcomes = Vec::new();
        for feed in FEEDS {
            for (start, end) in windows {
                let sql = format!(
                    "SELECT count(*) FROM {feed}('lake', 'main', 'events', {start}, {end})"
                );
                outcomes.push(
                    conn.query_row(&sql, [], |row| row.get::<_, i64>(0))
                        .map_err(|error| {
                            let message = error.to_string();
                            let first = message.lines().next().unwrap_or_default();
                            first
                                .split_once("Error: ")
                                .map_or(first, |(_, text)| text)
                                .to_string()
                        }),
                );
            }
        }
        outcomes
    }

    /// This crate's outcome of every feed over every window, in order.
    async fn crate_feed_outcomes(
        catalog_path: &std::path::Path,
        windows: &[(&str, &str)],
    ) -> Vec<FeedOutcome> {
        let ctx = create_context_with_functions(catalog_path.to_str().unwrap())
            .await
            .unwrap();
        let mut outcomes = Vec::new();
        for feed in FEEDS {
            for (start, end) in windows {
                let sql = format!("SELECT * FROM {feed}('main.events', {start}, {end})");
                let outcome = match ctx.sql(&sql).await {
                    Ok(frame) => frame
                        .collect()
                        .await
                        .map(|batches| batches.iter().map(|batch| batch.num_rows() as i64).sum()),
                    Err(error) => Err(error),
                };
                outcomes.push(outcome.map_err(|error| error.to_string()));
            }
        }
        outcomes
    }

    /// Every feed over every window gives what official gives: the same row
    /// count, or official's error.
    fn assert_same_feed_outcomes(
        windows: &[(&str, &str)],
        official: &[FeedOutcome],
        ours: &[FeedOutcome],
    ) {
        let calls = FEEDS
            .iter()
            .flat_map(|feed| windows.iter().map(move |window| (feed, window)));
        for (((feed, (start, end)), official), ours) in calls.zip(official).zip(ours) {
            let call = format!("{feed}({start}, {end})");
            match (official, ours) {
                (Ok(official), Ok(ours)) => assert_eq!(official, ours, "{call}"),
                (Err(official), Err(ours)) => {
                    assert!(
                        ours.contains(official.as_str()),
                        "{call}: {ours} vs {official}"
                    )
                },
                _ => panic!("{call}: official {official:?}, this crate {ours:?}"),
            }
        }
    }

    /// An integer snapshot bound has to name a snapshot the catalog holds:
    /// official refuses one past the head or expired with `No snapshot found
    /// at version N`, naming the end before the start, and a negative one with
    /// its cast error; a reversed window is empty only when both ends exist.
    /// Each feed is run over each window by official DuckDB and by this crate.
    #[tokio::test]
    async fn change_feeds_check_snapshot_versions_as_official_does() {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("multi_snapshot.ducklake");
        common::create_catalog_multiple_snapshots(&catalog_path).unwrap();

        let official = official_feed_outcomes(&catalog_path, &WINDOWS, None);
        // The table of official's answers, so a change in either side shows.
        let missing = |version: i64| Err(format!("No snapshot found at version {version}"));
        let negative = || {
            Err(
                "Failed to cast value: Type INT64 with value -1 can't be cast because the \
                 value is out of range for the destination type UINT64"
                    .to_string(),
            )
        };
        let null = || Err("Snapshot identifier cannot be NULL".to_string());
        let expected_changes: [FeedOutcome; 18] = [
            missing(99),
            missing(100),
            missing(5),
            missing(5),
            missing(5),
            missing(5),
            negative(),
            negative(),
            missing(99),
            negative(),
            null(),
            null(),
            Ok(0),
            Ok(0),
            Ok(6),
            Ok(6),
            Ok(6),
            Ok(1),
        ];
        assert_eq!(&official[..WINDOWS.len()], &expected_changes[..]);
        let ours = crate_feed_outcomes(&catalog_path, &WINDOWS).await;
        assert_same_feed_outcomes(&WINDOWS, &official, &ours);

        let official = official_feed_outcomes(&catalog_path, &WINDOWS_AFTER_EXPIRY, Some(2));
        assert_eq!(official[0], missing(2));
        assert_eq!(official[1], missing(2));
        assert_eq!(official[2], missing(2));
        assert_eq!(official[3], missing(2));
        let ours = crate_feed_outcomes(&catalog_path, &WINDOWS_AFTER_EXPIRY).await;
        assert_same_feed_outcomes(&WINDOWS_AFTER_EXPIRY, &official, &ours);
    }
}

#[cfg(test)]
mod table_deletions_tests {
    use super::*;

    /// Helper to create a context with catalog and register functions
    async fn create_context_with_functions(path: &str) -> DataFusionResult<SessionContext> {
        let provider = DuckdbMetadataProvider::new(path)?;
        let provider_arc: Arc<dyn datafusion_ducklake::MetadataProvider> =
            Arc::new(DuckdbMetadataProvider::new(path)?);

        let catalog = DuckLakeCatalog::new(provider)?;

        let ctx = SessionContext::new();
        ctx.register_catalog("ducklake", Arc::new(catalog));

        // Register the table functions including ducklake_table_deletions
        register_ducklake_functions(&ctx, provider_arc);

        Ok(ctx)
    }

    /// Test that ducklake_table_deletions returns empty when no rows are deleted
    #[tokio::test]
    async fn test_table_deletions_no_deletions() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("no_deletes.ducklake");

        // Create catalog with only inserts, no deletes
        common::create_catalog_no_deletes(&catalog_path).map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        // Query deletions - should be empty since no rows were deleted
        let df = ctx
            .sql(&format!(
                "SELECT * FROM ducklake_table_deletions('main.users', 0, {})",
                head_snapshot(&ctx).await
            ))
            .await?;

        let batches: Vec<RecordBatch> = df.collect().await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();

        assert_eq!(
            total_rows, 0,
            "Should have no deleted rows when no deletions occurred"
        );

        Ok(())
    }

    /// Test that ducklake_table_deletions returns deleted rows correctly
    #[tokio::test]
    async fn test_table_deletions_with_deletes() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("with_deletes.ducklake");

        // Create catalog with 5 rows, 2 deleted (ids 2 and 4)
        common::create_catalog_with_deletes(&catalog_path).map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        // Query all deletions - products table has: id, name, price, in_stock, snapshot_id, change_type
        let df = ctx
            .sql(&format!(
                "SELECT * FROM ducklake_table_deletions('main.products', 0, {}) ORDER BY id",
                head_snapshot(&ctx).await
            ))
            .await?;

        let batches: Vec<RecordBatch> = df.collect().await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();

        // Should have 2 deleted rows (ids 2 and 4)
        assert_eq!(total_rows, 2, "Should have 2 deleted rows");

        // Get column indices by name
        let schema = batches[0].schema();
        let id_idx = schema.index_of("id").expect("id column");
        let change_type_idx = schema.index_of("change_type").expect("change_type column");

        // Verify deleted row ids
        let mut all_ids: Vec<i32> = Vec::new();
        let mut all_change_types: Vec<String> = Vec::new();
        for batch in &batches {
            all_ids.extend(get_int32_column(batch, id_idx));
            all_change_types.extend(get_string_column(batch, change_type_idx));
        }

        assert_eq!(all_ids, vec![2, 4], "Should have deleted ids 2 and 4");

        // All change_types should be 'delete'
        for change_type in &all_change_types {
            assert_eq!(change_type, "delete", "All change_types should be 'delete'");
        }

        Ok(())
    }

    /// Test ducklake_table_deletions with complex scenario:
    /// delete all rows, insert more, delete few more
    #[tokio::test]
    async fn test_table_deletions_complex_scenario() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("complex_deletes.ducklake");

        // Create catalog with complex deletion scenario
        common::create_catalog_complex_deletions(&catalog_path)
            .map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        // Query all deletions across all snapshots - items table has: id, snapshot_id, change_type
        let df = ctx
            .sql(&format!(
                "SELECT * FROM ducklake_table_deletions('main.items', 0, {}) ORDER BY id",
                head_snapshot(&ctx).await
            ))
            .await?;

        let batches: Vec<RecordBatch> = df.collect().await?;
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();

        // We deleted: initial 3 rows (1,2,3), then from second batch deleted 2 rows (5,6)
        // Total: 5 deletions
        assert_eq!(total_rows, 5, "Should have 5 total deleted rows");

        // Get column index by name
        let schema = batches[0].schema();
        let change_type_idx = schema.index_of("change_type").expect("change_type column");

        // Verify all change_types are 'delete'
        let mut all_change_types: Vec<String> = Vec::new();
        for batch in &batches {
            all_change_types.extend(get_string_column(batch, change_type_idx));
        }

        for change_type in &all_change_types {
            assert_eq!(change_type, "delete", "All change_types should be 'delete'");
        }

        Ok(())
    }

    /// Test ducklake_table_deletions schema includes table columns + CDC columns
    #[tokio::test]
    async fn test_table_deletions_schema() -> DataFusionResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let catalog_path = temp_dir.path().join("schema_test.ducklake");

        common::create_catalog_with_deletes(&catalog_path).map_err(common::to_datafusion_error)?;

        let ctx = create_context_with_functions(catalog_path.to_str().unwrap()).await?;

        let df = ctx
            .sql(&format!(
                "SELECT * FROM ducklake_table_deletions('main.products', 0, {})",
                head_snapshot(&ctx).await
            ))
            .await?;

        let schema = df.schema();
        let field_names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();

        // Table columns (from products table)
        assert!(
            field_names.contains(&"id"),
            "Schema should contain 'id' table column"
        );
        assert!(
            field_names.contains(&"name"),
            "Schema should contain 'name' table column"
        );
        assert!(
            field_names.contains(&"price"),
            "Schema should contain 'price' table column"
        );
        assert!(
            field_names.contains(&"in_stock"),
            "Schema should contain 'in_stock' table column"
        );

        // CDC metadata columns
        assert!(
            field_names.contains(&"snapshot_id"),
            "Schema should contain 'snapshot_id' CDC column"
        );
        assert!(
            field_names.contains(&"change_type"),
            "Schema should contain 'change_type' CDC column"
        );

        Ok(())
    }
}
