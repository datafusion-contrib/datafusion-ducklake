//! How a `DELETE` that rewrites many delete files fares while other writers
//! commit (#471): official DuckLake's retry (back off, re-date to the snapshot
//! after the latest, rewrite the files concurrently) against the opt-in
//! catalog lock (`PostgresMetadataWriter::with_reserved_retry_snapshots`).
//!
//! The setup follows duckdb/ducklake#1866: a table of `BENCH_FILES` data files,
//! each with a delete file, on a store that adds `BENCH_LATENCY_MS` to every
//! request (as S3 does), while one writer commits to another catalog of the
//! store and one to another table of the same catalog, each every
//! `BENCH_PERIOD_MS`. Each trial deletes one more row from every data file, so
//! it rewrites every delete file, and its deletions are dated to the snapshot
//! after the one it read: any commit that lands first refuses it. Trials
//! alternate between the two modes on the same table. Run with:
//!
//! ```text
//! cargo test --features write-postgres,multicatalog-postgres --test it \
//!     redate_retry_bench -- --ignored --nocapture
//! ```
#![cfg(feature = "multicatalog-postgres")]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use arrow::array::{Int32Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion::prelude::SessionContext;
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeTableWriter, MetadataWriter, MulticatalogManager,
    MulticatalogProvider, PostgresMetadataWriter,
};
use object_store::ObjectStore;
use object_store::local::LocalFileSystem;
use testcontainers::runners::AsyncRunner;
use testcontainers_modules::postgres::Postgres;

fn env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// A local store that waits `latency_ms` before every request, and counts the
/// objects written through it.
#[derive(Debug)]
struct LatencyStore {
    inner: LocalFileSystem,
    latency_ms: AtomicU64,
    puts: AtomicUsize,
}

impl std::fmt::Display for LatencyStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LatencyStore({})", self.inner)
    }
}

impl LatencyStore {
    async fn wait(&self) {
        let ms = self.latency_ms.load(Ordering::Relaxed);
        if ms > 0 {
            tokio::time::sleep(Duration::from_millis(ms)).await;
        }
    }
}

#[async_trait::async_trait]
impl ObjectStore for LatencyStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.wait().await;
        self.puts.fetch_add(1, Ordering::Relaxed);
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.wait().await;
        self.puts.fetch_add(1, Ordering::Relaxed);
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        self.wait().await;
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<bytes::Bytes>> {
        self.wait().await;
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.wait().await;
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.wait().await;
        self.inner.copy_opts(from, to, options).await
    }
}

fn rows(ids: std::ops::Range<i32>) -> RecordBatch {
    let ids = ids.collect::<Vec<_>>();
    let values = ids.iter().map(|id| format!("v{id}")).collect::<Vec<_>>();
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("v", DataType::Utf8, true),
        ])),
        vec![Arc::new(Int32Array::from(ids)), Arc::new(StringArray::from(values))],
    )
    .unwrap()
}

/// Commit one inlined row to `table` of `writer`'s catalog every `period`
/// until `stop`, recording when each commit started and how long it took.
fn background_writer(
    writer: Arc<dyn MetadataWriter>,
    table: &'static str,
    period: Duration,
    offset: Duration,
    stop: Arc<std::sync::atomic::AtomicBool>,
) -> tokio::task::JoinHandle<Vec<(Instant, Duration, bool)>> {
    tokio::spawn(async move {
        let table_writer =
            DuckLakeTableWriter::new(writer, Arc::new(LocalFileSystem::new())).unwrap();
        let mut commits = Vec::new();
        tokio::time::sleep(offset).await;
        let mut next = Instant::now();
        while !stop.load(Ordering::Relaxed) {
            let started = Instant::now();
            let ok = table_writer
                .append_table("main", table, &[rows(0..1)])
                .await
                .is_ok();
            commits.push((started, started.elapsed(), ok));
            next += period;
            tokio::time::sleep_until(next.max(Instant::now()).into()).await;
        }
        commits
    })
}

#[derive(Default)]
struct Outcome {
    millis: Vec<f64>,
    attempts: Vec<f64>,
    failures: usize,
    /// Durations of the same catalog's commits that started during a trial.
    same_catalog_waits: Vec<f64>,
    same_catalog_failures: usize,
    /// When each trial started and ended.
    windows: Vec<(Instant, Instant)>,
}

fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len().max(1) as f64
}

#[ignore = "benchmark; needs Docker"]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn redate_retry_bench() {
    let files = env("BENCH_FILES", 200) as i32;
    let latency_ms = env("BENCH_LATENCY_MS", 20);
    let period = Duration::from_millis(env("BENCH_PERIOD_MS", 1_000));
    let trials = env("BENCH_TRIALS", 5) as usize;
    let modes: Vec<String> = std::env::var("BENCH_MODES")
        .unwrap_or_else(|_| "official,reserved".to_string())
        .split(',')
        .map(str::to_string)
        .collect();
    const ROWS_PER_FILE: i32 = 32;
    assert!(trials * modes.len() < ROWS_PER_FILE as usize);

    let container = Postgres::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
    let temp = tempfile::TempDir::new().unwrap();
    let data = temp.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    let pool = sqlx::postgres::PgPoolOptions::new()
        .max_connections(32)
        .connect(&url)
        .await
        .unwrap();
    datafusion_ducklake::initialize_multicatalog_schema(&pool)
        .await
        .unwrap();
    let manager = MulticatalogManager::new(pool.clone());
    let other_catalog = manager.create_catalog("other").await.unwrap();
    let catalog = manager.create_catalog("lake").await.unwrap();
    let writer_for = async |catalog, reserve| {
        let writer = PostgresMetadataWriter::with_pool(pool.clone(), catalog)
            .await
            .unwrap()
            .with_reserved_retry_snapshots(reserve)
            // Deletions go to delete files, not the catalog.
            .with_data_inlining_row_limit(0);
        writer.set_data_path(data.to_str().unwrap()).unwrap();
        Arc::new(writer) as Arc<dyn MetadataWriter>
    };
    let other = writer_for(other_catalog, false).await;
    let official = writer_for(catalog, false).await;
    let reserved = writer_for(catalog, true).await;

    // One data file per append, then one delete file per data file.
    eprintln!("setup: {files} data files");
    let parquet = DuckLakeTableWriter::new(
        Arc::new(
            PostgresMetadataWriter::with_pool(pool.clone(), catalog)
                .await
                .unwrap()
                .with_data_inlining_row_limit(0),
        ),
        Arc::new(LocalFileSystem::new()),
    )
    .unwrap();
    for file in 0..files {
        parquet
            .append_table(
                "main",
                "t",
                &[rows(file * ROWS_PER_FILE..(file + 1) * ROWS_PER_FILE)],
            )
            .await
            .unwrap();
    }
    for (writer, table) in [(&other, "u"), (&official, "u")] {
        DuckLakeTableWriter::new(Arc::clone(writer), Arc::new(LocalFileSystem::new()))
            .unwrap()
            .append_table("main", table, &[rows(0..1)])
            .await
            .unwrap();
    }

    let store = Arc::new(LatencyStore {
        inner: LocalFileSystem::new(),
        latency_ms: AtomicU64::new(0),
        puts: AtomicUsize::new(0),
    });
    let ctx = SessionContext::new();
    ctx.register_object_store(
        &url::Url::parse("file:///").unwrap(),
        Arc::clone(&store) as _,
    );
    let provider = Arc::new(
        MulticatalogProvider::with_pool(pool.clone(), "lake")
            .await
            .unwrap(),
    );
    for (name, writer) in [("official", &official), ("reserved", &reserved)] {
        let lake =
            DuckLakeCatalog::with_writer(Arc::clone(&provider) as _, Arc::clone(writer)).unwrap();
        DuckLakeCatalog::register(&ctx, name, lake);
    }
    let run = async |statement: String| -> Result<(), String> {
        match ctx.sql(&statement).await {
            Ok(frame) => frame.collect().await.map(|_| ()).map_err(|e| e.to_string()),
            Err(e) => Err(e.to_string()),
        }
    };
    run(format!(
        "DELETE FROM official.main.t WHERE id % {ROWS_PER_FILE} = 0"
    ))
    .await
    .unwrap();

    store.latency_ms.store(latency_ms, Ordering::Relaxed);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let other_commits = background_writer(other, "u", period, Duration::ZERO, Arc::clone(&stop));
    let same_commits = background_writer(
        Arc::clone(&official),
        "u",
        period,
        period / 2,
        Arc::clone(&stop),
    );

    let mut outcomes: Vec<(String, Outcome)> = modes
        .iter()
        .map(|mode| (mode.clone(), Outcome::default()))
        .collect();
    let mut residue = 1;
    for trial in 0..trials {
        for (mode, outcome) in &mut outcomes {
            let puts = store.puts.load(Ordering::Relaxed);
            let started = Instant::now();
            let result = run(format!(
                "DELETE FROM {mode}.main.t WHERE id % {ROWS_PER_FILE} = {residue}"
            ))
            .await;
            let elapsed = started.elapsed();
            outcome.windows.push((started, Instant::now()));
            residue += 1;
            let attempts = (store.puts.load(Ordering::Relaxed) - puts) as f64 / files as f64;
            eprintln!(
                "trial {trial} {mode:9} {:>8.0} ms  attempts {attempts:>4.1}  {}",
                elapsed.as_secs_f64() * 1_000.0,
                match &result {
                    Ok(()) => "ok".to_string(),
                    Err(e) => e.lines().take(2).collect::<Vec<_>>().join(" "),
                }
            );
            outcome.millis.push(elapsed.as_secs_f64() * 1_000.0);
            outcome.attempts.push(attempts);
            if result.is_err() {
                outcome.failures += 1;
            }
            // Let the background writers settle between trials.
            tokio::time::sleep(period).await;
        }
    }
    stop.store(true, Ordering::Relaxed);
    let other_commits = other_commits.await.unwrap();
    let same_commits = same_commits.await.unwrap();
    for (_, outcome) in &mut outcomes {
        for (started, took, ok) in &same_commits {
            if outcome
                .windows
                .iter()
                .any(|(from, to)| started >= from && started <= to)
            {
                outcome
                    .same_catalog_waits
                    .push(took.as_secs_f64() * 1_000.0);
                if !ok {
                    outcome.same_catalog_failures += 1;
                }
            }
        }
    }

    eprintln!(
        "\n{files} delete files, {latency_ms} ms per request, another commit every {} ms \
         in another catalog and in this one ({} and {} commits in all)",
        period.as_millis(),
        other_commits.len(),
        same_commits.len()
    );
    eprintln!(
        "{:9} | {:>7} | {:>9} | {:>9} | {:>8} | {:>23}",
        "mode", "success", "mean ms", "max ms", "attempts", "same-catalog p50/max ms"
    );
    for (mode, outcome) in &outcomes {
        eprintln!(
            "{:9} | {:>3}/{:<3} | {:>9.0} | {:>9.0} | {:>8.1} | {:>11.0}/{:<11.0}",
            mode,
            outcome.millis.len() - outcome.failures,
            outcome.millis.len(),
            mean(&outcome.millis),
            percentile(&outcome.millis, 1.0),
            mean(&outcome.attempts),
            percentile(&outcome.same_catalog_waits, 0.5),
            percentile(&outcome.same_catalog_waits, 1.0),
        );
        if outcome.same_catalog_failures > 0 {
            eprintln!(
                "  {} same-catalog commits failed",
                outcome.same_catalog_failures
            );
        }
    }
}
