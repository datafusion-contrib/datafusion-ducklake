//! `DuckLakeTable::restore_rows_to` in bounded memory: what a restore holds
//! between comparing the snapshots and committing is charged to the session's
//! memory pool, and what it writes does not depend on it. A recorded outcome
//! of restores over histories of every kind of change pins the catalog rows
//! and the contents of every file they write.

#![cfg(all(feature = "restore", feature = "write-sqlite", feature = "metadata-sqlite"))]

use std::sync::Arc;

use arrow::array::{Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion::prelude::SessionContext;
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeTable, DuckLakeWriteOptions, InlinedFlushPolicy, MergeOptions,
    RestoreOptions, RestoreResult, RewriteOptions,
};
use sqlx::{AssertSqlSafe, Row, TypeInfo, ValueRef};

use crate::inlining_abstraction_tests::{Lake, batch, create, lines, sqlite};

// ---------------------------------------------------------------------------
// What a restore leaves
// ---------------------------------------------------------------------------

/// The rows `sql` returns from `lake`'s catalog database, one line each.
async fn dump(lake: &Lake, sql: &str) -> Vec<String> {
    let url = format!("sqlite:{}", lake._dir.path().join("lake.db").display());
    let pool = sqlx::SqlitePool::connect(&url).await.unwrap();
    let rows = sqlx::query(AssertSqlSafe(sql.to_string()))
        .fetch_all(&pool)
        .await
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
    let out = rows
        .iter()
        .map(|row| {
            (0..row.columns().len())
                .map(|column| {
                    let value = row.try_get_raw(column).unwrap();
                    if value.is_null() {
                        return "NULL".to_string();
                    }
                    match value.type_info().name() {
                        "INTEGER" | "BOOLEAN" => row.get::<i64, _>(column).to_string(),
                        "REAL" => row.get::<f64, _>(column).to_string(),
                        "BLOB" => format!("{:?}", row.get::<Vec<u8>, _>(column)),
                        _ => row.get::<String, _>(column),
                    }
                })
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect();
    pool.close().await;
    out
}

/// The catalog rows a restore writes that name no uploaded object and
/// measure no bytes, then the rows of every Parquet file under the data path
/// (data and delete files, ended ones included), each file's rows digested
/// as one entry, sorted, so that file names play no part; then the digest
/// of the table's rows with their row ids.
async fn outcome(lake: &Lake, table: &str) -> Vec<String> {
    let table_id = lake.table_id(table);
    let mut out = Vec::new();
    let mut section = |name: &str, lines: Vec<String>| {
        out.push(format!("-- {name}"));
        out.extend(lines);
    };
    section(
        "snapshots",
        dump(
            lake,
            "SELECT s.snapshot_id, s.schema_version, s.next_catalog_id, s.next_file_id, \
             c.changes_made FROM ducklake_snapshot s LEFT JOIN ducklake_snapshot_changes c \
             USING (snapshot_id) ORDER BY 1",
        )
        .await,
    );
    section(
        "data files",
        dump(
            lake,
            &format!(
                "SELECT data_file_id, begin_snapshot, end_snapshot, record_count, row_id_start, \
                 partition_id FROM ducklake_data_file WHERE table_id = {table_id} ORDER BY 1"
            ),
        )
        .await,
    );
    section(
        "delete files",
        dump(
            lake,
            &format!(
                "SELECT delete_file_id, data_file_id, begin_snapshot, end_snapshot, \
                 delete_count, partial_max FROM ducklake_delete_file WHERE table_id = \
                 {table_id} ORDER BY 1"
            ),
        )
        .await,
    );
    section(
        "table stats",
        dump(
            lake,
            &format!(
                "SELECT record_count, next_row_id FROM ducklake_table_stats WHERE table_id = \
                 {table_id}"
            ),
        )
        .await,
    );
    let inlined = dump(
        lake,
        &format!(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND (name LIKE \
             'ducklake_inlined_data_{table_id}_%' OR name = \
             'ducklake_inlined_delete_{table_id}') ORDER BY 1"
        ),
    )
    .await;
    for name in inlined {
        let rows = dump(lake, &format!("SELECT * FROM \"{name}\" ORDER BY 1, 2, 3")).await;
        section(&name, rows);
    }
    let mut files: Vec<String> = parquet_files(&lake.data)
        .into_iter()
        .map(|path| {
            let file = std::fs::File::open(&path).unwrap();
            let reader =
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                    .unwrap()
                    .build()
                    .unwrap();
            let batches: Vec<RecordBatch> = reader.map(Result::unwrap).collect();
            // A delete file names its data file, by a name drawn at random.
            let rows: Vec<String> = lines(&batches, false)
                .into_iter()
                .map(|row| unnamed(&row.replace(lake.data.to_str().unwrap(), "<data>")))
                .collect();
            digest(&rows)
        })
        .collect();
    files.sort();
    section("files", files);
    section("rows", vec![digest(&lake.rows(table).await)]);
    out
}

/// `rows`, in order, as their count and an FNV-1a digest of their text, so
/// the recorded outcome stays small.
fn digest(rows: &[String]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for row in rows {
        for byte in row.bytes().chain(std::iter::once(b'\n')) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{} rows, digest {hash:016x}", rows.len())
}

/// `text` with every UUID in it (a file's name) replaced by `<uuid>`.
fn unnamed(text: &str) -> String {
    let bytes = text.as_bytes();
    let is_uuid = |at: usize| {
        bytes.len() >= at + 36
            && bytes[at..at + 36].iter().enumerate().all(|(i, b)| match i {
                8 | 13 | 18 | 23 => *b == b'-',
                _ => b.is_ascii_hexdigit(),
            })
    };
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    while at < bytes.len() {
        if is_uuid(at) {
            out.push_str("<uuid>");
            at += 36;
        } else {
            let ch = text[at..].chars().next().unwrap();
            out.push(ch);
            at += ch.len_utf8();
        }
    }
    out
}

/// The Parquet files under `dir`, recursively.
fn parquet_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                files.push(path);
            }
        }
    }
    files
}

async fn restore(lake: &Lake, table: &str, mark: i64, options: &RestoreOptions) -> RestoreResult {
    let (ctx, handle) = lake.table(table).await;
    Box::pin(handle.restore_rows_to_with(&ctx.state(), mark, options.clone()))
        .await
        .unwrap()
}

/// `main.<table>` of `lake`, writable, through a catalog with `options`.
async fn table_with(
    lake: &Lake,
    table: &str,
    options: DuckLakeWriteOptions,
) -> (SessionContext, DuckLakeTable) {
    let ctx = SessionContext::new();
    DuckLakeCatalog::register(&ctx, "lake", lake.catalog().with_write_options(options));
    let provider = ctx
        .catalog("lake")
        .unwrap()
        .schema("main")
        .unwrap()
        .table(table)
        .await
        .unwrap()
        .unwrap();
    let table = (provider.as_ref() as &dyn std::any::Any)
        .downcast_ref::<DuckLakeTable>()
        .unwrap()
        .clone();
    (ctx, table)
}

/// `(id, v)` rows of `width`-character values.
fn wide(ids: std::ops::RangeInclusive<i64>, width: usize) -> RecordBatch {
    let ids: Vec<i64> = ids.collect();
    let values: Vec<String> = ids.iter().map(|id| format!("{id:0>width$}")).collect();
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("v", DataType::Utf8, true),
        ])),
        vec![Arc::new(Int64Array::from(ids)), Arc::new(StringArray::from(values))],
    )
    .unwrap()
}

/// Histories over which restores remove and restore rows every way they
/// can, each restored more than once, at inlining limits 0 and 5: appends,
/// updates and deletes (inlined, in delete files and rewritten delete files)
/// of Parquet and inlined rows, files added since the mark with deletions of
/// their own, a flush, merges and a rewrite, and restored rows written to
/// several files.
async fn histories(options: &RestoreOptions) -> Vec<(String, Lake)> {
    let mut out = Vec::new();
    for limit in [0usize, 5] {
        // Deletes, updates and appends of Parquet and inlined rows.
        let lake = sqlite()(Some(limit)).await;
        create(&lake, "t").await;
        lake.append_parquet("t", &batch(1..=40, "a")).await;
        lake.append("t", &batch(41..=43, "i")).await;
        lake.sql("DELETE FROM lake.main.t WHERE id % 7 = 0")
            .await
            .unwrap();
        let m1 = lake.head();
        lake.sql("DELETE FROM lake.main.t WHERE id BETWEEN 10 AND 30 OR id = 42")
            .await
            .unwrap();
        lake.sql("UPDATE lake.main.t SET v = 'u' WHERE id IN (2, 3, 41)")
            .await
            .unwrap();
        lake.append_parquet("t", &batch(100..=120, "b")).await;
        lake.sql("DELETE FROM lake.main.t WHERE id IN (101, 102, 119)")
            .await
            .unwrap();
        lake.append("t", &batch(200..=201, "j")).await;
        let m2 = lake.head();
        lake.sql("DELETE FROM lake.main.t WHERE id IN (1, 4, 110, 200)")
            .await
            .unwrap();
        lake.append_parquet("t", &batch(300..=330, "c")).await;
        lake.sql("DELETE FROM lake.main.t WHERE id BETWEEN 300 AND 325")
            .await
            .unwrap();
        restore(&lake, "t", m2, options).await;
        restore(&lake, "t", m1, options).await;
        out.push((format!("mixes, limit {limit}"), lake));

        // A flush, merges and a rewrite inside the window.
        let lake = sqlite()(Some(limit)).await;
        create(&lake, "t").await;
        for start in [1, 4, 7, 10] {
            lake.append("t", &batch(start..start + 3, "i")).await;
        }
        lake.append_parquet("t", &batch(50..=59, "p")).await;
        lake.append_parquet("t", &batch(60..=69, "p")).await;
        let m1 = lake.head();
        let always =
            DuckLakeWriteOptions::default().with_inlined_flush_policy(InlinedFlushPolicy::always());
        let (ctx, table) = table_with(&lake, "t", always.clone()).await;
        table
            .merge_adjacent_files(&ctx.state(), MergeOptions::default())
            .await
            .unwrap();
        lake.sql("DELETE FROM lake.main.t WHERE id IN (2, 51)")
            .await
            .unwrap();
        lake.append("t", &batch(80..=82, "j")).await;
        let m2 = lake.head();
        let (ctx, table) = table_with(&lake, "t", always).await;
        table
            .merge_adjacent_files(&ctx.state(), MergeOptions::default())
            .await
            .unwrap();
        lake.sql("DELETE FROM lake.main.t WHERE id BETWEEN 60 AND 66")
            .await
            .unwrap();
        let (ctx, table) = lake.table("t").await;
        table
            .rewrite_data_files(
                &ctx.state(),
                RewriteOptions {
                    delete_threshold: 0.0,
                    data_file_ids: None,
                    sort: None,
                    target_file_size: None,
                },
            )
            .await
            .unwrap();
        lake.sql("UPDATE lake.main.t SET v = 'late' WHERE id = 80")
            .await
            .unwrap();
        restore(&lake, "t", m2, options).await;
        restore(&lake, "t", m1, options).await;
        out.push((format!("flush and compaction, limit {limit}"), lake));

        // Many rows over several files, restored into several files.
        let lake = sqlite()(Some(limit)).await;
        create(&lake, "t").await;
        lake.append_parquet("t", &wide(1..=3000, 64)).await;
        lake.append_parquet("t", &wide(3001..=6000, 64)).await;
        lake.sql("DELETE FROM lake.main.t WHERE id % 3 = 0")
            .await
            .unwrap();
        let mark = lake.head();
        lake.sql("DELETE FROM lake.main.t WHERE id % 2 = 0")
            .await
            .unwrap();
        lake.sql("UPDATE lake.main.t SET v = 'u' WHERE id > 5000")
            .await
            .unwrap();
        lake.append_parquet("t", &wide(7000..=7400, 8)).await;
        lake.sql("DELETE FROM lake.main.t WHERE id BETWEEN 7000 AND 7395")
            .await
            .unwrap();
        let mut write = DuckLakeWriteOptions::default();
        write.target_file_size = Some(4096);
        write.max_row_group_rows = Some(64);
        let (ctx, table) = table_with(&lake, "t", write).await;
        Box::pin(table.restore_rows_to_with(&ctx.state(), mark, options.clone()))
            .await
            .unwrap();
        out.push((format!("several files, limit {limit}"), lake));
    }
    out
}

/// The outcome of [`histories`], as this crate's restore left it before its
/// memory was charged to the session's pool. Rewrite it with
/// `RESTORE_PARITY_BLESS=1`, only for a change meant to change what a
/// restore writes.
const RECORDED: &str = include_str!("fixtures/restore_parity.txt");

/// Restores over [`histories`] leave exactly the recorded catalog rows,
/// files and rows. Guards against bounding what a restore holds changing
/// what it writes: the order its deletions are recorded and committed in,
/// which files end, and the rows and row groups of the files it writes.
#[tokio::test(flavor = "multi_thread")]
async fn restores_leave_the_recorded_outcome() {
    check_recorded(&RestoreOptions::default()).await;
}

/// The same restores, each data file read in batches of about 2 KiB by its
/// own footer (a few rows of the wide files, hundreds of the narrow), leave
/// the same rows with the same row ids at every snapshot of each history,
/// and the same catalog rows wherever the restored rows fit one file. (Where
/// they roll over a target file size, a file rolls at a batch boundary, so
/// smaller batches can cut them into more files, as a smaller session batch
/// size does.) Guards against a batch size that changes the rows a restore
/// writes.
#[tokio::test(flavor = "multi_thread")]
async fn batches_sized_per_file_restore_the_same_rows() {
    let sized = RestoreOptions::default().with_batch_target_bytes(2048);
    let default = histories(&RestoreOptions::default()).await;
    let sized = histories(&sized).await;
    for ((name, want), (_, got)) in default.iter().zip(&sized) {
        for snapshot in 1..=want.head() {
            assert_eq!(
                got.rows_at("t", Some(snapshot)).await,
                want.rows_at("t", Some(snapshot)).await,
                "{name}, snapshot {snapshot}"
            );
        }
        if !name.starts_with("several files") {
            assert_eq!(outcome(got, "t").await, outcome(want, "t").await, "{name}");
        }
    }
}

/// Restores over [`histories`] under `options` leave the recorded outcome
/// (or, with `RESTORE_PARITY_BLESS`, record it).
async fn check_recorded(options: &RestoreOptions) {
    let mut found = Vec::new();
    for (name, lake) in histories(options).await {
        found.push(format!("== {name}"));
        found.extend(outcome(&lake, "t").await);
    }
    let found = found.join("\n") + "\n";
    if std::env::var_os("RESTORE_PARITY_BLESS").is_some() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/it/fixtures/restore_parity.txt");
        std::fs::write(path, &found).unwrap();
        return;
    }
    if found != RECORDED {
        let (line, (want, got)) = RECORDED
            .lines()
            .zip(found.lines())
            .enumerate()
            .find(|(_, (want, got))| want != got)
            .unwrap_or((0, ("<length>", "<length>")));
        panic!(
            "the outcome differs from the recorded one at line {line}:\n want {want}\n got  {got}"
        );
    }
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

/// A table of 10 Parquet files of 100,000 rows each, nine in ten of whose
/// rows were deleted after the mark, every file then carrying a delete file
/// of 90,000 positions; and 10 files of 100,000 rows added after the mark,
/// one row of each then deleted, inlined. A restore inserts 900,000 rows
/// again and deletes 999,990.
async fn mostly_deleted(limit: usize) -> (Lake, i64) {
    let lake = sqlite()(Some(limit)).await;
    create(&lake, "t").await;
    for file in 0..10i64 {
        lake.append_parquet("t", &batch(file * 100_000..(file + 1) * 100_000, "a"))
            .await;
    }
    let mark = lake.head();
    lake.sql("DELETE FROM lake.main.t WHERE id % 10 <> 0")
        .await
        .unwrap();
    // Ten more files since, each with one row deleted, inlined: the restore
    // deletes every other row of each, position by position.
    for file in 10..20i64 {
        lake.append_parquet("t", &batch(file * 100_000..(file + 1) * 100_000, "b"))
            .await;
    }
    let deleted: Vec<String> = (10..20i64)
        .map(|file| (file * 100_000).to_string())
        .collect();
    lake.sql(&format!(
        "DELETE FROM lake.main.t WHERE id IN ({})",
        deleted.join(", ")
    ))
    .await
    .unwrap();
    (lake, mark)
}

/// A restore that deletes 999,990 rows position by position and inserts
/// 900,000 again, files compared two at a time and positions logged past
/// 2 MiB a log, allocates at most 15 MiB at once: the positions it handles take about 30 MB as lists, and more as the
/// sets it compares them in, so it holds them for a few files at a time and
/// logs the rest to disk. Before its positions were logged, it held every
/// file's until the commit and allocated 27.7 MB at once here. Guards against
/// a restore that keeps every file's positions or delete map to the commit.
#[test]
fn a_large_restore_holds_a_few_files_positions_at_a_time() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (lake, mark) = rt.block_on(mostly_deleted(10));
    let ctx = SessionContext::new_with_config(
        datafusion::prelude::SessionConfig::new().with_target_partitions(2),
    );
    let table = rt.block_on(crate::keyed_bounded_tests::table_in(&lake, &ctx, "t"));
    let state = ctx.state();
    let options = RestoreOptions::default().with_position_buffer_bytes(2 << 20);
    let (result, measured) = crate::test_alloc::measure(|| {
        rt.block_on(Box::pin(table.restore_rows_to_with(&state, mark, options)))
    });
    let result = result.unwrap();
    assert_eq!(
        (result.rows_removed, result.rows_restored),
        (999_990, 900_000)
    );
    assert!(
        measured.peak < 15 << 20,
        "{} bytes allocated at once",
        measured.peak
    );
    assert_eq!(
        rt.block_on(lake.rows("t")),
        rt.block_on(lake.rows_at("t", Some(mark)))
    );
}

/// The same restore on a session whose memory pool is a fair pool large
/// enough for it: the pool sees what the restore holds of its positions (its
/// logs' buffers fill), and is empty once it returns.
#[tokio::test(flavor = "multi_thread")]
async fn the_session_pool_sees_a_restores_positions() {
    let (lake, mark) = mostly_deleted(10).await;
    let pool = crate::keyed_bounded_tests::TrackingPool::new(1 << 30);
    let ctx = pool.session();
    let table = crate::keyed_bounded_tests::table_in(&lake, &ctx, "t").await;
    let expected = lake.rows_at("t", Some(mark)).await;
    let result = Box::pin(table.restore_rows_to(&ctx.state(), mark))
        .await
        .unwrap();
    assert_eq!(
        (result.rows_removed, result.rows_restored),
        (999_990, 900_000)
    );
    assert!(
        pool.peak() >= 2 << 20,
        "the pool saw at most {} bytes",
        pool.peak()
    );
    assert_eq!(pool.reserved(), 0);
    assert_eq!(lake.rows("t").await, expected);
}

/// A restore on a session whose pool is too small for it, at sizes from
/// 16 KiB up, fails with the pool's resources-exhausted error, under a
/// message saying what it could not hold, and commits and leaves nothing; or,
/// given enough, restores the mark's rows. The pool is empty after each.
/// Guards against a refusal that commits part of a restore, or leaves the
/// files it wrote behind.
#[tokio::test(flavor = "multi_thread")]
async fn a_session_pool_too_small_refuses_a_restore_cleanly() {
    let seed = || async {
        let lake = sqlite()(Some(5)).await;
        create(&lake, "t").await;
        for file in 0..3i64 {
            lake.append_parquet("t", &batch(file * 10_000..(file + 1) * 10_000, "a"))
                .await;
        }
        let mark = lake.head();
        lake.sql("DELETE FROM lake.main.t WHERE id % 3 <> 0")
            .await
            .unwrap();
        lake.append_parquet("t", &batch(50_000..60_000, "b")).await;
        lake.sql("DELETE FROM lake.main.t WHERE id = 50000")
            .await
            .unwrap();
        (lake, mark)
    };
    let mut refused = 0;
    let mut limit = 16 << 10;
    loop {
        let (lake, mark) = seed().await;
        let head = lake.head();
        let before = outcome(&lake, "t").await;
        let pool = crate::keyed_bounded_tests::TrackingPool::new(limit);
        let ctx = pool.session();
        let table = crate::keyed_bounded_tests::table_in(&lake, &ctx, "t").await;
        let restored = Box::pin(table.restore_rows_to(&ctx.state(), mark)).await;
        assert_eq!(pool.reserved(), 0, "under {limit} bytes: left reserved");
        match restored {
            Err(error) => {
                assert!(
                    crate::keyed_bounded_tests::refused_by_pool(&error),
                    "under {limit} bytes: {error}"
                );
                assert_eq!(lake.head(), head, "under {limit} bytes: committed");
                assert_eq!(outcome(&lake, "t").await, before, "under {limit} bytes");
                refused += 1;
            },
            Ok(_) => {
                assert_eq!(lake.rows("t").await, lake.rows_at("t", Some(mark)).await);
                break;
            },
        }
        limit *= 2;
        assert!(limit < 1 << 30, "no size let the restore through");
    }
    assert!(refused > 0, "the smallest pool refused nothing");
}
