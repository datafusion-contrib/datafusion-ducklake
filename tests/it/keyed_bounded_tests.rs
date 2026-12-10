//! Keyed mutations in bounded memory: the same history applied to two
//! catalogs, once with the staged rows held and the default options (which
//! match and record a small mutation in one pass), once read from an
//! execution plan under options small enough to cut the keys into many
//! chunks, spill the sort and spill the position log. Both must leave the
//! same rows with the same row ids and the same catalog rows.

#![cfg(all(feature = "write-sqlite", feature = "metadata-sqlite"))]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::array::{
    Array, ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray, StructArray,
};
use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::SessionContext;
use datafusion_ducklake::{DuckLakeError, KeyedMutationOptions, KeyedMutationResult, WriteMode};
use object_store::local::LocalFileSystem;
use sqlx::{AssertSqlSafe, Row, TypeInfo, ValueRef};

use crate::inlining_abstraction_tests::{Lake, batch, create, create_with, sqlite};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

/// A keyed mutation's kind and its staged rows.
#[derive(Clone)]
enum Op {
    Delete(Vec<RecordBatch>),
    Update(Vec<RecordBatch>),
    Upsert(Vec<RecordBatch>),
}

/// How a mutation is run.
#[derive(Clone)]
enum Run {
    /// The staged batches held, under the default options.
    Held,
    /// The staged batches read from a plan of two partitions, under `options`.
    Planned(KeyedMutationOptions),
}

/// Options that bound every buffer to almost nothing: chunks of `chunk_bytes`
/// (one key each at `1`), a sort that spills, a position log that spills a
/// run per position.
fn tiny(chunk_bytes: usize) -> KeyedMutationOptions {
    KeyedMutationOptions::default()
        .with_sort_memory_bytes(96 * 1024)
        .with_key_chunk_bytes(chunk_bytes)
        .with_position_buffer_bytes(1)
}

/// `batches` as a plan of two partitions, the batches in order across them.
fn plan(batches: &[RecordBatch]) -> Arc<dyn ExecutionPlan> {
    let schema = batches[0].schema();
    let split = batches.len().div_ceil(2);
    let partitions = [batches[..split].to_vec(), batches[split..].to_vec()];
    MemorySourceConfig::try_new_exec(&partitions, schema, None).unwrap()
}

async fn apply(
    lake: &Lake,
    table: &str,
    key: &[&str],
    op: &Op,
    run: &Run,
) -> Result<KeyedMutationResult, DuckLakeError> {
    let (ctx, table) = lake.table(table).await;
    let state = ctx.state();
    let mutation = table.keyed_mutation(key).with_concurrency(1);
    match (run, op.clone()) {
        (Run::Held, Op::Delete(rows)) => mutation.delete_by_keys(&state, rows).await,
        (Run::Held, Op::Update(rows)) => mutation.update_by_keys(&state, rows).await,
        (Run::Held, Op::Upsert(rows)) => mutation.upsert_by_keys(&state, rows).await,
        (Run::Planned(options), Op::Delete(rows)) => {
            mutation
                .with_options(options.clone())
                .delete_by_keys_from(&state, plan(&rows))
                .await
        },
        (Run::Planned(options), Op::Update(rows)) => {
            mutation
                .with_options(options.clone())
                .update_by_keys_from(&state, plan(&rows))
                .await
        },
        (Run::Planned(options), Op::Upsert(rows)) => {
            mutation
                .with_options(options.clone())
                .upsert_by_keys_from(&state, plan(&rows))
                .await
        },
    }
}

fn db(lake: &Lake) -> PathBuf {
    lake._dir.path().join("lake.db")
}

/// The rows `sql` returns from `lake`'s catalog database, one line each.
async fn dump(lake: &Lake, sql: &str) -> Vec<String> {
    let pool = sqlx::SqlitePool::connect(&format!("sqlite:{}", db(lake).display()))
        .await
        .unwrap();
    let rows = sqlx::query(AssertSqlSafe(sql.to_string()))
        .fetch_all(&pool)
        .await
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
    let lines = rows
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
    lines
}

/// Everything a keyed mutation writes to the catalog that does not name an
/// uploaded object or measure its bytes: the snapshot ledger, data files,
/// delete files, their statistics, inlined deletions, inlined rows and table
/// statistics; then the table's rows with their row ids.
async fn state_of(lake: &Lake, table: &str) -> Vec<String> {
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
        "file column stats",
        dump(
            lake,
            &format!(
                "SELECT data_file_id, column_id, value_count, null_count, min_value, max_value, \
                 contains_nan FROM ducklake_file_column_stats WHERE table_id = {table_id} \
                 ORDER BY 1, 2"
            ),
        )
        .await,
    );
    section(
        "delete files",
        dump(
            lake,
            &format!(
                "SELECT data_file_id, begin_snapshot, end_snapshot, delete_count, partial_max \
                 FROM ducklake_delete_file WHERE table_id = {table_id} ORDER BY 1, 2"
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
    section(
        "column stats",
        dump(
            lake,
            &format!(
                "SELECT column_id, contains_null, contains_nan, min_value, max_value FROM \
                 ducklake_table_column_stats WHERE table_id = {table_id} ORDER BY 1"
            ),
        )
        .await,
    );
    let inlined: Vec<String> = dump(
        lake,
        &format!(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND (name LIKE \
             'ducklake_inlined_data_{table_id}_%' OR name = \
             'ducklake_inlined_delete_{table_id}') ORDER BY 1"
        ),
    )
    .await;
    for name in inlined {
        // A file an update wrote holds its rows in the order they were
        // matched, which the chunking changes: a deletion's position in it is
        // checked through the rows it leaves, and counted here.
        let sql = if name.starts_with("ducklake_inlined_delete_") {
            format!(
                "SELECT file_id, begin_snapshot, count(*) FROM \"{name}\" GROUP BY 1, 2 \
                 ORDER BY 1, 2"
            )
        } else {
            format!("SELECT * FROM \"{name}\" ORDER BY 1, 2, 3")
        };
        let rows = dump(lake, &sql).await;
        section(&name, rows);
    }
    section("rows", lake.rows(table).await);
    out
}

/// Two catalogs built alike by `seed`, one per way of running.
async fn pair<F, Fut>(limit: usize, seed: F) -> [Lake; 2]
where
    F: Fn(Lake) -> Fut,
    Fut: std::future::Future<Output = Lake>,
{
    [seed(sqlite()(Some(limit)).await).await, seed(sqlite()(Some(limit)).await).await]
}

/// Apply `op` to both catalogs, the first held and the second planned under
/// `options`, and require the same outcome and the same state afterwards.
async fn both(
    lakes: &[Lake; 2],
    table: &str,
    key: &[&str],
    op: &Op,
    options: &KeyedMutationOptions,
    what: &str,
) -> Result<KeyedMutationResult, String> {
    let held = apply(&lakes[0], table, key, op, &Run::Held)
        .await
        .map_err(|error| error.to_string());
    let planned = apply(&lakes[1], table, key, op, &Run::Planned(options.clone()))
        .await
        .map_err(|error| error.to_string());
    assert_eq!(held, planned, "{what}: the outcome");
    let expected = state_of(&lakes[0], table).await;
    let found = state_of(&lakes[1], table).await;
    assert_eq!(
        expected,
        found,
        "{what}: the catalogs differ\n held:\n{}\n planned:\n{}",
        expected.join("\n"),
        found.join("\n")
    );
    held
}

/// xorshift64*: a reproducible stream for the generated histories.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn nullable_rows(ids: Vec<Option<i64>>, prefix: &str) -> RecordBatch {
    let values: Vec<String> = ids
        .iter()
        .enumerate()
        .map(|(row, id)| format!("{prefix}{}_{row}", id.unwrap_or(-1)))
        .collect();
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("v", DataType::Utf8, true),
        ])),
        vec![Arc::new(Int64Array::from(ids)), Arc::new(StringArray::from(values))],
    )
    .unwrap()
}

// ---------------------------------------------------------------------------
// Differential histories
// ---------------------------------------------------------------------------

/// Generated histories of deletes, updates and upserts over a table of
/// Parquet files and inlined rows, at inlining limits `0`, `3` and `10`, with
/// NULL keys, keys staged more than once and keys no row has: the planned run
/// under one-key chunks and spilling buffers leaves exactly what the held run
/// leaves, after every step. Guards against recording a file's deletions per
/// chunk (which would inline, or write a delete file, where the whole
/// mutation ends the file or passes the limit), against a new version taken
/// from another staged row than the last with its key, and against appended
/// rows leaving their arrival order.
#[tokio::test(flavor = "multi_thread")]
async fn generated_histories_match_under_tiny_buffers() {
    // How often the histories took each way a file's deletions are stored.
    let (mut ended, mut delete_files, mut inlined) = (0i64, 0i64, 0i64);
    for (seed, limit) in [(1u64, 0usize), (2, 3), (3, 10), (4, 3)] {
        let lakes = pair(limit, |lake| async move {
            create(&lake, "t").await;
            lake.append_parquet("t", &batch(0..8, "a")).await;
            lake.append_parquet("t", &batch(8..14, "b")).await;
            lake.append("t", &batch(14..17, "c")).await;
            lake.append_parquet("t", &batch(17..40, "d")).await;
            lake
        })
        .await;
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed);
        let chunk_bytes = [1, 1, 700, 3000][seed as usize - 1];
        for step in 0..14 {
            let staged = 1 + rng.below(12) as usize;
            let mut ids: Vec<Option<i64>> = (0..staged)
                .map(|_| match rng.below(10) {
                    0 => None,
                    // A key no row has, or only an earlier upsert appended.
                    1 => Some(40 + rng.below(8) as i64),
                    _ => Some(rng.below(40) as i64),
                })
                .collect();
            if rng.below(3) == 0 {
                // A run of neighbours, which ends a small file or passes the limit.
                let start = rng.below(30) as i64;
                ids.extend((start..start + 9).map(Some));
            }
            if rng.below(2) == 0 {
                let again = ids[rng.below(ids.len() as u64) as usize];
                ids.push(again);
            }
            let cut = ids.len() / 2;
            let prefix = format!("s{step}_");
            let rows = vec![
                nullable_rows(ids[..cut].to_vec(), &prefix),
                nullable_rows(ids[cut..].to_vec(), &format!("{prefix}x")),
            ];
            let op = match rng.below(3) {
                0 => Op::Delete(rows),
                1 => Op::Update(rows),
                _ => Op::Upsert(rows),
            };
            let what = format!("seed {seed}, limit {limit}, step {step}");
            both(&lakes, "t", &["id"], &op, &tiny(chunk_bytes), &what)
                .await
                .unwrap_or_else(|error| panic!("{what}: {error}"));
        }
        let count = async |sql: &str| -> i64 { dump(&lakes[1], sql).await[0].parse().unwrap() };
        ended +=
            count("SELECT count(*) FROM ducklake_data_file WHERE end_snapshot IS NOT NULL").await;
        delete_files += count("SELECT count(*) FROM ducklake_delete_file").await;
        if limit > 0 {
            let table_id = lakes[1].table_id("t");
            inlined += count(&format!(
                "SELECT count(*) FROM ducklake_inlined_delete_{table_id}"
            ))
            .await;
        }
    }
    assert!(
        ended > 0 && delete_files > 0 && inlined > 0,
        "the histories ended {ended} files, wrote {delete_files} delete files and inlined \
         {inlined} deletions"
    );
}

/// A delete of many keys spread over every file: the keys' sort spills (the
/// staged keys take several times the sort's memory), chunks hold a few
/// hundred keys, and each file's positions arrive over many chunks and spilled
/// runs. The files end, or get delete files, exactly as the held run's do.
/// Guards against a position lost or repeated between runs, and against the
/// spilling sort dropping or reordering keys.
#[tokio::test(flavor = "multi_thread")]
async fn a_spilled_sort_and_log_match_the_held_run() {
    let lakes = pair(5, |lake| async move {
        create(&lake, "t").await;
        for file in 0..4 {
            lake.append_parquet("t", &batch(file * 5000..(file + 1) * 5000, "a"))
                .await;
        }
        lake
    })
    .await;
    let options = KeyedMutationOptions::default()
        .with_sort_memory_bytes(256 * 1024)
        .with_key_chunk_bytes(96 * 1024)
        .with_position_buffer_bytes(1024);
    // Every row of the last file, every third row of the others, in an order
    // far from sorted, staged in batches of 1000.
    let mut ids: Vec<i64> = (0..15_000).filter(|id| id % 3 == 0).collect();
    ids.extend(15_000..20_000);
    let mut rng = Rng(7);
    for at in (1..ids.len()).rev() {
        ids.swap(at, rng.below(at as u64 + 1) as usize);
    }
    let staged = |prefix: &str| -> Vec<RecordBatch> {
        ids.chunks(1000)
            .map(|ids| batch(ids.iter().copied(), prefix))
            .collect()
    };
    let updated = both(
        &lakes,
        "t",
        &["id"],
        &Op::Update(staged("u")),
        &options,
        "update",
    )
    .await
    .unwrap();
    assert_eq!(updated.rows_updated, 10_000);
    let deleted = both(
        &lakes,
        "t",
        &["id"],
        &Op::Delete(staged("")),
        &options,
        "delete",
    )
    .await
    .unwrap();
    assert_eq!(deleted.rows_deleted, 10_000);
    let upserted = both(
        &lakes,
        "t",
        &["id"],
        &Op::Upsert(staged("n")),
        &options,
        "upsert",
    )
    .await
    .unwrap();
    assert_eq!((upserted.rows_deleted, upserted.rows_inserted), (0, 10_000));
    assert_eq!(lakes[1].rows("t").await.len(), 20_000);
}

/// An upsert into a table with a `SET SORTED BY` order, with `sort_on_insert`
/// on and off, at an inlining limit the appended rows pass and one they do
/// not: the planned run, whose rows above the limit go through the spilling
/// sort, gives every appended row the row id the held run gives it. Rows
/// share sort keys, so the order of equal keys shows. Guards against the
/// streamed sort ordering ties differently from the insert's stable sort, and
/// against sorting where the insert does not.
#[tokio::test(flavor = "multi_thread")]
async fn a_sorted_upsert_keeps_the_inserts_layout() {
    let rows = |ids: Vec<i64>, prefix: &str| {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, true),
                Field::new("v", DataType::Utf8, true),
            ])),
            vec![
                Arc::new(Int64Array::from(ids.clone())) as ArrayRef,
                // Three sort keys over all the rows.
                Arc::new(StringArray::from(
                    ids.iter()
                        .map(|id| format!("{prefix}{}", id % 3))
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap()
    };
    for (limit, sort_on_insert) in [(0, true), (4, true), (4, false), (50, true), (50, false)] {
        let lakes = pair(limit, |lake| async move {
            create(&lake, "t").await;
            lake.sql("ALTER TABLE lake.main.t SET SORTED BY (v DESC)")
                .await
                .unwrap();
            lake.writer
                .set_table_setting(
                    lake.table_id("t"),
                    "sort_on_insert",
                    if sort_on_insert {
                        "true"
                    } else {
                        "false"
                    },
                )
                .unwrap();
            lake.append_parquet("t", &batch(0..6, "a")).await;
            lake
        })
        .await;
        let staged = vec![rows(vec![9, 3, 12, 4, 7], "z"), rows(vec![1, 20, 5, 13, 2, 6], "z")];
        let what = format!("limit {limit}, sort_on_insert {sort_on_insert}");
        let result = both(&lakes, "t", &["id"], &Op::Upsert(staged), &tiny(1), &what)
            .await
            .unwrap();
        assert_eq!(
            (result.rows_deleted, result.rows_inserted),
            (5, 11),
            "{what}"
        );
    }
}

/// Keys of two columns, with a NULL in either, staged out of order: matched
/// on both columns in chunks of one key and of a few. Guards against chunks
/// cut inside a composite key's columns, or bounds taken from another chunk.
#[tokio::test(flavor = "multi_thread")]
async fn composite_keys_match_in_chunks() {
    let schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("region", DataType::Utf8, true),
        Field::new("id", DataType::Int64, true),
        Field::new("v", DataType::Utf8, true),
    ]));
    let rows = {
        let schema = Arc::clone(&schema);
        move |keys: &[(Option<&str>, Option<i64>)], prefix: &str| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(
                        keys.iter().map(|(region, _)| *region).collect::<Vec<_>>(),
                    )) as ArrayRef,
                    Arc::new(Int64Array::from(
                        keys.iter().map(|(_, id)| *id).collect::<Vec<_>>(),
                    )),
                    Arc::new(StringArray::from(
                        (0..keys.len())
                            .map(|row| format!("{prefix}{row}"))
                            .collect::<Vec<_>>(),
                    )),
                ],
            )
            .unwrap()
        }
    };
    for chunk_bytes in [1, 400] {
        let seed_rows = rows.clone();
        let lakes = pair(2, |lake| {
            let rows = seed_rows.clone();
            async move {
                create_with(
                    &lake,
                    "p",
                    &[("region", DataType::Utf8), ("id", DataType::Int64), ("v", DataType::Utf8)],
                )
                .unwrap();
                lake.sql("ALTER TABLE lake.main.p SET PARTITIONED BY (region)")
                    .await
                    .unwrap();
                lake.append_parquet(
                    "p",
                    &rows(
                        &[
                            (Some("eu"), Some(1)),
                            (Some("eu"), Some(2)),
                            (Some("us"), Some(1)),
                            (Some("us"), Some(2)),
                            (Some("us"), Some(3)),
                            (None, Some(1)),
                            (Some("eu"), None),
                        ],
                        "a",
                    ),
                )
                .await;
                lake.append(
                    "p",
                    &rows(&[(Some("ap"), Some(1)), (Some("us"), Some(9))], "b"),
                )
                .await;
                lake
            }
        })
        .await;
        let key = ["region", "id"];
        // A row moves partition only through an upsert; the update keeps its key.
        let staged = vec![
            rows(
                &[
                    (Some("us"), Some(2)),
                    (None, Some(1)),
                    (Some("eu"), Some(1)),
                    (Some("zz"), Some(1)),
                ],
                "u",
            ),
            rows(
                &[(Some("eu"), None), (Some("ap"), Some(1)), (Some("us"), Some(2))],
                "w",
            ),
        ];
        let what = format!("chunks of {chunk_bytes} bytes");
        let updated = both(
            &lakes,
            "p",
            &key,
            &Op::Update(staged.clone()),
            &tiny(chunk_bytes),
            &what,
        )
        .await
        .unwrap();
        assert_eq!(updated.rows_updated, 3, "{what}: NULL keys match nothing");
        let upserted = both(
            &lakes,
            "p",
            &key,
            &Op::Upsert(staged.clone()),
            &tiny(chunk_bytes),
            &what,
        )
        .await
        .unwrap();
        assert_eq!(
            (upserted.rows_deleted, upserted.rows_inserted),
            (3, 7),
            "{what}"
        );
        let deleted = both(
            &lakes,
            "p",
            &key,
            &Op::Delete(staged),
            &tiny(chunk_bytes),
            &what,
        )
        .await
        .unwrap();
        // The upsert appended (us, 2) twice.
        assert_eq!(deleted.rows_deleted, 5, "{what}");
    }
}

/// Float keys, compared as DuckDB's `DISTINCT` compares them: NaNs of
/// different payloads are one key and `-0.0` is `0.0`, so staged rows that
/// differ only so are duplicates, sorted together, and the last staged wins;
/// refused when duplicates are. Guards against the sort ordering a key's
/// bit patterns apart, which would leave both in the key stream.
#[tokio::test(flavor = "multi_thread")]
async fn float_keys_match_and_collapse_numerically() {
    let schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Float64, true),
        Field::new("v", DataType::Utf8, true),
    ]));
    let rows = {
        let schema = Arc::clone(&schema);
        move |keys: Vec<Option<f64>>, prefix: &str| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Float64Array::from(keys.clone())) as ArrayRef,
                    Arc::new(StringArray::from(
                        (0..keys.len())
                            .map(|row| format!("{prefix}{row}"))
                            .collect::<Vec<_>>(),
                    )),
                ],
            )
            .unwrap()
        }
    };
    let other_nan = f64::from_bits(0x7ff8_0000_0000_0001);
    assert!(other_nan.is_nan());
    let seed_rows = rows.clone();
    let lakes = pair(0, |lake| {
        let rows = seed_rows.clone();
        async move {
            create_with(
                &lake,
                "f",
                &[("k", DataType::Float64), ("v", DataType::Utf8)],
            )
            .unwrap();
            lake.append_parquet(
                "f",
                &rows(
                    vec![
                        Some(0.0),
                        Some(1.5),
                        Some(f64::NAN),
                        None,
                        Some(f64::INFINITY),
                        Some(-2.0),
                    ],
                    "a",
                ),
            )
            .await;
            lake
        }
    })
    .await;
    let staged = vec![
        rows(vec![Some(f64::NAN), Some(-0.0), Some(7.0)], "u"),
        rows(
            vec![Some(0.0), None, Some(other_nan), Some(f64::INFINITY)],
            "w",
        ),
    ];
    let updated = both(
        &lakes,
        "f",
        &["k"],
        &Op::Update(staged.clone()),
        &tiny(1),
        "update",
    )
    .await
    .unwrap();
    assert_eq!(updated.rows_updated, 3);
    let values: Vec<String> = lakes[1]
        .rows("f")
        .await
        .iter()
        .map(|row| row.rsplit(',').next().unwrap().to_string())
        .collect();
    assert_eq!(
        values,
        ["w0", "a1", "w2", "a3", "w3", "a5"],
        "each matched row took the last staged row with its key"
    );
    let deleted = both(&lakes, "f", &["k"], &Op::Delete(staged), &tiny(1), "delete")
        .await
        .unwrap();
    assert_eq!(deleted.rows_deleted, 3);
}

/// A struct key with a float field: matched field by field, floats
/// numerically, a NULL struct matching nothing. Guards against a nested key
/// encoded differently for the sort than for the match.
#[tokio::test(flavor = "multi_thread")]
async fn nested_keys_match_in_chunks() {
    let fields: Fields =
        vec![Field::new("a", DataType::Int64, true), Field::new("b", DataType::Float64, true)]
            .into();
    let schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Struct(fields.clone()), true),
        Field::new("v", DataType::Utf8, true),
    ]));
    let rows = {
        let schema = Arc::clone(&schema);
        let fields = fields.clone();
        move |keys: Vec<Option<(i64, f64)>>, prefix: &str| {
            let valid: Vec<bool> = keys.iter().map(Option::is_some).collect();
            let key = StructArray::new(
                fields.clone(),
                vec![
                    Arc::new(Int64Array::from(
                        keys.iter()
                            .map(|key| key.map(|key| key.0))
                            .collect::<Vec<_>>(),
                    )) as ArrayRef,
                    Arc::new(Float64Array::from(
                        keys.iter()
                            .map(|key| key.map(|key| key.1))
                            .collect::<Vec<_>>(),
                    )),
                ],
                Some(valid.into()),
            );
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(key) as ArrayRef,
                    Arc::new(StringArray::from(
                        (0..keys.len())
                            .map(|row| format!("{prefix}{row}"))
                            .collect::<Vec<_>>(),
                    )),
                ],
            )
            .unwrap()
        }
    };
    let seed_rows = rows.clone();
    let key_type = DataType::Struct(fields.clone());
    let lakes = pair(0, |lake| {
        let rows = seed_rows.clone();
        let key_type = key_type.clone();
        async move {
            create_with(&lake, "n", &[("k", key_type), ("v", DataType::Utf8)]).unwrap();
            lake.append_parquet(
                "n",
                &rows(
                    vec![Some((1, 0.0)), Some((1, 2.5)), Some((2, f64::NAN)), None, Some((3, 1.0))],
                    "a",
                ),
            )
            .await;
            lake
        }
    })
    .await;
    let staged = vec![
        rows(vec![Some((2, f64::NAN)), Some((9, 9.0)), None], "u"),
        rows(vec![Some((1, -0.0)), Some((3, 1.0)), Some((1, 0.0))], "w"),
    ];
    let updated = both(
        &lakes,
        "n",
        &["k"],
        &Op::Update(staged.clone()),
        &tiny(1),
        "update",
    )
    .await
    .unwrap();
    assert_eq!(updated.rows_updated, 3);
    let deleted = both(&lakes, "n", &["k"], &Op::Delete(staged), &tiny(1), "delete")
        .await
        .unwrap();
    assert_eq!(deleted.rows_deleted, 3);
    assert_eq!(lakes[1].rows("n").await.len(), 2);
}

/// A key staged in the last row of one batch and the first of the next, and
/// keys whose rows sit at both ends of every chunk: the later row wins
/// whichever chunk size cuts between them. Guards against the last row of a
/// key being lost where a batch or chunk boundary separates its rows.
#[tokio::test(flavor = "multi_thread")]
async fn duplicates_across_batches_and_chunk_edges() {
    for chunk_bytes in [1, 300, 650, 1 << 20] {
        let lakes = pair(3, |lake| async move {
            create(&lake, "t").await;
            lake.append_parquet("t", &batch(0..10, "a")).await;
            lake.append("t", &batch(10..12, "b")).await;
            lake
        })
        .await;
        let staged = vec![
            batch([4, 2, 9, 7], "first"),
            batch([7, 0, 2, 11], "second"),
            batch([11, 5, 4], "third"),
        ];
        let what = format!("chunks of {chunk_bytes} bytes");
        let updated = both(
            &lakes,
            "t",
            &["id"],
            &Op::Update(staged),
            &tiny(chunk_bytes),
            &what,
        )
        .await
        .unwrap();
        assert_eq!(updated.rows_updated, 7, "{what}");
        let values: std::collections::BTreeMap<String, String> = lakes[1]
            .rows("t")
            .await
            .iter()
            .map(|row| {
                let cells: Vec<&str> = row.split(',').collect();
                (cells[1].to_string(), cells[2].to_string())
            })
            .collect();
        for (id, value) in [("2", "second2"), ("4", "third4"), ("7", "second7"), ("11", "third11")]
        {
            assert_eq!(values[id], value, "{what}: the last staged row wins");
        }
    }
}

/// A plan whose schema lacks a column, or holds one of a type that does not
/// widen to the table's, is refused before it is run; a NULL in a NOT NULL
/// column of an upserted row fails the upsert before anything is written.
/// Guards against a planned mutation checking its rows later than a held
/// one does.
#[tokio::test(flavor = "multi_thread")]
async fn planned_rows_are_checked_before_anything_is_written() {
    let lake = sqlite()(Some(0)).await;
    let columns = [("id", DataType::Int64), ("v", DataType::Utf8)]
        .map(|(name, data_type)| {
            datafusion_ducklake::metadata_writer::ColumnDef::from_arrow(name, &data_type, false)
                .unwrap()
        })
        .to_vec();
    let setup = lake
        .writer
        .begin_write_transaction("main", "t", &columns, WriteMode::Replace)
        .unwrap();
    lake.writer
        .publish_snapshot(
            setup.table_id,
            "main",
            "t",
            setup.snapshot_id,
            WriteMode::Replace,
            setup.base_snapshot_id,
            &columns,
            &setup.field_ids,
        )
        .unwrap();
    let not_null = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Utf8, false),
        ])),
        batch(1..=2, "a").columns().to_vec(),
    )
    .unwrap();
    lake.append_parquet("t", &not_null).await;
    let before = state_of(&lake, "t").await;
    let files_before = walk_files(&lake.data);
    let (ctx, table) = lake.table("t").await;
    let state = ctx.state();
    let text_ids = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, true),
            Field::new("v", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["1"])) as ArrayRef,
            Arc::new(StringArray::from(vec!["x"])),
        ],
    )
    .unwrap();
    let wrong_type = table
        .keyed_mutation(&["id"])
        .upsert_by_keys_from(&state, plan(&[text_ids]))
        .await
        .unwrap_err();
    assert!(
        wrong_type
            .to_string()
            .contains("column `id`: expected Int64, got Utf8"),
        "{wrong_type}"
    );
    let only_ids = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)])),
        vec![Arc::new(Int64Array::from(vec![1])) as ArrayRef],
    )
    .unwrap();
    let missing = table
        .keyed_mutation(&["id"])
        .update_by_keys_from(&state, plan(&[only_ids]))
        .await
        .unwrap_err();
    assert!(
        missing.to_string().contains("staged rows have 1 columns"),
        "{missing}"
    );
    let null_value = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("v", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![1, 5, 6])) as ArrayRef,
            Arc::new(StringArray::from(vec![Some("x"), Some("y"), None])),
        ],
    )
    .unwrap();
    for op in [Op::Upsert(vec![null_value.clone()]), Op::Update(vec![null_value.clone()])] {
        // The upsert is refused first, against the table as seeded.
        let update = matches!(op, Op::Update(_));
        let outcome = apply(&lake, "t", &["id"], &op, &Run::Planned(tiny(1))).await;
        if update {
            // The NULL is in a row that matches nothing, so it is never written.
            assert_eq!(outcome.unwrap().rows_updated, 1);
            continue;
        }
        let refused = outcome.unwrap_err();
        assert!(
            refused
                .to_string()
                .contains("NOT NULL constraint failed: v"),
            "{refused}"
        );
        assert_eq!(state_of(&lake, "t").await, before);
        assert_eq!(walk_files(&lake.data), files_before);
    }
}

// ---------------------------------------------------------------------------
// Failures
// ---------------------------------------------------------------------------

/// Every file under `dir`, sorted.
fn walk_files(dir: &std::path::Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                out.extend(walk_files(&path));
            } else {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// A local store that refuses every read once an upload has started.
struct ReadsFailAfterAnUpload {
    inner: LocalFileSystem,
    uploads: AtomicUsize,
    refused: AtomicUsize,
}

impl ReadsFailAfterAnUpload {
    fn new() -> Self {
        Self {
            inner: LocalFileSystem::new(),
            uploads: AtomicUsize::new(0),
            refused: AtomicUsize::new(0),
        }
    }
}

impl std::fmt::Debug for ReadsFailAfterAnUpload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ReadsFailAfterAnUpload")
    }
}

impl std::fmt::Display for ReadsFailAfterAnUpload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ReadsFailAfterAnUpload")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for ReadsFailAfterAnUpload {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.uploads.fetch_add(1, Ordering::SeqCst);
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.uploads.fetch_add(1, Ordering::SeqCst);
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        if self.uploads.load(Ordering::SeqCst) > 0 {
            self.refused.fetch_add(1, Ordering::SeqCst);
            return Err(object_store::Error::Generic {
                store: "ReadsFailAfterAnUpload",
                source: format!("injected read failure of {location}").into(),
            });
        }
        self.inner.get_opts(location, options).await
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

/// Two data files of ten rows, each with a live delete file, at `limit`.
async fn two_files_with_delete_files(limit: usize) -> Lake {
    let lake = sqlite()(Some(0)).await;
    create(&lake, "t").await;
    lake.append_parquet("t", &batch(1..=10, "a")).await;
    lake.append_parquet("t", &batch(11..=20, "b")).await;
    let (ctx, table) = lake.table("t").await;
    table
        .keyed_mutation(&["id"])
        .delete_by_keys(&ctx.state(), vec![batch([1, 11], "")])
        .await
        .unwrap();
    assert_eq!(lake.delete_files("t"), 2);
    lake.writer
        .set_table_setting(
            lake.table_id("t"),
            "data_inlining_row_limit",
            &limit.to_string(),
        )
        .unwrap();
    lake
}

/// A session reading one file at a time through `store`.
async fn session_over(
    lake: &Lake,
    store: Arc<ReadsFailAfterAnUpload>,
) -> (SessionContext, datafusion_ducklake::DuckLakeTable) {
    let (ctx, table) = lake.table("t").await;
    ctx.sql("SET datafusion.execution.target_partitions = 1")
        .await
        .unwrap();
    ctx.runtime_env().register_object_store(
        datafusion::execution::object_store::ObjectStoreUrl::local_filesystem().as_ref(),
        store,
    );
    (ctx, table)
}

/// A delete whose second file's live delete file cannot be read when its
/// deletions are recorded, after the first file's new delete file was
/// uploaded, fails and removes that upload: by position
/// (`delete_positions`), where the delete file was read once before to skip
/// deleted positions, and by key, where recording is its first read. Guards
/// against the failed read ending the mutation before the other files'
/// uploads are known to the cleanup, which would leave a delete file per
/// file already recorded.
#[tokio::test(flavor = "multi_thread")]
async fn a_delete_file_unreadable_at_commit_leaves_no_file() {
    for by_position in [true, false] {
        let lake = two_files_with_delete_files(0).await;
        let rows = lake.rows("t").await;
        let files = walk_files(&lake.data);
        assert_eq!(files.len(), 4);
        let store = Arc::new(ReadsFailAfterAnUpload::new());
        let (ctx, table) = session_over(&lake, Arc::clone(&store)).await;
        let failed = if by_position {
            let positions = table
                .files()
                .unwrap()
                .iter()
                .map(|file| (file.data_file_id, vec![1]))
                .collect();
            table.delete_positions(&ctx.state(), positions).await
        } else {
            table
                .keyed_mutation(&["id"])
                .delete_by_keys(&ctx.state(), vec![batch([2, 12], "")])
                .await
        };
        let error = failed.unwrap_err().to_string();
        assert!(error.contains("injected read failure"), "{error}");
        assert_eq!(
            store.uploads.load(Ordering::SeqCst),
            1,
            "by_position {by_position}"
        );
        assert!(store.refused.load(Ordering::SeqCst) > 0);
        assert_eq!(
            walk_files(&lake.data),
            files,
            "the failed delete left no file behind"
        );
        assert_eq!(lake.rows("t").await, rows);
    }
}

/// A delete by position whose deletions are inlined reads the files' live
/// delete files once, to skip the positions they delete, and not again to
/// record them: it makes fewer reads of them than the same delete at a limit
/// of `0`, which carries their positions into new delete files. Guards
/// against the read at commit becoming unconditional, a read per matched file
/// that the inlined branch discards.
#[tokio::test(flavor = "multi_thread")]
async fn inlined_deletions_by_position_read_no_delete_file_at_commit() {
    let mut reads = Vec::new();
    for limit in [0, 5] {
        let lake = two_files_with_delete_files(limit).await;
        let delete_files: Vec<String> = lake
            .provider
            .get_table_files_for_select(lake.table_id("t"), lake.head())
            .unwrap()
            .iter()
            .map(|file| file.delete_file.as_ref().unwrap().path.clone())
            .collect();
        let store = Arc::new(CountingStore {
            inner: LocalFileSystem::new(),
            counted: delete_files,
            reads: AtomicUsize::new(0),
        });
        let (ctx, table) = lake.table("t").await;
        ctx.runtime_env().register_object_store(
            datafusion::execution::object_store::ObjectStoreUrl::local_filesystem().as_ref(),
            Arc::clone(&store) as Arc<dyn object_store::ObjectStore>,
        );
        let positions: Vec<(i64, Vec<i64>)> = table
            .files()
            .unwrap()
            .iter()
            .map(|file| (file.data_file_id, vec![1, 2]))
            .collect();
        let result = table
            .delete_positions(&ctx.state(), positions)
            .await
            .unwrap();
        assert_eq!(result.rows_deleted, 4);
        assert_eq!(
            lake.inlined_deletes("t"),
            if limit == 0 {
                0
            } else {
                4
            }
        );
        reads.push(store.reads.load(Ordering::SeqCst));
    }
    assert!(
        reads[1] > 0,
        "the delete files are read to skip deleted positions"
    );
    assert!(
        reads[1] < reads[0],
        "inlined deletions read the delete files {} times, rewritten ones {}",
        reads[1],
        reads[0]
    );
}

/// A local store that counts the reads of the objects whose path ends with
/// one of `counted`.
struct CountingStore {
    inner: LocalFileSystem,
    counted: Vec<String>,
    reads: AtomicUsize,
}

impl std::fmt::Debug for CountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CountingStore")
    }
}

impl std::fmt::Display for CountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CountingStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for CountingStore {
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
        let path = location.to_string();
        if self
            .counted
            .iter()
            .any(|counted| path.ends_with(counted.as_str()))
        {
            self.reads.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.get_opts(location, options).await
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

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

/// Rows `(id, v)` made as they are read, `batches` of `rows` each, ids
/// descending so that the sort has work to do: a staged upload that is never
/// held whole.
#[derive(Debug)]
struct Generated {
    schema: SchemaRef,
    batches: usize,
    rows: usize,
    /// How often the plan was executed.
    executions: Arc<AtomicUsize>,
}

impl datafusion::physical_plan::streaming::PartitionStream for Generated {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(
        &self,
        _ctx: Arc<datafusion::execution::TaskContext>,
    ) -> datafusion::execution::SendableRecordBatchStream {
        self.executions.fetch_add(1, Ordering::SeqCst);
        let (schema, batches, rows) = (Arc::clone(&self.schema), self.batches, self.rows);
        let total = (batches * rows) as i64;
        let made = futures::stream::iter(0..batches).map(move |batch| {
            let first = total - (batch * rows) as i64;
            let ids: Vec<i64> = (0..rows as i64).map(|row| first - row).collect();
            let values: Vec<String> = ids
                .iter()
                .map(|id| format!("generated-value-{id:0>40}"))
                .collect();
            Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(ids)), Arc::new(StringArray::from(values))],
            )?)
        });
        Box::pin(
            datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                made,
            ),
        )
    }
}

use futures::StreamExt;

/// A single-threaded runtime: `test_alloc::measure` counts the allocations
/// of the thread it runs on, so a measured mutation runs on that thread alone.
fn current_thread() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

/// `mutation`'s outcome and the most bytes it had allocated at once.
fn measured<T>(
    rt: &tokio::runtime::Runtime,
    mutation: impl std::future::Future<Output = T>,
) -> (T, usize) {
    let (out, measured) = crate::test_alloc::measure(|| rt.block_on(mutation));
    (out, measured.peak)
}

/// `partition` as a plan of one partition.
fn streamed(
    partition: Arc<dyn datafusion::physical_plan::streaming::PartitionStream>,
) -> Arc<dyn ExecutionPlan> {
    Arc::new(
        datafusion::physical_plan::streaming::StreamingTableExec::try_new(
            Arc::clone(partition.schema()),
            vec![partition],
            None,
            Vec::<datafusion::physical_expr::LexOrdering>::new(),
            false,
            None,
        )
        .unwrap(),
    )
}

fn id_v() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("v", DataType::Utf8, true),
    ]))
}

/// Options for the measured mutations: 2 MiB to sort in, 4 MiB chunks and a
/// 64 KiB position buffer.
fn small() -> KeyedMutationOptions {
    KeyedMutationOptions::default()
        .with_sort_memory_bytes(2 << 20)
        .with_key_chunk_bytes(4 << 20)
        .with_position_buffer_bytes(64 << 10)
}

/// An upsert of an upload over ten times the memory its sort may take, read
/// from a plan that makes the rows as they are asked for: with the session's
/// disk manager it commits every row, and the most it allocates at once is
/// under half the upload; with the disk manager disabled it fails with
/// DataFusion's resources-exhausted error under a message naming the option,
/// the sort having nowhere to put what its pool refuses. Guards against the
/// mutation collecting its source, or sorting under the session's unbounded
/// pool: either holds the whole upload.
#[test]
fn an_upload_ten_times_the_sort_memory_spills() {
    const BATCHES: usize = 480;
    const ROWS: usize = 2048;
    let rt = current_thread();
    // An id, a string of 56 bytes and its offset per row.
    let upload = BATCHES * ROWS * (8 + 56 + 4);
    let options = small();
    assert!(upload >= 8 * options.sort_memory_bytes);
    for spill in [true, false] {
        let lake = rt.block_on(async {
            let lake = sqlite()(Some(10)).await;
            create(&lake, "t").await;
            lake.append_parquet("t", &batch(1..=5000, "a")).await;
            lake
        });
        let (_, table) = rt.block_on(lake.table("t"));
        let mut disk = datafusion::execution::disk_manager::DiskManagerBuilder::default();
        if !spill {
            disk = disk.with_mode(datafusion::execution::disk_manager::DiskManagerMode::Disabled);
        }
        let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_disk_manager_builder(disk)
            .build_arc()
            .unwrap();
        let ctx = SessionContext::new_with_config_rt(
            datafusion::prelude::SessionConfig::new().with_target_partitions(2),
            runtime,
        );
        let executions = Arc::new(AtomicUsize::new(0));
        let rows = streamed(Arc::new(Generated {
            schema: id_v(),
            batches: BATCHES,
            rows: ROWS,
            executions: Arc::clone(&executions),
        }));
        let mutation = table.keyed_mutation(&["id"]).with_options(options.clone());
        assert!(
            mutation.memory_bound() < upload / 2,
            "the mutation's bound is well under the upload"
        );
        let state = ctx.state();
        let (outcome, peak) = measured(&rt, mutation.upsert_by_keys_from(&state, rows));
        if !spill {
            let error = outcome.unwrap_err();
            assert!(
                matches!(
                    &error,
                    DuckLakeError::DataFusion(error)
                        if matches!(error.find_root(), datafusion::error::DataFusionError::ResourcesExhausted(_))
                ),
                "{error}"
            );
            assert!(
                error
                    .to_string()
                    .contains("KeyedMutationOptions::sort_memory_bytes"),
                "{error}"
            );
            assert_eq!(
                rt.block_on(lake.rows("t")).len(),
                5000,
                "nothing was committed"
            );
            continue;
        }
        let result = outcome.unwrap();
        assert!(
            peak < upload / 2,
            "an upsert of {upload} bytes allocated {peak} at once: it holds its upload"
        );
        assert_eq!(executions.load(Ordering::SeqCst), 2, "keys, then rows");
        assert_eq!(result.rows_inserted as usize, BATCHES * ROWS);
        assert_eq!(result.rows_deleted, 5000);
        let counted = rt.block_on(async {
            let (ctx, _) = lake.table("t").await;
            ctx.sql("SELECT count(*), count(DISTINCT id), min(id), max(id) FROM lake.main.t")
                .await
                .unwrap()
                .collect()
                .await
                .unwrap()
        });
        let cell = |column: usize| {
            counted[0]
                .column(column)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0)
        };
        let total = (BATCHES * ROWS) as i64;
        assert_eq!(
            (cell(0), cell(1), cell(2), cell(3)),
            (total, total, 1, total)
        );
    }
}

/// Ids `1..=count`, made as they are read in batches of `rows`, in an order
/// the sort has to undo: every row of a batch from another part of the range.
#[derive(Debug)]
struct Ids {
    schema: SchemaRef,
    count: usize,
    rows: usize,
}

impl datafusion::physical_plan::streaming::PartitionStream for Ids {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(
        &self,
        _ctx: Arc<datafusion::execution::TaskContext>,
    ) -> datafusion::execution::SendableRecordBatchStream {
        let (schema, count, rows) = (Arc::clone(&self.schema), self.count, self.rows);
        let batches = count.div_ceil(rows);
        let made = futures::stream::iter(0..batches).map(move |batch| {
            // Row `r` of batch `b` is the id `r * batches + b + 1`: each batch
            // strides the whole range.
            let ids: Vec<i64> = (0..rows)
                .map(|row| row * batches + batch + 1)
                .filter(|id| *id <= count)
                .map(|id| id as i64)
                .collect();
            Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(ids))],
            )?)
        });
        Box::pin(
            datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                made,
            ),
        )
    }
}

/// A delete of narrow keys, then an upsert, each about ten times the sort
/// memory, under a session whose sort merge reservation is small: both
/// commit every row, and the delete allocates at once a fraction of what its
/// keys take in the sort. Guards against a key sort that merges its buffered
/// batches as runs before it spills them, holding every batch and its
/// row-format keys at once (more than the batches, for narrow keys), which
/// fails with resources exhausted when the merge reservation is small next to
/// the sort memory (as 4.44M keys were under the default 128 MiB); and
/// against a mutation that holds its staged keys.
#[test]
fn keys_many_times_the_sort_memory_merge_within_it() {
    const SORT_MEMORY: usize = 1 << 20;
    // An id, its row-format key and its ordinal: 32 bytes a key in the sort.
    const KEYS: usize = 10 * SORT_MEMORY / 32;
    const SEEDED: usize = 5000;
    let rt = current_thread();
    let options = small().with_sort_memory_bytes(SORT_MEMORY);
    let session = || {
        SessionContext::new_with_config(
            datafusion::prelude::SessionConfig::new()
                .with_target_partitions(2)
                .with_sort_spill_reservation_bytes(64 << 10),
        )
    };
    let lake = rt.block_on(async {
        let lake = sqlite()(Some(10)).await;
        create(&lake, "t").await;
        lake.append_parquet("t", &batch(1..=SEEDED as i64, "a"))
            .await;
        lake
    });
    let (_, table) = rt.block_on(lake.table("t"));

    let ids: SchemaRef = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
    let state = session().state();
    let (deleted, peak) = measured(
        &rt,
        table
            .keyed_mutation(&["id"])
            .with_options(options.clone())
            .delete_by_keys_from(
                &state,
                streamed(Arc::new(Ids {
                    schema: Arc::clone(&ids),
                    count: KEYS,
                    rows: 8192,
                })),
            ),
    );
    assert_eq!(deleted.unwrap().rows_deleted as usize, SEEDED);
    // Held, the staged keys take 8 bytes each and their key set far more.
    assert!(
        peak < KEYS * 32 / 3 + (8 << 20),
        "a delete by {KEYS} keys allocated {peak} bytes at once"
    );
    assert!(
        rt.block_on(lake.rows("t")).is_empty(),
        "every seeded row is deleted"
    );

    const BATCHES: usize = 80;
    const ROWS: usize = 2048;
    let (_, table) = rt.block_on(lake.table("t"));
    let state = session().state();
    let (upserted, _) = measured(
        &rt,
        table
            .keyed_mutation(&["id"])
            .with_options(options)
            .upsert_by_keys_from(
                &state,
                streamed(Arc::new(Generated {
                    schema: id_v(),
                    batches: BATCHES,
                    rows: ROWS,
                    executions: Arc::new(AtomicUsize::new(0)),
                })),
            ),
    );
    assert_eq!(upserted.unwrap().rows_inserted as usize, BATCHES * ROWS);
    assert_eq!(rt.block_on(lake.rows("t")).len(), BATCHES * ROWS);
}

/// Rows `(id, v)` with `v` about 100 bytes, `count` of them in batches of
/// 8192, made as they are read; `v` cycles through 1000 prefixes, so a sort
/// by `v` interleaves every batch with the others.
#[derive(Debug)]
struct WideRows {
    schema: SchemaRef,
    count: usize,
}

impl datafusion::physical_plan::streaming::PartitionStream for WideRows {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(
        &self,
        _ctx: Arc<datafusion::execution::TaskContext>,
    ) -> datafusion::execution::SendableRecordBatchStream {
        let (schema, count) = (Arc::clone(&self.schema), self.count);
        let made = futures::stream::iter((0..count).step_by(8192)).map(move |first| {
            let ids: Vec<i64> = (first..(first + 8192).min(count))
                .map(|id| id as i64)
                .collect();
            let values: Vec<String> = ids
                .iter()
                .map(|id| format!("{:03}-{:096}", id % 1000, id))
                .collect();
            Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(ids)), Arc::new(StringArray::from(values))],
            )?)
        });
        Box::pin(
            datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                made,
            ),
        )
    }
}

/// An upsert into a table with a sort order, of rows of about 110 bytes 10
/// and 50 times the sort memory, keyed by the id or by the string, commits
/// every row, and an update of such rows updates every matched row: the
/// keys with the rows they carry, and the rows into the table's order, are
/// sorted by sorts that spill within their memory, and no mutation allocates
/// at once more than half of what it stages. Guards against those sorts
/// charging each batch of the table's string views for every buffer it shares
/// with others, which failed them with resources exhausted however much they
/// spilled (a 1 GiB upsert under the default 128 MiB), and against a mutation
/// that holds its staged rows.
#[test]
fn wide_rows_many_times_the_sort_memory_sort_within_it() {
    const SORT_MEMORY: usize = 1 << 20;
    const ROW_BYTES: usize = 8 + 100 + 4;
    let rt = current_thread();
    for (update, key, over, deleted) in [
        (false, "id", 10, 5000),
        (false, "id", 50, 5000),
        (false, "v", 10, 0),
        (true, "id", 50, 5000),
    ] {
        let count = over * SORT_MEMORY / ROW_BYTES;
        let case = format!("{count} rows keyed by {key}, update {update}");
        let lake = rt.block_on(async {
            let lake = sqlite()(Some(10)).await;
            create(&lake, "t").await;
            lake.sql("ALTER TABLE lake.main.t SET SORTED BY (v)")
                .await
                .unwrap();
            lake.append_parquet("t", &batch(0..5000, "a")).await;
            lake
        });
        let (ctx, table) = rt.block_on(lake.table("t"));
        let rows = streamed(Arc::new(WideRows {
            schema: id_v(),
            count,
        }));
        let mutation = table
            .keyed_mutation(&[key])
            .with_options(small().with_sort_memory_bytes(SORT_MEMORY));
        let state = ctx.state();
        let staged = count * ROW_BYTES;
        if update {
            let (updated, peak) = measured(&rt, mutation.update_by_keys_from(&state, rows));
            let updated = updated.unwrap_or_else(|error| panic!("{case}: {error}"));
            assert_eq!(updated.rows_updated, 5000, "{case}");
            assert!(peak < staged / 2, "{case}: allocated {peak} of {staged}");
            assert_eq!(rt.block_on(lake.rows("t")).len(), 5000, "{case}");
            continue;
        }
        let (upserted, peak) = measured(&rt, mutation.upsert_by_keys_from(&state, rows));
        let upserted = upserted.unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(
            (upserted.rows_deleted, upserted.rows_inserted as usize),
            (deleted, count),
            "{case}"
        );
        // The smallest case stages 10 MiB, near what any mutation allocates.
        if over >= 50 {
            assert!(peak < staged / 2, "{case}: allocated {peak} of {staged}");
        }
        assert_eq!(
            rt.block_on(lake.rows("t")).len(),
            count + 5000 - deleted as usize,
            "{case}"
        );
    }
}

/// A delete, an update and an upsert of 48 MiB of staged rows read from a
/// plan, under options that bound the mutation's buffers to 6 MiB, each
/// allocate at most a third of the rows at once. The same rows passed as
/// batches are held by their caller, so there the heap holds all of them:
/// the bound tells the two apart. Guards against a `_from` method that
/// collects its plan.
#[test]
fn planned_mutations_allocate_a_fraction_of_their_rows() {
    const BATCHES: usize = 345;
    const ROWS: usize = 2048;
    let staged = BATCHES * ROWS * (8 + 56 + 4);
    let rt = current_thread();
    for kind in ["delete", "update", "upsert"] {
        let lake = rt.block_on(async {
            let lake = sqlite()(Some(10)).await;
            create(&lake, "t").await;
            lake.append_parquet("t", &batch(1..=5000, "a")).await;
            lake
        });
        let (ctx, table) = rt.block_on(lake.table("t"));
        let state = ctx.state();
        let rows = streamed(Arc::new(Generated {
            schema: id_v(),
            batches: BATCHES,
            rows: ROWS,
            executions: Arc::new(AtomicUsize::new(0)),
        }));
        let mutation = table.keyed_mutation(&["id"]).with_options(small());
        let (result, peak) = match kind {
            "delete" => measured(&rt, mutation.delete_by_keys_from(&state, rows)),
            "update" => measured(&rt, mutation.update_by_keys_from(&state, rows)),
            _ => measured(&rt, mutation.upsert_by_keys_from(&state, rows)),
        };
        let result = result.unwrap_or_else(|error| panic!("{kind}: {error}"));
        assert_eq!(
            result.rows_deleted + result.rows_updated,
            5000,
            "{kind}: every seeded row is matched"
        );
        assert!(
            peak < staged / 3,
            "{kind}: {staged} bytes of staged rows, {peak} allocated at once"
        );
    }
}

// ---------------------------------------------------------------------------
// Shapes of table and key
// ---------------------------------------------------------------------------

use std::collections::BTreeMap;

/// `rowid,<cells>` lines as key cell -> (rowid, the other cells).
fn by_key(rows: &[String], key_cell: usize) -> BTreeMap<String, Vec<(i64, String)>> {
    let mut out: BTreeMap<String, Vec<(i64, String)>> = BTreeMap::new();
    for row in rows {
        let cells: Vec<&str> = row.splitn(key_cell + 3, ',').collect();
        let rowid: i64 = cells[0].parse().unwrap();
        let key = cells[1 + key_cell].to_string();
        let rest = cells[key_cell + 2..].join(",");
        out.entry(key).or_default().push((rowid, rest));
    }
    out
}

fn shuffled(mut ids: Vec<i64>, seed: u64) -> Vec<i64> {
    let mut rng = Rng(seed);
    for at in (1..ids.len()).rev() {
        ids.swap(at, rng.below(at as u64 + 1) as usize);
    }
    ids
}

/// Run `statements` against `lake` with the official DuckDB CLI.
fn cli(lake: &Lake, statements: &str) {
    let out = std::process::Command::new("duckdb")
        .arg("-c")
        .arg(format!(
            "LOAD ducklake; LOAD sqlite; ATTACH 'ducklake:sqlite:{}' AS lake (DATA_PATH '{}'); {statements}",
            db(lake).display(),
            lake.data.display()
        ))
        .output()
        .unwrap();
    assert!(
        out.status.success() && !String::from_utf8_lossy(&out.stderr).contains("Error"),
        "cli `{statements}`: {} {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// (k, w, n) rows of the evolved table.
fn evolved(ids: &[i64], prefix: &str, n: i64) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("w", DataType::Utf8, true),
            Field::new("n", DataType::Int64, true),
        ])),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef,
            Arc::new(StringArray::from(
                ids.iter()
                    .map(|id| format!("{prefix}{id}"))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(vec![n; ids.len()])),
        ],
    )
    .unwrap()
}

/// A keyed update, upsert and delete over files written before a column was
/// added and the key and a value column were renamed by official DuckDB, in
/// many chunks: each leaves what the held run leaves. Guards against the
/// chunked match reading an older file's columns by their current names.
#[tokio::test(flavor = "multi_thread")]
async fn mutations_reach_files_older_than_a_schema_change() {
    let lakes = pair(3, |lake| async move {
        create(&lake, "t").await;
        lake.append_parquet("t", &batch(0..2000, "a")).await;
        lake.append("t", &batch(2000..2002, "i")).await;
        cli(&lake, "ALTER TABLE lake.main.t ADD COLUMN n BIGINT DEFAULT 7; ALTER TABLE lake.main.t RENAME COLUMN v TO w; ALTER TABLE lake.main.t RENAME COLUMN id TO k;");
        let ids: Vec<i64> = (2002..4000).collect();
        lake.append_parquet("t", &evolved(&ids, "b", 1)).await;
        lake.append("t", &evolved(&[4000, 4001], "j", 2)).await;
        lake
    })
    .await;
    let options = KeyedMutationOptions::default()
        .with_sort_memory_bytes(128 * 1024)
        .with_key_chunk_bytes(4000)
        .with_position_buffer_bytes(64);
    let before = by_key(&lakes[1].rows("t").await, 0);
    assert_eq!(before.len(), 4002);
    assert_eq!(before["5"][0].1, "a5,7", "old file reads the default");
    let mut model: BTreeMap<i64, String> = before
        .iter()
        .map(|(k, v)| (k.parse().unwrap(), v[0].1.clone()))
        .collect();
    // update
    let ids = shuffled((0..4100).filter(|id| id % 3 == 0).collect(), 11);
    let staged: Vec<RecordBatch> = ids.chunks(250).map(|ids| evolved(ids, "u", 9)).collect();
    let updated = both(
        &lakes,
        "t",
        &["k"],
        &Op::Update(staged),
        &options,
        "evolved update",
    )
    .await
    .unwrap();
    let hit = ids.iter().filter(|id| **id < 4002).count();
    assert_eq!(updated.rows_updated as usize, hit);
    for id in ids.iter().filter(|id| **id < 4002) {
        model.insert(*id, format!("u{id},9"));
    }
    let after = by_key(&lakes[1].rows("t").await, 0);
    for (k, v) in &after {
        assert_eq!(v.len(), 1, "key {k}");
        assert_eq!(v[0].1, model[&k.parse::<i64>().unwrap()], "key {k}");
        assert_eq!(v[0].0, before[k][0].0, "key {k} keeps its rowid");
    }
    assert_eq!(after.len(), model.len());
    // delete
    let ids = shuffled((0..4100).filter(|id| id % 5 == 0).collect(), 12);
    let staged: Vec<RecordBatch> = ids.chunks(250).map(|ids| evolved(ids, "", 0)).collect();
    let deleted = both(
        &lakes,
        "t",
        &["k"],
        &Op::Delete(staged),
        &options,
        "evolved delete",
    )
    .await
    .unwrap();
    assert_eq!(
        deleted.rows_deleted as usize,
        ids.iter().filter(|id| **id < 4002).count()
    );
    for id in &ids {
        model.remove(id);
    }
    // upsert
    let ids = shuffled((0..4300).filter(|id| id % 4 == 0).collect(), 13);
    let staged: Vec<RecordBatch> = ids.chunks(250).map(|ids| evolved(ids, "p", 3)).collect();
    let expect_deleted = ids.iter().filter(|id| model.contains_key(id)).count();
    let upserted = both(
        &lakes,
        "t",
        &["k"],
        &Op::Upsert(staged),
        &options,
        "evolved upsert",
    )
    .await
    .unwrap();
    assert_eq!(
        (
            upserted.rows_deleted as usize,
            upserted.rows_inserted as usize
        ),
        (expect_deleted, ids.len())
    );
    for id in &ids {
        model.insert(*id, format!("p{id},3"));
    }
    let after = by_key(&lakes[1].rows("t").await, 0);
    assert_eq!(after.len(), model.len());
    for (k, v) in &after {
        assert_eq!(v.len(), 1, "key {k}");
        assert_eq!(v[0].1, model[&k.parse::<i64>().unwrap()], "key {k}");
    }
}

/// A key column widened from INT to BIGINT on a DuckDB catalog, whose older
/// files hold 32-bit keys, matched in many chunks. Guards against a chunk's
/// keys being compared in the file's type rather than the table's.
#[cfg(feature = "write-duckdb")]
#[tokio::test(flavor = "multi_thread")]
async fn a_widened_key_matches_its_older_files() {
    use arrow::array::Int32Array;
    let lake = crate::inlining_abstraction_tests::duckdb()(Some(3)).await;
    create_with(
        &lake,
        "t",
        &[("id", DataType::Int32), ("v", DataType::Utf8)],
    )
    .unwrap();
    let narrow = |ids: std::ops::Range<i32>| {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, true),
                Field::new("v", DataType::Utf8, true),
            ])),
            vec![
                Arc::new(Int32Array::from(ids.clone().collect::<Vec<_>>())) as ArrayRef,
                Arc::new(StringArray::from(
                    ids.map(|id| format!("a{id}")).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap()
    };
    lake.append_parquet("t", &narrow(0..3000)).await;
    lake.append("t", &narrow(3000..3002)).await;
    lake.writer
        .promote_column_type(lake.table_id("t"), "id", "int64")
        .unwrap();
    lake.append_parquet("t", &batch(3002..6000, "b")).await;
    let options = KeyedMutationOptions::default()
        .with_sort_memory_bytes(128 * 1024)
        .with_key_chunk_bytes(4000)
        .with_position_buffer_bytes(64);
    let before = by_key(&lake.rows("t").await, 0);
    assert_eq!(before.len(), 6000);
    let ids = shuffled((0..6100).filter(|id| id % 3 == 0).collect(), 21);
    let staged: Vec<RecordBatch> = ids
        .chunks(300)
        .map(|ids| batch(ids.iter().copied(), "u"))
        .collect();
    let updated = apply(
        &lake,
        "t",
        &["id"],
        &Op::Update(staged),
        &Run::Planned(options.clone()),
    )
    .await
    .unwrap();
    assert_eq!(
        updated.rows_updated as usize,
        ids.iter().filter(|id| **id < 6000).count()
    );
    let after = by_key(&lake.rows("t").await, 0);
    assert_eq!(after.len(), 6000);
    for (k, v) in &after {
        let id: i64 = k.parse().unwrap();
        let expected = if id % 3 == 0 {
            format!("u{id}")
        } else if id < 3002 {
            format!("a{id}")
        } else {
            format!("b{id}")
        };
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].1, expected, "key {k}");
        assert_eq!(v[0].0, before[k][0].0, "key {k} keeps its rowid");
    }
    let ids = shuffled((0..6100).filter(|id| id % 2 == 0).collect(), 22);
    let staged: Vec<RecordBatch> = ids
        .chunks(300)
        .map(|ids| batch(ids.iter().copied(), ""))
        .collect();
    let deleted = apply(
        &lake,
        "t",
        &["id"],
        &Op::Delete(staged.clone()),
        &Run::Planned(options.clone()),
    )
    .await
    .unwrap();
    assert_eq!(deleted.rows_deleted, 3000);
    let upserted = apply(
        &lake,
        "t",
        &["id"],
        &Op::Upsert(staged),
        &Run::Planned(options),
    )
    .await
    .unwrap();
    assert_eq!((upserted.rows_deleted, upserted.rows_inserted), (0, 3050));
    let after = by_key(&lake.rows("t").await, 0);
    assert_eq!(after.len(), 6050);
}

/// (id, tags list<varchar>, s struct<a varchar, b bigint>, m map<varchar,varchar>)
fn nested(ids: &[i64], prefix: &str, target: &SchemaRef) -> RecordBatch {
    use arrow::array::{ListBuilder, MapBuilder, StringBuilder};
    let mut tags = ListBuilder::new(StringBuilder::new());
    let mut map = MapBuilder::new(None, StringBuilder::new(), StringBuilder::new());
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut valid = Vec::new();
    for id in ids {
        if id % 11 == 0 {
            tags.append(false);
        } else {
            for tag in 0..(id % 4) {
                if (id + tag) % 7 == 0 {
                    tags.values().append_null();
                } else {
                    tags.values().append_value(format!(
                        "{prefix}-tag-{id}-{tag}-{}",
                        "x".repeat((id % 30) as usize)
                    ));
                }
            }
            tags.append(true);
        }
        if id % 13 == 0 {
            map.append(false).unwrap();
        } else {
            for entry in 0..(id % 3) {
                map.keys().append_value(format!("k{entry}"));
                if (id + entry) % 5 == 0 {
                    map.values().append_null();
                } else {
                    map.values()
                        .append_value(format!("{prefix}-val-{id}-{entry}"));
                }
            }
            map.append(true).unwrap();
        }
        valid.push(id % 17 != 0);
        a.push((id % 3 != 0).then(|| format!("{prefix}-a-{id}")));
        b.push(Some(*id * 2));
    }
    let fields: Fields =
        vec![Field::new("a", DataType::Utf8, true), Field::new("b", DataType::Int64, true)].into();
    let s = StructArray::new(
        fields,
        vec![Arc::new(StringArray::from(a)) as ArrayRef, Arc::new(Int64Array::from(b))],
        Some(valid.into()),
    );
    let built: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(ids.to_vec())),
        Arc::new(tags.finish()),
        Arc::new(s),
        Arc::new(map.finish()),
    ];
    let columns: Vec<ArrayRef> = built
        .iter()
        .zip(target.fields())
        .map(|(column, field)| arrow::compute::cast(column, field.data_type()).unwrap())
        .collect();
    let fields: Vec<Field> = target
        .fields()
        .iter()
        .map(|f| f.as_ref().clone().with_nullable(true))
        .collect();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// Lists, structs and maps of strings carried through the keyed sort, which
/// holds views in their large offset layout, and matched in many chunks.
/// Guards against a nested value changed or lost on its way through the sort.
#[tokio::test(flavor = "multi_thread")]
async fn nested_values_survive_the_keyed_sort() {
    use datafusion::catalog::TableProvider;
    let list = DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));
    let strukt = DataType::Struct(
        vec![Field::new("a", DataType::Utf8, true), Field::new("b", DataType::Int64, true)].into(),
    );
    let map = DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(
                vec![
                    Field::new("key", DataType::Utf8, false),
                    Field::new("value", DataType::Utf8, true),
                ]
                .into(),
            ),
            false,
        )),
        false,
    );
    let columns = [("id", DataType::Int64), ("tags", list), ("s", strukt), ("m", map)];
    let seeded = {
        let columns = columns.clone();
        move |lake: Lake| {
            let columns = columns.clone();
            async move {
                create_with(&lake, "n", &columns).unwrap();
                let (_, table) = lake.table("n").await;
                let schema = table.schema();
                let ids: Vec<i64> = (0..3000).collect();
                lake.append_parquet("n", &nested(&ids[..1500], "a", &schema))
                    .await;
                lake.append_parquet("n", &nested(&ids[1500..], "a", &schema))
                    .await;
                lake.append("n", &nested(&[3000, 3001], "i", &schema)).await;
                lake
            }
        }
    };
    let lakes = pair(3, seeded).await;
    let (_, table) = lakes[0].table("n").await;
    let schema = table.schema();
    let options = KeyedMutationOptions::default()
        .with_sort_memory_bytes(256 * 1024)
        .with_key_chunk_bytes(8000)
        .with_position_buffer_bytes(64);
    let render = |batches: &[RecordBatch]| -> BTreeMap<String, String> {
        crate::inlining_abstraction_tests::lines(batches, false)
            .into_iter()
            .map(|line| {
                let (id, rest) = line.split_once(',').unwrap();
                (id.to_string(), rest.to_string())
            })
            .collect()
    };
    let ids: Vec<i64> = (0..3002).collect();
    let mut model =
        render(&[nested(&ids[..3000], "a", &schema), nested(&ids[3000..], "i", &schema)]);
    let check = |rows: Vec<String>, model: &BTreeMap<String, String>, what: &str| {
        let found = by_key(&rows, 0);
        assert_eq!(found.len(), model.len(), "{what}");
        for (k, v) in &found {
            assert_eq!(v.len(), 1, "{what}: key {k}");
            assert_eq!(&v[0].1, &model[k], "{what}: key {k}");
        }
    };
    check(lakes[1].rows("n").await, &model, "seeded");
    let ids = shuffled((0..3100).filter(|id| id % 2 == 0).collect(), 31);
    let staged: Vec<RecordBatch> = ids
        .chunks(200)
        .map(|ids| nested(ids, "u", &schema))
        .collect();
    let updated = both(
        &lakes,
        "n",
        &["id"],
        &Op::Update(staged.clone()),
        &options,
        "nested update",
    )
    .await
    .unwrap();
    assert_eq!(updated.rows_updated, 1501);
    for (k, v) in render(&staged) {
        if model.contains_key(&k) {
            model.insert(k, v);
        }
    }
    check(lakes[1].rows("n").await, &model, "updated");
    let ids = shuffled((0..3200).filter(|id| id % 3 == 0).collect(), 32);
    let staged: Vec<RecordBatch> = ids
        .chunks(200)
        .map(|ids| nested(ids, "p", &schema))
        .collect();
    both(
        &lakes,
        "n",
        &["id"],
        &Op::Upsert(staged.clone()),
        &options,
        "nested upsert",
    )
    .await
    .unwrap();
    model.extend(render(&staged));
    check(lakes[1].rows("n").await, &model, "upserted");
}

/// String, decimal, timestamp and date keys matched in many chunks. Guards
/// against a chunk's bounds or `IN` list mishandling a key type.
#[tokio::test(flavor = "multi_thread")]
async fn key_types_match_in_chunks() {
    use arrow::array::{Date32Array, Decimal128Array, TimestampMicrosecondArray};
    let key = |ty: &DataType, ids: &[Option<i64>]| -> ArrayRef {
        match ty {
            DataType::Utf8 => Arc::new(StringArray::from(
                ids.iter()
                    .map(|id| {
                        id.map(|id| match id {
                            0 => String::new(),
                            1 => "é".to_string(),
                            2 => "e\u{301}".to_string(),
                            id if id % 2 == 0 => format!("shared-prefix-shared-prefix-{id:09}"),
                            id => format!("{id}"),
                        })
                    })
                    .collect::<Vec<_>>(),
            )),
            DataType::Decimal128(p, s) => Arc::new(
                Decimal128Array::from(
                    ids.iter()
                        .map(|id| id.map(|id| (id as i128 - 1500) * 12_345))
                        .collect::<Vec<_>>(),
                )
                .with_precision_and_scale(*p, *s)
                .unwrap(),
            ),
            DataType::Timestamp(_, _) => Arc::new(TimestampMicrosecondArray::from(
                ids.iter()
                    .map(|id| id.map(|id| (id - 1500) * 86_400_000_123))
                    .collect::<Vec<_>>(),
            )),
            DataType::Date32 => Arc::new(Date32Array::from(
                ids.iter()
                    .map(|id| id.map(|id| (id - 1500) as i32))
                    .collect::<Vec<_>>(),
            )),
            other => panic!("{other}"),
        }
    };
    for ty in [
        DataType::Utf8,
        DataType::Decimal128(18, 4),
        DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None),
        DataType::Date32,
    ] {
        let rows = {
            let ty = ty.clone();
            move |ids: &[Option<i64>], prefix: &str| {
                RecordBatch::try_new(
                    Arc::new(Schema::new(vec![
                        Field::new("k", ty.clone(), true),
                        Field::new("v", DataType::Utf8, true),
                    ])),
                    vec![
                        key(&ty, ids),
                        Arc::new(StringArray::from(
                            ids.iter()
                                .map(|id| format!("{prefix}{}", id.unwrap_or(-1)))
                                .collect::<Vec<_>>(),
                        )),
                    ],
                )
                .unwrap()
            }
        };
        let seed_rows = rows.clone();
        let seed_ty = ty.clone();
        let lakes = pair(3, move |lake| {
            let rows = seed_rows.clone();
            let ty = seed_ty.clone();
            async move {
                create_with(&lake, "k", &[("k", ty), ("v", DataType::Utf8)]).unwrap();
                for file in 0..3i64 {
                    let ids: Vec<Option<i64>> =
                        (file * 1000..(file + 1) * 1000).map(Some).collect();
                    lake.append_parquet("k", &rows(&ids, "a")).await;
                }
                lake.append("k", &rows(&[Some(3000), Some(3001), None], "i"))
                    .await;
                lake
            }
        })
        .await;
        let what = format!("key {ty}");
        let options = KeyedMutationOptions::default()
            .with_sort_memory_bytes(128 * 1024)
            .with_key_chunk_bytes(3000)
            .with_position_buffer_bytes(64);
        let value_of = |rows: &[String]| -> BTreeMap<String, (i64, String)> {
            rows.iter()
                .map(|row| {
                    let (rowid, rest) = row.split_once(',').unwrap();
                    let (_, v) = rest.rsplit_once(',').unwrap();
                    let id = v
                        .trim_start_matches(|c: char| c.is_alphabetic())
                        .to_string();
                    (id, (rowid.parse().unwrap(), v.to_string()))
                })
                .collect()
        };
        let before = value_of(&lakes[1].rows("k").await);
        assert_eq!(before.len(), 3003, "{what}");
        let mut ids: Vec<Option<i64>> = shuffled((0..3200).filter(|id| id % 3 != 1).collect(), 41)
            .into_iter()
            .map(Some)
            .collect();
        ids.insert(17, None);
        ids.push(None);
        let staged: Vec<RecordBatch> = ids.chunks(180).map(|ids| rows(ids, "u")).collect();
        let updated = both(
            &lakes,
            "k",
            &["k"],
            &Op::Update(staged.clone()),
            &options,
            &what,
        )
        .await
        .unwrap();
        let hit = ids.iter().flatten().filter(|id| **id < 3002).count();
        assert_eq!(updated.rows_updated as usize, hit, "{what}");
        let after = value_of(&lakes[1].rows("k").await);
        assert_eq!(after.len(), 3003, "{what}");
        for (id, (rowid, v)) in &after {
            let n: i64 = id.parse().unwrap();
            let expected = if n >= 0 && n % 3 != 1 {
                format!("u{n}")
            } else {
                before[id].1.clone()
            };
            assert_eq!(v, &expected, "{what}: {id}");
            assert_eq!(*rowid, before[id].0, "{what}: {id} keeps its rowid");
        }
        let deleted = both(
            &lakes,
            "k",
            &["k"],
            &Op::Delete(staged.clone()),
            &options,
            &what,
        )
        .await
        .unwrap();
        assert_eq!(deleted.rows_deleted as usize, hit, "{what}");
        let upserted = both(&lakes, "k", &["k"], &Op::Upsert(staged), &options, &what)
            .await
            .unwrap();
        assert_eq!(
            (upserted.rows_deleted, upserted.rows_inserted as usize),
            (0, ids.len()),
            "{what}"
        );
        assert_eq!(
            lakes[1].rows("k").await.len(),
            3003 - hit + ids.len(),
            "{what}"
        );
    }
}

/// A partitioned table of several files, each of several row groups and
/// batches and with a delete file already, mutated by keys whose chunks cut
/// through every file. Guards against positions lost or repeated where a
/// chunk, a batch or a row group ends inside a file.
#[tokio::test(flavor = "multi_thread")]
async fn chunks_cut_through_partitioned_multi_row_group_files() {
    use datafusion_ducklake::DuckLakeWriteOptions;
    const PER_FILE: i64 = 20_000;
    let rows = |ids: &[i64], prefix: &str| {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("region", DataType::Utf8, true),
                Field::new("id", DataType::Int64, true),
                Field::new("v", DataType::Utf8, true),
            ])),
            vec![
                Arc::new(StringArray::from(
                    ids.iter()
                        .map(|id| ["eu", "us", "ap"][(id % 3) as usize])
                        .collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(Int64Array::from(ids.to_vec())),
                Arc::new(StringArray::from(
                    ids.iter()
                        .map(|id| format!("{prefix}{id}"))
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap()
    };
    let lakes = pair(5, move |lake| async move {
        create_with(
            &lake,
            "p",
            &[("region", DataType::Utf8), ("id", DataType::Int64), ("v", DataType::Utf8)],
        )
        .unwrap();
        lake.sql("ALTER TABLE lake.main.p SET PARTITIONED BY (region)")
            .await
            .unwrap();
        let mut options = DuckLakeWriteOptions::default().with_data_inlining_row_limit(0);
        options.max_row_group_rows = Some(2048);
        for file in 0..3i64 {
            let ids: Vec<i64> = (file * PER_FILE..(file + 1) * PER_FILE).collect();
            lake.table_writer()
                .with_options(&options)
                .append_table("main", "p", &[rows(&ids, "a")])
                .await
                .unwrap();
        }
        lake.append("p", &rows(&[60_000, 60_001, 60_002], "i"))
            .await;
        // delete files on every data file, before the mutations under test
        let doomed: Vec<i64> = (0..60_000).filter(|id| id % 97 == 0).collect();
        let (ctx, table) = lake.table("p").await;
        table
            .keyed_mutation(&["id"])
            .delete_by_keys(&ctx.state(), vec![rows(&doomed, "")])
            .await
            .unwrap();
        lake
    })
    .await;
    assert!(lakes[1].delete_files("p") >= 9);
    let options = KeyedMutationOptions::default()
        .with_sort_memory_bytes(256 * 1024)
        .with_key_chunk_bytes(48 * 1024)
        .with_position_buffer_bytes(4096);
    let read = |rows: Vec<String>| by_key(&rows, 1);
    let before = read(lakes[1].rows("p").await);
    let mut model: BTreeMap<i64, String> = before
        .iter()
        .map(|(k, v)| (k.parse().unwrap(), v[0].1.clone()))
        .collect();
    assert_eq!(model.len(), 60_003 - 619);
    for (what, key) in [("id key", vec!["id"]), ("composite key", vec!["region", "id"])] {
        let prefix = if key.len() == 1 {
            "u"
        } else {
            "w"
        };
        let ids = shuffled(
            (0..61_000)
                .filter(|id| id % 2 == 0 || id % 97 == 0)
                .collect(),
            51,
        );
        let staged: Vec<RecordBatch> = ids.chunks(3000).map(|ids| rows(ids, prefix)).collect();
        let hit = ids.iter().filter(|id| model.contains_key(id)).count();
        let updated = both(&lakes, "p", &key, &Op::Update(staged), &options, what)
            .await
            .unwrap();
        assert_eq!(updated.rows_updated as usize, hit, "{what}");
        for id in &ids {
            if model.contains_key(id) {
                model.insert(*id, format!("{prefix}{id}"));
            }
        }
        let after = read(lakes[1].rows("p").await);
        assert_eq!(after.len(), model.len(), "{what}");
        for (k, v) in &after {
            assert_eq!(v.len(), 1, "{what}: {k}");
            assert_eq!(v[0].1, model[&k.parse::<i64>().unwrap()], "{what}: {k}");
            assert_eq!(v[0].0, before[k][0].0, "{what}: {k} keeps its rowid");
        }
    }
    let ids = shuffled((0..61_000).filter(|id| id % 5 == 0).collect(), 52);
    let staged: Vec<RecordBatch> = ids.chunks(3000).map(|ids| rows(ids, "")).collect();
    let hit = ids.iter().filter(|id| model.contains_key(id)).count();
    let deleted = both(
        &lakes,
        "p",
        &["id"],
        &Op::Delete(staged),
        &options,
        "delete",
    )
    .await
    .unwrap();
    assert_eq!(deleted.rows_deleted as usize, hit);
    for id in &ids {
        model.remove(id);
    }
    let ids = shuffled((0..70_000).filter(|id| id % 7 < 3).collect(), 53);
    let staged: Vec<RecordBatch> = ids.chunks(3000).map(|ids| rows(ids, "n")).collect();
    let hit = ids.iter().filter(|id| model.contains_key(id)).count();
    let upserted = both(
        &lakes,
        "p",
        &["id"],
        &Op::Upsert(staged),
        &options,
        "upsert",
    )
    .await
    .unwrap();
    assert_eq!(
        (
            upserted.rows_deleted as usize,
            upserted.rows_inserted as usize
        ),
        (hit, ids.len())
    );
    for id in &ids {
        model.insert(*id, format!("n{id}"));
    }
    let after = read(lakes[1].rows("p").await);
    assert_eq!(after.len(), model.len());
    for (k, v) in &after {
        assert_eq!(v.len(), 1, "final: {k}");
        assert_eq!(v[0].1, model[&k.parse::<i64>().unwrap()], "final: {k}");
    }
}

// ---------------------------------------------------------------------------
// Sorted upserts, repeated reads and plans of several partitions
// ---------------------------------------------------------------------------

/// A plan of one partition whose `n`th execution, from 0, returns what
/// `rows(n)` gives: batches, then, with a message, a failure.
struct Scripted {
    schema: SchemaRef,
    executions: Arc<AtomicUsize>,
    #[allow(clippy::type_complexity)]
    rows: Box<dyn Fn(usize) -> (Vec<RecordBatch>, Option<String>) + Send + Sync>,
}

impl std::fmt::Debug for Scripted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Scripted")
    }
}

impl datafusion::physical_plan::streaming::PartitionStream for Scripted {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(
        &self,
        _ctx: Arc<datafusion::execution::TaskContext>,
    ) -> datafusion::execution::SendableRecordBatchStream {
        let execution = self.executions.fetch_add(1, Ordering::SeqCst);
        let (batches, failure) = (self.rows)(execution);
        let batches: Vec<datafusion::error::Result<RecordBatch>> = batches
            .into_iter()
            .map(Ok)
            .chain(
                failure.map(|message| Err(datafusion::error::DataFusionError::Execution(message))),
            )
            .collect();
        Box::pin(
            datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                futures::stream::iter(batches),
            ),
        )
    }
}

/// [`Scripted`] as a plan, with the count of its executions.
fn scripted(
    schema: SchemaRef,
    rows: impl Fn(usize) -> (Vec<RecordBatch>, Option<String>) + Send + Sync + 'static,
) -> (Arc<dyn ExecutionPlan>, Arc<AtomicUsize>) {
    let executions = Arc::new(AtomicUsize::new(0));
    let plan = streamed(Arc::new(Scripted {
        schema,
        executions: Arc::clone(&executions),
        rows: Box::new(rows),
    }));
    (plan, executions)
}

/// 6000 rows `(id, v)` in three batches, `v` text or bytes of mixed case and
/// length in an order far from any sort order of it.
fn cased(binary: bool) -> Vec<RecordBatch> {
    const ROWS: i64 = 6000;
    let value = |id: i64| {
        format!(
            "{}{:05}-{}",
            if id % 2 == 0 {
                "K"
            } else {
                "k"
            },
            (id * 7919) % ROWS,
            "pad".repeat((id % 4) as usize)
        )
    };
    (0..3)
        .map(|part| {
            let ids: Vec<i64> = (part * ROWS / 3..(part + 1) * ROWS / 3).collect();
            let values: Vec<String> = ids.iter().map(|id| value(*id)).collect();
            let (data_type, values): (DataType, ArrayRef) = if binary {
                (
                    DataType::Binary,
                    Arc::new(arrow::array::BinaryArray::from_iter_values(
                        values.iter().map(String::as_bytes),
                    )),
                )
            } else {
                (DataType::Utf8, Arc::new(StringArray::from(values)))
            };
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, true),
                    Field::new("v", data_type, true),
                ])),
                vec![Arc::new(Int64Array::from(ids)), values],
            )
            .unwrap()
        })
        .collect()
}

/// An empty table `t (id, v)`, `v` text or bytes, sorted by `key`, at an
/// inlining limit of 10. The order is set by official DuckDB, which accepts
/// an expression there.
async fn sorted_by(key: &str, binary: bool) -> Lake {
    let lake = sqlite()(Some(10)).await;
    let v = if binary {
        DataType::Binary
    } else {
        DataType::Utf8
    };
    create_with(&lake, "t", &[("id", DataType::Int64), ("v", v)]).unwrap();
    cli(
        &lake,
        &format!("ALTER TABLE lake.main.t SET SORTED BY ({key});"),
    );
    lake
}

/// An upsert of more rows than the inlining limit into a table sorted by an
/// expression over a text or a bytes column writes the rows in the order a
/// plain insert of them writes: with the rows held, and read from a plan with
/// a sort that fits its memory and one that spills. Guards against the
/// planned upsert evaluating a sort key over rows relaid for the sort, in
/// other types than the key was planned for, which failed the key and left
/// the rows in arrival order.
#[tokio::test(flavor = "multi_thread")]
async fn a_sorted_upsert_orders_by_expression_keys() {
    for binary in [false, true] {
        for key in ["lower(v)", "v || 'x'", "length(v)", "substr(v, 2)", "upper(v) DESC"] {
            let what = format!(
                "{key} over {}",
                if binary {
                    "bytes"
                } else {
                    "text"
                }
            );
            let rows = cased(binary);
            let inserted = sorted_by(key, binary).await;
            Box::pin(inserted.table_writer().append_table("main", "t", &rows))
                .await
                .unwrap();
            let expected = inserted.rows("t").await;
            assert_eq!(expected.len(), 6000, "{what}");
            if !binary {
                // The insert did sort: by arrival, ids would rise with rowids.
                let ids: Vec<i64> = expected
                    .iter()
                    .map(|row| row.split(',').nth(1).unwrap().parse().unwrap())
                    .collect();
                assert!(!ids.is_sorted(), "{what}: the insert sorts its rows");
            }
            for way in ["held", "planned", "planned, spilling"] {
                let lake = sorted_by(key, binary).await;
                let (ctx, table) = lake.table("t").await;
                let state = ctx.state();
                let mutation = table.keyed_mutation(&["id"]);
                let result = match way {
                    "held" => mutation.upsert_by_keys(&state, rows.clone()).await,
                    "planned" => mutation.upsert_by_keys_from(&state, plan(&rows)).await,
                    _ => {
                        mutation
                            .with_options(
                                KeyedMutationOptions::default().with_sort_memory_bytes(64 << 10),
                            )
                            .upsert_by_keys_from(&state, plan(&rows))
                            .await
                    },
                }
                .unwrap_or_else(|error| panic!("{what}, {way}: {error}"));
                assert_eq!(result.rows_inserted, 6000, "{what}, {way}");
                assert!(
                    lake.rows("t").await == expected,
                    "{what}, {way}: the upsert's rows are not in the insert's order"
                );
            }
        }
    }
}

/// A sort key that fails to evaluate over the staged rows (text that is no
/// number, cast to one) leaves an upsert's rows in arrival order, as it
/// leaves a plain insert's: held, and read from a plan, which reads its
/// source a third time for it. Guards against the planned upsert failing
/// where the insert and the held upsert write, or the reverse.
#[tokio::test(flavor = "multi_thread")]
async fn a_sort_key_that_fails_leaves_arrival_order() {
    let rows = cased(false);
    let key = "CAST(v AS INTEGER)";
    let inserted = sorted_by(key, false).await;
    Box::pin(inserted.table_writer().append_table("main", "t", &rows))
        .await
        .unwrap();
    let expected = inserted.rows("t").await;
    let ids: Vec<i64> = expected
        .iter()
        .map(|row| row.split(',').nth(1).unwrap().parse().unwrap())
        .collect();
    assert!(ids.is_sorted(), "the insert keeps arrival order");
    for planned in [false, true] {
        let lake = sorted_by(key, false).await;
        let (ctx, table) = lake.table("t").await;
        let mutation = table.keyed_mutation(&["id"]);
        if planned {
            let staged = rows.clone();
            let (plan, executions) = scripted(rows[0].schema(), move |_| (staged.clone(), None));
            mutation
                .upsert_by_keys_from(&ctx.state(), plan)
                .await
                .unwrap();
            assert_eq!(
                executions.load(Ordering::SeqCst),
                3,
                "keys, the sort that fails, then arrival order"
            );
        } else {
            mutation
                .upsert_by_keys(&ctx.state(), rows.clone())
                .await
                .unwrap();
        }
        assert!(
            lake.rows("t").await == expected,
            "planned {planned}: not the insert's order"
        );
    }
}

/// A source that fails, after a batch, while the upsert's sort reads it fails
/// the upsert, which commits nothing and leaves no file, though the source
/// would read well a third time. Guards against the upsert taking any failure of its
/// sort for a sort key that does not evaluate, reading its source again and
/// appending the rows unsorted.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_sort_is_not_taken_for_a_failed_sort_key() {
    let lake = sqlite()(Some(10)).await;
    create(&lake, "t").await;
    lake.sql("ALTER TABLE lake.main.t SET SORTED BY (v)")
        .await
        .unwrap();
    lake.append_parquet("t", &batch(0..50, "a")).await;
    let before = (lake.rows("t").await, walk_files(&lake.data));
    let (ctx, table) = lake.table("t").await;
    let (rows, executions) = scripted(id_v(), |execution| match execution {
        1 => (
            vec![batch(0..50, "n")],
            Some("the source failed under the sort".to_string()),
        ),
        _ => (vec![batch(0..50, "n"), batch(50..100, "n")], None),
    });
    let error = table
        .keyed_mutation(&["id"])
        .upsert_by_keys_from(&ctx.state(), rows)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("the source failed under the sort"),
        "{error}"
    );
    assert_eq!(executions.load(Ordering::SeqCst), 2, "no third read");
    assert_eq!((lake.rows("t").await, walk_files(&lake.data)), before);
}

/// A source whose second execution returns as many rows as its first, with
/// other keys, fails the upsert: nothing is committed and no file is left,
/// whether the rows would be inlined or written to Parquet. Guards against
/// an upsert that deletes the rows matching one read's keys and appends
/// another read's rows, having compared only how many there were.
#[tokio::test(flavor = "multi_thread")]
async fn an_upsert_refuses_rows_that_change_between_reads() {
    for count in [5, 100] {
        let lake = sqlite()(Some(10)).await;
        create(&lake, "t").await;
        lake.append_parquet("t", &batch(0..200, "a")).await;
        let before = (state_of(&lake, "t").await, walk_files(&lake.data));
        let (ctx, table) = lake.table("t").await;
        let (rows, executions) = scripted(id_v(), move |execution| {
            let ids = (0..count).map(|id| id + 1000 * execution as i64);
            (vec![batch(ids, "n")], None)
        });
        let error = table
            .keyed_mutation(&["id"])
            .upsert_by_keys_from(&ctx.state(), rows)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, DuckLakeError::InvalidConfig(message)
                if message.contains("changed between reads") && message.contains("other keys")),
            "{count} rows: {error}"
        );
        assert_eq!(executions.load(Ordering::SeqCst), 2, "{count} rows");
        assert_eq!(
            (state_of(&lake, "t").await, walk_files(&lake.data)),
            before,
            "{count} rows: nothing is committed and no file is left"
        );
    }
}

/// `rows` behind a round-robin repartition into `partitions`.
fn repartitioned(rows: Arc<dyn ExecutionPlan>, partitions: usize) -> Arc<dyn ExecutionPlan> {
    Arc::new(
        datafusion::physical_plan::repartition::RepartitionExec::try_new(
            rows,
            datafusion::physical_plan::Partitioning::RoundRobinBatch(partitions),
        )
        .unwrap(),
    )
}

/// A delete and an upsert read from a plan that deals its rows out to 4 and
/// to 8 partitions charge the session's memory pool, which the repartition
/// buffers in, by what the repartition queues for readers that keep up: a
/// small part of the input. Guards against the mutation reading such a plan's
/// partitions one after another, which leaves the repartition to buffer every
/// partition but the one being read: nearly the whole upload.
#[tokio::test(flavor = "multi_thread")]
async fn a_repartitioned_plan_is_not_buffered() {
    const ROWS: usize = 2048;
    // An id, a string of 56 bytes and its offset per row.
    const BATCH_BYTES: usize = ROWS * (8 + 56 + 4);
    const BATCHES: usize = 320;
    for partitions in [4, 8] {
        for upsert in [false, true] {
            let lake = sqlite()(Some(10)).await;
            create(&lake, "t").await;
            lake.append_parquet("t", &batch(1..=5000, "a")).await;
            let (_, table) = lake.table("t").await;
            let pool = Arc::new(crate::test_alloc::BudgetPool::default());
            let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
                .with_memory_pool(
                    Arc::clone(&pool) as Arc<dyn datafusion::execution::memory_pool::MemoryPool>
                )
                .build_arc()
                .unwrap();
            let ctx = SessionContext::new_with_config_rt(
                datafusion::prelude::SessionConfig::new().with_target_partitions(2),
                runtime,
            );
            let rows = repartitioned(
                streamed(Arc::new(Generated {
                    schema: id_v(),
                    batches: BATCHES,
                    rows: ROWS,
                    executions: Arc::new(AtomicUsize::new(0)),
                })),
                partitions,
            );
            let mutation = table.keyed_mutation(&["id"]).with_options(small());
            let result = if upsert {
                mutation.upsert_by_keys_from(&ctx.state(), rows).await
            } else {
                mutation.delete_by_keys_from(&ctx.state(), rows).await
            }
            .unwrap();
            assert_eq!(result.rows_deleted, 5000);
            // A repartition queues some batches for each partition before
            // it waits for its readers: a few MiB here (about 3.7 MiB at 4
            // partitions and 6.5 MiB at 8), however long the input. Read
            // one partition at a time it queues all but that partition's
            // share of the input, over 30 of the 42 MiB that 320 batches
            // are.
            let peak = pool.peak();
            assert!(
                peak < BATCHES * BATCH_BYTES / 3,
                "{partitions} partitions, upsert {upsert}: a third of the input was \
                 buffered ({peak} bytes)"
            );
        }
    }
}

/// An update read from a plan that deals its batches out to 4 partitions,
/// with one key staged in every batch: the matched row takes the last row of
/// the staged order (the last partition's last), on every run, though the
/// partitions are read together and their batches arrive in any order.
/// Guards against the row an update takes following the order batches
/// happen to arrive in.
#[tokio::test(flavor = "multi_thread")]
async fn the_last_staged_row_does_not_depend_on_arrival() {
    // Batch `b` goes to partition `b % 4`: partition 3 ends with batch 7.
    let staged: Vec<RecordBatch> = (0..8).map(|b| batch([7], &format!("batch{b}-"))).collect();
    for run in 0..10 {
        let lake = sqlite()(Some(10)).await;
        create(&lake, "t").await;
        lake.append_parquet("t", &batch(0..20, "a")).await;
        let (ctx, table) = lake.table("t").await;
        let staged = staged.clone();
        let (rows, _) = scripted(id_v(), move |_| (staged.clone(), None));
        let updated = table
            .keyed_mutation(&["id"])
            .update_by_keys_from(&ctx.state(), repartitioned(rows, 4))
            .await
            .unwrap();
        assert_eq!(updated.rows_updated, 1);
        let rows = lake.rows("t").await;
        assert!(
            rows.iter().any(|row| row.ends_with(",7,batch7-7")),
            "run {run}: {rows:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// The methods that take batches
// ---------------------------------------------------------------------------

/// A session whose disk manager is disabled.
fn without_disk() -> SessionContext {
    let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
        .with_disk_manager_builder(
            datafusion::execution::disk_manager::DiskManagerBuilder::default()
                .with_mode(datafusion::execution::disk_manager::DiskManagerMode::Disabled),
        )
        .build_arc()
        .unwrap();
    SessionContext::new_with_config_rt(datafusion::prelude::SessionConfig::new(), runtime)
}

/// A delete by held keys that matches 2.3 million rows succeeds under a
/// session with no disk manager, as it holds its matched positions with its
/// keys. The same delete read from a plan logs more positions than its
/// buffer holds, and fails naming the option and the disk manager it needs.
/// Guards against the methods that take batches spilling, and so failing
/// where they held everything before.
#[tokio::test(flavor = "multi_thread")]
async fn held_keys_need_no_disk_manager() {
    const ROWS: i64 = 2_300_000;
    let lake = sqlite()(Some(10)).await;
    create(&lake, "t").await;
    // Ten keys over every row.
    let rows = RecordBatch::try_new(
        id_v(),
        vec![
            Arc::new(Int64Array::from_iter_values((0..ROWS).map(|row| row % 10))),
            Arc::new(StringArray::from_iter_values((0..ROWS).map(|_| "a"))),
        ],
    )
    .unwrap();
    lake.append_parquet("t", &rows).await;
    let keys = batch(0..10, "");
    let (_, table) = lake.table("t").await;
    let ctx = without_disk();
    let error = table
        .keyed_mutation(&["id"])
        .delete_by_keys_from(&ctx.state(), plan(std::slice::from_ref(&keys)))
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("KeyedMutationOptions::position_buffer_bytes")
            && error.contains("disk manager"),
        "{error}"
    );
    let deleted = table
        .keyed_mutation(&["id"])
        .delete_by_keys(&ctx.state(), vec![keys])
        .await
        .unwrap();
    assert_eq!(deleted.rows_deleted, ROWS as u64);
}

/// The rows of `t` whose `v` is `bytes` long.
async fn rows_of_width(lake: &Lake, bytes: usize) -> i64 {
    let (ctx, _) = lake.table("t").await;
    let counted = ctx
        .sql(&format!(
            "SELECT count(*) FROM lake.main.t WHERE length(v) = {bytes}"
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    counted[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0)
}

/// An update at the default options succeeds, held and read from a plan, on
/// 100 narrow rows followed by 8192 rows of 8 KB, on 4 rows of 48 MiB and
/// on 4 rows of 96 MiB, and gives every matched row its staged value. Guards
/// against a sort sized from its first batch failing on wider later rows,
/// against a single row over a share of the sort's memory failing it, and
/// against the methods that take batches sorting at all.
#[tokio::test(flavor = "multi_thread")]
async fn updates_of_skewed_and_very_wide_rows_succeed() {
    let wide = |ids: std::ops::Range<i64>, bytes: usize| {
        let values: Vec<String> = ids
            .clone()
            .map(|id| {
                let id = id.to_string();
                format!("{}{id}", "x".repeat(bytes - id.len()))
            })
            .collect();
        RecordBatch::try_new(
            id_v(),
            vec![
                Arc::new(Int64Array::from_iter_values(ids)) as ArrayRef,
                Arc::new(StringArray::from(values)),
            ],
        )
        .unwrap()
    };
    for (bytes, updated) in [(8000, 100), (48 << 20, 4), (96 << 20, 4)] {
        for planned in [false, true] {
            let what = format!("rows of {bytes} bytes, planned {planned}");
            let staged = if bytes == 8000 {
                vec![batch(0..100, "u"), wide(100..8292, bytes)]
            } else {
                vec![wide(0..4, bytes)]
            };
            let lake = sqlite()(Some(10)).await;
            create(&lake, "t").await;
            lake.append_parquet("t", &batch(0..200, "a")).await;
            let (ctx, table) = lake.table("t").await;
            let mutation = table.keyed_mutation(&["id"]);
            let result = if planned {
                let rows = MemorySourceConfig::try_new_exec(&[staged], id_v(), None).unwrap();
                mutation.update_by_keys_from(&ctx.state(), rows).await
            } else {
                mutation.update_by_keys(&ctx.state(), staged).await
            }
            .unwrap_or_else(|error| panic!("{what}: {error}"));
            let matched = if bytes == 8000 {
                200
            } else {
                4
            };
            assert_eq!(result.rows_updated, matched, "{what}");
            assert_eq!(rows_of_width(&lake, bytes).await, updated, "{what}");
        }
    }
}

/// A size of 0 is refused before a planned mutation runs its plan.
#[tokio::test(flavor = "multi_thread")]
async fn zero_sized_options_are_refused() {
    let lake = sqlite()(Some(10)).await;
    create(&lake, "t").await;
    lake.append_parquet("t", &batch(0..10, "a")).await;
    let (ctx, table) = lake.table("t").await;
    for (name, options) in [
        (
            "sort_memory_bytes",
            KeyedMutationOptions::default().with_sort_memory_bytes(0),
        ),
        (
            "key_chunk_bytes",
            KeyedMutationOptions::default().with_key_chunk_bytes(0),
        ),
        (
            "position_buffer_bytes",
            KeyedMutationOptions::default().with_position_buffer_bytes(0),
        ),
    ] {
        let (rows, executions) = scripted(id_v(), |_| (vec![batch(0..5, "n")], None));
        let error = table
            .keyed_mutation(&["id"])
            .with_options(options)
            .delete_by_keys_from(&ctx.state(), rows)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, DuckLakeError::InvalidConfig(message) if message.contains(name)),
            "{error}"
        );
        assert_eq!(executions.load(Ordering::SeqCst), 0);
    }
}

// ---------------------------------------------------------------------------
// Deletes by rowid
// ---------------------------------------------------------------------------

/// `ids` as a batch of one nullable `Int64` column, named as no table column
/// is, since the column is taken by position.
fn rowid_batch(ids: &[Option<i64>]) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("rid", DataType::Int64, true)])),
        vec![Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef],
    )
    .unwrap()
}

/// `ids` in batches of about a third of them, as a plan of two partitions.
fn rowid_plan(ids: &[i64]) -> Arc<dyn ExecutionPlan> {
    let ids: Vec<Option<i64>> = ids.iter().copied().map(Some).collect();
    let batches: Vec<RecordBatch> = if ids.is_empty() {
        vec![rowid_batch(&[])]
    } else {
        ids.chunks(ids.len().div_ceil(3)).map(rowid_batch).collect()
    };
    plan(&batches)
}

/// Delete the rows of `table` with `ids`: held through `delete_rowids`, or
/// planned through `delete_rowids_from` under `Run::Planned`'s options.
async fn delete_by_rowid(
    lake: &Lake,
    table: &str,
    ids: &[i64],
    run: &Run,
) -> Result<KeyedMutationResult, DuckLakeError> {
    let (ctx, table) = lake.table(table).await;
    let state = ctx.state();
    match run {
        Run::Held => table.delete_rowids(&state, ids).await,
        Run::Planned(options) => {
            table
                .keyed_mutation(&[])
                .with_concurrency(1)
                .with_options(options.clone())
                .delete_rowids_from(&state, rowid_plan(ids))
                .await
        },
    }
}

/// Delete the rows with `ids` from both catalogs, the first held and the
/// second planned under `options`, and require the same outcome and the same
/// state afterwards.
async fn both_by_rowid(
    lakes: &[Lake; 2],
    table: &str,
    ids: &[i64],
    options: &KeyedMutationOptions,
    what: &str,
) -> Result<KeyedMutationResult, String> {
    let held = delete_by_rowid(&lakes[0], table, ids, &Run::Held)
        .await
        .map_err(|error| error.to_string());
    let planned = delete_by_rowid(&lakes[1], table, ids, &Run::Planned(options.clone()))
        .await
        .map_err(|error| error.to_string());
    assert_eq!(held, planned, "{what}: the outcome");
    let expected = state_of(&lakes[0], table).await;
    let found = state_of(&lakes[1], table).await;
    assert_eq!(
        expected,
        found,
        "{what}: the catalogs differ\n held:\n{}\n planned:\n{}",
        expected.join("\n"),
        found.join("\n")
    );
    held
}

/// The rowids of the live rows of `table`, from `rowid,...` lines.
async fn live_rowids(lake: &Lake, table: &str) -> Vec<i64> {
    lake.rows(table)
        .await
        .iter()
        .map(|row| row.split(',').next().unwrap().parse().unwrap())
        .collect()
}

/// `merge_adjacent_files` on `main.<table>` of `lake`, under the defaults.
async fn merge(lake: &Lake, table: &str) -> datafusion_ducklake::CompactionResult {
    let (ctx, table) = lake.table(table).await;
    table
        .merge_adjacent_files(&ctx.state(), datafusion_ducklake::MergeOptions::default())
        .await
        .unwrap()
}

/// Flush `lake`'s inlined rows to Parquet.
async fn flush(lake: &Lake) {
    let ctx = SessionContext::new();
    lake.catalog()
        .flush_inlined_data(&ctx.state(), None, None)
        .await
        .unwrap();
}

/// The live files of `table` whose rows embed their rowids.
async fn embedded_files(lake: &Lake, table: &str) -> usize {
    let (ctx, table) = lake.table(table).await;
    let state = ctx.state();
    let mut embedded = 0;
    for file in table.files().unwrap() {
        if table.file_row_id_layout(&state, &file).await.unwrap()
            == Some(datafusion_ducklake::RowIdLayout::Embedded)
        {
            embedded += 1;
        }
    }
    embedded
}

/// Generated histories of deletes by rowid over a table of Parquet files and
/// inlined rows, at inlining limits `0`, `3` and `10`, interleaved with keyed
/// updates (whose new versions keep their rowids, in files that embed them or
/// inlined), upserts, flushes and merges, and with ids given more than once
/// and ids no live row has: the delete read from a plan under one-id chunks
/// and spilling buffers leaves exactly what `delete_rowids` leaves, after
/// every step. Guards against recording a file's deletions per chunk (which
/// would inline, or write a delete file, where the whole delete ends the file
/// or passes the limit), against a row located twice or not at all across
/// chunks, and against a duplicate id counted twice.
#[tokio::test(flavor = "multi_thread")]
async fn rowid_histories_match_under_tiny_buffers() {
    let (mut ended, mut delete_files, mut inlined, mut embedded) = (0i64, 0i64, 0i64, 0usize);
    for (seed, limit) in [(1u64, 0usize), (2, 3), (3, 10), (4, 3)] {
        let lakes = pair(limit, |lake| async move {
            create(&lake, "t").await;
            lake.append_parquet("t", &batch(0..8, "a")).await;
            lake.append_parquet("t", &batch(8..14, "b")).await;
            lake.append("t", &batch(14..17, "c")).await;
            lake.append_parquet("t", &batch(17..40, "d")).await;
            lake
        })
        .await;
        let mut rng = Rng(0x51ED_270B_2F3A_9C4D ^ seed);
        let chunk_bytes = [1, 1, 700, 3000][seed as usize - 1];
        for step in 0..16 {
            let what = format!("seed {seed}, limit {limit}, step {step}");
            match rng.below(8) {
                0 => {
                    let keys: Vec<i64> = (0..1 + rng.below(10))
                        .map(|_| rng.below(48) as i64)
                        .collect();
                    let rows = vec![batch(keys, &format!("u{step}_"))];
                    both(
                        &lakes,
                        "t",
                        &["id"],
                        &Op::Update(rows),
                        &tiny(chunk_bytes),
                        &what,
                    )
                    .await
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                },
                1 => {
                    let start = 40 + rng.below(10) as i64;
                    let rows = vec![batch(start..start + 1 + rng.below(6) as i64, "n")];
                    both(
                        &lakes,
                        "t",
                        &["id"],
                        &Op::Upsert(rows),
                        &tiny(chunk_bytes),
                        &what,
                    )
                    .await
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                },
                2 => {
                    let flush_first = rng.below(2) == 0;
                    for lake in &lakes {
                        if flush_first {
                            flush(lake).await;
                        }
                        merge(lake, "t").await;
                    }
                    assert_eq!(
                        state_of(&lakes[0], "t").await,
                        state_of(&lakes[1], "t").await
                    );
                    embedded = embedded.max(embedded_files(&lakes[1], "t").await);
                },
                _ => {
                    let live = live_rowids(&lakes[0], "t").await;
                    let mut ids: Vec<i64> = (0..1 + rng.below(8))
                        .filter_map(|_| match rng.below(6) {
                            // An id no live row has: deleted, or never assigned.
                            0 => Some(rng.below(120) as i64),
                            _ if live.is_empty() => None,
                            _ => Some(live[rng.below(live.len() as u64) as usize]),
                        })
                        .collect();
                    if rng.below(3) == 0 && !live.is_empty() {
                        // A run of neighbours, which ends a small file or
                        // passes the limit.
                        let at = rng.below(live.len() as u64) as usize;
                        ids.extend(live[at..(at + 9).min(live.len())].iter().copied());
                    }
                    if rng.below(2) == 0 && !ids.is_empty() {
                        let again = ids[rng.below(ids.len() as u64) as usize];
                        ids.push(again);
                    }
                    let ids = shuffled(ids, seed * 100 + step);
                    both_by_rowid(&lakes, "t", &ids, &tiny(chunk_bytes), &what)
                        .await
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                },
            }
        }
        let count = async |sql: &str| -> i64 { dump(&lakes[1], sql).await[0].parse().unwrap() };
        ended +=
            count("SELECT count(*) FROM ducklake_data_file WHERE end_snapshot IS NOT NULL").await;
        delete_files += count("SELECT count(*) FROM ducklake_delete_file").await;
        if limit > 0 {
            let table_id = lakes[1].table_id("t");
            inlined += count(&format!(
                "SELECT count(*) FROM ducklake_inlined_delete_{table_id}"
            ))
            .await;
        }
    }
    assert!(
        ended > 0 && delete_files > 0 && inlined > 0 && embedded > 0,
        "the histories ended {ended} files, wrote {delete_files} delete files, inlined \
         {inlined} deletions and left at most {embedded} files that embed their rowids"
    );
}

/// Deletes by rowid of the rows of a table that keyed updates and a merge
/// moved into files that embed their rowids, at inlining limits `0` (the new
/// versions in Parquet) and `10` (inlined, then flushed): ids in the merged
/// file, in the updated versions, in untouched files and inlined, given in
/// one-id chunks, with duplicates and ids of rows already deleted. Each
/// leaves what `delete_rowids` leaves.
#[tokio::test(flavor = "multi_thread")]
async fn rowid_deletes_reach_merged_and_updated_rows() {
    for limit in [0usize, 10] {
        let lakes = pair(limit, |lake| async move {
            create(&lake, "t").await;
            for file in 0..4i64 {
                lake.append_parquet("t", &batch(file * 50..(file + 1) * 50, "a"))
                    .await;
            }
            let (ctx, table) = lake.table("t").await;
            table
                .keyed_mutation(&["id"])
                .update_by_keys(&ctx.state(), vec![batch((0..200).step_by(7), "u")])
                .await
                .unwrap();
            let (ctx, table) = lake.table("t").await;
            table
                .delete_rowids(&ctx.state(), &[1, 2, 3, 120])
                .await
                .unwrap();
            if limit > 0 {
                flush(&lake).await;
            }
            merge(&lake, "t").await;
            lake.append("t", &batch(200..205, "i")).await;
            lake
        })
        .await;
        assert!(
            embedded_files(&lakes[1], "t").await > 0,
            "limit {limit}: a file embeds its rowids"
        );
        let live = live_rowids(&lakes[0], "t").await;
        // Every fifth live row, the ids deleted before, the updated rows'
        // ids, and ids never assigned, each a few times over.
        let mut ids: Vec<i64> = live.iter().copied().step_by(5).collect();
        ids.extend([1, 2, 3, 120, 7, 14, 21, 1000, 1001]);
        ids.extend(live.iter().rev().take(3));
        ids.extend(ids.clone().iter().take(10));
        let ids = shuffled(ids, 17);
        let deleted = both_by_rowid(&lakes, "t", &ids, &tiny(1), &format!("limit {limit}"))
            .await
            .unwrap();
        let expected: std::collections::HashSet<i64> =
            ids.iter().copied().filter(|id| live.contains(id)).collect();
        assert_eq!(
            deleted.rows_deleted as usize,
            expected.len(),
            "limit {limit}"
        );
        // Nothing left to delete: no snapshot.
        let again = both_by_rowid(
            &lakes,
            "t",
            &ids,
            &tiny(1),
            &format!("limit {limit}, again"),
        )
        .await
        .unwrap();
        assert_eq!(again, KeyedMutationResult::default());
    }
}

/// A delete by rowid over six files of several row groups each, some with
/// delete files, and inlined rows: a third of the rows and ids no row has,
/// shuffled, the sort spilling and the chunks a few hundred ids. The files
/// end, or get delete files, as `delete_rowids`'s do; and the bytes read from
/// storage are the same in one chunk as in many, the files whose rowid range
/// holds none of a chunk's ids being skipped without a read. Guards against a
/// chunk that reads every file of the table.
#[tokio::test(flavor = "multi_thread")]
async fn rowid_chunks_read_only_the_files_that_hold_them() {
    use datafusion_ducklake::DuckLakeWriteOptions;
    const PER_FILE: i64 = 5_000;
    let seed = |lake: Lake, deletes: bool| async move {
        create(&lake, "t").await;
        let mut options = DuckLakeWriteOptions::default().with_data_inlining_row_limit(0);
        options.max_row_group_rows = Some(1024);
        for file in 0..6i64 {
            lake.table_writer()
                .with_options(&options)
                .append_table(
                    "main",
                    "t",
                    &[batch(file * PER_FILE..(file + 1) * PER_FILE, "a")],
                )
                .await
                .unwrap();
        }
        lake.append("t", &batch(30_000..30_004, "i")).await;
        if deletes {
            let (ctx, table) = lake.table("t").await;
            let doomed: Vec<i64> = (0..30_000).filter(|id| id % 101 == 0).collect();
            table.delete_rowids(&ctx.state(), &doomed).await.unwrap();
        }
        lake
    };
    let lakes = pair(5, |lake| seed(lake, true)).await;
    assert!(lakes[1].delete_files("t") >= 6);
    let mut ids: Vec<i64> = (0..30_004).filter(|id| id % 3 == 0).collect();
    ids.extend(40_000..40_100);
    ids.extend((0..300).map(|id| id * 7));
    let ids = shuffled(ids, 23);
    let options = KeyedMutationOptions::default()
        .with_sort_memory_bytes(256 * 1024)
        .with_key_chunk_bytes(48 * 1024)
        .with_position_buffer_bytes(4096);
    let deleted = both_by_rowid(&lakes, "t", &ids, &options, "spread")
        .await
        .unwrap();
    // Rowids are the ids here: the rows were appended in id order.
    let expected = ids
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<i64>>()
        .into_iter()
        .filter(|id| *id < 30_004 && (*id >= 30_000 || id % 101 != 0))
        .count();
    assert_eq!(deleted.rows_deleted as usize, expected);

    // A few ids in two files without delete files, deleted in one chunk and
    // in one-id chunks from catalogs built alike: only the files' footers are
    // read, once each, either way. (A delete file is read by the pages its
    // `pos` statistics select for a chunk's positions, which the chunks
    // change.)
    let few: Vec<i64> = vec![5, 6, 900, 4_999, 12_000, 12_001, 12_002, 30_001];
    let mut read = Vec::new();
    for chunk_bytes in [128 << 20, 1] {
        let lake = seed(sqlite()(Some(5)).await, false).await;
        let (ctx, table) = lake.table("t").await;
        let store = Arc::new(crate::resolve_positions_projection_tests::ByteCountingStore::new());
        ctx.runtime_env().register_object_store(
            &url::Url::parse("file:///").unwrap(),
            Arc::clone(&store) as Arc<dyn object_store::ObjectStore>,
        );
        store.take();
        let deleted = table
            .keyed_mutation(&[])
            .with_options(tiny(chunk_bytes))
            .delete_rowids_from(&ctx.state(), rowid_plan(&few))
            .await
            .unwrap();
        assert_eq!(deleted.rows_deleted, 8, "chunks of {chunk_bytes} bytes");
        read.push(store.take());
    }
    assert!(read[0] > 0, "the files' footers are read");
    assert_eq!(
        read[0], read[1],
        "bytes read in one chunk, then in one-id chunks"
    );
}

/// A plan of rowids that is not one `Int64` column, or that holds a NULL, is
/// refused with `InvalidConfig` before anything is written, the type before
/// the plan runs. Guards against a NULL id taken for "no row" and the rest
/// deleted, and against another integer type widened.
#[tokio::test(flavor = "multi_thread")]
async fn rowid_plans_are_checked_before_anything_is_written() {
    let lake = sqlite()(Some(3)).await;
    create(&lake, "t").await;
    lake.append_parquet("t", &batch(0..10, "a")).await;
    lake.append("t", &batch(10..12, "i")).await;
    let before = state_of(&lake, "t").await;
    let files_before = walk_files(&lake.data);
    let (ctx, table) = lake.table("t").await;
    let state = ctx.state();
    let refused = |error: DuckLakeError, expected: &str| {
        assert!(
            matches!(&error, DuckLakeError::InvalidConfig(message) if message.contains(expected)),
            "{error}"
        );
    };
    let int32 = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "rowid",
            DataType::Int32,
            true,
        )])),
        vec![Arc::new(arrow::array::Int32Array::from(vec![1, 2])) as ArrayRef],
    )
    .unwrap();
    let (rows, executions) = scripted(int32.schema(), move |_| (vec![int32.clone()], None));
    let error = table
        .keyed_mutation(&[])
        .delete_rowids_from(&state, rows)
        .await
        .unwrap_err();
    refused(error, "the rowid column must be Int64, got Int32");
    assert_eq!(executions.load(Ordering::SeqCst), 0);
    let two = batch(0..2, "a");
    let (rows, executions) = scripted(two.schema(), move |_| (vec![two.clone()], None));
    let error = table
        .keyed_mutation(&[])
        .delete_rowids_from(&state, rows)
        .await
        .unwrap_err();
    refused(error, "the plan has 2 columns");
    assert_eq!(executions.load(Ordering::SeqCst), 0);
    // A NULL after rows that match, read under one-id chunks.
    let ids =
        vec![rowid_batch(&[Some(0), Some(1), Some(10)]), rowid_batch(&[Some(2), None, Some(11)])];
    let error = table
        .keyed_mutation(&[])
        .with_options(tiny(1))
        .delete_rowids_from(&state, plan(&ids))
        .await
        .unwrap_err();
    refused(error, "the rowid column holds a NULL");
    assert_eq!(state_of(&lake, "t").await, before);
    assert_eq!(walk_files(&lake.data), files_before);
    // Without the NULL the same ids delete their rows.
    let ids = vec![rowid_batch(&[Some(0), Some(1), Some(10)]), rowid_batch(&[Some(2), Some(11)])];
    let deleted = table
        .keyed_mutation(&[])
        .with_options(tiny(1))
        .delete_rowids_from(&state, plan(&ids))
        .await
        .unwrap();
    assert_eq!(deleted.rows_deleted, 5);
}

/// Rowids made as they are asked for: `batches` batches of `rows` ids each,
/// from the largest down.
#[derive(Debug)]
struct GeneratedRowids {
    schema: SchemaRef,
    batches: usize,
    rows: usize,
}

impl datafusion::physical_plan::streaming::PartitionStream for GeneratedRowids {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(
        &self,
        _ctx: Arc<datafusion::execution::TaskContext>,
    ) -> datafusion::execution::SendableRecordBatchStream {
        let (schema, batches, rows) = (Arc::clone(&self.schema), self.batches, self.rows);
        let total = (batches * rows) as i64;
        let made = futures::stream::iter(0..batches).map(move |batch| {
            let first = total - (batch * rows) as i64;
            let ids: Vec<i64> = (0..rows as i64).map(|row| first - 1 - row).collect();
            Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(ids))],
            )?)
        });
        Box::pin(
            datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                made,
            ),
        )
    }
}

/// A delete of two million rowids, read from a plan that makes them as they
/// are asked for, over a table of 5000 rows: it deletes every row, and the
/// most it allocates at once is under a third of the ids' own bytes.
/// `delete_rowids` takes the ids as a slice its caller holds. Guards against
/// a `delete_rowids_from` that collects its plan or locates every id at once.
#[test]
fn a_planned_rowid_delete_allocates_a_fraction_of_its_ids() {
    const BATCHES: usize = 1000;
    const ROWS: usize = 2048;
    let ids = BATCHES * ROWS * std::mem::size_of::<i64>();
    let rt = current_thread();
    let lake = rt.block_on(async {
        let lake = sqlite()(Some(10)).await;
        create(&lake, "t").await;
        lake.append_parquet("t", &batch(1..=4995, "a")).await;
        lake.append("t", &batch(4995..5000, "i")).await;
        lake
    });
    let (ctx, table) = rt.block_on(lake.table("t"));
    let state = ctx.state();
    let rows = streamed(Arc::new(GeneratedRowids {
        schema: Arc::new(Schema::new(vec![Field::new(
            "rowid",
            DataType::Int64,
            false,
        )])),
        batches: BATCHES,
        rows: ROWS,
    }));
    let mutation = table.keyed_mutation(&[]).with_options(small());
    let (result, peak) = measured(&rt, mutation.delete_rowids_from(&state, rows));
    let result = result.unwrap();
    assert_eq!(result.rows_deleted, 5000, "every row is deleted");
    assert!(
        peak < ids / 3,
        "{ids} bytes of rowids, {peak} allocated at once"
    );
    assert!(rt.block_on(lake.rows("t")).is_empty());
}

// ---------------------------------------------------------------------------
// The session's memory pool
// ---------------------------------------------------------------------------

/// The session's memory pool, a `FairSpillPool` of `limit` bytes, recording
/// the most it held at once.
#[derive(Debug)]
pub(crate) struct TrackingPool {
    inner: datafusion::execution::memory_pool::FairSpillPool,
    peak: AtomicUsize,
    /// Each reservation refused: its consumer's name and the bytes asked.
    refusals: std::sync::Mutex<Vec<(String, usize)>>,
    /// The consumers (by id) refused since their last growth, and the times
    /// one of them gave bytes back before it next grew.
    refused_since: std::sync::Mutex<std::collections::HashSet<usize>>,
    shrunk_while_refused: AtomicUsize,
}

impl TrackingPool {
    pub(crate) fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: datafusion::execution::memory_pool::FairSpillPool::new(limit),
            peak: AtomicUsize::new(0),
            refusals: std::sync::Mutex::new(Vec::new()),
            refused_since: std::sync::Mutex::new(std::collections::HashSet::new()),
            shrunk_while_refused: AtomicUsize::new(0),
        })
    }

    pub(crate) fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    pub(crate) fn reserved(&self) -> usize {
        datafusion::execution::memory_pool::MemoryPool::reserved(&self.inner)
    }

    fn note(&self) {
        self.peak.fetch_max(self.reserved(), Ordering::SeqCst);
    }

    /// A session whose memory pool this is.
    pub(crate) fn session(self: &Arc<Self>) -> SessionContext {
        let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(self) as _)
            .build_arc()
            .unwrap();
        SessionContext::new_with_config_rt(datafusion::prelude::SessionConfig::new(), runtime)
    }
}

impl std::fmt::Display for TrackingPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tracking {}", self.inner)
    }
}

impl datafusion::execution::memory_pool::MemoryPool for TrackingPool {
    fn name(&self) -> &str {
        "tracking pool"
    }

    fn register(&self, consumer: &datafusion::execution::memory_pool::MemoryConsumer) {
        self.inner.register(consumer);
    }

    fn unregister(&self, consumer: &datafusion::execution::memory_pool::MemoryConsumer) {
        self.inner.unregister(consumer);
    }

    fn grow(
        &self,
        reservation: &datafusion::execution::memory_pool::MemoryReservation,
        additional: usize,
    ) {
        self.inner.grow(reservation, additional);
        self.note();
    }

    fn shrink(
        &self,
        reservation: &datafusion::execution::memory_pool::MemoryReservation,
        shrink: usize,
    ) {
        if shrink > 0
            && self
                .refused_since
                .lock()
                .unwrap()
                .contains(&reservation.consumer().id())
        {
            self.shrunk_while_refused.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.shrink(reservation, shrink);
    }

    fn try_grow(
        &self,
        reservation: &datafusion::execution::memory_pool::MemoryReservation,
        additional: usize,
    ) -> datafusion::error::Result<()> {
        if let Err(error) = self.inner.try_grow(reservation, additional) {
            self.refusals
                .lock()
                .unwrap()
                .push((reservation.consumer().name().to_string(), additional));
            self.refused_since
                .lock()
                .unwrap()
                .insert(reservation.consumer().id());
            return Err(error);
        }
        if additional > 0 {
            self.refused_since
                .lock()
                .unwrap()
                .remove(&reservation.consumer().id());
        }
        self.note();
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.reserved()
    }

    fn memory_limit(&self) -> datafusion::execution::memory_pool::MemoryLimit {
        self.inner.memory_limit()
    }
}

/// `main.<table>` of `lake`, writable, in `ctx`.
pub(crate) async fn table_in(
    lake: &Lake,
    ctx: &SessionContext,
    table: &str,
) -> datafusion_ducklake::DuckLakeTable {
    datafusion_ducklake::DuckLakeCatalog::register(ctx, "lake", lake.catalog());
    let provider = ctx
        .catalog("lake")
        .unwrap()
        .schema("main")
        .unwrap()
        .table(table)
        .await
        .unwrap()
        .unwrap();
    (provider.as_ref() as &dyn std::any::Any)
        .downcast_ref::<datafusion_ducklake::DuckLakeTable>()
        .unwrap()
        .clone()
}

/// Whether `error` is the session's pool refusing the mutation memory:
/// DataFusion's resources-exhausted error, its chain kept, under a message
/// saying what the memory was for.
pub(crate) fn refused_by_pool(error: &DuckLakeError) -> bool {
    matches!(
        error,
        DuckLakeError::DataFusion(inner)
            if matches!(
                inner.find_root(),
                datafusion::error::DataFusionError::ResourcesExhausted(_)
            )
    ) && error
        .to_string()
        .contains("the session's memory pool has no room")
}

/// Run planned mutation `kind` of `rows` (rowids for `delete_rowids`) on
/// `table` in `state` under `options`.
async fn run_planned(
    table: &datafusion_ducklake::DuckLakeTable,
    state: &dyn datafusion::catalog::Session,
    kind: &str,
    rows: Arc<dyn ExecutionPlan>,
    options: KeyedMutationOptions,
) -> Result<KeyedMutationResult, DuckLakeError> {
    let mutation = if kind == "delete_rowids" {
        table.keyed_mutation(&[])
    } else {
        table.keyed_mutation(&["id"])
    }
    .with_options(options);
    match kind {
        "delete" => mutation.delete_by_keys_from(state, rows).await,
        "update" => mutation.update_by_keys_from(state, rows).await,
        "upsert" => mutation.upsert_by_keys_from(state, rows).await,
        _ => mutation.delete_rowids_from(state, rows).await,
    }
}

/// Each planned mutation, a delete by rowid among them, on a session whose
/// pool is large enough, with a position buffer of 1 MiB and of 1 KiB (5000
/// positions in more runs than are read back at once, merged in two
/// passes): the most the session's pool saw at once covers what the
/// mutation allocated at once (measured by the counting allocator), but for
/// what the pool is documented not to see, and the pool is empty once the
/// mutation returns. Guards against memory of the mutation's that grows with
/// the staged rows or matched positions uncharged.
#[test]
fn the_session_pool_sees_what_a_planned_mutation_holds() {
    const BATCHES: usize = 345;
    const ROWS: usize = 2048;
    // What the pool does not see: the catalog's reads, the file being read
    // and the staged batch; for an upsert, the Parquet writer's row group of
    // appended rows too.
    let uncharged = |kind: &str| {
        if kind == "upsert" {
            5 << 20
        } else {
            2 << 20
        }
    };
    let rt = current_thread();
    for buffer in [1 << 20, 1 << 10] {
        for kind in ["delete", "update", "upsert", "delete_rowids"] {
            let what = format!("{kind}, position buffer of {buffer} bytes");
            let lake = rt.block_on(async {
                let lake = sqlite()(Some(10)).await;
                create(&lake, "t").await;
                lake.append_parquet("t", &batch(1..=5000, "a")).await;
                lake
            });
            let pool = TrackingPool::new(1 << 30);
            let ctx = pool.session();
            let table = rt.block_on(table_in(&lake, &ctx, "t"));
            let state = ctx.state();
            let rows = if kind == "delete_rowids" {
                streamed(Arc::new(GeneratedRowids {
                    schema: Arc::new(Schema::new(vec![Field::new(
                        "rowid",
                        DataType::Int64,
                        false,
                    )])),
                    batches: BATCHES,
                    rows: ROWS,
                }))
            } else {
                streamed(Arc::new(Generated {
                    schema: id_v(),
                    batches: BATCHES,
                    rows: ROWS,
                    executions: Arc::new(AtomicUsize::new(0)),
                }))
            };
            let options = small().with_position_buffer_bytes(buffer);
            let (result, peak) = measured(&rt, run_planned(&table, &state, kind, rows, options));
            let result = result.unwrap_or_else(|error| panic!("{what}: {error}"));
            assert_eq!(result.rows_deleted + result.rows_updated, 5000, "{what}");
            assert!(
                peak <= pool.peak() + uncharged(kind),
                "{what}: {peak} bytes allocated at once, the pool saw at most {}",
                pool.peak()
            );
            assert_eq!(pool.reserved(), 0, "{what}: left reserved");
        }
    }
}

/// An update of rows of 6 MiB each, read from a plan, spilling at 96 KiB:
/// the sort raises its threshold to hold the wide rows, and the session's
/// pool sees the bytes the sort then holds, far past the configured sizes.
/// Guards against the raise for a wide piece of staged rows going
/// uncharged.
#[tokio::test(flavor = "multi_thread")]
async fn a_wide_staged_row_is_charged_to_the_session_pool() {
    const BYTES: usize = 6 << 20;
    let lake = sqlite()(Some(10)).await;
    create(&lake, "t").await;
    lake.append_parquet("t", &batch(0..200, "a")).await;
    let wide = RecordBatch::try_new(
        id_v(),
        vec![
            Arc::new(Int64Array::from_iter_values(0..3)) as ArrayRef,
            Arc::new(StringArray::from_iter_values(
                (0..3).map(|_| "w".repeat(BYTES)),
            )),
        ],
    )
    .unwrap();
    let pool = TrackingPool::new(1 << 30);
    let ctx = pool.session();
    let table = table_in(&lake, &ctx, "t").await;
    let options = tiny(1);
    let configured =
        options.sort_memory_bytes + options.key_chunk_bytes + options.position_buffer_bytes;
    let updated = table
        .keyed_mutation(&["id"])
        .with_options(options)
        .update_by_keys_from(&ctx.state(), plan(&[wide]))
        .await
        .unwrap();
    assert_eq!(updated.rows_updated, 3);
    assert!(
        pool.peak() >= BYTES && pool.peak() > configured,
        "the pool saw at most {} bytes for rows of {BYTES}, {configured} configured",
        pool.peak()
    );
    assert_eq!(pool.reserved(), 0);
}

/// Each planned mutation on a session whose pool is too small for it, at
/// sizes from 4 KiB up, fails with the pool's resources-exhausted error, its
/// chain kept, and commits and leaves nothing; or, given enough, succeeds and
/// gives back all it took. The sizes reach each place the mutation takes
/// memory from the pool. Guards against a refusal taken for "no room, carry
/// on", and against delete files left behind.
#[tokio::test(flavor = "multi_thread")]
async fn a_session_pool_too_small_refuses_and_commits_nothing() {
    let seed = |lake: Lake| async move {
        create(&lake, "t").await;
        for file in 0..3i64 {
            lake.append_parquet("t", &batch(file * 4000..(file + 1) * 4000, "a"))
                .await;
        }
        lake.append("t", &batch(12_000..12_003, "i")).await;
        lake
    };
    let ids: Vec<i64> = (0..12_003).filter(|id| id % 2 == 0).collect();
    let keys = |prefix: &str| -> Vec<RecordBatch> {
        ids.chunks(1500)
            .map(|ids| batch(ids.iter().copied(), prefix))
            .collect()
    };
    let mut refused_at = std::collections::BTreeSet::new();
    for kind in ["delete", "update", "upsert", "delete_rowids"] {
        let mut limit = 4 << 10;
        loop {
            let what = format!("{kind} under {limit} bytes");
            let lake = seed(sqlite()(Some(3)).await).await;
            let before = state_of(&lake, "t").await;
            let files_before = walk_files(&lake.data);
            let pool = TrackingPool::new(limit);
            let ctx = pool.session();
            let table = table_in(&lake, &ctx, "t").await;
            let options = KeyedMutationOptions::default()
                .with_sort_memory_bytes(64 << 10)
                .with_key_chunk_bytes(48 << 10)
                .with_position_buffer_bytes(32 << 10);
            let rows = match kind {
                "delete" => plan(&keys("")),
                "update" => plan(&keys("u")),
                "upsert" => plan(&keys("n")),
                _ => rowid_plan(&ids),
            };
            let outcome = run_planned(&table, &ctx.state(), kind, rows, options).await;
            assert_eq!(pool.reserved(), 0, "{what}: left reserved");
            match outcome {
                Err(error) => {
                    assert!(refused_by_pool(&error), "{what}: {error}");
                    assert_eq!(state_of(&lake, "t").await, before, "{what}");
                    assert_eq!(walk_files(&lake.data), files_before, "{what}");
                    let message = error.to_string();
                    let stage = message
                        .split("a keyed mutation could not ")
                        .nth(1)
                        .and_then(|rest| rest.split(':').next())
                        .unwrap_or("?")
                        .to_string();
                    refused_at.insert(stage);
                },
                Ok(result) => {
                    assert!(
                        result.rows_deleted + result.rows_updated > 0,
                        "{what}: {result:?}"
                    );
                    break;
                },
            }
            limit = limit * 5 / 4;
        }
    }
    for stage in [
        "sort its staged rows",
        "hold a chunk of its staged keys",
        "hold a data file's rows as it matches them",
        "hold the runs of matched positions it reads back",
        "hold a data file's deletions as it records them",
    ] {
        assert!(
            refused_at.contains(stage),
            "never refused to {stage}: {refused_at:?}"
        );
    }
}

/// The same mutations, held on a session with the default pool and read
/// from a plan under one-key chunks and spilling buffers on a session whose
/// fair pool is large enough, leave the same rows and catalog rows, and the
/// pool is empty after each. Guards against the accounting changing what a
/// mutation does.
#[tokio::test(flavor = "multi_thread")]
async fn a_large_enough_session_pool_changes_nothing() {
    let lakes = pair(3, |lake| async move {
        create(&lake, "t").await;
        lake.append_parquet("t", &batch(0..30, "a")).await;
        lake.append("t", &batch(30..33, "i")).await;
        lake.append_parquet("t", &batch(33..60, "b")).await;
        lake
    })
    .await;
    let pool = TrackingPool::new(64 << 20);
    let ctx = pool.session();
    let ops = [
        ("update", plan(&[batch((0..60).step_by(4), "u")])),
        ("delete", plan(&[batch((1..60).step_by(5), "")])),
        ("upsert", plan(&[batch(55..70, "n")])),
    ];
    for (kind, rows) in ops {
        let (hctx, held) = lakes[0].table("t").await;
        let batches = datafusion::physical_plan::collect(Arc::clone(&rows), hctx.task_ctx())
            .await
            .unwrap();
        let mutation = held.keyed_mutation(&["id"]);
        let expected = match kind {
            "update" => mutation.update_by_keys(&hctx.state(), batches).await,
            "delete" => mutation.delete_by_keys(&hctx.state(), batches).await,
            _ => mutation.upsert_by_keys(&hctx.state(), batches).await,
        }
        .unwrap();
        let table = table_in(&lakes[1], &ctx, "t").await;
        let found = run_planned(&table, &ctx.state(), kind, rows, tiny(1))
            .await
            .unwrap();
        assert_eq!(expected, found, "{kind}");
        assert_eq!(
            state_of(&lakes[0], "t").await,
            state_of(&lakes[1], "t").await,
            "{kind}"
        );
        assert_eq!(pool.reserved(), 0, "{kind}");
    }
    let live = live_rowids(&lakes[0], "t").await;
    let ids: Vec<i64> = live.iter().copied().step_by(3).chain([500, 501]).collect();
    let (hctx, held) = lakes[0].table("t").await;
    let expected = held.delete_rowids(&hctx.state(), &ids).await.unwrap();
    let table = table_in(&lakes[1], &ctx, "t").await;
    let found = run_planned(
        &table,
        &ctx.state(),
        "delete_rowids",
        rowid_plan(&ids),
        tiny(1),
    )
    .await
    .unwrap();
    assert_eq!(expected, found, "delete_rowids");
    assert_eq!(
        state_of(&lakes[0], "t").await,
        state_of(&lakes[1], "t").await
    );
    assert!(pool.peak() > 0);
    assert_eq!(pool.reserved(), 0);
}

/// What one delete of [`sweep_recording`] did under one pool size.
#[derive(Debug)]
struct Swept {
    limit: usize,
    outcome: Result<KeyedMutationResult, String>,
    /// Whether the pool refused the first file's copy of its positions.
    first_refused: bool,
    /// The times a file's reservation the pool refused gave bytes back
    /// before it next grew.
    shrunk_while_refused: usize,
}

/// Two Parquet files of 20,000 rows and a delete of 12,000 rows of the first
/// and 3,000 of the second, its positions recorded two files at once
/// (`concurrency` 2) or one (`concurrency` 1) on a session whose pool is
/// swept upward from `from` bytes, a little below where the recording
/// becomes what refuses: at each size the delete either commits what
/// `delete_by_keys` commits, or is refused committing nothing, and the pool
/// is empty after it. Recording the first file copies its 12,000 positions
/// (16 bytes each), the most the delete holds at once; the second's copy is
/// a quarter of it.
async fn sweep_recording(concurrency: usize, from: usize) -> Vec<Swept> {
    const FIRST_COPY: usize = 12_000 * 16;
    let seed = |lake: Lake| async move {
        create(&lake, "t").await;
        lake.append_parquet("t", &batch(0..20_000, "a")).await;
        lake.append_parquet("t", &batch(20_000..40_000, "b")).await;
        lake
    };
    let keys: Vec<i64> = (0..12_000).chain(20_000..23_000).collect();
    let expected = {
        let lake = seed(sqlite()(Some(3)).await).await;
        let (ctx, table) = lake.table("t").await;
        table
            .keyed_mutation(&["id"])
            .delete_by_keys(&ctx.state(), vec![batch(keys.iter().copied(), "")])
            .await
            .unwrap();
        state_of(&lake, "t").await
    };
    let mut swept = Vec::new();
    let mut limit = from;
    while limit < 4 << 20 {
        let lake = seed(sqlite()(Some(3)).await).await;
        let before = state_of(&lake, "t").await;
        let files_before = walk_files(&lake.data);
        let pool = TrackingPool::new(limit);
        let ctx = pool.session();
        let table = table_in(&lake, &ctx, "t").await;
        let outcome = table
            .keyed_mutation(&["id"])
            .with_concurrency(concurrency)
            .with_options(
                KeyedMutationOptions::default()
                    .with_sort_memory_bytes(64 << 10)
                    .with_key_chunk_bytes(64 << 10)
                    .with_position_buffer_bytes(1 << 20),
            )
            .delete_by_keys_from(&ctx.state(), plan(&[batch(keys.iter().copied(), "")]))
            .await;
        assert_eq!(pool.reserved(), 0, "under {limit} bytes: left reserved");
        let first_refused = pool
            .refusals
            .lock()
            .unwrap()
            .iter()
            .any(|(consumer, bytes)| {
                consumer == "keyed mutation file positions" && *bytes == FIRST_COPY
            });
        match &outcome {
            Ok(_) => assert_eq!(state_of(&lake, "t").await, expected, "under {limit} bytes"),
            Err(error) => {
                assert!(refused_by_pool(error), "under {limit} bytes: {error}");
                assert_eq!(state_of(&lake, "t").await, before, "under {limit} bytes");
                assert_eq!(walk_files(&lake.data), files_before, "under {limit} bytes");
            },
        }
        let done = outcome.is_ok() && !first_refused;
        swept.push(Swept {
            limit,
            outcome: outcome.map_err(|error| error.to_string()),
            first_refused,
            shrunk_while_refused: pool.shrunk_while_refused.load(Ordering::SeqCst),
        });
        if done {
            break;
        }
        limit += 16 << 10;
    }
    swept
}

/// Recording two files at once under a pool with room for the second
/// file's copy of its positions but not, beside it, the first's: the first
/// file, the one recorded first, is refused while the second is in flight,
/// waits with its positions still charged (its reservation gives nothing
/// back until it next grows) until the second is recorded, then is recorded
/// itself, and the delete commits what the held delete commits. Guards
/// against a refused file failing the mutation while another is in flight
/// (the first file taken for alone), and against a waiting file's positions
/// going uncharged.
#[tokio::test(flavor = "multi_thread")]
async fn a_file_refused_while_another_records_waits_and_is_retried() {
    let swept = sweep_recording(2, 512 << 10).await;
    for swept in swept.iter().filter(|swept| swept.outcome.is_ok()) {
        assert_eq!(
            swept.shrunk_while_refused, 0,
            "under {} bytes a waiting file's positions went uncharged: {swept:#?}",
            swept.limit
        );
    }
    assert!(
        swept
            .iter()
            .any(|swept| swept.outcome.is_ok() && swept.first_refused),
        "no size let the refused first file be recorded on retry: {swept:#?}"
    );
}

/// Recording one file at a time, a file whose copy the pool refuses has no
/// other file in flight to wait for, and fails the delete with the pool's
/// refusal, committing nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_file_refused_alone_fails_the_mutation() {
    let swept = sweep_recording(1, 384 << 10).await;
    assert!(
        swept.iter().any(|swept| {
            swept.first_refused
                && swept.outcome.as_ref().is_err_and(|error| {
                    error.contains("could not hold a data file's deletions as it records them")
                })
        }),
        "no size refused a lone file's recording: {swept:#?}"
    );
    assert!(
        !swept
            .iter()
            .any(|swept| swept.outcome.is_ok() && swept.first_refused),
        "a lone file's refused recording was retried: {swept:#?}"
    );
}

/// A keyed delete and update on a key of 1 KB strings, files read 8,192 rows
/// a batch (about 8 MB of keys a batch), under buffers of a few kilobytes:
/// the session's pool sees the scan batches the match reads, far past the
/// configured buffers, and is empty once the mutation returns. With a pool
/// too small for one batch, the mutation is refused with the pool's
/// resources-exhausted error naming the match, committing nothing. Guards
/// against the table-side reads of a keyed match going uncharged.
#[tokio::test(flavor = "multi_thread")]
async fn the_reads_a_keyed_match_makes_are_charged() {
    let rows = |ids: std::ops::Range<i64>, prefix: &str| {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Utf8, true),
                Field::new("v", DataType::Utf8, true),
            ])),
            vec![
                Arc::new(StringArray::from_iter_values(
                    ids.clone().map(|id| format!("{id:0>1024}")),
                )) as ArrayRef,
                Arc::new(StringArray::from_iter_values(
                    ids.map(|id| format!("{prefix}{id}")),
                )),
            ],
        )
        .unwrap()
    };
    let seed = || async {
        let lake = sqlite()(Some(3)).await;
        create_with(&lake, "t", &[("id", DataType::Utf8), ("v", DataType::Utf8)]).unwrap();
        lake.append_parquet("t", &rows(0..20_000, "a")).await;
        lake
    };
    let options = KeyedMutationOptions::default()
        .with_sort_memory_bytes(64 << 10)
        .with_key_chunk_bytes(64 << 10)
        .with_position_buffer_bytes(4 << 10);
    let configured =
        options.sort_memory_bytes + options.key_chunk_bytes + options.position_buffer_bytes;
    for kind in ["delete", "update"] {
        let lake = seed().await;
        let pool = TrackingPool::new(1 << 30);
        let ctx = pool.session();
        let table = table_in(&lake, &ctx, "t").await;
        let staged = plan(&[rows(10..20, "u")]);
        let result = run_planned(&table, &ctx.state(), kind, staged, options.clone())
            .await
            .unwrap();
        assert_eq!(result.rows_deleted + result.rows_updated, 10, "{kind}");
        assert!(
            pool.peak() >= 4 << 20 && pool.peak() > configured,
            "{kind}: the pool saw at most {} bytes",
            pool.peak()
        );
        assert_eq!(pool.reserved(), 0, "{kind}");

        let lake = seed().await;
        let before = state_of(&lake, "t").await;
        let pool = TrackingPool::new(2 << 20);
        let ctx = pool.session();
        let table = table_in(&lake, &ctx, "t").await;
        let staged = plan(&[rows(10..20, "u")]);
        let error = run_planned(&table, &ctx.state(), kind, staged, options.clone())
            .await
            .unwrap_err();
        assert!(
            refused_by_pool(&error)
                && error
                    .to_string()
                    .contains("a data file's rows as it matches them"),
            "{kind}: {error}"
        );
        assert_eq!(state_of(&lake, "t").await, before, "{kind}");
        assert_eq!(pool.reserved(), 0, "{kind}");
    }
}
