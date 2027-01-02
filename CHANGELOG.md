# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `PostgresMetadataWriter::with_reserved_retry_snapshots` (opt-in, not DuckLake behaviour): a retried
  delete-file rewrite holds the catalog lock, so it cannot lose its snapshot id to other commits. (#471)
- `SortOptions` (`MergeOptions::sort`, `RewriteOptions::sort`): a pool and a batch size for the
  sort a merge or delete rewrite of a sorted table runs. The sources and their read-ahead still read
  in the session's pool; only the sort reserves from `pool`, and spills once `pool` refuses it more.
  Unset, the sort runs in the session's pool as before. The files written are the same either way.
- Column statistics record `UUID` bounds as canonical DuckDB UUID strings. (#435)
- `DuckLakeWriteOptions::encode_memory` (and `DuckLakeTableWriter::with_encode_memory`): a write's
  own DataFusion `MemoryPool` that counts what encoding its row groups holds on an encode pool,
  shared or the write's own, and that must have room for a row group before the pool takes it.
  The files written are the same with or without it.
- `KeyedMutation::delete_by_keys_from`, `update_by_keys_from` and `upsert_by_keys_from` take the
  staged rows as an execution plan and read them as they are needed, rather than as batches the
  caller holds: the staged keys are sorted by a sort that spills to the session's disk manager
  and matched a chunk at a time, the matched positions are logged and recorded one data file at a
  time, and an upsert of more rows than the inlining limit streams them to Parquet, through a
  spilling sort where the insert sorts them. `KeyedMutationOptions` (`KeyedMutation::with_options`)
  sets the memory such a mutation sorts in (128 MiB by default), the size of the chunks of keys it
  matches at a time (128 MiB) and the buffer of matched positions it keeps before spilling
  (32 MiB); `KeyedMutation::memory_bound` gives their sum. The options do not apply to the methods
  that take batches.
- `DuckLakeTable::restore_rows_to_with` and `RestoreOptions`: `position_buffer_bytes`, the
  positions a restore's logs hold before they spill (32 MiB by default), and
  `batch_target_bytes`, a restore that
  reads each data file it restores rows from in batches of about that many bytes, sized from that
  file's footer (at least one row, at most the session's batch size), so a very wide file no longer
  sets the batch size of every file. The rows restored are unchanged; files rolled at a target
  size roll at batch boundaries, as under any batch size.
- `KeyedMutation::delete_rowids_from`: `DuckLakeTable::delete_rowids` of rowids read from an
  execution plan of one `Int64` column, in bounded memory. The ids are sorted by the same spilling
  sort, located a chunk at a time (each chunk reading only the files whose rowid range may hold its
  ids), and the positions found logged and recorded as the keyed `_from` methods record theirs; the
  outcome and the catalog rows are those of `delete_rowids` over the same ids. A NULL id, or a plan
  that is not one `Int64` column, is refused with `InvalidConfig` before anything is written.
- `KeyedMutation::delete_keys_and_append`: delete the rows with the given keys and append rows, in
  one snapshot, as `DELETE` then `INSERT` in one transaction does.

### Deprecated

- `DeleteFileInfo::with_deleted_positions`: nothing reads the positions, and
  `DuckLakeTableWriter::write_delete_file` no longer records them.

### Changed

- **BREAKING** (API): a NULL written into a `NOT NULL` column and an append adding a `NOT NULL`
  column raise `DuckLakeError::NotNullViolation` / `NonNullableColumnAdded`, not `InvalidConfig`.
- A compaction commit checks all its source files in two queries, not two per file, and on the
  PostgreSQL multicatalog layout schedules the files a merge removes in one insert. It holds the
  catalog's lock while it does both.
- `ducklake_delete_file` is indexed by `data_file_id` (`idx_ducklake_delete_file_data_file`), except on
  DuckDB. Layout version 4 (minimum still 3): run `migrate` on every backend. On PostgreSQL it
  blocks writes to that table while it indexes; create the index first with
  `CREATE INDEX CONCURRENTLY` to avoid that.
- `rewrite_data_files` packs the live rows of the files it rewrites into files up to a target size,
  as official does, rather than writing one file per rewritten file. Only files of one schema version
  and one partition are packed together. **Breaking:** `RewriteOptions` has a new field,
  `target_file_size` (`None`: the table's `target_file_size` option, or 512 MiB; `Some(0)`: one file
  per rewritten file, as before). (#377)
- A delete rewrite reads each source file's deletes when it reads the file, and counts them in the
  session's memory pool, rather than reading them when it plans.
- **BREAKING** (API): `MergeOptions` and `RewriteOptions` have a new public field, `sort`. A struct
  literal that names every field needs `sort: None` or `..Default::default()`.
- **BREAKING** (behaviour): a merge or delete rewrite of a sorted table writes its rows unsorted only
  when a sort key fails to evaluate. Any other failure of its sort (the memory pool refusing it, the
  spill disk failing, a source that cannot be read) fails the operation, where it used to write the
  rows unsorted. A sort key of a type DataFusion's sort cannot order leaves the rows unsorted, as a
  key DataFusion cannot plan does.
- **BREAKING** (behaviour): keyed mutations take what they hold outside their batches from the
  session's memory pool (the runtime's `memory_pool`) as it grows, and give it back as they let
  go: every byte their sort reserves (its threshold, `KeyedMutationOptions::sort_memory_bytes`,
  raised for a wide staged row, is a spill threshold, not memory set aside), the chunk of keys
  being matched, the buffer and the runs of matched positions, what recording a data file's
  deletions holds and what the deletions keep until the commit, and the matched inlined rows. A
  reservation the pool refuses fails the mutation with DataFusion's `ResourcesExhausted`, its
  chain kept, before anything is committed. `KeyedMutation::delete_by_keys`, `update_by_keys` and
  `upsert_by_keys`, which take batches, are charged the same way for the positions they hold and
  record; `DuckLakeTable::delete_rowids`, `delete_positions` and `update_rowids` use none of these
  structures and are not charged. The position buffer spills when the pool refuses it room, at
  most 32 runs of positions are read back at once (more are merged first, fewer at a time when the
  pool refuses room for 32 read buffers, down to two), a data file whose recording the pool
  refuses while other files are being recorded keeps its positions charged and waits until one of
  them is recorded, then is tried again (refused with none in flight, it fails the mutation), and
  a staged batch is cut into the sort's pieces as the sort reads them rather than all at once. `KeyedMutation::memory_bound`
  is the sum of the configured sizes and no longer presented as a bound.

- **BREAKING** (behaviour): `update_by_keys` writes each new row version as it is matched rather
  than collecting them all first, so the versions are in the order the batches of the files read
  at once arrive, not file by file. They keep their rowids, and official's `UPDATE` orders the
  rows it writes by no rule either. It also reads only the key columns of the files it updates.
- **BREAKING** (behaviour): compaction reads the sources of a merge that is not rowid-adjacent one
  after another with `MergeOptions::read_ahead_partitions` read ahead, as a rowid-adjacent merge
  already did, rather than opening every source at once, so such a merge's rows reach its file in
  source order. A merge of hundreds of small files no longer decodes them all at the same time:
  merging 1,000 small files on local disk took about 50 MiB of memory instead of about 360 MiB. On
  a store whose reads are slow it takes longer, since each source's first read waits for the
  window: with 30 ms added to each read, about 17% longer at the default of 2, 5-7% longer at 8,
  and about 50% longer at `0`, which now also reads a merge of files that are not rowid-adjacent
  one source at a time; on local storage no measurable difference. A delete rewrite reads its
  file's ranges the same way, always 2 ahead; it writes the same rows in the same order as before.
- **BREAKING** (behaviour): the `DeleteFileInfo` that `DuckLakeTableWriter::write_delete_file`
  returns carries no copy of its positions. A delete file is written with its `file_path` column
  built 64Ki rows at a time, so a statement deleting many rows of a data file holds 8 bytes a row
  for it rather than its path for every row. The files are byte for byte the same.
- `delete_positions` and `delete_rowids` do not read a file's live delete file a second time when
  the file's new deletions are inlined.
- A keyed mutation of more than 20 keys on a single key column prunes files and row groups by up
  to 64 ranges around the keys' clusters, as well as by their overall bounds, so keys in a few
  far-apart clusters read only the files and row groups holding them.
- `delete_by_keys`, `upsert_by_keys` and `DELETE` match a data file's rows batch by batch, keeping
  only the matching positions, rather than collecting the file's key columns first; and
  `delete_by_keys` and `upsert_by_keys` read each matched file's existing deletions when they
  record that file's new ones, rather than holding every matched file's deletions from the match
  to the commit. What is matched and written is unchanged.
- `ducklake_table_deletions` reads only the row groups (and, with a page index, the pages) holding
  a data file's deleted rows when at most 1 row in 8 is deleted.

### Fixed

- Only top-level columns are `NOT NULL`, as in official: nested fields are recorded as official
  records them and read as nullable, so a NULL inside a list, struct or map no longer breaks reads.
- A table's Arrow schema exposes every nested field as nullable (map keys stay non-null). Rolling
  back to a build without this fix cannot read a table that has since taken NULLs inside such fields.
- A retried `DELETE`/`UPDATE` that rewrites delete files backs off before re-dating and rewrites
  them concurrently, as official does, so concurrent commits exhaust its retries far less. (#471)
- PostgreSQL snapshots are stamped when they commit (`clock_timestamp()`), as official stamps them, so
  a commit queued behind another no longer gets an earlier time than a lower snapshot id.
- A row group's bloom filters are sized for its distinct values, as DuckDB sizes them, not for a
  full row group's: writing a few rows no longer holds about 256 KiB per low-cardinality column.
- A keyed mutation also charges to the session's memory pool what it holds while it matches the
  table: each scan batch it reads, while it is matched; each batch's matching positions (and an
  update's new versions) until they are logged (and written); an update's existing deletions and
  later rows of each file it reads; and a delete by rowid's reads. A file's matching positions now
  go to the position log a batch at a time rather than gathered whole first. A reservation the
  pool refuses fails the mutation with `ResourcesExhausted` before anything is committed.
- A catalog call of a SQLite, PostgreSQL or MySQL provider or writer no longer hangs when it is
  made from a task that has spent its Tokio cooperative budget, or when its future yields
  (`tokio::task::yield_now`, as a connection pool does when it retries an acquire). Such a call
  polled the catalog's future on the calling thread, where any Tokio resource the future polled
  (the pool's semaphore, a consistent read's lock, a timer) charged that task's budget: with the
  budget spent, or on a yield, the wake was deferred to the caller's scheduler, which the call was
  blocking, so under a `current_thread` runtime the call never returned. The future is now polled
  outside the budget, as `block_in_place` does, and a call from a `current_thread` runtime polls
  it on a thread of its own, which has no scheduler to defer a wake to. The crate now needs Tokio
  1.44 or later.
- The read-ahead of a merge (`MergeOptions::read_ahead_partitions`) and of a delete rewrite is
  bounded by a `FairSpillPool`: every batch read ahead is charged to one reservation, so the pool
  judges the read-ahead by all it holds rather than by one batch, and refuses it, falling back to
  sequential reads, when it would pass the consumer's share. (#462)
- `DuckLakeTable::restore_rows_to` no longer holds the positions of every data file it changes,
  and their delete files' deletions, until it commits: it compares the files `target_partitions`
  at a time and logs the positions each removes and restores, spilling them to the session's disk
  manager, then reads them back a file at a time as it writes the restored rows and records the
  deletions. What it holds is taken from the session's memory pool, and a reservation the pool
  refuses fails the restore with DataFusion's `ResourcesExhausted` before anything is committed.
  The rows, files and catalog rows it writes are unchanged. A restore whose positions pass a log's
  buffer (`RestoreOptions::position_buffer_bytes`, 32 MiB by default, about two million
  positions) now needs the session's disk manager to spill them; a session with the disk manager
  disabled fails such a restore, which it used to run.
- A write with its own encode budget (`DuckLakeWriteOptions::encode_memory`) split into lanes, or
  writing several partitions at once, gives each lane an equal share of the budget (`1 / n` of
  its limit) and each open partition an equal share of the budget (or its lane's share) over the
  partitions open at the time, so one lane or partition no longer spends another's room and
  then, with none of its own row groups out, goes past the budget. A queue past its share appends
  its own row groups first. The files written are unchanged.
- A write with its own encode budget (`DuckLakeWriteOptions::encode_memory`) no longer grows the
  row group it assembles past the budget while row groups it could append are out: an encoded row
  group waiting to be appended, or one still encoding, is appended first, waiting for its
  encoding if need be. Only a queue with none of its row groups out lets a row group grow past
  the budget. Row groups, encodings and files are unchanged, and nothing changes without a
  budget.

### Fixed

- Concurrent MySQL inlined writes no longer reuse row IDs or miss intervening catalog changes.
- Fill nested struct defaults in mutations, compaction and full-row reads by rowid. (#460)

## [0.10.0] - 2026-12-03

### Added

- `MetadataProvider::newest_snapshot_id`: the newest snapshot of the store; wrappers should
  forward it.
- `migrate_to_ducklake_format` on each single-catalog writer converts a catalog to DuckLake 1.1
  as official's migration does; opt-in, and the only way to convert an earlier release's catalog.
- `new_with_init_format` on each single-catalog writer creates a catalog in DuckLake `1.0` or
  `1.1` (`DuckLakeFormat`); `new_with_init` creates `1.1`.
- `migrate` and `migrate_to_ducklake_format` report what they changed through `tracing`.
- Reads what official stores in a DuckLake 1.1 catalog: a schema nested in another (`b` in `a` is
  the schema `a.b`), `NULL`-typed columns, and files merged across schema versions.
- Scans use leaf column statistics to prune files for predicates on struct fields. (#434)
- `ColumnWriteOptions::bloom_filter` / `with_bloom_filter`: give a column a bloom filter, or none,
  whatever its dictionary, so a column of mostly distinct values can prune point lookups.
- `MetadataProvider::get_data_file_column_statistics` and `DataFileChange::data_file_id`: the
  catalog column statistics of given data files at any snapshot; the default returns none.
- `MetadataProvider::read_inlined_rows_page` and `InlinedRowsAfter`: read a change feed's
  inlined row versions a page at a time; the default returns them all as the first page.
- `MetadataProvider::pin_consistent_read`: a read on a connection of its own that sees an open
  consistent read's catalog state and outlives it (#394); the default pins nothing.
- `InsertedRowsExec::file_scans` / `estimated_scan_bytes` and the same on `DeletedRowsExec`: the
  Parquet scans these change-feed nodes run without exposing them as children, and their bytes.
- `DuckLakeWriteOptions::encode_parallelism` and `DuckLakeTableWriter::with_encode_parallelism`
  encode a write's row groups on several threads, keeping write order; the default, 1, is unchanged.
- `EncodePool`, `DuckLakeWriteOptions::encode_pool` and `DuckLakeTableWriter::with_encode_pool`:
  one pool of encoding threads and one memory budget that a caller shares across its writes.
- `WrittenLeafStats::merge_ordered` folds in the stats of rows written after the ones covered.
- `TableWriteSession::lanes`, `join_lanes` and `WriteLane` split a write into lanes that write
  files on separate threads and commit in one snapshot, honouring official's `per_thread_output`.
- `MetadataProvider::get_inlined_file_deletes_of_files_between`: the inlined deletions of the
  given data files between two snapshots.
- `DuckLakeTable::update_rowids`: give the live rows with given `rowid`s new values, keeping
  each `rowid`, in one snapshot, as official's `UPDATE` does.
- `read_columns_by_rowid_with` and `RowIdReadOptions`: a rowid read that charges the batches it
  holds and its result to a DataFusion `MemoryReservation`; `RowsByRowId::rows_decoded`.
- `DuckLakeWriteOptions::data_page_row_count_limit`, `data_page_size_limit`, `write_batch_size`
  and per-column `column_options` (`ColumnWriteOptions`): Parquet writer settings for a write.
- `DuckLakeTable::read_columns_by_rowid` and `RowsByRowId` read projected columns of the live rows
  with given `rowid`s, touching only the pages that hold them. A library extension.
- `DuckLakeTable::partition_live_row_counts` and `MetadataProvider::get_partition_count_facts`:
  live row counts per identity partition value from catalog metadata (SQLite, PostgreSQL).
- `migrate` on every writer, `migrate_multicatalog_schema`, `DuckLakeError::MigrationRequired`:
  opt-in migration of catalogs this crate created, by its own layout version (#372, #374).
- A minimum version beside the layout version, checked by writers, read providers and
  `MulticatalogManager`: a migration older releases can ignore no longer stops them (#405).
- `CatalogReadMemo` keeps a table's scan-time catalog reads across queries, bound once per query.
  It is opt-in and not DuckLake behavior, as `COMPATIBILITY.md` explains (#338).
- `DuckLakeReadOptions` lets a table keep the delete-file positions its scans read (#338).
- `with_data_inlining_row_limit` on every metadata writer: one inlining limit for every write
  path, as official's `DATA_INLINING_ROW_LIMIT` option; stored settings outrank it.
- `MetadataWriter::table_setting` and `DuckLakeTableWriter::table_sort_on_insert` read a
  table's stored option, table over schema over catalog-wide.
- `MetadataWriter::data_inlining_row_limit`, `table_data_inlining_row_limit` and
  `set_schema_setting`, and `set_global_setting` on MySQL.
- `DuckLakeTableWriter::table_data_inlining_row_limit` and `TableWriteSession::is_inlining`.
- `DuckLakeTable::keyed_mutation` deletes, updates or upserts rows by key from staged Arrow
  batches of the table's types (or lossless widenings), Parquet and inlined rows alike.
- `DuckLakeTable::delete_positions` and `delete_rowids` record small deletions inlined, as a
  SQL `DELETE` does.
- `DuckLakeTable::restore_rows_to` (feature `restore`) restores a table's rows to an earlier
  snapshot, keeping row ids, across added or widened columns; no official equivalent.
- `DuckLakeTable::locate_rowids`, `read_rows_by_rowid` and `file_row_id_layout` find rows by
  `rowid`, inlined or in files embedding row ids; `DuckLakeTableFile::may_embed_row_ids`.
- `change_detection` reports what snapshots did to a table: the change ledger, and the change
  feed where the ledger records only a flush or a compaction.
- `MetadataProvider::list_table_snapshot_changes`, `snapshot_ids_between`,
  `snapshot_ids_are_consecutive`, `table_first_snapshot` and `oldest_inlined_row_snapshot`.
- `MulticatalogManager::fork_table` forks a table into another catalog by reference, with its
  inlined rows, inlined deletions, column metadata and tags; it returns a `TableFork`.
- `InlinedFlushPolicy`, opt-in and not in official DuckLake: `merge_adjacent_files` and
  `rewrite_data_files` flush a due table's inlined data first (`inlined_flush_snapshot`).
- `MetadataProvider::scan_inlined_data_noting_absence` returns an `InlinedScanRead`: the rows, the
  latest snapshot through which a table has none, and the catalog's next data file id.
- `MulticatalogProvider::begin_read_session` and `with_read_session` run a query's catalog
  reads on one pooled connection (#338).
- `MetadataProvider::begin_consistent_read` and `ConsistentRead`: reads that see one catalog
  state; every built-in provider holds one in a read-only transaction (#383).
- `DuckLakeTable::with_metadata_provider` binds a cached table to a read session per query.
- `TableWriteSession::write_batch_async` writes a batch, then waits until every finished file
  is uploading, so a session holds at most `upload_concurrency` finished files on disk.
- `TableWriteSession::abort` abandons a session without committing and removes every file it
  uploaded, waiting for the uploads in flight first.
- `PostgresCommitGuard` (`write-postgres`): `with_commit_guard` on both PostgreSQL writers runs
  a caller's check right before each metadata `COMMIT`; a refusal rolls it back.
- `PostgresMetadataWriter::drop_table` drops a table through the writer's commit guard and lock
  timeout; a missing catalog is `CatalogNotFound`.
- Change feeds and `rowid` scans read inlined rows and inlined deletions of Parquet rows,
  matching official DuckLake; inlined rows resolve columns by id across schema versions (#270).
- SQL `UPDATE` updates inlined rows, and `UPDATE` and `DELETE` inline small deletions and new
  row versions under the scoped `data_inlining_row_limit`, as official DuckLake does (#270).
- `CALL ducklake_flush_inlined_data`, `DuckLakeCatalog::flush_inlined_data` and
  `DuckLakeTableWriter::flush_table_inlined_data` flush inlined data on every writable backend.
- `stats_encode::StatKind`, `ColumnStats` and the `merge_*_column_stats` functions merge
  table-wide statistics as official DuckLake does.
- `migrate_to_official_layout` on the DuckDB, SQLite, MySQL and single-catalog PostgreSQL
  writers brings a catalog to official's table layout, so official DuckDB can write it.
- `MetadataWriter::get_table_directory` resolves a live table's directory from its stored paths.
- `MetadataProvider::get_inlined_data_for_flush`, `get_inlined_file_deletes_for_flush`,
  `get_inlined_file_deletes_between`, `read_inlined_rows` and `get_delete_file_begin_snapshot`.
- `table_writer::DEFAULT_DATA_INLINING_ROW_LIMIT`.
- `MetadataWriter::commit_inlined_flush`, `maintenance` and
  `drop_empty_superseded_inlined_tables`, and the `inlined_flush` module's flush types.
- `stats_collect::WrittenLeafStats` and `collect_written_column_stats` keep DuckDB's string
  bounds.
- `stats_collect::compute_column_stats_with_leaf_ids` records nested leaf statistics under
  caller-supplied column ids.
- `register_ducklake_maintenance_functions` registers the `ducklake_flush_inlined_data`
  table function, which `register_ducklake_functions` leaves out.
- `DuckLakeCatalog::checkpoint` runs official's `CHECKPOINT`, and `MetadataWriter::maintenance`
  exposes expire and cleanup, on every writable backend but single-catalog PostgreSQL.
- `cleanup_old_files_mysql` and `delete_orphaned_files_mysql` clean up MySQL catalogs.
- `CREATE TABLE [IF NOT EXISTS] t [(columns)] AS SELECT` through `execute_ducklake_sql`: rows and
  table metadata commit in one snapshot, with columns named and nullable as in DuckDB (#308).
- `MERGE INTO` through `execute_ducklake_sql`, as official DuckLake runs it: matched,
  not-matched, and by-source clauses commit in one snapshot on any table layout.

### Changed

- **BREAKING**: DataFusion 56, arrow/parquet 60 and object_store 0.14; consumers must move to
  the same major versions. The minimum supported Rust version is now 1.95, DataFusion 56's.
- Data files record IEEE 754 total order and NaN counts for FLOAT/DOUBLE columns (parquet 60), so
  DuckDB 2.0.1 finds NaN rows an `isnan()` or `= 'NaN'` filter used to skip.
- Rowid lookups, keyed mutations and updates load the page index only when
  `datafusion.execution.parquet.enable_page_index` is on, as DataFusion 56 does.
- **BREAKING**: `ColumnRenameExec::remap_filter_to_input` returns the child's column index, or
  `None` when the child lacks it. Plan nodes implement `limit_behavior`; wrappers should forward it.
- **BREAKING**: DuckDB `1.5.5` → `2.0.1` (`duckdb` crate `1.20001.0`), following the DuckLake
  extension it ships. An older DuckDB cannot open a catalog file DuckDB 2.0.1 created.
- **BREAKING**: single-catalog layout version 3 (minimum 3) matches official's column types and
  snapshot records. Stop every older release, then run `migrate` once; 0.9 must not open it again.
- **BREAKING**: the PostgreSQL multicatalog layout has the DuckLake 1.1 shape (layout version 3).
  Stop every reader and writer, then run `migrate_multicatalog_schema` once; there is no rollback.
- **BREAKING**: a multicatalog read provider refuses a store that needs migrating with
  `MigrationRequired`.
- **BREAKING**: a new single-catalog catalog is DuckLake 1.1, which DuckDB 1.5 cannot attach;
  `new_with_init_format` creates a 1.0 one. Existing catalogs stay 1.0 and writable.
- **BREAKING** (behaviour): a `1.0` catalog refuses a new `TIMESTAMPTZ_NS` column, as official
  does. Convert the catalog with `migrate_to_ducklake_format` to create one.
- **BREAKING** (behaviour): writers commit nothing to a catalog that holds a nested schema.
- **BREAKING** (behaviour): time travel to a timestamp later than the current time is refused
  (`with_snapshot_at`, the change feeds), as official refuses it.
- **BREAKING** (behaviour): the change feeds refuse an integer bound that names no snapshot,
  with official's `No snapshot found at version N`.
- **BREAKING** (behaviour): a DuckLake 1.1 catalog refuses a new top-level column whose name
  starts with `_ducklake_`, as official does.
- **BREAKING** (behaviour): `DELETE` and `UPDATE` conflict per data file, as official's do: with
  any concurrent deletion from, or compaction of, a file they delete from.
- **BREAKING** (behaviour): a delete of every row of a file that has no deletions ends the file.
- **BREAKING** (behaviour): `set_option` reads option values as DuckDB 2.0.1 does, and
  `rewrite_delete_threshold` refuses `NaN`.
- **BREAKING** (behaviour): a partitioned insert writes its files, and draws their row ids, in
  the order of their partition values, a NULL last, as official does; it was first-seen order.
- **BREAKING** (behaviour): interval option values (`expire_older_than`, `delete_older_than`)
  parse as DuckDB 2.0.1 parses them; fractions, mixed signs and overflow differ from before.
- Expiring snapshots deletes the inlined rows no surviving snapshot can read and keeps the
  expired snapshots' `ducklake_snapshot_changes` rows, as official does.
- `list_snapshots`, `list_snapshot_changes` and `ExpiredSnapshot::snapshot_time` give UTC
  `YYYY-MM-DD HH:MM:SS.ffffff` on every backend.
- Inlined struct text that names a field twice fails to read, as DuckDB 2.0.1's cast fails.
- **BREAKING**: `stats_encode` types gain fields (`has_extra_stats`, `bounds_unknown`,
  `contains_nan`); `ColumnStats::from_global` and `merge_*_column_stats` gain arguments.
- `ducklake_table_insertions` and the rows `ducklake_table_changes` reports skip the data files
  and row groups a filter rules out, with unchanged answers; official prunes no feed's files.
- The change feeds read a window's inlined rows in pages of the session's `batch_size`; a plan
  streaming them holds a catalog connection until it finishes, and executes only once (#394).
- The change feeds stream their rows and charge their memory to the memory pool.
  **BREAKING**: `InsertedRowsExec` replaces `TableChangesExec`.
- **BREAKING** (behaviour): the change feeds follow official's main branch for rewrites, files
  retired whole and files dropped with a delete file (duckdb/ducklake#1571).
- **BREAKING**: `DeleteFileChange` gains `data_file_id`; third-party providers must fill it.
- A merge of rowid-adjacent files reads ahead `MergeOptions::read_ahead_partitions` source
  partitions (default 2) while it writes. **BREAKING** for `MergeOptions` literals.
- A PostgreSQL commit reads a table's file statistics in one pass. Its cost no longer grows with
  the square of the table's file count (#297).
- Building a table no longer sums every file's column sizes; table-level column `byte_size` in
  `statistics()` is now absent on built-in providers (#404).
- `read_columns_by_rowid` and `locate_rowids` skip row groups and pages of a merged or rewritten
  file by its `rowid` statistics instead of decoding its whole `rowid` column on every call.
- `read_columns_by_rowid` reads a merged or rewritten file's rows alongside locating them, where
  its page index places each id, instead of one read after the other.
- A rowid lookup reads only the delete-file pages that may hold its rows' positions, or takes them
  from the table's delete memo; delete files are written without a dictionary on `pos`, as official.
- `read_rows_by_rowid` reads only the pages holding the requested rows instead of decoding
  each file that holds one; results are unchanged.
- **BREAKING**: opening or initializing a writer never migrates; one an earlier release created
  is refused until its `migrate` (or `migrate_multicatalog_schema`) runs once (#372, #374).
- **BREAKING**: writers refuse a catalog official DuckDB created; they write only their own.
- Opening a writer on a current catalog reads its layout version and runs no DDL, so it no
  longer waits behind writers (#370).
- In SQLite rollback-journal mode, a commit can fail with "database is locked" once its busy
  timeout runs out while a scan, mutation or change feed reads the catalog; WAL avoids it (#383).
- A scan, mutation, fork or change feed reads a PostgreSQL or MySQL catalog in a read-only
  transaction, so a pooler in statement mode, such as PgBouncer's, is unsupported (#383).
- **BREAKING**: write a catalog these writers create, or `migrate_to_official_layout` migrates,
  only with 0.10 or later; upgrade every writer of a catalog, then migrate it.
- **BREAKING**: `PostgresSingleCatalogMetadataWriter::from_pool` is async and returns `Result`,
  bringing an earlier catalog up to date as `new` does; add `.await?` at the call.
- Schema, table, partition and sort ids come from one `next_catalog_id` counter starting at
  `0`, as official's do; a column added to a table takes an id past the table's.
- **BREAKING**: `DuckLakeTableWriter` and its sessions inline as official does, under the
  stored limit, else the writer's, else `10`. To keep writing Parquet, set
  `with_data_inlining_row_limit(0)` and store no positive limit; no catalog migration needed.
- **BREAKING** (behaviour): deletes and upserts built from `files_matching`,
  `resolve_positions`, `write_delete_file` or `set_delete_file` miss rows writers now inline.
  Use `DuckLakeTable::keyed_mutation`, `delete_positions` or `delete_rowids`, or a limit of `0`.
- **BREAKING** (behaviour): on multi-catalog PostgreSQL, a `DuckLakeTableWriter` write creating
  a table or changing its columns creates its inlined data table. Grant the role `CREATE`.
- **BREAKING**: `CompactionResult` gains `inlined_flush_snapshot`; add it to struct literals.
- **BREAKING** (behaviour): an insert whose sort key names a column the table lacks fails with
  official's binder error, empty or inlined; so does `set_sort_spec`. Fix the sort order first.
- **BREAKING** (behaviour): a write dropping a column a sort key references is refused, as
  official refuses `DROP COLUMN`. Reset or change the sort order first.
- **BREAKING** (behaviour): every write path reads the stored `sort_on_insert`, which outranks
  the writer's own option. Store `false` to stop sorting.
- **BREAKING**: `SortField::column` takes a bare column name and quotes it as DuckDB writes a
  key (`"My Col"`). Pass names unquoted; a quoted one is quoted again.
- **BREAKING**: the `set_*_setting` methods cast, store and refuse options as official's
  `ducklake_set_option` does. Give sizes a unit (`512MB`) and `hive_file_pattern` an integer.
- **BREAKING** (behaviour): a stored `sort_on_insert` or `hive_file_pattern` is on only for
  exactly `true`. Run `migrate` once to rewrite older `TRUE`-like values.
- **BREAKING**: `PromotedFile` gains `partial_max` and is `#[non_exhaustive]`; build it with
  `PromotedFile::new`.
- A `DuckLakeTable` whose PostgreSQL catalog holds no inlined rows for it reads its inlined
  data once per snapshot, not on every scan.
- **BREAKING**: `DuckLakeError` gains `CommitRefused` (`write-postgres`), a commit guard's
  refusal; nothing was committed. Add an arm to exhaustive matches.
- **BREAKING** for `MetadataProvider` implementors and wrappers: implement or forward the new
  methods (see Added); their defaults fail with `Unsupported` on inlined data.
- **BREAKING** for `MetadataWriter` implementors and wrappers: implement or forward the new
  methods (see Added) and `reserves_ducklake_prefix`, `catalog_encrypted`, `head_snapshot`,
  `next_snapshot_id`, `reserved_inlining_column`, `supports_inlined_row_mutations` and
  `table_types_support_inlining`.
- **BREAKING** for rollback to 0.9: 0.9 cannot read SQLite inlined floats stored as text or some
  flushed files after a deletion, nor `UPDATE` inlined rows. Flush inlined data first.
- **BREAKING**: `DeleteFileInfo` gains a private field; build it with `DeleteFileInfo::new`.
- **BREAKING**: `DuckLakeError` gains `CommitOutcomeUnknown` (`metadata-postgres`,
  `metadata-mysql`): a failed `COMMIT` that may have applied. Add an arm to exhaustive matches.
- A rolling or partitioned session uploads each data file once it is finished, not all at
  `finish`; `with_upload_concurrency` caps how many uploads run at once.
- `TableWriteSession::write_batch` can return an upload failure, and once it has, every later
  call fails too; drop or `abort` the session.
- Dropping a session after its uploads started removes them in the background, on the tokio
  runtime the uploads started on.
- A streaming session's files sit in the data path for the whole write, so an orphan sweep's
  `older_than` must precede the start of the longest write still running.
- The `ducklake.upload_staged_files` span times only the uploads still running at `finish`.
- **BREAKING** for `MetadataWriter` implementors: a failed commit's uploaded files are removed
  unless it returns `CommitOutcomeUnknown`. Return any other error only if nothing committed.
- `merge_adjacent_files` writes no rowid column when the merged files' rowid ranges are
  adjacent, keeping the first file's `row_id_start`, as official DuckLake does.
- **BREAKING** (behaviour): an adjacent merge of a sorted table writes its rows in sorted
  order, so their rowids follow it, as official does (duckdb/ducklake#1602).
- `merge_adjacent_files` takes merge candidates in official DuckLake's order: `begin_snapshot`,
  then `row_id_start`, then `data_file_id`.
- **BREAKING** for `MetadataWriter` implementors: `commit_compaction` must store a
  `RowIdStart::Preserved` output's `row_id_start`, and NULL otherwise.
- Large row-ID scans use less CPU when no scanned file has file-based or inlined
  deletes (#368).
- **BREAKING**: SQL and direct `MetadataWriter` writes default `data_inlining_row_limit` to
  `10`, as official (#270). Set the option to `0` to opt out.
- **BREAKING**: under a positive `data_inlining_row_limit`, the default, a write refuses a column
  named like an inlined system column, such as `row_id` (#270). Use a limit of `0`.
- **BREAKING**: a Parquet write to a catalog with `encrypted` set fails with `Unsupported`
  instead of writing unencrypted. Set `encrypted` to `false` to write Parquet.
- `DELETE` and `UPDATE` end a data file they empty and replace a live delete file with one that
  records each deletion's snapshot, as official DuckLake does.
- A `DELETE` or `UPDATE` that rewrites a delete file commits after concurrent commits to other
  tables or files instead of failing, its deletions dated to its own snapshot.
- `DELETE` and `UPDATE` fail with a conflict when the table was inserted into, altered or
  dropped since they read it, as official DuckLake's conflict check does.
- **BREAKING**: appends, inlined inserts and `set_delete_file` fail on the concurrent changes
  official's conflict check refuses. Pass `WriteSetupResult::base_snapshot_id`.
- A SQL `INSERT` checks for conflicts from the snapshot it was planned at.
- `ducklake_table_stats` counts rows and bytes as official's does, and `DuckLakeTable::statistics()`
  reports table-wide row counts and bounds as inexact.
- SQLite catalogs store inlined floats as text and declare inlined `UBIGINT` columns `VARCHAR`,
  as official does.
- File statistics spell `BOOLEAN` bounds `0`/`1`, blob in hex and `TIME` as text, and cover a
  written file's nested leaf fields and a float column's non-NaN values, as official's do.
- File string and blob bounds over 256 bytes are truncated as DuckDB's Parquet writer truncates
  them, instead of at 64 bytes.
- `CREATE TABLE` and column changes create the table's inlined data table, inlined inserts go
  to the newest, and create writes no statistics row, as official DuckLake does.
- Partitioned writes name Hive directories and record partition values as official does, BC
  dates and NUL-byte strings included; a flush writes one file per partition.
- PostgreSQL inlined data tables store `TIMETZ` as `TIME WITH TIME ZONE`; existing `BYTEA`
  columns still read.
- **BREAKING**: `stats_encode::FileColumnStat` gains `value_count`, and
  `aggregate_global_column_stats` takes a `kind: impl Fn(i64) -> StatKind` closure.
- A snapshot's `changes_made` lists `inserted_into_table` before `deleted_from_table` and
  `inlined_insert` before `inlined_delete`, as official DuckLake does.
- **BREAKING**: `stats_collect::collect_column_stats` and `compute_column_stats` take
  `contains_nan_flags` per Parquet leaf, not per column; pass one flag per nested leaf.
- **BREAKING**: registering a data file whose statistics name one column more than once fails
  with `InvalidConfig` instead of storing both rows; pass one `ColumnStat` per column per file.
- A flush that moves inlined deletions of Parquet rows into delete files conflicts with a
  concurrent insert, alter or compaction of the table, as official's flush does.
- `migrate` adds the columns this release writes to SQLite catalogs from 0.5 and earlier and
  multicatalog stores from 0.6 and earlier; run it before writing to one.
- Standard PostgreSQL writes batch a file's column statistics during catalog registration.

### Deprecated

- `DuckLakeTableWriter::flush_inlined_data` and `StagedTableWrite::inlined_flush`; use
  `DuckLakeCatalog::flush_inlined_data` or `DuckLakeTableWriter::flush_table_inlined_data`.

### Fixed

- Inlined rows predating a BLOB column read its default bytes without corruption or decode errors.
- `purge_orphaned_metadata_postgres` no longer deletes the change records of expired snapshots.
- Multicatalog: a `DELETE` or `UPDATE` planned before a merge or flush of its table and run after
  it conflicts, as on the other layouts.
- Multicatalog expiry and cleanup by time no longer depend on the session time zone.
- The SQLite provider lists snapshots of a catalog official wrote a snapshot time into.
- MySQL `expire_snapshots` no longer needs a second pool connection inside its transaction.
- A filter no longer skips a file whose column statistics record zero values and zero NULLs;
  official reads those counts as unknown.
- A `TIMESTAMPTZ` bound recorded without a UTC offset, from before the column had a zone, no
  longer prunes files; official leaves it unknown.
- `x = NaN` on a float column lists only the files that may hold NaN, as official does.
- File statistics read from a Parquet footer no longer take a bound or count from other row
  groups when one row group lacks it, as official records them.
- A merge of rowid-adjacent files with wide rows no longer fails with "Resources exhausted".
- Writes count `Utf8View` and `BinaryView` values toward `max_row_group_bytes`, so wide text no
  longer holds a whole file in memory.
- PostgreSQL `register_existing_data_files` and `fork_table` resolve a partition key by field id,
  no longer refusing a valid fork whose key follows a nested column.
- Multicatalog PostgreSQL reads a page of a table's file listing in milliseconds again. (#373)
- Multicatalog `drop_catalog` deletes the change rows of the catalog's expired snapshots. (#444)
- PostgreSQL: a filtered scan reads only the file statistics it needs (#403). Layout version 2:
  run `migrate` on every backend; on PostgreSQL it blocks statistics writes while it indexes.
- `merge_adjacent_files` keeps every row's `rowid` (sorted tables, flushed and `UPDATE`
  files) by embedding row ids in its output, as official does since duckdb/ducklake#1611.
- Inserts order rows by `SET SORTED BY` as official does: inlined rows too, and with
  `sort_on_insert` off, rows written to Parquet while inlining is enabled.
- Expression sort keys order inserts, flushes and compaction, evaluated with DataFusion (layout
  may differ from DuckDB's); a key that can't be evaluated keeps the arrival order, not failing.
- `SET SORTED BY` and `RESET SORTED BY`, a `RESET` of an unsorted table too, bump
  `schema_version` and record `altered_table`, as official does.
- `UPDATE` and `update_by_keys` no longer sort the rows they rewrite, as official does not.
- Sort keys bind to columns ignoring case, as DuckDB does: a `SET SORTED BY (ID)` over column
  `id` orders writes, flushes and compaction; `SET SORTED BY` stores keys as typed.
- `SET SORTED BY` quotes a key as DuckDB does (`"My Col"`, `"name"`), and keys DuckDB wrote as
  `main.<function>(...)` order inserts.
- Sort keys of a dialect other than exactly `duckdb` order nothing, as official skips them.
- PostgreSQL snapshot listings read official's `TIMESTAMPTZ` snapshot times, time travel reads
  any UTC offset, and PostgreSQL writers store snapshot times in UTC whatever the `TimeZone`.
- On a PostgreSQL server not in UTC, snapshot times earlier releases wrote are local times now
  read as UTC, so time travel and `OlderThan` expiry over them shift by the server's offset.
- Inlined rows written before a struct field was added, renamed or dropped (also in a list or
  map) read in the current shape, an added field taking its default, on every backend.
- `UPDATE`, `DELETE` and flushes of inlined rows accept a NULL in a struct field that official
  DuckLake added with `nulls_allowed = false`, as official does.
- Concurrent inlined inserts on SQLite wait for the write lock instead of failing with
  "database is locked".
- `UPDATE` and `DELETE` commit on a table with NOT NULL struct fields, or a struct field added
  after a later column, instead of failing with "table schema changed after staging".
- Data writes leave a table's `ducklake_column` rows as official DuckLake does, instead of
  renumbering `column_order` or rewriting `nulls_allowed` in place.
- Inlined data tables are read and flushed with their registered schema version's columns, as
  official DuckLake does, not with those of their oldest row's snapshot.
- PostgreSQL and multi-catalog file listings report each file's `partition_id` instead of NULL.
- An inlined struct value that leaves out a field reads it as NULL, as DuckDB's cast does.
- A column a write adds gets its column id as its `column_order`, as official numbers it.
- Rows of a table with a `GEOMETRY` column, nested ones included, are written to Parquet and
  never inlined, and such a table gets no inlined data table, as in official DuckLake.
- A write session or multi-table transaction whose commit fails with nothing committed removes
  the files it uploaded; a failed PostgreSQL or MySQL `COMMIT` keeps them.
- `DuckLakeTableWriter::write_table`, `append_table`, `write_rows` and `write_partitioned*`
  remove the files they uploaded when the commit fails with nothing committed.
- A `Replace`, or a write with `expected_base_snapshot_id`, fails with `Conflict` when a commit
  since its base deleted rows of the table, as official DuckLake fails an insert.
- A filter on a `FLOAT` column at a value printed with an exponent (`1e20`, `FLT_MAX`) no
  longer skips the data file holding the match on DuckDB catalogs (duckdb/ducklake#1604).
- Inlined rows of a column `ALTER ... SET TYPE` widened since (DuckDB catalogs), and floats
  official DuckLake inlined as text in SQLite catalogs, no longer fail to decode.
- Expire drops a fully expired table's inlined tables, whatever their names, and `drop_catalog`
  drops the catalog's inlined tables.
- Inlined tables of DuckLake 1.1 catalogs (DuckDB 2.0) use the `_ducklake_`-prefixed system
  columns: read and appended to on every backend, and new ones created with that layout (#356).
- MySQL catalogs read a partial (merged or flushed) data file's rows only at snapshots they
  exist (#194).
- `ducklake_table_column_stats` never narrows and covers all-NULL files, added columns and
  nested fields, so DuckDB skips no rows; a 0.9 row without bounds is dropped as unknown.
- Table-wide bounds cover inlined rows. Where 0.9 or earlier inlined rows, run a flush or
  `checkpoint` once (`auto_compact` unset or `true`) after upgrading so the bounds cover them.
- Change feeds report the deletions and update preimages a flush wrote to a delete file in
  every window holding them, also windows starting after the delete file's first deletion.
- DuckDB no longer answers `MIN`/`MAX` from stale table-wide bounds after a delete or
  `Replace`.
- Inlined NaN and `-0.0` no longer read as NULL and `0.0` on SQLite.
- MySQL writes NaN, infinities and dates outside the years 1000-9999 to Parquet instead of
  failing.
- Flush, compaction and `checkpoint` fail on an `encrypted` option other than `true` or
  `false`, as writes do.
- Table-wide numeric, boolean and temporal bounds compare by value; they were compared as text.
- Change feeds read a column added with a default as that default in files written before it.
- `retire_appends_since` retires inlined appends and refuses inlined and rewritten deletions.
- Concurrent rewrites of one delete file on SQLite no longer both commit.
- DuckDB and MySQL commits that refresh column statistics no longer fail on tables with nested
  columns.
- Inlined dates and timestamps before year 1 or after 9999, and `infinity`, are stored as
  DuckDB's text and read back on every backend; values DuckDB cannot hold are refused.
- `DELETE` without `WHERE` counts files with a NULL `record_count` from their footers.
- A multicatalog append racing a `DROP` fails with a conflict and removes its file, instead of
  failing with a unique violation.
- `auto_compact` is on only for the exact value `true`, as official parses it.
- `promote_column_type` on DuckDB and MySQL keeps the column's defaults, so rows written before
  an added column still read its default after it is widened.
- An `UPDATE` whose new row versions span several files (a partitioned table) commits on DuckDB
  and MySQL catalogs instead of failing as unsupported.
- MySQL catalogs inline `TIMESTAMPTZ` values instead of failing on their `Z` offset.
- PostgreSQL catalogs read an inlined string holding a NUL byte instead of failing.
- A multicatalog schema made by `get_or_create_schema` without a path lives under the catalog's
  `cat_{id}` directory, where its writes put files, so they read back.
- File float bounds keep the sign of the zero written first, as DuckDB's writer does; a lone
  `0.0` no longer records a `-0.0` minimum.
- A commit whose first file holds only NULLs of a column keeps the table-wide bounds of the
  files after it, as upstream main does, instead of storing a row DuckDB reads as all NULL.
- A commit of a float file without bounds (NaN only) no longer makes DuckDB read the column as
  holding no value: the table-wide row it stores marks its bounds unknown.
- SQLite catalogs never reuse a data or delete file id: a file written after expiry removed the
  highest-numbered one could take its id and lose rows to a deletion still recorded against it.
- A merge or rewrite of a partitioned table writes its output to the Hive directory official
  names (`month=…`, or a retired spec's own) instead of the key column's name or `key=…`.
- `merge_adjacent_files` and `checkpoint` on DuckDB and MySQL catalogs merge only within a
  partition and keep partition values, instead of merging a partitioned table into one file.
- A file's string bound holding a NUL byte is kept in its statistics, as official keeps it
  (not on PostgreSQL), and no longer drops the table-wide row when another bound supersedes it.
- A filter on a `DOUBLE` column at a value with more than 15 significant digits no longer skips
  the data file holding the match on DuckDB catalogs.
- `commit_truncate`, and DuckDB and MySQL `commit_deletes` and `commit_inlined_deletes`, record
  `inlined_delete` when they end inlined rows, so a flush that read those rows conflicts.
- The DuckDB writer declares inlined columns from its own type mapping, and a `decimal` column
  type with trailing text is refused instead of read as its prefix.
- A MySQL commit that fails after creating an inlined table no longer leaves that table's
  columns for the next commit at the same schema version.
- `ducklake_table_changes` reports a row once per row of the other side sharing its snapshot
  and row id, as official's join does, instead of an update preimage without its postimage.
- A scan, `rowid` lookup, `DELETE`, `UPDATE`, keyed mutation or fork no longer misses or
  doubles inlined rows that a concurrent flush moves to a file between its catalog reads.
- A scan, mutation, fork or change feed reads the catalog in one transaction: a merge between
  two listing pages or a flush of only inlined deletions no longer splits its reads (#383).
- SQLite, DuckDB, and MySQL insert a new table's row at its commit, so a failed write leaves
  none, and a create of a name another transaction created first conflicts.
- Official DuckDB can attach and write, renames included, catalogs the DuckDB, SQLite, MySQL,
  and single-catalog PostgreSQL writers create, or `migrate_to_official_layout` migrates.
- A commit that inlines rows advances `next_file_id` as official's does, so an official session
  sees that its table statistics changed.

## [0.9.0] - 2026-10-07

### Added

- Comments and tags: `MetadataWriter::set_tag`, `COMMENT ON TABLE`, `VIEW` and `COLUMN`, and the
  `object_tags` and `column_tags` views; writable on SQLite and both PostgreSQL layouts.
- `information_schema.tables` and `columns` gain a `comment` column, which widens `SELECT *`.
- `DuckLakeCatalog::register` and `register_snapshot_consistency` put every table of one statement,
  including tables behind a view, on a single snapshot per catalog.
- `MulticatalogManager::table_file_owners` and `has_live_references` report file ownership, so
  callers need not query the crate's tables for it (#310).
- A `data_path` may use any object store URL scheme, for example `gs://`, `gcs://`, `az://` or
  `abfss://`, not only `s3://`. Its store is found by `scheme://authority/` in the DataFusion
  `RuntimeEnv`. Before, such a path was taken for a local path.
- Snapshot SQL listings expose schema version, structured changes, raw tokens,
  and commit metadata (#318).
- `StatsSqlDialect::cte_materialization` lets a dialect declare the statistics
  CTE with its engine's materialization modifier; it defaults to none.
- `MetadataWriter::register_existing_data_files` promotes many existing files, with their delete
  files, in one commit, and can establish the table's partition and sort spec on that same
  snapshot; multicatalog Postgres only (#323).
- `DataFileInfo::with_partition_values` carries a promoted file's partition values for a spec the
  same commit is establishing, whose `partition_id` does not exist yet (#323).
- A batched promote refuses a repeated path, where official's `ducklake_add_data_files`
  deduplicates one: an entry here carries the caller's own metadata and delete file, not a bare
  glob-expanded path, so keeping the first would silently drop the rest (#323, #328).
- `StatsSqlDialect::canonical_integer_text` lets a dialect prove that a stored
  partition value is an integer spelled the one way this crate spells one; it
  defaults to declining, which drops the partition pre-filter for integer keys.
- A file listing is narrowed by identity partition value as well as by
  statistics: a query that pins an identity partition key to a set of values no
  longer reads the statistics of files that key already excludes — roughly a
  twentyfold speed-up on a synthetic PostgreSQL 18 fixture of 8192 files with a
  32-value `IN` predicate (127 ms to 6.8 ms; the ratio reproduces, the absolute
  figures are bound to that fixture). Applies only to a table with a single partition-spec generation, an
  `identity` transform, an equality or `IN` predicate, and a key whose values
  have one textual spelling — string columns, and integer columns whose stored
  spelling the dialect can positively prove canonical. Everything else, including
  a dialect that cannot prove it, pre-filters nothing and is unchanged.
- `ducklake_file_partition_value` gains
  `idx_file_partition_value_table_key (table_id, partition_key_index)`, created
  by every writer's schema bootstrap and by existing catalogs on their next
  initialization.

### Changed

- `MulticatalogProvider` reads each page of a table's file listing, with its files' column
  statistics and partition values, in one statement instead of three (#338).
- **BREAKING**: `ColumnWithTable` gains a required `table_id` field, and `SQL_LIST_ALL_COLUMNS`
  selects `t.table_id` as its third column; add the field to struct literals and shift positional
  reads.
- **BREAKING**: a catalog from `DuckLakeCatalog::new` or `with_writer` reads the latest snapshot at
  each lookup instead of the one at creation, so a session sees its own and other writers' commits
  on its next statement. Register it with `DuckLakeCatalog::register` to keep each statement on
  one snapshot, or use `with_snapshot` for a frozen view.
- `count(*)` on a table with delete files is answered from catalog counts, as official does,
  without reading any delete file (#306).
- Multicatalog Postgres records file references in dedicated `ducklake_catalog_*_file_reference`
  tables; boot copies a v0.8.0 store's `owner_catalog_id` column and keeps writing it (#310).
- **BREAKING**: `MetadataWriter::get_table_column_nullability` is a new required method with no
  default; every external `MetadataWriter` implementation must return the live top-level
  `nulls_allowed` of an existing table, or `None` when the table does not exist (#319).
- A write that puts a NULL into a top-level column the catalog marks `nulls_allowed = false` now
  fails with `NOT NULL constraint failed: <column>` before any file or snapshot is authored, as
  in DuckDB. This covers SQL `INSERT` and `UPDATE`, the low-level and partitioned writers, and
  staged transaction writes. Before, the NULL was stored (#319).
- **BREAKING**: `SnapshotMetadata` adds `schema_version: Option<i64>`; update
  struct literals (#318).
- **BREAKING**: `RenderedColumnFilter` adds
  `cte_materialization: &'static str`; update struct literals.
- **BREAKING**: `RenderedColumnFilter::stats: Vec<&'static str>` becomes
  `projections: Vec<CteProjection>`, which carries the hoisted conversions as
  well as the raw statistics; `RenderedColumnFilter::select_list` renders it.
- **BREAKING**: `StatsFilter` adds `partitions: Vec<PartitionPrefilter>`, filled
  by the new `StatsFilter::with_partition_prefilters` and rendered by
  `StatsFilter::render_partition_prefilters`; update struct literals.
- **BREAKING**: `StatsColumnFilter` adds
  `partition_text: Option<PartitionTextMatch>`, the column's own answer to how
  its values are spelled as text; update struct literals. A partition key is
  pre-filtered only when this and the constant's answer agree, so a constant of
  another type than the key's column declines rather than comparing two
  encodings of different things.
- New data files keep a dictionary only on repeating columns and give those a bloom filter,
  as official's writer does; existing files are unaffected.
- A data file rolls over at `target_file_size` only after its first row group is complete, as
  official's does.
- A cold parquet footer read takes one object-store read instead of two when the catalog
  records the file's footer size, on every read path including the change feeds.
- The change feeds take each file's size from the catalog instead of a `HEAD` request.
- Snapshot SQL listings expand from two to eight columns; select named columns
  to retain a fixed shape (#318).
- The statistics CTE that narrows a file listing is declared `MATERIALIZED` on
  the engines that accept it (DuckDB, SQLite 3.35+, PostgreSQL 12+), so each
  bound is validated and cast once per file rather than once per comparison per
  file. MySQL has no such modifier and is unchanged.
- The statistics CTE also emits each bound's validity test and cast as an output
  column of its own, so the conversion runs once per file whatever the predicate
  does with it. Materializing the CTE alone did not achieve that: what it
  materialized was the raw text, while the conversion stayed in the join filter.
  Roughly a twentyfold speed-up on the same fixture (2703 ms to 127 ms, with
  the same caveat about absolute figures), and with identical results — the
  emitted statement is the previous one with each conversion replaced by a
  reference to itself.

- A keyed `UPDATE` passes its `WHERE` predicate to each source file's Parquet
  reader, as `DELETE` already does, under the same `predicate_is_prunable`
  guard. Row groups and pages whose statistics rule the predicate out are no
  longer decoded, so updating one row reads one row group instead of every row
  of every candidate file.
- `DuckLakeTable::resolve_positions`, and so a keyed `DELETE`, reads only the columns its
  predicate references plus the row position, as official DuckLake's delete scan does. Before,
  it read and decoded every column of every candidate file, so a delete keyed on a narrow
  column of a table with wide columns beside it read nearly the whole table. On a test fixture
  with a 1536-byte binary column and a 256-character text column, resolving one key read
  about 10 KB of a 14 MB file instead of all of it. Resolved positions are unchanged.
- `MulticatalogProvider` checks that a table's inlined-deletion table exists before reading it,
  and remembers the answer as official DuckLake does, instead of catching a failed read (#338).

### Fixed

- `DuckLakeTable::resolve_positions` evaluates its predicate on the table's data columns
  alone, without the row-position column. A lambda's parameters (in a higher-order function
  such as `array_any_match`) take the slots after the table's columns, so on a scan of every
  column the trailing position column took the first parameter's slot and the predicate
  failed; a scan narrowed to fewer columns was unaffected, since its batch ends before those
  slots. SQL does not produce lambdas, so only a predicate built by hand could reach this.
- A hand-built predicate passed to `DuckLakeTable::resolve_positions` with a column index one
  past the table's columns now fails to bind instead of silently reading row positions, which
  could have deleted rows by position: `ghost < 3` matched the first three rows of every file.
  SQL `DELETE` cannot produce such a predicate.

- Reading a past snapshot no longer applies deletions made after it that official DuckLake
  recorded, with their snapshots, in the same delete file (#306).
- A scan binds each file's columns, row ids and deletes at open, as official does: planning
  reads no data or delete file, and an unfiltered `LIMIT` opens only files it reaches (#306).
- With `pushdown_filters` on, `min`/`max` over a column dropped and re-added under its old name
  no longer skips rows of files written after the re-add, returning a wrong bound (#306).
- With `pushdown_filters` on, a filter on a struct child, renamed or added since a file was
  written or not, no longer returns rows that do not match (#306).
- A struct child added with a default reads it in older files, name-mapped or with deletes, as
  official does, and NULL only under a NULL struct (#306).
- A promoted file keeps the column statistics it is handed and the table roll-up is rebuilt
  from them in the same commit; a stat for a column outside the adopted ids is refused (#333).
- A filter that cannot prune files, such as one on `rowid`, no longer disables file pruning
  for the rest of the query (#331).
- Concurrent catalog lookups no longer deadlock the caller's tokio runtime, and a lookup through
  a pool this crate opened — `SqliteMetadataProvider::new`, `PostgresMetadataProvider::new`,
  `MySqlMetadataProvider::new`, or a metadata writer's constructor — runs under a
  `current_thread` runtime or off a runtime entirely, where it used to panic. A pool adopted
  through `from_pool` or `with_pool` is not moved: its connections keep taking their readiness
  from the runtime that opened them, so a lookup through one under a `current_thread` runtime
  still fails, now with the pool's acquire timeout rather than a panic.
- A list column no longer costs every other column of its table filter, sort and limit
  pushdown. A scan reads each file's list elements under the name the catalog gives them,
  the way official DuckLake normalizes its reader's columns, instead of the name the
  file happens to record.
- A scan honours the session's `datafusion.execution.parquet.*` options instead of the
  reader defaults — `max_in_list_size` among them, which decides whether a long `IN` list
  prunes row groups at all.
- `coerce_int96` reaches a scan with them, so a session that sets it changes the timestamps
  a DuckLake table returns for a promoted file that carries INT96 — the one of these
  options that changes values rather than only cost.
- Plan-time file pruning takes the session's `max_in_list_size` too, so it and row-group
  pruning answer to one cap — visible where the statistics filter does not already narrow
  the listing.
- Spec-layout writers store `data_path`, schema paths, and table paths with a trailing `/` and
  migrate legacy rows on initialization, so DuckDB resolves crate-written data files.
- `footer_size` stores the Parquet Thrift metadata length without the eight-byte trailer, so
  DuckDB's footer prefetch accepts crate-written files.

## [0.8.0] - 2026-09-16

### Added

- Catalog-backed data inlining: supported small writes stay in metadata with stable row IDs and
  snapshot visibility, governed by the inclusive `data_inlining_row_limit` (#272).
- MySQL inlines supported list, struct, and map batches under the row limit (#272).
- Optional declared indexes on inlined tables, without changing their column types; MySQL skips
  them on `LONGTEXT`/`LONGBLOB` columns (#272).
- Catalog-inlined scans push safe equality, range, null, boolean, and prefix filters into
  metadata queries, retaining DataFusion residual filters (#277).
- Pushed-down filters narrow the DuckLake file listing in the catalog query itself, so planning
  a selective scan or keyed mutation no longer lists every live file (#293).
- A pushed-down filter never changes a query's answer, checked by a generated sweep over hostile
  catalog statistics on every backend (#293).
- `ORDER BY col LIMIT n` skips data files whose statistics cannot beat the running Top-N
  boundary, including scans that rename columns or project `rowid` (#316).
- An unfiltered `count(*)`, `min(col)` or `max(col)` folds to a literal from catalog statistics
  (#305, #312).
- Scans and plan-time footer reads share the `RuntimeEnv` Parquet metadata cache (#300).
- SQL `DELETE` commits Parquet-resident and catalog-inlined rows in one snapshot on all four
  write backends, with exact inline-aware truncate counts (#273).
- Scoped DuckLake settings resolve per key with table-over-schema-over-global precedence on
  every backend, governing compression, row groups, rollover, sorting and partition paths (#271).
- Staged writes commit across new or existing tables in one snapshot on all metadata backends;
  empty staging calls publish no snapshot (#274).
- Set supported table-scoped options and coordinate commits on DuckDB, SQLite, MySQL, and both
  PostgreSQL layouts (#274).
- Read nullable snapshot changes and find commits with live files on DuckDB, SQLite, PostgreSQL,
  and MySQL (#274).
- Read-only DuckLake views across metadata backends, with writer-compatible view metadata (#264).
- Per-file DuckLake `map_by_name` mappings across scans, predicate-based mutations, compaction
  rewrites, and change feeds, including typed Hive partition constants (#263).
- Literal column defaults for schema evolution and omitted `INSERT` fields, across metadata
  backends (#259).
- Row lineage and positional deletes take the physical row position from the Parquet reader's
  `row_number` virtual column, so those scans now push predicates into Parquet pruning (#130).
- `DuckLakeTableWriter::with_upload_concurrency` and `DuckLakeWriteOptions::upload_concurrency`
  set how many data files a rolling or partitioned write uploads at once, default 4 (#280).
- `MetadataWriter::register_existing_data_file_with_delete` registers an existing data file with
  an existing positional delete file in one commit; multicatalog Postgres only (#309).
- `DataFileInfo::with_source_row_id_start` carries a registered file's `row_id_start` from its
  source catalog, NULL included, and `with_row_id_floor` lifts the destination's allocator (#313).
- `DataFileInfo::with_owner_catalog` / `DeleteFileInfo::with_owner_catalog` mark a registered
  file as a reference to another catalog's object (#310).
- Multicatalog PostgreSQL indexes `ducklake_file_column_stats` for the planning reads. On a large
  existing catalog, build it with `CREATE INDEX CONCURRENTLY` before upgrading (#294).

### Changed

- **BREAKING**: DataFusion 55 and arrow/parquet 59; consumers must move to the same major
  versions (#282).
- **BREAKING**: default features are now `metadata-sqlite` alone, so a default build no longer
  compiles DuckDB; add `features = ["duckdb-bundled"]` for the DuckDB provider and writer (#304).
- **BREAKING**: `DuckLakeWriteOptions` is non-exhaustive and gains `parquet_version`,
  `auto_compact`, `rewrite_delete_threshold` and `upload_concurrency`; add
  `..Default::default()` to literals (#271, #280).
- **BREAKING**: `DuckLakeFileData` and `DataFileChange` are non-exhaustive and implement
  `Default`; `DataFileChange` gains `mapping_id`, which providers must preserve (#263).
- **BREAKING**: `ScheduledFile`, `DataFileInfo` and `DeleteFileInfo` each gain a public field;
  use the `new()` constructors and builders (#310).
- **BREAKING**: `FileRowNumberExec` and `row_id::row_pos_field` are removed;
  `DeleteFilterExec::try_new` / `RowIdExec::try_new` take a trailing `pos_index: usize` for a
  column carrying `row_id::ROW_NUMBER_EXTENSION_TYPE`; `ROW_POS_COLUMN_NAME` is only a base
  name (#130).
- **BREAKING** (multicatalog Postgres only): a data/delete file row with `owner_catalog_id` set
  references a file that catalog owns, so no reclaim path touches it; the next boot migrates
  additively, existing rows becoming NULL (#309, #310).
- Catalog-backed writes default to Snappy compression, 122,880-row row groups and 512 MB target
  files, changing Parquet layout and file size versus the previous defaults (#271).
- Data inlining stays disabled by default, opt in with `data_inlining_row_limit`; unsupported
  schemas fall back to Parquet, and `UPDATE` and row-lineage scans reject inlined rows (#272).
- Rolling and partitioned writes upload up to 4 files at once, raising peak write memory roughly
  fourfold; `with_upload_concurrency(1)` restores the previous behaviour (#280).
- A custom `ObjectStore` must now be concurrency-safe: one write can issue overlapping
  `put_opts` / `put_multipart_opts` calls (#280).
- A write whose uploads fail issues `DELETE` for that batch's objects, and awaits in-flight
  uploads before returning the first error in file order (#280).
- Staged-file uploads gained a `ducklake.upload_staged_files` span (#280).
- Files carrying a live delete file are now pruned by their statistics, matching official
  DuckLake (#293).
- Compaction reads each merge bin with one parallel scan instead of one execution per source
  file (#279).
- Opening SQLite and multicatalog PostgreSQL writers adds the inline registry required by staged
  writes, replacements, and truncation (#274).
- The multicatalog orphan sweep's cross-catalog arm collects reference rows rather than every
  absolutely-spelled row (#310).
- Bundled DuckDB and the CI CLI move to 1.5.5 (#273).

### Fixed

- Table scans and `COUNT(*)` include scalar rows inlined in SQLite, DuckDB, PostgreSQL and MySQL
  catalogs; unsupported non-scalar inline values report how to flush or disable inlining (#261).
- Inlined positions remain in metadata during `DELETE` and `UPDATE`, and unqualified `DELETE` and
  metadata row counts subtract visible inline positions (#262).
- Delete-file and compaction commits abort when a source file gains a distinct inline position
  after planning, and `merge_adjacent_files` skips files masked by inline positions (#262).
- SQLite and MySQL inline encodings round-trip floats and binary values exactly, and DuckLake
  temporal and binary encodings are preserved in inlined writes (#272).
- Inline commits honour expected-base, commit-metadata and partition-spec fences, preserve
  snapshot-change tokens, and count live rows in DELETE-all (#272).
- MySQL creates inline-table DDL before opening the write transaction, avoiding implicit partial
  commits (#272).
- Reject incomplete inline change feeds, and check the current snapshot before `UPDATE` (#272).
- Return a typed conflict for stale PostgreSQL single-catalog writes (#272).
- Reject non-empty `CREATE TABLE AS SELECT` without publishing metadata; use `CREATE TABLE`
  followed by `INSERT INTO ... SELECT` (#272).
- Float `min_value` and `max_value` are gated on `contains_nan`, so a matching row can no longer
  be pruned away unread by `SELECT` or left behind by `DELETE` (#130).
- Float predicates no longer reach Parquet pruning on a scan of a file carrying a delete file,
  which silently dropped NaN rows (#130).
- The internal physical-position column no longer binds to a catalog column of the same name in
  the CDC feeds (#130).
- Compaction writes with the table's configured Parquet options, instead of re-encoding a merged
  or rewritten file with the writer defaults (#278).
- Compaction re-merges partial files instead of stranding them, so a table taking frequent
  appends no longer accumulates a floor of files no later pass can reduce (#281).
- Expiring snapshots reclaims the per-file and per-commit rows official DuckLake deletes; rows
  orphaned by earlier expires are swept during schema initialization (#295).
- DuckDB compaction no longer skips eligible data files, and retains historical row visibility
  (#273).
- MySQL allocates data and delete file IDs consistently from catalog counters, avoiding
  collisions across append, update, delete, and compaction (#273).
- DuckDB and MySQL mutation flows record `changes_made` entries for every data-modifying
  snapshot (#273).
- A first write after an abandoned staged table commits and seeds table stats instead of failing
  with a permanent `Conflict` (#273).
- Read legacy global schema-version ledgers without assuming per-table provenance (#273).
- Invalid write-only catalog settings no longer block table reads; they fail when a write or
  maintenance operation is planned (#271).
- Legacy two-column `ducklake_metadata` tables migrate both scope columns losslessly (#271).
- Multicatalog catalog-scoped settings deterministically override shared globals (#271).
- ZSTD compression level `0` maps to the Parquet library default; non-ZSTD codecs ignore the
  setting (#271).
- `UPDATE` and `DELETE` retain scoped Parquet options (#271).
- Name-mapped Hive columns retain values through `DELETE`, `UPDATE`, and compaction, and mapped
  CDC reads no longer return NULL after column renames (#263).
- Name-mapped Hive paths follow DuckDB's raw segment parser, including backslash separators and
  invalid multiple-`=` segments; hex integers and exponent-form decimals read compatibly (#263).
- Map keys and nested nullability match Arrow's read-compatible schema requirements (#263).
- Field-ID-less Parquet files and inlined rows apply `initial_default` values, and read schemas
  retain the metadata needed for missing-field adaptation (#263).
- `NULL` sentinels, BLOB decoding, expression-default reads, and legacy schema migration (#259).
- An upload whose final flush failed panicked with "Already shut down" instead of returning the
  error (#280).
- `files_matching` no longer stops pruning a data file once that file carries a delete file
  (#276).
- Multicatalog Postgres: a catalog's own absolute-path file, as `begin_write_to_path` writes, is
  scheduled and reclaimed instead of leaking when it lives outside `data_path` (#310).

## [0.7.0] - 2026-08-15

### Added
- Sort order: `ALTER TABLE … SET`/`RESET SORTED BY (col [ASC|DESC] [NULLS FIRST|LAST])`, recorded in `ducklake_sort_info`/`ducklake_sort_expression` and applied to insert, `UPDATE` rewrites, and compaction output so per-file statistics tighten (#206, #211).
- `PostgresSingleCatalogMetadataWriter` — writes the **standard, spec-compliant** single-catalog DuckLake layout on PostgreSQL (no `catalog_id` columns, no `ducklake_catalog*` map tables, unscoped relative paths), so Postgres catalogs are interchangeable with the SQLite/MySQL backends and DuckDB's `ducklake` extension. SQL `CREATE TABLE AS SELECT` works on this path, unlike the multicatalog writer (#231).
- Snapshot time travel: `DuckLakeCatalog::with_snapshot_at` and `ducklake_table_at()` select a snapshot by id or timestamp (#236).
- Recursive `list`, `struct`, and `map` columns use standard `ducklake_column` parent links and matching Parquet field IDs across reads, writes, schema evolution, rewrites, and compaction (#230).
- Partitioned writes on **every** writable backend: compaction, the low-level `write_rows`/`write_table`/`append_table` entry points, and `register_existing_data_file` (promote) all honour the table's live spec, and every commit path is fenced against it (#213).
- Atomic append+delete commits accept SEVERAL appended data files: `MetadataWriter::register_data_files_with_deletes` (and its conditional `_and_commit_metadata` sibling) register N data files plus M positional delete files in ONE snapshot, matching the reference implementation. A keyed mutation therefore works on a partitioned table and on a write that rolled past `target_file_size` (#214, #223).
- SQL `UPDATE` on a PARTITIONED table: each rewritten row is routed by its own post-assignment key values, so an assignment that changes a partition key moves the row to its new partition (calendar transforms included). A rewrite spanning several partitions writes one file per partition and commits them all — with the positional deletes — in one snapshot, preserving every row's `rowid` lineage (#239).
- Snapshot metadata and write preconditions: one DuckLake change row per committed snapshot, optional author/message/opaque extra info, and conditional writes fenced against table generation changes, on SQLite and PostgreSQL (#209).
- A streaming write rolls a new data file once the current one passes `target_file_size` (512 MiB default, floored at 4096 bytes) and commits them all in one snapshot, matching official DuckLake; `begin_write_single_file` opts out for sessions finished with `finish_with_deletes` (#224).
- Targeted rewrites: `rewrite_data_files` accepts caller-selected live files without a delete threshold, and streams sort output through DataFusion's spill-capable operator (#211).
- `DuckLakeTable::files_matching` — the data files a predicate could match, pruned by exactly the catalog statistics and partition bounds a `SELECT` with the same filter uses, so a caller driving its own per-file work no longer has to open every data file to find the ones holding a key. Pruning is fail-open and files are read in bounded pages (#240).
- `DuckLakeTable::file_has_embedded_rowid` is now public, and available without the write features. It reports where a row's `rowid` comes from — the file's embedded row-id column when it has one, `row_id_start + physical position` otherwise (#258).
- `column_size_bytes` is populated per column on write (summed from the parquet footer, no extra I/O), and `compute_column_stats` is exposed for callers that already hold a parsed footer (#201).
- Tracing spans over the write path — `ducklake.begin_write_transaction`, `ducklake.register_data_files`, `ducklake.finalize_snapshot`, `ducklake.write_session_finish`, `ducklake.upload_staged_file` (#252).

### Changed
- **BREAKING**: `ducklake_table_changes`, `ducklake_table_insertions` and `ducklake_table_deletions` resolve each data file's columns **by field id**, as of the window's end snapshot, instead of by current name — matching official DuckLake. Output changes, silently, on any table whose columns were renamed or dropped and re-added: a renamed column returned NULL for rows in files written before the rename and now returns those rows' values; a column dropped and re-added under the same name returned the DROPPED column's values and now returns NULL there; two columns whose names were swapped returned each other's values and now return their own; a field renamed inside a `STRUCT` behaves the same way as a top-level one.

  The fix is **not retroactive**: nothing in the catalog was damaged, so no repair tooling is needed — but anything derived from earlier feed output on an affected table is still wrong. **Re-derive anything built from change-feed output on a table whose columns were renamed, or dropped and re-added.** To find those tables:

  ```sql
  SELECT table_id, column_id, count(*) AS generations
  FROM ducklake_column GROUP BY table_id, column_id HAVING count(*) > 1;

  SELECT table_id, column_name, count(DISTINCT column_id) AS ids
  FROM ducklake_column GROUP BY table_id, column_name HAVING count(DISTINCT column_id) > 1;
  ```

  Field ids come from each file's parquet footer, so the feeds now read one footer per data file — the insert-only feed previously read none. On a table with **encrypted** files the footers cannot be read, so a feed whose window spans a rename or a drop-and-re-add is refused with an error rather than served by name; see COMPATIBILITY.md (#253).
- **BREAKING**: PostgreSQL metadata features no longer select a TLS provider. Consumers that need TLS must also enable one of `tls-native-tls`, `tls-rustls-aws-lc-rs`, or `tls-rustls-ring`. Without one, SQLx rejects connections that require TLS and may try plaintext when `sslmode` prefers TLS. No catalog or data migration is needed (#247).
- **BREAKING**: S3 support is no longer selected by the library. Consumers using `object_store::aws` must enable `object_store/aws` in their application or register another `ObjectStore` implementation with DataFusion. Local filesystem support remains available through DataFusion without extra configuration. No catalog or data migration is needed (#247).
- **BREAKING**: DataFusion is depended on with `default-features = false` (only `parquet`, `recursive_protection`, and `sql`). Consumers relying on a DataFusion feature that used to arrive transitively must enable it themselves (#265).
- **BREAKING**: the minimum supported Rust version is now 1.94, the floor set by sqlx 0.9 (#205).
- `TableWriteSession::finish_with_deletes` no longer refuses a session that produced more than one appended file; it commits them all in the snapshot that carries the deletes (#214).
- `TableChangesTable`, `TableInsertionsTable` and `TableDeletionsTable` accept the table's columns through a new `with_columns` builder. No signature changed; without it the columns are read from the metadata provider on each scan (#253).
- The multicatalog Postgres writer sends per-column statistics as one `UNNEST` insert per table instead of a statement per column, removing a round trip per column from every commit (#252).

### Fixed
- `ducklake_table_deletions` silently missed deletions, or emitted the wrong row's content and rowid, whenever DataFusion parallelized its scans: `DeletedRowsExec` inherited the data scan's partitioning, so the optimizer inserted round-robin repartitions and the per-stream offset counted arrival order rather than physical position. It now reports single partitioning, keeps its internal scans away from the optimizer, and matches deleted rows by true physical position (#178, #200).
- Float pruning is NaN-aware. Catalog float min/max exclude NaN while NaN sorts above every value, so a file whose NaN state was unknown or positive could be wrongly pruned on `x > C` while holding matching rows. Stored float maxima are now gated on `contains_nan = false` at every consumption point, and NaN-unsafe predicates no longer reach the parquet reader's row-group and page pruning (#203).
- `decimal(P)` with `P > 38` maps to `Decimal256` instead of an invalid `Decimal128`, which could panic or truncate on decode; and a parquet file carrying two columns with the same `field_id` drops both from the field-id map — the reader null-fills instead of binding the wrong column on the renamed-column read path (#193, #198, #202).
- Timezone-aware timestamp writes now record UTC min/max statistics for file pruning; catalogs written before this change remain readable with absent bounds (#260).
- A keyed `DELETE` or `UPDATE` works on a data file that compaction has rewritten. The filtered delete path previously refused such a file outright — a v1 scope limit documented as though position resolution depended on `rowid = row_id_start + physical position`. It does not: `resolve_positions` reads a file's true physical row positions, and a delete file's `pos` is a physical index, which a rewrite leaves meaningful. A table can now be compacted and still take `DELETE`/`UPDATE`/upsert, which previously required choosing one or the other (#258).
- PostgreSQL `commit_compaction` persists partition metadata, so a merged or rewritten file of a partitioned table keeps its `partition_id` and `ducklake_file_partition_value` rows. Reads stayed correct because zone maps still prune, which is what made this quiet — partition-value pruning was permanently gone while queries still returned the right rows (#246).
- PostgreSQL `register_data_file_with_deletes` persists partition metadata, so the append+delete (update/upsert) path no longer leaves an appended file that can never be partition-pruned again (#225).
- Multicatalog data paths are scoped per catalog: each catalog's root is stored on the registry and resolved for writer, reader, and maintenance paths, with the global metadata path kept as a migration fallback (#266).
- Pruning survives missing statistics. An absent per-file bound is now a typed null, so one file without statistics no longer makes a column unusable for the whole candidate set; files with unknown bounds are kept and exactly-non-matching files are still dropped (#250).
- Conjunctive pruning predicates are applied repeatedly over bounded pages of file metadata, so partition pruning can expose usable range statistics without loading the full file list (#207).
- A data file the catalog records as holding exactly zero rows is dropped before statistics are consulted, saving a pruning pass and closing the residual case where such a file carries no per-column statistics row at all and defeats pruning on that column for the whole page. Only a recorded count of exactly 0 counts as proof; an unset `record_count` keeps the file (#244).
- `types::build_read_schema_with_field_id_mapping` declares the `PARQUET:field_id` of every nested node the data file tags — list elements, struct children, map key/value, at any depth. A nested node's field id is part of its parent's Arrow type, so a read schema that omitted it disagreed with the batches the parquet reader produces from the very file it describes ("column types must match schema types"). Scans through this crate's `TableProvider` were unaffected; callers pairing that schema with arrow-rs themselves hit the error directly (#249).
- A `SELECT` over a table whose struct child was added or renamed by DDL no longer fails with "Cannot cast nullable struct field … to non-nullable field". DuckLake records such a child as non-nullable while the physical parquet node stays optional; nested nullability is now relaxed exactly as the sibling `build_arrow_schema` does, and map keys stay non-nullable (#253).
- Reads null-fill fields added inside structs, including non-nullable fields and structs nested in lists, while preserving field-ID-based nested renames and drops; and a write upgrades legacy single-row `list<T>` metadata to recursive list and element rows without changing the existing list column ID or invalidating historical snapshots (#230).
- The CDC table functions resolve the TABLE and its schema at the window's end snapshot, not at the catalog's current snapshot. A window over a table that was dropped afterwards failed with "Table 'main.t' not found in catalog" even though every snapshot in the window still had the table; it now returns that window's changes. A window whose end snapshot is past the drop — or before the create — reports that the table does not exist at that snapshot, matching official DuckLake (#196, #253).

## [0.6.0] - 2026-07-20

### Added
- Table partitioning: `SET`/`RESET PARTITIONED BY` (`identity`/`year`/`month`/`day`/`hour`); per-partition files on write (SQLite), file pruning on read (all backends) (#191).
- `ducklake_table_insertions()` — the official insertions feed (#179).
- CDC snapshot bounds accept timestamp strings (#179).
- `retire_appends_since` to roll back a pure-append delta (#182).
- `rowid` emitted by `ducklake_table_changes` / `ducklake_table_deletions` (#180).
- Differential CDC conformance suite vs the official extension (#179).

### Changed
- **BREAKING**: CDC snapshot bounds are inclusive on both ends; paginate with `last + 1` (#179).
- **BREAKING**: CDC output leads with `(snapshot_id, rowid, change_type)` (#179).
- **BREAKING**: `ducklake_table_changes` emits pure deletes as `change_type='delete'` rows (#179).
- **BREAKING**: metadata providers gained a private field — construct via `new()`/`from_pool()`, not struct literals (#192).
- Filters push through pure column renames (#188).
- Scan planning streams file metadata, memoizes capability probes, and stops at a short page (#181, #192).

### Fixed
- DuckDB delete-file window off-by-one double-reported boundary deletions (#179).
- CDC missed changes in compaction-merged files (`partial_max` windows) (#179).
- Cumulative delete files windowed per row, each deletion at its own snapshot (#179).
- `SELECT COUNT(*)` over `ducklake_table_changes` on the insert-only path (#179).

## [0.5.0] - 2026-07-15

### Added
- Read DuckDB data inlining (SQLite).
- Compaction: `merge_adjacent_files` + `rewrite_data_files` (#167).

## [0.4.0] - 2026-07-08

### Added
- Positional delete-file authoring (write path) (#154, #155).
- Column type promotion (`promote_column_type`).
- `schema_version` tracking on SQLite (#151).

### Changed
- Upgrade to DataFusion 54, Arrow/Parquet 58 (#150).
- Reject implicit column type changes on data writes.
- `ducklake_column` supports column versioning.

### Fixed
- Concurrent `Replace` on PostgreSQL multi-catalog aborts on conflict (#146).
- Nested (`List`/struct/map) columns no longer read all-NULL.

## [0.3.1] - 2026-06-23

### Documentation
- Refresh README, add `COMPATIBILITY.md` (#144).

## [0.3.0] - 2026-06-22

### Added
- PostgreSQL multi-catalog support (#117, #120, #121, #124, #132).
- Row lineage (`rowid` virtual column) (#115).
- Maintenance API: `DROP TABLE`, `expire_snapshots`, `cleanup_old_files`, `delete_orphaned_files` (#122, #123).
- Writer tuning: compression + row-group caps (#126, #128).
- `get_table_row_count()`, delete-aware (#131).

### Changed
- Stream writes via staging file + multipart upload (#127).
- CI: gate single-catalog suite (#139); run on `ubuntu-latest` (#118).

### Fixed
- Reads across schema evolution + repeated writes (#140, #141).
- Atomic `WriteMode::Replace` (#135, #138).
- Truncate on zero-row `INSERT OVERWRITE` (#142).
- Single-partition input in `DuckLakeInsertExec` (#137).
- `rowid`/delete positions from physical position (#129).
- Nanosecond tz-aware timestamps to `timestamptz_ns` (#133).
- Catalog list type for `ARRAY` columns (#125).
- Align schema with DuckLake spec (#116).

## [0.2.1] - 2026-05-05

### Added
- `TableProvider::statistics()` — `total_byte_size`, `Inexact` (#112).

### Changed
- README: Discord link (#111).

## [0.2.0] - 2026-04-22

### Changed
- Upgraded DataFusion 52.2→53, Arrow/Parquet 57→58, object_store 0.12→0.13 (#108)

### Added
- Discord community link in README (#105)

## [0.1.2] - 2026-04-13

### Added
- Allow dynamic linking against system libduckdb (#103)

### Fixed
- Update workflow actions for Node.js 24 compatibility (#100)
- Pin 3rd party GitHub Actions to specific SHAs (#97, #98, #99)

## [0.1.1] - 2026-04-01

### Added
- List/array column types in DuckLake type mapping (#89)

### Fixed
- Missing `end_snapshot IS NULL` filter in Postgres/MySQL `get_table_structure()` (#88)

### Changed
- Updated transitive dependencies for security fixes (#94)

## [0.1.0] - 2026-03-11

### Changed
- Upgraded DataFusion to 52.2, Arrow/Parquet 57

### Fixed
- Validate catalog entity names
- Normalize type aliases; add schema-evolution promotion rules
- Validate record_count metadata (reject negatives)
- Reject zero-column table creation
- Validate type strings in `ColumnDef` constructor

## [0.0.7] - 2026-02-24

### Fixed
- Validate numeric metadata casts (footer_size, file_size_bytes)
- Error on missing delete files instead of silent corruption
- Harden path resolver against traversal, null bytes, encoded slashes
- Validate decimal type parsing and precision/scale bounds
- Handle empty catalogs where the data directory does not yet exist
- Reject column_id values exceeding i32 range

## [0.0.6] - 2026-02-13

### Added
- S3/ObjectStore write support

### Changed
- Upgraded DataFusion 50→51, Arrow/Parquet 56→57

## [0.0.5] - 2026-02-04

### Added
- Write support with streaming API (`write` feature flag)
- SQL `INSERT INTO` write support (`write` feature flag)
- Schema evolution support
- TPC-H and TPC-DS benchmarks (DuckDB-DuckLake vs DataFusion-DuckLake)
- Benchmark test workflow for CI

### Changed
- Reuse DuckDB connection for metadata queries

## [0.0.4] - 2026-01-14

### Added
- SQLite metadata provider (`metadata-sqlite` feature flag)
- Delete file CDC support in `ducklake_table_changes()`

## [0.0.3] - 2026-01-09

### Added
- PostgreSQL metadata provider (`metadata-postgres` feature flag)
- MySQL metadata provider (`metadata-mysql` feature flag)
- Parquet Modular Encryption (PME) reads (`encryption` feature flag)
- `ducklake_table_changes()` table function
- Feature flags for metadata providers
- SQLLogicTest runner for DuckDB test files

### Fixed
- Empty table queries return empty results instead of errors
- Snapshot filtering for complete row deletion
- Column renaming via Parquet field_id → DuckLake column_id
- Pinned rustc to 1.92.0 for build stability

## [0.0.2] - 2025-12-17

### Added
- Catalog introspection table functions (`ducklake_snapshots()`, `ducklake_schemas()`, `ducklake_tables()`, `ducklake_columns()`, `ducklake_data_files()`, `ducklake_delete_files()`)
- Snapshot-pinned catalog for consistent reads across a session

## [0.0.1] - 2025-10-25

Initial release.

### Added
- Read-only SQL queries against DuckLake catalogs via DataFusion
- Local filesystem and S3/MinIO object stores
- Row-level delete support (merge-on-read)
- Filter pushdown to Parquet
- Query-scoped snapshot isolation

[Unreleased]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.0.7...v0.1.0
[0.0.7]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/hotdata-dev/datafusion-ducklake/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/hotdata-dev/datafusion-ducklake/releases/tag/v0.0.1
