//! Catalog-scoped Postgres reader for DuckLake multicatalog.
//!
//! Bound to a single `catalog_id` at construction. All queries that touch
//! catalog-discriminated entities (snapshots, schemas, top-level lists) join
//! through `ducklake_catalog_snapshot_map` / `ducklake_catalog_schema_map`.
//! Queries keyed by a globally unique id (`schema_id`, `table_id`) need no
//! extra scoping because the caller already obtained the id through a
//! catalog-scoped lookup.
//!
//! Catalog-scoped queries are implemented here. Reads of inlined data share the
//! single-catalog provider's storage-level implementation, run on this
//! provider's connection.

use crate::metadata_provider::{MacroMetadata, MacroRow, assemble_macros};
use arrow::record_batch::RecordBatch;

use crate::Result;
use crate::catalog_read_transaction::ReadTransaction;
use crate::catalog_version::{MULTICATALOG, require_readable_multicatalog};
use crate::metadata_provider::{
    ColumnTag, ColumnWithTable, ConsistentRead, DataFileChange, DeleteFileChange,
    DuckLakeFileColumnStatistics, DuckLakeFileData, DuckLakeFileMetadata, DuckLakeInlinedData,
    DuckLakeInlinedDelete, DuckLakeNameMapping, DuckLakeNameMappingEntry, DuckLakeStatistics,
    DuckLakeTableColumn, DuckLakeTableColumnStatistics, DuckLakeTableField, DuckLakeTableFile,
    DuckLakeTableStatistics, DuckLakeTag, FileWithTable, MetadataProvider, MetadataSetting,
    ObjectTag, SchemaMetadata, SnapshotChangeMetadata, SnapshotMetadata, TableMetadata,
    TableWithSchema, TagObjectType, TagTarget, ViewMetadata, ViewWithSchema, block_on,
    reconstruct_columns, reconstruct_columns_with_table, resolve_metadata_settings,
};
use crate::metadata_provider::{
    DuckLakeInlinedFileDeleteForFlush, DuckLakeInlinedFlushData, DuckLakeInlinedRows,
    InlinedFileDeleteChange, InlinedReadShape, InlinedRowSelection, InlinedRowsAfter,
};
use crate::metadata_provider_postgres::{
    CAPABILITY_BITS, CONSISTENT_READ_BEGIN, CapabilityMemo, InlinedDeletionTables,
    PostgresStatsDialect, SnapshotExportProbe, StatsFilterSql, begin_read_at_snapshot_of,
    delete_file_begin_snapshot_on, fetch_data_file_page, file_column_statistics_on,
    file_column_statistics_row, first_inlined_snapshot_on, inlined_file_deletes_between_on,
    inlined_file_deletes_for_flush_on, inlined_rows_cursor_opener, inlined_table_for_flush_on,
    inlined_version_snapshot_on, missing_table_as_none, partition_count_facts_on,
    read_inlined_rows_on, read_inlined_rows_page_on, registered_inlined_tables_on,
    scan_inlined_data_on, stats_filter_sql,
};
use crate::partition::PartitionSpec;
use crate::sort::SortSpec;
use crate::stats_filter::{StatKind, StatsFilter, known_count_sql};
use sqlx::AssertSqlSafe;
use sqlx::Row;
use sqlx::pool::PoolConnection;
use sqlx::postgres::{PgArguments, PgConnection, PgPool, PgPoolOptions, PgRow, Postgres};
use sqlx::query::Query;
use sqlx::types::chrono::NaiveDateTime;
use std::collections::HashMap;
use std::sync::Arc;

fn is_missing_statistics_table(error: &sqlx::Error) -> bool {
    let message = error.to_string().to_ascii_lowercase();
    message.contains("does not exist") || message.contains("undefined table")
}

fn decode_view(row: &PgRow) -> Result<ViewMetadata> {
    Ok(ViewMetadata {
        view_id: row.try_get(0)?,
        schema_id: row.try_get(1)?,
        begin_snapshot: row.try_get(2)?,
        view_name: row.try_get(3)?,
        dialect: row.try_get(4)?,
        sql: row.try_get(5)?,
        column_aliases: row.try_get(6)?,
    })
}

fn decode_table_file(row: &PgRow, snapshot_id: i64) -> Result<DuckLakeTableFile> {
    let delete_file_id: Option<i64> = row.try_get(8)?;
    let (delete_file, delete_count) = if delete_file_id.is_some() {
        (
            Some(DuckLakeFileData {
                path: row.try_get(9)?,
                path_is_relative: row.try_get(10)?,
                file_size_bytes: row.try_get(11)?,
                footer_size: row.try_get(12)?,
                encryption_key: row.try_get(13)?,
                mapping_id: None,
            }),
            row.try_get(14)?,
        )
    } else {
        (None, None)
    };
    Ok(DuckLakeTableFile {
        data_file_id: row.try_get(0)?,
        file: DuckLakeFileData {
            path: row.try_get(1)?,
            path_is_relative: row.try_get(2)?,
            file_size_bytes: row.try_get(3)?,
            footer_size: row.try_get(4)?,
            encryption_key: row.try_get(5)?,
            mapping_id: row.try_get(19).unwrap_or(None),
        },
        delete_file_id,
        delete_file,
        row_id_start: row.try_get(6)?,
        snapshot_id: Some(snapshot_id),
        begin_snapshot: row.try_get(15)?,
        schema_version: row.try_get(17)?,
        partial_max: row.try_get(16)?,
        max_row_count: row.try_get(7)?,
        delete_count,
        // Column 18 is present on the select-path query (which projects
        // `data.partition_id`) and absent on callers that share this decoder
        // without it; `try_get` failing there degrades to `None`, matching the
        // pre-partition behaviour. Per-key values are filled in by the caller.
        partition_id: row.try_get(18).unwrap_or(None),
        partition_values: Vec::new(),
    })
}

const DEFAULT_MAX_CONNECTIONS: u32 = 5;

/// Optional catalog-schema capabilities probed before scan / CDC queries.
///
/// Minimal / pre-v1.0 catalogs may lack the `partial_max` columns and the
/// `ducklake_schema_versions` ledger; the queries degrade the corresponding
/// projections to NULL when a capability is absent.
#[derive(Debug, Clone, Copy)]
struct SchemaCapabilities {
    /// `ducklake_data_file.partial_max` exists.
    data_file_partial_max: bool,
    /// The `ducklake_schema_versions` table exists.
    schema_versions: bool,
    /// `ducklake_schema_versions.table_id` exists.
    schema_versions_table_id: bool,
    /// `ducklake_data_file.partition_id` exists.
    data_file_partition_id: bool,
    /// The `ducklake_view` table exists.
    views: bool,
    /// The `ducklake_file_column_stats` table exists. A listing page carries
    /// each file's column statistics only when it does.
    file_column_stats: bool,
    /// The `ducklake_file_partition_value` table exists. A listing page carries
    /// each file's partition values only when it does.
    file_partition_values: bool,
    /// The `ducklake_inlined_data_tables` registry exists, which a scan reads to
    /// find a table's inlined rows.
    inlined_data_tables: bool,
    /// The `ducklake_partition_info` and `ducklake_partition_column` tables
    /// exist. A table has a partition spec only when they do.
    partition_specs: bool,
    /// The `ducklake_sort_info` and `ducklake_sort_expression` tables exist.
    /// A table has a sort spec only when they do.
    sort_specs: bool,
    /// The `ducklake_table_stats` table exists.
    table_stats: bool,
    /// The `ducklake_table_column_stats` table exists.
    table_column_stats: bool,
    /// The `ducklake_catalog_tag` table exists.
    tags: bool,
    /// The `ducklake_catalog_column_tag` table exists.
    column_tags: bool,
    /// The server has `pg_input_is_valid` (PostgreSQL 16+), which
    /// [`PostgresStatsDialect`] needs for its exact `TRY_CAST` stand-in.
    ///
    /// A server capability rather than a catalog one, so no probe runs for it
    /// alone (see [`CapabilityMemo`]): a store whose capabilities are
    /// all known on an older server probes no more, and a stale `false` only
    /// costs pruning.
    soft_input_validation: bool,
    /// The server accepts `WITH ... AS MATERIALIZED` (PostgreSQL 12+), which
    /// [`PostgresStatsDialect`] declares the statistics CTE with.
    ///
    /// A server capability like `soft_input_validation`, and probed no more
    /// once the store's are known, for the same reason. A stale `false` costs
    /// only the time the narrowed listing takes.
    materialized_cte: bool,
}

impl SchemaCapabilities {
    /// The SQL that probes each capability, by bit (see [`Self::from_bits`]).
    const PROBES: [&'static str; CAPABILITY_BITS] = [
        "EXISTS (SELECT 1 FROM information_schema.columns
                 WHERE table_name = 'ducklake_data_file' AND column_name = 'partial_max')",
        "to_regclass('ducklake_schema_versions') IS NOT NULL",
        "EXISTS (SELECT 1 FROM information_schema.columns
                 WHERE table_name = 'ducklake_schema_versions' AND column_name = 'table_id')",
        "EXISTS (SELECT 1 FROM information_schema.columns
                 WHERE table_name = 'ducklake_data_file' AND column_name = 'partition_id')",
        "to_regclass('ducklake_view') IS NOT NULL",
        "to_regclass('ducklake_file_column_stats') IS NOT NULL",
        "to_regclass('ducklake_file_partition_value') IS NOT NULL",
        "to_regclass('ducklake_inlined_data_tables') IS NOT NULL",
        "to_regclass('ducklake_partition_info') IS NOT NULL
           AND to_regclass('ducklake_partition_column') IS NOT NULL",
        "to_regclass('ducklake_sort_info') IS NOT NULL
           AND to_regclass('ducklake_sort_expression') IS NOT NULL",
        "to_regclass('ducklake_table_stats') IS NOT NULL",
        "to_regclass('ducklake_table_column_stats') IS NOT NULL",
        "to_regclass('ducklake_catalog_tag') IS NOT NULL",
        "to_regclass('ducklake_catalog_column_tag') IS NOT NULL",
        "to_regprocedure('pg_input_is_valid(text,text)') IS NOT NULL",
        "current_setting('server_version_num')::int >= 120000",
    ];

    /// The bits of the capabilities a listing page reads: column statistics
    /// and partition values.
    const LISTING_BITS: u32 = (1 << 5) | (1 << 6);

    /// The capabilities whose bits `bits` sets, in the order of
    /// [`Self::PROBES`].
    fn from_bits(bits: u32) -> Self {
        let has = |bit: u32| bits & (1 << bit) != 0;
        Self {
            data_file_partial_max: has(0),
            schema_versions: has(1),
            schema_versions_table_id: has(2),
            data_file_partition_id: has(3),
            views: has(4),
            file_column_stats: has(5),
            file_partition_values: has(6),
            inlined_data_tables: has(7),
            partition_specs: has(8),
            sort_specs: has(9),
            table_stats: has(10),
            table_column_stats: has(11),
            tags: has(12),
            column_tags: has(13),
            soft_input_validation: has(14),
            materialized_cte: has(15),
        }
    }

    /// What the store's `ducklake_schema_versions` ledger records, looked up
    /// among one catalog's snapshots, as each catalog numbers its own schema
    /// versions.
    fn ledger(&self) -> crate::metadata_provider::InlinedVersionLookup {
        crate::metadata_provider::InlinedVersionLookup {
            ledger: crate::metadata_provider_postgres::schema_version_ledger(
                self.schema_versions,
                self.schema_versions_table_id,
            ),
            catalog_scoped: true,
            backslash_escapes: false,
        }
    }
}

/// One pooled connection for the catalog reads of one query.
///
/// Take one with [`MulticatalogProvider::begin_read_session`] and bind a
/// provider to it with [`MulticatalogProvider::with_read_session`]; the query
/// then reads the catalog on this one connection rather than one per
/// statement. One session serves every catalog in its database.
///
/// While a consistent read ([`MetadataProvider::begin_consistent_read`]) of a
/// bound provider is open, the connection is inside one read-only
/// `REPEATABLE READ` transaction, begun by the first such read and committed by
/// the last, so concurrent scans of a query read one snapshot, as official
/// DuckLake reads a transaction's metadata in one metadata transaction. Every
/// read through a bound provider, maintenance included, then sees that
/// snapshot, so keep a session to one query. Otherwise each statement sees the
/// catalog as of itself. (One transaction for all of a query's catalog reads
/// and writes is tracked in #394.)
///
/// [`Self::end`] returns the connection to the pool; a provider still bound to
/// an ended session falls back to the pool. Dropping the last handle to an open
/// session also returns the connection, rolling back any open read, as does
/// dropping, without ending it, the only consistent read open on an otherwise
/// idle session.
#[derive(Debug, Clone)]
pub struct MetadataReadSession {
    inner: Arc<ReadSessionInner>,
}

#[derive(Debug)]
struct ReadSessionInner {
    // The database the connection reads, which a provider bound to the session
    // must read as well.
    database: DatabaseIdentity,
    // A lock rather than a plain cell because DataFusion can plan several
    // scans of one query at once: their statements take turns on the
    // connection.
    connection: tokio::sync::Mutex<SessionConnection>,
}

/// The connection of a [`MetadataReadSession`], and the consistent reads open
/// on it.
#[derive(Debug, Default)]
struct SessionConnection {
    // `None` once the session ends.
    connection: Option<PoolConnection<Postgres>>,
    // The consistent reads open on the connection. While there is one, the
    // connection is inside the transaction the first of them began.
    open_reads: usize,
}

impl SessionConnection {
    /// End the transaction of the open reads, if any: the session ends.
    async fn end_reads(&mut self) -> std::result::Result<(), sqlx::Error> {
        if std::mem::take(&mut self.open_reads) == 0 {
            return Ok(());
        }
        let Some(connection) = self.connection.as_mut() else {
            return Ok(());
        };
        if let Err(error) = sqlx::raw_sql("COMMIT").execute(&mut **connection).await {
            // A connection that may still be inside the transaction is not
            // pooled again.
            if let Some(mut connection) = self.connection.take() {
                connection.close_on_drop();
            }
            return Err(error);
        }
        Ok(())
    }
}

impl MetadataReadSession {
    /// End the session and give its connection back to the pool. Reads through
    /// a provider bound to this session use the pool from now on. Ending an
    /// ended session does nothing.
    ///
    /// A consistent read still open on the session ends with it: its
    /// transaction commits here, and its later reads use the pool. The commit
    /// ends a read-only transaction, so it writes nothing, but it can fail, for
    /// example when the connection is lost. A connection whose commit fails is
    /// closed instead of pooled.
    pub async fn end(&self) -> Result<()> {
        let mut session = self.inner.connection.lock().await;
        let ended = session.end_reads().await;
        drop(session.connection.take());
        Ok(ended?)
    }

    /// Whether the session has not ended.
    async fn is_open(inner: &ReadSessionInner) -> bool {
        inner.connection.lock().await.connection.is_some()
    }
}

/// The database a pool connects to, as its connect options name it: the
/// server, the user, the database and the server options, which can set the
/// search path. Two pools with one identity read the same catalog tables.
#[derive(Debug, PartialEq, Eq)]
struct DatabaseIdentity {
    server: String,
    port: u16,
    username: String,
    database: String,
    options: Option<String>,
}

impl DatabaseIdentity {
    fn of(pool: &PgPool) -> Self {
        let options = pool.connect_options();
        Self {
            server: match options.get_socket() {
                Some(socket) => socket.display().to_string(),
                None => options.get_host().to_string(),
            },
            port: options.get_port(),
            username: options.get_username().to_string(),
            // Postgres connects to the database named after the user when the
            // options name none.
            database: options
                .get_database()
                .unwrap_or(options.get_username())
                .to_string(),
            options: options.get_options().map(str::to_string),
        }
    }
}

impl Drop for ReadSessionInner {
    fn drop(&mut self) {
        // sqlx returns a connection to its pool from a task it spawns, which
        // needs a runtime. The catalog runtime always has one; the thread that
        // drops the last handle might not.
        let session = std::mem::take(self.connection.get_mut());
        if session.connection.is_some() {
            crate::metadata_provider::catalog_runtime().spawn(async move {
                let mut session = session;
                if session.open_reads > 0
                    && let Some(connection) = session.connection.as_mut()
                    && sqlx::raw_sql("ROLLBACK")
                        .execute(&mut **connection)
                        .await
                        .is_err()
                {
                    connection.close_on_drop();
                }
                drop(session);
            });
        }
    }
}

/// Catalog-scoped Postgres metadata reader.
///
/// Construct with [`Self::with_pool`] (name-keyed; resolves to `catalog_id` once
/// at construction) or [`Self::with_pool_and_id`] (id-keyed; skip the lookup).
#[derive(Debug, Clone)]
pub struct MulticatalogProvider {
    pool: PgPool,
    catalog_id: i64,
    // The optional-schema capabilities found present (see `CapabilityMemo`).
    // `Arc` so derived `Clone` shares the memo across provider clones.
    schema_capabilities: Arc<CapabilityMemo>,
    // Each table's inlined-deletion table, by table id, as far as this provider
    // has looked (see `InlinedDeletionTable`). Shared across clones.
    inlined_deletion_tables: Arc<InlinedDeletionTables>,
    // The read session every catalog read runs on, when this provider is bound
    // to one (see `MetadataReadSession`).
    read_session: Option<Arc<ReadSessionInner>>,
    // The consistent read every catalog read runs in, when this provider is
    // bound to one (see `MetadataProvider::begin_consistent_read`).
    consistent: Option<Arc<MulticatalogRead>>,
    // Set once the store's layout version is found readable (see
    // `require_readable`). Shared across clones.
    readable: Arc<tokio::sync::OnceCell<()>>,
    // Whether the server exports snapshots, once probed (see
    // `SnapshotExportProbe`). Shared across clones.
    snapshot_export: Arc<SnapshotExportProbe>,
}

/// A consistent read of a [`MulticatalogProvider`]: a transaction on a pooled
/// connection of its own, or on the provider's read session.
#[derive(Debug)]
enum MulticatalogRead {
    // An `Arc` so a change feed's cursor can hold the read it streams in.
    Pooled(Arc<ReadTransaction<Postgres>>),
    Session(SessionRead),
}

/// A consistent read open on a read session's connection, counted in its
/// `open_reads`.
#[derive(Debug)]
struct SessionRead {
    session: Arc<ReadSessionInner>,
    ended: std::sync::atomic::AtomicBool,
}

impl SessionRead {
    /// Count this read out of the session's open reads, and commit their
    /// transaction when it was the last. Ending an ended read does nothing.
    async fn end(&self) -> std::result::Result<(), sqlx::Error> {
        if self.ended.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return Ok(());
        }
        let mut session = self.session.connection.lock().await;
        if session.open_reads > 1 {
            session.open_reads -= 1;
            return Ok(());
        }
        session.end_reads().await
    }
}

impl Drop for SessionRead {
    fn drop(&mut self) {
        if *self.ended.get_mut() {
            return;
        }
        // Count the read out now when the session is free, so that no read
        // begun after this drop joins the transaction: an earlier read keeps
        // it, and the last read's transaction ends with the session, whose
        // connection is rolled back and pooled again. A later read on the
        // session then reads through the pool, as after `end`.
        if let Ok(mut session) = self.session.connection.try_lock() {
            *self.ended.get_mut() = true;
            if session.open_reads > 1 {
                session.open_reads -= 1;
                return;
            }
            session.open_reads = 0;
            if let Some(mut connection) = session.connection.take() {
                crate::metadata_provider::catalog_runtime().spawn(async move {
                    if sqlx::raw_sql("ROLLBACK")
                        .execute(&mut *connection)
                        .await
                        .is_err()
                    {
                        connection.close_on_drop();
                    }
                });
            }
            return;
        }
        let read = Self {
            session: Arc::clone(&self.session),
            ended: std::sync::atomic::AtomicBool::new(false),
        };
        *self.ended.get_mut() = true;
        crate::metadata_provider::catalog_runtime().spawn(async move {
            // The transaction ends when its last read does; a failed commit
            // has no caller left to report to.
            let _ = read.end().await;
        });
    }
}

impl MulticatalogRead {
    /// Whether the read has not ended: neither by its own end nor, on a read
    /// session, by the session's.
    async fn is_open(&self) -> bool {
        match self {
            Self::Pooled(read) => read.is_open(),
            Self::Session(read) => {
                !read.ended.load(std::sync::atomic::Ordering::Acquire)
                    && MetadataReadSession::is_open(&read.session).await
            },
        }
    }

    async fn end(&self) -> std::result::Result<(), sqlx::Error> {
        match self {
            Self::Pooled(read) => read.commit().await,
            Self::Session(read) => read.end().await,
        }
    }
}

impl MulticatalogProvider {
    /// The inlined deletions of Parquet rows of `table_id` in the inclusive
    /// window, of the data files `data_file_ids` only when given.
    fn inlined_file_deletes(
        &self,
        table_id: i64,
        data_file_ids: Option<&[i64]>,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<InlinedFileDeleteChange>> {
        let table = crate::metadata_provider::inlined_delete_table_name(table_id)?;
        block_on(async {
            if !self
                .inlined_deletion_table_exists(table_id, &table, end_snapshot)
                .await?
            {
                return Ok(Vec::new());
            }
            let read = self
                .on_connection_in_transaction(async |connection, in_transaction| {
                    inlined_file_deletes_between_on(
                        connection,
                        in_transaction,
                        table_id,
                        data_file_ids,
                        start_snapshot,
                        end_snapshot,
                    )
                    .await
                })
                .await;
            self.inlined_deletion_tables.rows_or_forget(table_id, read)
        })
    }

    /// Build a pool from a connection string, then resolve the catalog by name.
    pub async fn new(connection_string: &str, catalog_name: &str) -> Result<Self> {
        let url = connection_string.to_string();
        let pool = crate::metadata_provider::connect_on_catalog_runtime(async move {
            PgPoolOptions::new()
                .max_connections(DEFAULT_MAX_CONNECTIONS)
                .connect(&url)
                .await
        })
        .await?;
        Self::with_pool(pool, catalog_name).await
    }

    /// Bind to an existing pool, resolving the catalog by name.
    ///
    /// Returns [`crate::DuckLakeError::CatalogNotFound`] if no row in
    /// `ducklake_catalog` matches `catalog_name`.
    ///
    /// Adopting a pool moves nothing. The connections it already holds stay
    /// registered with the I/O driver of the runtime that opened them, while any
    /// connection it opens later — during a catalog call, say — registers with the
    /// runtime this crate drives catalog I/O on, so an adopted pool can end up
    /// spread across two drivers. Both halves work while both runtimes are being
    /// driven: a sqlx socket is only ever reported readable by the driver it was
    /// registered with, so what a synchronous `MetadataProvider` call must not do
    /// is block the runtime its own connections came from. `new` leaves nothing to
    /// arrange, opening the whole pool on the catalog runtime.
    pub async fn with_pool(pool: PgPool, catalog_name: &str) -> Result<Self> {
        let row = sqlx::query("SELECT catalog_id FROM ducklake_catalog WHERE catalog_name = $1")
            .bind(catalog_name)
            .fetch_optional(&pool)
            .await?;
        let catalog_id: i64 = row
            .ok_or_else(|| crate::DuckLakeError::CatalogNotFound(catalog_name.to_string()))?
            .try_get(0)?;
        Ok(Self {
            pool,
            catalog_id,
            schema_capabilities: Arc::default(),
            snapshot_export: Arc::default(),
            inlined_deletion_tables: Arc::default(),
            read_session: None,
            consistent: None,
            readable: Arc::default(),
        })
    }

    /// Bind to an existing pool with an already-known `catalog_id`. Skips the
    /// name lookup. Caller is responsible for ensuring the id exists.
    ///
    /// Adopting a pool moves nothing. The connections it already holds stay
    /// registered with the I/O driver of the runtime that opened them, while any
    /// connection it opens later — during a catalog call, say — registers with the
    /// runtime this crate drives catalog I/O on, so an adopted pool can end up
    /// spread across two drivers. Both halves work while both runtimes are being
    /// driven: a sqlx socket is only ever reported readable by the driver it was
    /// registered with, so what a synchronous `MetadataProvider` call must not do
    /// is block the runtime its own connections came from. `new` leaves nothing to
    /// arrange, opening the whole pool on the catalog runtime.
    pub async fn with_pool_and_id(pool: PgPool, catalog_id: i64) -> Result<Self> {
        Ok(Self {
            pool,
            catalog_id,
            schema_capabilities: Arc::default(),
            snapshot_export: Arc::default(),
            inlined_deletion_tables: Arc::default(),
            read_session: None,
            consistent: None,
            readable: Arc::default(),
        })
    }

    pub fn catalog_id(&self) -> i64 {
        self.catalog_id
    }

    /// Take one connection from this provider's pool for the catalog reads of
    /// one query. See [`MetadataReadSession`].
    ///
    /// The connection is taken on the runtime this crate drives catalog I/O on,
    /// as [`Self::new`] opens its pool, so a connection the pool opens for it
    /// registers there.
    pub async fn begin_read_session(&self) -> Result<MetadataReadSession> {
        self.require_readable().await?;
        let pool = self.pool.clone();
        let connection =
            crate::metadata_provider::connect_on_catalog_runtime(
                async move { pool.acquire().await },
            )
            .await?;
        Ok(MetadataReadSession {
            inner: Arc::new(ReadSessionInner {
                database: DatabaseIdentity::of(&self.pool),
                connection: tokio::sync::Mutex::new(SessionConnection {
                    connection: Some(connection),
                    open_reads: 0,
                }),
            }),
        })
    }

    /// This provider with every catalog read running on `session`. The provider
    /// shares its memos with `self`.
    ///
    /// `session` can come from the provider of any catalog in the same
    /// database. Returns [`crate::DuckLakeError::InvalidConfig`] when its pool
    /// connects to another server, port, user, database or set of server
    /// options than this provider's pool.
    pub fn with_read_session(&self, session: &MetadataReadSession) -> Result<Self> {
        if session.inner.database != DatabaseIdentity::of(&self.pool) {
            return Err(crate::DuckLakeError::InvalidConfig(
                "a read session must connect to the same database as the provider's pool"
                    .to_string(),
            ));
        }
        Ok(Self {
            read_session: Some(Arc::clone(&session.inner)),
            ..self.clone()
        })
    }

    /// Run `read` on the consistent read's connection while this provider is
    /// bound to an open one, else on the read session's connection while the
    /// session is open, else on one connection from the pool.
    async fn on_connection<T, E: From<sqlx::Error> + From<crate::DuckLakeError>>(
        &self,
        read: impl AsyncFnOnce(&mut PgConnection) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        self.on_connection_in_transaction(async |connection, _| read(connection).await)
            .await
    }

    /// Refuse a store this release must not read (see [`require_readable`]),
    /// reading its version rows on the pool once per provider and its clones.
    /// A read session or consistent read is begun after it, so a read on
    /// either connection needs no check of its own.
    async fn require_readable(&self) -> Result<()> {
        self.readable
            .get_or_try_init(|| async {
                require_readable_multicatalog(
                    &crate::metadata_provider_postgres::catalog_state(&self.pool, &MULTICATALOG)
                        .await?,
                    "migrate_multicatalog_schema",
                )
            })
            .await?;
        Ok(())
    }

    /// [`Self::on_connection`], telling `read` whether its connection is
    /// inside a consistent read's transaction: a read session's connection is
    /// while any read is open on it, whichever provider began it.
    async fn on_connection_in_transaction<T, E: From<sqlx::Error> + From<crate::DuckLakeError>>(
        &self,
        read: impl AsyncFnOnce(&mut PgConnection, bool) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        if let Some(MulticatalogRead::Pooled(transaction)) = self.consistent.as_deref()
            && let Some(mut connection) = transaction.connection().await
        {
            return read(&mut connection, true).await;
        }
        if let Some(session) = &self.read_session {
            let mut session = session.connection.lock().await;
            let in_transaction = session.open_reads > 0;
            if let Some(connection) = session.connection.as_mut() {
                return read(connection, in_transaction).await;
            }
        }
        self.require_readable().await?;
        let mut connection = self.pool.acquire().await?;
        read(&mut connection, false).await
    }

    /// Run `read`, a read of an optional catalog table, as
    /// [`Self::on_connection`] runs it when the capability probe found the
    /// table (`present`), else `None` without a statement. See
    /// [`missing_table_as_none`] for a read that fails.
    async fn read_if_present<T>(
        &self,
        present: bool,
        read: impl AsyncFnOnce(&mut PgConnection) -> std::result::Result<T, sqlx::Error>,
    ) -> Result<Option<T>> {
        if !present {
            return Ok(None);
        }
        self.on_connection_in_transaction(async |connection, in_transaction| {
            missing_table_as_none(read(connection).await, in_transaction)
        })
        .await
    }

    /// [`Self::read_all`] of an optional catalog table (see
    /// [`Self::read_if_present`]).
    async fn read_all_if_present(
        &self,
        present: bool,
        query: Query<'_, Postgres, PgArguments>,
    ) -> Result<Option<Vec<PgRow>>> {
        self.read_if_present(present, async |connection| {
            query.fetch_all(connection).await
        })
        .await
    }

    /// [`Self::read_one`] of an optional catalog table (see
    /// [`Self::read_if_present`]).
    async fn read_one_if_present(
        &self,
        present: bool,
        query: Query<'_, Postgres, PgArguments>,
    ) -> Result<Option<PgRow>> {
        self.read_if_present(present, async |connection| {
            query.fetch_one(connection).await
        })
        .await
    }

    /// [`Self::read_optional`] of an optional catalog table (see
    /// [`Self::read_if_present`]).
    async fn read_optional_if_present(
        &self,
        present: bool,
        query: Query<'_, Postgres, PgArguments>,
    ) -> Result<Option<Option<PgRow>>> {
        self.read_if_present(present, async |connection| {
            query.fetch_optional(connection).await
        })
        .await
    }

    /// Every row `query` returns, read as [`Self::on_connection`] reads.
    async fn read_all(&self, query: Query<'_, Postgres, PgArguments>) -> Result<Vec<PgRow>> {
        self.on_connection(async |connection| Ok(query.fetch_all(connection).await?))
            .await
    }

    /// The one row `query` returns, read as [`Self::on_connection`] reads.
    async fn read_one(&self, query: Query<'_, Postgres, PgArguments>) -> Result<PgRow> {
        self.on_connection(async |connection| Ok(query.fetch_one(connection).await?))
            .await
    }

    /// The row `query` returns, if any, read as [`Self::on_connection`] reads.
    async fn read_optional(
        &self,
        query: Query<'_, Postgres, PgArguments>,
    ) -> Result<Option<PgRow>> {
        self.on_connection(async |connection| Ok(query.fetch_optional(connection).await?))
            .await
    }

    /// The inlined row versions of `table_id` that `selection` picks, in
    /// `shape`: the registry, then each inlined table's columns and rows, all
    /// on one connection. None on a catalog without the registry.
    fn read_inlined_rows_shaped(
        &self,
        table_id: i64,
        columns: &[DuckLakeTableColumn],
        selection: InlinedRowSelection,
        filter: Option<&crate::inlined_filter::InlinedFilter>,
        shape: InlinedReadShape,
    ) -> Result<Vec<DuckLakeInlinedRows>> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            if !caps.inlined_data_tables {
                return Ok(Vec::new());
            }
            let ledger = caps.ledger();
            self.on_connection(async |connection| {
                read_inlined_rows_on(
                    connection,
                    ledger,
                    Some(self.catalog_id),
                    table_id,
                    columns,
                    selection,
                    filter,
                    shape,
                )
                .await
            })
            .await
        })
    }

    /// Whether the schema-capability memo knows every catalog capability
    /// present, so no probe runs. Exposed for tests.
    #[doc(hidden)]
    pub fn schema_capabilities_cached(&self) -> bool {
        self.schema_capabilities.complete()
    }

    /// Whether `table_id`'s inlined-deletion table, named `table`, exists for a
    /// read at `snapshot_id`.
    ///
    /// The memo answers when it can (see `InlinedDeletionTable`). Otherwise
    /// `to_regclass` is asked. Unlike a read of a missing table, it raises no
    /// error, so reading a table without inlined deletions never issues a
    /// failing statement.
    async fn inlined_deletion_table_exists(
        &self,
        table_id: i64,
        table: &str,
        snapshot_id: i64,
    ) -> Result<bool> {
        if let Some(exists) = self.inlined_deletion_tables.known(table_id, snapshot_id) {
            return Ok(exists);
        }
        // `to_regclass` looks the name up in the catalog as it is now. Inside a
        // consistent read's `REPEATABLE READ` transaction, on a pooled
        // connection or on a read session's,
        // `MAX(snapshot_id)` reads the transaction's snapshot, which can be
        // older. Recording `min(snapshot_id, head)` stays safe: a table the
        // check misses is created, if ever, by a commit after the check, whose
        // snapshot is above the head now and so above the transaction's head
        // too. A table the check finds is read at the transaction's snapshot,
        // which shows none of the deletions committed after it.
        let row = self
            .read_one(
                sqlx::query(
                    "SELECT to_regclass($1) IS NOT NULL,
                            (SELECT COALESCE(MAX(snapshot_id), 0)
                             FROM ducklake_catalog_snapshot_map
                             WHERE catalog_id = $2)",
                )
                .bind(table)
                .bind(self.catalog_id),
            )
            .await?;
        let (exists, head): (bool, i64) = (row.try_get(0)?, row.try_get(1)?);
        self.inlined_deletion_tables
            .record(table_id, snapshot_id, exists, head);
        Ok(exists)
    }

    /// Returns the catalog's optional-schema capabilities: from the memo when
    /// it knows every catalog capability present, else from one probe of the
    /// capabilities it does not know (see [`CapabilityMemo`]).
    async fn schema_capabilities(&self) -> Result<SchemaCapabilities> {
        let known = self.schema_capabilities.known();
        if CapabilityMemo::covers(known) {
            return Ok(SchemaCapabilities::from_bits(known));
        }
        self.on_connection(async |connection| {
            self.probe_schema_capabilities_on(connection, known).await
        })
        .await
    }

    /// Probes on `connection` the catalog's optional-schema capabilities not in
    /// `known`, which it takes as present, and memoizes what it finds present
    /// as [`Self::schema_capabilities`] does. With `known` empty it probes every
    /// one, whatever the memo holds.
    async fn probe_schema_capabilities_on(
        &self,
        connection: &mut PgConnection,
        known: u32,
    ) -> Result<SchemaCapabilities> {
        let bits = self
            .schema_capabilities
            .probe(connection, &SchemaCapabilities::PROBES, known)
            .await?;
        Ok(SchemaCapabilities::from_bits(bits))
    }

    /// One page of the visible file listing, optionally narrowed inside SQL by
    /// catalog statistics.
    ///
    /// Backs both [`MetadataProvider::get_table_file_metadata_page`] (`filter`
    /// `None`) and [`MetadataProvider::get_table_file_metadata_page_filtered`],
    /// so the paging contract is written once.
    fn file_metadata_page(
        &self,
        table_id: i64,
        snapshot_id: i64,
        after_data_file_id: Option<i64>,
        limit: usize,
        filter: Option<&StatsFilter>,
    ) -> Result<Vec<DuckLakeFileMetadata>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let limit = i64::try_from(limit).map_err(|_| {
            crate::DuckLakeError::InvalidConfig("file metadata page limit exceeds i64".to_string())
        })?;
        block_on(async {
            // A probe that finds a table missing is not memoized, so an answer the
            // memo did not give is current, and probing again would repeat it.
            let memoized = self.schema_capabilities.known() & SchemaCapabilities::LISTING_BITS != 0;
            let caps = self.schema_capabilities().await?;
            let partition_id_expr = if caps.data_file_partition_id {
                "data.partition_id::bigint"
            } else {
                "NULL::bigint"
            };
            let partial_max_expr = if caps.data_file_partial_max {
                "data.partial_max::bigint"
            } else {
                "NULL::bigint"
            };
            let schema_version_expr = if caps.schema_versions {
                "(SELECT sv.schema_version::bigint
                  FROM ducklake_schema_versions sv
                  WHERE sv.table_id = data.table_id
                    AND sv.begin_snapshot <= data.begin_snapshot
                  ORDER BY sv.begin_snapshot DESC LIMIT 1)"
            } else {
                "NULL::bigint"
            };
            let dialect = PostgresStatsDialect {
                soft_input_validation: caps.soft_input_validation,
                materialized_cte: caps.materialized_cte,
            };
            // The narrowed query reads `ducklake_file_column_stats`, and its
            // partition pre-filters `ducklake_file_partition_value`. A catalog
            // without one lists unnarrowed by it.
            let rendered = filter
                .filter(|_| caps.file_column_stats)
                .and_then(|filter| filter.render(&dialect));
            let partitions = filter
                .filter(|_| caps.file_partition_values)
                .map(|filter| filter.render_partition_prefilters(&dialect, table_id))
                .unwrap_or_default();
            let stats_sql = rendered
                .as_deref()
                .and_then(|filters| stats_filter_sql(table_id, filters, &partitions));

            // The statistics conditions go inside the query, ahead of the
            // LIMIT, with the keyset ordering untouched. Filtering a page after
            // fetching it would break the cursor `FileMetadataPages` drives: a
            // page whose candidates all failed the filter would come back
            // empty, which ends the iteration and hides every matching file
            // beyond it.
            //
            // The delete file's columns and the two computed ones carry their
            // own names, so the page can be selected as `listing_page.*` by the
            // statement around it (see [`listing_page_sql`]).
            let listing_sql = |stats_sql: Option<&StatsFilterSql>| {
                let (with_prefix, joins, conditions) = stats_sql
                    .map(|sql| {
                        (
                            sql.with_prefix.as_str(),
                            sql.joins.as_str(),
                            sql.conditions.as_str(),
                        )
                    })
                    .unwrap_or_default();
                format!(
                    "{with_prefix}SELECT data.data_file_id, data.path, data.path_is_relative,
                        data.file_size_bytes, data.footer_size, data.encryption_key,
                        data.row_id_start, data.record_count,
                        del.delete_file_id, del.path AS delete_path,
                        del.path_is_relative AS delete_path_is_relative,
                        del.file_size_bytes AS delete_file_size_bytes,
                        del.footer_size AS delete_footer_size,
                        del.encryption_key AS delete_encryption_key,
                        del.delete_count, data.begin_snapshot::bigint,
                        {partial_max_expr} AS partial_max, {schema_version_expr} AS schema_version,
                        {partition_id_expr} AS data_partition_id,
                        data.mapping_id::bigint
                 FROM ducklake_data_file AS data
                 LEFT JOIN ducklake_delete_file AS del
                   ON data.data_file_id = del.data_file_id
                  AND del.table_id = $1
                  AND $2 >= del.begin_snapshot
                  AND ($3 < del.end_snapshot OR del.end_snapshot IS NULL){joins}
                 WHERE data.table_id = $4
                   AND $5 >= data.begin_snapshot
                   AND ($6 < data.end_snapshot OR data.end_snapshot IS NULL)
                   AND data.data_file_id > $7{conditions}
                 ORDER BY data.data_file_id
                 LIMIT $8"
                )
            };
            // The page and its files' column statistics in one statement, with
            // whether the table has any partition values. A catalog without one
            // of the two tables reads NULL or false in its place, as `caps`
            // found it.
            let page_sql = |caps: SchemaCapabilities, stats_sql: Option<&StatsFilterSql>| {
                listing_page_sql(
                    &listing_sql(stats_sql),
                    caps.file_column_stats,
                    caps.file_partition_values,
                )
            };

            let after = after_data_file_id.unwrap_or(i64::MIN);
            let rows = self
                .on_connection_in_transaction(async |connection, in_transaction| {
                    let first = fetch_data_file_page(
                        &mut *connection,
                        &page_sql(caps, stats_sql.as_ref()),
                        table_id,
                        snapshot_id,
                        after,
                        limit,
                    )
                    .await;
                    // Inside a transaction an error ended it, where a retry
                    // would only fail again and hide the error: it fails the
                    // read.
                    if in_transaction {
                        return Ok::<_, crate::DuckLakeError>(first?);
                    }
                    // A table the memoized probe saw can be gone by now. Probe
                    // again, past the memo, and read the page from the tables
                    // there are, so a missing table costs only what it held, as
                    // the separate reads did.
                    let (caps, first) = match first {
                        Err(error) if memoized && is_missing_statistics_table(&error) => {
                            let current = self.probe_schema_capabilities_on(connection, 0).await?;
                            let page = fetch_data_file_page(
                                &mut *connection,
                                &page_sql(current, stats_sql.as_ref()),
                                table_id,
                                snapshot_id,
                                after,
                                limit,
                            )
                            .await;
                            (current, page)
                        },
                        first => (caps, first),
                    };
                    match first {
                        Ok(rows) => Ok(rows),
                        // The filter is advisory, so a narrowed query the
                        // catalog cannot run (its stats provoke an error the
                        // dialect did not anticipate, or a table was dropped
                        // since the probe) lists the page again unnarrowed. Any
                        // error retries: the narrowed query is the only thing
                        // this arm adds, and listing every live file is always
                        // correct. The retry uses the same parameters, and a
                        // failure that is not the filter's fault surfaces from
                        // it.
                        Err(error) if stats_sql.is_some() => {
                            crate::metadata_provider::log_stats_filter_fallback(&error, table_id);
                            Ok(fetch_data_file_page(
                                connection,
                                &page_sql(caps, None),
                                table_id,
                                snapshot_id,
                                after,
                                limit,
                            )
                            .await?)
                        },
                        Err(error) => Err(error.into()),
                    }
                })
                .await?;
            // The same on every row: whether the table has any partition values.
            let has_partition_values = match rows.first() {
                Some(row) => row.try_get::<bool, _>("has_partition_values")?,
                None => return Ok(Vec::new()),
            };
            let mut files = rows
                .iter()
                .map(|row| {
                    let file = decode_table_file(row, snapshot_id)?;
                    let column_statistics = decode_page_statistics(row, file.data_file_id)?;
                    Ok(DuckLakeFileMetadata {
                        file,
                        column_statistics,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            if has_partition_values {
                self.read_page_partition_values(table_id, after, &mut files)
                    .await?;
            }
            Ok(files)
        })
    }

    /// Fill in the partition values of `files`, one page of `table_id`'s
    /// listing after `after_data_file_id`, in key order.
    ///
    /// One statement reads the values of the page's whole id range, and they
    /// are matched to the page's files here. The range can hold files the page
    /// left out (pruned by a filter, or no longer visible), whose values are
    /// dropped. Their index is `(table_id, partition_key_index)`, so the read
    /// visits the table's values whether or not the ids are narrowed further.
    async fn read_page_partition_values(
        &self,
        table_id: i64,
        after_data_file_id: i64,
        files: &mut [DuckLakeFileMetadata],
    ) -> Result<()> {
        let Some(last_data_file_id) = files.last().map(|file| file.file.data_file_id) else {
            return Ok(());
        };
        // The page saw the table. Dropped since, outside a transaction, it
        // reads no values, as on a catalog without the table.
        let Some(rows) = self
            .read_all_if_present(
                true,
                sqlx::query(
                    "SELECT data_file_id, partition_key_index, partition_value
                     FROM ducklake_file_partition_value
                     WHERE table_id = $1 AND data_file_id > $2 AND data_file_id <= $3
                     ORDER BY data_file_id, partition_key_index, partition_value",
                )
                .bind(table_id)
                .bind(after_data_file_id)
                .bind(last_data_file_id),
            )
            .await?
        else {
            return Ok(());
        };
        let mut values_by_file: HashMap<i64, Vec<(i32, Option<String>)>> = HashMap::new();
        for row in rows {
            let data_file_id: i64 = row.try_get(0)?;
            let key_index = i32::try_from(row.try_get::<i64, _>(1)?).unwrap_or(0);
            values_by_file
                .entry(data_file_id)
                .or_default()
                .push((key_index, row.try_get(2)?));
        }
        for file in files {
            if let Some(values) = values_by_file.remove(&file.file.data_file_id) {
                file.file.partition_values = values;
            }
        }
        Ok(())
    }
}

/// One listing page in one statement: `listing` (the page's own query, ending
/// in its `LIMIT`), each listed file's column statistics, and whether the table
/// has any partition values.
///
/// Statistics are read by a `LATERAL` subquery per page row, one probe of
/// `idx_file_column_stats_table_file_column` per listed file. A join against a
/// per-file aggregate costs too much here: under a generic plan the server
/// estimates the page at one row and reruns the aggregate per row (13 s for a
/// 4,000-file page on PostgreSQL 18, against 46 ms).
///
/// Partition values are not read here, since their index is
/// `(table_id, partition_key_index)` and a per-file read would revisit the
/// table's values once per file. The page reports only whether any exist, and
/// the caller reads them for the page's id range
/// ([`MulticatalogProvider::read_page_partition_values`]).
///
/// Each array is sorted on every column, so one file's arrays stay aligned even
/// when rows share a key. `statistics` false selects NULL arrays and
/// `partition_values` false selects false, for catalogs without those tables;
/// column names stay the same for the decoders. The parameters are the
/// listing's own (`$4` is the table id), as [`fetch_data_file_page`] binds them.
fn listing_page_sql(listing: &str, statistics: bool, partition_values: bool) -> String {
    const STATISTICS_ORDER: &str = "s.column_id, s.column_size_bytes, s.value_count, \
        s.null_count, s.min_value, s.max_value, s.contains_nan";
    let value_count = known_count_sql("s.", StatKind::ValueCount);
    let null_count = known_count_sql("s.", StatKind::NullCount);
    let (statistics_columns, statistics_join) = if statistics {
        (
            "page_statistics.column_ids, page_statistics.column_sizes,
             page_statistics.value_counts, page_statistics.null_counts,
             page_statistics.min_values, page_statistics.max_values,
             page_statistics.contains_nans",
            format!(
                "
             LEFT JOIN LATERAL (
                 SELECT array_agg(s.column_id::bigint ORDER BY {STATISTICS_ORDER}) AS column_ids,
                        array_agg(s.column_size_bytes::bigint ORDER BY {STATISTICS_ORDER})
                            AS column_sizes,
                        array_agg(({value_count})::bigint ORDER BY {STATISTICS_ORDER})
                            AS value_counts,
                        array_agg(({null_count})::bigint ORDER BY {STATISTICS_ORDER})
                            AS null_counts,
                        array_agg(s.min_value::text ORDER BY {STATISTICS_ORDER}) AS min_values,
                        array_agg(s.max_value::text ORDER BY {STATISTICS_ORDER}) AS max_values,
                        array_agg(s.contains_nan ORDER BY {STATISTICS_ORDER}) AS contains_nans
                 FROM ducklake_file_column_stats AS s
                 WHERE s.table_id = $4
                   AND s.data_file_id = listing_page.data_file_id
             ) AS page_statistics ON true"
            ),
        )
    } else {
        (
            "NULL::bigint[] AS column_ids, NULL::bigint[] AS column_sizes,
             NULL::bigint[] AS value_counts, NULL::bigint[] AS null_counts,
             NULL::text[] AS min_values, NULL::text[] AS max_values,
             NULL::boolean[] AS contains_nans",
            String::new(),
        )
    };
    let has_partition_values = if partition_values {
        "EXISTS (SELECT 1 FROM ducklake_file_partition_value AS p WHERE p.table_id = $4)"
    } else {
        "false"
    };
    format!(
        "SELECT listing_page.*, {statistics_columns},
                {has_partition_values} AS has_partition_values
         FROM ({listing}) AS listing_page{statistics_join}
         ORDER BY listing_page.data_file_id"
    )
}

/// The column statistics [`listing_page_sql`] put on a page row for its file.
fn decode_page_statistics(
    row: &PgRow,
    data_file_id: i64,
) -> Result<Vec<DuckLakeFileColumnStatistics>> {
    // NULL when the file has no statistics, or the catalog no statistics table.
    let Some(column_ids) = row.try_get::<Option<Vec<i64>>, _>("column_ids")? else {
        return Ok(Vec::new());
    };
    let column_sizes: Vec<Option<i64>> = row.try_get("column_sizes")?;
    let value_counts: Vec<Option<i64>> = row.try_get("value_counts")?;
    let null_counts: Vec<Option<i64>> = row.try_get("null_counts")?;
    let min_values: Vec<Option<String>> = row.try_get("min_values")?;
    let max_values: Vec<Option<String>> = row.try_get("max_values")?;
    let contains_nans: Vec<Option<bool>> = row.try_get("contains_nans")?;
    let rows = column_ids.len();
    if [
        column_sizes.len(),
        value_counts.len(),
        null_counts.len(),
        min_values.len(),
        max_values.len(),
        contains_nans.len(),
    ]
    .into_iter()
    .any(|len| len != rows)
    {
        return Err(crate::DuckLakeError::Internal(format!(
            "file {data_file_id}: the statistics arrays of a listing page differ in length"
        )));
    }
    // Equal lengths, checked above, so each `next()` yields the row's value.
    let mut column_sizes = column_sizes.into_iter();
    let mut value_counts = value_counts.into_iter();
    let mut null_counts = null_counts.into_iter();
    let mut min_values = min_values.into_iter();
    let mut max_values = max_values.into_iter();
    let mut contains_nans = contains_nans.into_iter();
    Ok(column_ids
        .into_iter()
        .map(|column_id| DuckLakeFileColumnStatistics {
            data_file_id,
            column_id,
            column_size_bytes: column_sizes.next().flatten(),
            value_count: value_counts.next().flatten(),
            null_count: null_counts.next().flatten(),
            min_value: min_values.next().flatten(),
            max_value: max_values.next().flatten(),
            contains_nan: contains_nans.next().flatten(),
        })
        .collect())
}

impl MetadataProvider for MulticatalogProvider {
    /// A read-only `REPEATABLE READ` transaction, whose snapshot the first read
    /// fixes: on the read session's connection while this provider is bound to
    /// an open session (see [`MetadataReadSession`]), else on a pooled
    /// connection of its own. A provider bound to an open consistent read reads
    /// within it, and one whose read has ended begins a new one.
    fn begin_consistent_read(&self) -> Result<Option<ConsistentRead>> {
        if let Some(read) = self.consistent.as_deref()
            && block_on(read.is_open())
        {
            return Ok(Some(ConsistentRead::within(Arc::new(self.clone()))));
        }
        if self.read_session.is_none() {
            block_on(self.require_readable())?;
        }
        let read = block_on(async {
            if let Some(session) = &self.read_session {
                let mut guard = session.connection.lock().await;
                let state = &mut *guard;
                if let Some(connection) = state.connection.as_mut() {
                    if state.open_reads == 0
                        && let Err(error) = sqlx::raw_sql(CONSISTENT_READ_BEGIN)
                            .execute(&mut **connection)
                            .await
                    {
                        // The connection may be inside a transaction it cannot
                        // leave: the session ends, and the connection is closed
                        // instead of pooled.
                        if let Some(mut connection) = state.connection.take() {
                            connection.close_on_drop();
                        }
                        return Err(error);
                    }
                    state.open_reads += 1;
                    return Ok::<_, sqlx::Error>(MulticatalogRead::Session(SessionRead {
                        session: Arc::clone(session),
                        ended: std::sync::atomic::AtomicBool::new(false),
                    }));
                }
            }
            Ok(MulticatalogRead::Pooled(Arc::new(
                ReadTransaction::begin(&self.pool, &[CONSISTENT_READ_BEGIN]).await?,
            )))
        })?;
        let read = Arc::new(read);
        let provider = Self {
            consistent: Some(Arc::clone(&read)),
            ..self.clone()
        };
        Ok(Some(ConsistentRead::new(Arc::new(provider), move || {
            Ok(block_on(read.end())?)
        })))
    }

    /// A pooled connection of its own, never the read session's, inside a
    /// read-only `REPEATABLE READ` transaction that imports the snapshot of
    /// the open read, so the pinned read outlives the session too (see
    /// `begin_read_at_snapshot_of`).
    fn pin_consistent_read(&self) -> Result<Option<ConsistentRead>> {
        let Some(read) = self.consistent.as_deref() else {
            return Ok(None);
        };
        let pinned = block_on(async {
            if !read.is_open().await {
                return Ok(None);
            }
            self.on_connection_in_transaction(async |connection, in_transaction| {
                if !in_transaction {
                    return Ok(None);
                }
                begin_read_at_snapshot_of(connection, &self.pool, &self.snapshot_export).await
            })
            .await
        })?;
        let Some(pinned) = pinned else {
            return Ok(None);
        };
        let transaction = Arc::new(pinned);
        let pinned = Arc::new(MulticatalogRead::Pooled(Arc::clone(&transaction)));
        let provider = Self {
            consistent: Some(Arc::clone(&pinned)),
            read_session: None,
            ..self.clone()
        };
        let cursor = {
            let provider = provider.clone();
            inlined_rows_cursor_opener(transaction, Some(self.catalog_id), move || {
                let caps = block_on(provider.schema_capabilities())?;
                Ok(caps.inlined_data_tables.then(|| caps.ledger()))
            })
        };
        Ok(Some(
            ConsistentRead::new(Arc::new(provider), move || Ok(block_on(pinned.end())?))
                .with_inlined_cursor(cursor),
        ))
    }

    fn get_current_snapshot(&self) -> Result<i64> {
        block_on(async {
            let row = self
                .read_one(
                    sqlx::query(
                        "SELECT COALESCE(MAX(snapshot_id), 0)
                         FROM ducklake_catalog_snapshot_map
                         WHERE catalog_id = $1",
                    )
                    .bind(self.catalog_id),
                )
                .await?;
            Ok(row.try_get(0)?)
        })
    }

    fn get_data_path(&self) -> Result<String> {
        block_on(async {
            let has_data_path: bool = self
                .read_one(sqlx::query(CATALOG_HAS_DATA_PATH))
                .await?
                .try_get(0)?;
            let path: Option<String> = if has_data_path {
                self.read_one(
                    sqlx::query("SELECT data_path FROM ducklake_catalog WHERE catalog_id = $1")
                        .bind(self.catalog_id),
                )
                .await?
                .try_get(0)?
            } else {
                self.read_optional(sqlx::query(
                    "SELECT value FROM ducklake_metadata
                     WHERE key = 'data_path' AND scope IS NULL LIMIT 1",
                ))
                .await?
                .map(|row| row.try_get(0))
                .transpose()?
            };

            path.ok_or_else(|| {
                crate::error::DuckLakeError::InvalidConfig(
                    "Missing required catalog metadata: 'data_path' not configured. \
                     The catalog may be uninitialized or corrupted."
                        .to_string(),
                )
            })
        })
    }

    fn get_metadata_settings(
        &self,
        schema_id: Option<i64>,
        table_id: Option<i64>,
    ) -> Result<HashMap<String, String>> {
        block_on(async {
            let has_scope_columns: bool = self
                .read_one(sqlx::query(
                    "SELECT COUNT(*) = 2 FROM information_schema.columns \
                     WHERE table_schema = current_schema() \
                     AND table_name = 'ducklake_metadata' \
                     AND column_name IN ('scope', 'scope_id')",
                ))
                .await?
                .try_get(0)?;
            let rows = if has_scope_columns {
                self.read_all(
                    sqlx::query(
                        "SELECT key, value, scope, scope_id
                     FROM ducklake_metadata
                     WHERE scope IS DISTINCT FROM 'catalog' OR scope_id = $1
                     ORDER BY CASE WHEN scope = 'catalog' THEN 1 ELSE 0 END, key",
                    )
                    .bind(self.catalog_id),
                )
                .await?
                .into_iter()
                .map(|row| {
                    let scope: Option<String> = row.try_get(2)?;
                    let is_catalog = scope.as_deref() == Some("catalog");
                    Ok(MetadataSetting {
                        key: row.try_get(0)?,
                        value: row.try_get(1)?,
                        scope: (!is_catalog).then_some(scope).flatten(),
                        scope_id: if is_catalog {
                            None
                        } else {
                            row.try_get(3)?
                        },
                    })
                })
                .collect::<Result<Vec<_>>>()?
            } else {
                self.read_all(sqlx::query("SELECT key, value FROM ducklake_metadata"))
                    .await?
                    .into_iter()
                    .map(|row| {
                        Ok(MetadataSetting {
                            key: row.try_get(0)?,
                            value: row.try_get(1)?,
                            scope: None,
                            scope_id: None,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?
            };
            resolve_metadata_settings(rows, schema_id, table_id)
        })
    }

    fn list_snapshots(&self) -> Result<Vec<SnapshotMetadata>> {
        block_on(async {
            let rows = self
                .read_all(
                    sqlx::query(
                        "SELECT s.snapshot_id, s.snapshot_time AT TIME ZONE 'UTC', s.schema_version
                 FROM ducklake_snapshot s
                 JOIN ducklake_catalog_snapshot_map m ON m.snapshot_id = s.snapshot_id
                 WHERE m.catalog_id = $1
                 ORDER BY s.snapshot_id",
                    )
                    .bind(self.catalog_id),
                )
                .await?;

            rows.into_iter()
                .map(|row| {
                    let snapshot_id: i64 = row.try_get(0)?;
                    let timestamp: Option<NaiveDateTime> = row.try_get(1)?;
                    let timestamp_str =
                        timestamp.map(|ts| ts.format("%Y-%m-%d %H:%M:%S%.6f").to_string());
                    Ok(SnapshotMetadata {
                        snapshot_id,
                        timestamp: timestamp_str,
                        schema_version: row.try_get(2)?,
                    })
                })
                .collect()
        })
    }

    fn snapshot_ids_are_consecutive(&self) -> bool {
        false
    }

    fn newest_snapshot_id(&self) -> Result<i64> {
        block_on(async {
            let row = self
                .read_one(sqlx::query(
                    "SELECT COALESCE(MAX(snapshot_id), 0) FROM ducklake_snapshot",
                ))
                .await?;
            Ok(row.try_get(0)?)
        })
    }

    fn table_first_snapshot(&self, table_id: i64) -> Result<Option<i64>> {
        block_on(async {
            let row = self
                .read_one(
                    sqlx::query(
                        "SELECT MIN(begin_snapshot) FROM ducklake_table WHERE table_id = $1",
                    )
                    .bind(table_id),
                )
                .await?;
            Ok(row.try_get(0)?)
        })
    }

    fn snapshot_ids_between(&self, from_snapshot: i64, through_snapshot: i64) -> Result<Vec<i64>> {
        block_on(async {
            let rows = self
                .read_all(
                    sqlx::query(
                        "SELECT snapshot.snapshot_id
                 FROM ducklake_snapshot AS snapshot
                 JOIN ducklake_catalog_snapshot_map AS catalog
                   ON catalog.snapshot_id = snapshot.snapshot_id
                 WHERE catalog.catalog_id = $1
                   AND snapshot.snapshot_id >= $2 AND snapshot.snapshot_id <= $3
                 ORDER BY snapshot.snapshot_id",
                    )
                    .bind(self.catalog_id)
                    .bind(from_snapshot)
                    .bind(through_snapshot),
                )
                .await?;
            rows.into_iter().map(|row| Ok(row.try_get(0)?)).collect()
        })
    }

    fn list_table_snapshot_changes(
        &self,
        table_id: i64,
        after_snapshot: i64,
        through_snapshot: i64,
    ) -> Result<Vec<(i64, Option<String>)>> {
        let pattern = crate::change_detection::table_change_like_pattern(table_id);
        block_on(async {
            let rows = self
                .read_all(
                    sqlx::query(
                        "SELECT snapshot.snapshot_id, changes.changes_made
                 FROM ducklake_snapshot AS snapshot
                 JOIN ducklake_catalog_snapshot_map AS catalog
                   ON catalog.snapshot_id = snapshot.snapshot_id
                 LEFT JOIN ducklake_snapshot_changes AS changes
                   ON changes.snapshot_id = snapshot.snapshot_id
                 WHERE catalog.catalog_id = $1
                   AND snapshot.snapshot_id > $2 AND snapshot.snapshot_id <= $3
                   AND (changes.changes_made IS NULL OR changes.changes_made LIKE $4)
                 ORDER BY snapshot.snapshot_id",
                    )
                    .bind(self.catalog_id)
                    .bind(after_snapshot)
                    .bind(through_snapshot)
                    .bind(pattern),
                )
                .await?;
            rows.into_iter()
                .map(|row| Ok((row.try_get(0)?, row.try_get(1)?)))
                .collect()
        })
    }

    fn list_snapshot_changes(&self) -> Result<Vec<SnapshotChangeMetadata>> {
        block_on(async {
            let rows = self
                .read_all(
                    sqlx::query(
                        "SELECT snapshot.snapshot_id,
                        (snapshot.snapshot_time AT TIME ZONE 'UTC')::text AS snapshot_time,
                        changes.changes_made,
                        changes.author,
                        changes.commit_message,
                        changes.commit_extra_info
                 FROM ducklake_snapshot AS snapshot
                 JOIN ducklake_catalog_snapshot_map AS catalog
                   ON catalog.snapshot_id = snapshot.snapshot_id
                 LEFT JOIN ducklake_snapshot_changes AS changes
                   ON changes.snapshot_id = snapshot.snapshot_id
                 WHERE catalog.catalog_id = $1
                 ORDER BY snapshot.snapshot_id",
                    )
                    .bind(self.catalog_id),
                )
                .await?;

            rows.into_iter()
                .map(|row| {
                    Ok(SnapshotChangeMetadata {
                        snapshot_id: row.try_get("snapshot_id")?,
                        timestamp: row
                            .try_get::<Option<String>, _>("snapshot_time")?
                            .map(crate::metadata_provider::listed_snapshot_time),
                        changes_made: row.try_get("changes_made")?,
                        author: row.try_get("author")?,
                        commit_message: row.try_get("commit_message")?,
                        commit_extra_info: row.try_get("commit_extra_info")?,
                    })
                })
                .collect()
        })
    }

    fn find_snapshot_by_commit_extra_info(&self, needle: &str) -> Result<Option<i64>> {
        block_on(async {
            let row = self
                .read_optional(
                    sqlx::query(
                        "SELECT changes.snapshot_id
                 FROM ducklake_snapshot_changes AS changes
                 JOIN ducklake_catalog_snapshot_map AS snapshots
                   ON snapshots.snapshot_id = changes.snapshot_id
                 WHERE snapshots.catalog_id = $1
                   AND (changes.commit_extra_info = $2
                        OR strpos(changes.commit_extra_info, $3) > 0)
                   AND EXISTS (
                       SELECT 1 FROM ducklake_data_file AS files
                       JOIN ducklake_table AS tables ON tables.table_id = files.table_id
                       JOIN ducklake_catalog_schema_map AS schemas
                         ON schemas.schema_id = tables.schema_id
                       WHERE schemas.catalog_id = $1
                         AND files.begin_snapshot = changes.snapshot_id
                         AND files.end_snapshot IS NULL
                   )
                 ORDER BY changes.snapshot_id
                 LIMIT 1",
                    )
                    .bind(self.catalog_id)
                    .bind(needle)
                    .bind(needle),
                )
                .await?;

            Ok(row.map(|row| row.try_get("snapshot_id")).transpose()?)
        })
    }

    fn list_schemas(&self, snapshot_id: i64) -> Result<Vec<SchemaMetadata>> {
        block_on(async {
            let rows = self
                .read_all(
                    sqlx::query(
                        "SELECT s.schema_id, s.schema_name, s.path, s.path_is_relative
                 FROM ducklake_schema s
                 JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
                 WHERE m.catalog_id = $1
                   AND $2 >= s.begin_snapshot
                   AND ($3 < s.end_snapshot OR s.end_snapshot IS NULL)",
                    )
                    .bind(self.catalog_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;

            rows.into_iter()
                .map(|row| {
                    Ok(SchemaMetadata {
                        schema_id: row.try_get(0)?,
                        schema_name: row.try_get(1)?,
                        path: row.try_get(2)?,
                        path_is_relative: row.try_get(3)?,
                    })
                })
                .collect()
        })
    }

    fn list_tables(&self, schema_id: i64, snapshot_id: i64) -> Result<Vec<TableMetadata>> {
        // schema_id is globally unique; caller has already resolved it via
        // get_schema_by_name (catalog-scoped). No additional scoping needed.
        block_on(async {
            let rows = self
                .read_all(
                    sqlx::query(
                        "SELECT table_id, table_name, path, path_is_relative
                 FROM ducklake_table
                 WHERE schema_id = $1
                   AND $2 >= begin_snapshot
                   AND ($3 < end_snapshot OR end_snapshot IS NULL)",
                    )
                    .bind(schema_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;

            rows.into_iter()
                .map(|row| {
                    Ok(TableMetadata {
                        table_id: row.try_get(0)?,
                        table_name: row.try_get(1)?,
                        path: row.try_get(2)?,
                        path_is_relative: row.try_get(3)?,
                    })
                })
                .collect()
        })
    }

    fn list_views(&self, schema_id: i64, snapshot_id: i64) -> Result<Vec<ViewMetadata>> {
        block_on(async {
            if !self.schema_capabilities().await?.views {
                return Ok(Vec::new());
            }
            let rows = self.read_all(sqlx::query(
                "SELECT view_id, schema_id, begin_snapshot, view_name, dialect, sql, column_aliases
                 FROM ducklake_view
                 WHERE schema_id = $1
                   AND $2 >= begin_snapshot
                   AND ($3 < end_snapshot OR end_snapshot IS NULL)",
            )
            .bind(schema_id)
            .bind(snapshot_id)
            .bind(snapshot_id))
            .await?;

            rows.into_iter().map(|row| decode_view(&row)).collect()
        })
    }

    fn list_macros(&self, schema_id: i64, snapshot_id: i64) -> Result<Vec<MacroMetadata>> {
        block_on(async {
            let available: bool = self
                .read_one(sqlx::query(
                    "SELECT to_regclass('ducklake_macro') IS NOT NULL
                     AND to_regclass('ducklake_macro_impl') IS NOT NULL
                     AND to_regclass('ducklake_macro_parameters') IS NOT NULL",
                ))
                .await?
                .try_get(0)?;
            if !available {
                return Ok(Vec::new());
            }
            let rows = self
                .read_all(
                    sqlx::query(
                        "SELECT m.macro_id, m.schema_id, m.macro_name,
                        i.impl_id, i.dialect, i.sql, i.type,
                        p.column_id, p.parameter_name, p.parameter_type,
                        p.default_value, p.default_value_type
                 FROM ducklake_macro m
                 JOIN ducklake_macro_impl i ON i.macro_id = m.macro_id
                 LEFT JOIN ducklake_macro_parameters p
                   ON p.macro_id = i.macro_id AND p.impl_id = i.impl_id
                 JOIN ducklake_catalog_schema_map map ON map.schema_id = m.schema_id
                 WHERE m.schema_id = $1 AND map.catalog_id = $4
                   AND $2 >= m.begin_snapshot
                   AND ($3 < m.end_snapshot OR m.end_snapshot IS NULL)
                 ORDER BY m.macro_id, i.impl_id, p.column_id",
                    )
                    .bind(schema_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .bind(self.catalog_id),
                )
                .await?;
            let rows = rows
                .into_iter()
                .map(|row| {
                    Ok(MacroRow {
                        macro_id: row.try_get(0)?,
                        schema_id: row.try_get(1)?,
                        macro_name: row.try_get(2)?,
                        impl_id: row.try_get(3)?,
                        dialect: row.try_get(4)?,
                        sql: row.try_get(5)?,
                        macro_type: row.try_get(6)?,
                        column_id: row.try_get(7)?,
                        parameter_name: row.try_get(8)?,
                        parameter_type: row.try_get(9)?,
                        default_value: row.try_get(10)?,
                        default_value_type: row.try_get(11)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(assemble_macros(rows))
        })
    }

    fn get_table_structure(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeTableColumn>> {
        // Columns inherit catalog via table_id (a table belongs to exactly one
        // catalog), but must still be SNAPSHOT-scoped like list_tables /
        // list_schemas: reading by `end_snapshot IS NULL` alone leaks a
        // concurrent or aborted writer's begin-time column generation (which
        // commits before the head advances). Match the catalog head window.
        block_on(async {
            let rows = self
                .read_all(
                    sqlx::query(
                        "SELECT column_id, column_name, column_type, nulls_allowed, parent_column,
                        initial_default, default_value, default_value_type, default_value_dialect
                 FROM ducklake_column
                 WHERE table_id = $1
                   AND $2 >= begin_snapshot
                   AND ($3 < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY column_order",
                    )
                    .bind(table_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;

            let raw: Result<Vec<(DuckLakeTableColumn, Option<i64>)>> = rows
                .into_iter()
                .map(|row| {
                    let nulls_allowed: Option<bool> = row.try_get(3)?;
                    let parent_column: Option<i64> = row.try_get(4)?;
                    Ok((
                        DuckLakeTableColumn::new(
                            row.try_get(0)?,
                            row.try_get(1)?,
                            row.try_get(2)?,
                            nulls_allowed.unwrap_or(true),
                        )
                        .with_defaults(
                            row.try_get(5)?,
                            row.try_get(6)?,
                            row.try_get(7)?,
                            row.try_get(8)?,
                        ),
                        parent_column,
                    ))
                })
                .collect();
            reconstruct_columns(raw?)
        })
    }

    fn get_table_fields(&self, table_id: i64, snapshot_id: i64) -> Result<Vec<DuckLakeTableField>> {
        block_on(async {
            let rows = self
                .read_all(
                    sqlx::query(
                        "SELECT column_id, column_name, column_type, nulls_allowed, parent_column
                 FROM ducklake_column
                 WHERE table_id = $1
                   AND $2 >= begin_snapshot
                   AND ($3 < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY column_order",
                    )
                    .bind(table_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;
            rows.into_iter()
                .map(|row| {
                    Ok(DuckLakeTableField {
                        column_id: row.try_get(0)?,
                        column_name: row.try_get(1)?,
                        column_type: row.try_get(2)?,
                        is_nullable: row.try_get::<Option<bool>, _>(3)?.unwrap_or(true),
                        parent_column: row.try_get(4)?,
                    })
                })
                .collect()
        })
    }

    fn get_name_mapping(&self, mapping_id: i64) -> Result<DuckLakeNameMapping> {
        block_on(async {
            let query = sqlx::query(
                "SELECT mapping.mapping_id, mapping.table_id, mapping.type,
                        name.column_id, name.source_name, name.target_field_id,
                        name.parent_column, name.is_partition
                 FROM ducklake_column_mapping AS mapping
                 JOIN ducklake_name_mapping AS name
                   ON name.mapping_id = mapping.mapping_id
                 WHERE mapping.mapping_id = $1
                 ORDER BY name.parent_column NULLS FIRST, name.column_id",
            )
            .bind(mapping_id);
            let rows = self.read_all(query).await?;
            let first = rows.first().ok_or_else(|| {
                crate::DuckLakeError::InvalidConfig(format!(
                    "DuckLake name mapping {mapping_id} does not exist"
                ))
            })?;
            let mut entries = Vec::new();
            for row in &rows {
                if let Some(column_id) = row.try_get::<Option<i64>, _>(3)? {
                    entries.push(DuckLakeNameMappingEntry {
                        column_id,
                        source_name: row.try_get(4)?,
                        target_field_id: row.try_get(5)?,
                        parent_column: row.try_get(6)?,
                        is_partition: row.try_get::<Option<bool>, _>(7)?.unwrap_or(false),
                    });
                }
            }
            Ok(DuckLakeNameMapping {
                mapping_id: first.try_get(0)?,
                table_id: first.try_get(1)?,
                mapping_type: first.try_get(2)?,
                entries,
            })
        })
    }

    fn get_table_files_for_select(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeTableFile>> {
        // Files inherit catalog via table_id. No scoping.
        block_on(async {
            // Backward compatibility (mirrors the single-catalog Postgres
            // provider): degrade `partial_max` / `schema_version` to NULL when a
            // catalog predates the v1.0 partial-file column or the
            // `ducklake_schema_versions` ledger. Surfacing these lets compaction
            // (which pairs its writer with THIS reader) select merge candidates
            // and lets time-travel reads filter partial files per-row.
            let caps = self.schema_capabilities().await?;
            let partial_max_expr = if caps.data_file_partial_max {
                "data.partial_max::bigint"
            } else {
                "NULL::bigint"
            };
            // A catalog predating partition support has no `partition_id` column;
            // such a catalog holds no partitioned files either, so NULL is exact.
            let partition_id_expr = if caps.data_file_partition_id {
                "data.partition_id::bigint"
            } else {
                "NULL::bigint"
            };
            let schema_version_expr = if caps.schema_versions {
                "(SELECT sv.schema_version::bigint
                  FROM ducklake_schema_versions sv
                  WHERE sv.table_id = data.table_id
                    AND sv.begin_snapshot <= data.begin_snapshot
                  ORDER BY sv.begin_snapshot DESC
                  LIMIT 1)"
            } else {
                "NULL::bigint"
            };
            let sql = format!(
                "SELECT
                    data.data_file_id,
                    data.path AS data_file_path,
                    data.path_is_relative AS data_path_is_relative,
                    data.file_size_bytes AS data_file_size,
                    data.footer_size AS data_footer_size,
                    data.encryption_key AS data_encryption_key,
                    data.row_id_start AS data_row_id_start,
                    data.record_count AS data_record_count,
                    del.delete_file_id,
                    del.path AS delete_file_path,
                    del.path_is_relative AS delete_path_is_relative,
                    del.file_size_bytes AS delete_file_size,
                    del.footer_size AS delete_footer_size,
                    del.encryption_key AS delete_encryption_key,
                    del.delete_count,
                    data.begin_snapshot::bigint AS data_begin_snapshot,
                    {partial_max_expr} AS data_partial_max,
                    {schema_version_expr} AS data_schema_version,
                    {partition_id_expr} AS data_partition_id,
                    data.mapping_id::bigint AS data_mapping_id
                FROM ducklake_data_file AS data
                LEFT JOIN ducklake_delete_file AS del
                    ON data.data_file_id = del.data_file_id
                    AND del.table_id = $1
                    AND $2 >= del.begin_snapshot
                    AND ($3 < del.end_snapshot OR del.end_snapshot IS NULL)
                WHERE data.table_id = $4
                  AND $5 >= data.begin_snapshot
                  AND ($6 < data.end_snapshot OR data.end_snapshot IS NULL)"
            );
            let rows = self
                .read_all(
                    sqlx::query(AssertSqlSafe(sql.as_str()))
                        .bind(table_id)
                        .bind(snapshot_id)
                        .bind(snapshot_id)
                        .bind(table_id)
                        .bind(snapshot_id)
                        .bind(snapshot_id),
                )
                .await?;

            let mut files: Vec<DuckLakeTableFile> = rows
                .iter()
                .map(|row| decode_table_file(row, snapshot_id))
                .collect::<Result<Vec<_>>>()?;

            // Enrich with per-file partition values. Compaction reads its candidates
            // through this path and must group by, and preserve, each file's exact
            // partition — without the values it would merge across partitions and
            // strip the assignment. Scoped by the fetched id range; a catalog
            // predating partition support simply yields no rows.
            if let (Some(min), Some(max)) = (
                files.iter().map(|f| f.data_file_id).min(),
                files.iter().map(|f| f.data_file_id).max(),
            ) {
                let mut values_by_file: HashMap<i64, Vec<(i32, Option<String>)>> = HashMap::new();
                let rows = self
                    .read_all_if_present(
                        caps.file_partition_values,
                        sqlx::query(
                            "SELECT data_file_id, partition_key_index, partition_value
                     FROM ducklake_file_partition_value
                     WHERE table_id = $1 AND data_file_id >= $2 AND data_file_id <= $3",
                        )
                        .bind(table_id)
                        .bind(min)
                        .bind(max),
                    )
                    .await?;
                for row in rows.unwrap_or_default() {
                    let data_file_id: i64 = row.try_get(0)?;
                    let key_index: i32 = i32::try_from(row.try_get::<i64, _>(1)?).unwrap_or(0);
                    let value: Option<String> = row.try_get(2)?;
                    values_by_file
                        .entry(data_file_id)
                        .or_default()
                        .push((key_index, value));
                }
                for file in &mut files {
                    if let Some(values) = values_by_file.remove(&file.data_file_id) {
                        file.partition_values = values;
                    }
                }
            }
            Ok(files)
        })
    }

    fn get_partition_spec(&self, table_id: i64, snapshot_id: i64) -> Result<Option<PartitionSpec>> {
        // Keyed by the globally-unique table_id, so no catalog scoping is needed.
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let generation_count: i64 = match self
                .read_one_if_present(
                    caps.partition_specs,
                    sqlx::query("SELECT COUNT(*) FROM ducklake_partition_info WHERE table_id = $1")
                        .bind(table_id),
                )
                .await?
            {
                Some(row) => row.try_get(0)?,
                None => return Ok(None),
            };
            let prune_safe = generation_count == 1;
            let rows = match self
                .read_all_if_present(
                    caps.partition_specs,
                    sqlx::query(
                        "SELECT pi.partition_id, pc.partition_key_index, pc.column_id, pc.transform
                 FROM ducklake_partition_info AS pi
                 JOIN ducklake_partition_column AS pc
                   ON pc.partition_id = pi.partition_id AND pc.table_id = pi.table_id
                 WHERE pi.table_id = $1
                   AND $2 >= pi.begin_snapshot
                   AND ($3 < pi.end_snapshot OR pi.end_snapshot IS NULL)
                 ORDER BY pc.partition_key_index",
                    )
                    .bind(table_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?
            {
                Some(rows) => rows,
                None => return Ok(None),
            };
            let parsed = rows
                .iter()
                .map(|row| {
                    Ok::<_, crate::DuckLakeError>((
                        row.try_get::<i64, _>(0)?,
                        i32::try_from(row.try_get::<i64, _>(1)?).unwrap_or(0),
                        row.try_get::<i64, _>(2)?,
                        row.try_get::<String, _>(3)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(PartitionSpec::from_rows(parsed, prune_safe))
        })
    }

    fn get_sort_spec(&self, table_id: i64, snapshot_id: i64) -> Result<Option<SortSpec>> {
        // Keyed by the globally unique table_id, so no catalog scoping is needed.
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let rows = match self
                .read_all_if_present(
                    caps.sort_specs,
                    sqlx::query(
                        "SELECT si.sort_id, se.sort_key_index, se.expression, se.dialect,
                        se.sort_direction, se.null_order
                 FROM ducklake_sort_info AS si
                 JOIN ducklake_sort_expression AS se
                   ON se.sort_id = si.sort_id AND se.table_id = si.table_id
                 WHERE si.table_id = $1
                   AND $2 >= si.begin_snapshot
                   AND ($3 < si.end_snapshot OR si.end_snapshot IS NULL)
                 ORDER BY se.sort_key_index",
                    )
                    .bind(table_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?
            {
                Some(rows) => rows,
                None => return Ok(None),
            };
            let parsed = rows
                .iter()
                .map(|row| {
                    Ok::<_, crate::DuckLakeError>((
                        row.try_get::<i64, _>(0)?,
                        i32::try_from(row.try_get::<i64, _>(1)?).unwrap_or(0),
                        row.try_get::<String, _>(2)?,
                        row.try_get::<String, _>(3)?,
                        row.try_get::<String, _>(4)?,
                        row.try_get::<String, _>(5)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(SortSpec::from_rows(parsed))
        })
    }

    fn get_table_file_metadata_page(
        &self,
        table_id: i64,
        snapshot_id: i64,
        after_data_file_id: Option<i64>,
        limit: usize,
    ) -> Result<Vec<DuckLakeFileMetadata>> {
        self.file_metadata_page(table_id, snapshot_id, after_data_file_id, limit, None)
    }

    fn get_table_file_metadata_page_filtered(
        &self,
        table_id: i64,
        snapshot_id: i64,
        after_data_file_id: Option<i64>,
        limit: usize,
        filter: Option<&StatsFilter>,
    ) -> Result<Vec<DuckLakeFileMetadata>> {
        self.file_metadata_page(table_id, snapshot_id, after_data_file_id, limit, filter)
    }

    fn get_table_summary_statistics(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<DuckLakeStatistics> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let table = match self
                .read_optional_if_present(
                    caps.table_stats,
                    sqlx::query(
                        "SELECT record_count, file_size_bytes
                 FROM ducklake_table_stats WHERE table_id = $1",
                    )
                    .bind(table_id),
                )
                .await?
            {
                Some(row) => row
                    .map(|row| {
                        Ok::<_, sqlx::Error>(DuckLakeTableStatistics {
                            record_count: row.try_get(0)?,
                            file_size_bytes: row.try_get(1)?,
                        })
                    })
                    .transpose()?,
                None => None,
            };
            let bounds_are_exact: bool = self
                .read_one(
                    sqlx::query(
                        "SELECT NOT EXISTS (
                             SELECT 1 FROM ducklake_delete_file
                             WHERE table_id = $1
                               AND $2 >= begin_snapshot
                               AND ($3 < end_snapshot OR end_snapshot IS NULL)
                         )",
                    )
                    .bind(table_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?
                .try_get(0)?;
            let columns = match self
                .read_all_if_present(
                    caps.table_column_stats,
                    sqlx::query(
                        "SELECT column_id, contains_null, min_value, max_value, contains_nan
                 FROM ducklake_table_column_stats WHERE table_id = $1",
                    )
                    .bind(table_id),
                )
                .await?
            {
                Some(rows) => rows
                    .into_iter()
                    .map(|row| {
                        let column_id = row.try_get(0)?;
                        Ok(DuckLakeTableColumnStatistics {
                            column_id,
                            contains_null: row.try_get(1)?,
                            min_value: row.try_get(2)?,
                            max_value: row.try_get(3)?,
                            contains_nan: row.try_get(4)?,
                            column_size_bytes: None,
                            bounds_are_exact,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
                None => Vec::new(),
            };
            Ok(DuckLakeStatistics {
                table,
                columns,
                files: Vec::new(),
            })
        })
    }

    fn get_data_file_column_statistics(
        &self,
        table_id: i64,
        data_file_ids: &[i64],
    ) -> Result<Vec<DuckLakeFileColumnStatistics>> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let mut out = Vec::new();
            for ids in data_file_ids.chunks(crate::metadata_provider::FILE_STATISTICS_ID_CHUNK) {
                let rows = self
                    .read_if_present(caps.file_column_stats, async |connection| {
                        file_column_statistics_on(connection, table_id, ids).await
                    })
                    .await?
                    .unwrap_or_default();
                for row in rows {
                    out.push(file_column_statistics_row(&row)?);
                }
            }
            Ok(out)
        })
    }

    fn get_table_statistics(&self, table_id: i64, snapshot_id: i64) -> Result<DuckLakeStatistics> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let table = match self
                .read_optional_if_present(
                    caps.table_stats,
                    sqlx::query(
                        "SELECT record_count, file_size_bytes
                 FROM ducklake_table_stats WHERE table_id = $1",
                    )
                    .bind(table_id),
                )
                .await?
            {
                Some(row) => row
                    .map(|row| {
                        Ok::<_, sqlx::Error>(DuckLakeTableStatistics {
                            record_count: row.try_get(0)?,
                            file_size_bytes: row.try_get(1)?,
                        })
                    })
                    .transpose()?,
                None => None,
            };

            let columns = match self
                .read_all_if_present(
                    caps.table_column_stats,
                    sqlx::query(
                        "SELECT column_id, contains_null, min_value, max_value, contains_nan
                 FROM ducklake_table_column_stats WHERE table_id = $1",
                    )
                    .bind(table_id),
                )
                .await?
            {
                Some(rows) => rows
                    .into_iter()
                    .map(|row| {
                        Ok(DuckLakeTableColumnStatistics {
                            column_id: row.try_get(0)?,
                            contains_null: row.try_get(1)?,
                            min_value: row.try_get(2)?,
                            max_value: row.try_get(3)?,
                            contains_nan: row.try_get(4)?,
                            column_size_bytes: None,
                            bounds_are_exact: false,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
                None => Vec::new(),
            };

            let files = match self
                .read_all_if_present(
                    caps.file_column_stats,
                    sqlx::query(
                        "SELECT
                    stats.data_file_id,
                    stats.column_id,
                    stats.column_size_bytes,
                    stats.value_count,
                    stats.null_count,
                    stats.min_value,
                    stats.max_value,
                    stats.contains_nan
                 FROM ducklake_file_column_stats AS stats
                 INNER JOIN ducklake_data_file AS data
                    ON data.data_file_id = stats.data_file_id
                    AND data.table_id = stats.table_id
                 WHERE stats.table_id = $1
                   AND $2 >= data.begin_snapshot
                   AND ($3 < data.end_snapshot OR data.end_snapshot IS NULL)",
                    )
                    .bind(table_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?
            {
                Some(rows) => rows
                    .into_iter()
                    .map(|row| {
                        Ok(DuckLakeFileColumnStatistics {
                            data_file_id: row.try_get(0)?,
                            column_id: row.try_get(1)?,
                            column_size_bytes: row.try_get(2)?,
                            value_count: row.try_get(3)?,
                            null_count: row.try_get(4)?,
                            min_value: row.try_get(5)?,
                            max_value: row.try_get(6)?,
                            contains_nan: row.try_get(7)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
                None => Vec::new(),
            };

            Ok(DuckLakeStatistics {
                table,
                columns,
                files,
            })
        })
    }

    fn get_inlined_data(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
    ) -> Result<Vec<RecordBatch>> {
        Ok(self
            .scan_inlined_data(table_id, snapshot_id, columns, None)?
            .batches)
    }

    fn scan_inlined_data(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
        filter: Option<&crate::inlined_filter::InlinedFilter>,
    ) -> Result<crate::inlined_filter::InlinedDataScan> {
        Ok(self
            .scan_inlined_data_noting_absence(table_id, snapshot_id, columns, filter)?
            .scan)
    }

    fn scan_inlined_data_noting_absence(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
        filter: Option<&crate::inlined_filter::InlinedFilter>,
    ) -> Result<crate::inlined_filter::InlinedScanRead> {
        block_on(async {
            // No registry yet, so no inlined rows. Not an answer to keep: a
            // migration can add the registry, and a later commit inline rows.
            let caps = self.schema_capabilities().await?;
            if !caps.inlined_data_tables {
                return Ok(crate::inlined_filter::InlinedScanRead::default());
            }
            let ledger = caps.ledger();
            // The registry, then each inlined table's rows, all on one
            // connection.
            self.on_connection(async |connection| {
                scan_inlined_data_on(
                    connection,
                    ledger,
                    Some(self.catalog_id),
                    table_id,
                    snapshot_id,
                    columns,
                    filter,
                )
                .await
            })
            .await
        })
    }

    fn get_inlined_data_with_row_ids(
        &self,
        table_id: i64,
        snapshot_id: i64,
        columns: &[DuckLakeTableColumn],
    ) -> Result<Vec<DuckLakeInlinedData>> {
        let rows = self.read_inlined_rows_shaped(
            table_id,
            columns,
            InlinedRowSelection::VisibleAt(snapshot_id),
            None,
            InlinedReadShape::Mutation,
        )?;
        Ok(rows.into_iter().map(DuckLakeInlinedData::from).collect())
    }

    fn read_inlined_rows(
        &self,
        table_id: i64,
        columns: &[DuckLakeTableColumn],
        selection: InlinedRowSelection,
        filter: Option<&crate::inlined_filter::InlinedFilter>,
    ) -> Result<Vec<DuckLakeInlinedRows>> {
        self.read_inlined_rows_shaped(
            table_id,
            columns,
            selection,
            filter,
            InlinedReadShape::Changes,
        )
    }

    fn read_inlined_rows_page(
        &self,
        table_id: i64,
        columns: &[DuckLakeTableColumn],
        selection: InlinedRowSelection,
        filter: Option<&crate::inlined_filter::InlinedFilter>,
        after: Option<&InlinedRowsAfter>,
        limit: usize,
    ) -> Result<Vec<DuckLakeInlinedRows>> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            if !caps.inlined_data_tables {
                return Ok(Vec::new());
            }
            let ledger = caps.ledger();
            self.on_connection(async |connection| {
                read_inlined_rows_page_on(
                    connection,
                    ledger,
                    Some(self.catalog_id),
                    table_id,
                    columns,
                    selection,
                    filter,
                    after,
                    limit,
                )
                .await
            })
            .await
        })
    }

    fn get_inlined_file_deletes_between(
        &self,
        table_id: i64,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<InlinedFileDeleteChange>> {
        self.inlined_file_deletes(table_id, None, start_snapshot, end_snapshot)
    }

    fn get_inlined_file_deletes_of_files_between(
        &self,
        table_id: i64,
        data_file_ids: &[i64],
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<InlinedFileDeleteChange>> {
        if data_file_ids.is_empty() {
            return Ok(Vec::new());
        }
        self.inlined_file_deletes(table_id, Some(data_file_ids), start_snapshot, end_snapshot)
    }

    fn oldest_inlined_row_snapshot(&self, table_id: i64, snapshot_id: i64) -> Result<Option<i64>> {
        block_on(async {
            if !self.schema_capabilities().await?.inlined_data_tables {
                return Ok(None);
            }
            let ledger = self.schema_capabilities().await?.ledger();
            self.on_connection(async |connection| {
                let mut oldest: Option<i64> = None;
                for table in registered_inlined_tables_on(connection, table_id).await? {
                    let first = first_inlined_snapshot_on(connection, &table, snapshot_id).await?;
                    // As the flush, which skips a table whose schema version
                    // it cannot resolve.
                    if first.is_some()
                        && inlined_version_snapshot_on(connection, ledger, &table)
                            .await?
                            .is_some()
                    {
                        oldest = oldest.into_iter().chain(first).min();
                    }
                }
                Ok(oldest)
            })
            .await
        })
    }

    fn get_inlined_data_for_flush(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeInlinedFlushData>> {
        let tables = block_on(async {
            if !self.schema_capabilities().await?.inlined_data_tables {
                return Ok(Vec::new());
            }
            self.on_connection(async |connection| {
                registered_inlined_tables_on(connection, table_id).await
            })
            .await
        })?;
        let ledger = block_on(self.schema_capabilities())?.ledger();
        let mut flushed = Vec::new();
        for table in tables {
            let version = block_on(self.on_connection(async |connection| {
                if first_inlined_snapshot_on(connection, &table, snapshot_id)
                    .await?
                    .is_none()
                {
                    return Ok(None);
                }
                inlined_version_snapshot_on(connection, ledger, &table).await
            }))?;
            let Some(version) = version else {
                continue;
            };
            // Read with the connection released: the structure read takes it again.
            let columns = self.get_table_structure(table_id, version)?;
            let rows = block_on(self.on_connection(async |connection| {
                inlined_table_for_flush_on(
                    connection,
                    ledger,
                    table_id,
                    &table,
                    &columns,
                    snapshot_id,
                )
                .await
            }))?;
            if let Some(rows) = rows {
                flushed.push(DuckLakeInlinedFlushData {
                    rows,
                    columns,
                    columns_snapshot: version,
                });
            }
        }
        Ok(flushed)
    }

    fn get_inlined_file_deletes_for_flush(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeInlinedFileDeleteForFlush>> {
        let table = crate::metadata_provider::inlined_delete_table_name(table_id)?;
        block_on(async {
            if !self
                .inlined_deletion_table_exists(table_id, &table, snapshot_id)
                .await?
            {
                return Ok(Vec::new());
            }
            let read = self
                .on_connection_in_transaction(async |connection, in_transaction| {
                    inlined_file_deletes_for_flush_on(
                        connection,
                        in_transaction,
                        table_id,
                        snapshot_id,
                    )
                    .await
                })
                .await;
            self.inlined_deletion_tables.rows_or_forget(table_id, read)
        })
    }

    fn get_delete_file_begin_snapshot(&self, delete_file_id: i64) -> Result<Option<i64>> {
        block_on(self.on_connection(async |connection| {
            delete_file_begin_snapshot_on(connection, delete_file_id).await
        }))
    }

    fn get_partition_count_facts(
        &self,
        table_id: i64,
        snapshot_id: i64,
        partition_id: i64,
        partition_key_index: i32,
        values: &[String],
    ) -> Result<Option<crate::partition_counts::PartitionCountFacts>> {
        block_on(self.on_connection(async |connection| {
            partition_count_facts_on(
                connection,
                table_id,
                snapshot_id,
                partition_id,
                partition_key_index,
                values,
            )
            .await
        }))
    }

    fn get_inlined_deletes(
        &self,
        table_id: i64,
        snapshot_id: i64,
    ) -> Result<Vec<DuckLakeInlinedDelete>> {
        let table = crate::metadata_provider::inlined_delete_table_name(table_id)?;
        block_on(async {
            if !self
                .inlined_deletion_table_exists(table_id, &table, snapshot_id)
                .await?
            {
                return Ok(Vec::new());
            }
            // The name is built from the table id alone.
            let sql = format!(
                "SELECT file_id, row_id FROM \"{table}\"
                 WHERE begin_snapshot <= $1
                 ORDER BY file_id, row_id"
            );
            let rows = match self
                .read_all_if_present(true, sqlx::query(AssertSqlSafe(sql)).bind(snapshot_id))
                .await
            {
                Ok(Some(rows)) => rows,
                // The table was seen, and is gone: expire dropped it with a
                // table no surviving snapshot sees, or its catalog was dropped
                // (see `InlinedDeletionTable`). A missing table holds no
                // deletions to apply, or, inside a transaction, fails the read
                // (see `missing_table_as_none`). Either way the memo forgets
                // it, so the next read asks again.
                result => {
                    self.inlined_deletion_tables.forget(table_id);
                    return result.map(|_| Vec::new());
                },
            };
            rows.into_iter()
                .map(|row| {
                    Ok(DuckLakeInlinedDelete {
                        data_file_id: row.try_get(0)?,
                        row_id: row.try_get(1)?,
                    })
                })
                .collect()
        })
    }

    fn get_schema_by_name(&self, name: &str, snapshot_id: i64) -> Result<Option<SchemaMetadata>> {
        block_on(async {
            let row = self
                .read_optional(
                    sqlx::query(
                        "SELECT s.schema_id, s.schema_name, s.path, s.path_is_relative
                 FROM ducklake_schema s
                 JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
                 WHERE m.catalog_id = $1
                   AND s.schema_name = $2
                   AND $3 >= s.begin_snapshot
                   AND ($4 < s.end_snapshot OR s.end_snapshot IS NULL)",
                    )
                    .bind(self.catalog_id)
                    .bind(name)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;

            match row {
                Some(r) => Ok(Some(SchemaMetadata {
                    schema_id: r.try_get(0)?,
                    schema_name: r.try_get(1)?,
                    path: r.try_get(2)?,
                    path_is_relative: r.try_get(3)?,
                })),
                None => Ok(None),
            }
        })
    }

    fn get_table_by_name(
        &self,
        schema_id: i64,
        name: &str,
        snapshot_id: i64,
    ) -> Result<Option<TableMetadata>> {
        // schema_id catalog-scoped by caller.
        block_on(async {
            let row = self
                .read_optional(
                    sqlx::query(
                        "SELECT table_id, table_name, path, path_is_relative
                 FROM ducklake_table
                 WHERE schema_id = $1
                   AND table_name = $2
                   AND $3 >= begin_snapshot
                   AND ($4 < end_snapshot OR end_snapshot IS NULL)",
                    )
                    .bind(schema_id)
                    .bind(name)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;

            match row {
                Some(r) => Ok(Some(TableMetadata {
                    table_id: r.try_get(0)?,
                    table_name: r.try_get(1)?,
                    path: r.try_get(2)?,
                    path_is_relative: r.try_get(3)?,
                })),
                None => Ok(None),
            }
        })
    }

    fn get_view_by_name(
        &self,
        schema_id: i64,
        name: &str,
        snapshot_id: i64,
    ) -> Result<Option<ViewMetadata>> {
        block_on(async {
            if !self.schema_capabilities().await?.views {
                return Ok(None);
            }
            let row = self.read_optional(sqlx::query(
                "SELECT view_id, schema_id, begin_snapshot, view_name, dialect, sql, column_aliases
                 FROM ducklake_view
                 WHERE schema_id = $1
                   AND view_name = $2
                   AND $3 >= begin_snapshot
                   AND ($4 < end_snapshot OR end_snapshot IS NULL)",
            )
            .bind(schema_id)
            .bind(name)
            .bind(snapshot_id)
            .bind(snapshot_id))
            .await?;

            row.map(|row| decode_view(&row)).transpose()
        })
    }

    fn table_exists(&self, schema_id: i64, name: &str, snapshot_id: i64) -> Result<bool> {
        block_on(async {
            let row = self
                .read_one(
                    sqlx::query(
                        "SELECT EXISTS(
                    SELECT 1 FROM ducklake_table
                    WHERE schema_id = $1
                      AND table_name = $2
                      AND $3 >= begin_snapshot
                      AND ($4 < end_snapshot OR end_snapshot IS NULL)
                 )",
                    )
                    .bind(schema_id)
                    .bind(name)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;
            Ok(row.try_get(0)?)
        })
    }

    fn get_tags(&self, target: TagTarget, snapshot_id: i64) -> Result<Vec<DuckLakeTag>> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let result = match target {
                TagTarget::Object {
                    object_type,
                    object_id,
                } => self.read_all_if_present(caps.tags, sqlx::query(
                    "SELECT begin_snapshot, end_snapshot, key, value FROM ducklake_catalog_tag
                     WHERE catalog_id = $1 AND object_type = $2 AND object_id = $3
                       AND $4 >= begin_snapshot
                       AND ($5 < end_snapshot OR end_snapshot IS NULL)
                     ORDER BY key",
                )
                .bind(self.catalog_id)
                .bind(object_type.as_str())
                .bind(object_id)
                .bind(snapshot_id)
                .bind(snapshot_id))
                .await?,
                TagTarget::Column {
                    table_id,
                    column_id,
                } => self.read_all_if_present(caps.column_tags, sqlx::query(
                    "SELECT begin_snapshot, end_snapshot, key, value FROM ducklake_catalog_column_tag
                     WHERE catalog_id = $1 AND table_id = $2 AND column_id = $3
                       AND $4 >= begin_snapshot
                       AND ($5 < end_snapshot OR end_snapshot IS NULL)
                     ORDER BY key",
                )
                .bind(self.catalog_id)
                .bind(table_id)
                .bind(column_id)
                .bind(snapshot_id)
                .bind(snapshot_id))
                .await?,
            };
            let rows = match result {
                Some(rows) => rows,
                None => return Ok(Vec::new()),
            };
            rows.into_iter()
                .map(|row| {
                    Ok(DuckLakeTag {
                        begin_snapshot: row.try_get(0)?,
                        end_snapshot: row.try_get(1)?,
                        key: row.try_get(2)?,
                        value: row.try_get(3)?,
                    })
                })
                .collect()
        })
    }

    fn get_view_id_by_name(
        &self,
        schema_id: i64,
        name: &str,
        snapshot_id: i64,
    ) -> Result<Option<i64>> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let result = self
                .read_optional_if_present(
                    caps.views,
                    sqlx::query(
                        "SELECT v.view_id FROM ducklake_view v
                 JOIN ducklake_catalog_schema_map m ON m.schema_id = v.schema_id
                 WHERE m.catalog_id = $1 AND v.schema_id = $2 AND v.view_name = $3
                   AND $4 >= v.begin_snapshot
                   AND ($5 < v.end_snapshot OR v.end_snapshot IS NULL)",
                    )
                    .bind(self.catalog_id)
                    .bind(schema_id)
                    .bind(name)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;
            match result.flatten() {
                Some(row) => Ok(Some(row.try_get(0)?)),
                None => Ok(None),
            }
        })
    }

    fn list_all_tables(&self, snapshot_id: i64) -> Result<Vec<TableWithSchema>> {
        block_on(async {
            let rows = self
                .read_all(
                    sqlx::query(
                        "SELECT s.schema_name, t.table_id, t.table_name, t.path, t.path_is_relative
                 FROM ducklake_schema s
                 JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
                 JOIN ducklake_table t ON s.schema_id = t.schema_id
                 WHERE m.catalog_id = $1
                   AND $2 >= s.begin_snapshot
                   AND ($3 < s.end_snapshot OR s.end_snapshot IS NULL)
                   AND $4 >= t.begin_snapshot
                   AND ($5 < t.end_snapshot OR t.end_snapshot IS NULL)
                 ORDER BY s.schema_name, t.table_name",
                    )
                    .bind(self.catalog_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;

            rows.into_iter()
                .map(|row| {
                    let schema_name: String = row.try_get(0)?;
                    let table = TableMetadata {
                        table_id: row.try_get(1)?,
                        table_name: row.try_get(2)?,
                        path: row.try_get(3)?,
                        path_is_relative: row.try_get(4)?,
                    };
                    Ok(TableWithSchema {
                        schema_name,
                        table,
                    })
                })
                .collect()
        })
    }

    fn list_all_views(&self, snapshot_id: i64) -> Result<Vec<ViewWithSchema>> {
        block_on(async {
            if !self.schema_capabilities().await?.views {
                return Ok(Vec::new());
            }
            let rows = self.read_all(sqlx::query(
                "SELECT s.schema_name, v.view_id, v.schema_id, v.begin_snapshot, v.view_name,
                        v.dialect, v.sql, v.column_aliases
                 FROM ducklake_schema s
                 JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
                 JOIN ducklake_view v ON s.schema_id = v.schema_id
                 WHERE m.catalog_id = $1
                   AND $2 >= s.begin_snapshot
                   AND ($2 < s.end_snapshot OR s.end_snapshot IS NULL)
                   AND $2 >= v.begin_snapshot
                   AND ($2 < v.end_snapshot OR v.end_snapshot IS NULL)
                 ORDER BY s.schema_name, v.view_name",
            )
            .bind(self.catalog_id)
            .bind(snapshot_id))
            .await?;
            rows.into_iter()
                .map(|row| {
                    Ok(ViewWithSchema {
                        schema_name: row.try_get(0)?,
                        view: ViewMetadata {
                            view_id: row.try_get(1)?,
                            schema_id: row.try_get(2)?,
                            begin_snapshot: row.try_get(3)?,
                            view_name: row.try_get(4)?,
                            dialect: row.try_get(5)?,
                            sql: row.try_get(6)?,
                            column_aliases: row.try_get(7)?,
                        },
                    })
                })
                .collect()
        })
    }

    fn list_all_columns(&self, snapshot_id: i64) -> Result<Vec<ColumnWithTable>> {
        // Note: unlike the single-catalog PostgresMetadataProvider, this filters
        // columns by snapshot range as well — needed for multicatalog because we
        // accumulate column history across catalogs and would otherwise return
        // ended columns alongside current ones.
        block_on(async {
            let rows = self.read_all(sqlx::query(
                "SELECT s.schema_name, t.table_name, t.table_id, c.column_id, c.column_name, c.column_type,
                        c.nulls_allowed, c.parent_column, c.initial_default, c.default_value,
                        c.default_value_type, c.default_value_dialect
                 FROM ducklake_schema s
                 JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
                 JOIN ducklake_table t ON s.schema_id = t.schema_id
                 JOIN ducklake_column c ON t.table_id = c.table_id
                 WHERE m.catalog_id = $1
                   AND $2 >= s.begin_snapshot
                   AND ($3 < s.end_snapshot OR s.end_snapshot IS NULL)
                   AND $4 >= t.begin_snapshot
                   AND ($5 < t.end_snapshot OR t.end_snapshot IS NULL)
                   AND $6 >= c.begin_snapshot
                   AND ($7 < c.end_snapshot OR c.end_snapshot IS NULL)
                 ORDER BY s.schema_name, t.table_name, c.column_order",
            )
            .bind(self.catalog_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id)
            .bind(snapshot_id))
            .await?;

            let raw: Result<Vec<(ColumnWithTable, Option<i64>)>> = rows
                .into_iter()
                .map(|row| {
                    let schema_name: String = row.try_get(0)?;
                    let table_name: String = row.try_get(1)?;
                    let table_id: i64 = row.try_get(2)?;
                    let nulls_allowed: Option<bool> = row.try_get(6)?;
                    let parent_column: Option<i64> = row.try_get(7)?;
                    let column = DuckLakeTableColumn::new(
                        row.try_get(3)?,
                        row.try_get(4)?,
                        row.try_get(5)?,
                        nulls_allowed.unwrap_or(true),
                    )
                    .with_defaults(
                        row.try_get(8)?,
                        row.try_get(9)?,
                        row.try_get(10)?,
                        row.try_get(11)?,
                    );
                    Ok((
                        ColumnWithTable {
                            schema_name,
                            table_name,
                            table_id,
                            column,
                        },
                        parent_column,
                    ))
                })
                .collect();
            reconstruct_columns_with_table(raw?)
        })
    }

    fn list_all_object_tags(&self, snapshot_id: i64) -> Result<Vec<ObjectTag>> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let result = self
                .read_all_if_present(
                    caps.tags,
                    sqlx::query(
                        "SELECT object_type, object_id, begin_snapshot, end_snapshot, key, value
                 FROM ducklake_catalog_tag
                 WHERE catalog_id = $1 AND $2 >= begin_snapshot
                   AND ($3 < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY object_type, object_id, key",
                    )
                    .bind(self.catalog_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;
            let rows = match result {
                Some(rows) => rows,
                None => return Ok(Vec::new()),
            };
            rows.into_iter()
                .map(|row| {
                    let object_type = match row.try_get::<String, _>(0)?.as_str() {
                        "schema" => TagObjectType::Schema,
                        "table" => TagObjectType::Table,
                        "view" => TagObjectType::View,
                        value => {
                            return Err(crate::DuckLakeError::InvalidConfig(format!(
                                "invalid DuckLake tag object type: {value}"
                            )));
                        },
                    };
                    Ok(ObjectTag {
                        object_type: Some(object_type),
                        object_id: row.try_get(1)?,
                        tag: DuckLakeTag {
                            begin_snapshot: row.try_get(2)?,
                            end_snapshot: row.try_get(3)?,
                            key: row.try_get(4)?,
                            value: row.try_get(5)?,
                        },
                    })
                })
                .collect()
        })
    }

    fn list_all_column_tags(&self, snapshot_id: i64) -> Result<Vec<ColumnTag>> {
        block_on(async {
            let caps = self.schema_capabilities().await?;
            let result = self
                .read_all_if_present(
                    caps.column_tags,
                    sqlx::query(
                        "SELECT table_id, column_id, begin_snapshot, end_snapshot, key, value
                 FROM ducklake_catalog_column_tag
                 WHERE catalog_id = $1 AND $2 >= begin_snapshot
                   AND ($3 < end_snapshot OR end_snapshot IS NULL)
                 ORDER BY table_id, column_id, key",
                    )
                    .bind(self.catalog_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;
            let rows = match result {
                Some(rows) => rows,
                None => return Ok(Vec::new()),
            };
            rows.into_iter()
                .map(|row| {
                    Ok(ColumnTag {
                        table_id: row.try_get(0)?,
                        column_id: row.try_get(1)?,
                        tag: DuckLakeTag {
                            begin_snapshot: row.try_get(2)?,
                            end_snapshot: row.try_get(3)?,
                            key: row.try_get(4)?,
                            value: row.try_get(5)?,
                        },
                    })
                })
                .collect()
        })
    }

    fn list_all_files(&self, snapshot_id: i64) -> Result<Vec<FileWithTable>> {
        block_on(async {
            let rows = self
                .read_all(
                    sqlx::query(
                        "SELECT
                    s.schema_name,
                    t.table_name,
                    data.data_file_id,
                    data.path AS data_file_path,
                    data.path_is_relative AS data_path_is_relative,
                    data.file_size_bytes AS data_file_size,
                    data.footer_size AS data_footer_size,
                    data.encryption_key AS data_encryption_key,
                    del.delete_file_id,
                    del.path AS delete_file_path,
                    del.path_is_relative AS delete_path_is_relative,
                    del.file_size_bytes AS delete_file_size,
                    del.footer_size AS delete_footer_size,
                    del.encryption_key AS delete_encryption_key,
                    del.delete_count
                FROM ducklake_schema s
                JOIN ducklake_catalog_schema_map m ON m.schema_id = s.schema_id
                JOIN ducklake_table t ON s.schema_id = t.schema_id
                JOIN ducklake_data_file data ON t.table_id = data.table_id
                LEFT JOIN ducklake_delete_file del
                    ON data.data_file_id = del.data_file_id
                    AND del.table_id = t.table_id
                    AND $1 >= del.begin_snapshot
                    AND ($2 < del.end_snapshot OR del.end_snapshot IS NULL)
                WHERE m.catalog_id = $3
                  AND $4 >= s.begin_snapshot
                  AND ($5 < s.end_snapshot OR s.end_snapshot IS NULL)
                  AND $6 >= t.begin_snapshot
                  AND ($7 < t.end_snapshot OR t.end_snapshot IS NULL)
                  AND $8 >= data.begin_snapshot
                  AND ($9 < data.end_snapshot OR data.end_snapshot IS NULL)
                ORDER BY s.schema_name, t.table_name, data.path",
                    )
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .bind(self.catalog_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id)
                    .bind(snapshot_id),
                )
                .await?;

            rows.into_iter()
                .map(|row| {
                    let data_file = DuckLakeFileData {
                        path: row.try_get(3)?,
                        path_is_relative: row.try_get(4)?,
                        file_size_bytes: row.try_get(5)?,
                        footer_size: row.try_get(6)?,
                        encryption_key: row.try_get(7)?,
                        mapping_id: None,
                    };
                    let delete_file = if row.try_get::<Option<i64>, _>(8)?.is_some() {
                        Some(DuckLakeFileData {
                            path: row.try_get(9)?,
                            path_is_relative: row.try_get(10)?,
                            file_size_bytes: row.try_get(11)?,
                            footer_size: row.try_get(12)?,
                            encryption_key: row.try_get(13)?,
                            mapping_id: None,
                        })
                    } else {
                        None
                    };
                    Ok(FileWithTable {
                        schema_name: row.try_get(0)?,
                        table_name: row.try_get(1)?,
                        file: DuckLakeTableFile {
                            data_file_id: row.try_get(2)?,
                            file: data_file,
                            delete_file_id: row.try_get(8)?,
                            delete_file,
                            row_id_start: None,
                            snapshot_id: None,
                            begin_snapshot: None,
                            schema_version: None,
                            partial_max: None,
                            max_row_count: row.try_get(14)?,
                            delete_count: None,
                            partition_id: None,
                            partition_values: Vec::new(),
                        },
                    })
                })
                .collect()
        })
    }

    fn get_data_files_added_between_snapshots(
        &self,
        table_id: i64,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<DataFileChange>> {
        // CDC inherits catalog via table_id. No additional scoping.
        block_on(async {
            // Older catalogs predate `partial_max`; degrade it to NULL there
            // (they cannot contain partial files), matching the probe pattern
            // used by the scan queries above.
            let pm = if self.schema_capabilities().await?.data_file_partial_max {
                "data.partial_max::bigint"
            } else {
                "NULL::bigint"
            };
            let rows = self
                .read_all(
                    sqlx::query(AssertSqlSafe(format!(
                        "SELECT
                    data.begin_snapshot,
                    data.path,
                    data.path_is_relative,
                    data.file_size_bytes,
                    data.footer_size,
                    data.encryption_key,
                    data.row_id_start,
                    {pm},
                    data.mapping_id,
                    data.data_file_id
                FROM ducklake_data_file AS data
                WHERE data.table_id = $1
                  AND data.begin_snapshot <= $3
                  AND (data.begin_snapshot >= $2
                       OR ({pm} IS NOT NULL AND {pm} >= $2))
                ORDER BY data.begin_snapshot"
                    )))
                    .bind(table_id)
                    .bind(start_snapshot)
                    .bind(end_snapshot),
                )
                .await?;

            rows.into_iter()
                .map(|row| {
                    Ok(DataFileChange {
                        begin_snapshot: row.try_get(0)?,
                        path: row.try_get(1)?,
                        path_is_relative: row.try_get(2)?,
                        file_size_bytes: row.try_get(3)?,
                        footer_size: row.try_get(4)?,
                        encryption_key: row.try_get(5)?,
                        row_id_start: row.try_get(6)?,
                        partial_max: row.try_get(7)?,
                        mapping_id: row.try_get(8)?,
                        data_file_id: row.try_get(9)?,
                    })
                })
                .collect()
        })
    }

    fn get_delete_files_added_between_snapshots(
        &self,
        table_id: i64,
        start_snapshot: i64,
        end_snapshot: i64,
    ) -> Result<Vec<DeleteFileChange>> {
        // Same shape as the single-catalog PostgresMetadataProvider — inherits
        // catalog via table_id.
        block_on(async {
            // `current_delete` takes every delete file that begins by the
            // window's end, as official does: one that records each row's
            // deleting snapshot (a flush's, dated at the earliest of them) can
            // hold in-window deletions though it begins before the window. The
            // feed windows its rows per row; a delete file without that column
            // adds nothing before its own begin_snapshot.
            let rows = self
                .read_all(
                    sqlx::query(
                        r#"
WITH current_delete AS (
    SELECT
        ddf.data_file_id,
        ddf.begin_snapshot,
        ddf.path,
        ddf.path_is_relative,
        ddf.file_size_bytes,
        ddf.footer_size,
        ddf.encryption_key
    FROM ducklake_delete_file ddf
    WHERE ddf.table_id = $1
      AND ddf.begin_snapshot <= $3
),
data_files AS (
    SELECT df.*
    FROM ducklake_data_file df
    WHERE df.table_id = $1
)
SELECT
    data.path, data.path_is_relative, data.file_size_bytes, data.footer_size,
    data.row_id_start, data.record_count, data.mapping_id,
    current_delete.path, current_delete.path_is_relative,
    current_delete.file_size_bytes, current_delete.footer_size,
    prev.path, prev.path_is_relative, prev.file_size_bytes, prev.footer_size,
    current_delete.begin_snapshot, current_delete.data_file_id
FROM current_delete
JOIN data_files data USING (data_file_id)
LEFT JOIN LATERAL (
    SELECT ddf.path, ddf.path_is_relative, ddf.file_size_bytes, ddf.footer_size
    FROM ducklake_delete_file ddf
    WHERE ddf.table_id = $1
      AND ddf.data_file_id = current_delete.data_file_id
      AND ddf.begin_snapshot < current_delete.begin_snapshot
    ORDER BY ddf.begin_snapshot DESC
    LIMIT 1
) prev ON true
UNION ALL
SELECT
    data.path, data.path_is_relative, data.file_size_bytes, data.footer_size,
    data.row_id_start, data.record_count, data.mapping_id,
    NULL::VARCHAR, NULL::BOOLEAN, NULL::BIGINT, NULL::BIGINT,
    prev.path, prev.path_is_relative, prev.file_size_bytes, prev.footer_size,
    data.end_snapshot, data.data_file_id
FROM ducklake_data_file data
LEFT JOIN LATERAL (
    SELECT ddf.path, ddf.path_is_relative, ddf.file_size_bytes, ddf.footer_size
    FROM ducklake_delete_file ddf
    WHERE ddf.table_id = $1
      AND ddf.data_file_id = data.data_file_id
      AND ddf.begin_snapshot <= data.end_snapshot
    ORDER BY ddf.begin_snapshot DESC
    LIMIT 1
) prev ON true
WHERE data.table_id = $1
  AND data.end_snapshot >= $2
  AND data.end_snapshot <= $3
"#,
                    )
                    .bind(table_id)
                    .bind(start_snapshot)
                    .bind(end_snapshot),
                )
                .await?;

            rows.into_iter()
                .map(|row| {
                    Ok(DeleteFileChange {
                        data_file_id: row.try_get(16)?,
                        data_file_path: row.try_get(0)?,
                        data_file_path_is_relative: row.try_get(1)?,
                        data_file_size_bytes: row.try_get(2)?,
                        data_file_footer_size: row.try_get(3)?,
                        data_row_id_start: row.try_get(4)?,
                        data_record_count: row.try_get(5)?,
                        data_mapping_id: row.try_get(6)?,
                        current_delete_path: row.try_get(7)?,
                        current_delete_path_is_relative: row.try_get(8)?,
                        current_delete_file_size_bytes: row.try_get(9)?,
                        current_delete_footer_size: row.try_get(10)?,
                        previous_delete_path: row.try_get(11)?,
                        previous_delete_path_is_relative: row.try_get(12)?,
                        previous_delete_file_size_bytes: row.try_get(13)?,
                        previous_delete_footer_size: row.try_get(14)?,
                        snapshot_id: row.try_get(15)?,
                    })
                })
                .collect()
        })
    }
}

/// Whether `ducklake_catalog` has the `data_path` column.
const CATALOG_HAS_DATA_PATH: &str = "SELECT EXISTS (
     SELECT 1 FROM pg_attribute
     WHERE attrelid = 'ducklake_catalog'::regclass
       AND attname = 'data_path'
       AND NOT attisdropped
 )";

pub(crate) async fn catalog_has_data_path(pool: &PgPool) -> Result<bool> {
    Ok(sqlx::query_scalar(CATALOG_HAS_DATA_PATH)
        .fetch_one(pool)
        .await?)
}
