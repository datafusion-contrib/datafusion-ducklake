//! Error types for the DuckLake DataFusion extension

use std::fmt;

use thiserror::Error;

/// The data-write mode that attempted an unsupported column type change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeChangeWriteMode {
    /// Drop existing data and replace with new data.
    Replace,
    /// Keep existing data and append new records.
    Append,
}

impl fmt::Display for TypeChangeWriteMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TypeChangeWriteMode::Replace => write!(f, "Replace"),
            TypeChangeWriteMode::Append => write!(f, "Append"),
        }
    }
}

/// The operation that attempted an unsupported column type change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeChangeOperation {
    /// Explicit metadata-only schema evolution through `promote_column_type`.
    PromoteColumnType,
    /// A data write tried to change the type of an existing same-name column.
    DataWrite {
        mode: TypeChangeWriteMode,
    },
}

impl fmt::Display for TypeChangeOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TypeChangeOperation::PromoteColumnType => write!(f, "promote_column_type"),
            TypeChangeOperation::DataWrite {
                mode,
            } => write!(f, "{mode} data write"),
        }
    }
}

/// Error type for DuckLake operations
#[derive(Error, Debug)]
pub enum DuckLakeError {
    /// Error from DataFusion
    #[error("DataFusion error: {0}")]
    DataFusion(#[from] datafusion::error::DataFusionError),

    /// Error from Arrow
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),

    /// DuckDB error
    #[cfg(feature = "metadata-duckdb")]
    #[error("DuckDB error: {0}")]
    DuckDb(#[from] duckdb::Error),

    /// sqlx database error (for PostgreSQL/MySQL/SQLite metadata providers)
    #[cfg(any(
        feature = "metadata-postgres",
        feature = "metadata-mysql",
        feature = "metadata-sqlite"
    ))]
    #[error("Database error: {0}")]
    Sqlx(#[from] sqlx::Error),

    /// The `COMMIT` of a metadata transaction failed on a PostgreSQL or MySQL
    /// catalog, so whether it took effect is unknown: the server may have
    /// committed it before the connection failed. Raised by the commits that
    /// register data files and by `commit_multi_table`; any other error from
    /// those means nothing was committed. Read the catalog before retrying.
    #[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql"))]
    #[error("Commit outcome unknown: {0}")]
    CommitOutcomeUnknown(#[source] sqlx::Error),

    /// A PostgreSQL metadata writer's commit guard refused a commit, so its
    /// transaction was rolled back and nothing was committed. The source is the
    /// error the guard returned; see
    /// [`PostgresCommitGuard`](crate::metadata_writer_postgres::PostgresCommitGuard).
    #[cfg(feature = "write-postgres")]
    #[error("Commit refused: {0}")]
    CommitRefused(#[source] crate::metadata_writer_postgres::CommitGuardError),

    /// Catalog not found
    #[error("Catalog not found: {0}")]
    CatalogNotFound(String),

    /// Schema not found
    #[error("Schema not found: {0}")]
    SchemaNotFound(String),

    /// Table not found
    #[error("Table not found: {0}")]
    TableNotFound(String),

    /// Invalid snapshot
    #[error("Invalid snapshot: {0}")]
    InvalidSnapshot(String),

    /// Invalid catalog configuration
    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    /// A write or promotion tried to change an existing column to a type that
    /// DuckLake cannot adopt through metadata-only schema evolution.
    #[error(
        "Unsupported type change during {operation}: column '{column}' from '{from}' to '{to}'"
    )]
    UnsupportedTypeChange {
        operation: TypeChangeOperation,
        column: String,
        from: String,
        to: String,
    },

    /// A write put a NULL into a top-level column the catalog records as
    /// `NOT NULL`. Nothing was committed.
    ///
    /// The message keeps the wording of the configuration error this was
    /// raised as before it had a variant of its own.
    #[error("Invalid configuration: NOT NULL constraint failed: {column}")]
    NotNullViolation {
        column: String,
    },

    /// An append added a top-level column that is not nullable. Rows already
    /// in the table have no value for it, so a new column must allow NULL.
    /// Nothing was committed.
    ///
    /// The message keeps the wording of the configuration error this was
    /// raised as before it had a variant of its own.
    #[error(
        "Invalid configuration: Schema evolution error: new column '{column}' must be nullable. Adding non-nullable columns is not allowed."
    )]
    NonNullableColumnAdded {
        column: String,
    },

    /// Unsupported DuckLake type
    #[error("Unsupported DuckLake type: {0}")]
    UnsupportedType(String),

    /// Unsupported feature
    #[error("Unsupported feature: {0}")]
    Unsupported(String),

    /// ObjectStore error
    #[error("ObjectStore error: {0}")]
    ObjectStore(#[from] object_store::Error),

    /// IO error
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// Parquet error
    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),

    /// The catalog was created by an earlier release of this crate, or at an
    /// older layout version than this release writes. The message names the
    /// `migrate` function that brings it up to date; opening never migrates on
    /// its own.
    #[error("Migration required: {0}")]
    MigrationRequired(String),

    /// A concurrent write conflict detected at commit time: another writer
    /// published a newer generation of the table since this write began. The
    /// loser aborts (DuckLake-style optimistic concurrency) rather than silently
    /// unioning or clobbering the concurrent commit. Callers may retry.
    #[error("Write conflict: {0}")]
    Conflict(String),

    /// Generic error
    #[error("Internal error: {0}")]
    Internal(String),
}

impl From<DuckLakeError> for datafusion::error::DataFusionError {
    fn from(err: DuckLakeError) -> Self {
        match err {
            // If it's already a DataFusion error, unwrap it
            DuckLakeError::DataFusion(e) => e,
            // For all other errors, wrap them as External
            other => datafusion::error::DataFusionError::External(Box::new(other)),
        }
    }
}
