//! The layout version of a catalog this crate writes, and what a writer or a
//! reader may do with the catalog it opens.
//!
//! A catalog this crate creates records its layout version in
//! `ducklake_metadata` under [`LAYOUT_VERSION_KEY`]
//! ([`MULTICATALOG_LAYOUT_VERSION_KEY`] for the PostgreSQL multicatalog
//! layout). Opening a writer reads those rows and official DuckDB's `version`
//! row, and runs no DDL on a current catalog. The read names no other column,
//! so it works on catalogs from before `ducklake_metadata` had a `scope`
//! column.
//!
//! - **Older or unrecorded layout version:** refused by writers until the
//!   caller runs the writer's `migrate` function. Migration is never automatic,
//!   as in official DuckDB without `AUTOMATIC_MIGRATION`.
//! - **Newer layout version:** read and written as it is when its minimum
//!   version ([`MIN_VERSION_KEY`], or [`MULTICATALOG_MIN_VERSION_KEY`]) is at
//!   most this release's layout version, refused otherwise. `migrate` leaves it
//!   alone.
//! - **Created by official DuckDB** (a `version` row and no crate layout
//!   version): refused by writers, and never changed. The crate's layout
//!   version is its own, not official's `version`.
//!
//! A read provider checks once, before its first catalog read, as official
//! checks once per `ATTACH`, and refuses only a catalog whose minimum version
//! is above this release's. An open provider or writer is not checked again, so
//! a release that raises the minimum version needs older releases stopped
//! before it migrates.
//!
//! A PostgreSQL multicatalog store has one shape, DuckLake 1.1's, which it
//! records under official's `version` key for the shared writer code to read;
//! official still cannot attach it. Its migration is several transactions, so
//! a multicatalog read provider also refuses a store below this release's
//! layout version, which may be partly converted.

use crate::{DuckLakeError, Result};

/// The `ducklake_metadata` key holding the layout version of a single-catalog
/// layout this crate created.
pub const LAYOUT_VERSION_KEY: &str = "datafusion_ducklake_version";

/// The `ducklake_metadata` key holding the layout version of a PostgreSQL
/// multicatalog store.
pub const MULTICATALOG_LAYOUT_VERSION_KEY: &str = "datafusion_ducklake_multicatalog_version";

/// The single-catalog layout version this release writes. Version 2 adds the
/// PostgreSQL file-statistics indexes `(table_id, column_id)` and
/// `(table_id, data_file_id, column_id)` (#403). Version 3:
///
/// - declares the inlined `timestamptz` columns of a DuckDB-file catalog
///   `TIMESTAMPTZ`;
/// - declares `ducklake_snapshot.snapshot_time` and
///   `ducklake_files_scheduled_for_deletion.schedule_start` as official does
///   (`TIMESTAMPTZ` on DuckDB and PostgreSQL, `VARCHAR` holding a UTC offset
///   on SQLite);
/// - drops the `UNIQUE (table_id, begin_snapshot)` constraint of
///   `ducklake_schema_versions`, which official's table does not have;
/// - recomputes the table statistics of inlined rows.
///
/// Version 4 adds the `ducklake_delete_file (data_file_id)` index, on every
/// backend but DuckDB, whose `ALTER TABLE` refuses most changes to a table with
/// an index. It also records in `ducklake_schema_versions` the schema version
/// of an inlined data table that a release before DuckLake 1.1 support did not
/// record. An older release can ignore both, so they leave [`MIN_VERSION`].
///
/// A release at version 2 declares an inlined `timestamptz` column
/// `TIMESTAMP`, and writes and compares the two time columns without an
/// offset, so [`MIN_VERSION`] is 3.
pub const LAYOUT_VERSION: u64 = 4;

/// The multicatalog layout version this release writes. Version 2 adds the
/// `(table_id, column_id)` file-statistics index (#403). Version 3 gives the
/// store the DuckLake 1.1 shape, recorded as [`DUCKLAKE_FORMAT`] under
/// [`DUCKLAKE_FORMAT_KEY`]:
///
/// - the columns and the view column tag table DuckLake 1.1 adds, the table
///   as `ducklake_catalog_view_column_tag`;
/// - inlined data tables whose system columns are named `_ducklake_row_id`,
///   `_ducklake_begin_snapshot` and `_ducklake_end_snapshot`;
/// - `ducklake_snapshot.snapshot_time` declared `TIMESTAMPTZ`;
/// - no `UNIQUE (table_id, begin_snapshot)` constraint on
///   `ducklake_schema_versions`;
/// - `ducklake_snapshot.next_file_id`, each snapshot's data file id
///   watermark.
///
/// Version 4 adds the `ducklake_delete_file (data_file_id)` index, and records
/// the schema versions of inlined data tables as [`LAYOUT_VERSION`] 4 does. An
/// older release can ignore both.
///
/// A release at version 2 expires snapshots by comparing `snapshot_time` with
/// a cutoff that has no offset, which PostgreSQL then reads in the session's
/// time zone, and cannot list a `TIMESTAMPTZ` snapshot time, so
/// [`MULTICATALOG_MIN_VERSION`] is 3. Release 0.9.0 and earlier check no
/// version: they name the inlined system columns `row_id`, `begin_snapshot`
/// and `end_snapshot`, and must be stopped before the store is migrated.
pub const MULTICATALOG_LAYOUT_VERSION: u64 = 4;

/// The `ducklake_metadata` key under which official DuckDB records a
/// catalog's DuckLake format. The format is not the layout version: a catalog
/// this crate created keeps its format until
/// `migrate_to_ducklake_format` converts it, whatever its layout version.
pub const DUCKLAKE_FORMAT_KEY: &str = "version";

/// The DuckLake format of a catalog this release creates, recorded under
/// [`DUCKLAKE_FORMAT_KEY`].
pub const DUCKLAKE_FORMAT: &str = "1.1";

/// The DuckLake formats this release writes. A single-catalog writer keeps the
/// format a catalog records, as official DuckDB does, and treats a catalog
/// that records none as `1.0`, as official does.
pub const WRITABLE_DUCKLAKE_FORMATS: [&str; 2] = ["1.0", DUCKLAKE_FORMAT];

/// A DuckLake format this release creates a catalog in: one of
/// [`WRITABLE_DUCKLAKE_FORMATS`]. Official DuckDB creates a catalog in its
/// latest format unless `DUCKLAKE_VERSION` on `ATTACH` names an older one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DuckLakeFormat {
    /// DuckLake `1.0`.
    V1_0,
    /// DuckLake `1.1`, which is [`DUCKLAKE_FORMAT`].
    #[default]
    V1_1,
}

impl DuckLakeFormat {
    /// The value a catalog of this format records under
    /// [`DUCKLAKE_FORMAT_KEY`].
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1_0 => "1.0",
            Self::V1_1 => DUCKLAKE_FORMAT,
        }
    }
}

impl std::fmt::Display for DuckLakeFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The `ducklake_metadata` key holding the oldest single-catalog layout
/// version whose release may still read and write the catalog.
pub const MIN_VERSION_KEY: &str = "datafusion_ducklake_min_version";

/// The `ducklake_metadata` key holding the oldest multicatalog layout version
/// whose release may still read and write the store.
pub const MULTICATALOG_MIN_VERSION_KEY: &str = "datafusion_ducklake_multicatalog_min_version";

/// The oldest single-catalog layout version whose release may read and write a
/// catalog at [`LAYOUT_VERSION`]. Raise it to [`LAYOUT_VERSION`] only when a
/// release at an older version would read, write or clean up the new layout
/// wrongly: by leaving a new required column unset, by missing rows that a
/// new place records, or by deleting files that only a new table references.
/// An addition older releases can ignore, such as an index or a nullable
/// column whose NULL keeps the old meaning, raises [`LAYOUT_VERSION`] alone,
/// so a rolling deploy or a rollback across it keeps working. It never goes
/// down: a later release keeps the minimum of every release before it, or
/// raises it.
///
/// An older release checks it when it opens a provider or a writer, not on
/// every statement, so stop the older releases before migrating to a release
/// that raises it.
pub const MIN_VERSION: u64 = 3;

/// The oldest multicatalog layout version whose release may write a store at
/// [`MULTICATALOG_LAYOUT_VERSION`]; see [`MIN_VERSION`].
pub const MULTICATALOG_MIN_VERSION: u64 = 3;

/// A layout this crate writes, and the one a database might hold instead.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Layout {
    /// The `ducklake_metadata` key of this layout's version.
    pub(crate) key: &'static str,
    /// The version this release writes.
    pub(crate) current: u64,
    /// The `ducklake_metadata` key of this layout's minimum version.
    pub(crate) min_key: &'static str,
    /// The minimum version this release records with [`Self::current`].
    pub(crate) min_version: u64,
    /// The key of the other layout's version, which this layout refuses.
    pub(crate) other_key: &'static str,
    /// The name of the other layout, for the refusal.
    pub(crate) other_name: &'static str,
}

/// The single-catalog layouts (DuckDB, SQLite, MySQL, PostgreSQL).
pub(crate) const SINGLE_CATALOG: Layout = Layout {
    key: LAYOUT_VERSION_KEY,
    current: LAYOUT_VERSION,
    min_key: MIN_VERSION_KEY,
    min_version: MIN_VERSION,
    other_key: MULTICATALOG_LAYOUT_VERSION_KEY,
    other_name: "a PostgreSQL multicatalog store",
};

/// The PostgreSQL multicatalog layout.
#[cfg_attr(not(feature = "metadata-postgres"), allow(dead_code))]
pub(crate) const MULTICATALOG: Layout = Layout {
    key: MULTICATALOG_LAYOUT_VERSION_KEY,
    current: MULTICATALOG_LAYOUT_VERSION,
    min_key: MULTICATALOG_MIN_VERSION_KEY,
    min_version: MULTICATALOG_MIN_VERSION,
    other_key: LAYOUT_VERSION_KEY,
    other_name: "a single-catalog DuckLake catalog",
};

impl Layout {
    /// The `ducklake_metadata` keys a writer or reader of this layout reads on
    /// open, as a SQL list.
    pub(crate) fn sql_keys(&self) -> String {
        format!(
            "('version', '{}', '{}', '{}')",
            self.key, self.min_key, self.other_key
        )
    }

    /// The catalog-wide `ducklake_metadata` rows that record this release's
    /// layout, as `(key, value)`. A migration replaces both in the transaction
    /// that records them.
    pub(crate) fn stamp(&self) -> [(&'static str, String); 2] {
        [(self.key, self.current.to_string()), (self.min_key, self.min_version.to_string())]
    }
}

/// What a writer or reader finds when it opens a database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CatalogState {
    /// No catalog: no `ducklake_metadata` table. `initialize_schema` creates it.
    Absent,
    /// A catalog at the layout version this release writes.
    Current,
    /// A catalog this crate created that `migrate` must bring up to date: at
    /// this older layout version, or `None` when an earlier release created it
    /// without recording one.
    NeedsMigration(Option<u64>),
    /// A catalog a newer release wrote, at this layout version, whose minimum
    /// version admits this release. It is read and written as it is, and
    /// `migrate` leaves it alone.
    NewerCompatible(u64),
    /// A catalog a newer release wrote, at this layout version, that this
    /// release must not read or write.
    Newer(u64),
    /// A catalog official DuckDB created, at this DuckLake `version`.
    Official(String),
    /// A catalog this crate created that records this DuckLake format, which
    /// is none of [`WRITABLE_DUCKLAKE_FORMATS`]: official DuckDB migrated it.
    OtherFormat(String),
    /// A database holding the other layout.
    OtherLayout(&'static str),
}

/// Classify an existing catalog from its `ducklake_metadata` version rows,
/// `(key, value)` pairs read with [`Layout::sql_keys`]. A catalog with neither
/// version row reads as [`CatalogState::NeedsMigration`]`(None)`: an earlier
/// release created it, or a creation that stopped before recording its
/// version left it, and `migrate` brings it up to date either way. A catalog
/// at a newer version is [`CatalogState::NewerCompatible`] when its minimum
/// version is at most this release's version, and
/// [`CatalogState::Newer`] when it is above, or when the catalog records none.
/// A catalog this crate created that records a DuckLake format outside
/// [`WRITABLE_DUCKLAKE_FORMATS`] is [`CatalogState::OtherFormat`] at any
/// layout version.
pub(crate) fn classify(rows: &[(String, String)], layout: &Layout) -> Result<CatalogState> {
    let row = |key: &str| {
        rows.iter()
            .find(|(k, _)| k == key)
            .map(|(_, value)| value.as_str())
    };
    let parse = |key: &str, value: &str| {
        value.trim().parse::<u64>().map_err(|_| {
            DuckLakeError::InvalidConfig(format!("{key} is {value:?}, not a layout version"))
        })
    };
    if row(layout.other_key).is_some() {
        return Ok(CatalogState::OtherLayout(layout.other_name));
    }
    let Some(version) = row(layout.key) else {
        return Ok(match row(DUCKLAKE_FORMAT_KEY) {
            Some(official) => CatalogState::Official(official.to_string()),
            None => CatalogState::NeedsMigration(None),
        });
    };
    if let Some(format) = row(DUCKLAKE_FORMAT_KEY)
        && !WRITABLE_DUCKLAKE_FORMATS.contains(&format)
    {
        return Ok(CatalogState::OtherFormat(format.to_string()));
    }
    let version = parse(layout.key, version)?;
    Ok(match version.cmp(&layout.current) {
        std::cmp::Ordering::Equal => CatalogState::Current,
        std::cmp::Ordering::Less => CatalogState::NeedsMigration(Some(version)),
        std::cmp::Ordering::Greater => {
            let min_version = match row(layout.min_key) {
                Some(min_version) => parse(layout.min_key, min_version)?,
                None => version,
            };
            if min_version <= layout.current {
                CatalogState::NewerCompatible(version)
            } else {
                CatalogState::Newer(version)
            }
        },
    })
}

/// Refuse to open a catalog a writer cannot write as it is. `migrate` names the
/// function that migrates it.
pub(crate) fn require_writable(state: &CatalogState, migrate: &str) -> Result<()> {
    match state {
        CatalogState::Absent | CatalogState::Current | CatalogState::NewerCompatible(_) => Ok(()),
        CatalogState::NeedsMigration(version) => Err(migration_required(*version, migrate)),
        refused => Err(refusal(refused)),
    }
}

/// The refusal of a catalog `migrate` must bring up to date, from the layout
/// version it records.
fn migration_required(version: Option<u64>, migrate: &str) -> DuckLakeError {
    let found = match version {
        None => "this catalog records no datafusion-ducklake layout version: an earlier \
                 release created it, or its creation or migration stopped before recording one"
            .to_string(),
        Some(version) => format!("this catalog is at layout version {version}"),
    };
    DuckLakeError::MigrationRequired(format!("{found}; call {migrate} to migrate it"))
}

/// [`require_readable`] for a PostgreSQL multicatalog store, which also
/// refuses one `migrate` must bring up to date. Its migration renames the
/// inlined data tables' system columns over several transactions and retypes
/// `snapshot_time`, so a store below this release's layout version may be
/// partly converted, and is not read until the migration has recorded it.
#[cfg_attr(not(feature = "metadata-postgres"), allow(dead_code))]
pub(crate) fn require_readable_multicatalog(state: &CatalogState, migrate: &str) -> Result<()> {
    match state {
        CatalogState::NeedsMigration(version) => Err(migration_required(*version, migrate)),
        state => require_readable(state),
    }
}

/// Refuse to read a catalog this release must not read: one a newer release
/// wrote whose minimum version is above this release's. Every other catalog
/// reads as it is, including one that needs migrating, one official DuckDB
/// created, and a database with no catalog, whose reads fail as they would
/// without this check.
pub(crate) fn require_readable(state: &CatalogState) -> Result<()> {
    match state {
        CatalogState::Newer(version) => Err(DuckLakeError::Unsupported(format!(
            "this catalog is at layout version {version}, newer than this release reads; \
             upgrade datafusion-ducklake"
        ))),
        _ => Ok(()),
    }
}

/// Refuse to migrate what this crate does not migrate: a catalog a newer
/// release wrote, one official DuckDB created, or the other layout. `migrate`
/// leaves a [`CatalogState::NewerCompatible`] catalog alone before asking; it
/// is refused here too, so no migration records an older version over it.
pub(crate) fn require_migratable(state: &CatalogState) -> Result<()> {
    match state {
        CatalogState::NewerCompatible(_)
        | CatalogState::Newer(_)
        | CatalogState::Official(_)
        | CatalogState::OtherFormat(_)
        | CatalogState::OtherLayout(_) => Err(refusal(state)),
        _ => Ok(()),
    }
}

fn refusal(state: &CatalogState) -> DuckLakeError {
    DuckLakeError::Unsupported(match state {
        CatalogState::Newer(version) => format!(
            "this catalog is at layout version {version}, newer than this release writes; \
             upgrade datafusion-ducklake"
        ),
        CatalogState::NewerCompatible(version) => format!(
            "this catalog is at layout version {version}, newer than this release migrates to"
        ),
        CatalogState::Official(version) => format!(
            "official DuckDB created this catalog (DuckLake {version}); datafusion-ducklake \
             writes and migrates only catalogs it created"
        ),
        CatalogState::OtherFormat(version) => format!(
            "this catalog records DuckLake format {version}, which this release does not write \
             ({}); upgrade datafusion-ducklake",
            WRITABLE_DUCKLAKE_FORMATS.join(", ")
        ),
        CatalogState::OtherLayout(name) => format!("this database holds {name}"),
        other => format!("unexpected catalog state {other:?}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn the_formats_a_catalog_is_created_in_are_the_writable_ones() {
        let formats = [DuckLakeFormat::V1_0, DuckLakeFormat::V1_1].map(DuckLakeFormat::as_str);
        assert_eq!(formats, WRITABLE_DUCKLAKE_FORMATS);
        assert_eq!(DuckLakeFormat::default().as_str(), DUCKLAKE_FORMAT);
    }

    #[test]
    fn classifies_by_the_version_rows() {
        let key = LAYOUT_VERSION_KEY;
        let at = |current| Layout {
            current,
            ..SINGLE_CATALOG
        };
        assert_eq!(
            classify(&rows(&[(key, "1")]), &at(1)).unwrap(),
            CatalogState::Current
        );
        assert_eq!(
            classify(&rows(&[(key, "1")]), &at(2)).unwrap(),
            CatalogState::NeedsMigration(Some(1))
        );
        assert_eq!(
            classify(&rows(&[(key, "3")]), &at(2)).unwrap(),
            CatalogState::Newer(3)
        );
        assert_eq!(
            classify(&[], &at(1)).unwrap(),
            CatalogState::NeedsMigration(None)
        );
        assert_eq!(
            classify(&rows(&[("version", "1.0")]), &at(1)).unwrap(),
            CatalogState::Official("1.0".to_string())
        );
        assert_eq!(
            classify(&rows(&[(MULTICATALOG_LAYOUT_VERSION_KEY, "1")]), &at(1)).unwrap(),
            CatalogState::OtherLayout(SINGLE_CATALOG.other_name)
        );
        assert_eq!(
            classify(&rows(&[(LAYOUT_VERSION_KEY, "1")]), &MULTICATALOG).unwrap(),
            CatalogState::OtherLayout(MULTICATALOG.other_name)
        );
        assert!(classify(&rows(&[(key, "one")]), &at(1)).is_err());
        for format in WRITABLE_DUCKLAKE_FORMATS {
            assert_eq!(
                classify(&rows(&[(key, "1"), (DUCKLAKE_FORMAT_KEY, format)]), &at(1)).unwrap(),
                CatalogState::Current
            );
        }
        for layout_version in ["1", "2", "3"] {
            assert_eq!(
                classify(
                    &rows(&[(key, layout_version), (DUCKLAKE_FORMAT_KEY, "1.2")]),
                    &at(2)
                )
                .unwrap(),
                CatalogState::OtherFormat("1.2".to_string())
            );
        }
    }

    /// A catalog a newer release stamped is writable when its minimum
    /// version is at most this release's, and refused otherwise or when it
    /// records none.
    #[test]
    fn a_newer_catalog_is_writable_down_to_its_minimum_writer_version() {
        let key = LAYOUT_VERSION_KEY;
        let min = MIN_VERSION_KEY;
        let at = |current| Layout {
            current,
            ..SINGLE_CATALOG
        };
        assert_eq!(
            classify(&rows(&[(key, "3"), (min, "1")]), &at(2)).unwrap(),
            CatalogState::NewerCompatible(3)
        );
        assert_eq!(
            classify(&rows(&[(key, "3"), (min, "2")]), &at(2)).unwrap(),
            CatalogState::NewerCompatible(3)
        );
        assert_eq!(
            classify(&rows(&[(key, "3"), (min, "3")]), &at(2)).unwrap(),
            CatalogState::Newer(3)
        );
        assert_eq!(
            classify(&rows(&[(key, "3")]), &at(2)).unwrap(),
            CatalogState::Newer(3)
        );
        // At or below this release's version, the minimum changes nothing.
        assert_eq!(
            classify(&rows(&[(key, "2"), (min, "1")]), &at(2)).unwrap(),
            CatalogState::Current
        );
        assert_eq!(
            classify(&rows(&[(key, "1"), (min, "1")]), &at(2)).unwrap(),
            CatalogState::NeedsMigration(Some(1))
        );
        assert_eq!(
            classify(
                &rows(&[
                    (MULTICATALOG_LAYOUT_VERSION_KEY, "3"),
                    (MULTICATALOG_MIN_VERSION_KEY, "1")
                ]),
                &Layout {
                    current: 2,
                    ..MULTICATALOG
                }
            )
            .unwrap(),
            CatalogState::NewerCompatible(3)
        );
        // The other layout's minimum is not this layout's.
        assert_eq!(
            classify(
                &rows(&[(key, "3"), (MULTICATALOG_MIN_VERSION_KEY, "1")]),
                &at(2)
            )
            .unwrap(),
            CatalogState::Newer(3)
        );
        assert!(classify(&rows(&[(key, "3"), (min, "one")]), &at(2)).is_err());
    }

    #[test]
    fn the_stamp_records_the_version_and_the_minimum_writer_version() {
        assert_eq!(
            SINGLE_CATALOG.stamp(),
            [
                (LAYOUT_VERSION_KEY, LAYOUT_VERSION.to_string()),
                (MIN_VERSION_KEY, MIN_VERSION.to_string()),
            ]
        );
        assert_eq!(
            MULTICATALOG.stamp(),
            [
                (
                    MULTICATALOG_LAYOUT_VERSION_KEY,
                    MULTICATALOG_LAYOUT_VERSION.to_string()
                ),
                (
                    MULTICATALOG_MIN_VERSION_KEY,
                    MULTICATALOG_MIN_VERSION.to_string()
                ),
            ]
        );
        const { assert!(MIN_VERSION <= LAYOUT_VERSION) };
        const { assert!(MULTICATALOG_MIN_VERSION <= MULTICATALOG_LAYOUT_VERSION) };
    }

    #[test]
    fn writers_refuse_all_but_a_current_or_new_catalog() {
        assert!(require_writable(&CatalogState::Absent, "m").is_ok());
        assert!(require_writable(&CatalogState::Current, "m").is_ok());
        assert!(require_writable(&CatalogState::NewerCompatible(9), "m").is_ok());
        let refused = require_writable(&CatalogState::NeedsMigration(None), "X::migrate");
        assert!(
            matches!(&refused, Err(DuckLakeError::MigrationRequired(m)) if m.contains("X::migrate")),
            "{refused:?}"
        );
        for state in [
            CatalogState::Newer(9),
            CatalogState::Official("1.0".to_string()),
            CatalogState::OtherLayout("x"),
        ] {
            assert!(
                matches!(
                    require_writable(&state, "m"),
                    Err(DuckLakeError::Unsupported(_))
                ),
                "{state:?}"
            );
        }
    }

    #[test]
    fn migration_refuses_what_this_crate_did_not_create() {
        assert!(require_migratable(&CatalogState::NeedsMigration(None)).is_ok());
        assert!(require_migratable(&CatalogState::NeedsMigration(Some(1))).is_ok());
        assert!(require_migratable(&CatalogState::Newer(2)).is_err());
        assert!(require_migratable(&CatalogState::NewerCompatible(2)).is_err());
        assert!(require_migratable(&CatalogState::Official("1.0".to_string())).is_err());
        assert!(require_migratable(&CatalogState::OtherLayout("x")).is_err());
    }
}
