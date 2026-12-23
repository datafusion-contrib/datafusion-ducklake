# Catalog format, layout version and migration

A catalog carries two version numbers. They answer different questions, they move at
different rates, and mixing them up breaks interoperability with official DuckDB. Read this
before changing a catalog table, adding a migration, or raising the DuckDB pin.

## The two numbers

| | DuckLake format | Crate layout version |
|---|---|---|
| `ducklake_metadata` key | `version` | `datafusion_ducklake_version` (single-catalog), `datafusion_ducklake_multicatalog_version` (PostgreSQL multicatalog) |
| Owner | official DuckLake | this crate |
| Says | which shape the spec tables have, as official reads them | which of this crate's migrations the catalog has had |
| Changes | when official ships a new format (`1.0`, `1.1`, …) and we adopt it | whenever a release needs a migration |
| Code | `DUCKLAKE_FORMAT`, `WRITABLE_DUCKLAKE_FORMATS` | `LAYOUT_VERSION`, `MIN_VERSION` |

Both live in `src/catalog_version.rs`.

A DuckLake format is a bundle. `1.1` is one name for seven added columns, one added table,
renamed inlined-data columns and four data fixes. Official's code for a format assumes the
whole bundle is present.

## What official does with `version`

- It reads the row at `ATTACH` and picks the code for that format.
- A catalog with **no** `version` row is treated as `1.0`, and no official migration ever
  applies to it.
- A `1.0` catalog stays `1.0`. Official converts it only when the user attaches with
  `AUTOMATIC_MIGRATION` or pins a newer version.
- A catalog whose tables are in a newer shape than its `version` row says cannot be read:
  official looks for the old column names.

## What this crate does

- **Writers follow the catalog's format, as official does.** No row or `1.0` is written in the
  1.0 shape; `1.1` in the 1.1 shape. A writer never changes a catalog's format on its own.
- **A new catalog is created in `DUCKLAKE_FORMAT` and records it** under `version`, so official
  reads and writes it as its own. `new_with_init_format` creates one in another of
  `WRITABLE_DUCKLAKE_FORMATS`, as official's `DUCKLAKE_VERSION` on `ATTACH` does.
- **Converting an existing catalog to a newer format is a separate, opt-in call**
  (`migrate_to_ducklake_format` on each single-catalog writer). It reproduces official's own
  migration for that format. Nobody has to convert to keep writing. A catalog an earlier release
  created records no `version`, so official never migrates it: this call is the only way.
- **`migrate` is for the layout version only.** It never changes the format. A writer refuses an
  older layout version with `MigrationRequired` until `migrate` runs, and migration is never
  automatic.
- **A format this release does not write is refused by writers**, at any layout version. That
  covers a catalog a user had official migrate past the formats we support.
- **Readers read every format we know**, including a catalog official created.
- **The PostgreSQL multicatalog layout always has the newest format's shape.** Official cannot
  attach it, but it records `version` so the shared writer code takes the same paths as for a
  single catalog. It has its own layout version, and adopting a format there is a step of
  `migrate_multicatalog_schema`, not an opt-in call. A migration that alters every inlined data
  table does so in bounded batches, each its own transaction (PostgreSQL's lock table is
  bounded), records the version last, and readers refuse the store until then.

## What we are free to decide, and what we are not

Free:

- **When** we adopt a format. We may stay on an older one for as long as official still
  writes it.
- **Which features we build, and in what order.** Having a format's columns is not the same as
  producing its features. A column official added can stay empty until we build the feature.
- **Our own additions** that official ignores: indexes, our own `ducklake_metadata` keys.
  These need no new format and can be added at any time; an existing catalog gets them through
  the layout version.

Not free:

- **A format is all or nothing.** A catalog may record `version = X` only when every table,
  column and name of format `X` is in place. No taking part of a format.
- **No skipping ahead.** Nothing from a later format goes into a catalog that records an
  earlier one, where official's code for the earlier format would trip on it.
- **Reading comes first.** Official can write to any catalog that records a format, so it may
  use a feature there before we produce it. Before any catalog records format `X`, the readers
  must read everything official can store under `X`, or refuse it with a clear error.
- **Metadata tables stay a subset of official's.** An added column, constraint or meaning on a
  spec table is a divergence, even when our code is correct.

## When official ships a new format

1. Raise the pin and port behaviour first. Existing catalogs keep their format, so this step
   forces nothing on users.
2. Read official's migration for the new format at the pinned commit, and run it with the CLI
   on a catalog of each backend. Keep the before and after as the reference.
3. Make the readers handle everything the new format can hold.
4. Make the writers produce the new shape when the catalog records the new format.
5. Add the new format to `migrate_to_ducklake_format`, and check its result against the CLI
   reference from step 2, table by table.
6. Only then create new catalogs in the new format (`DUCKLAKE_FORMAT`).
7. Drop an old format from `WRITABLE_DUCKLAKE_FORMATS` only when official has stopped writing it.

## When this crate needs a migration of its own

Raise `LAYOUT_VERSION` and add a step to each affected writer's `migrate`. Raise `MIN_VERSION`
only when a release at the older version would write the catalog wrongly; that stops rolling
deploys and rollbacks across the change, so say so in the CHANGELOG. Leave `version` alone.

## Rules for writing a migration step

- Idempotent, and safe to rerun after an interruption. Record the version last.
- Serialize concurrent runs: a transaction-level advisory lock on PostgreSQL, a named lock
  (`GET_LOCK`) on MySQL, held on one connection; re-read the version under the lock. DuckDB and
  SQLite serialize through their write transaction.
- Never from a read path, and never on open.
- Port official's **effect**, not its SQL text. Its migrations are DuckDB SQL; the same text can
  mean something else on SQLite, MySQL or PostgreSQL.
- On DuckDB, drop a table's indexes before altering it and create them again after. DuckDB
  alters no table an index depends on.
- A cast between `TIMESTAMP` and `TIMESTAMPTZ` uses the session's zone once `icu` is loaded,
  and CI running in UTC hides a mistake: test the conversion in a session that is not in UTC.
- A DuckDB file created by a newer DuckDB cannot be opened by an older one. Migrate in place.
- Load no DuckDB extension. The bundled engine has no `icu`, and a statement that needs it
  (`SET TimeZone`, a cast that reads the session zone) makes DuckDB download it, which fails
  offline. Without `icu` DuckDB's own casts between `TIMESTAMP` and `TIMESTAMPTZ` use UTC; pin
  the zone only when `icu` is already loaded.
- SQLite changes no declared type or constraint in place: recreate the table in one transaction
  and copy its rows.
- A step that reads the catalog through a provider runs after the earlier steps commit, since
  the provider reads on a connection of its own.
- Report what each step changed through `tracing` (`log_migration_*` in
  `src/metadata_writer.rs`), with no connection string or path in a line.
