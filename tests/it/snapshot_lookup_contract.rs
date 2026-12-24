//! What every metadata provider's `first_snapshot_from` must answer.
//!
//! Kept out of `common`, which only builds with `metadata-duckdb`: the other
//! providers' tests use this too.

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
