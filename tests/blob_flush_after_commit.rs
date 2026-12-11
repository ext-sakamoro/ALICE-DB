//! A write that committed is reported as committed, whatever the flush after it does.
//!
//! oracle (from the contract in the docs of `write_batch`, `transact` and `take_flush_error`, not from the code):
//! `Ok` means the record is in the WAL and the next open replays it; a flush or compaction that fails after
//! that is kept for `take_flush_error` instead of turning the write into an `Err` (a caller that retried an
//! `Err` would apply a committed batch twice). While a failure is kept, every write is refused before any of
//! it is written, so no caller keeps writing unaware; taking the failure, or a flush that succeeds, lets
//! writes in again. The counter is not idempotent: a batch applied twice shows as a count one too high.
#![cfg(all(feature = "fs", feature = "open-file-audit"))]

use alice_db::blob::{BlobStorage, BlobStorageConfig, SharedOptions, WriteBatch};
use alice_db::blob_sstable::FlushMode;
use alice_db::fs_audit;
use std::io;
use std::path::Path;
use tempfile::TempDir;

const COUNTER: &[u8] = b"counter";

/// Every write crosses the threshold, so every write is followed by a flush
fn config() -> BlobStorageConfig {
    BlobStorageConfig::default()
        .with_flush_mode(FlushMode::Overwrite)
        .with_wal_flush_threshold_bytes(1)
}

fn count(store: &BlobStorage) -> u64 {
    store
        .get(COUNTER)
        .unwrap()
        .map_or(0, |v| u64::from_le_bytes(v.try_into().unwrap()))
}

/// Read the counter and write it plus one in one transaction; the value returned is the new count
fn increment(store: &BlobStorage) -> io::Result<u64> {
    store.transact(|txn| {
        let now = txn
            .get(COUNTER)?
            .map_or(0, |v| u64::from_le_bytes(v.try_into().unwrap()));
        let mut batch = WriteBatch::new();
        batch.put(COUNTER, &(now + 1).to_le_bytes());
        Ok((batch, now + 1))
    })
}

fn assert_refused(store: &BlobStorage) {
    let refused = store
        .put(b"late", b"x")
        .expect_err("a write while a flush failure is kept");
    assert!(
        refused.to_string().contains("take_flush_error"),
        "{refused}"
    );
    let mut batch = WriteBatch::new();
    batch.put(b"late", b"x");
    store
        .write_batch(&batch)
        .expect_err("a batch while a flush failure is kept");
    store
        .delete(COUNTER)
        .expect_err("a delete while a flush failure is kept");
    increment(store).expect_err("a transaction while a flush failure is kept");
}

#[test]
fn a_transaction_whose_flush_fails_returns_its_value_and_is_applied_once() {
    let tmp = TempDir::new().unwrap();
    let wal = tmp.path().join("t.wal");
    let store = BlobStorage::open_with_config(&wal, config()).unwrap();
    assert_eq!(increment(&store).unwrap(), 1);
    assert!(
        store.take_flush_error().is_none(),
        "the first flush went through"
    );

    fs_audit::arm_crash_point("compact:after_write");
    let got = increment(&store);
    fs_audit::disarm_all_crash_points();
    assert_eq!(got.expect("a committed transaction is Ok"), 2);

    // nothing of a refused write is written: the count stays 2 and `late` never appears
    assert_refused(&store);
    let kept = store.take_flush_error().expect("the failed flush is kept");
    assert!(kept.to_string().contains("compact:after_write"), "{kept}");
    assert!(store.take_flush_error().is_none(), "taken once");
    assert_eq!(count(&store), 2);
    assert_eq!(store.get(b"late").unwrap(), None);

    // writes are let in again once the failure is taken
    assert_eq!(increment(&store).unwrap(), 3);
    drop(store);
    let store = BlobStorage::open_with_config(&wal, config()).unwrap();
    assert_eq!(
        count(&store),
        3,
        "each committed transaction is in once after reopening"
    );
    assert_eq!(store.get(b"late").unwrap(), None);
}

#[test]
fn a_batch_whose_flush_fails_is_ok_and_a_successful_flush_lets_writes_in() {
    let tmp = TempDir::new().unwrap();
    let wal = tmp.path().join("b.wal");
    let store = BlobStorage::open_with_config(&wal, config()).unwrap();
    let mut batch = WriteBatch::new();
    batch.put(COUNTER, &7_u64.to_le_bytes());
    batch.put(b"other", b"v");
    fs_audit::arm_crash_point("compact:after_write");
    let written = store.write_batch(&batch);
    fs_audit::disarm_all_crash_points();
    written.expect("a committed batch is Ok");
    assert_refused(&store);

    // a flush that succeeds clears the kept failure without taking it
    store.flush_to_sstable().unwrap();
    assert!(
        store.take_flush_error().is_none(),
        "a successful flush cleared it"
    );
    store.put(b"after", b"w").unwrap();
    drop(store);
    let store = BlobStorage::open_with_config(&wal, config()).unwrap();
    assert_eq!(count(&store), 7);
    assert_eq!(store.get(b"other").unwrap(), Some(b"v".to_vec()));
    assert_eq!(store.get(b"after").unwrap(), Some(b"w".to_vec()));
    assert_eq!(store.get(b"late").unwrap(), None);
}

#[test]
fn a_shared_store_whose_flush_fails_inside_the_lease_reports_the_write_committed() {
    let tmp = TempDir::new().unwrap();
    let wal = tmp.path().join("s.wal");
    let open = |p: &Path| {
        BlobStorage::open_shared(
            p,
            config().with_flush_mode(FlushMode::Append),
            SharedOptions::default(),
        )
        .unwrap()
    };
    let store = open(&wal);
    assert_eq!(increment(&store).unwrap(), 1);
    fs_audit::arm_crash_point("shared_flush:before_wal_truncate");
    let got = increment(&store);
    fs_audit::disarm_all_crash_points();
    assert_eq!(got.expect("a committed transaction is Ok"), 2);
    assert_refused(&store);
    let kept = store.take_flush_error().expect("the failed flush is kept");
    assert!(
        kept.to_string()
            .contains("shared_flush:before_wal_truncate"),
        "{kept}"
    );
    drop(store);
    let store = open(&wal);
    assert_eq!(
        count(&store),
        2,
        "the committed transaction is in once after reopening"
    );
    assert_eq!(store.get(b"late").unwrap(), None);
}
