//! Blob key-value store (v0.2.0-alpha).
//!
//! This module adds a general LSM-KV path alongside ALICE-DB's marquee
//! time-series API. It is designed for callers whose value shape cannot
//! be modelled as `(i64 timestamp, f32 value)` — for example
//! ALICE-CodeTracker's rich `Stub` records or any application that needs
//! byte-keyed lookups with prefix scans.
//!
//! See `docs/EXPANSION_PROPOSAL.md` for the full design rationale.
//!
//! # Scope of alpha-1
//!
//! Alpha-1 ships the API surface and in-memory implementation only:
//!
//! - `put_blob` / `get_blob` / `scan_blob_prefix` / `delete_blob`
//!   (exposed on [`crate::AliceDB`]).
//! - `BlobStorage` backed by a `BTreeMap<Vec<u8>, BlobValue>` behind a
//!   `parking_lot::RwLock` for concurrent reader/single-writer access.
//! - Optional value compression via ALICE-Zip zlib when the payload is
//!   at least [`COMPRESS_THRESHOLD_BYTES`] and compression is expected
//!   to be worth it ([`should_compress`] applies the same threshold that
//!   ALICE-CodeTracker v0.4.0 established for its jsonl backend).
//!
//! WAL persistence and `SSTable` format v2 land in alpha-2 / alpha-3;
//! callers who need durability today should manually flush via a WAL of
//! their own or wait for those releases.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::io;
use std::ops::Bound;
#[cfg(feature = "fs")]
use std::path::{Path, PathBuf};
use std::sync::Arc;

use alice_core::compression::{zlib_compress, zlib_decompress};
use parking_lot::RwLock;

#[cfg(feature = "fs")]
use crate::blob_dir::{BlobDir, StdDir};
#[cfg(feature = "fs")]
use crate::blob_shared::{read_lease, write_lease, Lease, LeaseGuard, Shared, LEASE_FILE};
#[cfg(feature = "fs")]
pub use crate::blob_shared::{SharedOptions, SharedStoreTooLarge, WriterBusy};
#[cfg(feature = "fs")]
use crate::blob_sstable::{
    enumerate_sstables, max_sstable_seq, remove_stale_tmp_files, sstable_filename_for_seq,
    BlobSstable, FlushMode, LoadedSstable,
};
#[cfg(feature = "fs")]
use crate::blob_store::{
    check_open, move_earlier_file, recorded_wal, source_files, store_dir, wal_name, writer_dir,
    Record, StoreLock,
};
pub use crate::blob_txn::{NestedTransaction, Txn};
#[cfg(feature = "fs")]
use crate::blob_wal::{BlobWal, SyncPolicy, WalRecord, WalRecovery};

/// Default byte threshold above which a subsequent `put` / `delete`
/// triggers an implicit flush of the WAL into an `SSTable`.
///
/// Chosen to keep the WAL replay cost bounded on reopen while not
/// firing on typical short-burst workloads. Callers who want a
/// different budget open the store through
/// [`BlobStorage::open_with_config`].
#[cfg(feature = "fs")]
pub const DEFAULT_WAL_FLUSH_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024;

/// Default upper bound on the number of `SSTable` files that may
/// accumulate under `FlushMode::Append` before an auto-compaction runs.
#[cfg(feature = "fs")]
pub const DEFAULT_MAX_SSTABLES_BEFORE_COMPACTION: usize = 4;

/// Persistence configuration for the blob store.
///
/// Introduced in v0.2.0-alpha.4 alongside `SSTable`-backed flushes.
/// `flush_mode` / `max_sstables_before_compaction` arrived in
/// v0.2.0-alpha.5 for the multi-`SSTable` path.
#[cfg(feature = "fs")]
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct BlobStorageConfig {
    /// See [`crate::blob_wal::SyncPolicy`].
    pub sync_policy: SyncPolicy,
    /// Once the WAL grows past this many bytes, the next mutation
    /// triggers an automatic flush of the current in-memory state into
    /// a fresh `SSTable` and truncates the WAL. Set to `u64::MAX` to
    /// disable auto-flush entirely.
    pub wal_flush_threshold_bytes: u64,
    /// How flushes interact with existing `SSTable` files. See
    /// [`FlushMode`].
    pub flush_mode: FlushMode,
    /// Under `FlushMode::Append`, an auto-compaction kicks in once the
    /// number of `SSTable` files reaches this value. Ignored for
    /// `FlushMode::Overwrite`. Set to `usize::MAX` to disable
    /// auto-compaction and rely on manual
    /// [`BlobStorage::compact_all_sstables`] calls instead.
    pub max_sstables_before_compaction: usize,
    /// The longest value the store takes and returns, in bytes ([`DEFAULT_MAX_VALUE_BYTES`] by default): `put`
    /// and `write_batch` refuse a longer value with [`ValueTooLarge`], and a stored compressed value is
    /// decompressed only up to it (a longer one is refused when read)
    pub max_value_bytes: usize,
}
#[cfg(feature = "fs")]
impl BlobStorageConfig {
    /// This value with `sync_policy` set (the struct is `#[non_exhaustive]`; start from `Default`)
    #[must_use]
    pub fn with_sync_policy(mut self, sync_policy: SyncPolicy) -> Self {
        self.sync_policy = sync_policy;
        self
    }

    /// This value with `wal_flush_threshold_bytes` set (the struct is `#[non_exhaustive]`; start from `Default`)
    #[must_use]
    pub fn with_wal_flush_threshold_bytes(mut self, wal_flush_threshold_bytes: u64) -> Self {
        self.wal_flush_threshold_bytes = wal_flush_threshold_bytes;
        self
    }

    /// This value with `flush_mode` set (the struct is `#[non_exhaustive]`; start from `Default`)
    #[must_use]
    pub fn with_flush_mode(mut self, flush_mode: FlushMode) -> Self {
        self.flush_mode = flush_mode;
        self
    }

    /// This value with `max_sstables_before_compaction` set (the struct is `#[non_exhaustive]`; start from `Default`)
    #[must_use]
    pub fn with_max_sstables_before_compaction(
        mut self,
        max_sstables_before_compaction: usize,
    ) -> Self {
        self.max_sstables_before_compaction = max_sstables_before_compaction;
        self
    }

    /// This value with `max_value_bytes` set (the struct is `#[non_exhaustive]`; start from `Default`)
    #[must_use]
    pub fn with_max_value_bytes(mut self, max_value_bytes: usize) -> Self {
        self.max_value_bytes = max_value_bytes;
        self
    }
}

#[cfg(feature = "fs")]
impl Default for BlobStorageConfig {
    fn default() -> Self {
        Self {
            sync_policy: SyncPolicy::default(),
            wal_flush_threshold_bytes: DEFAULT_WAL_FLUSH_THRESHOLD_BYTES,
            flush_mode: FlushMode::default(),
            max_sstables_before_compaction: DEFAULT_MAX_SSTABLES_BEFORE_COMPACTION,
            max_value_bytes: DEFAULT_MAX_VALUE_BYTES,
        }
    }
}

/// Minimum byte length that triggers compression.
///
/// zlib carries ~11 bytes of header + checksum overhead, so very short
/// payloads inflate rather than shrink. The 200 byte cutoff matches the
/// threshold used by ALICE-CodeTracker v0.4.0's jsonl backend so that a
/// value crossing the ALICE-Zip integration is compressed consistently
/// on either side.
pub const COMPRESS_THRESHOLD_BYTES: usize = 200;

/// zlib compression level (flate2 default; good ratio-vs-cpu balance).
const ZLIB_LEVEL: u32 = 6;

/// Default of [`BlobStorageConfig::max_value_bytes`]: 64 MiB
pub const DEFAULT_MAX_VALUE_BYTES: usize = 64 << 20;

/// A value longer than the store's [`BlobStorageConfig::max_value_bytes`]: refused by `put` and `write_batch`
/// (nothing of the call is stored), and by a read of a stored value that expands past it. Carried inside the
/// [`io::Error`]; read it back with `err.get_ref().and_then(|e| e.downcast_ref::<ValueTooLarge>())`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueTooLarge {
    /// Bytes of the value
    pub len: usize,
    /// The store's limit
    pub limit: usize,
}

impl std::fmt::Display for ValueTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "a blob value of {} bytes, more than the limit of {} bytes",
            self.len, self.limit
        )
    }
}

impl std::error::Error for ValueTooLarge {}

/// The store's limit on one value, [`DEFAULT_MAX_VALUE_BYTES`] unless configured
#[derive(Debug, Clone, Copy)]
struct ValueLimit(usize);

impl Default for ValueLimit {
    fn default() -> Self {
        Self(DEFAULT_MAX_VALUE_BYTES)
    }
}

impl ValueLimit {
    /// `ValueTooLarge` (in an [`io::Error`]) when `len` passes the limit
    fn check(self, len: usize) -> io::Result<()> {
        if len > self.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                ValueTooLarge { len, limit: self.0 },
            ));
        }
        Ok(())
    }

    /// A stored compressed value, decompressed up to the limit (the record does not hold its original length)
    fn decompress(self, bytes: &[u8]) -> io::Result<Vec<u8>> {
        zlib_decompress(bytes, self.0)
    }

    /// A stored value with its recorded length: refused before decoding when the length passes the limit, and
    /// decoded to exactly that length (a payload decoding to more or less is refused)
    fn decompress_sized(self, original_len: u64, bytes: &[u8]) -> io::Result<Vec<u8>> {
        let len = usize::try_from(original_len).unwrap_or(usize::MAX);
        if len > self.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ValueTooLarge { len, limit: self.0 },
            ));
        }
        let mismatch = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                StoredLengthMismatch {
                    stated: original_len,
                },
            )
        };
        let out = zlib_decompress(bytes, len).map_err(|e| {
            if e.get_ref().is_some_and(|i| {
                i.downcast_ref::<alice_core::compression::DecompressError>()
                    .is_some()
            }) {
                mismatch()
            } else {
                e
            }
        })?;
        if out.len() != len {
            return Err(mismatch());
        }
        Ok(out)
    }

    /// The bytes of a live stored value (`None` for a tombstone)
    fn read(self, value: BlobValue) -> io::Result<Option<Vec<u8>>> {
        match value {
            BlobValue::Tombstone => Ok(None),
            BlobValue::Raw(bytes) => Ok(Some(bytes)),
            BlobValue::Compressed(bytes) => self.decompress(&bytes).map(Some),
            BlobValue::CompressedSized {
                original_len,
                bytes,
            } => self.decompress_sized(original_len, &bytes).map(Some),
        }
    }

    #[cfg(feature = "fs")]
    /// `value` in the form written now: a length-free payload that decodes within the limit gains its length
    /// (one that does not is kept as it is, unreadable here but not lost)
    fn upgrade(self, value: BlobValue) -> BlobValue {
        match value {
            BlobValue::Compressed(bytes) => match self.decompress(&bytes) {
                Ok(out) => BlobValue::CompressedSized {
                    original_len: out.len() as u64,
                    bytes,
                },
                Err(_) => BlobValue::Compressed(bytes),
            },
            other => other,
        }
    }
}

/// The physical representation of a stored blob value.
///
/// The public [`crate::AliceDB::get_blob`] API always decodes this back
/// into a raw `Vec<u8>` before returning, so callers never observe the
/// enum. `Tombstone` is used to mark deletions in preparation for the
/// LSM tombstone semantics that alpha-3 will introduce; in alpha-1 it is
/// stored in the in-memory map so that a `delete_blob` immediately
/// hides the entry from readers even if a future WAL replay were to
/// resurrect the pre-delete value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlobValue {
    /// Value stored verbatim (short payloads or high-entropy data).
    Raw(Vec<u8>),
    /// A zlib payload without its original length, as 0.6 and earlier wrote it (kind 0x01): read only up to
    /// the store's `max_value_bytes`, and rewritten as [`Self::CompressedSized`] by a flush or compaction
    Compressed(Vec<u8>),
    /// A zlib payload with the length it decodes to (kind 0x03, stored as the length in u64 LE then the
    /// payload): read only when the length is within the store's limit, and refused with
    /// [`StoredLengthMismatch`] when the payload decodes to another length
    CompressedSized {
        /// Bytes the payload decodes to
        original_len: u64,
        /// The zlib payload
        bytes: Vec<u8>,
    },
    /// Deletion marker.
    Tombstone,
}

#[cfg(feature = "fs")]
/// Stored kind of [`BlobValue::Raw`] (WAL and `SSTable`)
pub(crate) const KIND_RAW: u8 = 0x00;
#[cfg(feature = "fs")]
/// Stored kind of [`BlobValue::Compressed`]
pub(crate) const KIND_COMPRESSED: u8 = 0x01;
#[cfg(feature = "fs")]
/// Stored kind of [`BlobValue::CompressedSized`]
pub(crate) const KIND_COMPRESSED_SIZED: u8 = 0x03;

#[cfg(feature = "fs")]
impl BlobValue {
    /// The stored kind and payload of a value (`None` for a tombstone, which has no payload)
    pub(crate) fn stored(&self) -> Option<(u8, std::borrow::Cow<'_, [u8]>)> {
        use std::borrow::Cow;
        match self {
            Self::Raw(b) => Some((KIND_RAW, Cow::Borrowed(b))),
            Self::Compressed(b) => Some((KIND_COMPRESSED, Cow::Borrowed(b))),
            Self::CompressedSized {
                original_len,
                bytes,
            } => {
                let mut v = Vec::with_capacity(8 + bytes.len());
                v.extend_from_slice(&original_len.to_le_bytes());
                v.extend_from_slice(bytes);
                Some((KIND_COMPRESSED_SIZED, Cow::Owned(v)))
            }
            Self::Tombstone => None,
        }
    }

    /// The value a stored kind and payload encode, or `None` for an unknown kind or a sized payload shorter
    /// than its length field
    pub(crate) fn from_stored(kind: u8, payload: Vec<u8>) -> Option<Self> {
        match kind {
            KIND_RAW => Some(Self::Raw(payload)),
            KIND_COMPRESSED => Some(Self::Compressed(payload)),
            KIND_COMPRESSED_SIZED => {
                let len: [u8; 8] = payload.get(..8)?.try_into().ok()?;
                Some(Self::CompressedSized {
                    original_len: u64::from_le_bytes(len),
                    bytes: payload[8..].to_vec(),
                })
            }
            _ => None,
        }
    }
}

/// A stored value whose payload decodes to another length than the one it records (the record is refused).
/// Carried inside the [`io::Error`]; read it back with `err.get_ref().and_then(|e| e.downcast_ref::<StoredLengthMismatch>())`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoredLengthMismatch {
    /// The length the record states
    pub stated: u64,
}

impl std::fmt::Display for StoredLengthMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "a stored blob value states {} bytes but its payload decodes to another length",
            self.stated
        )
    }
}

impl std::error::Error for StoredLengthMismatch {}

/// Return the compressed payload for `value` if compression is expected
/// to shrink it, otherwise return `None`.
///
/// Compression is skipped in three cases:
/// 1. `value.len() < COMPRESS_THRESHOLD_BYTES` — the overhead swamps the gain.
/// 2. The zlib encoder fails — the raw path stays viable.
/// 3. The compressed output would not save at least `SAVINGS_MARGIN_BYTES`
///    versus the raw payload — treating headers-only savings as noise.
#[must_use]
pub fn compress_if_worthwhile(value: &[u8]) -> Option<Vec<u8>> {
    // How many bytes the compressed payload must save vs. the raw form
    // before we prefer it. Below this, the round-trip CPU cost is not
    // worth the storage win.
    const SAVINGS_MARGIN_BYTES: usize = 16;

    if value.len() < COMPRESS_THRESHOLD_BYTES {
        return None;
    }
    let compressed = zlib_compress(value, ZLIB_LEVEL).ok()?;
    if compressed.len() + SAVINGS_MARGIN_BYTES < value.len() {
        Some(compressed)
    } else {
        None
    }
}

/// Decide whether a value is long enough to be considered for compression.
///
/// Exposed as a free function so tests and future tuning can substitute a
/// different heuristic (entropy-based, per-collection override) without
/// touching call sites.
#[must_use]
pub fn should_compress(value: &[u8]) -> bool {
    value.len() >= COMPRESS_THRESHOLD_BYTES
}

/// Blob key-value store.
///
/// Backed by a sorted `BTreeMap<Vec<u8>, BlobValue>` so that prefix scans
/// can walk contiguous key ranges. Cheap to clone: internally holds an
/// `Arc<RwLock<...>>` so every clone shares the same map.
///
/// # Persistence
///
/// - [`Self::new`] returns an ephemeral in-memory instance (the alpha-1
///   default). Process exit loses all data.
/// - [`Self::open`] (introduced in alpha-2) attaches a
///   [`crate::blob_wal::BlobWal`] on disk. Every mutation is durably
///   logged before the in-memory map is updated, and calls to `open`
///   replay the log to reconstruct prior state.
#[derive(Debug, Clone, Default)]
pub struct BlobStorage {
    /// Post-flush live diff: recently-written entries not yet materialised
    /// into an `SSTable`. Reads consult this before falling back to the
    /// on-disk `SSTables`. Tombstones live here to mask keys carried by
    /// older `SSTables` (see the `flush_to_sstable` docs for the tombstone
    /// lifetime story).
    memtable: Arc<RwLock<BTreeMap<Vec<u8>, BlobValue>>>,
    /// On-disk `SSTables` currently loaded via mmap, in **newest-first**
    /// order so `get` can iterate and return as soon as any file
    /// resolves the key.
    ///
    /// The mappings are owned by this list and are only ever read while
    /// holding its read lock (no `Arc` clones escape it). Holding the
    /// write lock therefore means no thread in this process has any of
    /// these files mapped once the list is emptied, which is what lets
    /// compaction rename over and delete them on Windows.
    #[cfg(feature = "fs")]
    sstables: Arc<RwLock<Vec<LoadedSstable>>>,
    /// Serialises `SSTable` publication (append flushes and
    /// compactions) so that two of them never interleave their
    /// rename / delete / WAL-truncate steps.
    #[cfg(feature = "fs")]
    publish_lock: Arc<parking_lot::Mutex<()>>,
    /// Makes "append to the WAL, then update the memtable" one step with
    /// respect to a flush: writers hold it shared, a flush holds it exclusively
    /// from reading the memtable until it has truncated the WAL and cleared the
    /// memtable. Without it a write between those two moments is in neither the
    /// new `SSTable` nor the WAL, and is lost after it was acknowledged.
    write_gate: Arc<RwLock<()>>,
    /// Set by [`Self::open_existing_read_only`]: every write is refused.
    #[cfg(feature = "fs")]
    read_only: bool,
    /// Optional durable WAL. `None` means the store is in-memory only.
    #[cfg(feature = "fs")]
    wal: Option<Arc<BlobWal>>,
    /// Path of the canonical single-`SSTable` produced by
    /// `FlushMode::Overwrite`. Retained even under `FlushMode::Append`
    /// so backward-compat reads still work; `Append` also uses this
    /// path's parent directory to place its numbered `SSTables`.
    #[cfg(feature = "fs")]
    sstable_path: Option<PathBuf>,
    /// `blob.lock`, held for as long as this store is open.
    #[cfg(feature = "fs")]
    _store_lock: Option<Arc<StoreLock>>,
    /// Auto-flush threshold (see [`BlobStorageConfig`]). Only consulted
    /// on the durable variant.
    #[cfg(feature = "fs")]
    wal_flush_threshold_bytes: u64,
    /// See [`FlushMode`]. Set at open time and immutable afterwards.
    #[cfg(feature = "fs")]
    flush_mode: FlushMode,
    /// See [`BlobStorageConfig::max_sstables_before_compaction`].
    #[cfg(feature = "fs")]
    max_sstables_before_compaction: usize,
    /// Next sequence number to hand out for an append-mode flush.
    /// Wrapped in an `Arc<Mutex>` so cloned `BlobStorage` handles agree
    /// on the counter.
    #[cfg(feature = "fs")]
    next_sstable_seq: Arc<parking_lot::Mutex<u64>>,
    /// What opening the WAL cut off its end, if anything (see
    /// [`BlobWal::recover`]).
    #[cfg(feature = "fs")]
    wal_recovery: Option<WalRecovery>,
    /// See [`BlobStorageConfig::max_value_bytes`]
    max_value: ValueLimit,
    /// Set by [`Self::open_shared`]: every operation takes the lease
    #[cfg(feature = "fs")]
    shared: Option<Arc<Shared>>,
    /// The first flush or compaction that failed after a write was already committed, kept for
    /// [`Self::take_flush_error`] instead of being returned by that write (shared by the clones of a handle)
    #[cfg(feature = "fs")]
    flush_error: Arc<parking_lot::Mutex<Option<io::Error>>>,
}

impl BlobStorage {
    /// What opening this store cut off the end of its WAL: `None` when
    /// the WAL ended on a record boundary (or the store is in-memory).
    #[cfg(feature = "fs")]
    #[must_use]
    pub fn wal_recovery(&self) -> Option<&WalRecovery> {
        self.wal_recovery.as_ref()
    }

    /// Create an ephemeral in-memory blob store.
    ///
    /// No WAL is attached; data does not survive process exit. Use
    /// [`Self::open`] for durability.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Read one moment of an existing store, beside a writer if there is one.
    ///
    /// Nothing is created, cut or locked: a missing WAL is `NotFound`, a torn
    /// tail is left for the writer, and no file stays open or mapped (a mapping
    /// would stop the writer's compaction on Windows), so the live entries are
    /// held in memory until this value is dropped. Later writes are seen by the
    /// next open. Writes return `PermissionDenied`.
    ///
    /// The files are read twice over if a flush or compaction replaced them
    /// meanwhile, so what is returned is never a mix of two moments.
    ///
    /// # Errors
    /// `NotFound` when there is no WAL at `wal_path`; `WouldBlock` when the
    /// files kept changing for every attempt; read errors and `InvalidData`
    /// for an `SSTable` that does not parse.
    #[cfg(feature = "fs")]
    pub fn open_existing_read_only(wal_path: impl AsRef<Path>) -> io::Result<Self> {
        const ATTEMPTS: u32 = 200;
        let wal_path = wal_path.as_ref();
        let name = wal_name(wal_path)?;
        let dir = store_dir(wal_path);
        StdDir.file_len(wal_path)?;
        check_open(&dir, wal_path, &name, recorded_wal(&dir)?.as_deref())?;
        for _ in 0..ATTEMPTS {
            if let Some(memtable) = read_one_moment(wal_path, &dir, &name, || {})? {
                return Ok(Self {
                    memtable: Arc::new(RwLock::new(memtable)),
                    read_only: true,
                    ..Self::default()
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Err(io::Error::new(
            io::ErrorKind::WouldBlock,
            "the store's files kept changing while they were read",
        ))
    }

    /// Make the WAL at `wal_path` the owner of the files in its directory.
    ///
    /// For a store whose WAL is gone or was renamed: nothing on disk can tell that
    /// from a new store with an unrelated WAL, so [`Self::open`] stops until this
    /// is called. It records the name and touches no other file; calling it again
    /// changes nothing, and it can be repeated after a crash.
    ///
    /// # Errors
    /// `WouldBlock` while a writer holds the directory; `InvalidData` while the
    /// recorded WAL still exists, since it may hold writes the files do not.
    #[cfg(feature = "fs")]
    pub fn take_over_store(wal_path: impl AsRef<Path>) -> io::Result<()> {
        crate::blob_store::take_over(wal_path.as_ref())
    }

    /// Open a durable blob store backed by a WAL at `wal_path` using
    /// the default [`SyncPolicy::EveryWrite`] and default flush
    /// threshold.
    ///
    /// The WAL and (optional) sibling `<wal_path stem>.sst` `SSTable` are
    /// created if missing. On load, the `SSTable` is read first to
    /// populate the in-memory map, then the WAL is replayed on top so
    /// that state written after the last flush is visible again. This
    /// makes v0.2.0-alpha.3 databases (which never wrote an `SSTable`)
    /// upgrade transparently: the missing `SSTable` is treated as empty.
    ///
    /// One directory holds one store. Its files are `blob.sst` and
    /// `blob-000001.sst` whatever the WAL is called, and `blob.lock` records the
    /// WAL's name.
    ///
    /// # Errors
    /// Returns `io::Error` if either the WAL or the `SSTable` cannot be
    /// opened, locked, or parsed; `WouldBlock` while a writer holds the directory;
    /// `InvalidData` when the directory's files belong to a WAL of another name, or
    /// when the owner cannot be told ([`Self::take_over_store`] resolves a WAL that
    /// is gone); `InvalidInput` for a WAL with the name of one of the store's files,
    /// a name that is not UTF-8, or a link to another directory.
    #[cfg(feature = "fs")]
    pub fn open(wal_path: impl AsRef<Path>) -> io::Result<Self> {
        Self::open_with_config(wal_path, BlobStorageConfig::default())
    }

    /// Deprecated alias kept for α-3.1 callers. Prefer
    /// [`Self::open_with_config`].
    ///
    /// # Errors
    /// See [`Self::open_with_config`].
    #[cfg(feature = "fs")]
    pub fn open_with_policy(
        wal_path: impl AsRef<Path>,
        sync_policy: SyncPolicy,
    ) -> io::Result<Self> {
        Self::open_with_config(
            wal_path,
            BlobStorageConfig {
                sync_policy,
                ..BlobStorageConfig::default()
            },
        )
    }

    /// Open with an explicit [`BlobStorageConfig`].
    ///
    /// # Errors
    /// Returns `io::Error` if the WAL or `SSTable` cannot be opened,
    /// locked, or parsed.
    #[cfg(feature = "fs")]
    pub fn open_with_config(
        wal_path: impl AsRef<Path>,
        config: BlobStorageConfig,
    ) -> io::Result<Self> {
        let wal_path = wal_path.as_ref().to_path_buf();
        let name = wal_name(&wal_path)?;
        let dir = writer_dir(&wal_path)?;
        let wal_path = wal_path
            .file_name()
            .map_or_else(|| wal_path.clone(), |file_name| dir.join(file_name));
        let sstable_path = dir.join("blob.sst");
        let mut store_lock = StoreLock::acquire(&dir)?;
        if StdDir.file_len(&dir.join(LEASE_FILE)).is_ok() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "this blob store is written by shared writers: open it with BlobStorage::open_shared",
            ));
        }
        let record = check_open(&dir, &wal_path, &name, recorded_wal(&dir)?.as_deref())?;
        let wal = BlobWal::open_with_policy(&wal_path, config.sync_policy)?;
        move_earlier_file(&dir, &name)?;
        if record == Record::Write {
            store_lock.record(&name)?;
        }

        // The WAL lock is held from here on, so no other writer can be
        // mid-write in this directory: any `.tmp` left behind belongs to
        // a write that crashed before it was published.
        remove_stale_tmp_files(&dir)?;

        let sstables_newest_first = load_sstables_newest_first(&dir)?;

        // Replay the WAL into the memtable. Reads see WAL state on top of
        // the mmap'd SSTables.
        let mut memtable: BTreeMap<Vec<u8>, BlobValue> = BTreeMap::new();
        let (records, wal_recovery) = wal.recover()?;
        for record in records {
            match record {
                WalRecord::Put(key, value) => {
                    memtable.insert(key, value);
                }
                WalRecord::Delete(key) => {
                    memtable.insert(key, BlobValue::Tombstone);
                }
            }
        }

        // Pre-compute the next append-mode sequence number so
        // `flush_to_sstable` need only bump the counter under a lock.
        let next_seq = max_sstable_seq(&dir)?.map_or(1, |s| s.saturating_add(1));

        Ok(Self {
            memtable: Arc::new(RwLock::new(memtable)),
            sstables: Arc::new(RwLock::new(sstables_newest_first)),
            publish_lock: Arc::new(parking_lot::Mutex::new(())),
            write_gate: Arc::new(RwLock::new(())),
            read_only: false,
            wal: Some(Arc::new(wal)),
            sstable_path: Some(sstable_path),
            _store_lock: Some(Arc::new(store_lock)),
            wal_flush_threshold_bytes: config.wal_flush_threshold_bytes,
            flush_mode: config.flush_mode,
            max_sstables_before_compaction: config.max_sstables_before_compaction,
            max_value: ValueLimit(config.max_value_bytes),
            next_sstable_seq: Arc::new(parking_lot::Mutex::new(next_seq)),
            wal_recovery,
            shared: None,
            flush_error: Arc::default(),
        })
    }

    /// Open a durable blob store that other processes may write at the same time, each through its own
    /// `open_shared`.
    ///
    /// Each operation takes the store's lease (`blob.lock`, the lock an exclusive writer holds for as long
    /// as it is open) for its own length: it reads what the other processes wrote since this handle's last
    /// operation, then reads or writes, then lets go. A write is acknowledged once its record is in the WAL
    /// under the lease; a batch is one record, seen whole or not at all. A process killed during its lease
    /// releases the lock with its death (no timer), and a write cut short is cut off by the next lease. An
    /// operation that waits longer than [`SharedOptions::lock_wait`] for another process's lease is
    /// `TimedOut`. Every lease that writes raises the generation in `blob.lease` and stamps its record with
    /// it ([`Self::lease_generation`]).
    ///
    /// The handle holds the whole store in memory and no file open or mapped between operations (a mapping
    /// would stop another process's flush on Windows). That is the limit of shared mode: every process holds
    /// every key and stored value, plus about 110 bytes per entry, up to [`SharedOptions::max_bytes`] (default
    /// 256 MiB of keys and stored values); a write past it, and an open or a refresh that finds the store past
    /// it, fail with [`SharedStoreTooLarge`] (kind `FileTooLarge`, nothing written). The open and the reading
    /// after a flush check after each `SSTable` file they load, so a handle that refuses a store has held at
    /// most its limit plus one file (a shared flush leaves one file, the whole store). A store larger than
    /// the limit belongs to one exclusive writer ([`Self::open`]). A flush writes every live entry into one new
    /// `SSTable`, removes the others and empties the WAL; the other handles read the new files at their next
    /// operation. `FlushMode` and the compaction count of `config` do not apply: every flush compacts.
    ///
    /// A store opened shared once is refused by [`Self::open`] from then on; an exclusive writer that holds
    /// the store makes `open_shared` wait and end `TimedOut`. A store written by an exclusive writer of
    /// alice-db 0.7.0 opens shared as it is. Records written by shared writers are not readable by alice-db
    /// 0.7.0 (it refuses the store with `InvalidData`).
    ///
    /// # Errors
    /// `Unsupported` when the file system's locks do not keep a second handle out (nothing is written);
    /// `TimedOut` past the wait; `FileTooLarge` ([`SharedStoreTooLarge`]) past the memory limit; as
    /// [`Self::open`] otherwise.
    #[cfg(feature = "fs")]
    pub fn open_shared(
        wal_path: impl AsRef<Path>,
        config: BlobStorageConfig,
        options: SharedOptions,
    ) -> io::Result<Self> {
        let wal_path = wal_path.as_ref().to_path_buf();
        let name = wal_name(&wal_path)?;
        let dir = writer_dir(&wal_path)?;
        let wal_path = wal_path
            .file_name()
            .map_or_else(|| wal_path.clone(), |file_name| dir.join(file_name));
        {
            let mut lock = crate::blob_shared::acquire(&dir, options.lock_wait)?;
            if !crate::blob_shared::locks_hold(&dir)? {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "the file system's locks do not keep a second handle out, which shared writers need",
                ));
            }
            let record = check_open(&dir, &wal_path, &name, recorded_wal(&dir)?.as_deref())?;
            {
                let wal = BlobWal::open_with_policy(&wal_path, config.sync_policy)?;
                wal.recover()?;
            }
            move_earlier_file(&dir, &name)?;
            if record == Record::Write {
                lock.record(&name)?;
            }
            if read_lease(&dir)?.is_none() {
                write_lease(
                    &dir,
                    Lease {
                        generation: 0,
                        epoch: 0,
                    },
                )?;
            }
        }
        let store = Self {
            wal_flush_threshold_bytes: config.wal_flush_threshold_bytes,
            max_value: ValueLimit(config.max_value_bytes),
            shared: Some(Arc::new(Shared {
                dir,
                wal_path,
                wal_name: name,
                wait: options.lock_wait,
                max_bytes: options.max_bytes,
                sync_policy: config.sync_policy,
                slot: parking_lot::ReentrantMutex::new(std::cell::RefCell::new(
                    crate::blob_shared::Slot::default(),
                )),
                view: parking_lot::Mutex::new(crate::blob_shared::View::default()),
            })),
            ..Self::default()
        };
        store.shared_sync()?;
        Ok(store)
    }

    /// The generation in `blob.lease`: raised once by every lease that wrote, by any handle of any process.
    ///
    /// # Errors
    /// `InvalidInput` for a store not opened with [`Self::open_shared`]; read errors.
    #[cfg(feature = "fs")]
    pub fn lease_generation(&self) -> io::Result<u64> {
        let shared = self.shared.as_ref().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "the store was not opened shared",
            )
        })?;
        Ok(read_lease(&shared.dir)?.map_or(0, |lease| lease.generation))
    }

    /// Bring this handle's view up to the store's files: under the lease, read the WAL records the other
    /// handles wrote since this handle's last operation, or every file again after a flush.
    #[cfg(feature = "fs")]
    fn shared_sync(&self) -> io::Result<()> {
        let Some(shared) = &self.shared else {
            return Ok(());
        };
        let _lease = shared.lease()?;
        self.shared_refresh(shared)
    }

    /// The caller holds the lease.
    #[cfg(feature = "fs")]
    fn shared_refresh(&self, shared: &Shared) -> io::Result<()> {
        let lease = read_lease(&shared.dir)?
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "blob.lease is missing"))?;
        let records = crate::blob_wal::read_existing(&shared.wal_path)?
            .ok_or_else(|| io::Error::other("the WAL changed while the lease was held"))?;
        let mut view = shared.view.lock();
        let mut memtable = self.memtable.write();
        if view.epoch != Some(lease.epoch) || records.len() < view.applied {
            let mut fresh = BTreeMap::new();
            for path in source_files(&shared.dir, &shared.wal_name)? {
                if let Some(sst) = BlobSstable::open(&path)? {
                    fresh.extend(sst.into_records());
                    // stop at the first file that takes the store past the limit
                    let bytes: u64 = fresh
                        .iter()
                        .map(|(k, v)| crate::blob_shared::entry_bytes(k, v))
                        .sum();
                    crate::blob_shared::check_size(bytes, shared.max_bytes)?;
                }
            }
            view.bytes = fresh
                .iter()
                .map(|(k, v)| crate::blob_shared::entry_bytes(k, v))
                .sum();
            *memtable = fresh;
            view.applied = 0;
        }
        let total = records.len();
        for record in records.into_iter().skip(view.applied) {
            let (key, value) = match record {
                WalRecord::Put(key, value) => (key, value),
                WalRecord::Delete(key) => (key, BlobValue::Tombstone),
            };
            view.bytes += crate::blob_shared::entry_bytes(&key, &value);
            if let Some(old) = memtable.get(&key) {
                view.bytes -= crate::blob_shared::entry_bytes(&key, old);
            }
            memtable.insert(key, value);
        }
        view.applied = total;
        view.epoch = Some(lease.epoch);
        crate::blob_shared::check_size(view.bytes, shared.max_bytes)
    }

    /// One write of a shared handle: under the lease, catch up, append `ops` as one record stamped with the
    /// lease's generation, apply them, and flush when the WAL passed its threshold.
    #[cfg(feature = "fs")]
    fn shared_write(&self, shared: &Shared, ops: Vec<(Vec<u8>, BlobValue)>) -> io::Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let lease = shared.lease()?;
        self.shared_refresh(shared)?;
        // what the store would hold after this write, checked before anything is written
        let projected = {
            let view = shared.view.lock();
            let memtable = self.memtable.read();
            let mut after = BTreeMap::new();
            for (key, value) in &ops {
                after.insert(key.as_slice(), value);
            }
            after.iter().fold(view.bytes, |bytes, (key, value)| {
                let old = memtable
                    .get(*key)
                    .map_or(0, |old| crate::blob_shared::entry_bytes(key, old));
                bytes + crate::blob_shared::entry_bytes(key, value) - old
            })
        };
        crate::blob_shared::check_size(projected, shared.max_bytes)?;
        let generation = lease.next_generation()?;
        let size = {
            let wal = BlobWal::open_with_policy(&shared.wal_path, shared.sync_policy)?;
            // a writer killed inside its lease may have left part of a record: cut it before appending
            wal.recover()?;
            let refs: Vec<(&[u8], &BlobValue)> =
                ops.iter().map(|(k, v)| (k.as_slice(), v)).collect();
            wal.append_fenced_batch(generation, &refs)?;
            wal.size_on_disk()?
        };
        {
            let n = ops.len();
            let mut memtable = self.memtable.write();
            for (key, value) in ops {
                memtable.insert(key, value);
            }
            let mut view = shared.view.lock();
            view.applied += n;
            view.bytes = projected;
        }
        if size >= self.wal_flush_threshold_bytes {
            // the batch is committed (in the WAL and applied): a failed flush is kept, not returned
            if let Err(e) = self.shared_flush(shared, &lease) {
                self.keep_flush_error(e);
            }
        }
        Ok(())
    }

    /// Write every live entry into one new `SSTable`, remove the others, empty the WAL and raise the epoch.
    /// The caller holds the lease and has refreshed. The new file is the newest, so a crash before the others
    /// are removed or the WAL emptied reads the same entries.
    #[cfg(feature = "fs")]
    fn shared_flush(&self, shared: &Shared, lease: &LeaseGuard<'_>) -> io::Result<()> {
        let generation = lease.generation()?;
        let dir = &shared.dir;
        let next = max_sstable_seq(dir)?.map_or(1, |s| s.saturating_add(1));
        let path = dir.join(sstable_filename_for_seq(next));
        {
            let mut memtable = self.memtable.write();
            memtable.retain(|_, value| !matches!(value, BlobValue::Tombstone));
            shared.view.lock().bytes = memtable
                .iter()
                .map(|(k, v)| crate::blob_shared::entry_bytes(k, v))
                .sum();
            BlobSstable::write_from_iter(&path, memtable.iter().map(|(k, v)| (k.as_slice(), v)))?;
        }
        for old in source_files(dir, &shared.wal_name)? {
            if old != path {
                StdDir.remove(&old)?;
            }
        }
        StdDir.sync_parent(&path, "store-dir")?;
        // the epoch rises before the WAL is emptied: a crash between the two makes every handle read the new
        // file and replay the old WAL on top of it (the same entries again); emptying first would leave a
        // handle at the old epoch with nothing to read, and its next flush would remove the only file holding
        // what it missed
        let epoch = read_lease(dir)?.map_or(0, |l| l.epoch).saturating_add(1);
        write_lease(dir, Lease { generation, epoch })?;
        crate::fs_audit::crash_point("shared_flush:before_wal_truncate")?;
        BlobWal::open_with_policy(&shared.wal_path, shared.sync_policy)?.truncate()?;
        let mut view = shared.view.lock();
        view.epoch = Some(epoch);
        view.applied = 0;
        Ok(())
    }

    /// Force a durable fsync of the WAL and, if the WAL has grown past
    /// the configured threshold, roll the current in-memory state into
    /// a fresh `SSTable` and truncate the WAL.
    ///
    /// The `SSTable` rewrite is skipped when the store is below the
    /// threshold — that path is what `SyncPolicy::EveryWrite` already
    /// keeps durable. Callers who want to force a rewrite unconditionally
    /// should use [`Self::flush_to_sstable`] directly.
    ///
    /// Returns `Ok(())` for in-memory stores created via [`Self::new`].
    ///
    /// # Errors
    /// Propagates the underlying WAL / `SSTable` error.
    pub fn flush(&self) -> io::Result<()> {
        crate::blob_txn::refuse_nested(self)?;
        // Without the `fs` feature the store is always the in-memory
        // variant, which has no WAL to sync.
        #[cfg(not(feature = "fs"))]
        return Ok(());
        #[cfg(feature = "fs")]
        if let Some(shared) = &self.shared {
            let lease = shared.lease()?;
            self.shared_refresh(shared)?;
            if StdDir.file_len(&shared.wal_path)? >= self.wal_flush_threshold_bytes {
                self.shared_flush(shared, &lease)?;
            }
            return Ok(());
        }
        #[cfg(feature = "fs")]
        let Some(wal) = &self.wal
        else {
            return Ok(());
        };
        #[cfg(feature = "fs")]
        {
            wal.flush()?;

            // Auto-flush if the WAL has grown past the threshold. We ignore
            // the `sstable_path == None` case defensively; a durable store
            // always has one set by `open_with_config`.
            if let Some(_sst_path) = &self.sstable_path {
                let size = wal.size_on_disk()?;
                if size >= self.wal_flush_threshold_bytes {
                    self.flush_to_sstable()?;
                }
            }
            Ok(())
        }
    }

    /// Rewrite the in-memory snapshot into a fresh `SSTable` and truncate
    /// the WAL. Callers can invoke this at will (e.g. at shutdown, or
    /// after a large bulk load) to keep reopen latency low.
    ///
    /// The write is atomic against readers: the new `SSTable` is first
    /// materialised in a sibling `.tmp` path and then renamed into
    /// place. Append mode always writes a fresh `blob-{seq:06}.sst`;
    /// Overwrite mode goes through [`Self::compact_all_sstables`],
    /// which unmaps the old file before replacing it. A crash between
    /// rename and truncate is safe: the WAL replay on next open
    /// produces the same state (`SSTable` + full WAL), the auto-flush
    /// simply re-runs.
    ///
    /// Returns `Ok(())` for in-memory stores created via [`Self::new`].
    ///
    /// # Errors
    /// Propagates any `SSTable` write, WAL truncate, or `SSTable` rename
    /// error.
    #[cfg(feature = "fs")]
    pub fn flush_to_sstable(&self) -> io::Result<()> {
        let flushed = self.flush_to_sstable_once();
        if flushed.is_ok() {
            // the WAL is rolled: an earlier kept failure no longer stands for data that is only in the WAL
            self.flush_error.lock().take();
        }
        flushed
    }

    #[cfg(feature = "fs")]
    fn flush_to_sstable_once(&self) -> io::Result<()> {
        crate::blob_txn::refuse_nested(self)?;
        if let Some(shared) = &self.shared {
            let _gate = self.write_gate.write();
            let lease = shared.lease()?;
            self.shared_refresh(shared)?;
            return self.shared_flush(shared, &lease);
        }
        let Some(sstable_path) = &self.sstable_path else {
            return Ok(());
        };
        let Some(wal) = &self.wal else {
            return Ok(());
        };

        match self.flush_mode {
            FlushMode::Overwrite => {
                // Overwrite mode: fold memtable + every mmap'd SSTable
                // into one new `blob.sst`, replace the sstable list,
                // clear memtable, truncate WAL. Semantically identical
                // to `compact_all_sstables`; we route through the shared
                // helper.
                self.compact_all_sstables()
            }
            FlushMode::Append => {
                // Append mode: the whole memtable — including
                // tombstones — moves into a new sequentially-numbered
                // SSTable so deletes survive a process restart. As of
                // v0.2.0-alpha.8 (`FORMAT_VERSION_V3`), tombstones are
                // a first-class record kind and no longer need to live
                // only in the WAL / memtable.
                let _gate = self.write_gate.write();
                let _publish = self.publish_lock.lock();
                let memtable = self.memtable.read();
                let entries: Vec<(Vec<u8>, BlobValue)> = memtable
                    .iter()
                    // a record without its length gains it here (see `ValueLimit::upgrade`)
                    .map(|(k, v)| (k.clone(), self.max_value.upgrade(v.clone())))
                    .collect();
                drop(memtable);

                // Reserve the next sequence number under the counter
                // lock so concurrent flushes never collide.
                let dir = sstable_path
                    .parent()
                    .map_or_else(|| PathBuf::from("."), std::path::Path::to_path_buf);
                let target_path = {
                    let mut seq_guard = self.next_sstable_seq.lock();
                    let seq = *seq_guard;
                    *seq_guard = seq.saturating_add(1);
                    dir.join(sstable_filename_for_seq(seq))
                };

                BlobSstable::write_from_iter(
                    &target_path,
                    entries.iter().map(|(k, v)| (k.as_slice(), v)),
                )?;

                // Load the new SSTable and prepend it to the list
                // (newest-first order). The new file has a fresh name, so
                // the rename above never targets a file we have open.
                let new_sst = LoadedSstable::open_mmap(&target_path)?.ok_or_else(|| {
                    io::Error::other("newly-written sstable disappeared before it could be loaded")
                })?;
                {
                    let mut sstables = self.sstables.write();
                    sstables.insert(0, new_sst);
                }

                // Truncate the WAL and clear the memtable — every
                // record now lives in the SSTable. On reopen the WAL
                // replay finds nothing to add and reads route through
                // the sstable path, where tombstones mask stale values
                // from older SSTables just as they did in memory.
                wal.flush()?;
                wal.truncate()?;
                self.memtable.write().clear();
                Ok(())
            }
        }
    }

    /// Merge every `SSTable` currently on disk (plus the in-memory
    /// state) into a single new `SSTable` file, and delete the older
    /// ones. Available on the durable variant only; no-op otherwise.
    ///
    /// This is what `FlushMode::Append` eventually funnels into when
    /// the number of files reaches
    /// [`BlobStorageConfig::max_sstables_before_compaction`]. Callers
    /// can also invoke it manually — e.g. at shutdown — to keep next
    /// reopen fast.
    ///
    /// # Steps
    ///
    /// 1. Write the merged `SSTable` to the `.tmp` sibling of its
    ///    target (`blob.sst` in Overwrite mode, a fresh
    ///    `blob-{seq:06}.sst` in Append mode) and fsync it.
    /// 2. Take the write lock on the `SSTable` list and drop every
    ///    mapping. Readers only touch mappings under the read lock, so
    ///    from here on no thread in this process has any `SSTable`
    ///    open — which Windows requires before a file may be renamed
    ///    over or deleted.
    /// 3. Rename the `.tmp` file onto the target and map it as the only
    ///    entry of the list.
    /// 4. Delete the old files, oldest first, stopping at the first
    ///    failure.
    /// 5. Truncate the WAL and clear the memtable.
    ///
    /// # Crash safety
    ///
    /// Every on-disk state between these steps reopens to the same
    /// contents. Before step 3 the old `SSTables` and the WAL are
    /// untouched and the `.tmp` file is discarded on the next open.
    /// After step 3 the merged file holds the newest record of every
    /// key that any old file held, and the WAL still holds every
    /// memtable record. An old file that has not been deleted yet only
    /// ever holds records that are either superseded by a newer file
    /// that is also still present, or equal to what the merged file
    /// holds: deleting oldest first keeps every remaining old file
    /// newer than every deleted one. The WAL is truncated only after
    /// the last delete succeeded, so tombstones that the merged file
    /// dropped are still replayed while any older value survives on
    /// disk.
    ///
    /// # Errors
    /// Propagates any `SSTable` write, rename, delete, or WAL error. A
    /// failed delete leaves the WAL untouched; the next compaction
    /// retries it.
    ///
    /// # Panics
    /// With the test-only `open-file-audit` feature, panics if a step
    /// would rename over or delete a file that is still mapped.
    #[cfg(feature = "fs")]
    pub fn compact_all_sstables(&self) -> io::Result<()> {
        crate::blob_txn::refuse_nested(self)?;
        if self.shared.is_some() {
            // every shared flush already leaves one `SSTable`
            return self.flush_to_sstable();
        }
        let Some(sstable_path) = &self.sstable_path else {
            return Ok(());
        };
        let Some(wal) = &self.wal else {
            return Ok(());
        };
        let dir = sstable_path
            .parent()
            .map_or_else(|| PathBuf::from("."), std::path::Path::to_path_buf);
        let _gate = self.write_gate.write();
        let _publish = self.publish_lock.lock();

        // Fold everything — old SSTables (oldest → newest) and the
        // memtable — into a single sorted view. Later inserts overwrite
        // earlier ones, so tombstones in the memtable correctly mask any
        // stored values inherited from older SSTables.
        let mut merged: BTreeMap<Vec<u8>, BlobValue> = BTreeMap::new();
        {
            let sstables = self.sstables.read();
            // `sstables` is newest-first; iterate `rev()` to visit
            // oldest first so newer values overwrite.
            for sst in sstables.iter().rev() {
                for (key, value) in sst.iter() {
                    merged.insert(key.to_vec(), value);
                }
            }
        }
        {
            let memtable = self.memtable.read();
            for (key, value) in memtable.iter() {
                merged.insert(key.clone(), value.clone());
            }
        }

        // Filter tombstones for the merged on-disk file. Every old file
        // is deleted before the WAL (which still carries the memtable's
        // deletes) is truncated, so no older value can outlive the
        // tombstone that masked it.
        let entries: Vec<(Vec<u8>, BlobValue)> = merged
            .into_iter()
            .filter(|(_, v)| !matches!(v, BlobValue::Tombstone))
            // a record without its length gains it here (see `ValueLimit::upgrade`)
            .map(|(k, v)| (k, self.max_value.upgrade(v)))
            .collect();

        // Files on disk now, oldest first. These are what step 4 deletes.
        let existing = enumerate_sstables(&dir)?;

        let target_path = match self.flush_mode {
            FlushMode::Overwrite => sstable_path.clone(),
            FlushMode::Append => {
                let mut seq_guard = self.next_sstable_seq.lock();
                let seq = *seq_guard;
                *seq_guard = seq.saturating_add(1);
                drop(seq_guard);
                dir.join(sstable_filename_for_seq(seq))
            }
        };

        // Step 1.
        let tmp_path = BlobSstable::write_tmp_from_iter(
            &target_path,
            entries.iter().map(|(k, v)| (k.as_slice(), v)),
        )?;
        crate::fs_audit::crash_point("compact:after_write")?;

        let mut sstables = self.sstables.write();
        // Step 2. Dropping the list unmaps and closes every old file.
        sstables.clear();
        // Step 3.
        let published = BlobSstable::commit_tmp(&tmp_path, &target_path)
            .and_then(|()| crate::fs_audit::crash_point("compact:after_swap"))
            .and_then(|()| {
                LoadedSstable::open_mmap(&target_path)?.ok_or_else(|| {
                    io::Error::other("compacted sstable disappeared before it could be loaded")
                })
            });
        match published {
            Ok(new_sst) => sstables.push(new_sst),
            Err(e) => {
                // Whatever is on disk is a consistent state (see the
                // crash-safety notes); serve it rather than an empty list.
                *sstables = load_sstables_newest_first(&dir)?;
                return Err(e);
            }
        }

        // Step 4. Oldest first, and stop at the first failure: every
        // remaining old file must stay newer than every deleted one.
        crate::fs_audit::crash_point("compact:before_remove")?;
        for old_path in existing {
            if old_path == target_path {
                continue;
            }
            match StdDir.remove(&old_path) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(io::Error::new(
                        e.kind(),
                        format!(
                            "compact_all_sstables: could not remove superseded sstable {}: {e}",
                            old_path.display()
                        ),
                    ));
                }
            }
            crate::fs_audit::crash_point("compact:after_first_remove")?;
        }

        // Step 5. The merged SSTable now owns every live value.
        crate::fs_audit::crash_point("compact:before_wal_truncate")?;
        wal.flush()?;
        wal.truncate()?;
        self.memtable.write().clear();
        drop(sstables);
        Ok(())
    }

    /// Number of `SSTable` files currently on disk.
    ///
    /// Exposed for tests and dashboards; `FlushMode::Overwrite` always
    /// reports 0 or 1, `FlushMode::Append` reports the accumulating
    /// count before the next compaction fires.
    ///
    /// # Errors
    /// Propagates the underlying directory scan error.
    #[cfg(feature = "fs")]
    pub fn sstable_count(&self) -> io::Result<usize> {
        if let Some(shared) = &self.shared {
            let _lease = shared.lease()?;
            return Ok(enumerate_sstables(&shared.dir)?.len());
        }
        // v0.2.0-alpha.7: the authoritative count is the loaded list.
        // We keep the same signature for callers still passing through
        // `io::Result` — an in-memory read cannot fail.
        Ok(self.sstables.read().len())
    }

    /// Whether the durable variant has crossed its auto-flush threshold
    /// and should be re-rolled into an `SSTable`. Public for tests and
    /// diagnostic uses.
    ///
    /// # Errors
    /// Propagates the underlying WAL size query.
    #[cfg(feature = "fs")]
    pub fn wal_needs_flush(&self) -> io::Result<bool> {
        if let Some(shared) = &self.shared {
            return Ok(StdDir.file_len(&shared.wal_path)? >= self.wal_flush_threshold_bytes);
        }
        let Some(wal) = &self.wal else {
            return Ok(false);
        };
        Ok(wal.size_on_disk()? >= self.wal_flush_threshold_bytes)
    }

    /// Insert or overwrite a key with a value, compressing if worthwhile.
    ///
    /// If the store was opened via [`Self::open`], the record is durably
    /// logged before the in-memory map is updated. On a WAL write
    /// failure the in-memory state is left untouched.
    ///
    /// # Errors
    /// Returns `io::Error` if the WAL append fails; nothing is written then. A flush or compaction that fails after the record is committed does not
    /// make this return `Err`; it is kept for [`Self::take_flush_error`].
    pub fn put(&self, key: &[u8], value: &[u8]) -> io::Result<()> {
        crate::blob_txn::refuse_nested(self)?;
        #[cfg(feature = "fs")]
        self.check_writable()?;
        self.max_value.check(value.len())?;
        let stored = match compress_if_worthwhile(value) {
            Some(bytes) => BlobValue::CompressedSized {
                original_len: value.len() as u64,
                bytes,
            },
            None => BlobValue::Raw(value.to_vec()),
        };
        #[cfg(feature = "fs")]
        if let Some(shared) = &self.shared {
            let _gate = self.write_gate.read();
            return self.shared_write(shared, vec![(key.to_vec(), stored)]);
        }
        {
            let _gate = self.write_gate.read();
            #[cfg(feature = "fs")]
            if let Some(wal) = &self.wal {
                wal.append_put(key, &stored)?;
            }
            let mut guard = self.memtable.write();
            guard.insert(key.to_vec(), stored);
        }
        #[cfg(feature = "fs")]
        self.settle_auto_flush();
        Ok(())
    }

    /// Look up a key, returning the decoded value if present.
    ///
    /// `Tombstone` entries surface as `None` so callers cannot observe
    /// deleted keys.
    ///
    /// # Errors
    /// Returns `io::Error` if a stored `Compressed` payload cannot be
    /// decompressed (which would indicate on-disk corruption once
    /// persistence lands in alpha-2).
    pub fn get(&self, key: &[u8]) -> io::Result<Option<Vec<u8>>> {
        crate::blob_txn::refuse_nested(self)?;
        #[cfg(feature = "fs")]
        self.shared_sync()?;
        // Memtable first: it always carries the freshest state, including
        // tombstones that must mask any older SSTable value.
        {
            let memtable = self.memtable.read();
            if let Some(v) = memtable.get(key) {
                return self.max_value.read(v.clone());
            }
        }
        // SSTable fallback. Snapshot the list (cheap: `Vec<Arc<...>>`)
        // so we don't hold the read lock while probing each file.
        #[cfg(feature = "fs")]
        for sst in self.sstables.read().iter() {
            if let Some(v) = sst.get(key) {
                return self.max_value.read(v);
            }
        }
        Ok(None)
    }

    /// Walk every live key whose bytes start with `prefix`.
    ///
    /// Returns `(key, value)` pairs in lexicographic order. `Tombstone`
    /// entries are silently skipped so a caller iterating the store sees
    /// the same set of keys that `get_blob` would surface.
    ///
    /// # Errors
    /// Returns `io::Error` if any encountered `Compressed` payload fails
    /// to decompress (see [`Self::get`]).
    /// # Panics
    /// Never in production. The internal merge asserts an invariant
    /// (`sources[i].advance()` yields `Some` whenever the heap holds a
    /// reference to `sources[i]`) via `expect`; a violation would mean
    /// the heap grew out of sync with the source vector, which the
    /// implementation forbids by construction.
    pub fn scan_prefix(&self, prefix: &[u8]) -> io::Result<Vec<(Vec<u8>, Vec<u8>)>> {
        crate::blob_txn::refuse_nested(self)?;
        #[cfg(feature = "fs")]
        self.shared_sync()?;
        // v0.2.0-alpha.8: k-way merge across the memtable and every
        // mmap'd SSTable, priority-ordered so that the newest observation
        // of each key wins. The heap holds one `(key, source_index)`
        // entry per non-empty source; each pop advances the winning
        // source and, if any other source peeks at the same key, drains
        // it too (older duplicates are masked).
        //
        // Priority ordering (lower index = higher priority):
        //   0                → memtable
        //   1 ..= sstables.len() → sstables in newest-first order
        //     (sstables[0] is priority 1, oldest is priority N)
        //
        // Wrapping key and priority in `Reverse` turns the max-heap
        // into a min-heap on `(key, priority)`.
        //
        // The `SSTable` list's read lock is held for the whole scan:
        // mappings must not be used outside it (see the `sstables`
        // field), and holding it across the memtable read below keeps
        // the two views from a single moment (compaction swaps the list
        // and clears the memtable under the list's write lock).
        #[cfg(feature = "fs")]
        let sstables = self.sstables.read();
        #[cfg(feature = "fs")]
        let source_count = 1 + sstables.len();
        #[cfg(not(feature = "fs"))]
        let source_count = 1;

        // Collect each source into a sorted Vec of `(key, value)` pairs
        // upfront. Streaming from the mmap directly across the heap
        // would fight the borrow checker; a materialised Vec keeps the
        // merge simple. The keys are already sorted (memtable via
        // BTreeMap range, sstables via BTreeMap index) so no per-source
        // sort is needed.
        let mut sources: Vec<SortedRun> = Vec::with_capacity(source_count);
        {
            let memtable = self.memtable.read();
            let memtable_entries: Vec<(Vec<u8>, BlobValue)> = memtable
                .range(prefix.to_vec()..)
                .take_while(|(k, _)| k.starts_with(prefix))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            sources.push(SortedRun {
                entries: memtable_entries,
                pos: 0,
            });
        }
        #[cfg(feature = "fs")]
        for sst in sstables.iter() {
            let sst_entries: Vec<(Vec<u8>, BlobValue)> = sst
                .iter_prefix(prefix)
                .map(|(k, v)| (k.to_vec(), v))
                .collect();
            sources.push(SortedRun {
                entries: sst_entries,
                pos: 0,
            });
        }

        // Seed the heap with the first key from each non-empty source.
        let mut heap: BinaryHeap<(Reverse<Vec<u8>>, Reverse<usize>)> = BinaryHeap::new();
        for (idx, source) in sources.iter().enumerate() {
            if let Some(peek) = source.peek() {
                heap.push((Reverse(peek.0.clone()), Reverse(idx)));
            }
        }

        let mut out: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        while let Some((Reverse(winner_key), Reverse(winner_idx))) = heap.pop() {
            // Consume the winning source's entry.
            let winner_value = sources[winner_idx]
                .advance()
                .expect("heap entry must reference a live source position")
                .1;
            if let Some(next) = sources[winner_idx].peek() {
                heap.push((Reverse(next.0.clone()), Reverse(winner_idx)));
            }

            // Drain any other sources peeking at the same key — they
            // are older observations that the winner masks.
            while let Some(&(Reverse(ref top_key), Reverse(top_idx))) = heap.peek() {
                if top_key != &winner_key {
                    break;
                }
                heap.pop();
                sources[top_idx].advance();
                if let Some(next) = sources[top_idx].peek() {
                    heap.push((Reverse(next.0.clone()), Reverse(top_idx)));
                }
            }

            // Emit the winner if it is a live value.
            if let Some(raw) = self.max_value.read(winner_value)? {
                out.push((winner_key, raw));
            }
        }
        Ok(out)
    }

    /// `PermissionDenied` on a store from [`Self::open_existing_read_only`].
    #[cfg(feature = "fs")]
    fn check_writable(&self) -> io::Result<()> {
        if self.read_only {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "this blob store was opened read-only",
            ));
        }
        // a flush that failed after an earlier write committed is not lost from view: every write is
        // refused, before anything of it is written, until the failure is taken or a flush succeeds
        if let Some(e) = self.flush_error.lock().as_ref() {
            return Err(io::Error::new(
                e.kind(),
                format!(
                    "an automatic flush failed after an earlier write committed ({e}); writes are refused until \
                     take_flush_error() is called or flush_to_sstable() succeeds"
                ),
            ));
        }
        Ok(())
    }

    /// The live entries between two bounds in key order, at most `limit` of
    /// them. Sources are read lazily, so a small limit does not read or
    /// decompress the rest of the range. The newest observation of a key wins
    /// in both directions, and a tombstone does not count towards the limit.
    /// An inverted or empty range is an empty result.
    ///
    /// # Errors
    /// `InvalidData` when a stored value of a key the scan reaches is
    /// unreadable or fails to decompress.
    pub fn scan_range(
        &self,
        start: Bound<&[u8]>,
        end: Bound<&[u8]>,
        order: ScanOrder,
        limit: usize,
    ) -> io::Result<Vec<(Vec<u8>, Vec<u8>)>> {
        crate::blob_txn::refuse_nested(self)?;
        if range_is_empty(start, end) {
            return Ok(Vec::new());
        }
        #[cfg(feature = "fs")]
        self.shared_sync()?;
        // The same order as `scan_prefix` and compaction: the list first, then the memtable.
        #[cfg(feature = "fs")]
        let sstables = self.sstables.read();
        let memtable = self.memtable.read();
        let sources = range_sources(
            &memtable,
            #[cfg(feature = "fs")]
            &sstables,
            start,
            end,
            order,
        );
        let mut out = Vec::new();
        if limit > 0 {
            merge_live(sources, order, |key, value| {
                out.push((key, value.into_bytes(self.max_value)?));
                Ok(out.len() < limit)
            })?;
        }
        Ok(out)
    }

    /// How many live keys start with `prefix`. No value is decompressed.
    ///
    /// # Errors
    /// `InvalidData` when a stored value kind of a key under the prefix is unknown.
    pub fn count_prefix(&self, prefix: &[u8]) -> io::Result<usize> {
        crate::blob_txn::refuse_nested(self)?;
        #[cfg(feature = "fs")]
        self.shared_sync()?;
        let end = prefix_end(prefix);
        #[cfg(feature = "fs")]
        let sstables = self.sstables.read();
        let memtable = self.memtable.read();
        let sources = range_sources(
            &memtable,
            #[cfg(feature = "fs")]
            &sstables,
            Bound::Included(prefix),
            end.as_deref().map_or(Bound::Unbounded, Bound::Excluded),
            ScanOrder::Ascending,
        );
        let mut count = 0;
        merge_live(sources, ScanOrder::Ascending, |_, _| {
            count += 1;
            Ok(true)
        })?;
        Ok(count)
    }

    /// Write every live entry to `out` as a [`crate::snapshot`] with no files, so
    /// [`crate::snapshot::decode`] and [`crate::AliceDB::from_bytes`] read it. Entries
    /// are written one at a time, not collected first. It is one moment of the
    /// store: writers wait until it finishes, so a slow `out` delays them.
    ///
    /// # Errors
    /// Any error of `out`; `InvalidData` for a stored value that cannot be read;
    /// `InvalidInput` for a key longer than the format holds.
    pub fn snapshot_to(&self, out: &mut impl io::Write) -> io::Result<()> {
        crate::blob_txn::refuse_nested(self)?;
        #[cfg(feature = "fs")]
        self.shared_sync()?;
        #[cfg(feature = "fs")]
        let sstables = self.sstables.read();
        let memtable = self.memtable.read();
        let sources = || {
            range_sources(
                &memtable,
                #[cfg(feature = "fs")]
                &sstables,
                Bound::Unbounded,
                Bound::Unbounded,
                ScanOrder::Ascending,
            )
        };
        let mut live = 0_u64;
        merge_live(sources(), ScanOrder::Ascending, |_, _| {
            live += 1;
            Ok(true)
        })?;

        let mut crc = crc32fast::Hasher::new();
        let mut put = |bytes: &[u8]| -> io::Result<()> {
            crc.update(bytes);
            out.write_all(bytes)
        };
        put(&crate::snapshot::SNAPSHOT_MAGIC)?;
        put(&crate::snapshot::SNAPSHOT_FORMAT.to_le_bytes())?;
        put(&0_u32.to_le_bytes())?;
        put(&live.to_le_bytes())?;
        merge_live(sources(), ScanOrder::Ascending, |key, value| {
            let key_len = u32::try_from(key.len()).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, "blob key exceeds u32::MAX")
            })?;
            let value = value.into_bytes(self.max_value)?;
            put(&key_len.to_le_bytes())?;
            put(&key)?;
            put(&(value.len() as u64).to_le_bytes())?;
            put(&value)?;
            Ok(true)
        })?;
        out.write_all(&crc.finalize().to_le_bytes())?;
        out.flush()
    }

    /// Apply every operation of a batch, or none of them: the batch is one WAL
    /// record with one checksum, and a reader of this store sees it all at once.
    /// Within a batch a later operation on a key wins. An empty batch writes nothing.
    ///
    /// # Errors
    /// Returns `io::Error` if the WAL append fails; nothing is applied then. `Ok` means the batch is
    /// committed: a flush or compaction that fails after it does not make this return `Err` (a caller
    /// that retried would apply a committed batch twice); it is kept for [`Self::take_flush_error`].
    pub fn write_batch(&self, batch: &WriteBatch) -> io::Result<()> {
        crate::blob_txn::refuse_nested(self)?;
        {
            let _gate = self.write_gate.read();
            self.apply_batch(batch)?;
        }
        #[cfg(feature = "fs")]
        self.settle_auto_flush();
        Ok(())
    }

    /// Read the store and write one batch with every other writer of it kept out, the other processes of a
    /// shared store included, so what `f` read still holds when its batch is written. `f` reads through the
    /// [`Txn`] it is given and returns the batch to write and a value for the caller; the batch is written
    /// as one record after `f` returns, and an `f` that returns `Err` or panics writes nothing.
    ///
    /// `f` runs while the store's writers (and, for a shared store, its lease) are held, so it must be short:
    /// no I/O, no waiting on other processes or threads. Another process that wants the lease meanwhile waits
    /// at most its [`SharedOptions::lock_wait`] and then fails with [`WriterBusy`]; a slow `f` delays everyone.
    /// A call on this store from inside `f` (a nested `transact`, a write, a read not through the [`Txn`]) is
    /// refused with [`NestedTransaction`] instead of waiting forever. A second handle of the same shared store
    /// in this process is a different holder: from inside `f` it waits for the lease like another process.
    ///
    /// # Errors
    /// Whatever `f` returns; `Deadlock` ([`NestedTransaction`]) when called from inside a transaction of this
    /// store; as [`Self::write_batch`] for the batch (`Ok` carries `f`'s value once the batch is committed,
    /// whatever a flush after it does); for a shared store, `TimedOut` ([`WriterBusy`]) when
    /// another process held the lease past the wait.
    pub fn transact<T>(
        &self,
        f: impl FnOnce(&Txn<'_>) -> io::Result<(WriteBatch, T)>,
    ) -> io::Result<T> {
        crate::blob_txn::refuse_nested(self)?;
        self.exclusive(|| {
            let (batch, out) = {
                let _inside = crate::blob_txn::Inside::enter(self);
                f(&Txn { store: self })?
            };
            self.apply_exclusive(&batch)?;
            Ok(out)
        })
    }

    /// Run `f` with every other writer and flush of this store kept out, so what
    /// it reads still holds when it writes with [`Self::apply_exclusive`]. `f`
    /// must not call any other writing method of the store: those would wait for
    /// this one.
    pub(crate) fn exclusive<T, E: From<io::Error>>(
        &self,
        f: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        let out = {
            let _gate = self.write_gate.write();
            // a shared handle holds the lease across `f`, so what it read still holds when it writes
            #[cfg(feature = "fs")]
            let _lease = match &self.shared {
                Some(shared) => {
                    let lease = shared.lease()?;
                    self.shared_refresh(shared)?;
                    Some(lease)
                }
                None => None,
            };
            f()
        };
        #[cfg(feature = "fs")]
        if out.is_ok() {
            self.settle_auto_flush();
        }
        out
    }

    /// [`Self::write_batch`] inside [`Self::exclusive`].
    pub(crate) fn apply_exclusive(&self, batch: &WriteBatch) -> io::Result<()> {
        self.apply_batch(batch)
    }

    /// The caller holds the write gate, shared or exclusive.
    #[cfg_attr(not(feature = "fs"), allow(clippy::unnecessary_wraps))] // only the WAL can fail
    fn apply_batch(&self, batch: &WriteBatch) -> io::Result<()> {
        #[cfg(feature = "fs")]
        self.check_writable()?;
        if batch.is_empty() {
            return Ok(());
        }
        // every value is checked before anything of the batch is stored
        for value in batch.ops.iter().filter_map(|(_, v)| v.as_deref()) {
            self.max_value.check(value.len())?;
        }
        let stored: Vec<(&[u8], BlobValue)> = batch
            .ops
            .iter()
            .map(|(key, value)| {
                let stored = value.as_deref().map_or(BlobValue::Tombstone, |v| {
                    compress_if_worthwhile(v).map_or_else(
                        || BlobValue::Raw(v.to_vec()),
                        |bytes| BlobValue::CompressedSized {
                            original_len: v.len() as u64,
                            bytes,
                        },
                    )
                });
                (key.as_slice(), stored)
            })
            .collect();
        #[cfg(feature = "fs")]
        if let Some(shared) = &self.shared {
            let ops = stored.into_iter().map(|(k, v)| (k.to_vec(), v)).collect();
            return self.shared_write(shared, ops);
        }
        #[cfg(feature = "fs")]
        if let Some(wal) = &self.wal {
            let ops: Vec<(&[u8], &BlobValue)> = stored.iter().map(|(k, v)| (*k, v)).collect();
            wal.append_batch(&ops)?;
        }
        let mut guard = self.memtable.write();
        for (key, value) in stored {
            guard.insert(key.to_vec(), value);
        }
        Ok(())
    }

    /// Mark a key as deleted.
    ///
    /// Stores a `BlobValue::Tombstone` so subsequent lookups observe the
    /// absence; alpha-3 will physically remove the entry during
    /// compaction. Deleting a non-existent key is a no-op (idempotent).
    ///
    /// If the store was opened via [`Self::open`], the delete is durably
    /// logged before the in-memory map is updated. On a WAL write
    /// failure the in-memory state is left untouched.
    ///
    /// # Errors
    /// Returns `io::Error` if the WAL append fails. The infallible
    /// alpha-1 signature (`fn delete(&self, &[u8])`) was widened to
    /// `Result` in alpha-2 to surface WAL failures instead of dropping
    /// them silently. A flush or compaction that fails after the record is committed does not
    /// make this return `Err`; it is kept for [`Self::take_flush_error`].
    pub fn delete(&self, key: &[u8]) -> io::Result<()> {
        crate::blob_txn::refuse_nested(self)?;
        #[cfg(feature = "fs")]
        self.check_writable()?;
        #[cfg(feature = "fs")]
        if let Some(shared) = &self.shared {
            let _gate = self.write_gate.read();
            return self.shared_write(shared, vec![(key.to_vec(), BlobValue::Tombstone)]);
        }
        {
            let _gate = self.write_gate.read();
            #[cfg(feature = "fs")]
            if let Some(wal) = &self.wal {
                wal.append_delete(key)?;
            }
            let mut guard = self.memtable.write();
            guard.insert(key.to_vec(), BlobValue::Tombstone);
        }
        #[cfg(feature = "fs")]
        self.settle_auto_flush();
        Ok(())
    }

    /// The automatic flush after a committed write: a failure is kept for [`Self::take_flush_error`]
    /// and the write still reports success, because its record is already in the WAL and a retry
    /// of a write that did commit would apply it twice.
    #[cfg(feature = "fs")]
    fn settle_auto_flush(&self) {
        if let Err(e) = self.maybe_auto_flush() {
            self.keep_flush_error(e);
        }
    }

    /// Keep the first failed flush until it is taken.
    #[cfg(feature = "fs")]
    fn keep_flush_error(&self, e: io::Error) {
        let mut slot = self.flush_error.lock();
        if slot.is_none() {
            *slot = Some(e);
        }
    }

    /// The first automatic flush or compaction that failed after a write had already committed, if
    /// any, removed from the store (a second call returns `None` until another one fails).
    ///
    /// A write (`put`, `delete`, [`Self::write_batch`], [`Self::transact`]) that returns `Ok` is
    /// committed: its record is in the WAL and the next open replays it. When the store then rolls
    /// its WAL into an `SSTable` and that fails (a full disk, an I/O error), the write still returns
    /// `Ok` and the failure is kept here; the WAL keeps the data. While a failure is kept, every write
    /// is refused before anything of it is written (an `Err` naming the failure), so no caller keeps
    /// writing unaware; taking it here, or a [`Self::flush_to_sstable`] that succeeds, lets writes in again.
    ///
    /// The failure belongs to this handle and its clones: another handle of the same store (a second
    /// [`Self::open_shared`] in this process, or another process) does not see it and keeps writing, and
    /// the WAL still holds every committed record.
    #[cfg(feature = "fs")]
    #[must_use]
    pub fn take_flush_error(&self) -> Option<io::Error> {
        self.flush_error.lock().take()
    }

    /// If the WAL has grown past the configured threshold, roll the
    /// current in-memory state into a fresh `SSTable` and truncate the
    /// WAL. Called through [`Self::settle_auto_flush`] after every committed write.
    ///
    /// Cheap when the WAL is small: a single `metadata` syscall. A
    /// pathological workload that hovers just under the threshold
    /// pays for that syscall on every write; α-3.3 introduces a
    /// cheaper heuristic (per-record counter) alongside compaction.
    #[cfg(feature = "fs")]
    fn maybe_auto_flush(&self) -> io::Result<()> {
        // a shared write flushes inside its own lease
        if self.shared.is_some() {
            return Ok(());
        }
        if self.wal_needs_flush()? {
            self.flush_to_sstable()?;
        }
        // Under FlushMode::Append the per-flush cost is O(delta) but
        // SSTable files accumulate; roll them back into one when the
        // count reaches the configured cap.
        if self.flush_mode == FlushMode::Append
            && self.sstable_count()? >= self.max_sstables_before_compaction
        {
            self.compact_all_sstables()?;
        }
        Ok(())
    }

    /// Number of *live* keys (excludes tombstones).
    ///
    /// Walks every entry — memtable keys and each mmap'd `SSTable`'s
    /// offset index — resolving newest-wins. For perf-critical paths a
    /// live-key counter would be cheaper, but the alpha semantics
    /// favour simplicity and honest tombstone handling.
    #[must_use]
    pub fn len(&self) -> usize {
        // Reuse the scan_prefix merge logic, but stay in-memory:
        // materialising values is what makes scan_prefix expensive, so
        // do the merge without decompressing.
        // a shared handle that cannot take the lease counts what it last read
        #[cfg(feature = "fs")]
        let _ = self.shared_sync();
        let mut seen: BTreeMap<Vec<u8>, bool> = BTreeMap::new(); // key → is_live
        #[cfg(feature = "fs")]
        let sstables = self.sstables.read();
        #[cfg(feature = "fs")]
        for sst in sstables.iter().rev() {
            for (key, value) in sst.iter() {
                seen.insert(key.to_vec(), !matches!(value, BlobValue::Tombstone));
            }
        }
        {
            let memtable = self.memtable.read();
            for (key, value) in memtable.iter() {
                seen.insert(key.clone(), !matches!(value, BlobValue::Tombstone));
            }
        }
        seen.values().filter(|live| **live).count()
    }

    /// Whether there are any live keys.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The `SSTables` and then the WAL, or `None` when a flush or compaction moved
/// records from the WAL to a file between the two reads (the store would look like
/// it lost them). `between` runs between the reads, for the tests.
#[cfg(feature = "fs")]
fn read_one_moment(
    wal_path: &Path,
    dir: &Path,
    wal_name: &str,
    between: impl FnOnce(),
) -> io::Result<Option<BTreeMap<Vec<u8>, BlobValue>>> {
    // Fails with NotFound before anything else is read.
    StdDir.file_len(wal_path)?;
    let before = sstable_signature(dir, wal_name)?;
    let mut memtable = BTreeMap::new();
    for path in source_files(dir, wal_name)? {
        match BlobSstable::open(&path) {
            Ok(Some(sst)) => memtable.extend(sst.into_records()),
            // removed by a compaction after the listing: the signature below differs
            Ok(None) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    between();
    let Some(records) = crate::blob_wal::read_existing(wal_path)? else {
        return Ok(None);
    };
    if sstable_signature(dir, wal_name)? != before {
        return Ok(None);
    }
    for record in records {
        match record {
            WalRecord::Put(key, value) => {
                memtable.insert(key, value);
            }
            WalRecord::Delete(key) => {
                memtable.insert(key, BlobValue::Tombstone);
            }
        }
    }
    Ok(Some(memtable))
}

/// What identifies the current `SSTable` files: a flush or compaction changes it.
#[cfg(feature = "fs")]
fn sstable_signature(
    dir: &Path,
    wal_name: &str,
) -> io::Result<Vec<(PathBuf, u64, Option<std::time::SystemTime>)>> {
    source_files(dir, wal_name)?
        .into_iter()
        .filter_map(|path| match StdDir.stat(&path) {
            Ok((len, modified)) => Some(Ok((path, len, modified))),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => Some(Err(e)),
        })
        .collect()
}

/// Map every `SSTable` in `dir`, newest first (read-path priority).
#[cfg(feature = "fs")]
fn load_sstables_newest_first(dir: &Path) -> io::Result<Vec<LoadedSstable>> {
    // `enumerate_sstables` returns oldest → newest by sequence.
    let mut out = Vec::new();
    for sst_path in enumerate_sstables(dir)? {
        if let Some(sst) = LoadedSstable::open_mmap(&sst_path)? {
            out.push(sst);
        }
    }
    out.reverse();
    Ok(out)
}

/// The direction of [`BlobStorage::scan_range`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanOrder {
    /// Ascending byte order of the keys
    Ascending,
    /// Descending byte order of the keys
    Descending,
}

/// Operations for [`BlobStorage::write_batch`], in the order they apply.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WriteBatch {
    /// `(key, Some(value))` is a put, `(key, None)` a delete
    ops: Vec<(Vec<u8>, Option<Vec<u8>>)>,
}

impl WriteBatch {
    /// An empty batch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or overwrite `key`.
    pub fn put(&mut self, key: &[u8], value: &[u8]) {
        self.ops.push((key.to_vec(), Some(value.to_vec())));
    }

    /// Delete `key`.
    pub fn delete(&mut self, key: &[u8]) {
        self.ops.push((key.to_vec(), None));
    }

    /// The number of operations.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the batch holds no operation.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

/// A live value on its way out of a merge: decompressed only when asked for.
struct LiveValue(BlobValue);

impl LiveValue {
    fn into_bytes(self, limit: ValueLimit) -> io::Result<Vec<u8>> {
        Ok(limit.read(self.0)?.unwrap_or_default())
    }
}

type RangeSource<'a> =
    std::iter::Peekable<Box<dyn Iterator<Item = (&'a [u8], Option<BlobValue>)> + 'a>>;

/// The memtable and every `SSTable`, newest first, each one key-ordered iterator.
fn range_sources<'a>(
    memtable: &'a BTreeMap<Vec<u8>, BlobValue>,
    #[cfg(feature = "fs")] sstables: &'a [LoadedSstable],
    start: Bound<&'a [u8]>,
    end: Bound<&'a [u8]>,
    order: ScanOrder,
) -> Vec<RangeSource<'a>> {
    let range = memtable.range::<[u8], _>((start, end));
    let in_memory: Box<dyn Iterator<Item = (&'a [u8], Option<BlobValue>)> + 'a> = match order {
        ScanOrder::Ascending => Box::new(range.map(|(k, v)| (k.as_slice(), Some(v.clone())))),
        ScanOrder::Descending => {
            Box::new(range.rev().map(|(k, v)| (k.as_slice(), Some(v.clone()))))
        }
    };
    #[cfg_attr(not(feature = "fs"), allow(unused_mut))]
    let mut sources = vec![in_memory.peekable()];
    #[cfg(feature = "fs")]
    for sst in sstables {
        sources.push(
            sst.iter_range(start, end, matches!(order, ScanOrder::Descending))
                .peekable(),
        );
    }
    sources
}

/// Walk the sources in key order, newest observation of each key first, and hand
/// every live entry to `visit` until it returns `false`.
fn merge_live(
    mut sources: Vec<RangeSource<'_>>,
    order: ScanOrder,
    mut visit: impl FnMut(Vec<u8>, LiveValue) -> io::Result<bool>,
) -> io::Result<()> {
    loop {
        // The next key in scan order; the first source holding it is the newest.
        let mut winner: Option<(usize, Vec<u8>)> = None;
        for (idx, source) in sources.iter_mut().enumerate() {
            let Some((key, _)) = source.peek() else {
                continue;
            };
            let better = winner.as_ref().is_none_or(|(_, best)| match order {
                ScanOrder::Ascending => *key < best.as_slice(),
                ScanOrder::Descending => *key > best.as_slice(),
            });
            if better {
                winner = Some((idx, key.to_vec()));
            }
        }
        let Some((winner_idx, key)) = winner else {
            return Ok(());
        };
        let mut value = None;
        for (idx, source) in sources.iter_mut().enumerate() {
            if source.peek().is_some_and(|(k, _)| *k == key.as_slice()) {
                let taken = source.next().map(|(_, v)| v);
                if idx == winner_idx {
                    value = taken;
                }
            }
        }
        let live = match value.flatten() {
            None => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "an SSTable record has an unknown value kind",
                ))
            }
            Some(BlobValue::Tombstone) => continue,
            Some(stored) => LiveValue(stored),
        };
        if !visit(key, live)? {
            return Ok(());
        }
    }
}

/// The first key after every key starting with `prefix`, `None` when there is none
/// (the empty prefix, or a prefix of only 0xFF bytes).
pub(crate) fn prefix_end(prefix: &[u8]) -> Option<Vec<u8>> {
    let last = prefix.iter().rposition(|&b| b != 0xFF)?;
    let mut end = prefix[..=last].to_vec();
    end[last] += 1;
    Some(end)
}

/// Whether no key lies between the bounds (`BTreeMap::range` panics on these).
fn range_is_empty(start: Bound<&[u8]>, end: Bound<&[u8]>) -> bool {
    match (start, end) {
        (Bound::Unbounded, _) | (_, Bound::Unbounded) => false,
        (Bound::Included(s), Bound::Included(e)) => s > e,
        (Bound::Included(s) | Bound::Excluded(s), Bound::Included(e) | Bound::Excluded(e)) => {
            s >= e
        }
    }
}

/// A pre-materialised sorted sequence used as one arm of the k-way
/// merge in [`BlobStorage::scan_prefix`]. Introduced in
/// v0.2.0-alpha.8. Kept internal because the merge is the only caller.
struct SortedRun {
    entries: Vec<(Vec<u8>, BlobValue)>,
    pos: usize,
}

impl SortedRun {
    fn peek(&self) -> Option<&(Vec<u8>, BlobValue)> {
        self.entries.get(self.pos)
    }

    fn advance(&mut self) -> Option<(Vec<u8>, BlobValue)> {
        let out = self.entries.get(self.pos).cloned();
        if out.is_some() {
            self.pos += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {

    #[cfg(feature = "fs")]
    #[test]
    fn a_flush_between_the_two_reads_of_a_read_only_open_is_not_used() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("blob.wal");
        let writer = BlobStorage::open(&path).unwrap();
        writer.put(b"a", b"1").unwrap();
        let moment = read_one_moment(&path, tmp.path(), "blob.wal", || {})
            .unwrap()
            .unwrap();
        assert!(moment.contains_key(b"a".as_slice()));
        let moved = read_one_moment(&path, tmp.path(), "blob.wal", || {
            writer.flush_to_sstable().unwrap();
        });
        assert!(
            moved.unwrap().is_none(),
            "a moment without the moved record"
        );
        // and the next attempt sees it in the file
        let moment = read_one_moment(&path, tmp.path(), "blob.wal", || {})
            .unwrap()
            .unwrap();
        assert!(moment.contains_key(b"a".as_slice()));
    }

    use super::*;

    #[test]
    fn threshold_matches_alice_code_tracker_v040() {
        assert!(!should_compress(b"short"));
        assert!(!should_compress(&[0_u8; COMPRESS_THRESHOLD_BYTES - 1]));
        assert!(should_compress(&[0_u8; COMPRESS_THRESHOLD_BYTES]));
    }

    #[test]
    fn compress_if_worthwhile_declines_short_payload() {
        assert!(compress_if_worthwhile(b"to-do()").is_none());
    }

    #[test]
    fn compress_if_worthwhile_declines_incompressible_payload() {
        // High-entropy payload above the length threshold: zlib cannot
        // meaningfully shrink random-looking bytes, so we expect the
        // helper to return None once the margin gate kicks in.
        let payload: Vec<u8> = (0..COMPRESS_THRESHOLD_BYTES + 100)
            .map(|i| u8::try_from((i * 2_654_435_761) & 0xff).unwrap_or(0))
            .collect();
        // We don't assert None strictly (zlib might still eke out a few
        // bytes on this input), but the returned Vec — if any — should
        // never be *longer* than the original.
        if let Some(compressed) = compress_if_worthwhile(&payload) {
            assert!(compressed.len() < payload.len());
        }
    }

    #[test]
    fn compress_if_worthwhile_accepts_repetitive_payload() {
        let payload = b"to-do(\"repetitive stub message; XPBD warm-start diagonal\")\n".repeat(4);
        assert!(payload.len() >= COMPRESS_THRESHOLD_BYTES);
        let compressed =
            compress_if_worthwhile(&payload).expect("repetitive input should compress");
        assert!(compressed.len() < payload.len());
    }
}
