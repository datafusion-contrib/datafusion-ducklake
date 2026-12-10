//! The positions a keyed mutation matched, `(data_file_id, position)`: held
//! whole for a mutation whose caller holds its staged rows, and otherwise
//! kept in a bounded buffer that spills sorted runs to the session's
//! [`DiskManager`]. Either way they are read back merged, one data file at a
//! time.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io::Write;
use std::sync::Arc;

use bytes::Bytes;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::disk_manager::DiskManager;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion::execution::spill_file::SpillFile;
use futures::StreamExt;
use futures::stream::BoxStream;

/// The bytes one logged position takes, in the buffer and in a run.
const ENTRY_BYTES: usize = 16;

/// The bytes a run read back holds at once: the read buffer of a spill
/// file's stream.
pub(crate) const RUN_READ_BYTES: usize = 128 * 1024;

/// The fewest positions a buffer grows by.
const GROWTH_ENTRIES: usize = 1024;

/// The most runs read back at once. Past it, runs are merged into longer
/// ones first, this many at a time, so that reading them back holds at most
/// this many read buffers whatever the number of runs.
pub(crate) const MERGE_FAN_IN: usize = 32;

/// The positions a merge of runs writes at a time.
const WRITE_BLOCK_ENTRIES: usize = 8192;

/// The positions matched so far. At most `capacity` are held in memory; a
/// full buffer is sorted and written to a temporary file as one run.
pub(crate) struct PositionLog {
    /// Where a full buffer is written; `None` for a log that holds every
    /// position.
    disk: Option<Arc<DiskManager>>,
    buffer: Vec<(i64, i64)>,
    /// The most positions the buffer holds.
    capacity: usize,
    runs: Vec<Arc<dyn SpillFile>>,
    /// The session's memory pool: the buffer, the runs read back and each
    /// file's positions read back merged take their bytes from it.
    pool: Arc<dyn MemoryPool>,
    /// The buffer's bytes in `pool`.
    buffer_reservation: MemoryReservation,
}

impl PositionLog {
    /// A log that holds `buffer_bytes` of positions (at least one position)
    /// before it spills to `disk`. The buffer's bytes are taken from `pool`
    /// before the buffer grows, and a growth it refuses spills the buffer
    /// instead.
    pub(crate) fn new(
        disk: Arc<DiskManager>,
        buffer_bytes: usize,
        pool: Arc<dyn MemoryPool>,
    ) -> Self {
        let buffer_reservation =
            MemoryConsumer::new("keyed mutation position buffer").register(&pool);
        Self {
            disk: Some(disk),
            buffer: Vec::new(),
            capacity: (buffer_bytes / ENTRY_BYTES).max(1),
            runs: Vec::new(),
            pool,
            buffer_reservation,
        }
    }

    /// A log that holds every position in memory and needs no disk. The
    /// positions are taken from `pool` before the buffer grows, and a growth
    /// it refuses fails the append.
    pub(crate) fn held(pool: Arc<dyn MemoryPool>) -> Self {
        let buffer_reservation = MemoryConsumer::new("keyed mutation positions").register(&pool);
        Self {
            disk: None,
            buffer: Vec::new(),
            capacity: usize::MAX,
            runs: Vec::new(),
            pool,
            buffer_reservation,
        }
    }

    /// Log `positions` of data file `data_file_id`.
    pub(crate) async fn append(
        &mut self,
        data_file_id: i64,
        positions: impl IntoIterator<Item = i64>,
    ) -> DataFusionResult<()> {
        for position in positions {
            if self.buffer.len() >= self.capacity {
                self.spill().await?;
            }
            if self.buffer.len() == self.buffer.capacity() {
                self.grow_buffer().await?;
            }
            self.buffer.push((data_file_id, position));
        }
        Ok(())
    }

    /// Make room in the buffer for at least one more position, its bytes
    /// taken from the pool first. A growth the pool refuses spills the
    /// buffer, which keeps its room, when it holds positions and can spill.
    async fn grow_buffer(&mut self) -> DataFusionResult<()> {
        let reservation = &self.buffer_reservation;
        let current = self.buffer.capacity();
        let next = (current * 2)
            .max(GROWTH_ENTRIES)
            .min(self.capacity)
            .max(current + 1);
        match reservation.try_grow((next - current) * ENTRY_BYTES) {
            Ok(()) => {
                self.buffer.reserve_exact(next - current);
                Ok(())
            },
            Err(_) if self.disk.is_some() && !self.buffer.is_empty() => self.spill().await,
            Err(error) => Err(refused(error, "its buffer of matched positions")),
        }
    }

    /// The runs written so far.
    #[cfg(test)]
    pub(crate) fn runs(&self) -> usize {
        self.runs.len()
    }

    /// Write the buffer, sorted, as one run, and empty it. The sort and the
    /// file's writes block, so they run on a blocking thread.
    async fn spill(&mut self) -> DataFusionResult<()> {
        let Some(disk) = &self.disk else {
            return Err(DataFusionError::Internal(
                "a keyed mutation's held position log has no room".to_string(),
            ));
        };
        let file = disk
            .create_tmp_file("keyed mutation positions")
            .map_err(|error| {
                error.context(
                    "a keyed mutation read from a plan matched more positions than \
                     KeyedMutationOptions::position_buffer_bytes holds, and needs the session's \
                     disk manager to spill them",
                )
            })?;
        let mut buffer = std::mem::take(&mut self.buffer);
        let written = tokio::task::spawn_blocking(move || {
            buffer.sort_unstable();
            let mut writer = std::io::BufWriter::new(file.open_writer()?);
            for (data_file_id, position) in buffer.drain(..) {
                writer.write_all(&data_file_id.to_le_bytes())?;
                writer.write_all(&position.to_le_bytes())?;
            }
            let mut writer = writer
                .into_inner()
                .map_err(|error| DataFusionError::IoError(error.into_error()))?;
            writer.finish()?;
            Ok::<_, DataFusionError>((buffer, file))
        })
        .await
        .map_err(|error| DataFusionError::ExecutionJoin(Box::new(error)))?;
        let (buffer, file) = written?;
        self.buffer = buffer;
        self.runs.push(file);
        Ok(())
    }

    /// The logged positions, merged: each data file's, in order of file id.
    ///
    /// At most [`MERGE_FAN_IN`] runs are read back at once: more are merged
    /// into longer runs first, that many at a time. The read buffers of the
    /// runs read at once ([`RUN_READ_BYTES`] each) are taken from the pool
    /// first; when it refuses them, fewer runs are merged at a time, down to
    /// two, so reading back needs room for two runs' buffers and a block of
    /// positions however many runs there are. The buffer keeps its bytes in
    /// the pool until the merge is dropped.
    pub(crate) async fn into_merged(mut self) -> DataFusionResult<MergedPositions> {
        let mut fan_in = MERGE_FAN_IN;
        let runs_reservation = loop {
            if self.runs.len() <= fan_in {
                match self.reserve_run_reads(self.runs.len()) {
                    Ok(reservation) => break reservation,
                    Err(_) if self.runs.len() > 2 => {
                        fan_in = (self.runs.len() / 2).max(2);
                        continue;
                    },
                    Err(error) => return Err(error),
                }
            }
            let reservation = match self.reserve_merge(fan_in) {
                Ok(reservation) => reservation,
                Err(_) if fan_in > 2 => {
                    fan_in = (fan_in / 2).max(2);
                    continue;
                },
                Err(error) => return Err(error),
            };
            let group: Vec<_> = self.runs.drain(..fan_in).collect();
            let merged = self.merge_runs(group, reservation).await?;
            self.runs.push(merged);
        };
        self.buffer.sort_unstable();
        let mut sources = Vec::with_capacity(self.runs.len() + 1);
        for run in &self.runs {
            sources.push(Source::run(run)?);
        }
        sources.push(Source::Memory(std::mem::take(&mut self.buffer).into_iter()));
        Ok(MergedPositions {
            _runs: self.runs,
            sources,
            heap: BinaryHeap::new(),
            primed: false,
            _reservations: [self.buffer_reservation, runs_reservation],
            pool: self.pool,
        })
    }

    /// The read buffers of `runs` runs read back at once, taken from the pool.
    fn reserve_run_reads(&self, runs: usize) -> DataFusionResult<MemoryReservation> {
        let reservation = MemoryConsumer::new("keyed mutation position runs").register(&self.pool);
        reservation
            .try_grow(runs * RUN_READ_BYTES)
            .map_err(|error| refused(error, "the runs of matched positions it reads back"))?;
        Ok(reservation)
    }

    /// The memory a merge of `runs` runs into one holds: their read buffers
    /// and a block of positions written, taken from the pool.
    fn reserve_merge(&self, runs: usize) -> DataFusionResult<MemoryReservation> {
        let reservation = MemoryConsumer::new("keyed mutation position runs").register(&self.pool);
        reservation
            .try_grow(runs * RUN_READ_BYTES + WRITE_BLOCK_ENTRIES * ENTRY_BYTES)
            .map_err(|error| refused(error, "the runs of matched positions it merges"))?;
        Ok(reservation)
    }

    /// `runs` merged into one run, written a block of positions at a time,
    /// in the memory `reservation` holds ([`Self::reserve_merge`]).
    async fn merge_runs(
        &self,
        runs: Vec<Arc<dyn SpillFile>>,
        reservation: MemoryReservation,
    ) -> DataFusionResult<Arc<dyn SpillFile>> {
        let Some(disk) = &self.disk else {
            return Err(DataFusionError::Internal(
                "a keyed mutation's held position log has no runs to merge".to_string(),
            ));
        };
        let file = disk.create_tmp_file("keyed mutation positions")?;
        let mut writer = Some(file.open_writer()?);
        let mut merged = MergedPositions {
            sources: runs
                .iter()
                .map(Source::run)
                .collect::<DataFusionResult<_>>()?,
            _runs: runs,
            heap: BinaryHeap::new(),
            primed: false,
            _reservations: [reservation, self.buffer_reservation.new_empty()],
            pool: Arc::clone(&self.pool),
        };
        let mut block: Vec<(i64, i64)> = Vec::with_capacity(WRITE_BLOCK_ENTRIES);
        loop {
            let next = merged.next_entry().await?;
            if let Some(entry) = next {
                block.push(entry);
            }
            if block.len() == WRITE_BLOCK_ENTRIES || (next.is_none() && !block.is_empty()) {
                let mut out = writer.take().expect("the writer is back");
                let mut entries = std::mem::take(&mut block);
                let (out, entries) = tokio::task::spawn_blocking(move || {
                    for (data_file_id, position) in entries.drain(..) {
                        out.write_all(&data_file_id.to_le_bytes())?;
                        out.write_all(&position.to_le_bytes())?;
                    }
                    Ok::<_, DataFusionError>((out, entries))
                })
                .await
                .map_err(|error| DataFusionError::ExecutionJoin(Box::new(error)))??;
                writer = Some(out);
                block = entries;
            }
            if next.is_none() {
                break;
            }
        }
        let mut out = writer.take().expect("the writer is back");
        tokio::task::spawn_blocking(move || out.finish())
            .await
            .map_err(|error| DataFusionError::ExecutionJoin(Box::new(error)))??;
        Ok(file)
    }
}

/// One sorted source of a merge.
enum Source {
    Run(Run),
    Memory(std::vec::IntoIter<(i64, i64)>),
}

impl Source {
    /// `run` read back from its start.
    fn run(run: &Arc<dyn SpillFile>) -> DataFusionResult<Self> {
        Ok(Self::Run(Run {
            chunks: run.read_stream()?,
            chunk: Bytes::new(),
            partial: Vec::new(),
        }))
    }

    async fn next(&mut self) -> DataFusionResult<Option<(i64, i64)>> {
        match self {
            Self::Run(run) => run.next().await,
            Self::Memory(entries) => Ok(entries.next()),
        }
    }
}

/// A run being read back, a chunk of its file at a time.
struct Run {
    chunks: BoxStream<'static, DataFusionResult<Bytes>>,
    chunk: Bytes,
    /// The leading bytes of an entry that a chunk boundary splits.
    partial: Vec<u8>,
}

impl Run {
    async fn next(&mut self) -> DataFusionResult<Option<(i64, i64)>> {
        let entry = |bytes: &[u8]| {
            let (file, position) = bytes.split_at(8);
            (
                i64::from_le_bytes(file.try_into().expect("8 bytes")),
                i64::from_le_bytes(position.try_into().expect("8 bytes")),
            )
        };
        loop {
            if self.partial.is_empty() && self.chunk.len() >= ENTRY_BYTES {
                return Ok(Some(entry(&self.chunk.split_to(ENTRY_BYTES))));
            }
            if !self.chunk.is_empty() {
                let take = (ENTRY_BYTES - self.partial.len()).min(self.chunk.len());
                self.partial.extend_from_slice(&self.chunk.split_to(take));
                if self.partial.len() == ENTRY_BYTES {
                    let found = entry(&self.partial);
                    self.partial.clear();
                    return Ok(Some(found));
                }
            }
            match self.chunks.next().await {
                Some(chunk) => self.chunk = chunk?,
                None if self.partial.is_empty() => return Ok(None),
                None => {
                    return Err(DataFusionError::Internal(
                        "a keyed mutation's position run ends inside an entry".to_string(),
                    ));
                },
            }
        }
    }
}

/// A [`PositionLog`] read back in `(data_file_id, position)` order.
pub(crate) struct MergedPositions {
    /// The run files, removed when the merge is dropped.
    _runs: Vec<Arc<dyn SpillFile>>,
    sources: Vec<Source>,
    /// The next entry of each source that has one.
    heap: BinaryHeap<Reverse<((i64, i64), usize)>>,
    primed: bool,
    /// The buffer's and the runs' bytes in the session's pool.
    _reservations: [MemoryReservation; 2],
    /// The session's pool, which each file's positions are taken from.
    pool: Arc<dyn MemoryPool>,
}

/// What [`MergedPositions::next_file`] read.
pub(crate) enum NextFile {
    /// A data file's positions, all of them.
    File(FilePositions),
    /// A data file's positions read so far, which the session's pool had no
    /// room to grow, and its refusal: pass them back to read on.
    Refused(FilePositions, DataFusionError),
    /// Every file was read.
    Done,
}

/// One data file's logged positions, read back merged.
pub(crate) struct FilePositions {
    pub(crate) data_file_id: i64,
    /// Sorted and distinct.
    pub(crate) positions: Vec<i64>,
    /// Their bytes in the session's pool, for the caller to grow
    /// by what it builds of them and drop when it is done.
    pub(crate) reservation: MemoryReservation,
}

/// `error`, a reservation the session's memory pool refused for `what`,
/// under a message that names what it was for.
pub(crate) fn refused(error: DataFusionError, what: &str) -> DataFusionError {
    error.context(format!(
        "a keyed mutation could not hold {what}: the session's memory pool has no room for it"
    ))
}

impl MergedPositions {
    /// The next entry in `(data_file_id, position)` order, repeats kept;
    /// `None` after the last.
    async fn next_entry(&mut self) -> DataFusionResult<Option<(i64, i64)>> {
        self.prime().await?;
        let Some(Reverse((entry, source))) = self.heap.pop() else {
            return Ok(None);
        };
        self.advance(source).await?;
        Ok(Some(entry))
    }

    async fn prime(&mut self) -> DataFusionResult<()> {
        if !self.primed {
            self.primed = true;
            for source in 0..self.sources.len() {
                self.advance(source).await?;
            }
        }
        Ok(())
    }

    async fn advance(&mut self, source: usize) -> DataFusionResult<()> {
        if let Some(entry) = self.sources[source].next().await? {
            self.heap.push(Reverse((entry, source)));
        }
        Ok(())
    }

    /// An empty reservation in the session's pool, for positions of a file
    /// that has none logged.
    pub(crate) fn empty_reservation(&self) -> MemoryReservation {
        MemoryConsumer::new("keyed mutation file positions").register(&self.pool)
    }

    /// The next data file with logged positions and its positions, sorted
    /// and distinct. The positions are taken from the session's pool before
    /// they are held; when it refuses, the positions read so far come back
    /// with the refusal ([`NextFile::Refused`]), and passing them as
    /// `partial` reads on from where the refusal stopped.
    pub(crate) async fn next_file(
        &mut self,
        partial: Option<FilePositions>,
    ) -> DataFusionResult<NextFile> {
        self.prime().await?;
        let mut found = match partial {
            Some(partial) => partial,
            None => {
                let Some(Reverse(((data_file_id, _), _))) = self.heap.peek().copied() else {
                    return Ok(NextFile::Done);
                };
                FilePositions {
                    data_file_id,
                    positions: Vec::new(),
                    reservation: MemoryConsumer::new("keyed mutation file positions")
                        .register(&self.pool),
                }
            },
        };
        while let Some(Reverse(((file, position), source))) = self.heap.peek().copied() {
            if file != found.data_file_id {
                break;
            }
            if found.positions.last() != Some(&position) {
                if found.positions.len() == found.positions.capacity() {
                    let current = found.positions.capacity();
                    let next = (current * 2).max(GROWTH_ENTRIES);
                    if let Err(error) = found
                        .reservation
                        .try_grow((next - current) * std::mem::size_of::<i64>())
                    {
                        let error = refused(error, "a data file's matched positions");
                        return Ok(NextFile::Refused(found, error));
                    }
                    found.positions.reserve_exact(next - current);
                }
                found.positions.push(position);
            }
            self.heap.pop();
            self.advance(source).await?;
        }
        Ok(NextFile::File(found))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::execution::memory_pool::UnboundedMemoryPool;
    use datafusion::execution::runtime_env::RuntimeEnv;

    fn unbounded() -> Arc<dyn MemoryPool> {
        Arc::new(UnboundedMemoryPool::default())
    }

    async fn drain(log: PositionLog) -> Vec<(i64, Vec<i64>)> {
        let mut merged = log.into_merged().await.unwrap();
        let mut out = Vec::new();
        while let NextFile::File(file) = merged.next_file(None).await.unwrap() {
            out.push((file.data_file_id, file.positions));
        }
        out
    }

    /// A log read back gives each file's positions once, sorted, files in id
    /// order, whether it stayed in memory or spilled a run per position.
    /// Guards against a merge that drops or repeats an entry at a run or
    /// chunk boundary.
    #[tokio::test]
    async fn merges_spilled_runs_by_file() {
        let disk = Arc::clone(&RuntimeEnv::default().disk_manager);
        for buffer_bytes in [0, 3 * ENTRY_BYTES, 1 << 20] {
            let mut log = PositionLog::new(Arc::clone(&disk), buffer_bytes, unbounded());
            log.append(7, [5, 1, 9]).await.unwrap();
            log.append(2, [4]).await.unwrap();
            log.append(7, [3, 9]).await.unwrap();
            log.append(11, (0..1000).rev()).await.unwrap();
            assert_eq!(log.runs() > 0, buffer_bytes < (1 << 20));
            assert_eq!(
                drain(log).await,
                vec![(2, vec![4]), (7, vec![1, 3, 5, 9]), (11, (0..1000).collect())],
                "buffer of {buffer_bytes} bytes"
            );
        }
    }

    /// Runs longer than one chunk of a run's file, of lengths that are and
    /// are not round, read back merged: 1.2M positions over 7 files, logged
    /// out of order and with repeats, come back once each, in order. Guards
    /// against an entry lost or split where a chunk of a run ends.
    #[tokio::test]
    async fn long_runs_read_back_across_chunks() {
        let disk = Arc::clone(&RuntimeEnv::default().disk_manager);
        for buffer_bytes in [1 << 20, 100_000 * ENTRY_BYTES + 5, 333_331 * ENTRY_BYTES] {
            let mut log = PositionLog::new(Arc::clone(&disk), buffer_bytes, unbounded());
            let mut expected: std::collections::BTreeMap<i64, std::collections::BTreeSet<i64>> =
                Default::default();
            let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
            for _ in 0..1200 {
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                let file = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) % 7) as i64 * 1_000_000_007;
                let start = (x % 5_000_000) as i64;
                let positions: Vec<i64> = (0..1000).map(|i| start + (i * 7919) % 100_003).collect();
                expected
                    .entry(file)
                    .or_default()
                    .extend(positions.iter().copied());
                log.append(file, positions).await.unwrap();
            }
            assert!(log.runs() > 0);
            let want: Vec<(i64, Vec<i64>)> = expected
                .into_iter()
                .map(|(file, positions)| (file, positions.into_iter().collect()))
                .collect();
            assert!(
                drain(log).await == want,
                "buffer of {buffer_bytes} bytes: merged positions differ"
            );
        }
    }

    /// A held log keeps every position in memory, whatever their number, and
    /// reads back as a spilled one does. Guards against the mutations whose
    /// caller holds the staged rows needing a disk manager.
    #[tokio::test]
    async fn a_held_log_never_spills() {
        let mut log = PositionLog::held(unbounded());
        log.append(3, (0..5000).rev()).await.unwrap();
        log.append(1, [8, 2]).await.unwrap();
        assert_eq!(log.runs(), 0);
        assert_eq!(
            drain(log).await,
            vec![(1, vec![2, 8]), (3, (0..5000).collect())]
        );
    }

    /// A log whose disk manager is disabled fails its first spill with an
    /// error that names the option and the disk manager it needs.
    #[tokio::test]
    async fn a_spill_without_a_disk_manager_names_what_it_needs() {
        use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
        let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_disk_manager_builder(
                DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
            )
            .build()
            .unwrap();
        let mut log = PositionLog::new(Arc::clone(&runtime.disk_manager), ENTRY_BYTES, unbounded());
        log.append(1, [1]).await.unwrap();
        let error = log.append(1, [2]).await.unwrap_err().to_string();
        assert!(
            error.contains("KeyedMutationOptions::position_buffer_bytes")
                && error.contains("disk manager"),
            "{error}"
        );
    }

    /// A log with nothing logged reads back as no file.
    #[tokio::test]
    async fn an_empty_log_has_no_file() {
        let disk = Arc::clone(&RuntimeEnv::default().disk_manager);
        assert!(
            drain(PositionLog::new(disk, 1024, unbounded()))
                .await
                .is_empty()
        );
    }

    /// A file's positions read back under a pool that refuses part way come
    /// back with the refusal, and reading on once the pool has room gives
    /// every position once, as an unrefused read does. A spilling log whose
    /// buffer the pool refuses to grow spills instead. Guards against a
    /// position lost or repeated where a refusal stops a read, and against a
    /// refusal failing a log that can spill.
    #[tokio::test]
    async fn a_refused_read_reads_on_where_it_stopped() {
        use datafusion::execution::memory_pool::GreedyMemoryPool;
        let disk = Arc::clone(&RuntimeEnv::default().disk_manager);
        const POOL: usize = 2 << 20;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(POOL));
        let blocker = MemoryConsumer::new("blocker").register(&pool);
        let mut log = PositionLog::new(disk, 1 << 20, Arc::clone(&pool));
        // Room for the buffer's first 1024 positions of 16 bytes, not more:
        // the buffer spills each time it fills rather than fail.
        blocker.grow(POOL - (20 << 10));
        log.append(3, 0..8000).await.unwrap();
        log.append(5, [1, 2]).await.unwrap();
        assert!(log.runs() >= 7, "{} runs", log.runs());
        blocker.free();
        let mut merged = log.into_merged().await.unwrap();
        // Room for fewer than file 3's 8000 positions of 8 bytes.
        blocker.grow(POOL - (32 << 10) - pool.reserved());
        let NextFile::Refused(partial, error) = merged.next_file(None).await.unwrap() else {
            panic!("the read was not refused");
        };
        assert!(matches!(
            error.find_root(),
            DataFusionError::ResourcesExhausted(_)
        ));
        assert!(partial.positions.len() < 8000);
        blocker.free();
        let NextFile::File(file) = merged.next_file(Some(partial)).await.unwrap() else {
            panic!("the read did not finish");
        };
        assert_eq!(
            (file.data_file_id, file.positions),
            (3, (0..8000).collect())
        );
        let NextFile::File(file) = merged.next_file(None).await.unwrap() else {
            panic!("file 5 is missing");
        };
        assert_eq!((file.data_file_id, file.positions), (5, vec![1, 2]));
        assert!(matches!(
            merged.next_file(None).await.unwrap(),
            NextFile::Done
        ));
    }

    /// A log of more runs than are read back at once, under a pool with no
    /// room for the read buffers of 32 runs but room for those of a few:
    /// the runs are merged fewer at a time, down from 32, and read back
    /// whole, each position once, in order. Guards against a log whose
    /// read-back needs room for 32 runs however few its positions.
    #[tokio::test]
    async fn runs_are_merged_fewer_at_a_time_when_the_pool_has_no_room_for_32() {
        use datafusion::execution::memory_pool::GreedyMemoryPool;
        let disk = Arc::clone(&RuntimeEnv::default().disk_manager);
        // Room for 4 runs' read buffers and a block written, beside the
        // buffer's first growth; not for 8.
        let room =
            4 * RUN_READ_BYTES + WRITE_BLOCK_ENTRIES * ENTRY_BYTES + GROWTH_ENTRIES * ENTRY_BYTES;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(room));
        // A run per 4 positions: 100 runs.
        let mut log = PositionLog::new(disk, 4 * ENTRY_BYTES, Arc::clone(&pool));
        log.append(9, (0..300).rev()).await.unwrap();
        log.append(4, (0..100).rev()).await.unwrap();
        assert!(log.runs() > 3 * MERGE_FAN_IN, "{} runs", log.runs());
        assert!(
            pool.reserved() + MERGE_FAN_IN * RUN_READ_BYTES > room,
            "the pool has room for {MERGE_FAN_IN} runs"
        );
        let mut merged = log.into_merged().await.unwrap();
        let mut out = Vec::new();
        while let NextFile::File(file) = merged.next_file(None).await.unwrap() {
            out.push((file.data_file_id, file.positions));
        }
        assert_eq!(out, vec![(4, (0..100).collect()), (9, (0..300).collect())]);
        drop(merged);
        assert_eq!(pool.reserved(), 0);
    }
}
