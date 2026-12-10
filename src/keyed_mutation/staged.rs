//! The staged rows of a keyed mutation, read from an execution plan: conformed
//! to the table's types as they arrive, and their keys sorted on disk and cut
//! into chunks, so the mutation holds a bounded part of them at a time.

use std::collections::VecDeque;
use std::hash::Hasher;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use arrow::array::{ArrayRef, AsArray, BooleanBuilder, RecordBatch, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::row::{RowConverter, SortField};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::execution_plan::reset_plan_states;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};

use super::{all_valid, canonical_floats, conform_column, has_float, to_df};
use crate::DuckLakeError;

/// What one staged key costs a chunk beyond its staged row: its encoded copy
/// and entry in the chunk's key set.
const KEY_ENTRY_BYTES: usize = 64;

/// What a staged value of a single key column costs a chunk on top of
/// [`KEY_ENTRY_BYTES`]: its literal and entry in the `IN` list it is matched
/// with.
const IN_LIST_ENTRY_BYTES: usize = 192;

/// The bits of a staged row's ordinal that count its place in its partition;
/// the bits above them hold the partition.
const PARTITION_ROW_BITS: u32 = 40;

/// A staged batch with its first row's ordinal: the row's place in the staged
/// order, which is the plan's partitions in order and each partition's rows
/// in the order it returns them, whenever the batch is read.
pub(super) type StagedBatch = (u64, RecordBatch);

/// The rows a keyed mutation stages, as a plan it can execute more than once.
#[derive(Debug)]
pub(super) struct StagedSource {
    plan: Arc<dyn ExecutionPlan>,
    /// The plan's column each staged column is read from.
    positions: Vec<usize>,
    /// The staged columns: the table's fields, nullable.
    schema: SchemaRef,
}

impl StagedSource {
    pub(super) fn new(
        plan: Arc<dyn ExecutionPlan>,
        positions: Vec<usize>,
        schema: SchemaRef,
    ) -> Self {
        Self {
            plan,
            positions,
            schema,
        }
    }

    pub(super) fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// `batch` of the plan as the staged columns, in the table's types
    /// ([`conform_column`]).
    fn conform(&self, batch: &RecordBatch) -> crate::Result<RecordBatch> {
        let columns = self
            .positions
            .iter()
            .zip(self.schema.fields())
            .map(|(position, field)| conform_column(batch.column(*position), field))
            .collect::<crate::Result<Vec<_>>>()?;
        Ok(RecordBatch::try_new(Arc::clone(&self.schema), columns)?)
    }

    /// The staged rows, from a fresh plan state, so a plan read before is
    /// read again in full. Empty batches are left out.
    ///
    /// The plan's partitions are read one after another, so the batches come
    /// in the staged order. A plan that fans rows out to its partitions
    /// ([`fans_out`]) would buffer the partitions not being read, without
    /// bound; its partitions are read together instead, each batch as it is
    /// ready. The ordinals are the same either way.
    pub(super) fn rows(
        self: &Arc<Self>,
        context: Arc<TaskContext>,
    ) -> BoxStream<'static, DataFusionResult<StagedBatch>> {
        let plan = match reset_plan_states(Arc::clone(&self.plan)) {
            Ok(plan) => plan,
            Err(error) => return futures::stream::once(async move { Err(error) }).boxed(),
        };
        let partitions = plan.output_partitioning().partition_count();
        if partitions as u64 > u64::MAX >> PARTITION_ROW_BITS {
            return futures::stream::once(async move {
                Err(DataFusionError::Execution(format!(
                    "a keyed mutation reads at most {} partitions, the plan has {partitions}",
                    u64::MAX >> PARTITION_ROW_BITS
                )))
            })
            .boxed();
        }
        let together = partitions > 1 && fans_out(&plan);
        let read = move |partition: usize| {
            let rows = plan.execute(partition, Arc::clone(&context))?;
            let mut row = 0u64;
            Ok::<_, DataFusionError>(
                rows.map(move |batch| {
                    let batch = batch?;
                    let first = row;
                    row += batch.num_rows() as u64;
                    if row >> PARTITION_ROW_BITS != 0 {
                        return Err(DataFusionError::Execution(format!(
                            "a keyed mutation reads fewer than {} rows of a partition",
                            1u64 << PARTITION_ROW_BITS
                        )));
                    }
                    Ok((((partition as u64) << PARTITION_ROW_BITS) | first, batch))
                })
                .boxed(),
            )
        };
        let batches = if together {
            match (0..partitions)
                .map(read)
                .collect::<DataFusionResult<Vec<_>>>()
            {
                Ok(streams) => futures::stream::select_all(streams).boxed(),
                Err(error) => return futures::stream::once(async move { Err(error) }).boxed(),
            }
        } else {
            futures::stream::iter(0..partitions)
                .map(read)
                .try_flatten()
                .boxed()
        };
        let source = Arc::clone(self);
        batches
            .try_filter_map(move |(ordinal, batch)| {
                let conformed = (batch.num_rows() > 0)
                    .then(|| {
                        let batch = source.conform(&batch).map_err(to_df)?;
                        Ok((ordinal, batch))
                    })
                    .transpose();
                futures::future::ready(conformed)
            })
            .boxed()
    }
}

/// Whether `plan` holds an operator that deals its input out to its output
/// partitions (a [`RepartitionExec`]), and so buffers every partition that is
/// not being read while one is.
fn fans_out(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.is::<RepartitionExec>() || plan.children().into_iter().any(fans_out)
}

/// How many staged rows a mutation read, and a digest of their keys that does
/// not depend on their order: two reads of one source that give the same
/// count and digest returned the same keys, NULL keys included.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct KeyDigest {
    pub(super) rows: u64,
    sum: u64,
}

impl KeyDigest {
    fn add(&mut self, key: &[u8]) {
        let mut hasher = std::hash::DefaultHasher::new();
        hasher.write(key);
        self.rows += 1;
        self.sum = self.sum.wrapping_add(hasher.finish());
    }
}

/// A [`KeyDigest`] the stream that fills it shares with its reader.
#[derive(Debug, Clone, Default)]
pub(super) struct SharedDigest(Arc<Mutex<KeyDigest>>);

impl SharedDigest {
    /// The digest of the rows read so far.
    pub(super) fn get(&self) -> KeyDigest {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn add(&self, keys: &arrow::row::Rows) {
        let mut digest = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        for key in keys {
            digest.add(key.as_ref());
        }
    }
}

/// The key of each staged row in Arrow's row format, floats canonical, as
/// the mutation compares them.
struct KeyEncoder {
    converter: RowConverter,
    /// The staged columns that form the key, in key order.
    columns: Vec<usize>,
}

impl KeyEncoder {
    fn new(staged: &Schema, columns: Vec<usize>) -> crate::Result<Self> {
        let fields = columns
            .iter()
            .map(|column| SortField::new(staged.field(*column).data_type().clone()))
            .collect();
        Ok(Self {
            converter: RowConverter::new(fields)?,
            columns,
        })
    }

    /// `batch`'s key columns, floats canonical, and their encoding.
    fn encode(&self, batch: &RecordBatch) -> DataFusionResult<(Vec<ArrayRef>, arrow::row::Rows)> {
        let keys = self
            .columns
            .iter()
            .map(|column| canonical_floats(Arc::clone(batch.column(*column))))
            .collect::<DataFusionResult<Vec<_>>>()?;
        let encoded = self.converter.convert_columns(&keys)?;
        Ok((keys, encoded))
    }
}

/// `source`'s rows with the digest of their keys (the staged columns
/// `key_columns`), complete once the stream ends.
pub(super) fn digested_rows(
    source: &Arc<StagedSource>,
    session: Arc<TaskContext>,
    key_columns: Vec<usize>,
) -> crate::Result<(
    BoxStream<'static, DataFusionResult<StagedBatch>>,
    SharedDigest,
)> {
    let encoder = KeyEncoder::new(source.schema(), key_columns)?;
    let digest = SharedDigest::default();
    let rows = {
        let digest = digest.clone();
        source
            .rows(session)
            .map(move |staged| {
                let (ordinal, batch) = staged?;
                digest.add(&encoder.encode(&batch)?.1);
                Ok((ordinal, batch))
            })
            .boxed()
    };
    Ok((rows, digest))
}

/// The share of a sort's memory one of its batches is sized to take, so
/// that the batches it buffers, sorts and merges at once fit.
const SORT_BATCH_SHARE: usize = 32;

/// How many times a batch's bytes a sort's memory is at least: the copies of
/// its largest batch a sort and the merge of its runs hold at once. A single
/// row over that share of the memory raises it ([`SortPool::fit`]).
const SORT_BATCH_COPIES: usize = 8;

/// The most rows of `row_bytes` each a batch of a sort in `memory` bytes
/// holds, at most `batch_size`.
fn sort_batch_rows(memory: usize, row_bytes: usize, batch_size: usize) -> usize {
    (memory / SORT_BATCH_SHARE / row_bytes.max(1)).clamp(1, batch_size.max(1))
}

/// What one row of `batch` takes in memory.
fn row_bytes(batch: &RecordBatch) -> usize {
    batch.get_array_memory_size() / batch.num_rows().max(1)
}

/// The memory of one keyed mutation's sort: a limit past which the sort
/// spills, and the most it held.
///
/// The limit is the mutation's `sort_memory_bytes`, raised only as far as
/// its widest piece of staged rows requires (a batch is cut into pieces by
/// its average row width, so a single wide row or a run of rows wider than
/// the average makes a wide piece): a sort holds its largest piece several
/// times over, so a piece wider than its share of the limit could not be
/// sorted in it at all.
///
/// The limit is the threshold the sort spills at, not memory set aside:
/// raising it allocates nothing. Every byte the sort reserves is also taken
/// from the session's memory pool (`parent`) as the sort reserves it, and
/// given back as it frees it, through one reservation for the sort's
/// spillable buffer and one for its merge workspace, which DataFusion keeps
/// apart (the workspace is not spillable), so that a pool that shares
/// spillable memory fairly treats them as DataFusion's own sort's. A
/// reservation the session's pool refuses is refused here too, and the sort
/// spills or fails as it does at its own threshold; a growth DataFusion
/// takes without asking (`grow`, for batches already in memory) is taken
/// there too, past its limit if need be.
#[derive(Debug)]
pub(super) struct SortPool {
    /// The limit the pool was made with.
    memory: usize,
    limit: AtomicUsize,
    reserved: AtomicUsize,
    peak: AtomicUsize,
    /// What the sort's spillable buffer holds, in the session's pool.
    spillable: Option<MemoryReservation>,
    /// What the sort's merge workspace and other unspillable reservations
    /// hold, in the session's pool.
    unspillable: Option<MemoryReservation>,
    /// Whether the session's pool has refused a reservation.
    refused: std::sync::atomic::AtomicBool,
}

impl SortPool {
    #[cfg(test)]
    pub(super) fn new(memory: usize) -> Self {
        Self::charging(memory, None)
    }

    /// A sort's pool spilling at `memory` bytes whose reservations are also
    /// taken from `parent`, when given.
    pub(super) fn charging(memory: usize, parent: Option<&Arc<dyn MemoryPool>>) -> Self {
        Self {
            memory,
            limit: AtomicUsize::new(memory),
            reserved: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            spillable: parent.map(|pool| {
                MemoryConsumer::new("keyed mutation sort")
                    .with_can_spill(true)
                    .register(pool)
            }),
            unspillable: parent
                .map(|pool| MemoryConsumer::new("keyed mutation sort merge").register(pool)),
            refused: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// The reservation in the session's pool that `reservation`'s bytes are
    /// taken from.
    fn parent(&self, reservation: &MemoryReservation) -> Option<&MemoryReservation> {
        if reservation.consumer().can_spill() {
            self.spillable.as_ref()
        } else {
            self.unspillable.as_ref()
        }
    }

    /// Raise the limit to hold a batch of `bytes` [`SORT_BATCH_COPIES`] times.
    fn fit(&self, bytes: usize) {
        self.limit
            .fetch_max(bytes.saturating_mul(SORT_BATCH_COPIES), Ordering::SeqCst);
    }

    fn limit(&self) -> usize {
        self.limit.load(Ordering::SeqCst)
    }

    /// The most bytes reserved at once.
    #[cfg(test)]
    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }
}

impl std::fmt::Display for SortPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "keyed mutation sort({} bytes)", self.limit())
    }
}

impl MemoryPool for SortPool {
    fn name(&self) -> &str {
        "keyed mutation sort"
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        if let Some(parent) = self.parent(reservation) {
            parent.grow(additional);
        }
        let reserved = self.reserved.fetch_add(additional, Ordering::SeqCst) + additional;
        self.peak.fetch_max(reserved, Ordering::SeqCst);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.reserved.fetch_sub(shrink, Ordering::SeqCst);
        if let Some(parent) = self.parent(reservation) {
            parent.shrink(shrink);
        }
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> DataFusionResult<()> {
        let limit = self.limit();
        self.reserved
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |reserved| {
                reserved
                    .checked_add(additional)
                    .filter(|reserved| *reserved <= limit)
            })
            .map_err(|reserved| {
                DataFusionError::ResourcesExhausted(format!(
                    "Failed to allocate additional {additional} bytes for {} with {reserved} \
                     bytes reserved of the {limit} a keyed mutation sorts in",
                    reservation.consumer().name()
                ))
            })?;
        if let Some(parent) = self.parent(reservation)
            && let Err(error) = parent.try_grow(additional)
        {
            self.reserved.fetch_sub(additional, Ordering::SeqCst);
            self.refused.store(true, Ordering::SeqCst);
            return Err(error);
        }
        self.peak
            .fetch_max(self.reserved.load(Ordering::SeqCst), Ordering::SeqCst);
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.reserved.load(Ordering::SeqCst)
    }

    fn memory_limit(&self) -> MemoryLimit {
        MemoryLimit::Finite(self.limit())
    }
}

/// A task context that sorts in `pool`, of `memory` bytes, spilling to
/// `session`'s disk manager: the session's functions and settings, batches
/// of `batch_rows` rows, the sort's merge reservation lowered to fit the
/// pool, and every sort of what it buffers done in place.
///
/// In place, because the other way does not fit the pool: DataFusion sorts
/// buffered batches over its in-place threshold one run per batch and
/// merges the runs, and that merge holds every run's first batch and its
/// sort keys in the row format at once, beyond the input and sorted copy the
/// sort reserved for them. Keys sorted with their ordinal take more bytes in
/// the row format than in their batches, so a sort that fills its pool and
/// spills would ask for more than the merge reservation it keeps, whatever
/// the pool's size. In place, the buffered batches are concatenated and
/// sorted within that reservation.
fn sort_context(
    session: &TaskContext,
    pool: Arc<dyn MemoryPool>,
    memory: usize,
    batch_rows: usize,
) -> crate::Result<Arc<TaskContext>> {
    let runtime = RuntimeEnvBuilder::from_runtime_env(&session.runtime_env())
        .with_memory_pool(pool)
        .build_arc()?;
    let mut config = session.session_config().clone().with_batch_size(batch_rows);
    let execution = &mut config.options_mut().execution;
    execution.sort_spill_reservation_bytes = execution.sort_spill_reservation_bytes.min(memory / 4);
    execution.sort_in_place_threshold_bytes = usize::MAX;
    Ok(Arc::new(TaskContext::new(
        session.task_id(),
        session.session_id(),
        config,
        session.scalar_functions().clone(),
        session.higher_order_functions().clone(),
        session.aggregate_functions().clone(),
        session.window_functions().clone(),
        runtime,
    )))
}

/// The rows a sort reads, handed out once.
struct SortInput {
    schema: SchemaRef,
    rows: Mutex<Option<BoxStream<'static, DataFusionResult<RecordBatch>>>>,
}

impl std::fmt::Debug for SortInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SortInput")
            .field("schema", &self.schema)
            .finish_non_exhaustive()
    }
}

impl PartitionStream for SortInput {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _sort: Arc<TaskContext>) -> SendableRecordBatchStream {
        let rows = self
            .rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .unwrap_or_else(|| {
                futures::stream::once(async {
                    Err(DataFusionError::Internal(
                        "a keyed mutation's sort input is read once".to_string(),
                    ))
                })
                .boxed()
            });
        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            rows,
        ))
    }
}

/// `rows` (of `schema`) sorted by `ordering`, by a sort that spills past
/// `memory` bytes of a pool of its own to `session`'s disk manager.
///
/// Each batch of `rows` is copied into batches of a fraction of `memory`,
/// by its own rows' width, so that a few fit whatever the rows' width; a
/// single row wider than that fraction raises the pool's limit to a few
/// times its size ([`SortPool::fit`]), as no smaller sort could hold it. The
/// batches the sort writes and merges are sized from the first batch's rows,
/// so rows far wider than those can still fail the sort, with DataFusion's
/// resources-exhausted error under a message that names the option to raise.
/// View columns are sorted in their large offset layout ([`sort_layout`])
/// and come back as views.
async fn sorted(
    schema: SchemaRef,
    rows: BoxStream<'static, DataFusionResult<RecordBatch>>,
    ordering: Vec<PhysicalSortExpr>,
    session: &TaskContext,
    memory: &SortMemory,
) -> crate::Result<SendableRecordBatchStream> {
    sorted_in(
        schema,
        rows,
        ordering,
        session,
        Arc::new(SortPool::charging(memory.bytes, memory.pool.as_ref())),
    )
    .await
}

/// The memory a keyed mutation sorts in: spilling past `bytes`, and every
/// reservation also taken from `pool`, the session's memory pool (`None`
/// only in this module's tests).
#[derive(Debug, Clone)]
pub(super) struct SortMemory {
    pub(super) bytes: usize,
    pub(super) pool: Option<Arc<dyn MemoryPool>>,
}

/// [`sorted`] in `pool`.
async fn sorted_in(
    schema: SchemaRef,
    mut rows: BoxStream<'static, DataFusionResult<RecordBatch>>,
    ordering: Vec<PhysicalSortExpr>,
    session: &TaskContext,
    pool: Arc<SortPool>,
) -> crate::Result<SendableRecordBatchStream> {
    let memory = pool.memory;
    let ordering = LexOrdering::new(ordering)
        .ok_or_else(|| DuckLakeError::Internal("a keyed mutation sorts by no key".to_string()))?;
    let output = Arc::clone(&schema);
    let schema = sort_schema(&schema);
    let relaid_for_sort = schema != output;
    if relaid_for_sort {
        let schema = Arc::clone(&schema);
        rows = rows.map(move |batch| relaid(&batch?, &schema)).boxed();
    }
    // An error of the first batch reaches the sort's reader, as any later
    // batch's does.
    let first = rows.next().await;
    let batch_rows = sort_batch_rows(
        memory,
        first
            .as_ref()
            .and_then(|batch| batch.as_ref().ok())
            .map_or(1, row_bytes),
        session.session_config().batch_size(),
    );
    let rows = {
        let pool = Arc::clone(&pool);
        futures::stream::iter(first)
            .chain(rows)
            .map(move |batch| {
                let batch = batch?;
                let fit = sort_batch_rows(memory, row_bytes(&batch), usize::MAX);
                let pool = Arc::clone(&pool);
                // Copies, not slices: a slice would be counted with the whole of
                // the buffers it shares. Each piece is copied as the sort asks
                // for it, so only the batch and the piece being read are held
                // outside the sort's reservations.
                let pieces: BoxStream<'static, DataFusionResult<RecordBatch>> = if batch.num_rows()
                    <= fit
                {
                    pool.fit(batch.get_array_memory_size());
                    futures::stream::once(async move { Ok(batch) }).boxed()
                } else {
                    let rows = batch.num_rows();
                    futures::stream::iter((0..rows).step_by(fit))
                        .map(move |start| {
                            let end = (start + fit).min(rows);
                            let positions = UInt64Array::from_iter_values(start as u64..end as u64);
                            let piece = arrow::compute::take_record_batch(&batch, &positions)?;
                            pool.fit(piece.get_array_memory_size());
                            Ok(piece)
                        })
                        .boxed()
                };
                Ok::<_, DataFusionError>(pieces)
            })
            .try_flatten()
            .boxed()
    };
    let input = Arc::new(StreamingTableExec::try_new(
        Arc::clone(&schema),
        vec![Arc::new(SortInput {
            schema,
            rows: Mutex::new(Some(rows)),
        })],
        None,
        Vec::<LexOrdering>::new(),
        false,
        None,
    )?);
    let context = sort_context(
        session,
        Arc::clone(&pool) as Arc<dyn MemoryPool>,
        memory,
        batch_rows,
    )?;
    let sorted = SortExec::new(ordering, input).execute(0, context)?;
    let views = Arc::clone(&output);
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        output,
        sorted.map(move |batch| match batch {
            Ok(batch) if relaid_for_sort => relaid(&batch, &views),
            Ok(batch) => Ok(batch),
            Err(error) => Err(out_of_sort_memory(error, &pool)),
        }),
    )))
}

/// `error` of a sort in `pool`, a resources-exhausted error under a message
/// that says what refused it, the session's pool or the sort's own
/// threshold; any other as it is.
fn out_of_sort_memory(error: DataFusionError, pool: &SortPool) -> DataFusionError {
    if !matches!(error.find_root(), DataFusionError::ResourcesExhausted(_)) {
        return error;
    }
    if pool.refused.load(Ordering::SeqCst) {
        return error.context(
            "a keyed mutation could not sort its staged rows: the session's memory pool has no \
             room for them",
        );
    }
    error.context(format!(
        "a keyed mutation could not sort its staged rows spilling at {} bytes \
         (KeyedMutationOptions::sort_memory_bytes, raised for its widest rows): the sort could \
         not spill enough to the session's disk manager to make room",
        pool.limit()
    ))
}

/// `schema` as a sort holds it: every view type in it in its large offset
/// layout ([`sort_layout`]).
fn sort_schema(schema: &SchemaRef) -> SchemaRef {
    let fields: Vec<Field> = schema
        .fields()
        .iter()
        .map(|field| sort_field(field))
        .collect();
    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

fn sort_field(field: &Field) -> Field {
    field.clone().with_data_type(sort_layout(field.data_type()))
}

/// `data_type` with `Utf8View` as `LargeUtf8` and `BinaryView` as
/// `LargeBinary`, at any depth of a list, struct or map.
///
/// DataFusion's sort cannot bound what it holds of view columns: a view
/// array's batch, and each sorted copy of it, keeps every data buffer the
/// views point into, and the sort charges each batch for those buffers in
/// full. A batch that shares buffers with others (a slice, a copy made by
/// `take`, or a Parquet reader's batch) is charged for all of them, and so
/// is each output batch of a sorted run, so a sort of views fails with
/// resources exhausted well inside its memory. In the offset layout every
/// batch holds its own values and is charged for what it holds. The order is
/// the same: both compare the bytes of the values.
fn sort_layout(data_type: &DataType) -> DataType {
    let field = |field: &Arc<Field>| Arc::new(sort_field(field));
    match data_type {
        DataType::Utf8View => DataType::LargeUtf8,
        DataType::BinaryView => DataType::LargeBinary,
        DataType::List(item) => DataType::List(field(item)),
        DataType::LargeList(item) => DataType::LargeList(field(item)),
        DataType::FixedSizeList(item, size) => DataType::FixedSizeList(field(item), *size),
        DataType::Map(entries, sorted) => DataType::Map(field(entries), *sorted),
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(field).collect()),
        other => other.clone(),
    }
}

/// `batch` with its columns cast to `schema`'s types: into the layout
/// [`sort_schema`] gives a sort, or back out of it.
fn relaid(batch: &RecordBatch, schema: &SchemaRef) -> DataFusionResult<RecordBatch> {
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| {
            if column.data_type() == field.data_type() {
                Ok(Arc::clone(column))
            } else {
                arrow::compute::cast(column, field.data_type())
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(RecordBatch::try_new_with_options(
        Arc::clone(schema),
        columns,
        &arrow::array::RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

fn ascending(name: &str, index: usize) -> PhysicalSortExpr {
    PhysicalSortExpr::new(
        Arc::new(Column::new(name, index)),
        arrow::compute::SortOptions::default(),
    )
}

/// The encoded key's column in a sorted batch, then the staged row's ordinal.
const KEY_COLUMN: usize = 0;
const ORDINAL_COLUMN: usize = 1;
/// The columns of a sorted batch before the ones carried past the sort.
const LEADING_COLUMNS: usize = 2;

/// What [`SortedKeys`] reads and how.
pub(super) struct KeySort {
    pub(super) source: Arc<StagedSource>,
    /// The session's task context, which runs the source.
    pub(super) session: Arc<TaskContext>,
    /// The source's columns that form the key, in key order.
    pub(super) key_columns: Vec<usize>,
    /// The source's columns a chunk carries.
    pub(super) carried: Vec<usize>,
    /// The table's schema, when every staged row is checked against its NOT
    /// NULL columns as it is read.
    pub(super) not_null: Option<SchemaRef>,
    /// The error a staged row with a NULL key fails the read with, when such
    /// a row is refused rather than left out as matching nothing.
    pub(super) null_key: Option<String>,
    pub(super) sort_memory: SortMemory,
    pub(super) chunk_bytes: usize,
}

/// The distinct non-NULL keys of a staged source in key order, read in
/// chunks.
///
/// The source is read once: each row's key
/// is encoded with Arrow's row format (floats canonical, as the mutation
/// compares them) and sorted with the row's ordinal by a spilling sort under
/// a memory pool of its own. Rows with a NULL key are left out, as they match
/// nothing, or fail the read ([`KeySort::null_key`]). Rows with one key are
/// then adjacent, and the last in the staged order is kept.
pub(super) struct SortedKeys {
    sorted: SendableRecordBatchStream,
    chunk_bytes: usize,
    /// A fixed cost per key ([`KEY_ENTRY_BYTES`], [`IN_LIST_ENTRY_BYTES`]).
    entry_bytes: usize,
    /// The last row read, and its key: kept back until the next row shows
    /// whether another row with its key follows.
    pending: Option<(RecordBatch, Vec<u8>, usize)>,
    /// Distinct rows not yet in a chunk, each batch with its estimated bytes.
    ready: VecDeque<(RecordBatch, usize)>,
    exhausted: bool,
    digest: SharedDigest,
    /// The estimated bytes of the chunk last returned, in the session's
    /// pool: the chunk and what the mutation builds of it.
    chunk: Option<MemoryReservation>,
}

impl SortedKeys {
    pub(super) async fn new(sort: KeySort) -> crate::Result<Self> {
        let KeySort {
            source,
            session,
            key_columns,
            carried,
            not_null,
            null_key,
            sort_memory,
            chunk_bytes,
        } = sort;
        let staged = Arc::clone(source.schema());
        let single_key = match key_columns.as_slice() {
            [column] => !has_float(staged.field(*column).data_type()),
            _ => false,
        };
        // Large offsets: the sort concatenates the keys it buffers, which may
        // be more than 32-bit offsets address.
        let mut fields = vec![
            Arc::new(Field::new("__ducklake_key", DataType::LargeBinary, false)),
            Arc::new(Field::new("__ducklake_ordinal", DataType::UInt64, false)),
        ];
        fields.extend(
            carried
                .iter()
                .map(|column| Arc::clone(&staged.fields()[*column])),
        );
        let schema = Arc::new(Schema::new(fields));
        let entry_bytes = KEY_ENTRY_BYTES
            + if single_key {
                IN_LIST_ENTRY_BYTES
            } else {
                0
            };
        let encoder = KeyEncoder::new(&staged, key_columns)?;
        let digest = SharedDigest::default();
        let rows = {
            let schema = Arc::clone(&schema);
            let digest = digest.clone();
            source
                .rows(Arc::clone(&session))
                .map(move |staged| {
                    let (first, batch) = staged?;
                    let rows = batch.num_rows();
                    if let Some(table) = &not_null {
                        crate::table_writer::validate_not_null_batches(
                            table,
                            std::slice::from_ref(&batch),
                        )
                        .map_err(to_df)?;
                    }
                    let (keys, encoded) = encoder.encode(&batch)?;
                    digest.add(&encoded);
                    let encoded =
                        arrow::compute::cast(&encoded.try_into_binary()?, &DataType::LargeBinary)?;
                    let mut columns: Vec<ArrayRef> = vec![
                        encoded,
                        Arc::new(UInt64Array::from_iter_values(first..first + rows as u64)),
                    ];
                    columns.extend(
                        carried
                            .iter()
                            .map(|column| Arc::clone(batch.column(*column))),
                    );
                    let keyed = RecordBatch::try_new(Arc::clone(&schema), columns)?;
                    let valid = all_valid(&keys, rows);
                    if valid.true_count() == rows {
                        return Ok(keyed);
                    }
                    if let Some(message) = &null_key {
                        return Err(to_df(DuckLakeError::InvalidConfig(message.clone())));
                    }
                    Ok(arrow::compute::filter_record_batch(&keyed, &valid)?)
                })
                .try_filter(|batch| futures::future::ready(batch.num_rows() > 0))
                .boxed()
        };
        let sorted = sorted(
            schema,
            rows,
            vec![
                ascending("__ducklake_key", KEY_COLUMN),
                ascending("__ducklake_ordinal", ORDINAL_COLUMN),
            ],
            &session,
            &sort_memory,
        )
        .await?;
        Ok(Self {
            sorted,
            chunk_bytes,
            entry_bytes,
            pending: None,
            ready: VecDeque::new(),
            exhausted: false,
            digest,
            chunk: sort_memory
                .pool
                .as_ref()
                .map(|pool| MemoryConsumer::new("keyed mutation key chunk").register(pool)),
        })
    }

    /// The rows the source returned, NULL keys and duplicates included, with
    /// the digest of their keys. Complete once [`Self::next_chunk`] has
    /// returned: the sort reads every row before it emits one.
    pub(super) fn digest(&self) -> KeyDigest {
        self.digest.get()
    }

    /// The next keys in key order, with the columns they carry: as many rows
    /// as are estimated to take `chunk_bytes` with their key set, and at
    /// least one. `None` after the last.
    ///
    /// The chunk's estimated bytes are taken from the session's pool in
    /// place of the last chunk's, and a refusal fails the read.
    pub(super) async fn next_chunk(&mut self) -> crate::Result<Option<Vec<RecordBatch>>> {
        let (chunk, bytes) = self.next_rows().await?;
        if let Some(reservation) = &self.chunk {
            reservation
                .try_resize(bytes)
                .map_err(|error| {
                    error.context(
                        "a keyed mutation could not hold a chunk of its staged keys: the \
                         session's memory pool has no room for it",
                    )
                })
                .map_err(DuckLakeError::DataFusion)?;
        }
        Ok(chunk)
    }

    /// [`Self::next_chunk`]'s rows, with their estimated bytes.
    async fn next_rows(&mut self) -> crate::Result<(Option<Vec<RecordBatch>>, usize)> {
        let mut chunk = Vec::new();
        let mut bytes = 0usize;
        loop {
            let Some((batch, size)) = self.ready.pop_front() else {
                if self.exhausted {
                    return Ok(((!chunk.is_empty()).then_some(chunk), bytes));
                }
                // A staged row the read refused fails the sort with the
                // mutation's own error, not DataFusion's wrapping of it.
                match self.sorted.try_next().await.map_err(super::from_df)? {
                    Some(batch) => self.absorb(&batch)?,
                    None => {
                        self.exhausted = true;
                        if let Some((row, _, size)) = self.pending.take() {
                            self.ready.push_back((row, size));
                        }
                    },
                }
                continue;
            };
            let room = self.chunk_bytes.saturating_sub(bytes);
            if size <= room {
                bytes += size;
                chunk.push(batch);
                continue;
            }
            let row_bytes = (size / batch.num_rows()).max(1);
            let fit = (room / row_bytes).max(usize::from(chunk.is_empty()));
            if fit >= batch.num_rows() {
                chunk.push(batch);
                return Ok((Some(chunk), bytes + size));
            }
            if fit > 0 {
                chunk.push(batch.slice(0, fit));
            }
            bytes += fit * row_bytes;
            self.ready.push_front((
                batch.slice(fit, batch.num_rows() - fit),
                size.saturating_sub(fit * row_bytes).max(1),
            ));
            return Ok((Some(chunk), bytes));
        }
    }

    /// Take a sorted batch: its rows but the last, without those another row
    /// with the same key follows, become ready; the last is kept back.
    fn absorb(&mut self, batch: &RecordBatch) -> crate::Result<()> {
        let rows = batch.num_rows();
        if rows == 0 {
            return Ok(());
        }
        let keys = batch.column(KEY_COLUMN).as_binary::<i64>();
        let carried = batch.project(&(LEADING_COLUMNS..batch.num_columns()).collect::<Vec<_>>())?;
        let row_bytes = carried.get_array_memory_size() / rows
            + keys.value_data().len() / rows
            + self.entry_bytes;
        if let Some((row, key, size)) = self.pending.take()
            && key.as_slice() != keys.value(0)
        {
            self.ready.push_back((row, size));
        }
        let mut keep = BooleanBuilder::with_capacity(rows);
        for row in 0..rows - 1 {
            keep.append_value(keys.value(row) != keys.value(row + 1));
        }
        keep.append_value(false);
        let distinct = arrow::compute::filter_record_batch(&carried, &keep.finish())?;
        if distinct.num_rows() > 0 {
            let size = distinct.num_rows() * row_bytes;
            self.ready.push_back((distinct, size));
        }
        self.pending = Some((
            carried.slice(rows - 1, 1),
            keys.value(rows - 1).to_vec(),
            row_bytes,
        ));
        Ok(())
    }
}

/// A sort key of an insert that failed to evaluate over the staged rows: the
/// one failure after which the rows are written in arrival order
/// ([`is_sort_key_failure`]).
#[derive(Debug)]
struct SortKeyFailure(DataFusionError);

impl std::fmt::Display for SortKeyFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "a sort key failed to evaluate: {}", self.0)
    }
}

impl std::error::Error for SortKeyFailure {}

/// Whether `error`, of [`sorted_rows`], is a sort key that failed to evaluate
/// over the staged rows, and nothing else: not a source that failed, nor a
/// sort that ran out of memory or disk.
pub(super) fn is_sort_key_failure(error: &DataFusionError) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(error) = current {
        if error.is::<SortKeyFailure>() {
            return true;
        }
        current = error.source();
    }
    false
}

/// `rows` (of `staged`, with their ordinals) sorted by `keys` (bound to
/// `staged`), rows with equal keys in the staged order, by a spilling sort
/// in `memory`.
///
/// The keys are evaluated over the staged rows as they arrive, in the types
/// they were planned against, and sorted as columns of their own. A key that
/// fails to evaluate fails the stream with an error [`is_sort_key_failure`]
/// tells apart.
pub(super) async fn sorted_rows(
    staged: &SchemaRef,
    rows: BoxStream<'static, DataFusionResult<StagedBatch>>,
    session: &TaskContext,
    keys: Vec<PhysicalSortExpr>,
    memory: &SortMemory,
) -> crate::Result<BoxStream<'static, DataFusionResult<RecordBatch>>> {
    let width = staged.fields().len();
    let failed =
        |error: DataFusionError| DataFusionError::External(Box::new(SortKeyFailure(error)));
    let mut fields: Vec<_> = staged.fields().iter().cloned().collect();
    let mut ordering = Vec::with_capacity(keys.len() + 1);
    for (index, key) in keys.iter().enumerate() {
        let name = format!("__ducklake_sort_{index}");
        let data_type = match key.expr.data_type(staged) {
            Ok(data_type) => data_type,
            Err(error) => {
                return Ok(futures::stream::once(async move { Err(failed(error)) }).boxed());
            },
        };
        ordering.push(PhysicalSortExpr::new(
            Arc::new(Column::new(&name, width + index)),
            key.options,
        ));
        fields.push(Arc::new(Field::new(name, data_type, true)));
    }
    let ordinal = fields.len();
    ordering.push(ascending("__ducklake_ordinal", ordinal));
    fields.push(Arc::new(Field::new(
        "__ducklake_ordinal",
        DataType::UInt64,
        false,
    )));
    let schema = Arc::new(Schema::new(fields));
    let rows = {
        let schema = Arc::clone(&schema);
        rows.map(move |staged| {
            let (first, batch) = staged?;
            let rows = batch.num_rows();
            let mut columns = batch.columns().to_vec();
            for key in &keys {
                columns.push(
                    key.expr
                        .evaluate(&batch)
                        .and_then(|value| value.into_array(rows))
                        .map_err(failed)?,
                );
            }
            columns.push(Arc::new(UInt64Array::from_iter_values(
                first..first + rows as u64,
            )));
            Ok(RecordBatch::try_new(Arc::clone(&schema), columns)?)
        })
        .boxed()
    };
    let sorted = sorted(schema, rows, ordering, session, memory).await?;
    let data: Vec<usize> = (0..width).collect();
    Ok(sorted.map(move |batch| Ok(batch?.project(&data)?)).boxed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::prelude::SessionContext;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]))
    }

    fn ids(ids: Vec<Option<i64>>) -> RecordBatch {
        RecordBatch::try_new(schema(), vec![Arc::new(Int64Array::from(ids))]).unwrap()
    }

    /// The chunks of `batches` (one partition each) as ids, under
    /// `chunk_bytes`, with the rows the source returned.
    async fn chunks(
        batches: Vec<RecordBatch>,
        chunk_bytes: usize,
    ) -> crate::Result<(Vec<Vec<i64>>, u64)> {
        let partitions: Vec<Vec<RecordBatch>> = batches.into_iter().map(|b| vec![b]).collect();
        let plan = MemorySourceConfig::try_new_exec(&partitions, schema(), None)?;
        let source = Arc::new(StagedSource::new(plan, vec![0], schema()));
        let mut keys = SortedKeys::new(KeySort {
            source,
            session: SessionContext::new().task_ctx(),
            key_columns: vec![0],
            carried: vec![0],
            not_null: None,
            null_key: None,
            sort_memory: SortMemory {
                bytes: 1 << 20,
                pool: None,
            },
            chunk_bytes,
        })
        .await?;
        let mut out = Vec::new();
        while let Some(chunk) = keys.next_chunk().await? {
            out.push(
                chunk
                    .iter()
                    .flat_map(|batch| {
                        batch
                            .column(0)
                            .as_primitive::<arrow::datatypes::Int64Type>()
                            .values()
                            .to_vec()
                    })
                    .collect(),
            );
        }
        Ok((out, keys.digest().rows))
    }

    /// The rows [`SortedKeys`] sorts for distinct `Int64` keys, `rows` per
    /// batch as a parquet scan returns them, scattered so that the sort has
    /// work to do: the key in the row format, the ordinal and the key carried.
    fn key_sort_rows(
        keys: usize,
        rows: usize,
    ) -> (SchemaRef, BoxStream<'static, DataFusionResult<RecordBatch>>) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("__ducklake_key", DataType::LargeBinary, false),
            Field::new("__ducklake_ordinal", DataType::UInt64, false),
            Field::new("id", DataType::Int64, true),
        ]));
        let converter = RowConverter::new(vec![SortField::new(DataType::Int64)]).unwrap();
        let batches = {
            let schema = Arc::clone(&schema);
            futures::stream::iter((0..keys).step_by(rows)).map(move |first| {
                let last = (first + rows).min(keys);
                // An odd multiplier permutes the ids modulo 2^64: distinct.
                let ids = Int64Array::from_iter_values(
                    (first as u64..last as u64)
                        .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) as i64),
                );
                let ids: ArrayRef = Arc::new(ids);
                let encoded = arrow::compute::cast(
                    &converter
                        .convert_columns(std::slice::from_ref(&ids))?
                        .try_into_binary()?,
                    &DataType::LargeBinary,
                )?;
                Ok(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        encoded,
                        Arc::new(UInt64Array::from_iter_values(first as u64..last as u64)),
                        ids,
                    ],
                )?)
            })
        };
        (schema, batches.boxed())
    }

    /// The memory the rows of [`key_sort_rows`] take in Arrow, per row.
    const KEY_SORT_ROW_BYTES: usize = 9 + 8 + 8 + 8;

    /// A key sort 10 and 50 times its memory spills and merges within its
    /// pool, under DataFusion's default merge reservation, a small one and
    /// none: every key comes back once, in order, and the pool never held
    /// more than its limit. Guards against merging the buffered batches as
    /// runs before a spill, which holds every run's first batch and its
    /// row-format keys at once: past the pool by its infallible growth under
    /// the default reservation, and resources exhausted under a small one
    /// (as 4.44M keys were under the default 128 MiB).
    #[tokio::test(flavor = "multi_thread")]
    async fn a_key_sort_over_its_memory_stays_in_its_pool() {
        const MEMORY: usize = 1 << 20;
        for spill_reservation in [None, Some(64 << 10), Some(0)] {
            for over in [10, 50] {
                let keys = over * MEMORY / KEY_SORT_ROW_BYTES;
                let mut config = datafusion::prelude::SessionConfig::new();
                if let Some(bytes) = spill_reservation {
                    config = config.with_sort_spill_reservation_bytes(bytes);
                }
                let session = SessionContext::new_with_config(config).task_ctx();
                let (schema, rows) = key_sort_rows(keys, 8192);
                let pool = Arc::new(SortPool::new(MEMORY));
                let case = format!("{keys} keys, merge reservation {spill_reservation:?}");
                let mut sorted = sorted_in(
                    schema,
                    rows,
                    vec![
                        ascending("__ducklake_key", KEY_COLUMN),
                        ascending("__ducklake_ordinal", ORDINAL_COLUMN),
                    ],
                    &session,
                    Arc::clone(&pool),
                )
                .await
                .unwrap();
                let mut seen = 0usize;
                let mut last: Option<Vec<u8>> = None;
                while let Some(batch) = sorted
                    .try_next()
                    .await
                    .unwrap_or_else(|error| panic!("{case}: {error}"))
                {
                    let keys = batch.column(KEY_COLUMN).as_binary::<i64>();
                    for key in keys.iter().flatten() {
                        if let Some(last) = &last {
                            assert!(last.as_slice() < key, "{case}: out of order");
                        }
                        last = Some(key.to_vec());
                    }
                    seen += batch.num_rows();
                }
                assert_eq!(seen, keys, "{case}");
                assert!(
                    pool.peak() <= MEMORY,
                    "{case}: the pool held {} bytes",
                    pool.peak()
                );
                assert!(pool.peak() > MEMORY / 2, "{case}: the sort filled its pool");
                assert_eq!(pool.reserved(), 0, "{case}");
            }
        }
    }

    /// Full staged rows as an upsert sorts them into a table's sort order:
    /// an id, two strings of about 100 bytes, numbers, the sort column `cat`
    /// (1000 values, so each run interleaves with the others) and the
    /// staged row's ordinal, `rows` per batch, strings as `string_type`.
    fn full_rows(
        count: usize,
        rows: usize,
        string_type: DataType,
    ) -> (SchemaRef, BoxStream<'static, DataFusionResult<RecordBatch>>) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("s1", string_type.clone(), true),
            Field::new("s2", string_type.clone(), true),
            Field::new("qty", DataType::Int64, true),
            Field::new("cat", DataType::Int32, true),
            Field::new("__ducklake_ordinal", DataType::UInt64, false),
        ]));
        let batches = {
            let schema = Arc::clone(&schema);
            futures::stream::iter((0..count).step_by(rows)).map(move |first| {
                let last = (first + rows).min(count);
                let range = first as u64..last as u64;
                let text = |salt: u64| -> DataFusionResult<ArrayRef> {
                    let values: arrow::array::StringArray = range
                        .clone()
                        .map(|i| {
                            Some(format!(
                                "{:032x}{:032x}{:032x}abcd",
                                i ^ salt,
                                i * 7,
                                i + salt
                            ))
                        })
                        .collect();
                    Ok(arrow::compute::cast(&values, &string_type)?)
                };
                Ok(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(
                            range.clone().map(|i| i as i64),
                        )),
                        text(1)?,
                        text(2)?,
                        Arc::new(Int64Array::from_iter_values(
                            range.clone().map(|i| (i * 13 % 100_000) as i64),
                        )),
                        Arc::new(arrow::array::Int32Array::from_iter_values(
                            range.clone().map(|i| (i % 1000) as i32),
                        )),
                        Arc::new(UInt64Array::from_iter_values(range)),
                    ],
                )?)
            })
        };
        (schema, batches.boxed())
    }

    /// What a row of [`full_rows`] takes in Arrow: the id, the two strings
    /// and their offsets, `qty`, `cat` and the ordinal.
    const FULL_ROW_BYTES: usize = 8 + 2 * (100 + 4) + 8 + 4 + 8;

    /// A sort of full rows of about 240 bytes, 10 and 50 times its memory,
    /// into a table's sort order (`cat`, then the ordinal) spills and merges
    /// within its pool, under DataFusion's default merge reservation, a
    /// small one and none: every row comes back once, in order, and the
    /// pool never held more than its limit. Guards against the upsert of a
    /// table with a sort order failing with resources exhausted once its
    /// rows are many times `sort_memory_bytes`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_full_row_sort_over_its_memory_stays_in_its_pool() {
        const MEMORY: usize = 1 << 20;
        for string_type in [DataType::Utf8, DataType::Utf8View] {
            for spill_reservation in [None, Some(64 << 10), Some(0)] {
                for over in [10, 50] {
                    let count = over * MEMORY / FULL_ROW_BYTES;
                    let mut config = datafusion::prelude::SessionConfig::new();
                    if let Some(bytes) = spill_reservation {
                        config = config.with_sort_spill_reservation_bytes(bytes);
                    }
                    let session = SessionContext::new_with_config(config).task_ctx();
                    let (schema, rows) = full_rows(count, 8192, string_type.clone());
                    let pool = Arc::new(SortPool::new(MEMORY));
                    let case = format!(
                        "{count} rows of {string_type}, merge reservation {spill_reservation:?}"
                    );
                    let mut sorted = sorted_in(
                        schema,
                        rows,
                        vec![ascending("cat", 4), ascending("__ducklake_ordinal", 5)],
                        &session,
                        Arc::clone(&pool),
                    )
                    .await
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
                    let mut seen = 0usize;
                    let mut last: Option<(i32, u64)> = None;
                    while let Some(batch) = sorted
                        .try_next()
                        .await
                        .unwrap_or_else(|error| panic!("{case}: {error}"))
                    {
                        let cats = batch
                            .column(4)
                            .as_primitive::<arrow::datatypes::Int32Type>();
                        let ordinals = batch
                            .column(5)
                            .as_primitive::<arrow::datatypes::UInt64Type>();
                        for (cat, ordinal) in cats.values().iter().zip(ordinals.values()) {
                            let key = (*cat, *ordinal);
                            if let Some(last) = last {
                                assert!(last < key, "{case}: out of order");
                            }
                            last = Some(key);
                        }
                        seen += batch.num_rows();
                    }
                    assert_eq!(seen, count, "{case}");
                    assert!(
                        pool.peak() <= MEMORY,
                        "{case}: the pool held {} bytes",
                        pool.peak()
                    );
                    assert!(pool.peak() > MEMORY / 2, "{case}: the sort filled its pool");
                    assert_eq!(pool.reserved(), 0, "{case}");
                }
            }
        }
    }

    /// Views at any depth of a list, struct or map are sorted in their offset
    /// layout and come back as they were, NULLs included; other columns are
    /// left as they are. Guards against a cast into or out of the sort's
    /// layout that loses a value or changes a type.
    #[test]
    fn views_round_trip_through_the_sort_layout() {
        use arrow::array::{
            BinaryViewBuilder, ListBuilder, MapBuilder, StringViewArray, StringViewBuilder,
            StructArray,
        };
        let mut list = ListBuilder::new(StringViewBuilder::new());
        list.append_value([Some("a long value past the inline twelve bytes"), None]);
        list.append_null();
        let mut map = MapBuilder::new(None, StringViewBuilder::new(), BinaryViewBuilder::new());
        map.keys().append_value("key");
        map.values()
            .append_value(b"a long binary value past twelve bytes");
        map.append(true).unwrap();
        map.append(false).unwrap();
        let views: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some("short"),
            Some("a value longer than twelve bytes"),
        ]));
        let structs: ArrayRef = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("s", DataType::Utf8View, true)),
            Arc::clone(&views),
        )]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![Some(1), None])),
            views,
            Arc::new(list.finish()),
            structs,
            Arc::new(map.finish()),
        ];
        let schema = Arc::new(Schema::new(
            ["id", "v", "l", "st", "m"]
                .iter()
                .zip(&columns)
                .map(|(name, column)| Field::new(*name, column.data_type().clone(), true))
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
        let sorting = sort_schema(&schema);
        let types: Vec<String> = sorting
            .fields()
            .iter()
            .map(|field| field.data_type().to_string())
            .collect();
        assert!(
            types.iter().all(|t| !t.contains("View")),
            "no view is left in the sort's layout: {types:?}"
        );
        assert_eq!(sorting.field(0), schema.field(0));
        let sorted = relaid(&batch, &sorting).unwrap();
        assert_eq!(relaid(&sorted, &schema).unwrap(), batch);
    }

    /// Keys come back distinct and in order, NULLs left out, whatever the
    /// chunk size cuts them into; every chunk holds at least one key and no
    /// more than its bytes allow. Guards against a key lost or repeated where
    /// a chunk ends inside a sorted batch.
    #[tokio::test]
    async fn chunks_hold_distinct_keys_in_order() {
        let staged = || {
            vec![
                ids(vec![Some(5), None, Some(3), Some(9)]),
                ids(vec![Some(3), Some(1), None, Some(9), Some(7)]),
                ids(vec![Some(9)]),
            ]
        };
        // One id takes its value, its null bit's share, its encoded key and
        // the key set's entry: a little over 264 bytes.
        for (chunk_bytes, largest) in [(1, 1), (600, 2), (1 << 20, 5)] {
            let (chunks, rows) = chunks(staged(), chunk_bytes).await.unwrap();
            assert_eq!(rows, 10, "every staged row is counted");
            assert_eq!(chunks.concat(), vec![1, 3, 5, 7, 9], "{chunk_bytes}");
            assert!(chunks.iter().all(|chunk| !chunk.is_empty()));
            assert_eq!(
                chunks.iter().map(Vec::len).max(),
                Some(largest),
                "chunks of {chunk_bytes} bytes: {chunks:?}"
            );
        }
    }
}
