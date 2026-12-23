//! Unified DAG runner executing CPU tasks, data-plane compute shards, and
//! heterogeneous external device/IO nodes without blocking CPU workers.

use std::any::Any;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use shardag_graph::{
    Dag, DeviceClass, EventStore, OutputSlot, OutputStore, PruneReason, ResourceId, TaskContext,
    TaskContinuation, TaskError, TaskId, TaskOutput, TaskOutputs, TaskResult,
    validate_task_outputs,
};
use shardag_plan::{CompiledDag, CompiledPlan};

use crate::compute::{ComputeExecutor, HelpOutcome, TaskTraceGuard};
use crate::hetero::{
    CompletionSink, ExternalBackend, ExternalResult, ExternalRouter, ExternalSubmission,
};
use crate::report::{
    ExternalSpan, Failure, PrunedTask, RunError, RunReport, SkipReason, SkippedTask, TaskTiming,
    WorkerPhase, WorkerSpan,
};

type PoolSpanBuffer = Mutex<Vec<(Instant, Instant, WorkerPhase)>>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagRunnerError {
    pub workers: usize,
    pub message: String,
}

impl std::fmt::Display for DagRunnerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "worker pool initialization failed ({} workers): {}",
            self.workers, self.message
        )
    }
}

impl std::error::Error for DagRunnerError {}

/// Compile-time/construction-time execution mode for [`DagRunner`].
///
/// Tracing overhead is fixed when the runner is constructed: `Fast` keeps only
/// scheduling code around task bodies, while `Profiled` instantiates timing
/// wrappers. Switching modes requires constructing a new runner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DagRunnerMode {
    /// Production default: never reads per-task clocks or constructs [`TaskTiming`].
    #[default]
    Fast,
    /// Per-task and external-node timing enabled.
    Profiled,
}

/// Failure handling policy for a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FailurePolicy {
    /// Skip only the failing branch; independent branches continue and commit.
    BranchSkip,
    /// Abort the entire run on the first failure (default).
    #[default]
    AbortRun,
}

/// Test-only scheduling order perturbation hook.
///
/// Permutes ready dequeue order and optionally yields at task boundaries under
/// a fixed seed to uncover order-dependent bugs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrderShim {
    pub seed: u64,
    /// Bit mask selecting yield points; `0` disables artificial yields.
    pub delay_mask: u64,
}

#[derive(Clone, Default)]
pub struct RunOptions {
    /// Whether to collect per-task timings (effective only on
    /// [`DagRunnerMode::Profiled`] runners).
    pub collect_timings: bool,
    /// Whether to collect scheduler phase spans (effective only on
    /// [`DagRunnerMode::Profiled`] runners).
    pub collect_worker_trace: bool,
    pub failure_policy: FailurePolicy,
    /// Caller-supplied environment exposed via [`TaskContext::env`].
    pub env: Option<Arc<dyn Any + Send + Sync>>,
    /// Test-only order perturbation; `None` in production.
    pub order_shim: Option<OrderShim>,
}

impl RunOptions {
    pub fn with_env(env: Arc<dyn Any + Send + Sync>) -> Self {
        RunOptions {
            collect_timings: true,
            collect_worker_trace: false,
            failure_policy: FailurePolicy::AbortRun,
            env: Some(env),
            order_shim: None,
        }
    }

    pub fn branch_skip() -> Self {
        RunOptions {
            failure_policy: FailurePolicy::BranchSkip,
            collect_timings: false,
            ..RunOptions::default()
        }
    }

    pub fn profiled() -> Self {
        RunOptions {
            collect_timings: true,
            collect_worker_trace: true,
            failure_policy: FailurePolicy::AbortRun,
            env: None,
            order_shim: None,
        }
    }
}

#[repr(align(64))]
struct Padded<T>(T);

/// Process-wide external request identifier counter so multiple `DagRunner`
/// instances sharing one `ExternalBackend` never collide on `request_id`.
static NEXT_EXTERNAL_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_external_request_id() -> u64 {
    let id = NEXT_EXTERNAL_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        NEXT_EXTERNAL_REQUEST_ID.fetch_add(1, Ordering::Relaxed)
    } else {
        id
    }
}

struct ComputeAttachment {
    executor: Arc<ComputeExecutor>,
    wake_hook_id: u64,
    preempt_id: u64,
}

impl Drop for ComputeAttachment {
    fn drop(&mut self) {
        self.executor.unregister_wake_hook(self.wake_hook_id);
        self.executor.unregister_preempt_target(self.preempt_id);
    }
}

pub struct DagRunner {
    workers: usize,
    mode: DagRunnerMode,
    shared: Arc<PoolShared>,
    run_lock: Mutex<()>,
    handles: Mutex<Vec<std::thread::JoinHandle<()>>>,
    compute_attachment: Mutex<Option<ComputeAttachment>>,
    scratch: Mutex<Option<RuntimeScratch>>,
    empty_events: Arc<Mutex<EventStore>>,
    empty_event_emits: Arc<Vec<Vec<(String, String)>>>,
}

struct PriorityHint {
    plan: Arc<CompiledPlan>,
    values: Arc<Vec<u8>>,
}

struct PoolShared {
    state: Mutex<PoolState>,
    cv: Condvar,
    /// Number of workers currently blocked in `cv.wait`.
    pool_waiters: Padded<AtomicUsize>,
    /// Fast flag avoiding `compute.read()` when no compute executor is attached.
    has_compute: AtomicBool,
    /// Unified CPU plane: optional lane-only [`ComputeExecutor`] whose shards
    /// are executed by idle DAG workers.
    compute: RwLock<Option<Arc<ComputeExecutor>>>,
    /// Optional router dispatching heterogeneous external nodes.
    external_router: RwLock<Option<Arc<ExternalRouter>>>,
    /// Previous `Profiled` run's weighted bottom-level priority hint, keyed by
    /// `Arc<CompiledPlan>` identity.
    hint: Mutex<Option<PriorityHint>>,
    /// Set when the current `Profiled` job requested scheduler tracing.
    trace_workers: AtomicBool,
    /// Per-worker parked/compute intervals recorded while workers are between jobs.
    pool_spans: Arc<Vec<PoolSpanBuffer>>,
    /// Currently published job (weak handle used by compute wake hook).
    active_job: Mutex<Option<Weak<Job>>>,
    /// Number of workers holding an `Arc<Job>` lease.
    ///
    /// Incremented while holding `state` when cloning `state.current`, and
    /// decremented *after* the local `Arc<Job>` drops. Waiting for zero before
    /// returning guarantees `RunOptions.env` has no lingering worker owners on
    /// normal completion (on abort/timeout, `run_compiled_with_timeout` may
    /// return early while retiring workers finish unwinding).
    leases: Mutex<LeaseState>,
    leases_cv: Condvar,
    /// Number of live worker threads (decremented on exit or unwind).
    live: Padded<AtomicUsize>,
    /// Set on drop; workers check it at task boundaries and cooperative tasks
    /// can observe it via [`TaskContext::cancelled`].
    cancel: Arc<AtomicBool>,
    /// Set while a compute dispatch is waiting for helpers.
    preempt: Arc<AtomicBool>,
    /// Set when a run times out or aborts before leases drain.
    retiring: AtomicBool,
    /// Fault injection flag for liveness tests.
    #[cfg(any(test, feature = "test-hooks"))]
    fault: AtomicBool,
    /// Test hook invoked after `job.finish()` and before releasing the lease.
    #[cfg(any(test, feature = "test-hooks"))]
    lease_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    #[cfg(any(test, feature = "test-hooks"))]
    lease_hook_set: AtomicBool,
}

#[derive(Default)]
struct LeaseState {
    active: usize,
}

struct PoolState {
    current: Option<Arc<Job>>,
    shutdown: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExternalSubmitState {
    Submitting,
    Submitted,
}

struct InFlightExternal {
    request_id: u64,
    task: TaskId,
    class: DeviceClass,
    generation: u32,
    submit_worker: usize,
    submitted_at: Option<Instant>,
    deadline: Option<Instant>,
    submit_state: ExternalSubmitState,
}

struct RuntimeScratch {
    indegree: Vec<u32>,
    ready: Vec<VecDeque<TaskId>>,
    blocked: Vec<VecDeque<TaskId>>,
    resource_owner: Vec<Option<TaskId>>,
    default_consumer_counts: Vec<u32>,
    named_consumer_counts: Vec<u32>,
    state: Vec<TaskState>,
    continuations: Vec<Option<TaskContinuation>>,
    in_flight_external: Vec<Option<InFlightExternal>>,
    in_flight_by_id: HashMap<u64, u32>,
    free_external: Vec<u32>,
    external_deadlines: BinaryHeap<Reverse<(Instant, u64)>>,
    cancelled_while_submitting: Vec<u64>,
}

struct Job {
    plan: Arc<CompiledPlan>,
    state: (Mutex<Runtime>, Condvar),
    outputs: Arc<RwLock<OutputStore>>,
    context: TaskContext,
    options: RunOptions,
    external_router: Option<Arc<ExternalRouter>>,
    compute: Option<Arc<ComputeExecutor>>,
    start: Instant,
    /// Per-worker trace buffers (avoids cross-worker mutex contention).
    worker_spans: Vec<Mutex<Vec<WorkerSpan>>>,
    /// Per-worker pool-level parked/compute intervals shared with workers outside `work_job`.
    pool_spans: Arc<Vec<PoolSpanBuffer>>,
    done: (Mutex<bool>, Condvar),
}

impl Job {
    #[allow(clippy::too_many_arguments)]
    fn new(
        plan: Arc<CompiledPlan>,
        options: RunOptions,
        profiled: bool,
        external_router: Option<Arc<ExternalRouter>>,
        compute: Option<Arc<ComputeExecutor>>,
        preempt: Arc<AtomicBool>,
        cancel: Arc<AtomicBool>,
        priority_hints: Option<Arc<Vec<u8>>>,
        pool_spans: Arc<Vec<PoolSpanBuffer>>,
        empty_events: &Arc<Mutex<EventStore>>,
        empty_event_emits: &Arc<Vec<Vec<(String, String)>>>,
        scratch: Option<RuntimeScratch>,
        workers: usize,
    ) -> Self {
        let n = plan.tasks().len();
        let res_len = plan.resource_names().len();
        let priorities = match priority_hints {
            Some(hints) if hints.len() == n => hints,
            _ => Arc::clone(plan.priorities_arc()),
        };

        let (
            mut indegree,
            mut ready,
            mut blocked,
            mut resource_owner,
            mut default_consumer_counts,
            mut named_consumer_counts,
            mut state,
            mut continuations,
            mut in_flight_external,
            mut in_flight_by_id,
            mut free_external,
            mut external_deadlines,
            mut cancelled_while_submitting,
        ) = match scratch {
            Some(s) => (
                s.indegree,
                s.ready,
                s.blocked,
                s.resource_owner,
                s.default_consumer_counts,
                s.named_consumer_counts,
                s.state,
                s.continuations,
                s.in_flight_external,
                s.in_flight_by_id,
                s.free_external,
                s.external_deadlines,
                s.cancelled_while_submitting,
            ),
            None => (
                Vec::with_capacity(n),
                Vec::with_capacity(256),
                Vec::with_capacity(res_len),
                Vec::with_capacity(res_len),
                Vec::with_capacity(n),
                Vec::with_capacity(plan.named_consumer_counts().len()),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::new(),
                HashMap::new(),
                Vec::new(),
                BinaryHeap::new(),
                Vec::new(),
            ),
        };

        indegree.clear();
        indegree.extend_from_slice(plan.initial_indegree());

        if ready.len() != 256 {
            ready.resize_with(256, VecDeque::new);
            for bucket in &mut ready {
                bucket.clear();
            }
        }

        for list in &mut blocked {
            list.clear();
        }
        blocked.resize_with(res_len, VecDeque::new);

        resource_owner.clear();
        resource_owner.resize(res_len, None);

        default_consumer_counts.clear();
        default_consumer_counts.extend_from_slice(plan.default_consumer_counts());

        named_consumer_counts.clear();
        named_consumer_counts.extend_from_slice(plan.named_consumer_counts());

        state.clear();
        state.resize(n, TaskState::Pending);

        for slot in &mut continuations {
            *slot = None;
        }
        continuations.resize_with(n, || None);

        in_flight_external.clear();
        in_flight_by_id.clear();
        free_external.clear();
        external_deadlines.clear();
        cancelled_while_submitting.clear();

        let outputs = Arc::new(RwLock::new(OutputStore::new(
            plan.layout().tasks(),
            plan.layout().named_count(),
        )));
        let (events, event_emits) = if plan.has_events() {
            (
                Arc::new(Mutex::new(EventStore::default())),
                Arc::clone(plan.event_emits_arc()),
            )
        } else {
            (Arc::clone(empty_events), Arc::clone(empty_event_emits))
        };
        let context = TaskContext::new(
            Arc::clone(&outputs),
            events,
            Arc::clone(plan.layout()),
            Arc::clone(plan.liveness()),
            options.env.clone(),
            Arc::clone(&cancel),
            preempt,
            event_emits,
        );

        let mut ready_bits = [0u64; 4];
        for &id in plan.initial_ready() {
            let level = priorities[id.index()] as usize;
            ready[level].push_back(id);
            ready_bits[level / 64] |= 1u64 << (level % 64);
        }

        let collect_timings = profiled && options.collect_timings;
        let trace_workers = profiled && options.collect_worker_trace;
        let runtime = Runtime {
            indegree,
            priorities,
            ready,
            ready_bits,
            blocked,
            running: 0,
            waiting_job_workers: 0,
            awaiting_external: 0,
            next_ext_gen: 1,
            in_flight_external,
            in_flight_by_id,
            free_external,
            external_deadlines,
            cancelled_while_submitting,
            external_spans: Vec::with_capacity(if collect_timings && plan.has_external() {
                plan.external_task_count()
            } else {
                0
            }),
            max_concurrency: 0,
            resource_owner,
            default_consumer_counts,
            named_consumer_counts,
            released_outputs: 0,
            state,
            continuations,
            completed: Vec::with_capacity(n),
            skipped: Vec::new(),
            skipped_nodes: Vec::new(),
            pending_wakes: 0,
            pruned: Vec::new(),
            failures: Vec::new(),
            aborted: false,
            timings: Vec::with_capacity(if collect_timings { n } else { 0 }),
            order_counter: 0,
        };
        let worker_spans = if trace_workers {
            (0..workers).map(|_| Mutex::new(Vec::new())).collect()
        } else {
            Vec::new()
        };
        Job {
            outputs,
            context,
            options,
            external_router,
            compute,
            start: Instant::now(),
            worker_spans,
            pool_spans,
            done: (Mutex::new(false), Condvar::new()),
            state: (Mutex::new(runtime), Condvar::new()),
            plan,
        }
    }

    fn finish(&self) {
        let notify = {
            let mut done = lock(&self.done.0);
            if *done {
                false
            } else {
                *done = true;
                true
            }
        };
        if notify {
            self.done.1.notify_all();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TaskState {
    Pending,
    Running,
    AwaitingExternal,
    Done,
    Pruned,
    Failed,
    Skipped,
}

struct Runtime {
    indegree: Vec<u32>,
    priorities: Arc<Vec<u8>>,
    ready: Vec<VecDeque<TaskId>>,
    ready_bits: [u64; 4],
    blocked: Vec<VecDeque<TaskId>>,
    running: usize,
    waiting_job_workers: usize,
    awaiting_external: usize,
    next_ext_gen: u32,
    in_flight_external: Vec<Option<InFlightExternal>>,
    in_flight_by_id: HashMap<u64, u32>,
    free_external: Vec<u32>,
    external_deadlines: BinaryHeap<Reverse<(Instant, u64)>>,
    cancelled_while_submitting: Vec<u64>,
    external_spans: Vec<ExternalSpan>,
    max_concurrency: usize,
    resource_owner: Vec<Option<TaskId>>,
    default_consumer_counts: Vec<u32>,
    named_consumer_counts: Vec<u32>,
    released_outputs: usize,
    state: Vec<TaskState>,
    continuations: Vec<Option<TaskContinuation>>,
    completed: Vec<TaskId>,
    skipped: Vec<SkippedTask>,
    skipped_nodes: Vec<TaskId>,
    pending_wakes: usize,
    pruned: Vec<PrunedTask>,
    failures: Vec<Failure>,
    aborted: bool,
    timings: Vec<TaskTiming>,
    order_counter: u64,
}

impl Runtime {
    fn take_scratch(&mut self) -> RuntimeScratch {
        let mut ready = std::mem::take(&mut self.ready);
        for (word, &bits_ref) in self.ready_bits.iter().enumerate() {
            let mut bits = bits_ref;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                ready[word * 64 + bit].clear();
                bits &= bits - 1;
            }
        }
        self.ready_bits = [0; 4];
        let mut blocked = std::mem::take(&mut self.blocked);
        for list in &mut blocked {
            list.clear();
        }
        let mut continuations = std::mem::take(&mut self.continuations);
        for slot in &mut continuations {
            *slot = None;
        }
        let mut in_flight_external = std::mem::take(&mut self.in_flight_external);
        in_flight_external.clear();
        let mut in_flight_by_id = std::mem::take(&mut self.in_flight_by_id);
        in_flight_by_id.clear();
        let mut free_external = std::mem::take(&mut self.free_external);
        free_external.clear();
        let mut external_deadlines = std::mem::take(&mut self.external_deadlines);
        external_deadlines.clear();
        let mut cancelled_while_submitting = std::mem::take(&mut self.cancelled_while_submitting);
        cancelled_while_submitting.clear();
        RuntimeScratch {
            indegree: std::mem::take(&mut self.indegree),
            ready,
            blocked,
            resource_owner: std::mem::take(&mut self.resource_owner),
            default_consumer_counts: std::mem::take(&mut self.default_consumer_counts),
            named_consumer_counts: std::mem::take(&mut self.named_consumer_counts),
            state: std::mem::take(&mut self.state),
            continuations,
            in_flight_external,
            in_flight_by_id,
            free_external,
            external_deadlines,
            cancelled_while_submitting,
        }
    }
}

#[inline]
fn is_live_deadline(rt: &Runtime, req_id: u64, dl: Instant) -> bool {
    let Some(&slot) = rt.in_flight_by_id.get(&req_id) else {
        return false;
    };
    rt.in_flight_external
        .get(slot as usize)
        .and_then(Option::as_ref)
        .is_some_and(|e| e.request_id == req_id && e.deadline == Some(dl))
}

fn insert_external(rt: &mut Runtime, mut entry: InFlightExternal) -> (u64, u32, bool) {
    let prev_earliest = peek_earliest_deadline(rt);
    let slot = if let Some(slot) = rt.free_external.pop() {
        slot
    } else {
        let slot = rt.in_flight_external.len() as u32;
        rt.in_flight_external.push(None);
        slot
    };
    let generation = rt.next_ext_gen;
    rt.next_ext_gen = rt.next_ext_gen.wrapping_add(1).max(1);
    let request_id = next_external_request_id();
    entry.request_id = request_id;
    entry.generation = generation;
    let deadline = entry.deadline;
    rt.in_flight_external[slot as usize] = Some(entry);
    rt.in_flight_by_id.insert(request_id, slot);
    rt.awaiting_external += 1;
    let mut earlier = false;
    if let Some(dl) = deadline {
        rt.external_deadlines.push(Reverse((dl, request_id)));
        earlier = prev_earliest.is_none_or(|prev| dl < prev);
    }
    (request_id, generation, earlier)
}

fn take_external(rt: &mut Runtime, request_id: u64, generation: u32) -> Option<InFlightExternal> {
    let &slot = rt.in_flight_by_id.get(&request_id)?;
    let idx = slot as usize;
    let entry_ref = rt.in_flight_external.get(idx)?.as_ref()?;
    if entry_ref.request_id != request_id || entry_ref.generation != generation {
        return None;
    }
    rt.in_flight_by_id.remove(&request_id);
    let entry = rt.in_flight_external[idx].take()?;
    rt.free_external.push(slot);
    rt.awaiting_external = rt.awaiting_external.saturating_sub(1);
    Some(entry)
}

#[inline]
fn peek_earliest_deadline(rt: &mut Runtime) -> Option<Instant> {
    let &Reverse((dl, req_id)) = rt.external_deadlines.peek()?;
    if is_live_deadline(rt, req_id, dl) {
        return Some(dl);
    }
    peek_earliest_deadline_slow(rt)
}

#[cold]
#[inline(never)]
fn peek_earliest_deadline_slow(rt: &mut Runtime) -> Option<Instant> {
    rt.external_deadlines.pop();
    while let Some(&Reverse((dl, req_id))) = rt.external_deadlines.peek() {
        if is_live_deadline(rt, req_id, dl) {
            return Some(dl);
        }
        rt.external_deadlines.pop();
    }
    None
}

impl DagRunner {
    /// Create a persistent worker pool using [`DagRunnerMode::Fast`].
    pub fn new(workers: usize) -> Result<Self, DagRunnerError> {
        Self::with_mode(workers, DagRunnerMode::Fast)
    }

    /// Explicitly create a `Fast` runner (alias for [`Self::new`]).
    pub fn fast(workers: usize) -> Result<Self, DagRunnerError> {
        Self::with_mode(workers, DagRunnerMode::Fast)
    }

    /// Create a runner with per-task and external-node timing enabled.
    pub fn profiled(workers: usize) -> Result<Self, DagRunnerError> {
        Self::with_mode(workers, DagRunnerMode::Profiled)
    }

    /// Create a runner with an explicit [`DagRunnerMode`].
    pub fn with_mode(workers: usize, mode: DagRunnerMode) -> Result<Self, DagRunnerError> {
        if workers == 0 {
            return Err(DagRunnerError {
                workers,
                message: "workers must be >= 1".to_string(),
            });
        }
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                current: None,
                shutdown: false,
            }),
            cv: Condvar::new(),
            pool_waiters: Padded(AtomicUsize::new(0)),
            has_compute: AtomicBool::new(false),
            compute: RwLock::new(None),
            external_router: RwLock::new(None),
            hint: Mutex::new(None),
            trace_workers: AtomicBool::new(false),
            pool_spans: Arc::new((0..workers).map(|_| Mutex::new(Vec::new())).collect()),
            active_job: Mutex::new(None),
            leases: Mutex::new(LeaseState::default()),
            leases_cv: Condvar::new(),
            live: Padded(AtomicUsize::new(workers)),
            cancel: Arc::new(AtomicBool::new(false)),
            preempt: Arc::new(AtomicBool::new(false)),
            retiring: AtomicBool::new(false),
            #[cfg(any(test, feature = "test-hooks"))]
            fault: AtomicBool::new(false),
            #[cfg(any(test, feature = "test-hooks"))]
            lease_hook: Mutex::new(None),
            #[cfg(any(test, feature = "test-hooks"))]
            lease_hook_set: AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(workers);
        for worker in 0..workers {
            let thread_shared = Arc::clone(&shared);
            let spawn = move || match mode {
                DagRunnerMode::Fast => pool_worker::<false>(worker, &thread_shared),
                DagRunnerMode::Profiled => pool_worker::<true>(worker, &thread_shared),
            };
            match std::thread::Builder::new()
                .name(format!("dag-worker-{worker}"))
                .spawn(spawn)
            {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    if let Ok(mut state) = shared.state.lock() {
                        state.shutdown = true;
                    }
                    shared.cv.notify_all();
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(DagRunnerError {
                        workers,
                        message: format!("failed to spawn worker thread: {err}"),
                    });
                }
            }
        }
        Ok(DagRunner {
            workers,
            mode,
            shared,
            run_lock: Mutex::new(()),
            handles: Mutex::new(handles),
            compute_attachment: Mutex::new(None),
            scratch: Mutex::new(None),
            empty_events: Arc::new(Mutex::new(EventStore::default())),
            empty_event_emits: Arc::new(Vec::new()),
        })
    }

    pub fn auto() -> Result<Self, DagRunnerError> {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self::new(workers)
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    pub fn mode(&self) -> DagRunnerMode {
        self.mode
    }

    /// Attach the lane-only [`ComputeExecutor`] to this worker pool so idle
    /// DAG workers help drain unclaimed compute shards.
    ///
    /// Multiple `DagRunner` pools may attach to the same [`ComputeExecutor`]
    /// concurrently without overwriting each other's wake hooks or preemption
    /// targets. On drop (or re-attach), this runner's registrations are removed
    /// automatically.
    pub fn attach_compute_executor(&self, executor: Arc<ComputeExecutor>) {
        // Drop any previous attachment first so stale hooks are cleaned up.
        *lock(&self.compute_attachment) = None;
        *self.shared.compute.write().unwrap_or_else(recover_poisoned) = Some(Arc::clone(&executor));
        self.shared.has_compute.store(true, Ordering::Release);
        let weak_shared = Arc::downgrade(&self.shared);
        let wake_hook_id = executor.register_wake_hook(Arc::new(move || {
            let Some(shared) = weak_shared.upgrade() else {
                return;
            };
            // Lock order: `pool.state -> active_job -> job.state.0`.
            let state = lock(&shared.state);
            let job = lock(&shared.active_job).as_ref().and_then(Weak::upgrade);
            let notify_job = if let Some(ref job) = job {
                lock(&job.state.0).waiting_job_workers > 0
            } else {
                false
            };
            let notify_pool = shared.pool_waiters.0.load(Ordering::Acquire) > 0;
            drop(state);
            if notify_job && let Some(job) = job {
                job.state.1.notify_all();
            }
            if notify_pool {
                shared.cv.notify_all();
            }
        }));
        let preempt_id = executor.register_preempt_target(Arc::clone(&self.shared.preempt));
        *lock(&self.compute_attachment) = Some(ComputeAttachment {
            executor,
            wake_hook_id,
            preempt_id,
        });
    }

    /// Attach an [`ExternalRouter`] handling heterogeneous external DAG nodes.
    pub fn attach_external_router(&self, router: Arc<ExternalRouter>) {
        *self
            .shared
            .external_router
            .write()
            .unwrap_or_else(recover_poisoned) = Some(router);
    }

    /// Register or replace the [`ExternalBackend`] for a single [`DeviceClass`].
    ///
    /// Clones the currently attached router (or creates a new one) so in-flight
    /// jobs continue seeing a consistent snapshot.
    pub fn attach_external_backend(&self, class: DeviceClass, backend: Arc<dyn ExternalBackend>) {
        let mut slot = self
            .shared
            .external_router
            .write()
            .unwrap_or_else(recover_poisoned);
        let mut router = slot
            .as_ref()
            .map(|existing| (**existing).clone())
            .unwrap_or_default();
        router.register(class, backend);
        *slot = Some(Arc::new(router));
    }

    /// Fault injection (test/debug): causes the next scheduling iteration on
    /// one worker to panic and exit.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn inject_worker_fault(&self) {
        self.shared.fault.store(true, Ordering::Release);
        self.shared.cv.notify_all();
    }

    /// Test hook invoked after `job.finish()` and before releasing a job lease.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_worker_lease_hook_for_test<F>(&self, hook: F)
    where
        F: Fn() + Send + Sync + 'static,
    {
        *lock(&self.shared.lease_hook) = Some(Arc::new(hook));
        self.shared.lease_hook_set.store(true, Ordering::Release);
    }

    /// Clear the hook registered with [`Self::set_worker_lease_hook_for_test`].
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn clear_worker_lease_hook_for_test(&self) {
        self.shared.lease_hook_set.store(false, Ordering::Release);
        *lock(&self.shared.lease_hook) = None;
    }

    /// Test hook: intentionally poison `PoolShared::state` to verify graceful
    /// recovery during shutdown.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn poison_state_for_test(&self) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = self
                .shared
                .state
                .lock()
                .expect("first lock should not be poisoned");
            panic!("poison_state_for_test: intentionally poisoning DagRunner::state");
        }));
    }

    /// Number of worker threads still alive.
    pub fn live_workers(&self) -> usize {
        self.shared.live.0.load(Ordering::Acquire)
    }

    /// Convenience entry compiling `dag` on each call.
    pub fn run(&self, dag: &Dag) -> Result<RunReport, RunError> {
        let compiled = CompiledDag::compile(dag);
        self.run_compiled(&compiled)
    }

    /// Execute a precompiled static plan.
    pub fn run_compiled(&self, compiled: &CompiledDag) -> Result<RunReport, RunError> {
        self.run_compiled_with(compiled, RunOptions::default())
    }

    pub fn run_compiled_with_env(
        &self,
        compiled: &CompiledDag,
        env: Arc<dyn Any + Send + Sync>,
    ) -> Result<RunReport, RunError> {
        self.run_compiled_with(compiled, RunOptions::with_env(env))
    }

    pub fn run_compiled_with_env_timings(
        &self,
        compiled: &CompiledDag,
        env: Arc<dyn Any + Send + Sync>,
        collect_timings: bool,
    ) -> Result<RunReport, RunError> {
        let enable = self.mode == DagRunnerMode::Profiled && collect_timings;
        self.run_compiled_with(
            compiled,
            RunOptions {
                collect_timings: enable,
                collect_worker_trace: enable,
                failure_policy: FailurePolicy::AbortRun,
                env: Some(env),
                order_shim: None,
            },
        )
    }

    /// Serial reference execution along topological order on the caller thread.
    pub fn run_compiled_serial_with_env(
        &self,
        compiled: &CompiledDag,
        env: Arc<dyn Any + Send + Sync>,
    ) -> Result<RunReport, RunError> {
        self.run_compiled_serial_with(compiled, RunOptions::with_env(env))
    }

    pub fn run_compiled_serial_with_env_timings(
        &self,
        compiled: &CompiledDag,
        env: Arc<dyn Any + Send + Sync>,
        collect_timings: bool,
    ) -> Result<RunReport, RunError> {
        let enable = self.mode == DagRunnerMode::Profiled && collect_timings;
        self.run_compiled_serial_with(
            compiled,
            RunOptions {
                collect_timings: enable,
                collect_worker_trace: false,
                failure_policy: FailurePolicy::AbortRun,
                env: Some(env),
                order_shim: None,
            },
        )
    }

    pub fn run_compiled_serial(&self, compiled: &CompiledDag) -> Result<RunReport, RunError> {
        self.run_compiled_serial_with(compiled, RunOptions::default())
    }

    pub fn run_compiled_serial_with(
        &self,
        compiled: &CompiledDag,
        options: RunOptions,
    ) -> Result<RunReport, RunError> {
        let _run_guard = lock(&self.run_lock);
        self.begin_run(None)?;
        if compiled.is_empty() {
            return Ok(RunReport::empty());
        }
        let profiled = self.mode == DagRunnerMode::Profiled;
        let router = if compiled.has_external() {
            read_external_router(&self.shared)
        } else {
            None
        };
        let compute = read_compute(&self.shared);
        let scratch = lock(&self.scratch).take();
        let job = Arc::new(Job::new(
            Arc::clone(compiled.plan()),
            options,
            profiled,
            router,
            compute,
            Arc::clone(&self.shared.preempt),
            Arc::clone(&self.shared.cancel),
            None,
            Arc::clone(&self.shared.pool_spans),
            &self.empty_events,
            &self.empty_event_emits,
            scratch,
            self.workers,
        ));
        match self.mode {
            DagRunnerMode::Fast => run_job_serial::<false>(&job),
            DagRunnerMode::Profiled => run_job_serial::<true>(&job),
        }
        let (result, reclaimed) = match self.mode {
            DagRunnerMode::Fast => collect_report::<false>(&job, true),
            DagRunnerMode::Profiled => collect_report::<true>(&job, true),
        };
        if let Some(scratch) = reclaimed {
            *lock(&self.scratch) = Some(scratch);
        }
        let report = result?;
        if profiled {
            self.publish_greedy_hints(Arc::clone(compiled.plan()), &report);
        }
        Ok(report)
    }

    pub fn run_compiled_with(
        &self,
        compiled: &CompiledDag,
        options: RunOptions,
    ) -> Result<RunReport, RunError> {
        self.run_compiled_with_timeout(compiled, options, DEFAULT_WAIT_TIMEOUT)
    }

    /// Bounded execution entry returning [`RunError::TimedOut`] if the job does
    /// not finish within `wait_timeout`, or [`RunError::WorkerDied`] if all
    /// workers exit.
    pub fn run_compiled_with_timeout(
        &self,
        compiled: &CompiledDag,
        options: RunOptions,
        wait_timeout: Duration,
    ) -> Result<RunReport, RunError> {
        let _run_guard = lock(&self.run_lock);
        if compiled.is_empty() {
            self.begin_run(None)?;
            return Ok(RunReport::empty());
        }

        let profiled = self.mode == DagRunnerMode::Profiled;
        let priority_hints = if profiled {
            let hints = lock(&self.shared.hint);
            hints
                .as_ref()
                .filter(|hint| Arc::ptr_eq(&hint.plan, compiled.plan()))
                .map(|hint| Arc::clone(&hint.values))
        } else {
            None
        };
        let router = if compiled.has_external() {
            read_external_router(&self.shared)
        } else {
            None
        };
        let compute = read_compute(&self.shared);
        let scratch = lock(&self.scratch).take();
        let job = Arc::new(Job::new(
            Arc::clone(compiled.plan()),
            options,
            profiled,
            router,
            compute,
            Arc::clone(&self.shared.preempt),
            Arc::clone(&self.shared.cancel),
            priority_hints,
            Arc::clone(&self.shared.pool_spans),
            &self.empty_events,
            &self.empty_event_emits,
            scratch,
            self.workers,
        ));
        self.begin_run(Some(&job))?;
        if compiled.diagnostics().max_ready_width <= 1 && !compiled.has_external() {
            self.shared.cv.notify_one();
        } else {
            self.shared.cv.notify_all();
        }

        let mut done = lock(&job.done.0);
        let deadline = Instant::now().checked_add(wait_timeout);
        loop {
            if *done {
                break;
            }
            let live = self.live_workers();
            if live == 0 {
                // Re-check `*done` after observing `live == 0` so a worker that
                // finished the job and immediately exited never triggers `WorkerDied`.
                if *done {
                    break;
                }
                drop(done);
                self.clear_current(&job);
                cancel_in_flight_external(&job);
                return Err(RunError::WorkerDied { live });
            }
            let slice = if let Some(deadline) = deadline {
                let now = Instant::now();
                if now >= deadline {
                    drop(done);
                    self.shared.retiring.store(true, Ordering::Release);
                    self.clear_current(&job);
                    cancel_in_flight_external(&job);
                    return Err(RunError::TimedOut {
                        waited: wait_timeout,
                    });
                }
                (deadline - now).min(POLL_SLICE)
            } else {
                POLL_SLICE
            };
            let (guard, _) = job
                .done
                .1
                .wait_timeout(done, slice)
                .unwrap_or_else(recover_poisoned);
            done = guard;
        }
        drop(done);

        self.clear_current(&job);

        let aborted = lock(&job.state.0).aborted;
        if !aborted {
            if let Err(error) = self.wait_leases(deadline, wait_timeout) {
                self.shared.retiring.store(true, Ordering::Release);
                return Err(error);
            }
        } else {
            self.shared.retiring.store(true, Ordering::Release);
        }

        let (result, reclaimed) = match self.mode {
            DagRunnerMode::Fast => collect_report::<false>(&job, !aborted),
            DagRunnerMode::Profiled => collect_report::<true>(&job, !aborted),
        };
        if let Some(scratch) = reclaimed {
            *lock(&self.scratch) = Some(scratch);
        }
        let report = result?;
        if profiled {
            self.publish_greedy_hints(Arc::clone(compiled.plan()), &report);
        }
        Ok(report)
    }

    #[cold]
    #[inline(never)]
    fn publish_greedy_hints(&self, plan: Arc<CompiledPlan>, report: &RunReport) {
        if report.timings.is_empty() || greedy_disabled() {
            return;
        }
        let n = plan.tasks().len();
        let mut duration = vec![0.005f64; n];
        let mut seen = vec![false; n];
        for &skipped in &report.skipped_nodes {
            if skipped.index() < n {
                duration[skipped.index()] = 0.0;
                seen[skipped.index()] = true;
            }
        }
        for timing in &report.timings {
            let idx = timing.id.index();
            if idx < n {
                let secs = timing.duration.as_secs_f64().max(0.000_001);
                if seen[idx] {
                    duration[idx] += secs;
                } else {
                    duration[idx] = secs;
                    seen[idx] = true;
                }
            }
        }
        let mut weighted = vec![0.0f64; n];
        for &id in plan.topo_order().iter().rev() {
            let mut downstream = 0.0f64;
            for &next in &plan.dependents()[id.index()] {
                downstream = downstream.max(weighted[next.index()]);
            }
            weighted[id.index()] = duration[id.index()] + downstream;
        }
        let max = weighted.iter().copied().fold(0.0f64, f64::max).max(1e-9);
        let values: Vec<u8> = (0..n)
            .map(|id| {
                if plan.priority_explicit()[id] {
                    plan.priorities()[id]
                } else {
                    ((weighted[id] / max) * 254.0).round() as u8
                }
            })
            .collect();
        *lock(&self.shared.hint) = Some(PriorityHint {
            plan,
            values: Arc::new(values),
        });
    }

    fn clear_current(&self, job: &Arc<Job>) {
        let mut state = lock(&self.shared.state);
        if state
            .current
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, job))
        {
            state.current = None;
            self.shared.trace_workers.store(false, Ordering::Release);
            *lock(&self.shared.active_job) = None;
        }
    }

    fn begin_run(&self, new_job: Option<&Arc<Job>>) -> Result<(), RunError> {
        let mut state = lock(&self.shared.state);
        if state.shutdown {
            return Err(RunError::Poisoned);
        }
        let active_workers = lock(&self.shared.leases).active;
        if active_workers > 0 {
            return Err(RunError::Busy { active_workers });
        }
        state.current = None;
        if let Some(job) = new_job {
            state.current = Some(Arc::clone(job));
        }
        let trace_workers = self.mode == DagRunnerMode::Profiled
            && new_job.is_some_and(|job| job.options.collect_worker_trace);
        self.shared
            .trace_workers
            .store(trace_workers, Ordering::Release);
        if trace_workers {
            for spans in self.shared.pool_spans.iter() {
                lock(spans).clear();
            }
        }
        *lock(&self.shared.active_job) = new_job.map(Arc::downgrade);
        self.shared.retiring.store(false, Ordering::Release);
        self.shared.cancel.store(false, Ordering::Release);
        Ok(())
    }

    pub fn active_workers(&self) -> usize {
        lock(&self.shared.leases).active
    }

    /// Seal `state.current` and wait up to `timeout` for all worker leases to drain.
    pub fn drain_workers(&self, timeout: Duration) -> Result<(), RunError> {
        {
            let mut state = lock(&self.shared.state);
            if state.shutdown {
                return Err(RunError::Poisoned);
            }
            state.current = None;
            self.shared.trace_workers.store(false, Ordering::Release);
            *lock(&self.shared.active_job) = None;
        }
        let deadline = Instant::now().checked_add(timeout);
        self.wait_leases(deadline, timeout)
    }

    fn wait_leases(&self, deadline: Option<Instant>, waited: Duration) -> Result<(), RunError> {
        let mut leases = lock(&self.shared.leases);
        loop {
            if leases.active == 0 {
                return Ok(());
            }
            let slice = if let Some(deadline) = deadline {
                let now = Instant::now();
                if now >= deadline {
                    return Err(RunError::TimedOut { waited });
                }
                (deadline - now).min(POLL_SLICE)
            } else {
                POLL_SLICE
            };
            let (guard, _) = self
                .shared
                .leases_cv
                .wait_timeout(leases, slice)
                .unwrap_or_else(recover_poisoned);
            leases = guard;
        }
    }
}

impl Drop for DagRunner {
    fn drop(&mut self) {
        *lock(&self.compute_attachment) = None;
        self.shared.cancel.store(true, Ordering::Release);
        self.shared.cv.notify_all();
        let drained = self.drain_workers(DEFAULT_SHUTDOWN_TIMEOUT).is_ok();
        {
            let mut state = lock(&self.shared.state);
            state.shutdown = true;
            state.current = None;
            self.shared.trace_workers.store(false, Ordering::Release);
            *lock(&self.shared.active_job) = None;
        }
        self.shared.cv.notify_all();
        let handles = std::mem::take(&mut *lock(&self.handles));
        if drained {
            for handle in handles {
                let _ = handle.join();
            }
        } else {
            eprintln!(
                "DagRunner::drop: workers still active after {:?} ({} lease(s)); \
                 detaching workers instead of joining forever",
                DEFAULT_SHUTDOWN_TIMEOUT,
                self.active_workers()
            );
        }
    }
}

struct TaskTimingScope {
    started_at: Duration,
    task_start: Instant,
}

impl TaskTimingScope {
    #[inline]
    fn start_at(job: &Job, now: Instant) -> Self {
        Self {
            started_at: now.saturating_duration_since(job.start),
            task_start: now,
        }
    }

    #[inline]
    fn start<const PROFILED: bool>(job: &Job) -> Option<Self> {
        if PROFILED && job.options.collect_timings {
            Some(Self::start_at(job, Instant::now()))
        } else {
            None
        }
    }

    #[inline]
    fn finish_at(self, now: Instant) -> (Duration, Duration) {
        (
            self.started_at,
            now.saturating_duration_since(self.task_start),
        )
    }

    #[inline]
    fn finish(self) -> (Duration, Duration) {
        self.finish_at(Instant::now())
    }
}

#[inline]
fn push_task_timing<const PROFILED: bool>(
    rt: &mut Runtime,
    worker: usize,
    id: TaskId,
    timing: Option<(Duration, Duration)>,
) {
    if PROFILED && let Some((started_at, duration)) = timing {
        rt.timings.push(TaskTiming {
            id,
            worker,
            started_at,
            duration,
            wait: Duration::ZERO,
        });
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn push_external_span<const PROFILED: bool>(
    job: &Job,
    rt: &mut Runtime,
    task: TaskId,
    class: DeviceClass,
    submit_worker: usize,
    submitted_at: Option<Instant>,
    started_at: Option<Instant>,
    completed_at: Instant,
    woken_at: Option<Instant>,
    succeeded: bool,
) {
    if PROFILED && job.options.collect_timings {
        let sub_instant = submitted_at.unwrap_or(job.start);
        let woken_instant = woken_at.unwrap_or(completed_at);
        let sub = sub_instant.saturating_duration_since(job.start);
        let started = started_at.map(|t| t.saturating_duration_since(job.start));
        let completed = completed_at.saturating_duration_since(job.start);
        let woken = woken_instant.saturating_duration_since(job.start);
        rt.external_spans.push(ExternalSpan {
            task,
            class,
            submitted_at: sub,
            started_at: started,
            completed_at: completed,
            woken_at: woken,
            succeeded,
        });
        rt.timings.push(TaskTiming {
            id: task,
            worker: submit_worker,
            started_at: sub,
            duration: completed_at.saturating_duration_since(sub_instant),
            wait: Duration::ZERO,
        });
    }
}

#[cold]
#[inline(never)]
fn drain_cancels(rt: &mut Runtime) -> Vec<(DeviceClass, u64)> {
    if rt.awaiting_external == 0 {
        return Vec::new();
    }
    let mut to_cancel = Vec::with_capacity(rt.awaiting_external);
    for (slot_idx, slot) in rt.in_flight_external.iter_mut().enumerate() {
        if let Some(entry) = slot.take() {
            match entry.submit_state {
                ExternalSubmitState::Submitted => to_cancel.push((entry.class, entry.request_id)),
                ExternalSubmitState::Submitting => {
                    rt.cancelled_while_submitting.push(entry.request_id);
                }
            }
            rt.free_external.push(slot_idx as u32);
        }
    }
    rt.in_flight_by_id.clear();
    rt.external_deadlines.clear();
    rt.awaiting_external = 0;
    to_cancel
}

#[cold]
#[inline(never)]
fn send_cancels(router: Option<&Arc<ExternalRouter>>, to_cancel: Vec<(DeviceClass, u64)>) {
    if to_cancel.is_empty() {
        return;
    }
    let Some(router) = router else {
        return;
    };
    for (class, req_id) in to_cancel {
        router.cancel_class(class, req_id);
    }
}

#[cold]
#[inline(never)]
fn cancel_in_flight_external(job: &Job) {
    if !job.plan.has_external() {
        return;
    }
    let to_cancel = {
        let mut rt = lock(&job.state.0);
        abort_locked(&mut rt);
        drain_cancels(&mut rt)
    };
    send_cancels(job.external_router.as_ref(), to_cancel);
}

fn run_job_serial<const PROFILED: bool>(job: &Job) {
    let mut rt = lock(&job.state.0);
    rt.max_concurrency = 1;
    let mut release_defaults = Vec::new();
    let mut release_named = Vec::new();
    let mut garbage: Vec<TaskOutput> = Vec::new();
    let has_skip = job.plan.has_skip_policies();
    for &id in job.plan.topo_order() {
        if rt.aborted {
            break;
        }
        if rt.state[id.index()] != TaskState::Pending {
            continue;
        }
        if job.plan.deps()[id.index()]
            .iter()
            .any(|dep| rt.state[dep.index()] != TaskState::Done)
        {
            rt.state[id.index()] = TaskState::Skipped;
            rt.skipped.push(SkippedTask {
                id,
                reason: SkipReason::Pruned { task: id },
            });
            continue;
        }

        if has_skip && try_skip_serial(job, &mut rt, id, &mut release_defaults, &mut release_named)
        {
            drop_released_outputs(
                &job.outputs,
                &release_defaults,
                &release_named,
                &mut garbage,
            );
            continue;
        }

        let ctx = job.context.for_task(id);
        let task = &job.plan.tasks()[id.index()];
        if task.is_external() {
            let Some(prepare) = task.external_prepare().cloned() else {
                collect_consumed_releases(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                let name = task.name().to_string();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    &name,
                    TaskError::new("external task missing prepare closure"),
                    job.options.failure_policy,
                );
                drop_released_outputs(
                    &job.outputs,
                    &release_defaults,
                    &release_named,
                    &mut garbage,
                );
                continue;
            };
            let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare(&ctx)));
            let req = match prepared {
                Ok(Ok(req)) => req,
                Ok(Err(err)) => {
                    collect_consumed_releases(
                        &job.plan,
                        &mut rt,
                        id,
                        &mut release_defaults,
                        &mut release_named,
                    );
                    let name = task.name().to_string();
                    handle_failure(
                        &job.plan,
                        &mut rt,
                        id,
                        &name,
                        err,
                        job.options.failure_policy,
                    );
                    drop_released_outputs(
                        &job.outputs,
                        &release_defaults,
                        &release_named,
                        &mut garbage,
                    );
                    continue;
                }
                Err(_) => {
                    collect_consumed_releases(
                        &job.plan,
                        &mut rt,
                        id,
                        &mut release_defaults,
                        &mut release_named,
                    );
                    let name = task.name().to_string();
                    handle_failure(
                        &job.plan,
                        &mut rt,
                        id,
                        &name,
                        TaskError::new("external prepare panicked"),
                        job.options.failure_policy,
                    );
                    drop_released_outputs(
                        &job.outputs,
                        &release_defaults,
                        &release_named,
                        &mut garbage,
                    );
                    continue;
                }
            };
            let need_submitted =
                (PROFILED && job.options.collect_timings) || req.deadline.is_some();
            let submitted_at = need_submitted.then(Instant::now);
            let req_class = req.class;
            let deadline = req.deadline.and_then(|d| {
                submitted_at
                    .expect("clock read when deadline set")
                    .checked_add(d)
            });
            let generation = rt.next_ext_gen;
            rt.next_ext_gen = rt.next_ext_gen.wrapping_add(1).max(1);
            let request_id = next_external_request_id();
            let submission = ExternalSubmission {
                request_id,
                generation,
                task: id,
                class: req_class,
                payload: req.payload,
                deadline,
            };
            let Some(router) = job.external_router.clone() else {
                let err = TaskError::new(format!(
                    "no external backend registered for {:?}",
                    req_class
                ))
                .with_code("no_external_backend");
                let now = if PROFILED && job.options.collect_timings {
                    Instant::now()
                } else {
                    job.start
                };
                push_external_span::<PROFILED>(
                    job,
                    &mut rt,
                    id,
                    req_class,
                    0,
                    submitted_at,
                    None,
                    now,
                    PROFILED.then_some(now),
                    false,
                );
                collect_consumed_releases(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                let name = task.name().to_string();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    &name,
                    err,
                    job.options.failure_policy,
                );
                drop_released_outputs(
                    &job.outputs,
                    &release_defaults,
                    &release_named,
                    &mut garbage,
                );
                continue;
            };
            let slot: Arc<(Mutex<Option<ExternalResult>>, Condvar)> =
                Arc::new((Mutex::new(None), Condvar::new()));
            let sink_slot = Arc::clone(&slot);
            let sink = CompletionSink::new(move |res| {
                if res.request_id != request_id || res.generation != generation {
                    return;
                }
                let notified = {
                    let mut guard = lock(&sink_slot.0);
                    if guard.is_none() {
                        *guard = Some(res);
                        true
                    } else {
                        false
                    }
                };
                if notified {
                    sink_slot.1.notify_one();
                }
            });
            drop(rt);
            let result = match router.submit(submission, sink) {
                Ok(()) => {
                    let mut guard = lock(&slot.0);
                    loop {
                        if let Some(res) = guard.take() {
                            break res;
                        }
                        if let Some(dl) = deadline {
                            let now = Instant::now();
                            if now >= dl {
                                drop(guard);
                                router.cancel_class(req_class, request_id);
                                break ExternalResult {
                                    request_id,
                                    generation,
                                    outcome: Err(TaskError::new("external task timed out")
                                        .with_code("external_timeout")),
                                    started_at: None,
                                    completed_at: now,
                                };
                            }
                            let (next, _) = slot
                                .1
                                .wait_timeout(guard, dl - now)
                                .unwrap_or_else(recover_poisoned);
                            guard = next;
                        } else {
                            guard = slot.1.wait(guard).unwrap_or_else(recover_poisoned);
                        }
                    }
                }
                Err(err) => ExternalResult {
                    request_id,
                    generation,
                    outcome: Err(err),
                    started_at: None,
                    completed_at: if PROFILED && job.options.collect_timings {
                        Instant::now()
                    } else {
                        job.start
                    },
                },
            };
            let woken_at = (PROFILED && job.options.collect_timings).then(Instant::now);
            let write_res = match result.outcome {
                Ok(outputs) => Some(validate_and_write_outputs(
                    &job.plan,
                    &job.outputs,
                    id,
                    outputs,
                )),
                Err(err) => {
                    rt = lock(&job.state.0);
                    push_external_span::<PROFILED>(
                        job,
                        &mut rt,
                        id,
                        req_class,
                        0,
                        submitted_at,
                        result.started_at,
                        result.completed_at,
                        woken_at,
                        false,
                    );
                    collect_consumed_releases(
                        &job.plan,
                        &mut rt,
                        id,
                        &mut release_defaults,
                        &mut release_named,
                    );
                    let name = task.name().to_string();
                    handle_failure(
                        &job.plan,
                        &mut rt,
                        id,
                        &name,
                        err,
                        job.options.failure_policy,
                    );
                    drop_released_outputs(
                        &job.outputs,
                        &release_defaults,
                        &release_named,
                        &mut garbage,
                    );
                    continue;
                }
            };
            rt = lock(&job.state.0);
            push_external_span::<PROFILED>(
                job,
                &mut rt,
                id,
                req_class,
                0,
                submitted_at,
                result.started_at,
                result.completed_at,
                woken_at,
                true,
            );
            collect_consumed_releases(
                &job.plan,
                &mut rt,
                id,
                &mut release_defaults,
                &mut release_named,
            );
            match write_res.expect("handled Err above") {
                Ok(released) => {
                    rt.released_outputs += released;
                    rt.state[id.index()] = TaskState::Done;
                    rt.completed.push(id);
                }
                Err(err) => {
                    let name = task.name().to_string();
                    handle_failure(
                        &job.plan,
                        &mut rt,
                        id,
                        &name,
                        err,
                        job.options.failure_policy,
                    );
                }
            }
            drop_released_outputs(
                &job.outputs,
                &release_defaults,
                &release_named,
                &mut garbage,
            );
            continue;
        }

        let timing = TaskTimingScope::start::<PROFILED>(job);
        let continuation = rt.continuations[id.index()].take();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            task.run_outcome_with_continuation(&ctx, continuation)
        }));
        let timing = timing.map(TaskTimingScope::finish);
        push_task_timing::<PROFILED>(&mut rt, 0, id, timing);

        match outcome {
            Ok(TaskResult::Done(outputs)) => {
                collect_consumed_releases(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                match validate_and_write_outputs(&job.plan, &job.outputs, id, outputs) {
                    Ok(released) => {
                        rt.released_outputs += released;
                        rt.state[id.index()] = TaskState::Done;
                        rt.completed.push(id);
                    }
                    Err(err) => {
                        let name = task.name().to_string();
                        handle_failure(
                            &job.plan,
                            &mut rt,
                            id,
                            &name,
                            err,
                            job.options.failure_policy,
                        );
                    }
                }
                drop_released_outputs(
                    &job.outputs,
                    &release_defaults,
                    &release_named,
                    &mut garbage,
                );
            }
            Ok(TaskResult::Prune(reason)) => {
                collect_consumed_releases(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                rt.state[id.index()] = TaskState::Pruned;
                rt.pruned.push(PrunedTask {
                    id,
                    reason: PruneReason(reason.0),
                });
                propagate_skip(&job.plan, &mut rt, id, SkipReason::Pruned { task: id });
                drop_released_outputs(
                    &job.outputs,
                    &release_defaults,
                    &release_named,
                    &mut garbage,
                );
            }
            Ok(TaskResult::Failed(err)) => {
                collect_consumed_releases(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                let name = task.name().to_string();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    &name,
                    err,
                    job.options.failure_policy,
                );
                drop_released_outputs(
                    &job.outputs,
                    &release_defaults,
                    &release_named,
                    &mut garbage,
                );
            }
            Ok(TaskResult::Yield(_)) => {
                collect_consumed_releases(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                let name = task.name().to_string();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    &name,
                    TaskError::new("serial runner cannot resume a yielded task"),
                    job.options.failure_policy,
                );
                drop_released_outputs(
                    &job.outputs,
                    &release_defaults,
                    &release_named,
                    &mut garbage,
                );
            }
            Err(_) => {
                collect_consumed_releases(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                let name = task.name().to_string();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    &name,
                    TaskError::new("task panicked"),
                    job.options.failure_policy,
                );
                drop_released_outputs(
                    &job.outputs,
                    &release_defaults,
                    &release_named,
                    &mut garbage,
                );
            }
        }
    }
}

fn annotate_timings(plan: &CompiledPlan, timings: &mut [TaskTiming]) {
    if timings.is_empty() {
        return;
    }
    let n = plan.tasks().len();
    let mut start: Vec<Option<Duration>> = vec![None; n];
    let mut ends = vec![Duration::ZERO; n];
    for timing in timings.iter() {
        let idx = timing.id.index();
        if let Some(slot) = start.get_mut(idx) {
            *slot = Some(slot.map_or(timing.started_at, |prev| prev.min(timing.started_at)));
        }
        if let Some(slot) = ends.get_mut(idx) {
            *slot = (*slot).max(timing.started_at.saturating_add(timing.duration));
        }
    }
    for timing in timings.iter_mut() {
        let dep_end = plan
            .deps()
            .get(timing.id.index())
            .into_iter()
            .flatten()
            .filter_map(|&dep| {
                start
                    .get(dep.index())
                    .and_then(|value| *value)
                    .map(|_| ends[dep.index()])
            })
            .max()
            .unwrap_or(Duration::ZERO);
        timing.wait = timing.started_at.saturating_sub(dep_end);
    }
}

fn compute_critical_path(plan: &CompiledPlan, timings: &[TaskTiming]) -> Vec<TaskId> {
    if timings.is_empty() || plan.tasks().is_empty() {
        return Vec::new();
    }
    let n = plan.tasks().len();
    let mut durations = vec![Duration::ZERO; n];
    for timing in timings {
        if let Some(slot) = durations.get_mut(timing.id.index()) {
            *slot = slot.saturating_add(timing.duration);
        }
    }
    let mut finish = vec![Duration::ZERO; n];
    let mut previous = vec![None; n];
    for &id in plan.topo_order() {
        let mut dep_end = Duration::ZERO;
        let mut chosen = None;
        for &dep in &plan.deps()[id.index()] {
            let candidate = finish[dep.index()];
            if chosen.is_none() || candidate > dep_end {
                dep_end = candidate;
                chosen = Some(dep);
            }
        }
        finish[id.index()] = dep_end + durations[id.index()];
        previous[id.index()] = chosen;
    }

    let mut end = None;
    let mut end_time = Duration::ZERO;
    for &id in plan.topo_order() {
        if end.is_none() || finish[id.index()] > end_time {
            end = Some(id);
            end_time = finish[id.index()];
        }
    }
    let mut path = Vec::new();
    let mut current = end;
    while let Some(id) = current {
        path.push(id);
        current = previous[id.index()];
    }
    path.reverse();
    path
}

fn collect_report<const PROFILED: bool>(
    job: &Job,
    reclaim_scratch: bool,
) -> (Result<RunReport, RunError>, Option<RuntimeScratch>) {
    let mut runtime = lock(&job.state.0);
    let elapsed = job.start.elapsed();
    if runtime.aborted {
        let failure = runtime.failures.first().cloned().unwrap_or(Failure {
            id: TaskId::MAX,
            name: "<aborted>".to_string(),
            message: "run was aborted".to_string(),
            code: None,
        });
        let skipped: Vec<TaskId> = (0..job.plan.tasks().len())
            .filter(|&idx| runtime.state[idx] != TaskState::Done)
            .map(TaskId::new)
            .filter(|&id| id != failure.id)
            .collect();
        return (Err(RunError::TaskFailed { failure, skipped }), None);
    }

    let (timings, critical_path, external_spans) = if PROFILED {
        let mut timings = std::mem::take(&mut runtime.timings);
        timings.sort_unstable_by_key(|t| (t.id, t.started_at, t.worker));
        annotate_timings(&job.plan, &mut timings);
        let critical_path = compute_critical_path(&job.plan, &timings);
        let mut external_spans = std::mem::take(&mut runtime.external_spans);
        external_spans.sort_unstable_by_key(|s| (s.task, s.submitted_at));
        (timings, critical_path, external_spans)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    let max_concurrency = runtime.max_concurrency;
    let released_outputs = runtime.released_outputs;
    let mut completed_tasks = std::mem::take(&mut runtime.completed);
    completed_tasks.sort_unstable();
    let mut skipped_tasks = std::mem::take(&mut runtime.skipped);
    skipped_tasks.sort_unstable_by_key(|task| task.id);
    let mut skipped_nodes = std::mem::take(&mut runtime.skipped_nodes);
    skipped_nodes.sort_unstable();
    let mut pruned_tasks = std::mem::take(&mut runtime.pruned);
    pruned_tasks.sort_unstable_by_key(|task| task.id);
    let mut failures = std::mem::take(&mut runtime.failures);
    failures.sort_unstable_by_key(|failure| failure.id);
    let scratch = reclaim_scratch.then(|| runtime.take_scratch());
    drop(runtime);

    let worker_spans = if PROFILED && job.options.collect_worker_trace {
        let mut spans_out = Vec::new();
        for spans in &job.worker_spans {
            let mut local = std::mem::take(&mut *lock(spans));
            spans_out.append(&mut local);
        }
        for (worker, pool_buf) in job.pool_spans.iter().enumerate() {
            let pool_spans = std::mem::take(&mut *lock(pool_buf));
            for (started, ended, phase) in pool_spans {
                if ended <= job.start {
                    continue;
                }
                let start = started.saturating_duration_since(job.start);
                let end = ended.saturating_duration_since(job.start);
                if end > start {
                    spans_out.push(WorkerSpan {
                        worker,
                        phase,
                        start,
                        end,
                    });
                }
            }
        }
        spans_out.sort_unstable_by_key(|s| (s.worker, s.start, s.end));
        spans_out
    } else {
        Vec::new()
    };

    let outputs = std::mem::take(&mut *job.outputs.write().unwrap_or_else(recover_poisoned));
    (
        Ok(RunReport {
            outputs,
            layout: Arc::clone(job.plan.layout()),
            timings,
            worker_spans,
            external_spans,
            max_concurrency,
            released_outputs,
            completed_tasks,
            skipped_tasks,
            skipped_nodes,
            pruned_tasks,
            failures,
            elapsed,
            critical_path,
        }),
        scratch,
    )
}

#[inline]
fn pool_trace_now<const PROFILED: bool>(shared: &PoolShared) -> Option<Instant> {
    if PROFILED && shared.trace_workers.load(Ordering::Acquire) {
        Some(Instant::now())
    } else {
        None
    }
}

fn push_pool_span<const PROFILED: bool>(
    shared: &PoolShared,
    worker: usize,
    started: Option<Instant>,
    ended: Instant,
    phase: WorkerPhase,
) {
    if PROFILED
        && let Some(started) = started
        && shared.trace_workers.load(Ordering::Acquire)
        && let Some(buf) = shared.pool_spans.get(worker)
    {
        lock(buf).push((started, ended, phase));
    }
}

fn pool_worker<const PROFILED: bool>(worker: usize, shared: &Arc<PoolShared>) {
    let _live = LiveWorker(shared);
    loop {
        if shared.cancel.load(Ordering::Acquire) {
            return;
        }
        let compute = if shared.has_compute.load(Ordering::Acquire) {
            let compute_started = pool_trace_now::<PROFILED>(shared);
            let compute = read_compute(shared);
            if let Some(compute) = compute.as_ref() {
                let status = compute.try_help_one_status(worker);
                let helped = status == HelpOutcome::Helped;
                if PROFILED && let Some(started) = compute_started {
                    let ended = Instant::now();
                    push_pool_span::<PROFILED>(
                        shared,
                        worker,
                        Some(started),
                        ended,
                        if helped {
                            WorkerPhase::Compute
                        } else {
                            WorkerPhase::ComputeProbe
                        },
                    );
                }
                if helped {
                    continue;
                }
                if status == HelpOutcome::Busy {
                    if lock(&shared.state).shutdown || shared.cancel.load(Ordering::Acquire) {
                        return;
                    }
                    std::hint::spin_loop();
                    continue;
                }
            }
            compute
        } else {
            None
        };

        let leased = {
            let state = lock(&shared.state);
            if state.shutdown || shared.cancel.load(Ordering::Acquire) {
                return;
            }
            #[cfg(any(test, feature = "test-hooks"))]
            if shared.fault.swap(false, Ordering::AcqRel) {
                drop(state);
                panic!("dag worker {worker} fault injection");
            }
            match state.current.as_ref() {
                Some(job) => {
                    let lease_started = if PROFILED && job.options.collect_worker_trace {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let lease = JobLease::acquire(shared);
                    let job = Arc::clone(job);
                    if PROFILED && let Some(started) = lease_started {
                        record_single_worker_span::<PROFILED>(
                            &job,
                            worker,
                            WorkerPhase::Lease,
                            started,
                            Instant::now(),
                        );
                    }
                    LeasedJob { job, _lease: lease }
                }
                None => {
                    if compute
                        .as_ref()
                        .is_some_and(|compute| compute.has_available_work())
                    {
                        drop(state);
                        std::hint::spin_loop();
                        continue;
                    }
                    let wait_started = pool_trace_now::<PROFILED>(shared);
                    shared.pool_waiters.0.fetch_add(1, Ordering::AcqRel);
                    let guard = shared.cv.wait(state).unwrap_or_else(recover_poisoned);
                    shared.pool_waiters.0.fetch_sub(1, Ordering::AcqRel);
                    let wait_ended = if PROFILED && wait_started.is_some() {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    drop(guard);
                    if PROFILED && let Some(ended) = wait_ended {
                        push_pool_span::<PROFILED>(
                            shared,
                            worker,
                            wait_started,
                            ended,
                            WorkerPhase::Parked,
                        );
                    }
                    continue;
                }
            }
        };

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            work_job::<PROFILED>(worker, &leased.job, shared);
        }))
        .is_err();
        let handoff_started = if PROFILED && leased.job.options.collect_worker_trace {
            Some(Instant::now())
        } else {
            None
        };
        if panicked {
            force_finish(&leased.job);
        }
        leased.job.finish();

        #[cfg(any(test, feature = "test-hooks"))]
        if shared.lease_hook_set.load(Ordering::Acquire) {
            let hook = lock(&shared.lease_hook).clone();
            if let Some(hook) = hook {
                hook();
            }
        }

        let cleared_current = {
            let mut state = lock(&shared.state);
            if state
                .current
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &leased.job))
            {
                state.current = None;
                shared.trace_workers.store(false, Ordering::Release);
                *lock(&shared.active_job) = None;
                true
            } else {
                false
            }
        };
        if PROFILED
            && !cleared_current
            && let Some(started) = handoff_started
        {
            record_single_worker_span::<PROFILED>(
                &leased.job,
                worker,
                WorkerPhase::JobHandoff,
                started,
                Instant::now(),
            );
        }
        drop(leased);
    }
}

struct LeasedJob<'a> {
    job: Arc<Job>,
    /// Declared after `job` so `Arc<Job>` (and `RunOptions.env`) drops before
    /// the lease count reaches zero.
    _lease: JobLease<'a>,
}

struct JobLease<'a> {
    shared: &'a PoolShared,
}

impl<'a> JobLease<'a> {
    fn acquire(shared: &'a PoolShared) -> Self {
        let mut leases = lock(&shared.leases);
        leases.active += 1;
        JobLease { shared }
    }
}

impl Drop for JobLease<'_> {
    fn drop(&mut self) {
        let is_zero = {
            let mut leases = lock(&self.shared.leases);
            leases.active = leases.active.saturating_sub(1);
            leases.active == 0
        };
        if is_zero {
            self.shared.leases_cv.notify_all();
        }
    }
}

struct LiveWorker<'a>(&'a PoolShared);

impl Drop for LiveWorker<'_> {
    fn drop(&mut self) {
        self.0.live.0.fetch_sub(1, Ordering::Release);
    }
}

struct RunningTask<'a> {
    state: &'a (Mutex<Runtime>, Condvar),
    counted: bool,
}

impl<'a> RunningTask<'a> {
    #[inline]
    fn new(state: &'a (Mutex<Runtime>, Condvar)) -> Self {
        RunningTask {
            state,
            counted: false,
        }
    }

    #[inline]
    fn claim(&mut self, rt: &mut Runtime) {
        if !self.counted {
            self.counted = true;
            rt.running += 1;
        }
    }

    #[inline]
    fn release(&mut self, rt: &mut Runtime) {
        if self.counted {
            self.counted = false;
            rt.running = rt.running.saturating_sub(1);
        }
    }
}

impl Drop for RunningTask<'_> {
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        if !self.counted {
            return;
        }
        let notify = {
            let mut rt = lock(&self.state.0);
            abort_locked(&mut rt);
            rt.running = rt.running.saturating_sub(1);
            rt.waiting_job_workers > 0
        };
        if notify {
            self.state.1.notify_all();
        }
    }
}

#[cold]
fn force_finish(job: &Job) {
    let (to_cancel, notify) = {
        let mut rt = lock(&job.state.0);
        abort_locked(&mut rt);
        let to_cancel = drain_cancels(&mut rt);
        (to_cancel, rt.waiting_job_workers > 0)
    };
    if notify {
        job.state.1.notify_all();
    }
    send_cancels(job.external_router.as_ref(), to_cancel);
}

#[cold]
fn abort_locked(rt: &mut Runtime) {
    rt.aborted = true;
    for (word, bits_ref) in rt.ready_bits.iter_mut().enumerate() {
        let mut bits = *bits_ref;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            rt.ready[word * 64 + bit].clear();
            bits &= bits - 1;
        }
        *bits_ref = 0;
    }
    for list in &mut rt.blocked {
        list.clear();
    }
}

#[inline]
fn trace_now<const PROFILED: bool>(job: &Job) -> Option<Instant> {
    if PROFILED && job.options.collect_worker_trace {
        Some(Instant::now())
    } else {
        None
    }
}

#[inline]
fn record_single_worker_span<const PROFILED: bool>(
    job: &Job,
    worker: usize,
    phase: WorkerPhase,
    started: Instant,
    ended: Instant,
) {
    if !PROFILED || !job.options.collect_worker_trace {
        return;
    }
    let start = started.saturating_duration_since(job.start);
    let end = ended.saturating_duration_since(job.start);
    if end <= start {
        return;
    }
    if let Some(spans) = job.worker_spans.get(worker) {
        lock(spans).push(WorkerSpan {
            worker,
            phase,
            start,
            end,
        });
    }
}

struct SpanFlusher<'a> {
    job: &'a Job,
    worker: usize,
    spans: Vec<WorkerSpan>,
}

impl<'a> SpanFlusher<'a> {
    #[inline]
    fn new(job: &'a Job, worker: usize) -> Self {
        Self {
            job,
            worker,
            spans: Vec::new(),
        }
    }

    #[inline]
    fn push<const PROFILED: bool>(
        &mut self,
        phase: WorkerPhase,
        started: Option<Instant>,
        ended: Option<Instant>,
    ) {
        if !PROFILED || !self.job.options.collect_worker_trace {
            return;
        }
        if let (Some(started), Some(ended)) = (started, ended) {
            let start = started.saturating_duration_since(self.job.start);
            let end = ended.saturating_duration_since(self.job.start);
            if end > start {
                self.spans.push(WorkerSpan {
                    worker: self.worker,
                    phase,
                    start,
                    end,
                });
            }
        }
    }

    #[inline]
    fn record<const PROFILED: bool>(
        &mut self,
        phase: WorkerPhase,
        started: Option<Instant>,
    ) -> Option<Instant> {
        if !PROFILED || !self.job.options.collect_worker_trace {
            return None;
        }
        let now = Instant::now();
        self.push::<PROFILED>(phase, started, Some(now));
        Some(now)
    }
}

impl Drop for SpanFlusher<'_> {
    fn drop(&mut self) {
        if self.spans.is_empty() {
            return;
        }
        if let Some(dst) = self.job.worker_spans.get(self.worker) {
            let mut guard = lock(dst);
            if guard.is_empty() {
                std::mem::swap(&mut *guard, &mut self.spans);
            } else {
                guard.append(&mut self.spans);
            }
        }
    }
}

#[inline]
fn compute_job_wakes(
    rt: &mut Runtime,
    ready_pushes: usize,
    self_claims: usize,
    finishing: bool,
) -> usize {
    let pending = std::mem::take(&mut rt.pending_wakes);
    if rt.aborted || finishing {
        if rt.waiting_job_workers > 0 {
            usize::MAX
        } else {
            0
        }
    } else {
        (ready_pushes + pending)
            .saturating_sub(self_claims)
            .min(rt.waiting_job_workers)
    }
}

#[inline]
fn fire_job_wakes(cv: &Condvar, wakes: usize) {
    if wakes == usize::MAX {
        cv.notify_all();
    } else {
        for _ in 0..wakes {
            cv.notify_one();
        }
    }
}

struct FinalizeActions {
    to_cancel: Vec<(DeviceClass, u64)>,
    wakes: usize,
}

#[inline]
fn finalize_locked(
    has_external: bool,
    rt: &mut Runtime,
    ready_pushes: usize,
    self_claims: usize,
) -> FinalizeActions {
    let to_cancel = if has_external && rt.aborted {
        drain_cancels(rt)
    } else {
        Vec::new()
    };
    let finishing = (rt.aborted && rt.running == 0)
        || (!rt.aborted && rt.running == 0 && (!has_external || rt.awaiting_external == 0));
    let wakes = compute_job_wakes(rt, ready_pushes, self_claims, finishing);
    FinalizeActions { to_cancel, wakes }
}

#[inline]
fn execute_finalize_actions(
    job: &Job,
    actions: FinalizeActions,
    release_defaults: &[TaskId],
    release_named: &[usize],
    garbage: &mut Vec<TaskOutput>,
) {
    fire_job_wakes(&job.state.1, actions.wakes);
    send_cancels(job.external_router.as_ref(), actions.to_cancel);
    drop_released_outputs(&job.outputs, release_defaults, release_named, garbage);
}

#[inline]
fn self_claims_for(compute: Option<&ComputeExecutor>) -> usize {
    if compute.is_some_and(ComputeExecutor::has_active_dispatch) {
        0
    } else {
        1
    }
}

/// Unwind-safe guard for the virtual `rt.running` slot held while an external
/// callback thread validates and writes outputs without holding `job.state.0`.
struct VirtualRunningGuard<'a> {
    job: &'a Job,
    active: bool,
}

impl<'a> VirtualRunningGuard<'a> {
    #[inline]
    fn new(job: &'a Job, rt: &mut Runtime) -> Self {
        rt.running += 1;
        Self { job, active: true }
    }

    #[inline]
    fn defuse(&mut self) {
        self.active = false;
    }
}

impl Drop for VirtualRunningGuard<'_> {
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let actions = {
            let mut rt = lock(&self.job.state.0);
            abort_locked(&mut rt);
            rt.running = rt.running.saturating_sub(1);
            finalize_locked(self.job.plan.has_external(), &mut rt, 0, 0)
        };
        fire_job_wakes(&self.job.state.1, actions.wakes);
        send_cancels(self.job.external_router.as_ref(), actions.to_cancel);
    }
}

fn complete_external_request<const PROFILED: bool>(
    job: &Arc<Job>,
    _shared: &Option<Arc<PoolShared>>,
    result: ExternalResult,
) {
    let woken_at = (PROFILED && job.options.collect_timings).then(Instant::now);
    let ExternalResult {
        request_id,
        generation,
        outcome,
        started_at,
        completed_at,
    } = result;

    let mut release_defaults = Vec::new();
    let mut release_named = Vec::new();
    let mut garbage = Vec::new();

    let (entry, write_res) = match outcome {
        Ok(outputs) => {
            let (entry, mut vguard) = {
                let mut rt = lock(&job.state.0);
                let Some(entry) = take_external(&mut rt, request_id, generation) else {
                    drop(rt);
                    drop(outputs);
                    return;
                };
                // Hold a virtual running slot while validating and writing outputs unlocked.
                let vguard = VirtualRunningGuard::new(job, &mut rt);
                (entry, vguard)
            };
            let res = validate_and_write_outputs(&job.plan, &job.outputs, entry.task, outputs);
            vguard.defuse();
            (entry, Some(res))
        }
        Err(err) => {
            let actions = {
                let mut rt = lock(&job.state.0);
                let Some(entry) = take_external(&mut rt, request_id, generation) else {
                    return;
                };
                let id = entry.task;
                push_external_span::<PROFILED>(
                    job,
                    &mut rt,
                    id,
                    entry.class,
                    entry.submit_worker,
                    entry.submitted_at,
                    started_at,
                    completed_at,
                    woken_at,
                    false,
                );
                let unblocked = release_resources(&job.plan, &mut rt, id);
                collect_consumed_releases(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                let name = job.plan.tasks()[id.index()].name();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    name,
                    err,
                    job.options.failure_policy,
                );
                finalize_locked(true, &mut rt, unblocked, 0)
            };
            execute_finalize_actions(
                job,
                actions,
                &release_defaults,
                &release_named,
                &mut garbage,
            );
            return;
        }
    };

    let actions = {
        let mut rt = lock(&job.state.0);
        rt.running = rt.running.saturating_sub(1);
        let id = entry.task;
        push_external_span::<PROFILED>(
            job,
            &mut rt,
            id,
            entry.class,
            entry.submit_worker,
            entry.submitted_at,
            started_at,
            completed_at,
            woken_at,
            true,
        );
        let unblocked = release_resources(&job.plan, &mut rt, id);
        collect_consumed_releases(
            &job.plan,
            &mut rt,
            id,
            &mut release_defaults,
            &mut release_named,
        );
        let mut ready_pushes = unblocked;
        match write_res.expect("Ok branch always sets write_res") {
            Ok(released) => {
                rt.released_outputs += released;
                rt.state[id.index()] = TaskState::Done;
                rt.completed.push(id);
                ready_pushes += push_successors(&job.plan, &mut rt, id);
            }
            Err(err) => {
                let name = job.plan.tasks()[id.index()].name();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    name,
                    err,
                    job.options.failure_policy,
                );
            }
        }
        finalize_locked(true, &mut rt, ready_pushes, 0)
    };

    execute_finalize_actions(
        job,
        actions,
        &release_defaults,
        &release_named,
        &mut garbage,
    );
}

#[cold]
#[inline(never)]
fn expire_external_deadlines<const PROFILED: bool>(
    job: &Arc<Job>,
    rt: &mut Runtime,
    now: Instant,
    release_defaults: &mut Vec<TaskId>,
    release_named: &mut Vec<usize>,
) -> (Vec<(DeviceClass, u64)>, usize) {
    let mut to_cancel = Vec::new();
    let mut unblocked = 0usize;
    while let Some(&Reverse((dl, req_id))) = rt.external_deadlines.peek() {
        if now < dl {
            break;
        }
        rt.external_deadlines.pop();
        if !is_live_deadline(rt, req_id, dl) {
            continue;
        }
        let Some(&slot) = rt.in_flight_by_id.get(&req_id) else {
            continue;
        };
        let generation = match rt
            .in_flight_external
            .get(slot as usize)
            .and_then(Option::as_ref)
        {
            Some(entry) => entry.generation,
            None => continue,
        };
        let Some(entry) = take_external(rt, req_id, generation) else {
            continue;
        };
        match entry.submit_state {
            ExternalSubmitState::Submitted => to_cancel.push((entry.class, req_id)),
            ExternalSubmitState::Submitting => {
                rt.cancelled_while_submitting.push(req_id);
            }
        }

        let id = entry.task;
        push_external_span::<PROFILED>(
            job,
            rt,
            id,
            entry.class,
            entry.submit_worker,
            entry.submitted_at,
            None,
            now,
            PROFILED.then_some(now),
            false,
        );

        unblocked += release_resources(&job.plan, rt, id);
        collect_consumed_releases(&job.plan, rt, id, release_defaults, release_named);
        let name = job.plan.tasks()[id.index()].name();
        handle_failure(
            &job.plan,
            rt,
            id,
            name,
            TaskError::new("external task timed out").with_code("external_timeout"),
            job.options.failure_policy,
        );
    }

    if rt.aborted {
        to_cancel.extend(drain_cancels(rt));
    }
    (to_cancel, unblocked)
}

#[allow(clippy::too_many_arguments)]
fn submit_external_task<const PROFILED: bool>(
    worker: usize,
    job: &Arc<Job>,
    shared: &Arc<PoolShared>,
    id: TaskId,
    mut claimed: RunningTask<'_>,
    release_defaults: &mut Vec<TaskId>,
    release_named: &mut Vec<usize>,
    garbage: &mut Vec<TaskOutput>,
) {
    let task = &job.plan.tasks()[id.index()];
    let ctx = job.context.for_task(id);
    let prepare = task.external_prepare().cloned();

    let prepared = match prepare {
        Some(prepare) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare(&ctx))),
        None => Ok(Err(TaskError::new("external task missing prepare closure"))),
    };

    let req = match prepared {
        Ok(Ok(req)) => req,
        Ok(Err(err)) => {
            let actions = {
                let mut rt = lock(&job.state.0);
                let unblocked = release_resources(&job.plan, &mut rt, id);
                collect_consumed_releases(&job.plan, &mut rt, id, release_defaults, release_named);
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    task.name(),
                    err,
                    job.options.failure_policy,
                );
                claimed.release(&mut rt);
                finalize_locked(
                    true,
                    &mut rt,
                    unblocked,
                    self_claims_for(job.compute.as_deref()),
                )
            };
            execute_finalize_actions(job, actions, release_defaults, release_named, garbage);
            return;
        }
        Err(_) => {
            let actions = {
                let mut rt = lock(&job.state.0);
                let unblocked = release_resources(&job.plan, &mut rt, id);
                collect_consumed_releases(&job.plan, &mut rt, id, release_defaults, release_named);
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    task.name(),
                    TaskError::new("external prepare panicked"),
                    job.options.failure_policy,
                );
                claimed.release(&mut rt);
                finalize_locked(
                    true,
                    &mut rt,
                    unblocked,
                    self_claims_for(job.compute.as_deref()),
                )
            };
            execute_finalize_actions(job, actions, release_defaults, release_named, garbage);
            return;
        }
    };

    let need_submitted = (PROFILED && job.options.collect_timings) || req.deadline.is_some();
    let submitted_at = need_submitted.then(Instant::now);
    let deadline = req.deadline.and_then(|d| {
        submitted_at
            .expect("clock read when deadline set")
            .checked_add(d)
    });
    let req_class = req.class;

    let Some(router) = job.external_router.clone() else {
        let now = if PROFILED && job.options.collect_timings {
            Instant::now()
        } else {
            job.start
        };
        let actions = {
            let mut rt = lock(&job.state.0);
            push_external_span::<PROFILED>(
                job,
                &mut rt,
                id,
                req_class,
                worker,
                submitted_at,
                None,
                now,
                PROFILED.then_some(now),
                false,
            );
            let unblocked = release_resources(&job.plan, &mut rt, id);
            collect_consumed_releases(&job.plan, &mut rt, id, release_defaults, release_named);
            handle_failure(
                &job.plan,
                &mut rt,
                id,
                task.name(),
                TaskError::new(format!(
                    "no external backend registered for {:?}",
                    req_class
                ))
                .with_code("no_external_backend"),
                job.options.failure_policy,
            );
            claimed.release(&mut rt);
            finalize_locked(
                true,
                &mut rt,
                unblocked,
                self_claims_for(job.compute.as_deref()),
            )
        };
        execute_finalize_actions(job, actions, release_defaults, release_named, garbage);
        return;
    };

    let (request_id, generation) = {
        let mut rt = lock(&job.state.0);
        if rt.aborted {
            let unblocked = release_resources(&job.plan, &mut rt, id);
            collect_consumed_releases(&job.plan, &mut rt, id, release_defaults, release_named);
            claimed.release(&mut rt);
            let actions = finalize_locked(
                true,
                &mut rt,
                unblocked,
                self_claims_for(job.compute.as_deref()),
            );
            drop(rt);
            execute_finalize_actions(job, actions, release_defaults, release_named, garbage);
            return;
        }
        let (request_id, generation, earlier_deadline) = insert_external(
            &mut rt,
            InFlightExternal {
                request_id: 0,
                task: id,
                class: req_class,
                generation: 0,
                submit_worker: worker,
                submitted_at,
                deadline,
                submit_state: ExternalSubmitState::Submitting,
            },
        );
        rt.state[id.index()] = TaskState::AwaitingExternal;
        // Release the CPU worker slot atomically while transitioning to
        // AwaitingExternal so the worker immediately picks up other CPU tasks.
        claimed.release(&mut rt);
        let wake_deadline = earlier_deadline && rt.waiting_job_workers > 0;
        drop(rt);
        if wake_deadline {
            // Wake all waiters so none remains parked with an older/longer timeout.
            job.state.1.notify_all();
        }
        (request_id, generation)
    };

    let weak_job = Arc::downgrade(job);
    let weak_shared = Arc::downgrade(shared);
    let sink = CompletionSink::new(move |result| {
        if let Some(job) = weak_job.upgrade() {
            let shared = weak_shared.upgrade();
            complete_external_request::<PROFILED>(&job, &shared, result);
        }
    });

    let submission = ExternalSubmission {
        request_id,
        generation,
        task: id,
        class: req_class,
        payload: req.payload,
        deadline,
    };

    match router.submit(submission, sink) {
        Ok(()) => {
            let send_late_cancel = {
                let mut rt = lock(&job.state.0);
                if let Some(&slot) = rt.in_flight_by_id.get(&request_id)
                    && let Some(entry) = rt
                        .in_flight_external
                        .get_mut(slot as usize)
                        .and_then(Option::as_mut)
                    && entry.request_id == request_id
                {
                    entry.submit_state = ExternalSubmitState::Submitted;
                    false
                } else if let Some(pos) = rt
                    .cancelled_while_submitting
                    .iter()
                    .position(|&pending| pending == request_id)
                {
                    rt.cancelled_while_submitting.swap_remove(pos);
                    true
                } else {
                    false
                }
            };
            if send_late_cancel {
                router.cancel_class(req_class, request_id);
            }
        }
        Err(err) => {
            {
                let mut rt = lock(&job.state.0);
                if let Some(pos) = rt
                    .cancelled_while_submitting
                    .iter()
                    .position(|&pending| pending == request_id)
                {
                    rt.cancelled_while_submitting.swap_remove(pos);
                }
            }
            complete_external_request::<PROFILED>(
                job,
                &Some(Arc::clone(shared)),
                ExternalResult {
                    request_id,
                    generation,
                    outcome: Err(err),
                    started_at: None,
                    completed_at: if PROFILED && job.options.collect_timings {
                        Instant::now()
                    } else {
                        job.start
                    },
                },
            );
        }
    }
}

enum TakeResult {
    Ready(TaskId),
    CheckSkip(TaskId),
}

fn work_job<const PROFILED: bool>(worker: usize, job: &Arc<Job>, shared: &Arc<PoolShared>) {
    let has_external = job.plan.has_external();
    let has_skip = job.plan.has_skip_policies();
    let mut flusher = SpanFlusher::new(job, worker);
    let mut release_defaults = Vec::new();
    let mut release_named = Vec::new();
    let mut garbage: Vec<TaskOutput> = Vec::new();
    let mut wake_started: Option<Instant> = None;

    'work: loop {
        if let Some(compute) = job.compute.as_deref() {
            if compute.has_active_dispatch() && !lock(&job.state.0).aborted {
                let phase_started = trace_now::<PROFILED>(job);
                let status = compute.try_help_one_status(worker);
                match status {
                    HelpOutcome::Helped => {
                        flusher.record::<PROFILED>(WorkerPhase::Compute, phase_started);
                        continue;
                    }
                    HelpOutcome::Busy => {
                        flusher.record::<PROFILED>(WorkerPhase::Scheduler, phase_started);
                        std::hint::spin_loop();
                        continue 'work;
                    }
                    HelpOutcome::Idle => {
                        flusher.record::<PROFILED>(WorkerPhase::Scheduler, phase_started);
                    }
                }
            }
        }

        let (id, mut claimed, continuation, pending_break_wakes, dispatch_ts) = {
            let lock_started = trace_now::<PROFILED>(job);
            let mut rt = lock(&job.state.0);
            let mut after_lock = flusher.record::<PROFILED>(WorkerPhase::LockWait, lock_started);
            loop {
                if PROFILED && let Some(started) = wake_started.take() {
                    after_lock = flusher.record::<PROFILED>(WorkerPhase::Wake, Some(started));
                }
                if rt.aborted && rt.running == 0 {
                    return;
                }
                if !rt.aborted {
                    let ready_started = if PROFILED && job.options.collect_worker_trace {
                        Some(after_lock.unwrap_or_else(Instant::now))
                    } else {
                        None
                    };
                    let taken = take_ready(&job.plan, &mut rt, job.options.order_shim, has_skip);
                    match taken {
                        Some(TakeResult::Ready(id)) => {
                            after_lock =
                                flusher.record::<PROFILED>(WorkerPhase::Claim, ready_started);
                            let mut guard = RunningTask::new(&job.state);
                            guard.claim(&mut rt);
                            if !has_external || !job.plan.tasks()[id.index()].is_external() {
                                rt.max_concurrency = rt.max_concurrency.max(rt.running);
                            }
                            rt.state[id.index()] = TaskState::Running;
                            let continuation = rt.continuations[id.index()].take();
                            let pending =
                                std::mem::take(&mut rt.pending_wakes).min(rt.waiting_job_workers);
                            break (id, guard, continuation, pending, after_lock);
                        }
                        Some(TakeResult::CheckSkip(id)) => {
                            // Declared resources were already acquired in `take_ready`
                            // so `should_skip` and `defaults` honor mutual exclusion
                            // and never re-run across resource contention cycles.
                            let mut guard = RunningTask::new(&job.state);
                            guard.claim(&mut rt);
                            rt.state[id.index()] = TaskState::Running;
                            let pending =
                                std::mem::take(&mut rt.pending_wakes).min(rt.waiting_job_workers);
                            drop(rt);
                            fire_job_wakes(&job.state.1, pending);

                            let skip_started = trace_now::<PROFILED>(job);
                            let policy = job.plan.skip()[id.index()]
                                .as_ref()
                                .expect("CheckSkip only returned when policy exists");
                            let ctx = job.context.for_task(id);
                            let decision =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    policy.should_skip(&ctx)
                                }));
                            match decision {
                                Ok(false) => {
                                    let after_skip = flusher
                                        .record::<PROFILED>(WorkerPhase::SkipCheck, skip_started);
                                    rt = lock(&job.state.0);
                                    if rt.aborted {
                                        let unblocked = release_resources(&job.plan, &mut rt, id);
                                        rt.state[id.index()] = TaskState::Pending;
                                        guard.release(&mut rt);
                                        let actions = finalize_locked(
                                            has_external,
                                            &mut rt,
                                            unblocked,
                                            self_claims_for(job.compute.as_deref()),
                                        );
                                        drop(rt);
                                        execute_finalize_actions(
                                            job,
                                            actions,
                                            &release_defaults,
                                            &release_named,
                                            &mut garbage,
                                        );
                                        continue 'work;
                                    }
                                    if !has_external || !job.plan.tasks()[id.index()].is_external()
                                    {
                                        rt.max_concurrency = rt.max_concurrency.max(rt.running);
                                    }
                                    let continuation = rt.continuations[id.index()].take();
                                    break (id, guard, continuation, 0, after_skip);
                                }
                                Ok(true) => {
                                    let produced = std::panic::catch_unwind(
                                        std::panic::AssertUnwindSafe(|| policy.defaults(&ctx)),
                                    );
                                    let write_res = produced.map(|values| {
                                        validate_and_write_outputs(
                                            &job.plan,
                                            &job.outputs,
                                            id,
                                            values,
                                        )
                                    });
                                    let actions = {
                                        let mut rt = lock(&job.state.0);
                                        let unblocked = release_resources(&job.plan, &mut rt, id);
                                        collect_consumed_releases(
                                            &job.plan,
                                            &mut rt,
                                            id,
                                            &mut release_defaults,
                                            &mut release_named,
                                        );
                                        let mut ready_pushes = unblocked;
                                        match write_res {
                                            Ok(Ok(released)) => {
                                                rt.released_outputs += released;
                                                rt.state[id.index()] = TaskState::Done;
                                                rt.completed.push(id);
                                                rt.skipped_nodes.push(id);
                                                ready_pushes +=
                                                    push_successors(&job.plan, &mut rt, id);
                                            }
                                            Ok(Err(err)) => {
                                                handle_failure(
                                                    &job.plan,
                                                    &mut rt,
                                                    id,
                                                    job.plan.tasks()[id.index()].name(),
                                                    err,
                                                    job.options.failure_policy,
                                                );
                                            }
                                            Err(_) => {
                                                handle_failure(
                                                    &job.plan,
                                                    &mut rt,
                                                    id,
                                                    job.plan.tasks()[id.index()].name(),
                                                    TaskError::new("skip default_outputs panicked"),
                                                    job.options.failure_policy,
                                                );
                                            }
                                        }
                                        guard.release(&mut rt);
                                        finalize_locked(
                                            has_external,
                                            &mut rt,
                                            ready_pushes,
                                            self_claims_for(job.compute.as_deref()),
                                        )
                                    };
                                    execute_finalize_actions(
                                        job,
                                        actions,
                                        &release_defaults,
                                        &release_named,
                                        &mut garbage,
                                    );
                                    flusher.record::<PROFILED>(WorkerPhase::Skip, skip_started);
                                    continue 'work;
                                }
                                Err(_) => {
                                    let actions = {
                                        let mut rt = lock(&job.state.0);
                                        let unblocked = release_resources(&job.plan, &mut rt, id);
                                        collect_consumed_releases(
                                            &job.plan,
                                            &mut rt,
                                            id,
                                            &mut release_defaults,
                                            &mut release_named,
                                        );
                                        handle_failure(
                                            &job.plan,
                                            &mut rt,
                                            id,
                                            job.plan.tasks()[id.index()].name(),
                                            TaskError::new("skip predicate panicked"),
                                            job.options.failure_policy,
                                        );
                                        guard.release(&mut rt);
                                        finalize_locked(
                                            has_external,
                                            &mut rt,
                                            unblocked,
                                            self_claims_for(job.compute.as_deref()),
                                        )
                                    };
                                    execute_finalize_actions(
                                        job,
                                        actions,
                                        &release_defaults,
                                        &release_named,
                                        &mut garbage,
                                    );
                                    flusher.record::<PROFILED>(WorkerPhase::Skip, skip_started);
                                    continue 'work;
                                }
                            }
                        }
                        None => {
                            after_lock =
                                flusher.record::<PROFILED>(WorkerPhase::ReadyScan, ready_started);
                        }
                    }
                }
                if rt.running == 0 && (!has_external || rt.awaiting_external == 0) {
                    return;
                }
                if !rt.aborted
                    && job
                        .compute
                        .as_deref()
                        .is_some_and(ComputeExecutor::has_available_work)
                {
                    drop(rt);
                    continue 'work;
                }

                // Pure-CPU fast path: skip external deadline inspection completely.
                if has_external && !rt.aborted && rt.awaiting_external > 0 {
                    if let Some(deadline) = peek_earliest_deadline(&mut rt) {
                        let now = Instant::now();
                        if now >= deadline {
                            let (to_cancel, unblocked) = expire_external_deadlines::<PROFILED>(
                                job,
                                &mut rt,
                                now,
                                &mut release_defaults,
                                &mut release_named,
                            );
                            let mut actions = finalize_locked(
                                true,
                                &mut rt,
                                unblocked,
                                self_claims_for(job.compute.as_deref()),
                            );
                            actions.to_cancel = to_cancel;
                            drop(rt);
                            execute_finalize_actions(
                                job,
                                actions,
                                &release_defaults,
                                &release_named,
                                &mut garbage,
                            );
                            continue 'work;
                        }
                        let wait_started = after_lock.or_else(|| trace_now::<PROFILED>(job));
                        rt.waiting_job_workers += 1;
                        let (guard, _) = job
                            .state
                            .1
                            .wait_timeout(rt, deadline - now)
                            .unwrap_or_else(recover_poisoned);
                        rt = guard;
                        rt.waiting_job_workers = rt.waiting_job_workers.saturating_sub(1);
                        let wake_ts =
                            flusher.record::<PROFILED>(WorkerPhase::JobWait, wait_started);
                        wake_started = wake_ts;
                        after_lock = wake_ts;
                        continue;
                    }
                }

                let wait_started = after_lock.or_else(|| trace_now::<PROFILED>(job));
                rt.waiting_job_workers += 1;
                let guard = job.state.1.wait(rt).unwrap_or_else(recover_poisoned);
                rt = guard;
                rt.waiting_job_workers = rt.waiting_job_workers.saturating_sub(1);
                let wake_ts = flusher.record::<PROFILED>(WorkerPhase::JobWait, wait_started);
                wake_started = wake_ts;
                after_lock = wake_ts;
                continue;
            }
        };

        if pending_break_wakes > 0 {
            fire_job_wakes(&job.state.1, pending_break_wakes);
        }

        if has_external && job.plan.tasks()[id.index()].is_external() {
            submit_external_task::<PROFILED>(
                worker,
                job,
                shared,
                id,
                claimed,
                &mut release_defaults,
                &mut release_named,
                &mut garbage,
            );
            continue 'work;
        }

        if let Some(shim) = job.options.order_shim {
            perturb_order_delay(job, shim);
        }

        let dispatch_started = dispatch_ts;
        let ctx = job.context.for_task(id);
        let pre_task_ts =
            if PROFILED && (job.options.collect_timings || job.options.collect_worker_trace) {
                Some(Instant::now())
            } else {
                None
            };
        let timing = if PROFILED && job.options.collect_timings {
            Some(TaskTimingScope::start_at(
                job,
                pre_task_ts.expect("clock read when profiled"),
            ))
        } else {
            None
        };
        flusher.push::<PROFILED>(WorkerPhase::Dispatch, dispatch_started, pre_task_ts);
        let _trace = (PROFILED && job.options.collect_timings)
            .then(|| TaskTraceGuard::enter(id.index(), job.start));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            job.plan.tasks()[id.index()].run_outcome_with_continuation(&ctx, continuation)
        }));
        let after_task =
            if PROFILED && (job.options.collect_timings || job.options.collect_worker_trace) {
                Some(Instant::now())
            } else {
                None
            };
        let timing = timing.map(|scope| scope.finish_at(after_task.expect("clock read")));
        let finalize_started = after_task;

        // Validate and write Done outputs BEFORE locking `job.state.0`!
        let prewritten = match outcome {
            Ok(TaskResult::Done(outputs)) => {
                let res = validate_and_write_outputs(&job.plan, &job.outputs, id, outputs);
                DoneOutcome::Done(res)
            }
            Ok(TaskResult::Yield(cont)) => DoneOutcome::Yield(cont),
            Ok(TaskResult::Prune(reason)) => DoneOutcome::Prune(reason),
            Ok(TaskResult::Failed(err)) => DoneOutcome::Failed(err),
            Err(_) => DoneOutcome::Panicked,
        };

        let lock_started = if PROFILED && job.options.collect_worker_trace {
            if matches!(prewritten, DoneOutcome::Done(_)) {
                Some(Instant::now())
            } else {
                finalize_started
            }
        } else {
            None
        };
        let mut rt = lock(&job.state.0);
        flusher.record::<PROFILED>(WorkerPhase::LockWait, lock_started);
        push_task_timing::<PROFILED>(&mut rt, worker, id, timing);

        let ready_pushes = match prewritten {
            DoneOutcome::Done(res) => {
                let unblocked = release_resources(&job.plan, &mut rt, id);
                collect_consumed_releases(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                match res {
                    Ok(released) => {
                        rt.released_outputs += released;
                        rt.state[id.index()] = TaskState::Done;
                        rt.completed.push(id);
                        unblocked + push_successors(&job.plan, &mut rt, id)
                    }
                    Err(err) => {
                        handle_failure(
                            &job.plan,
                            &mut rt,
                            id,
                            job.plan.tasks()[id.index()].name(),
                            err,
                            job.options.failure_policy,
                        );
                        unblocked
                    }
                }
            }
            DoneOutcome::Yield(continuation) => {
                rt.continuations[id.index()] = Some(continuation);
                rt.state[id.index()] = TaskState::Pending;
                let unblocked = release_resources(&job.plan, &mut rt, id);
                push_ready(&mut rt, id);
                unblocked + 1
            }
            DoneOutcome::Prune(reason) => {
                let unblocked = release_resources(&job.plan, &mut rt, id);
                collect_consumed_releases(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                rt.state[id.index()] = TaskState::Pruned;
                rt.pruned.push(PrunedTask {
                    id,
                    reason: PruneReason(reason.0),
                });
                propagate_skip(&job.plan, &mut rt, id, SkipReason::Pruned { task: id });
                unblocked
            }
            DoneOutcome::Failed(_) | DoneOutcome::Panicked => {
                let err = match prewritten {
                    DoneOutcome::Failed(err) => err,
                    _ => TaskError::new("task panicked"),
                };
                let unblocked = release_resources(&job.plan, &mut rt, id);
                collect_consumed_releases(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    job.plan.tasks()[id.index()].name(),
                    err,
                    job.options.failure_policy,
                );
                unblocked
            }
        };

        claimed.release(&mut rt);
        let actions = finalize_locked(
            has_external,
            &mut rt,
            ready_pushes,
            self_claims_for(job.compute.as_deref()),
        );
        drop(rt);

        execute_finalize_actions(
            job,
            actions,
            &release_defaults,
            &release_named,
            &mut garbage,
        );
        flusher.record::<PROFILED>(WorkerPhase::Finalize, finalize_started);
    }
}

enum DoneOutcome {
    Done(Result<usize, TaskError>),
    Yield(TaskContinuation),
    Prune(PruneReason),
    Failed(TaskError),
    Panicked,
}

#[cold]
fn handle_failure(
    plan: &CompiledPlan,
    rt: &mut Runtime,
    id: TaskId,
    name: &str,
    err: TaskError,
    policy: FailurePolicy,
) {
    rt.state[id.index()] = TaskState::Failed;
    rt.failures.push(Failure {
        id,
        name: name.to_string(),
        message: err.message,
        code: err.code,
    });
    match policy {
        FailurePolicy::AbortRun => {
            abort_locked(rt);
        }
        FailurePolicy::BranchSkip => {
            propagate_skip(plan, rt, id, SkipReason::Failed { task: id });
        }
    }
}

#[cold]
#[inline(never)]
fn propagate_skip(plan: &CompiledPlan, rt: &mut Runtime, id: TaskId, reason: SkipReason) {
    let mut stack: Vec<TaskId> = plan.dependents()[id.index()]
        .iter()
        .rev()
        .copied()
        .collect();
    while let Some(next) = stack.pop() {
        if rt.state[next.index()] != TaskState::Pending {
            continue;
        }
        rt.state[next.index()] = TaskState::Skipped;
        rt.skipped.push(SkippedTask { id: next, reason });
        for &downstream in plan.dependents()[next.index()].iter().rev() {
            if rt.state[downstream.index()] == TaskState::Pending {
                stack.push(downstream);
            }
        }
    }
}

fn push_successors(plan: &CompiledPlan, rt: &mut Runtime, id: TaskId) -> usize {
    let mut pushes = 0;
    let dependents = &plan.dependents()[id.index()];
    for &next in dependents {
        if rt.state[next.index()] != TaskState::Pending {
            continue;
        }
        if rt.indegree[next.index()] > 0 {
            rt.indegree[next.index()] -= 1;
        }
        if rt.indegree[next.index()] == 0 {
            push_ready(rt, next);
            pushes += 1;
        }
    }
    pushes
}

fn try_skip_serial(
    job: &Job,
    rt: &mut Runtime,
    id: TaskId,
    release_defaults: &mut Vec<TaskId>,
    release_named: &mut Vec<usize>,
) -> bool {
    let Some(policy) = job.plan.skip()[id.index()].as_ref() else {
        return false;
    };
    let ctx = job.context.for_task(id);
    let decision =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| policy.should_skip(&ctx)));
    match decision {
        Ok(false) => false,
        Ok(true) => {
            let produced =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| policy.defaults(&ctx)));
            collect_consumed_releases(&job.plan, rt, id, release_defaults, release_named);
            match produced {
                Ok(values) => match validate_and_write_outputs(&job.plan, &job.outputs, id, values)
                {
                    Ok(released) => {
                        rt.released_outputs += released;
                        rt.state[id.index()] = TaskState::Done;
                        rt.completed.push(id);
                        rt.skipped_nodes.push(id);
                    }
                    Err(err) => {
                        let name = job.plan.tasks()[id.index()].name().to_string();
                        handle_failure(&job.plan, rt, id, &name, err, job.options.failure_policy);
                    }
                },
                Err(_) => {
                    let name = job.plan.tasks()[id.index()].name().to_string();
                    handle_failure(
                        &job.plan,
                        rt,
                        id,
                        &name,
                        TaskError::new("skip default_outputs panicked"),
                        job.options.failure_policy,
                    );
                }
            }
            true
        }
        Err(_) => {
            collect_consumed_releases(&job.plan, rt, id, release_defaults, release_named);
            let name = job.plan.tasks()[id.index()].name().to_string();
            handle_failure(
                &job.plan,
                rt,
                id,
                &name,
                TaskError::new("skip predicate panicked"),
                job.options.failure_policy,
            );
            true
        }
    }
}

fn validate_and_write_outputs(
    plan: &CompiledPlan,
    outputs: &RwLock<OutputStore>,
    id: TaskId,
    values: TaskOutputs,
) -> Result<usize, TaskError> {
    validate_task_outputs(
        plan.layout(),
        id,
        &plan.declared_outputs()[id.index()],
        &plan.id_output_ids()[id.index()],
        &values,
    )?;
    if values.is_empty() {
        return Ok(0);
    }
    let leaf = !plan.has_dependents()[id.index()];
    let default_counts = plan.default_consumer_counts();
    let default_retained = plan.default_retained();
    let named_counts = plan.named_consumer_counts();
    let named_retained = plan.named_retained();
    let layout = plan.layout();

    let (default, named, by_id) = values.into_parts();
    let mut released = 0usize;
    let mut store_default: Option<TaskOutput> = None;
    let mut store_slots: Vec<(OutputSlot, TaskOutput)> = Vec::new();

    if let Some(value) = default {
        if default_counts[id.index()] > 0 || leaf || default_retained[id.index()] {
            store_default = Some(value);
        } else {
            released += 1;
            drop(value);
        }
    }
    for (output_id, value) in by_id {
        match layout.slot_for_id(output_id) {
            Some(slot) => {
                let (needed, retained) = match slot {
                    OutputSlot::Default(t) => {
                        (default_counts[t.index()], default_retained[t.index()])
                    }
                    OutputSlot::Named(s) => (named_counts[s], named_retained[s]),
                };
                if needed > 0 || leaf || retained {
                    store_slots.push((slot, value));
                } else {
                    released += 1;
                    drop(value);
                }
            }
            None => {
                released += 1;
                drop(value);
            }
        }
    }
    if let Some(named) = named {
        for (name, value) in named {
            let Some(slot) = layout.slot(id, &name) else {
                released += 1;
                drop(value);
                continue;
            };
            let (needed, retained) = match slot {
                OutputSlot::Default(t) => (default_counts[t.index()], default_retained[t.index()]),
                OutputSlot::Named(s) => (named_counts[s], named_retained[s]),
            };
            if needed > 0 || leaf || retained {
                store_slots.push((slot, value));
            } else {
                released += 1;
                drop(value);
            }
        }
    }

    if store_default.is_some() || !store_slots.is_empty() {
        let mut replaced: Vec<TaskOutput> = Vec::new();
        {
            let mut store = outputs.write().unwrap_or_else(recover_poisoned);
            if let Some(value) = store_default
                && let Some(prev) = store.defaults[id.index()].replace(value)
            {
                replaced.push(prev);
            }
            for (slot, value) in store_slots {
                let prev = match slot {
                    OutputSlot::Default(t) => store.defaults[t.index()].replace(value),
                    OutputSlot::Named(s) => store.named[s].replace(value),
                };
                if let Some(prev) = prev {
                    replaced.push(prev);
                }
            }
        }
        drop(replaced);
    }
    Ok(released)
}

fn collect_consumed_releases(
    plan: &CompiledPlan,
    rt: &mut Runtime,
    id: TaskId,
    release_defaults: &mut Vec<TaskId>,
    release_named: &mut Vec<usize>,
) {
    release_defaults.clear();
    release_named.clear();
    for &producer in &plan.dep_default()[id.index()] {
        let count = &mut rt.default_consumer_counts[producer.index()];
        if *count > 0 {
            *count -= 1;
            if *count == 0 && !plan.default_retained()[producer.index()] {
                release_defaults.push(producer);
            }
        }
    }
    for &slot in &plan.dep_named()[id.index()] {
        let count = &mut rt.named_consumer_counts[slot];
        if *count > 0 {
            *count -= 1;
            if *count == 0 && !plan.named_retained()[slot] {
                release_named.push(slot);
            }
        }
    }
    for &slot in &plan.id_dep_slots()[id.index()] {
        match slot {
            OutputSlot::Default(task) => {
                let count = &mut rt.default_consumer_counts[task.index()];
                if *count > 0 {
                    *count -= 1;
                    if *count == 0 && !plan.default_retained()[task.index()] {
                        release_defaults.push(task);
                    }
                }
            }
            OutputSlot::Named(slot) => {
                let count = &mut rt.named_consumer_counts[slot];
                if *count > 0 {
                    *count -= 1;
                    if *count == 0 && !plan.named_retained()[slot] {
                        release_named.push(slot);
                    }
                }
            }
        }
    }
    rt.released_outputs += release_defaults.len() + release_named.len();
}

fn drop_released_outputs(
    outputs: &RwLock<OutputStore>,
    release_defaults: &[TaskId],
    release_named: &[usize],
    garbage: &mut Vec<TaskOutput>,
) {
    if release_defaults.is_empty() && release_named.is_empty() {
        return;
    }
    garbage.clear();
    {
        let mut store = outputs.write().unwrap_or_else(recover_poisoned);
        for &producer in release_defaults {
            if let Some(val) = store.defaults[producer.index()].take() {
                garbage.push(val);
            }
        }
        for &slot in release_named {
            if let Some(val) = store.named[slot].take() {
                garbage.push(val);
            }
        }
    }
    garbage.clear();
}

fn wake_one_blocked(plan: &CompiledPlan, rt: &mut Runtime, resource: ResourceId) -> usize {
    if rt.resource_owner[resource.index()].is_some() {
        return 0;
    }
    while let Some(waiting_id) = rt.blocked[resource.index()].pop_front() {
        if rt.state[waiting_id.index()] != TaskState::Pending {
            continue;
        }
        let other_blocking = plan.resource_use()[waiting_id.index()]
            .iter()
            .copied()
            .find(|&r| r != resource && rt.resource_owner[r.index()].is_some());
        if let Some(other) = other_blocking {
            rt.blocked[other.index()].push_back(waiting_id);
            continue;
        }
        push_ready(rt, waiting_id);
        return 1;
    }
    0
}

fn wake_free_resources(plan: &CompiledPlan, rt: &mut Runtime, id: TaskId) -> usize {
    wake_free_resources_except(plan, rt, id, None)
}

fn wake_free_resources_except(
    plan: &CompiledPlan,
    rt: &mut Runtime,
    id: TaskId,
    except: Option<ResourceId>,
) -> usize {
    let mut unblocked = 0;
    for &resource in &plan.resource_use()[id.index()] {
        if Some(resource) == except {
            continue;
        }
        if rt.resource_owner[resource.index()].is_none() {
            unblocked += wake_one_blocked(plan, rt, resource);
        }
    }
    unblocked
}

fn release_resources(plan: &CompiledPlan, rt: &mut Runtime, id: TaskId) -> usize {
    let mut unblocked = 0;
    for &resource in &plan.resource_use()[id.index()] {
        rt.resource_owner[resource.index()] = None;
        unblocked += wake_one_blocked(plan, rt, resource);
    }
    unblocked
}

#[inline]
fn push_ready(rt: &mut Runtime, id: TaskId) {
    let level = rt.priorities[id.index()] as usize;
    rt.ready[level].push_back(id);
    rt.ready_bits[level / 64] |= 1u64 << (level % 64);
}

fn take_ready(
    plan: &CompiledPlan,
    rt: &mut Runtime,
    shim: Option<OrderShim>,
    has_skip: bool,
) -> Option<TakeResult> {
    loop {
        let level = highest_ready(rt)?;
        let bucket = &mut rt.ready[level];
        let id = match shim {
            Some(shim) if bucket.len() > 1 => {
                take_ready_perturbed(bucket, &mut rt.order_counter, shim)
            }
            _ => bucket
                .pop_front()
                .expect("bit set implies non-empty bucket"),
        };
        if bucket.is_empty() {
            rt.ready_bits[level / 64] &= !(1u64 << (level % 64));
        }
        if rt.state[id.index()] != TaskState::Pending {
            let unblocked = wake_free_resources(plan, rt, id);
            if unblocked > 0 {
                rt.pending_wakes += unblocked;
            }
            continue;
        }
        let blocking = plan.resource_use()[id.index()]
            .iter()
            .copied()
            .find(|&resource| rt.resource_owner[resource.index()].is_some());
        if let Some(resource) = blocking {
            rt.blocked[resource.index()].push_back(id);
            continue;
        }
        for &resource in &plan.resource_use()[id.index()] {
            rt.resource_owner[resource.index()] = Some(id);
        }
        if has_skip && plan.skip()[id.index()].is_some() {
            return Some(TakeResult::CheckSkip(id));
        }
        return Some(TakeResult::Ready(id));
    }
}

#[inline]
fn highest_ready(rt: &Runtime) -> Option<usize> {
    for word in (0..4).rev() {
        let bits = rt.ready_bits[word];
        if bits != 0 {
            let bit = 63 - bits.leading_zeros() as usize;
            return Some(word * 64 + bit);
        }
    }
    None
}

fn greedy_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| std::env::var_os("SHARDAG_DISABLE_GREEDY").is_some())
}

/// Default bounded drain timeout used by `DagRunner::drop`.
pub const DEFAULT_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Default wait timeout for `run_compiled*`.
pub const DEFAULT_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Polling granularity while waiting on `job.done` or leases.
const POLL_SLICE: Duration = Duration::from_millis(5);

#[cold]
#[inline(never)]
fn recover_poisoned<T>(poisoned: std::sync::PoisonError<T>) -> T {
    poisoned.into_inner()
}

#[cold]
#[inline(never)]
fn perturb_order_delay(job: &Job, shim: OrderShim) {
    let bits = mix64(shim.seed ^ (job.state.0.lock().map(|rt| rt.order_counter).unwrap_or(0)));
    if shim.delay_mask & bits != 0 {
        std::thread::yield_now();
        std::thread::yield_now();
    }
}

#[cold]
#[inline(never)]
fn take_ready_perturbed(
    bucket: &mut VecDeque<TaskId>,
    order_counter: &mut u64,
    shim: OrderShim,
) -> TaskId {
    *order_counter = order_counter.wrapping_add(1);
    let index = (mix64(shim.seed ^ *order_counter) % bucket.len() as u64) as usize;
    bucket.remove(index).expect("index within len")
}

#[inline]
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(recover_poisoned)
}

fn read_compute(shared: &PoolShared) -> Option<Arc<ComputeExecutor>> {
    if !shared.has_compute.load(Ordering::Acquire) {
        return None;
    }
    shared
        .compute
        .read()
        .unwrap_or_else(recover_poisoned)
        .clone()
}

fn read_external_router(shared: &PoolShared) -> Option<Arc<ExternalRouter>> {
    shared
        .external_router
        .read()
        .unwrap_or_else(recover_poisoned)
        .clone()
}

#[inline]
fn mix64(mut value: u64) -> u64 {
    value ^= value >> 33;
    value = value.wrapping_mul(0xff51_afd7_ed55_8ccd);
    value ^= value >> 33;
    value = value.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    value ^ (value >> 33)
}
