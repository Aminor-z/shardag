//! Unified DAG runner executing CPU tasks, data-plane compute shards, and
//! heterogeneous external device/IO nodes without blocking CPU workers.

use std::any::Any;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};

use shardag_graph::{
    Dag, DeviceClass, EventStore, ExecKind, OutputSlot, OutputStore, PruneReason, TaskContext,
    TaskContinuation, TaskError, TaskId, TaskOutputs, TaskResult, validate_and_record_outputs,
};
use shardag_plan::{CompiledDag, CompiledPlan};

use crate::compute::{ComputeExecutor, TaskTraceGuard};
use crate::hetero::{
    CompletionSink, ExternalBackend, ExternalResult, ExternalRouter, ExternalSubmission,
};
use crate::report::{
    ExternalSpan, Failure, PrunedTask, RunError, RunReport, SkipReason, SkippedTask, TaskTiming,
    WorkerPhase, WorkerSpan,
};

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
}

pub struct DagRunner {
    workers: usize,
    mode: DagRunnerMode,
    shared: Arc<PoolShared>,
    run_lock: Mutex<()>,
    handles: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

struct PriorityHint {
    plan: Arc<CompiledPlan>,
    values: Arc<Vec<u8>>,
}

struct PoolShared {
    state: Mutex<PoolState>,
    cv: Condvar,
    /// Unified CPU plane: optional lane-only [`ComputeExecutor`] whose shards
    /// are executed by idle DAG workers.
    compute: RwLock<Option<Arc<ComputeExecutor>>>,
    /// Optional router dispatching heterogeneous external nodes.
    external_router: RwLock<Option<Arc<ExternalRouter>>>,
    /// Previous `Profiled` run's weighted bottom-level priority hint, keyed by
    /// `Arc<CompiledPlan>` identity.
    hint: Mutex<Option<PriorityHint>>,
    /// Set when the current job requested scheduler tracing.
    trace_workers: AtomicBool,
    /// Parked/compute intervals recorded while workers are between jobs.
    pool_spans: Arc<Mutex<Vec<(usize, Instant, Instant, WorkerPhase)>>>,
    /// Currently published job (weak handle used by compute wake hook).
    active_job: Mutex<Option<Weak<Job>>>,
    /// Number of workers holding an `Arc<Job>` lease.
    ///
    /// Incremented while holding `state` when cloning `state.current`, and
    /// decremented *after* the local `Arc<Job>` drops. Waiting for zero before
    /// returning guarantees `RunOptions.env` has no lingering worker owners.
    leases: Mutex<LeaseState>,
    leases_cv: Condvar,
    /// Number of live worker threads (decremented on exit or unwind).
    live: AtomicUsize,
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

struct InFlightExternal {
    task: TaskId,
    class: DeviceClass,
    generation: u32,
    submit_worker: usize,
    submitted_at: Instant,
    deadline: Option<Instant>,
}

struct Job {
    plan: Arc<CompiledPlan>,
    state: Arc<(Mutex<Runtime>, Condvar)>,
    outputs: Arc<RwLock<OutputStore>>,
    context: TaskContext,
    options: RunOptions,
    external_router: Option<Arc<ExternalRouter>>,
    start: Instant,
    /// Per-worker trace buffers (avoids cross-worker mutex contention).
    worker_spans: Vec<Mutex<Vec<WorkerSpan>>>,
    /// Pool-level parked/compute intervals shared with workers outside `work_job`.
    pool_spans: Arc<Mutex<Vec<(usize, Instant, Instant, WorkerPhase)>>>,
    done: (Mutex<bool>, Condvar),
}

impl Job {
    #[allow(clippy::too_many_arguments)]
    fn new(
        plan: Arc<CompiledPlan>,
        options: RunOptions,
        profiled: bool,
        external_router: Option<Arc<ExternalRouter>>,
        preempt: Arc<AtomicBool>,
        cancel: Arc<AtomicBool>,
        priority_hints: Option<Arc<Vec<u8>>>,
        pool_spans: Arc<Mutex<Vec<(usize, Instant, Instant, WorkerPhase)>>>,
        workers: usize,
    ) -> Self {
        let n = plan.tasks().len();
        let priorities = match priority_hints {
            Some(hints) if hints.len() == n => (*hints).clone(),
            _ => plan.priorities().to_vec(),
        };
        let indegree: Vec<u32> = plan.deps().iter().map(|d| d.len() as u32).collect();
        let outputs = Arc::new(RwLock::new(OutputStore::new(
            plan.layout().tasks(),
            plan.layout().named_count(),
        )));
        let events = Arc::new(Mutex::new(EventStore::default()));
        let context = TaskContext::new(
            Arc::clone(&outputs),
            events,
            Arc::clone(plan.layout()),
            Arc::clone(plan.liveness()),
            options.env.clone(),
            Arc::clone(&cancel),
            preempt,
            plan.event_emits().to_vec(),
        );
        let mut ready = Vec::with_capacity(256);
        ready.resize_with(256, VecDeque::new);
        let mut ready_bits = [0u64; 4];
        for &id in plan.initial_ready() {
            let level = priorities[id] as usize;
            ready[level].push_back(id);
            ready_bits[level / 64] |= 1u64 << (level % 64);
        }
        let runtime = Runtime {
            indegree,
            priorities,
            ready,
            ready_bits,
            blocked: vec![VecDeque::new(); plan.resource_names().len()],
            running: 0,
            awaiting_external: 0,
            next_request_id: 1,
            in_flight_external: BTreeMap::new(),
            external_spans: Vec::with_capacity(if profiled
                && options.collect_timings
                && plan.has_external()
            {
                plan.external_task_count()
            } else {
                0
            }),
            max_concurrency: 0,
            resource_owner: vec![None; plan.resource_names().len()],
            default_consumer_counts: plan.default_consumer_counts().to_vec(),
            named_consumer_counts: plan.named_consumer_counts().to_vec(),
            released_outputs: 0,
            state: vec![TaskState::Pending; n],
            continuations: (0..n).map(|_| None).collect(),
            completed: Vec::with_capacity(n),
            skipped: Vec::new(),
            skipped_nodes: Vec::new(),
            pending_wakes: 0,
            pruned: Vec::new(),
            failures: Vec::new(),
            aborted: false,
            timings: Vec::with_capacity(if profiled && options.collect_timings {
                n
            } else {
                0
            }),
            order_counter: 0,
        };
        let worker_spans = if options.collect_worker_trace {
            (0..workers).map(|_| Mutex::new(Vec::new())).collect()
        } else {
            Vec::new()
        };
        Job {
            outputs,
            context,
            options,
            external_router,
            start: Instant::now(),
            worker_spans,
            pool_spans,
            done: (Mutex::new(false), Condvar::new()),
            state: Arc::new((Mutex::new(runtime), Condvar::new())),
            plan,
        }
    }

    fn finish(&self) {
        let mut done = lock(&self.done.0);
        *done = true;
        self.done.1.notify_all();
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
    priorities: Vec<u8>,
    ready: Vec<VecDeque<TaskId>>,
    ready_bits: [u64; 4],
    blocked: Vec<VecDeque<TaskId>>,
    running: usize,
    awaiting_external: usize,
    next_request_id: u64,
    in_flight_external: BTreeMap<u64, InFlightExternal>,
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
            compute: RwLock::new(None),
            external_router: RwLock::new(None),
            hint: Mutex::new(None),
            trace_workers: AtomicBool::new(false),
            pool_spans: Arc::new(Mutex::new(Vec::new())),
            active_job: Mutex::new(None),
            leases: Mutex::new(LeaseState::default()),
            leases_cv: Condvar::new(),
            live: AtomicUsize::new(workers),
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
    pub fn attach_compute_executor(&self, executor: Arc<ComputeExecutor>) {
        *self
            .shared
            .compute
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Arc::clone(&executor));
        {
            let handles = lock(&self.handles);
            for handle in handles.iter() {
                executor.register_waker(handle.thread().clone());
            }
        }
        let shared = Arc::clone(&self.shared);
        executor.set_wake_hook(Arc::new(move || {
            // Lock order: `pool.state -> active_job -> job.state.0`.
            let _state = lock(&shared.state);
            let job = lock(&shared.active_job)
                .as_ref()
                .and_then(Weak::upgrade);
            if let Some(job) = job {
                let _ready = lock(&job.state.0);
                job.state.1.notify_all();
            }
            shared.cv.notify_all();
        }));
        executor.set_preempt_target(Arc::clone(&self.shared.preempt));
    }

    /// Attach an [`ExternalRouter`] handling heterogeneous external DAG nodes.
    pub fn attach_external_router(&self, router: Arc<ExternalRouter>) {
        *self
            .shared
            .external_router
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(router);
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
            .unwrap_or_else(|poisoned| poisoned.into_inner());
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
        self.shared.live.load(Ordering::Acquire)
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
        self.run_compiled_with(
            compiled,
            RunOptions {
                collect_timings,
                collect_worker_trace: collect_timings,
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
        self.run_compiled_serial_with(
            compiled,
            RunOptions {
                collect_timings,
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
        let router = read_external_router(&self.shared);
        let job = Arc::new(Job::new(
            Arc::clone(compiled.plan()),
            options,
            profiled,
            router,
            Arc::clone(&self.shared.preempt),
            Arc::clone(&self.shared.cancel),
            None,
            Arc::clone(&self.shared.pool_spans),
            self.workers,
        ));
        match self.mode {
            DagRunnerMode::Fast => run_job_serial::<false>(&job),
            DagRunnerMode::Profiled => run_job_serial::<true>(&job),
        }
        match self.mode {
            DagRunnerMode::Fast => collect_report::<false>(&job),
            DagRunnerMode::Profiled => collect_report::<true>(&job),
        }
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
        let job = Arc::new(Job::new(
            Arc::clone(compiled.plan()),
            options,
            profiled,
            router,
            Arc::clone(&self.shared.preempt),
            Arc::clone(&self.shared.cancel),
            priority_hints,
            Arc::clone(&self.shared.pool_spans),
            self.workers,
        ));
        self.begin_run(Some(&job))?;
        self.shared.cv.notify_all();

        let mut done = lock(&job.done.0);
        let deadline = Instant::now() + wait_timeout;
        loop {
            if *done {
                break;
            }
            let live = self.live_workers();
            if live == 0 {
                drop(done);
                cancel_in_flight_external(&job);
                return Err(RunError::WorkerDied { live });
            }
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
            let slice = (deadline - now).min(POLL_SLICE);
            let (guard, _) = job
                .done
                .1
                .wait_timeout(done, slice)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            done = guard;
        }
        drop(done);

        {
            let mut state = lock(&self.shared.state);
            if state
                .current
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &job))
            {
                state.current = None;
            }
        }

        let aborted = lock(&job.state.0).aborted;
        if !aborted {
            if let Err(error) = self.wait_leases(deadline, wait_timeout) {
                self.shared.retiring.store(true, Ordering::Release);
                return Err(error);
            }
        } else {
            self.shared.retiring.store(true, Ordering::Release);
        }

        let report = match self.mode {
            DagRunnerMode::Fast => collect_report::<false>(&job),
            DagRunnerMode::Profiled => collect_report::<true>(&job),
        }?;
        if profiled {
            self.publish_greedy_hints(Arc::clone(compiled.plan()), &report);
        }
        Ok(report)
    }

    fn publish_greedy_hints(&self, plan: Arc<CompiledPlan>, report: &RunReport) {
        if report.timings.is_empty() || std::env::var_os("SHARDAG_DISABLE_GREEDY").is_some() {
            return;
        }
        let n = plan.tasks().len();
        let mut duration = vec![0.005f64; n];
        for timing in &report.timings {
            if timing.id < n {
                duration[timing.id] = timing.duration.as_secs_f64().max(0.000_001);
            }
        }
        let mut weighted = vec![0.0f64; n];
        for &id in plan.topo_order().iter().rev() {
            let mut downstream = 0.0f64;
            for &next in &plan.dependents()[id] {
                downstream = downstream.max(weighted[next]);
            }
            weighted[id] = duration[id] + downstream;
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
        let trace_workers = new_job.is_some_and(|job| job.options.collect_worker_trace);
        self.shared
            .trace_workers
            .store(trace_workers, Ordering::Release);
        if trace_workers {
            lock(&self.shared.pool_spans).clear();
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
        }
        let deadline = Instant::now() + timeout;
        self.wait_leases(deadline, timeout)
    }

    fn wait_leases(&self, deadline: Instant, waited: Duration) -> Result<(), RunError> {
        let mut leases = lock(&self.shared.leases);
        loop {
            if leases.active == 0 {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(RunError::TimedOut { waited });
            }
            let slice = (deadline - now).min(POLL_SLICE);
            let (guard, _) = self
                .shared
                .leases_cv
                .wait_timeout(leases, slice)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            leases = guard;
        }
    }
}

impl Drop for DagRunner {
    fn drop(&mut self) {
        self.shared.cancel.store(true, Ordering::Release);
        self.shared.cv.notify_all();
        let drained = self.drain_workers(DEFAULT_SHUTDOWN_TIMEOUT).is_ok();
        {
            let mut state = lock(&self.shared.state);
            state.shutdown = true;
            state.current = None;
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
    fn start<const PROFILED: bool>(job: &Job) -> Option<Self> {
        if PROFILED && job.options.collect_timings {
            Some(Self {
                started_at: job.start.elapsed(),
                task_start: Instant::now(),
            })
        } else {
            None
        }
    }

    #[inline]
    fn finish(self) -> (Duration, Duration) {
        (self.started_at, self.task_start.elapsed())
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
fn push_external_span<const PROFILED: bool>(
    job: &Job,
    rt: &mut Runtime,
    task: TaskId,
    class: DeviceClass,
    submit_worker: usize,
    submitted_at: Instant,
    started_at: Option<Instant>,
    completed_at: Instant,
    woken_at: Instant,
    succeeded: bool,
) {
    if PROFILED && job.options.collect_timings {
        let sub = submitted_at.saturating_duration_since(job.start);
        let started = started_at.map(|t| t.saturating_duration_since(job.start));
        let completed = completed_at.saturating_duration_since(job.start);
        let woken = woken_at.saturating_duration_since(job.start);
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
            duration: completed_at.saturating_duration_since(submitted_at),
            wait: Duration::ZERO,
        });
    }
}

fn drain_cancels(rt: &mut Runtime) -> Vec<(DeviceClass, u64)> {
    if rt.in_flight_external.is_empty() {
        return Vec::new();
    }
    let to_cancel: Vec<(DeviceClass, u64)> = rt
        .in_flight_external
        .iter()
        .map(|(&id, entry)| (entry.class, id))
        .collect();
    rt.in_flight_external.clear();
    rt.awaiting_external = 0;
    to_cancel
}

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

fn cancel_in_flight_external(job: &Job) {
    if !job.plan.has_external() {
        return;
    }
    let to_cancel = {
        let mut rt = lock(&job.state.0);
        rt.aborted = true;
        drain_cancels(&mut rt)
    };
    send_cancels(job.external_router.as_ref(), to_cancel);
}

fn run_job_serial<const PROFILED: bool>(job: &Job) {
    let mut rt = lock(&job.state.0);
    rt.max_concurrency = 1;
    let order: Vec<TaskId> = job.plan.topo_order().to_vec();
    for id in order {
        if rt.aborted {
            break;
        }
        if rt.state[id] != TaskState::Pending {
            continue;
        }
        if job.plan.deps()[id]
            .iter()
            .any(|dep| rt.state[*dep] != TaskState::Done)
        {
            rt.state[id] = TaskState::Skipped;
            rt.skipped.push(SkippedTask {
                id,
                reason: SkipReason::Pruned { task: id },
            });
            continue;
        }

        if try_skip(job, &mut rt, id) {
            continue;
        }

        let ctx = job.context.for_task(id);
        let task = &job.plan.tasks()[id];
        if task.is_external() {
            let class = match task.exec_kind() {
                ExecKind::External(class) => class,
                ExecKind::Cpu => unreachable!(),
            };
            let Some(prepare) = task.external_prepare().cloned() else {
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                let name = task.name().to_string();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    &name,
                    TaskError::new("external task missing prepare closure"),
                    job.options.failure_policy,
                );
                continue;
            };
            let prepared =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare(&ctx)));
            let req = match prepared {
                Ok(Ok(req)) => req,
                Ok(Err(err)) => {
                    release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                    let name = task.name().to_string();
                    handle_failure(&job.plan, &mut rt, id, &name, err, job.options.failure_policy);
                    continue;
                }
                Err(_) => {
                    release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                    let name = task.name().to_string();
                    handle_failure(
                        &job.plan,
                        &mut rt,
                        id,
                        &name,
                        TaskError::new("external prepare panicked"),
                        job.options.failure_policy,
                    );
                    continue;
                }
            };
            let submitted_at = Instant::now();
            let req_class = req.class;
            let deadline = req.deadline.map(|d| submitted_at + d);
            let request_id = rt.next_request_id;
            rt.next_request_id = rt.next_request_id.wrapping_add(1).max(1);
            let submission = ExternalSubmission {
                request_id,
                generation: 1,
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
                let now = Instant::now();
                push_external_span::<PROFILED>(
                    job, &mut rt, id, req_class, 0, submitted_at, None, now, now, false,
                );
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                let name = task.name().to_string();
                handle_failure(&job.plan, &mut rt, id, &name, err, job.options.failure_policy);
                continue;
            };
            let slot: Arc<(Mutex<Option<ExternalResult>>, Condvar)> =
                Arc::new((Mutex::new(None), Condvar::new()));
            let sink_slot = Arc::clone(&slot);
            let sink = CompletionSink::new(move |res| {
                let mut guard = lock(&sink_slot.0);
                if guard.is_none() {
                    *guard = Some(res);
                    sink_slot.1.notify_all();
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
                                    generation: 1,
                                    outcome: Err(TaskError::new("external task timed out")
                                        .with_code("external_timeout")),
                                    started_at: None,
                                    completed_at: Instant::now(),
                                };
                            }
                            let (next, _) = slot
                                .1
                                .wait_timeout(guard, dl - now)
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            guard = next;
                        } else {
                            guard = slot
                                .1
                                .wait(guard)
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                        }
                    }
                }
                Err(err) => ExternalResult {
                    request_id,
                    generation: 1,
                    outcome: Err(err),
                    started_at: None,
                    completed_at: Instant::now(),
                },
            };
            let woken_at = Instant::now();
            rt = lock(&job.state.0);
            let succeeded = result.outcome.is_ok();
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
                succeeded,
            );
            let _ = class;
            release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
            match result.outcome {
                Ok(outputs) => match deliver_outputs(&job.plan, &mut rt, &job.outputs, id, outputs)
                {
                    Ok(()) => {
                        rt.state[id] = TaskState::Done;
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
                },
                Err(err) => {
                    let name = task.name().to_string();
                    handle_failure(&job.plan, &mut rt, id, &name, err, job.options.failure_policy);
                }
            }
            continue;
        }

        let timing = TaskTimingScope::start::<PROFILED>(job);
        let continuation = rt.continuations[id].take();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            task.run_outcome_with_continuation(&ctx, continuation)
        }));
        let timing = timing.map(TaskTimingScope::finish);
        push_task_timing::<PROFILED>(&mut rt, 0, id, timing);

        match outcome {
            Ok(TaskResult::Done(outputs)) => {
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                match deliver_outputs(&job.plan, &mut rt, &job.outputs, id, outputs) {
                    Ok(()) => {
                        rt.state[id] = TaskState::Done;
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
            }
            Ok(TaskResult::Prune(reason)) => {
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                rt.state[id] = TaskState::Pruned;
                rt.pruned.push(PrunedTask {
                    id,
                    reason: PruneReason(reason.0),
                });
                propagate_skip(&job.plan, &mut rt, id, SkipReason::Pruned { task: id });
            }
            Ok(TaskResult::Failed(err)) => {
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                let name = task.name().to_string();
                handle_failure(&job.plan, &mut rt, id, &name, err, job.options.failure_policy);
            }
            Ok(TaskResult::Yield(_)) => {
                let name = task.name().to_string();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    &name,
                    TaskError::new("serial runner cannot resume a yielded task"),
                    job.options.failure_policy,
                );
            }
            Err(_) => {
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                let name = task.name().to_string();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    &name,
                    TaskError::new("task panicked"),
                    job.options.failure_policy,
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
    let mut start = vec![None; n];
    let mut ends = vec![Duration::ZERO; n];
    for timing in timings.iter() {
        if let Some(slot) = start.get_mut(timing.id) {
            *slot = Some(timing.started_at);
        }
        if let Some(slot) = ends.get_mut(timing.id) {
            *slot = timing.started_at + timing.duration;
        }
    }
    for timing in timings.iter_mut() {
        let dep_end = plan
            .deps()
            .get(timing.id)
            .into_iter()
            .flatten()
            .filter_map(|&dep| start.get(dep).and_then(|value| *value).map(|_| ends[dep]))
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
        if let Some(slot) = durations.get_mut(timing.id) {
            *slot = timing.duration;
        }
    }
    let mut finish = vec![Duration::ZERO; n];
    let mut previous = vec![None; n];
    for &id in plan.topo_order() {
        let mut dep_end = Duration::ZERO;
        let mut chosen = None;
        for &dep in &plan.deps()[id] {
            let candidate = finish[dep];
            if chosen.is_none() || candidate > dep_end {
                dep_end = candidate;
                chosen = Some(dep);
            }
        }
        finish[id] = dep_end + durations[id];
        previous[id] = chosen;
    }

    let mut end = None;
    let mut end_time = Duration::ZERO;
    for &id in plan.topo_order() {
        if end.is_none() || finish[id] > end_time {
            end = Some(id);
            end_time = finish[id];
        }
    }
    let mut path = Vec::new();
    let mut current = end;
    while let Some(id) = current {
        path.push(id);
        current = previous[id];
    }
    path.reverse();
    path
}

fn collect_report<const PROFILED: bool>(job: &Job) -> Result<RunReport, RunError> {
    let mut runtime = lock(&job.state.0);
    let elapsed = job.start.elapsed();
    if runtime.aborted {
        let failure = runtime.failures.first().cloned().unwrap_or(Failure {
            id: usize::MAX,
            name: "<aborted>".to_string(),
            message: "run was aborted".to_string(),
            code: None,
        });
        let skipped: Vec<TaskId> = (0..job.plan.tasks().len())
            .filter(|id| runtime.state[*id] != TaskState::Done)
            .filter(|id| *id != failure.id)
            .collect();
        return Err(RunError::TaskFailed { failure, skipped });
    }

    let (timings, critical_path, external_spans) = if PROFILED {
        let mut timings = std::mem::take(&mut runtime.timings);
        timings.sort_by_key(|t| t.id);
        annotate_timings(&job.plan, &mut timings);
        let critical_path = compute_critical_path(&job.plan, &timings);
        let mut external_spans = std::mem::take(&mut runtime.external_spans);
        external_spans.sort_by_key(|s| s.task);
        (timings, critical_path, external_spans)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    let max_concurrency = runtime.max_concurrency;
    let released_outputs = runtime.released_outputs;
    let mut completed_tasks = std::mem::take(&mut runtime.completed);
    completed_tasks.sort_unstable();
    let mut skipped_tasks = std::mem::take(&mut runtime.skipped);
    skipped_tasks.sort_by_key(|task| task.id);
    let mut skipped_nodes = std::mem::take(&mut runtime.skipped_nodes);
    skipped_nodes.sort_unstable();
    let mut pruned_tasks = std::mem::take(&mut runtime.pruned);
    pruned_tasks.sort_by_key(|task| task.id);
    let mut failures = std::mem::take(&mut runtime.failures);
    failures.sort_by_key(|failure| failure.id);
    drop(runtime);

    let mut worker_spans = Vec::new();
    for spans in &job.worker_spans {
        let mut local = std::mem::take(&mut *lock(spans));
        worker_spans.append(&mut local);
    }
    let pool_spans = std::mem::take(&mut *lock(&job.pool_spans));
    for (worker, started, ended, phase) in pool_spans {
        if ended <= job.start {
            continue;
        }
        let start = started.saturating_duration_since(job.start);
        let end = ended.saturating_duration_since(job.start);
        if end > start {
            worker_spans.push(WorkerSpan {
                worker,
                phase,
                start,
                end,
            });
        }
    }
    worker_spans.sort_by(|a, b| a.worker.cmp(&b.worker).then(a.start.cmp(&b.start)));
    let outputs = std::mem::take(
        &mut *job
            .outputs
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
    );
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
    })
}

fn pool_worker<const PROFILED: bool>(worker: usize, shared: &Arc<PoolShared>) {
    let _live = LiveWorker(shared);
    loop {
        let compute_started = Instant::now();
        let compute = read_compute(shared);
        if let Some(compute) = compute.as_ref() {
            let helped = compute.try_help_one(worker);
            let trace = shared.trace_workers.load(Ordering::Acquire);
            if trace {
                lock(&shared.pool_spans).push((
                    worker,
                    compute_started,
                    Instant::now(),
                    if helped {
                        WorkerPhase::Compute
                    } else {
                        WorkerPhase::ComputeProbe
                    },
                ));
            }
            if helped {
                continue;
            }
            if compute.has_available_work() {
                continue;
            }
        }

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
                    let lease_started = Instant::now();
                    let lease = JobLease::acquire(shared);
                    let job = Arc::clone(job);
                    trace_worker_span(&job, worker, WorkerPhase::Lease, lease_started);
                    LeasedJob { job, _lease: lease }
                }
                None => {
                    if compute
                        .as_ref()
                        .is_some_and(|compute| compute.has_available_work())
                    {
                        drop(state);
                        continue;
                    }
                    let wait_started = Instant::now();
                    let guard = shared
                        .cv
                        .wait(state)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    let wait_ended = Instant::now();
                    let trace = shared.trace_workers.load(Ordering::Acquire);
                    drop(guard);
                    if trace {
                        lock(&shared.pool_spans).push((
                            worker,
                            wait_started,
                            wait_ended,
                            WorkerPhase::Parked,
                        ));
                    }
                    continue;
                }
            }
        };

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            work_job::<PROFILED>(worker, &leased.job, shared);
        }))
        .is_err();
        let handoff_started = Instant::now();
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

        {
            let mut state = lock(&shared.state);
            if state
                .current
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &leased.job))
            {
                state.current = None;
            }
        }
        drop(leased);
        if shared.trace_workers.load(Ordering::Acquire) {
            lock(&shared.pool_spans).push((
                worker,
                handoff_started,
                Instant::now(),
                WorkerPhase::JobHandoff,
            ));
        }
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
        {
            let mut leases = lock(&self.shared.leases);
            leases.active = leases.active.saturating_sub(1);
        }
        self.shared.leases_cv.notify_all();
    }
}

struct LiveWorker<'a>(&'a PoolShared);

impl Drop for LiveWorker<'_> {
    fn drop(&mut self) {
        self.0.live.fetch_sub(1, Ordering::SeqCst);
    }
}

struct RunningTask {
    state: Arc<(Mutex<Runtime>, Condvar)>,
    counted: bool,
}

impl RunningTask {
    fn new(state: Arc<(Mutex<Runtime>, Condvar)>) -> Self {
        RunningTask {
            state,
            counted: false,
        }
    }

    fn claim(&mut self, rt: &mut Runtime) {
        if !self.counted {
            self.counted = true;
            rt.running += 1;
        }
    }

    fn release(&mut self, rt: &mut Runtime) {
        if self.counted {
            self.counted = false;
            rt.running = rt.running.saturating_sub(1);
        }
    }
}

impl Drop for RunningTask {
    fn drop(&mut self) {
        if !self.counted {
            return;
        }
        let mut rt = lock(&self.state.0);
        abort_locked(&mut rt);
        rt.running = rt.running.saturating_sub(1);
        drop(rt);
        self.state.1.notify_all();
    }
}

#[cold]
fn force_finish(job: &Job) {
    let to_cancel = {
        let mut rt = lock(&job.state.0);
        abort_locked(&mut rt);
        drain_cancels(&mut rt)
    };
    job.state.1.notify_all();
    send_cancels(job.external_router.as_ref(), to_cancel);
}

#[cold]
fn abort_locked(rt: &mut Runtime) {
    rt.aborted = true;
    for bucket in &mut rt.ready {
        bucket.clear();
    }
    rt.ready_bits = [0; 4];
    for list in &mut rt.blocked {
        list.clear();
    }
}

#[inline]
fn worker_trace_enabled(job: &Job) -> bool {
    job.options.collect_worker_trace
}

#[inline]
fn trace_worker_span(job: &Job, worker: usize, phase: WorkerPhase, started: Instant) {
    if !worker_trace_enabled(job) {
        return;
    }
    let start = started.saturating_duration_since(job.start);
    let end = Instant::now().saturating_duration_since(job.start);
    if end <= start {
        return;
    }
    let span = WorkerSpan {
        worker,
        phase,
        start,
        end,
    };
    if let Some(spans) = job.worker_spans.get(worker) {
        lock(spans).push(span);
    }
}

struct WorkerPhaseScope<'a> {
    job: &'a Job,
    worker: usize,
    started: Option<Instant>,
}

impl<'a> WorkerPhaseScope<'a> {
    fn enter(job: &'a Job, worker: usize) -> Self {
        Self {
            job,
            worker,
            started: worker_trace_enabled(job).then(Instant::now),
        }
    }

    fn finish(self, phase: WorkerPhase) {
        if let Some(started) = self.started {
            trace_worker_span(self.job, self.worker, phase, started);
        }
    }
}

fn complete_external_request<const PROFILED: bool>(
    job: &Arc<Job>,
    shared: &Option<Arc<PoolShared>>,
    result: ExternalResult,
) {
    let woken_at = Instant::now();
    let (to_cancel, should_notify_job, should_notify_pool) = {
        let mut rt = lock(&job.state.0);
        let Some(entry) = rt.in_flight_external.get(&result.request_id) else {
            return;
        };
        if entry.generation != result.generation {
            return;
        }
        let entry = rt
            .in_flight_external
            .remove(&result.request_id)
            .expect("entry existed");
        rt.awaiting_external = rt.awaiting_external.saturating_sub(1);

        let id = entry.task;
        let succeeded = result.outcome.is_ok();
        push_external_span::<PROFILED>(
            job,
            &mut rt,
            id,
            entry.class,
            entry.submit_worker,
            entry.submitted_at,
            result.started_at,
            result.completed_at,
            woken_at,
            succeeded,
        );

        let unblocked = release_resources(&job.plan, &mut rt, id);
        release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
        let mut ready_pushes = unblocked;
        match result.outcome {
            Ok(outputs) => match deliver_outputs(&job.plan, &mut rt, &job.outputs, id, outputs) {
                Ok(()) => {
                    rt.state[id] = TaskState::Done;
                    rt.completed.push(id);
                    ready_pushes += push_successors(&job.plan, &mut rt, id);
                }
                Err(err) => {
                    let name = job.plan.tasks()[id].name().to_string();
                    handle_failure(&job.plan, &mut rt, id, &name, err, job.options.failure_policy);
                }
            },
            Err(err) => {
                let name = job.plan.tasks()[id].name().to_string();
                handle_failure(&job.plan, &mut rt, id, &name, err, job.options.failure_policy);
            }
        }

        let to_cancel = if rt.aborted {
            drain_cancels(&mut rt)
        } else {
            Vec::new()
        };
        let finishing = (rt.aborted && rt.running == 0)
            || (!rt.aborted && rt.running == 0 && rt.awaiting_external == 0);
        let wake = finishing || rt.aborted || ready_pushes > 0 || rt.pending_wakes > 0;
        if wake {
            rt.pending_wakes = 0;
        }
        (to_cancel, wake, wake)
    };

    if should_notify_job {
        job.state.1.notify_all();
    }
    if should_notify_pool && let Some(shared) = shared {
        shared.cv.notify_all();
    }
    send_cancels(job.external_router.as_ref(), to_cancel);
}

fn expire_external_deadlines<const PROFILED: bool>(
    job: &Arc<Job>,
    rt: &mut Runtime,
    now: Instant,
) -> (Vec<(DeviceClass, u64)>, usize) {
    let expired_ids: Vec<u64> = rt
        .in_flight_external
        .iter()
        .filter_map(|(&id, entry)| {
            entry
                .deadline
                .is_some_and(|dl| now >= dl)
                .then_some(id)
        })
        .collect();
    if expired_ids.is_empty() {
        return (Vec::new(), 0);
    }

    let mut to_cancel = Vec::with_capacity(expired_ids.len());
    let mut unblocked = 0usize;
    for req_id in expired_ids {
        let Some(entry) = rt.in_flight_external.remove(&req_id) else {
            continue;
        };
        rt.awaiting_external = rt.awaiting_external.saturating_sub(1);
        to_cancel.push((entry.class, req_id));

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
            now,
            false,
        );

        unblocked += release_resources(&job.plan, rt, id);
        release_consumed_inputs(&job.plan, rt, &job.outputs, id);
        let name = job.plan.tasks()[id].name().to_string();
        handle_failure(
            &job.plan,
            rt,
            id,
            &name,
            TaskError::new("external task timed out").with_code("external_timeout"),
            job.options.failure_policy,
        );
    }

    if rt.aborted {
        to_cancel.extend(drain_cancels(rt));
    }
    (to_cancel, unblocked)
}

fn submit_external_task<const PROFILED: bool>(
    worker: usize,
    job: &Arc<Job>,
    shared: &Arc<PoolShared>,
    id: TaskId,
    mut claimed: RunningTask,
) {
    let task = &job.plan.tasks()[id];
    let ctx = job.context.for_task(id);
    let prepare = task.external_prepare().cloned();

    let prepared = match prepare {
        Some(prepare) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare(&ctx))),
        None => Ok(Err(TaskError::new("external task missing prepare closure"))),
    };

    let req = match prepared {
        Ok(Ok(req)) => req,
        Ok(Err(err)) => {
            let (to_cancel, finishing, unblocked) = {
                let mut rt = lock(&job.state.0);
                let unblocked = release_resources(&job.plan, &mut rt, id);
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                let name = task.name().to_string();
                handle_failure(&job.plan, &mut rt, id, &name, err, job.options.failure_policy);
                let to_cancel = if rt.aborted {
                    drain_cancels(&mut rt)
                } else {
                    Vec::new()
                };
                claimed.release(&mut rt);
                let finishing = (rt.aborted && rt.running == 0)
                    || (!rt.aborted && rt.running == 0 && rt.awaiting_external == 0);
                if unblocked > 0 || rt.aborted {
                    notify_ready(&job.state.1, &mut rt, unblocked);
                }
                (to_cancel, finishing, unblocked)
            };
            if finishing {
                job.state.1.notify_all();
            }
            if finishing || unblocked > 0 {
                shared.cv.notify_all();
            }
            send_cancels(job.external_router.as_ref(), to_cancel);
            return;
        }
        Err(_) => {
            let (to_cancel, finishing, unblocked) = {
                let mut rt = lock(&job.state.0);
                let unblocked = release_resources(&job.plan, &mut rt, id);
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                let name = task.name().to_string();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    &name,
                    TaskError::new("external prepare panicked"),
                    job.options.failure_policy,
                );
                let to_cancel = if rt.aborted {
                    drain_cancels(&mut rt)
                } else {
                    Vec::new()
                };
                claimed.release(&mut rt);
                let finishing = (rt.aborted && rt.running == 0)
                    || (!rt.aborted && rt.running == 0 && rt.awaiting_external == 0);
                if unblocked > 0 || rt.aborted {
                    notify_ready(&job.state.1, &mut rt, unblocked);
                }
                (to_cancel, finishing, unblocked)
            };
            if finishing {
                job.state.1.notify_all();
            }
            if finishing || unblocked > 0 {
                shared.cv.notify_all();
            }
            send_cancels(job.external_router.as_ref(), to_cancel);
            return;
        }
    };

    let submitted_at = Instant::now();
    let deadline = req.deadline.map(|d| submitted_at + d);
    let req_class = req.class;

    let (request_id, generation) = {
        let mut rt = lock(&job.state.0);
        if rt.aborted {
            let unblocked = release_resources(&job.plan, &mut rt, id);
            release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
            claimed.release(&mut rt);
            let finishing = rt.running == 0;
            drop(rt);
            if finishing || unblocked > 0 {
                job.state.1.notify_all();
                shared.cv.notify_all();
            }
            return;
        }
        let request_id = rt.next_request_id;
        rt.next_request_id = rt.next_request_id.wrapping_add(1).max(1);
        let generation = 1u32;
        rt.in_flight_external.insert(
            request_id,
            InFlightExternal {
                task: id,
                class: req_class,
                generation,
                submit_worker: worker,
                submitted_at,
                deadline,
            },
        );
        rt.awaiting_external += 1;
        rt.state[id] = TaskState::AwaitingExternal;
        // Release the CPU worker slot atomically while transitioning to
        // AwaitingExternal so the worker immediately picks up other CPU tasks.
        claimed.release(&mut rt);
        (request_id, generation)
    };

    let Some(router) = job.external_router.clone() else {
        complete_external_request::<PROFILED>(
            job,
            &Some(Arc::clone(shared)),
            ExternalResult {
                request_id,
                generation,
                outcome: Err(TaskError::new(format!(
                    "no external backend registered for {:?}",
                    req_class
                ))
                .with_code("no_external_backend")),
                started_at: None,
                completed_at: Instant::now(),
            },
        );
        return;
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

    if let Err(err) = router.submit(submission, sink) {
        complete_external_request::<PROFILED>(
            job,
            &Some(Arc::clone(shared)),
            ExternalResult {
                request_id,
                generation,
                outcome: Err(err),
                started_at: None,
                completed_at: Instant::now(),
            },
        );
    }
}

fn work_job<const PROFILED: bool>(worker: usize, job: &Arc<Job>, shared: &Arc<PoolShared>) {
    let has_external = job.plan.has_external();
    let mut wake_started: Option<Instant> = None;
    'work: loop {
        if let Some(started) = wake_started.take() {
            trace_worker_span(job, worker, WorkerPhase::Wake, started);
        }
        let phase = WorkerPhaseScope::enter(job, worker);
        let compute_started = Instant::now();
        let compute = read_compute(shared);
        trace_worker_span(job, worker, WorkerPhase::LockWait, compute_started);
        if let Some(compute) = compute {
            if compute.try_help_one(worker) {
                phase.finish(WorkerPhase::Compute);
                continue;
            }
            if compute.has_available_work() {
                phase.finish(WorkerPhase::Scheduler);
                continue 'work;
            }
        }
        phase.finish(WorkerPhase::Scheduler);

        let (id, mut claimed, continuation) = {
            let lock_started = Instant::now();
            let mut rt = lock(&job.state.0);
            trace_worker_span(job, worker, WorkerPhase::LockWait, lock_started);
            loop {
                if rt.aborted && rt.running == 0 {
                    return;
                }
                if !rt.aborted {
                    let ready_started = Instant::now();
                    let ready = take_ready(job, &mut rt, job.options.order_shim, worker);
                    if let Some(id) = ready {
                        trace_worker_span(job, worker, WorkerPhase::Claim, ready_started);
                        let mut guard = RunningTask::new(Arc::clone(&job.state));
                        guard.claim(&mut rt);
                        if !has_external || !job.plan.tasks()[id].is_external() {
                            rt.max_concurrency = rt.max_concurrency.max(rt.running);
                        }
                        rt.state[id] = TaskState::Running;
                        let continuation = rt.continuations[id].take();
                        break (id, guard, continuation);
                    }
                    trace_worker_span(job, worker, WorkerPhase::ReadyScan, ready_started);
                }
                if rt.running == 0 && (!has_external || rt.awaiting_external == 0) {
                    return;
                }
                let compute = read_compute(shared);
                if let Some(compute) = compute
                    && compute.has_available_work()
                {
                    drop(rt);
                    continue 'work;
                }

                // Pure-CPU fast path: skip external deadline inspection completely.
                if has_external && !rt.aborted && rt.awaiting_external > 0 {
                    let earliest = rt
                        .in_flight_external
                        .values()
                        .filter_map(|entry| entry.deadline)
                        .min();
                    if let Some(deadline) = earliest {
                        let now = Instant::now();
                        if now >= deadline {
                            let (to_cancel, unblocked) =
                                expire_external_deadlines::<PROFILED>(job, &mut rt, now);
                            let wake = rt.aborted
                                || unblocked > 0
                                || (rt.running == 0 && rt.awaiting_external == 0);
                            drop(rt);
                            if wake {
                                job.state.1.notify_all();
                                shared.cv.notify_all();
                            }
                            send_cancels(job.external_router.as_ref(), to_cancel);
                            continue 'work;
                        }
                        let parked = WorkerPhaseScope::enter(job, worker);
                        let (guard, _) = job
                            .state
                            .1
                            .wait_timeout(rt, deadline - now)
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        parked.finish(WorkerPhase::JobWait);
                        wake_started = Some(Instant::now());
                        drop(guard);
                        continue 'work;
                    }
                }

                let parked = WorkerPhaseScope::enter(job, worker);
                let guard = job
                    .state
                    .1
                    .wait(rt)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                parked.finish(WorkerPhase::JobWait);
                wake_started = Some(Instant::now());
                drop(guard);
                continue 'work;
            }
        };

        if has_external && job.plan.tasks()[id].is_external() {
            submit_external_task::<PROFILED>(worker, job, shared, id, claimed);
            continue 'work;
        }

        if let Some(shim) = job.options.order_shim {
            let bits =
                mix64(shim.seed ^ (job.state.0.lock().map(|rt| rt.order_counter).unwrap_or(0)));
            if shim.delay_mask & bits != 0 {
                std::thread::yield_now();
                std::thread::yield_now();
            }
        }

        let dispatch_started = Instant::now();
        let ctx = job.context.for_task(id);
        let timing = TaskTimingScope::start::<PROFILED>(job);
        trace_worker_span(job, worker, WorkerPhase::Dispatch, dispatch_started);
        let _trace = (PROFILED && job.options.collect_timings)
            .then(|| TaskTraceGuard::enter(id, job.start));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            job.plan.tasks()[id].run_outcome_with_continuation(&ctx, continuation)
        }));
        let timing = timing.map(TaskTimingScope::finish);
        let finalize_started = Instant::now();
        let lock_started = Instant::now();
        let mut rt = lock(&job.state.0);
        trace_worker_span(job, worker, WorkerPhase::LockWait, lock_started);
        push_task_timing::<PROFILED>(&mut rt, worker, id, timing);

        match outcome {
            Ok(TaskResult::Done(outputs)) => {
                let unblocked = release_resources(&job.plan, &mut rt, id);
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                match deliver_outputs(&job.plan, &mut rt, &job.outputs, id, outputs) {
                    Ok(()) => {
                        rt.state[id] = TaskState::Done;
                        rt.completed.push(id);
                        let ready_pushes = unblocked + push_successors(&job.plan, &mut rt, id);
                        notify_ready(&job.state.1, &mut rt, ready_pushes);
                    }
                    Err(err) => {
                        let name = job.plan.tasks()[id].name().to_string();
                        handle_failure(
                            &job.plan,
                            &mut rt,
                            id,
                            &name,
                            err,
                            job.options.failure_policy,
                        );
                        notify_ready(&job.state.1, &mut rt, unblocked);
                    }
                }
            }
            Ok(TaskResult::Yield(continuation)) => {
                rt.continuations[id] = Some(continuation);
                rt.state[id] = TaskState::Pending;
                let unblocked = release_resources(&job.plan, &mut rt, id);
                push_ready(&job.plan, &mut rt, id);
                notify_ready(&job.state.1, &mut rt, unblocked + 1);
            }
            Ok(TaskResult::Prune(reason)) => {
                let unblocked = release_resources(&job.plan, &mut rt, id);
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                rt.state[id] = TaskState::Pruned;
                rt.pruned.push(PrunedTask {
                    id,
                    reason: PruneReason(reason.0),
                });
                propagate_skip(&job.plan, &mut rt, id, SkipReason::Pruned { task: id });
                notify_ready(&job.state.1, &mut rt, unblocked);
            }
            Ok(TaskResult::Failed(err)) => {
                let unblocked = release_resources(&job.plan, &mut rt, id);
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                let name = job.plan.tasks()[id].name().to_string();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    &name,
                    err,
                    job.options.failure_policy,
                );
                notify_ready(&job.state.1, &mut rt, unblocked);
            }
            Err(_) => {
                let unblocked = release_resources(&job.plan, &mut rt, id);
                release_consumed_inputs(&job.plan, &mut rt, &job.outputs, id);
                let name = job.plan.tasks()[id].name().to_string();
                handle_failure(
                    &job.plan,
                    &mut rt,
                    id,
                    &name,
                    TaskError::new("task panicked"),
                    job.options.failure_policy,
                );
                notify_ready(&job.state.1, &mut rt, unblocked);
            }
        }

        let to_cancel = if has_external && rt.aborted {
            drain_cancels(&mut rt)
        } else {
            Vec::new()
        };
        claimed.release(&mut rt);
        let finishing = (rt.aborted && rt.running == 0)
            || (!rt.aborted && rt.running == 0 && (!has_external || rt.awaiting_external == 0));
        drop(rt);
        if finishing {
            job.state.1.notify_all();
        }
        shared.cv.notify_all();
        send_cancels(job.external_router.as_ref(), to_cancel);
        trace_worker_span(job, worker, WorkerPhase::Finalize, finalize_started);
    }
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
    rt.state[id] = TaskState::Failed;
    rt.failures.push(Failure {
        id,
        name: name.to_string(),
        message: err.message,
        code: err.code,
    });
    match policy {
        FailurePolicy::AbortRun => {
            rt.aborted = true;
            for bucket in &mut rt.ready {
                bucket.clear();
            }
            rt.ready_bits = [0; 4];
            for list in &mut rt.blocked {
                list.clear();
            }
        }
        FailurePolicy::BranchSkip => {
            propagate_skip(plan, rt, id, SkipReason::Failed { task: id });
        }
    }
}

fn propagate_skip(plan: &CompiledPlan, rt: &mut Runtime, id: TaskId, reason: SkipReason) {
    let mut stack: Vec<TaskId> = plan.dependents()[id].iter().rev().copied().collect();
    while let Some(next) = stack.pop() {
        if rt.state[next] != TaskState::Pending {
            continue;
        }
        rt.state[next] = TaskState::Skipped;
        rt.skipped.push(SkippedTask { id: next, reason });
        for &downstream in plan.dependents()[next].iter().rev() {
            if rt.state[downstream] == TaskState::Pending {
                stack.push(downstream);
            }
        }
    }
}

fn push_successors(plan: &CompiledPlan, rt: &mut Runtime, id: TaskId) -> usize {
    let mut pushes = 0;
    let dependents = &plan.dependents()[id];
    for &next in dependents {
        if rt.state[next] != TaskState::Pending {
            continue;
        }
        if rt.indegree[next] > 0 {
            rt.indegree[next] -= 1;
        }
        if rt.indegree[next] == 0 {
            push_ready(plan, rt, next);
            pushes += 1;
        }
    }
    pushes
}

fn try_skip(job: &Job, rt: &mut Runtime, id: TaskId) -> bool {
    let Some(policy) = job.plan.skip()[id].as_ref() else {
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
            release_consumed_inputs(&job.plan, rt, &job.outputs, id);
            match produced {
                Ok(values) => match deliver_outputs(&job.plan, rt, &job.outputs, id, values) {
                    Ok(()) => {
                        rt.state[id] = TaskState::Done;
                        rt.completed.push(id);
                        rt.skipped_nodes.push(id);
                        rt.pending_wakes += push_successors(&job.plan, rt, id);
                    }
                    Err(err) => {
                        let name = job.plan.tasks()[id].name().to_string();
                        handle_failure(&job.plan, rt, id, &name, err, job.options.failure_policy);
                    }
                },
                Err(_) => {
                    let name = job.plan.tasks()[id].name().to_string();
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
            release_consumed_inputs(&job.plan, rt, &job.outputs, id);
            let name = job.plan.tasks()[id].name().to_string();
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

fn deliver_outputs(
    plan: &CompiledPlan,
    rt: &mut Runtime,
    outputs: &Arc<RwLock<OutputStore>>,
    id: TaskId,
    values: TaskOutputs,
) -> Result<(), TaskError> {
    let released = validate_and_record_outputs(
        plan.layout(),
        outputs,
        id,
        !plan.has_dependents()[id],
        &plan.declared_outputs()[id],
        &plan.id_output_ids()[id],
        plan.default_consumer_counts(),
        plan.default_retained(),
        plan.named_consumer_counts(),
        plan.named_retained(),
        values,
    )?;
    rt.released_outputs += released;
    Ok(())
}

fn release_consumed_inputs(
    plan: &CompiledPlan,
    rt: &mut Runtime,
    outputs: &Arc<RwLock<OutputStore>>,
    id: TaskId,
) {
    let mut release_defaults: Vec<TaskId> = Vec::new();
    let mut release_named: Vec<usize> = Vec::new();
    for &producer in &plan.dep_default()[id] {
        let count = &mut rt.default_consumer_counts[producer];
        if *count > 0 {
            *count -= 1;
        }
        if *count == 0 && !plan.default_retained()[producer] {
            release_defaults.push(producer);
        }
    }
    for &slot in &plan.dep_named()[id] {
        let count = &mut rt.named_consumer_counts[slot];
        if *count > 0 {
            *count -= 1;
        }
        if *count == 0 && !plan.named_retained()[slot] {
            release_named.push(slot);
        }
    }
    for &slot in &plan.id_dep_slots()[id] {
        match slot {
            OutputSlot::Default(task) => {
                let count = &mut rt.default_consumer_counts[task];
                if *count > 0 {
                    *count -= 1;
                }
                if *count == 0 && !plan.default_retained()[task] {
                    release_defaults.push(task);
                }
            }
            OutputSlot::Named(slot) => {
                let count = &mut rt.named_consumer_counts[slot];
                if *count > 0 {
                    *count -= 1;
                }
                if *count == 0 && !plan.named_retained()[slot] {
                    release_named.push(slot);
                }
            }
        }
    }
    let released = release_defaults.len() + release_named.len();
    if released == 0 {
        return;
    }
    if let Ok(mut store) = outputs.write() {
        for producer in release_defaults {
            store.defaults[producer] = None;
        }
        for slot in release_named {
            store.named[slot] = None;
        }
    }
    rt.released_outputs += released;
}

fn release_resources(plan: &CompiledPlan, rt: &mut Runtime, id: TaskId) -> usize {
    let mut unblocked = 0;
    for &resource in &plan.resource_use()[id] {
        rt.resource_owner[resource] = None;
        if rt.blocked[resource].is_empty() {
            continue;
        }
        let waiting = std::mem::take(&mut rt.blocked[resource]);
        for waiting_id in waiting {
            if rt.state[waiting_id] == TaskState::Pending {
                push_ready(plan, rt, waiting_id);
                unblocked += 1;
            }
        }
    }
    unblocked
}

#[inline]
fn push_ready(_plan: &CompiledPlan, rt: &mut Runtime, id: TaskId) {
    let level = rt.priorities[id] as usize;
    rt.ready[level].push_back(id);
    rt.ready_bits[level / 64] |= 1u64 << (level % 64);
}

fn take_ready(
    job: &Job,
    rt: &mut Runtime,
    shim: Option<OrderShim>,
    worker: usize,
) -> Option<TaskId> {
    let plan = &*job.plan;
    loop {
        let level = highest_ready(rt)?;
        let bucket = &mut rt.ready[level];
        let id = match shim {
            Some(shim) if bucket.len() > 1 => {
                rt.order_counter = rt.order_counter.wrapping_add(1);
                let index = (mix64(shim.seed ^ rt.order_counter) % bucket.len() as u64) as usize;
                bucket.remove(index).expect("index within len")
            }
            _ => bucket.pop_front().expect("bit set implies non-empty bucket"),
        };
        if bucket.is_empty() {
            rt.ready_bits[level / 64] &= !(1u64 << (level % 64));
        }
        if rt.state[id] != TaskState::Pending {
            continue;
        }
        let skip_started = Instant::now();
        let skipped = try_skip(job, rt, id);
        if skipped {
            trace_worker_span(job, worker, WorkerPhase::Skip, skip_started);
            continue;
        }
        trace_worker_span(job, worker, WorkerPhase::SkipCheck, skip_started);
        let blocking = plan.resource_use()[id]
            .iter()
            .copied()
            .find(|&resource| rt.resource_owner[resource].is_some());
        if let Some(resource) = blocking {
            rt.blocked[resource].push_back(id);
            continue;
        }
        for &resource in &plan.resource_use()[id] {
            rt.resource_owner[resource] = Some(id);
        }
        return Some(id);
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

fn notify_budget(cv: &Condvar, ready_pushes: usize, rt: &Runtime) {
    if rt.aborted {
        cv.notify_all();
    } else {
        for _ in 0..ready_pushes {
            cv.notify_one();
        }
    }
}

fn notify_ready(cv: &Condvar, rt: &mut Runtime, ready_pushes: usize) {
    let pending = std::mem::take(&mut rt.pending_wakes);
    notify_budget(cv, ready_pushes + pending, rt);
}

/// Default bounded drain timeout used by `DagRunner::drop`.
pub const DEFAULT_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Default wait timeout for `run_compiled*`.
pub const DEFAULT_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Polling granularity while waiting on `job.done` or leases.
const POLL_SLICE: Duration = Duration::from_millis(5);

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn read_compute(shared: &PoolShared) -> Option<Arc<ComputeExecutor>> {
    shared
        .compute
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

fn read_external_router(shared: &PoolShared) -> Option<Arc<ExternalRouter>> {
    shared
        .external_router
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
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
