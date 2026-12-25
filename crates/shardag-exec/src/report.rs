//! Execution report, timings, worker phase spans, external wait spans, and error types.

use std::any::Any;
use std::sync::Arc;
use std::time::Duration;

use shardag_graph::{
    DEFAULT_OUTPUT, DeviceClass, Output, OutputId, OutputKey, OutputLayout, OutputSlot,
    OutputStore, PruneReason, TaskError, TaskId, TypedOutput,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub(crate) id: TaskId,
    pub(crate) name: String,
    pub(crate) message: String,
    pub(crate) code: Option<&'static str>,
}

impl Failure {
    pub fn task(&self) -> TaskId {
        self.id
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    pub fn code(&self) -> Option<&'static str> {
        self.code
    }
}

/// Reason a downstream task was not executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipReason {
    /// An upstream task explicitly pruned this branch.
    Pruned { task: TaskId },
    /// An upstream task failed (under `BranchSkip`, only this branch is skipped).
    Failed { task: TaskId },
    /// The entire run was aborted.
    Aborted,
}

/// A task skipped due to upstream pruning, failure, or abort.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkippedTask {
    pub id: TaskId,
    pub reason: SkipReason,
}

/// A task that explicitly pruned itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrunedTask {
    pub id: TaskId,
    pub reason: PruneReason,
}

#[derive(Clone, Debug)]
pub struct TaskTiming {
    pub id: TaskId,
    pub worker: usize,
    pub started_at: Duration,
    pub duration: Duration,
    /// Time spent waiting for all dependencies to finish (relative to run start).
    ///
    /// For root tasks with no dependencies, `wait` equals `started_at`; for
    /// dependent tasks, it is `started_at - max(dep.started_at + dep.duration)`.
    /// Only populated when `DagRunnerMode::Profiled` and
    /// `RunOptions::collect_timings` is `true`; `Fast` runners never read task
    /// clocks or construct `TaskTiming`.
    pub wait: Duration,
}

/// Scheduler-level state of a DAG worker. These spans explain gaps that are
/// not covered by task timings: a worker can be parked, scanning the ready
/// queue, or helping a compute lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerPhase {
    /// Looking for a DAG task / checking whether compute work is available.
    Scheduler,
    /// Scanning the ready queue and attempting to claim a task.
    ReadyScan,
    /// Winning the ready-queue claim for one task.
    Claim,
    /// Between a successful claim and entering the task body (context setup,
    /// panic guard, timing scope).
    Dispatch,
    /// Waiting for a scheduler/runtime mutex before it can inspect or update
    /// ready state.
    LockWait,
    /// Switching from one pool job to the next (lease release, current-job
    /// cleanup, handoff) outside `work_job`.
    JobHandoff,
    /// Time between a condvar wakeup and the worker re-entering its scheduler
    /// loop.
    Wake,
    /// Waiting on the job condvar because neither a DAG task nor a compute
    /// shard was claimable at the last check.
    JobWait,
    /// Waiting in the shared pool before a job lease is available.
    Parked,
    /// Running one or more unclaimed shards for the shared compute executor.
    Compute,
    /// Runnable but not executing, immediately after a wake or compute
    /// hand-back. On an oversubscribed CPU set this is OS scheduling latency.
    ScheduledOut,
    /// Checking/helping the shared compute executor outside a DAG job,
    /// including a failed probe that had to wait for a lane/stage barrier.
    ComputeProbe,
    /// Running a DAG task body. Task timings remain the authoritative span;
    /// this variant exists only in the timeline coverage pass.
    Task,
    /// Evaluating a skip policy that did not fire.
    SkipCheck,
    /// Evaluating a skip policy / publishing a skipped node's default outputs.
    Skip,
    /// Releasing resources, delivering outputs, publishing successors and the
    /// other post-body bookkeeping before the worker returns to the loop.
    Finalize,
    /// Acquiring a job lease from the shared pool (worker was between jobs).
    Lease,
    /// A traced worker interval that neither a task, a compute span, nor the
    /// scheduler trace accounted for. This is intentionally visible instead of
    /// silently leaving a blank lane.
    Unaccounted,
}

/// One observed worker phase interval, relative to the job start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerSpan {
    pub worker: usize,
    pub phase: WorkerPhase,
    pub start: Duration,
    pub end: Duration,
}

/// Observed execution interval for a heterogeneous external DAG node,
/// relative to the job start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalSpan {
    pub task: TaskId,
    pub class: DeviceClass,
    pub submitted_at: Duration,
    pub started_at: Option<Duration>,
    pub completed_at: Duration,
    pub woken_at: Duration,
    pub succeeded: bool,
}

pub struct RunReport {
    pub(crate) job_id: u64,
    pub(crate) outputs: OutputStore,
    pub(crate) layout: Arc<OutputLayout>,
    pub timings: Vec<TaskTiming>,
    /// Opt-in scheduler trace. Empty for `Fast` runs and for `Profiled` runs
    /// that only requested per-task timings.
    pub worker_spans: Vec<WorkerSpan>,
    /// Per-external-node execution spans. Empty in `Fast` mode, when
    /// `collect_timings` is `false`, or when no external tasks ran.
    pub external_spans: Vec<ExternalSpan>,
    pub max_concurrency: usize,
    /// Number of outputs released early during the run (no consumers or last
    /// consumer finished).
    pub released_outputs: usize,
    pub(crate) completed_tasks: Vec<TaskId>,
    pub(crate) skipped_tasks: Vec<SkippedTask>,
    /// Tasks that matched `SkipPolicy`, skipped execution, and published
    /// default outputs.
    pub(crate) skipped_nodes: Vec<TaskId>,
    pub(crate) pruned_tasks: Vec<PrunedTask>,
    pub(crate) failures: Vec<Failure>,
    pub elapsed: Duration,
    /// Longest dependency chain weighted by actual task duration. Empty in
    /// `Fast` mode.
    pub critical_path: Vec<TaskId>,
}

impl std::fmt::Debug for RunReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunReport")
            .field("outputs", &self.output_count())
            .field("timings", &self.timings)
            .field("worker_spans", &self.worker_spans.len())
            .field("external_spans", &self.external_spans.len())
            .field("max_concurrency", &self.max_concurrency)
            .field("released_outputs", &self.released_outputs)
            .field("completed_tasks", &self.completed_tasks.len())
            .field("skipped_tasks", &self.skipped_tasks.len())
            .field("skipped_nodes", &self.skipped_nodes.len())
            .field("pruned_tasks", &self.pruned_tasks.len())
            .field("failures", &self.failures.len())
            .field("elapsed", &self.elapsed)
            .field("critical_path", &self.critical_path)
            .finish()
    }
}

impl RunReport {
    /// Construct an empty report (used for empty DAGs).
    pub fn empty() -> Self {
        RunReport {
            job_id: 0,
            outputs: OutputStore::default(),
            layout: Arc::new(OutputLayout::new(0, 0)),
            timings: Vec::new(),
            worker_spans: Vec::new(),
            external_spans: Vec::new(),
            max_concurrency: 0,
            released_outputs: 0,
            completed_tasks: Vec::new(),
            skipped_tasks: Vec::new(),
            skipped_nodes: Vec::new(),
            pruned_tasks: Vec::new(),
            failures: Vec::new(),
            elapsed: Duration::ZERO,
            critical_path: Vec::new(),
        }
    }

    /// Pool-unique identifier for the job that produced this report (`0` for
    /// [`Self::empty`]). Pass to `ComputeExecutor::take_trace_for_job` when
    /// profiling multiple concurrent jobs on one runner.
    #[inline]
    pub fn job_id(&self) -> u64 {
        self.job_id
    }

    #[inline]
    pub fn get<T: Any + Send + Sync>(&self, id: TaskId) -> Option<Arc<T>> {
        self.get_named(id, DEFAULT_OUTPUT)
    }

    /// Typed output lookup; callers should pass the handle returned by a task
    /// registration instead of a bare `TaskId`.
    #[inline]
    pub fn get_output<T: Any + Send + Sync>(&self, output: Output<T>) -> Option<Arc<T>> {
        self.get(output.task())
    }

    #[inline]
    pub fn get_named<T: Any + Send + Sync>(&self, id: TaskId, name: &str) -> Option<Arc<T>> {
        self.get_slot(self.layout.slot(id, name)?)
    }

    /// Remove a task's default output and return it without cloning when the
    /// report owns the last reference.
    #[inline]
    pub fn take<T: Any + Send + Sync + Clone>(&mut self, id: TaskId) -> Option<T> {
        self.take_named(id, DEFAULT_OUTPUT)
    }

    /// Remove a named output and return it without cloning when the report
    /// owns the last reference. Falls back to a clone if another consumer still
    /// holds the `Arc`.
    pub fn take_named<T: Any + Send + Sync + Clone>(
        &mut self,
        id: TaskId,
        name: &str,
    ) -> Option<T> {
        let slot = self.layout.slot(id, name)?;
        self.take_slot(slot)
    }

    /// Remove a typed [`Output`] and return it without cloning when the report
    /// owns the last reference.
    pub fn take_output<T: Any + Send + Sync + Clone>(&mut self, output: Output<T>) -> Option<T> {
        self.take_named(output.task(), DEFAULT_OUTPUT)
    }

    /// Moving form of [`Self::get_key`].
    pub fn take_key<T: Any + Send + Sync + Clone>(&mut self, key: OutputKey) -> Option<T> {
        self.take_slot(key.slot())
    }

    /// Remove a task's default output by value without requiring `Clone`.
    ///
    /// Fails without modifying the store if the output is missing, has a
    /// different type, or still has other live `Arc` readers.
    pub fn take_owned<T: Any + Send + Sync>(&mut self, id: TaskId) -> Result<T, TaskError> {
        self.take_named_owned(id, DEFAULT_OUTPUT)
    }

    /// Remove a named output by value without requiring `Clone`.
    ///
    /// Fails without modifying the store if the output is missing, has a
    /// different type, or still has other live `Arc` readers.
    pub fn take_named_owned<T: Any + Send + Sync>(
        &mut self,
        id: TaskId,
        name: &str,
    ) -> Result<T, TaskError> {
        let slot = self
            .layout
            .slot(id, name)
            .ok_or_else(|| TaskError::missing_output(id, name))?;
        self.take_slot_owned(slot, || format!("task {id} output {name:?}"))
    }

    /// Remove a typed [`Output`] by value without requiring `Clone`.
    ///
    /// Fails without modifying the store if the output is missing, has a
    /// different type, or still has other live `Arc` readers.
    pub fn take_output_owned<T: Any + Send + Sync>(
        &mut self,
        output: Output<T>,
    ) -> Result<T, TaskError> {
        self.take_named_owned(output.task(), DEFAULT_OUTPUT)
    }

    fn take_slot_owned<T: Any + Send + Sync>(
        &mut self,
        slot: OutputSlot,
        label: impl FnOnce() -> String,
    ) -> Result<T, TaskError> {
        let Some(existing) = self.outputs.get(slot) else {
            return Err(TaskError::new(format!("{} has not been produced", label())));
        };
        if !existing.as_ref().is::<T>() {
            return Err(TaskError::new(format!("{} type mismatch", label())));
        }
        if Arc::strong_count(existing) != 1 {
            return Err(TaskError::new(format!(
                "{} still has other readers, cannot take ownership",
                label()
            )));
        }
        let value = self
            .outputs
            .take(slot)
            .expect("verified present before taking");
        let value = value
            .downcast::<T>()
            .unwrap_or_else(|_| unreachable!("verified output type before taking"));
        match Arc::try_unwrap(value) {
            Ok(unwrapped) => Ok(unwrapped),
            Err(arc) => {
                self.outputs.set(slot, arc);
                Err(TaskError::new(format!(
                    "{} still has other readers, cannot take ownership",
                    label()
                )))
            }
        }
    }

    fn take_slot<T: Any + Send + Sync + Clone>(&mut self, slot: OutputSlot) -> Option<T> {
        let existing = self.outputs.get(slot)?;
        if !existing.as_ref().is::<T>() {
            return None;
        }
        let output = self.outputs.take(slot)?;
        match output.downcast::<T>() {
            Ok(arc) => match Arc::try_unwrap(arc) {
                Ok(value) => Some(value),
                Err(arc) => Some((*arc).clone()),
            },
            Err(_) => unreachable!("verified output type before taking"),
        }
    }

    /// Read a compile-time resolved output location. This is the no-string
    /// path for callers that cache the handle at graph build time.
    #[inline]
    pub fn get_key<T: Any + Send + Sync>(&self, key: OutputKey) -> Option<Arc<T>> {
        self.get_slot(key.slot())
    }

    /// Hot path: read directly by registration-time [`OutputId`], avoiding string lookup.
    #[inline]
    pub fn get_id<T: Any + Send + Sync>(&self, id: OutputId) -> Option<Arc<T>> {
        self.get_slot(self.layout.slot_for_id(id)?)
    }

    /// Strongly-typed hot path: read directly by [`TypedOutput`], avoiding string lookup.
    #[inline]
    pub fn get_typed<T: Any + Send + Sync>(&self, output: TypedOutput<T>) -> Option<Arc<T>> {
        self.get_id(output.id())
    }

    /// Moving form of [`Self::get_id`].
    #[inline]
    pub fn take_id<T: Any + Send + Sync + Clone>(&mut self, id: OutputId) -> Option<T> {
        let slot = self.layout.slot_for_id(id)?;
        self.take_slot(slot)
    }

    /// Moving form of [`Self::get_typed`].
    #[inline]
    pub fn take_typed<T: Any + Send + Sync + Clone>(
        &mut self,
        output: TypedOutput<T>,
    ) -> Option<T> {
        self.take_id(output.id())
    }

    /// Remove a resolved [`OutputKey`] by value without requiring `Clone`.
    pub fn take_key_owned<T: Any + Send + Sync>(&mut self, key: OutputKey) -> Result<T, TaskError> {
        self.take_slot_owned(key.slot(), || "resolved task output".to_string())
    }

    /// Remove an [`OutputId`] by value without requiring `Clone`.
    pub fn take_id_owned<T: Any + Send + Sync>(&mut self, id: OutputId) -> Result<T, TaskError> {
        let slot = self
            .layout
            .slot_for_id(id)
            .ok_or_else(|| TaskError::new(format!("unknown output id {id}")))?;
        self.take_slot_owned(slot, || format!("output id {id}"))
    }

    /// Remove a strongly-typed [`TypedOutput`] by value without requiring `Clone`.
    pub fn take_typed_owned<T: Any + Send + Sync>(
        &mut self,
        output: TypedOutput<T>,
    ) -> Result<T, TaskError> {
        self.take_id_owned(output.id())
    }

    #[inline]
    fn get_slot<T: Any + Send + Sync>(&self, slot: OutputSlot) -> Option<Arc<T>> {
        let existing = self.outputs.get(slot)?;
        if !existing.as_ref().is::<T>() {
            return None;
        }
        Arc::clone(existing).downcast::<T>().ok()
    }

    pub fn contains(&self, id: TaskId) -> bool {
        self.contains_named(id, DEFAULT_OUTPUT)
    }

    #[inline]
    pub fn contains_output<T>(&self, output: Output<T>) -> bool {
        self.contains(output.task())
    }

    pub fn contains_named(&self, id: TaskId, name: &str) -> bool {
        self.layout
            .slot(id, name)
            .is_some_and(|slot| self.outputs.get(slot).is_some())
    }

    #[inline]
    pub fn contains_key(&self, key: OutputKey) -> bool {
        self.outputs.get(key.slot()).is_some()
    }

    #[inline]
    pub fn contains_id(&self, id: OutputId) -> bool {
        self.layout
            .slot_for_id(id)
            .is_some_and(|slot| self.outputs.get(slot).is_some())
    }

    #[inline]
    pub fn contains_typed<T>(&self, output: TypedOutput<T>) -> bool {
        self.contains_id(output.id())
    }

    /// Per-task timings (populated only in `Profiled` mode with `collect_timings == true`).
    #[inline]
    pub fn timings(&self) -> &[TaskTiming] {
        &self.timings
    }

    /// Observed worker scheduler phase spans (populated only when traced with
    /// `collect_worker_trace == true`).
    #[inline]
    pub fn worker_spans(&self) -> &[WorkerSpan] {
        &self.worker_spans
    }

    /// Observed external device/IO node spans (populated only in `Profiled`
    /// mode with `collect_timings == true`).
    #[inline]
    pub fn external_spans(&self) -> &[ExternalSpan] {
        &self.external_spans
    }

    /// Longest duration-weighted dependency chain (populated only in `Profiled`
    /// mode with `collect_timings == true`).
    pub fn critical_path(&self) -> &[TaskId] {
        &self.critical_path
    }

    /// Wall-clock duration of the run.
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    /// Peak concurrent CPU worker tasks observed during the run.
    pub fn max_concurrency(&self) -> usize {
        self.max_concurrency
    }

    /// Number of outputs released early during the run.
    pub fn released_outputs(&self) -> usize {
        self.released_outputs
    }

    /// Tasks that actually completed (independent of retained outputs).
    pub fn completed(&self) -> impl Iterator<Item = TaskId> + '_ {
        self.completed_tasks.iter().copied()
    }

    pub fn completed_tasks(&self) -> &[TaskId] {
        &self.completed_tasks
    }

    pub fn skipped(&self) -> &[SkippedTask] {
        &self.skipped_tasks
    }

    /// Tasks that matched `SkipPolicy`: body not run, default outputs published.
    pub fn skipped_nodes(&self) -> &[TaskId] {
        &self.skipped_nodes
    }

    pub fn skipped_node_count(&self) -> usize {
        self.skipped_nodes.len()
    }

    pub fn pruned(&self) -> &[PrunedTask] {
        &self.pruned_tasks
    }

    /// Recorded task failures (`BranchSkip` may collect multiple; `AbortRun` at most one).
    pub fn failures(&self) -> &[Failure] {
        &self.failures
    }

    pub fn has_failures(&self) -> bool {
        !self.failures.is_empty()
    }

    /// Number of retained outputs (leaf tasks, explicit retain, or unconsumed finals).
    pub fn output_count(&self) -> usize {
        self.outputs.defaults.iter().filter(|v| v.is_some()).count()
            + self.outputs.named.iter().filter(|v| v.is_some()).count()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunError {
    TaskFailed {
        failure: Failure,
        skipped: Vec<TaskId>,
    },
    /// A registered output was not retained in the report.
    MissingOutput { task: TaskId },
    /// Scheduler internal lock poisoned.
    Poisoned,
    /// The worker pool is shutting down and cannot accept or continue this run.
    Shutdown,
    /// Waiting for job completion exceeded `wait_timeout`.
    TimedOut { waited: Duration },
    /// All workers exited (panic/shutdown), so the job cannot complete.
    WorkerDied { live: usize },
    /// A previous timed-out/aborted job still has workers holding a lease, or
    /// the runner's bounded admission queue is full (note: during
    /// `drain_workers`, callers wait in `pending` until `TimedOut` unless
    /// `pending` is full).
    Busy { active_workers: usize },
    /// A job requested an admission resource that is not configured (capacity
    /// `0`) or exceeds the runner's total capacity.
    ResourceQuotaExceeded {
        resource: String,
        requested: u64,
        capacity: u64,
    },
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunError::TaskFailed { failure, skipped } => write!(
                f,
                "task {} ({}) failed: {}; skipped {:?}",
                failure.id, failure.name, failure.message, skipped
            ),
            RunError::MissingOutput { task } => write!(f, "output for task {task} is missing"),
            RunError::Poisoned => write!(f, "scheduler internal lock poisoned"),
            RunError::Shutdown => write!(f, "scheduler worker pool is shutting down"),
            RunError::TimedOut { waited } => write!(
                f,
                "timed out waiting for job completion after {:.3}s",
                waited.as_secs_f64()
            ),
            RunError::WorkerDied { live } => write!(
                f,
                "all scheduler workers exited ({live} live); job cannot complete"
            ),
            RunError::Busy { active_workers } => write!(
                f,
                "runner busy ({active_workers} active job/worker lease(s)); retry later or increase admission limits"
            ),
            RunError::ResourceQuotaExceeded {
                resource,
                requested,
                capacity,
            } => write!(
                f,
                "admission resource '{resource}' request ({requested}) exceeds capacity ({capacity})"
            ),
        }
    }
}

impl std::error::Error for RunError {}

impl RunError {
    #[cold]
    pub fn failed_task(&self) -> Option<TaskId> {
        match self {
            RunError::TaskFailed { failure, .. } => Some(failure.id),
            RunError::MissingOutput { task } => Some(*task),
            RunError::Poisoned
            | RunError::Shutdown
            | RunError::TimedOut { .. }
            | RunError::WorkerDied { .. }
            | RunError::Busy { .. }
            | RunError::ResourceQuotaExceeded { .. } => None,
        }
    }
}
