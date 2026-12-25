//! Unified DAG runner executing CPU tasks, data-plane compute shards, and
//! heterogeneous external device/IO nodes without blocking CPU workers.
//!
//! Multiple concurrent jobs share one persistent worker pool through a
//! work-conserving pull-based `PoolIndex` over per-job ready queues. There is
//! no round-robin or time-slicing: idle workers pull the highest-ranked ready
//! job, and active workers switch only when a strictly higher-ranked job is
//! ready, the current job runs out of ready tasks, the job is cancelled,
//! `pool_cancel` or `draining` is set, or shared compute work needs preemption.

use std::any::Any;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use shardag_graph::{
    AlignedAtomicU64, Dag, DeviceClass, EventStore, OutputSlot, OutputStore, PREEMPT_BIT_CANCELLED,
    PREEMPT_BIT_SHUTDOWN, PREEMPT_BIT_TIMED_OUT, PREEMPT_SCORE_SHIFT, PruneReason, ResourceId,
    TaskContext, TaskContinuation, TaskError, TaskId, TaskOutput, TaskOutputs, TaskResult,
    pack_preempt_score, pack_preempt_top_score, validate_and_record_outputs_ref,
};
use shardag_plan::{CompiledDag, CompiledPlan};

use crate::compute::{ComputeExecutor, HelpOutcome, TaskTraceGuard};
use crate::hetero::{
    CompletionSink, ExternalBackend, ExternalResult, ExternalRouter, ExternalSubmission,
    next_external_request_id,
};
use crate::report::{
    ExternalSpan, Failure, PrunedTask, RunError, RunReport, SkipReason, SkippedTask, TaskTiming,
    WorkerPhase, WorkerSpan,
};

type PoolSpanBuffer = Mutex<Vec<(Instant, Instant, WorkerPhase)>>;

const MAX_SCRATCH_TASKS: usize = 4096;
const MAX_SCRATCH_RESOURCES: usize = 512;
const MAX_SCRATCH_BUCKET_CAP: usize = 256;
const MAX_SCRATCH_EXTERNAL: usize = 256;
const MAX_HINT_ENTRIES: usize = 64;
const NO_DEADLINE_NS: u64 = u64::MAX;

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

/// Pool-wide admission configuration for concurrent jobs and generic
/// caller-defined resource quotas (for example `"ram_mb"`, `"vram_mb"`,
/// `"disk_gb"`, or any custom quota key).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionConfig {
    /// Maximum number of admitted jobs resident simultaneously (including jobs
    /// awaiting external I/O and retiring jobs whose workers still hold leases).
    /// Defaults to `std::thread::available_parallelism()` (fallback `1`).
    pub max_concurrent_jobs: usize,
    /// Maximum number of callers waiting in the bounded admission queue.
    /// Defaults to `4 * max_concurrent_jobs`. Set to `0` for fail-fast
    /// [`RunError::Busy`].
    pub max_pending_jobs: usize,
    /// Generic caller-defined resource capacities keyed by resource name.
    /// Empty by default (only `max_concurrent_jobs` is enforced).
    pub resources: BTreeMap<String, u64>,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self::new(cores)
    }
}

impl AdmissionConfig {
    /// Create an admission config with `max_concurrent_jobs` and a bounded
    /// wait queue sized to `4 * max_concurrent_jobs`.
    pub fn new(max_concurrent_jobs: usize) -> Self {
        Self {
            max_concurrent_jobs,
            max_pending_jobs: max_concurrent_jobs.saturating_mul(4),
            resources: BTreeMap::new(),
        }
    }

    /// Strict fail-fast single-flight configuration (`max_concurrent_jobs = 1`,
    /// `max_pending_jobs = 0`).
    pub fn single_flight() -> Self {
        Self {
            max_concurrent_jobs: 1,
            max_pending_jobs: 0,
            resources: BTreeMap::new(),
        }
    }

    pub fn with_max_concurrent_jobs(mut self, max_concurrent_jobs: usize) -> Self {
        self.max_concurrent_jobs = max_concurrent_jobs;
        self
    }

    pub fn with_max_pending_jobs(mut self, max_pending_jobs: usize) -> Self {
        self.max_pending_jobs = max_pending_jobs;
        self
    }

    /// Declare or override the pool-wide capacity of a custom admission resource.
    pub fn with_resource(mut self, name: impl Into<String>, capacity: u64) -> Self {
        self.resources.insert(name.into(), capacity);
        self
    }

    /// Declare or override multiple custom admission resource capacities.
    pub fn with_resources<I, K>(mut self, items: I) -> Self
    where
        I: IntoIterator<Item = (K, u64)>,
        K: Into<String>,
    {
        for (name, capacity) in items {
            self.resources.insert(name.into(), capacity);
        }
        self
    }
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
    /// Coarse pool-level scheduling tier combined with per-task priority as
    /// `(tier, task_prio)` so strictly higher-ranked *other* jobs preempt
    /// lower-ranked jobs across `work_job` and [`TaskContext::preempt_reason`].
    /// Defaults to `0`.
    pub admission_priority: u8,
    /// Generic admission resource demands checked and reserved before `Job::new`.
    /// Empty by default (zero heap allocation).
    pub resource_demand: BTreeMap<String, u64>,
}

impl RunOptions {
    /// Create options carrying `env` with `collect_timings` enabled by default
    /// (unlike `RunOptions::default()`, which disables timings).
    pub fn with_env(env: Arc<dyn Any + Send + Sync>) -> Self {
        RunOptions {
            collect_timings: true,
            collect_worker_trace: false,
            failure_policy: FailurePolicy::AbortRun,
            env: Some(env),
            order_shim: None,
            admission_priority: 0,
            resource_demand: BTreeMap::new(),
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
            admission_priority: 0,
            resource_demand: BTreeMap::new(),
        }
    }

    pub fn with_failure_policy(mut self, policy: FailurePolicy) -> Self {
        self.failure_policy = policy;
        self
    }

    /// Set the coarse pool-level scheduling tier (higher values win).
    pub fn with_admission_priority(mut self, tier: u8) -> Self {
        self.admission_priority = tier;
        self
    }

    /// Request `amount` units of a custom admission resource declared in
    /// [`AdmissionConfig::resources`].
    pub fn with_resource(mut self, name: impl Into<String>, amount: u64) -> Self {
        self.resource_demand.insert(name.into(), amount);
        self
    }

    /// Request multiple custom admission resources declared in
    /// [`AdmissionConfig::resources`].
    pub fn with_resources<I, K>(mut self, items: I) -> Self
    where
        I: IntoIterator<Item = (K, u64)>,
        K: Into<String>,
    {
        for (name, amount) in items {
            self.resource_demand.insert(name.into(), amount);
        }
        self
    }
}

#[repr(align(64))]
struct Padded<T>(T);

impl<T> std::ops::Deref for Padded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

#[inline]
fn pack_score(tier: u8, prio: u8) -> u32 {
    pack_preempt_score(tier, prio)
}

#[inline]
fn pack_top_score(tier: u8, prio: u8, job_id: u64) -> u64 {
    pack_preempt_top_score(tier, prio, job_id)
}

#[inline]
fn instant_to_epoch_ns(epoch: Instant, ts: Instant) -> u64 {
    ts.saturating_duration_since(epoch)
        .as_nanos()
        .min((NO_DEADLINE_NS - 1) as u128) as u64
}

struct ComputeAttachment {
    executor: Arc<ComputeExecutor>,
    wake_hook_id: u64,
    preempt_id: u64,
    preempt_detached: bool,
}

impl Drop for ComputeAttachment {
    fn drop(&mut self) {
        self.executor.unregister_wake_hook(self.wake_hook_id);
        if !self.preempt_detached {
            self.executor.unregister_preempt_target(self.preempt_id);
        }
    }
}

struct SlotNotifyGuard<'a> {
    shared: &'a PoolShared,
    wake_adm: bool,
    wake_leases: bool,
}

impl Drop for SlotNotifyGuard<'_> {
    fn drop(&mut self) {
        if self.wake_adm {
            self.shared.admission_cv.notify_all();
        }
        if self.wake_leases {
            self.shared.leases_cv.notify_all();
        }
    }
}

pub struct DagRunner {
    workers: usize,
    mode: DagRunnerMode,
    admission_config: AdmissionConfig,
    admission_resource_index: HashMap<String, usize>,
    admission_capacities: Vec<u64>,
    shared: Arc<PoolShared>,
    handles: Mutex<Vec<std::thread::JoinHandle<()>>>,
    compute_attachment: Mutex<Option<ComputeAttachment>>,
    scratches: Mutex<Vec<RuntimeScratch>>,
    empty_events: Arc<Mutex<EventStore>>,
    empty_event_emits: Arc<Vec<Vec<(String, String)>>>,
}

struct PriorityHintEntry {
    plan: Weak<CompiledPlan>,
    values: Arc<Vec<u8>>,
    last_used: u64,
}

struct PriorityHintCache {
    entries: HashMap<usize, PriorityHintEntry>,
    tick: u64,
    max_entries: usize,
}

impl PriorityHintCache {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            tick: 0,
            max_entries: max_entries.max(1),
        }
    }

    fn get(&mut self, plan: &Arc<CompiledPlan>) -> Option<Arc<Vec<u8>>> {
        let key = Arc::as_ptr(plan) as usize;
        let tick = {
            self.tick = self.tick.wrapping_add(1);
            self.tick
        };
        let remove = match self.entries.get_mut(&key) {
            Some(entry) => {
                if let Some(existing) = entry.plan.upgrade()
                    && Arc::ptr_eq(&existing, plan)
                {
                    entry.last_used = tick;
                    return Some(Arc::clone(&entry.values));
                }
                true
            }
            None => false,
        };
        if remove {
            self.entries.remove(&key);
        }
        None
    }

    fn insert(&mut self, plan: Arc<CompiledPlan>, values: Arc<Vec<u8>>) {
        let key = Arc::as_ptr(&plan) as usize;
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.plan = Arc::downgrade(&plan);
            entry.values = values;
            entry.last_used = tick;
            return;
        }
        if self.entries.len() >= self.max_entries {
            self.entries
                .retain(|_, entry| entry.plan.strong_count() > 0);
        }
        if self.entries.len() >= self.max_entries
            && let Some((&evict_key, _)) =
                self.entries.iter().min_by_key(|(_, entry)| entry.last_used)
        {
            self.entries.remove(&evict_key);
        }
        self.entries.insert(
            key,
            PriorityHintEntry {
                plan: Arc::downgrade(&plan),
                values,
                last_used: tick,
            },
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PoolKey {
    tier: Reverse<u8>,
    prio: Reverse<u8>,
    ready_seq: u64,
    slot: usize,
}

impl PoolKey {
    #[inline]
    fn new(tier: u8, prio: u8, ready_seq: u64, slot: usize) -> Self {
        Self {
            tier: Reverse(tier),
            prio: Reverse(prio),
            ready_seq,
            slot,
        }
    }
}

enum SlotEntry {
    /// Reserved by admission while the caller constructs `Job` outside locks.
    Reserved { job_id: u64, claim: Vec<u64> },
    /// Active (or sealed/retiring) job occupying the slot until
    /// `active_leases == 0 && (caller_done || retiring)`.
    Active(JobSlot),
}

struct JobSlot {
    job_id: u64,
    job: Arc<Job>,
    tier: u8,
    ready_seq: u64,
    ready_key: Option<PoolKey>,
    published_dl: Option<Instant>,
    active_leases: usize,
    /// True once terminal (or retiring): no new worker/external leases granted.
    sealed: bool,
    /// True once caller timed out or runner shut down.
    retiring: bool,
    /// True once caller finished observing completion / collecting report.
    caller_done: bool,
    claim: Vec<u64>,
}

struct PendingWaiter {
    id: u64,
    claim: Vec<u64>,
}

struct AdmissionState {
    max_concurrent_jobs: usize,
    max_pending_jobs: usize,
    resource_names: Vec<String>,
    capacities: Vec<u64>,
    used: Vec<u64>,
    active_jobs: usize,
    next_waiter_id: u64,
    pending: VecDeque<PendingWaiter>,
    /// Pre-granted slot reservations keyed by waiter id.
    granted: HashMap<u64, (usize, u64)>,
}

impl AdmissionState {
    fn from_config(config: &AdmissionConfig) -> Self {
        let mut resource_names = Vec::with_capacity(config.resources.len());
        let mut capacities = Vec::with_capacity(config.resources.len());
        for (name, &cap) in &config.resources {
            resource_names.push(name.clone());
            capacities.push(cap);
        }
        let used = vec![0u64; capacities.len()];
        Self {
            max_concurrent_jobs: config.max_concurrent_jobs,
            max_pending_jobs: config.max_pending_jobs,
            resource_names,
            capacities,
            used,
            active_jobs: 0,
            next_waiter_id: 1,
            pending: VecDeque::new(),
            granted: HashMap::new(),
        }
    }

    #[inline]
    fn claim_fits(&self, claim: &[u64]) -> bool {
        if claim.is_empty() {
            return true;
        }
        for (r, &req) in claim.iter().enumerate() {
            if req > 0 && req > self.capacities[r].saturating_sub(self.used[r]) {
                return false;
            }
        }
        true
    }

    fn can_admit_claim(&self, claim: &[u64], draining: bool, shutdown: bool) -> bool {
        if shutdown || draining || self.active_jobs >= self.max_concurrent_jobs {
            return false;
        }
        if !self.claim_fits(claim) {
            return false;
        }
        if self.pending.is_empty() {
            return true;
        }
        if self.capacities.is_empty() {
            return false;
        }
        let mut stack_contested = [false; 16];
        let mut heap_contested = Vec::new();
        let contested: &mut [bool] = if self.capacities.len() <= stack_contested.len() {
            &mut stack_contested[..self.capacities.len()]
        } else {
            heap_contested.resize(self.capacities.len(), false);
            &mut heap_contested
        };
        for earlier in &self.pending {
            if !self.step_contested(&earlier.claim, contested) {
                return false;
            }
        }
        claim
            .iter()
            .enumerate()
            .all(|(r, &req)| req == 0 || !contested[r])
    }

    #[inline]
    fn step_contested(&self, earlier_claim: &[u64], contested: &mut [bool]) -> bool {
        if earlier_claim.is_empty() {
            return false;
        }
        let mut blocked = false;
        for r in 0..self.capacities.len() {
            let ereq = earlier_claim[r];
            if ereq > 0 && (contested[r] || ereq > self.capacities[r].saturating_sub(self.used[r]))
            {
                blocked = true;
                break;
            }
        }
        if !blocked {
            return false;
        }
        for r in 0..self.capacities.len() {
            if earlier_claim[r] > 0 {
                contested[r] = true;
            }
        }
        true
    }

    #[inline]
    fn reserve_resources(&mut self, claim: &[u64]) {
        self.active_jobs += 1;
        for (r, &req) in claim.iter().enumerate() {
            if req > 0 {
                self.used[r] = self.used[r].saturating_add(req);
            }
        }
    }

    #[inline]
    fn release_resources(&mut self, claim: &[u64]) {
        self.active_jobs = self.active_jobs.saturating_sub(1);
        for (r, &req) in claim.iter().enumerate() {
            if req > 0 {
                self.used[r] = self.used[r].saturating_sub(req);
            }
        }
    }
}

struct ExclusivePoolTrace {
    epoch: u64,
    buffers: Vec<PoolSpanBuffer>,
}

struct PoolIndex {
    shutdown: bool,
    drain_count: usize,
    next_job_id: u64,
    next_ready_seq: u64,
    next_trace_epoch: u64,
    slots: Vec<Option<SlotEntry>>,
    free_slots: Vec<usize>,
    ready_jobs: BTreeSet<PoolKey>,
    deadlines: BTreeSet<(Instant, usize, u64)>,
    total_leases: usize,
    pool_waiters: usize,
    active_trace_jobs: usize,
    exclusive_trace_owner: Option<u64>,
    admission: AdmissionState,
}

impl PoolIndex {
    fn new(config: &AdmissionConfig) -> Self {
        let cap = config.max_concurrent_jobs;
        let mut slots = Vec::with_capacity(cap);
        slots.resize_with(cap, || None);
        let free_slots = (0..cap).rev().collect();
        Self {
            shutdown: false,
            drain_count: 0,
            next_job_id: 1,
            next_ready_seq: 1,
            next_trace_epoch: 1,
            slots,
            free_slots,
            ready_jobs: BTreeSet::new(),
            deadlines: BTreeSet::new(),
            total_leases: 0,
            pool_waiters: 0,
            active_trace_jobs: 0,
            exclusive_trace_owner: None,
            admission: AdmissionState::from_config(config),
        }
    }

    #[inline]
    fn is_draining(&self) -> bool {
        self.drain_count > 0
    }

    #[inline]
    fn alloc_slot(&mut self, claim: Vec<u64>) -> (usize, u64) {
        let slot = self
            .free_slots
            .pop()
            .expect("active_jobs < max_concurrent_jobs implies free slot");
        let job_id = self.next_job_id;
        self.next_job_id = self.next_job_id.wrapping_add(1).max(1);
        self.admission.reserve_resources(&claim);
        self.slots[slot] = Some(SlotEntry::Reserved { job_id, claim });
        (slot, job_id)
    }

    fn admit_next_waiters(&mut self) -> bool {
        if self.shutdown
            || self.is_draining()
            || self.admission.active_jobs >= self.admission.max_concurrent_jobs
            || self.admission.pending.is_empty()
        {
            return false;
        }
        let dim = self.admission.capacities.len();
        let mut stack_contested = [false; 16];
        let mut heap_contested = Vec::new();
        let contested: &mut [bool] = if dim <= stack_contested.len() {
            &mut stack_contested[..dim]
        } else {
            heap_contested.resize(dim, false);
            &mut heap_contested
        };
        let mut granted_any = false;
        let mut pos = 0;
        while pos < self.admission.pending.len() {
            if self.admission.active_jobs >= self.admission.max_concurrent_jobs {
                break;
            }
            let fits_now = self
                .admission
                .claim_fits(&self.admission.pending[pos].claim);
            let conflicts_contested = !self.admission.pending[pos].claim.is_empty()
                && self.admission.pending[pos]
                    .claim
                    .iter()
                    .enumerate()
                    .any(|(r, &req)| req > 0 && contested[r]);
            if fits_now && !conflicts_contested {
                let waiter = self
                    .admission
                    .pending
                    .remove(pos)
                    .expect("pos within bounds");
                let (slot, job_id) = self.alloc_slot(waiter.claim);
                self.admission.granted.insert(waiter.id, (slot, job_id));
                granted_any = true;
                continue;
            }
            if dim == 0 {
                break;
            }
            if !self
                .admission
                .step_contested(&self.admission.pending[pos].claim, contested)
            {
                break;
            }
            pos += 1;
        }
        granted_any
    }

    fn sync_top_score(&self, top_score: &AlignedAtomicU64) {
        let packed = self
            .ready_jobs
            .iter()
            .find_map(
                |key| match self.slots.get(key.slot).and_then(Option::as_ref) {
                    Some(SlotEntry::Active(slot)) if !slot.sealed && !slot.retiring => {
                        Some(pack_top_score(key.tier.0, key.prio.0, slot.job_id))
                    }
                    _ => None,
                },
            )
            .unwrap_or(0);
        if top_score.load(Ordering::Relaxed) != packed {
            top_score.store(packed, Ordering::Release);
        }
    }

    fn is_live_deadline(&self, dl: Instant, slot_idx: usize, job_id: u64) -> bool {
        matches!(
            self.slots.get(slot_idx).and_then(Option::as_ref),
            Some(SlotEntry::Active(slot))
                if slot.job_id == job_id
                    && !slot.sealed
                    && !slot.retiring
                    && slot.published_dl == Some(dl)
        )
    }

    fn peek_live_deadline(&mut self) -> Option<Instant> {
        while let Some(&(dl, slot_idx, job_id)) = self.deadlines.first() {
            if self.is_live_deadline(dl, slot_idx, job_id) {
                return Some(dl);
            }
            self.deadlines.pop_first();
        }
        None
    }

    fn sync_earliest_deadline(
        &mut self,
        epoch: Instant,
        earliest_ns: &AtomicU64,
    ) -> Option<Instant> {
        let dl = self.peek_live_deadline();
        let ns = dl
            .map(|ts| instant_to_epoch_ns(epoch, ts))
            .unwrap_or(NO_DEADLINE_NS);
        if earliest_ns.load(Ordering::Relaxed) != ns {
            earliest_ns.store(ns, Ordering::Release);
        }
        dl
    }

    fn free_slot(
        &mut self,
        slot_idx: usize,
        shared: &PoolShared,
    ) -> (
        bool,
        bool,
        Option<Arc<Job>>,
        Option<Arc<ExclusivePoolTrace>>,
    ) {
        let Some(entry) = self.slots[slot_idx].take() else {
            return (false, false, None, None);
        };
        let mut removed_dl = false;
        let (job_id, claim, dropped_job) = match entry {
            SlotEntry::Reserved { job_id, claim, .. } => (job_id, claim, None),
            SlotEntry::Active(slot) => {
                if let Some(key) = slot.ready_key {
                    self.ready_jobs.remove(&key);
                    self.sync_top_score(&shared.top_score);
                }
                if let Some(dl) = slot.published_dl {
                    self.deadlines.remove(&(dl, slot_idx, slot.job_id));
                    removed_dl = true;
                }
                if !slot.job.worker_spans.is_empty() {
                    self.active_trace_jobs = self.active_trace_jobs.saturating_sub(1);
                    shared
                        .active_trace_jobs
                        .0
                        .store(self.active_trace_jobs, Ordering::Release);
                }
                (slot.job_id, slot.claim, Some(slot.job))
            }
        };
        // Return `Arc<Job>` and `Arc<ExclusivePoolTrace>` so callers drop them
        // outside `shared.index` (avoiding self-deadlock and lock-poison slot leaks).
        let dropped_trace = if self.exclusive_trace_owner == Some(job_id) {
            self.exclusive_trace_owner = None;
            shared.trace_epoch.store(0, Ordering::Release);
            shared
                .exclusive_trace
                .write()
                .unwrap_or_else(recover_poisoned)
                .take()
        } else {
            None
        };
        self.admission.release_resources(&claim);
        self.free_slots.push(slot_idx);
        let granted = self.admit_next_waiters();
        let wake_leases = self.total_leases == 0 || self.admission.active_jobs == 0;
        if removed_dl {
            let _ = self.sync_earliest_deadline(shared.pool_epoch, &shared.earliest_deadline_ns);
        }
        (granted, wake_leases, dropped_job, dropped_trace)
    }

    fn disable_exclusive_trace(
        &mut self,
        shared: &PoolShared,
    ) -> (
        Option<Arc<ExclusivePoolTrace>>,
        Vec<Option<Arc<ExclusivePoolTrace>>>,
    ) {
        if self.exclusive_trace_owner.take().is_some() {
            shared.trace_epoch.store(0, Ordering::Release);
            let old_trace = shared
                .exclusive_trace
                .write()
                .unwrap_or_else(recover_poisoned)
                .take();
            let mut old_job_traces = Vec::new();
            for entry in self.slots.iter().flatten() {
                if let SlotEntry::Active(slot) = entry {
                    let prev = lock(&slot.job.pool_spans).take();
                    if prev.is_some() {
                        old_job_traces.push(prev);
                    }
                }
            }
            (old_trace, old_job_traces)
        } else {
            (None, Vec::new())
        }
    }
}

struct PoolShared {
    index: Mutex<PoolIndex>,
    /// Worker wakeup condvar paired with `index`.
    cv: Condvar,
    /// Admission queue wakeup condvar paired with `index`.
    admission_cv: Condvar,
    /// Lease/drain wakeup condvar paired with `index`.
    leases_cv: Condvar,
    /// Fixed monotonic reference for packing `earliest_deadline_ns`.
    pool_epoch: Instant,
    /// Packed `(((1 << 16) | (tier << 8) | prio) << 47) | job_tag` for
    /// `ready_jobs.first()`, or `0` if empty. Cache-line aligned inside `Arc`.
    top_score: Arc<AlignedAtomicU64>,
    /// Earliest live external deadline relative to `pool_epoch`, or `u64::MAX`.
    earliest_deadline_ns: Padded<AtomicU64>,
    /// Mirror of `index.pool_waiters` for fast lock-free checks.
    pool_waiters: Padded<AtomicUsize>,
    /// Mirror of `index.active_trace_jobs` so concurrent profiled runs still
    /// capture `WorkerPhase::Lease` spans after exclusive trace is disabled.
    active_trace_jobs: Padded<AtomicUsize>,
    /// Fast flag avoiding `compute.read()` when no compute executor is attached.
    has_compute: Padded<AtomicBool>,
    /// Monotonic generation bumped after `compute`, `wake_hook`, and `preempt`
    /// are all installed so workers cache `Option<Arc<ComputeExecutor>>`.
    compute_gen: Padded<AtomicU64>,
    /// Mirror of `index.drain_count > 0` for fast checks inside `work_job`.
    draining: Padded<AtomicBool>,
    /// Unified CPU plane: optional lane-only [`ComputeExecutor`] whose shards
    /// are executed by idle DAG workers.
    compute: RwLock<Option<Arc<ComputeExecutor>>>,
    /// Optional router dispatching heterogeneous external nodes.
    external_router: RwLock<Option<Arc<ExternalRouter>>>,
    /// Previous `Profiled` runs' weighted bottom-level priority hints keyed by
    /// weak `CompiledPlan` identity.
    hints: Mutex<PriorityHintCache>,
    /// Non-zero monotonic epoch while exactly one `Profiled` job owns pool tracing.
    trace_epoch: Padded<AtomicU64>,
    /// Isolated per-epoch pool-level trace buffers (never reused across jobs).
    exclusive_trace: RwLock<Option<Arc<ExclusivePoolTrace>>>,
    /// Number of live worker threads (decremented on exit or unwind).
    live: Padded<AtomicUsize>,
    /// Set on `DagRunner::drop`; stops all workers and cancels all live jobs.
    pool_cancel: Padded<AtomicBool>,
    /// Set while a compute dispatch is waiting for helpers.
    preempt: Arc<AtomicBool>,
    /// Fault injection flag for liveness tests.
    #[cfg(any(test, feature = "test-hooks"))]
    fault: AtomicBool,
    /// Test hook invoked after `job.finish()` and before releasing a job lease.
    #[cfg(any(test, feature = "test-hooks"))]
    lease_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    #[cfg(any(test, feature = "test-hooks"))]
    lease_hook_set: AtomicBool,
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

impl RuntimeScratch {
    fn is_within_limits(&self) -> bool {
        self.indegree.capacity() <= MAX_SCRATCH_TASKS
            && self.state.capacity() <= MAX_SCRATCH_TASKS
            && self.continuations.capacity() <= MAX_SCRATCH_TASKS
            && self.default_consumer_counts.capacity() <= MAX_SCRATCH_TASKS
            && self.named_consumer_counts.capacity() <= MAX_SCRATCH_TASKS * 2
            && self.blocked.capacity() <= MAX_SCRATCH_RESOURCES
            && self.resource_owner.capacity() <= MAX_SCRATCH_RESOURCES
            && self.in_flight_external.capacity() <= MAX_SCRATCH_EXTERNAL
            && self.in_flight_by_id.capacity() <= MAX_SCRATCH_EXTERNAL * 2
            && self.free_external.capacity() <= MAX_SCRATCH_EXTERNAL
            && self.external_deadlines.capacity() <= MAX_SCRATCH_EXTERNAL * 2
            && self.cancelled_while_submitting.capacity() <= MAX_SCRATCH_EXTERNAL
    }

    fn shrink_buckets(&mut self) {
        for bucket in &mut self.ready {
            if bucket.capacity() > MAX_SCRATCH_BUCKET_CAP {
                *bucket = VecDeque::new();
            }
        }
        for list in &mut self.blocked {
            if list.capacity() > MAX_SCRATCH_BUCKET_CAP {
                *list = VecDeque::new();
            }
        }
    }
}

struct Job {
    job_id: u64,
    slot: usize,
    tier: u8,
    plan: Arc<CompiledPlan>,
    state: Mutex<Runtime>,
    outputs: Arc<RwLock<OutputStore>>,
    context: TaskContext,
    preempt_flags: Arc<std::sync::atomic::AtomicU8>,
    options: RunOptions,
    external_router: Option<Arc<ExternalRouter>>,
    compute: Option<Arc<ComputeExecutor>>,
    start: Instant,
    /// Per-worker trace buffers (avoids cross-worker mutex contention).
    worker_spans: Vec<Mutex<Vec<WorkerSpan>>>,
    /// Private pool-level parked/compute trace owned by this job while solo.
    pool_spans: Mutex<Option<Arc<ExclusivePoolTrace>>>,
    /// Actual count of outputs dropped early from `OutputStore` (avoids
    /// double-counting when a named consumer is skipped before its producer runs).
    released_outputs_dropped: AtomicUsize,
    done: (Mutex<bool>, Condvar),
}

impl Job {
    #[allow(clippy::too_many_arguments)]
    fn new(
        job_id: u64,
        slot: usize,
        plan: Arc<CompiledPlan>,
        options: RunOptions,
        owned_input: Option<Box<dyn Any + Send + Sync>>,
        profiled: bool,
        external_router: Option<Arc<ExternalRouter>>,
        compute: Option<Arc<ComputeExecutor>>,
        preempt: Arc<AtomicBool>,
        top_score: Option<Arc<AlignedAtomicU64>>,
        priority_hints: Option<Arc<Vec<u8>>>,
        empty_events: &Arc<Mutex<EventStore>>,
        empty_event_emits: &Arc<Vec<Vec<(String, String)>>>,
        scratch: Option<RuntimeScratch>,
        workers: usize,
    ) -> Self {
        let n = plan.tasks().len();
        let res_len = plan.resource_names().len();
        let tier = options.admission_priority;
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

        if continuations.len() < n {
            continuations.resize_with(n, || None);
        }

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
        let preempt_flags = Arc::new(std::sync::atomic::AtomicU8::new(0));
        let priority_preempt = top_score.map(|top| (top, tier, job_id));
        let context = TaskContext::new(
            Arc::clone(&outputs),
            events,
            Arc::clone(plan.layout()),
            Arc::clone(plan.liveness()),
            options.env.clone(),
            owned_input,
            Arc::clone(&preempt_flags),
            Some(preempt),
            priority_preempt,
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
            running_cpu: 0,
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
            outputs_cleared: false,
            published_top: None,
            published_dl: None,
            timings: Vec::with_capacity(if collect_timings { n } else { 0 }),
            order_counter: 0,
        };
        let worker_spans = if trace_workers {
            (0..workers).map(|_| Mutex::new(Vec::new())).collect()
        } else {
            Vec::new()
        };
        Job {
            job_id,
            slot,
            tier,
            outputs,
            context,
            preempt_flags,
            options,
            external_router,
            compute,
            start: Instant::now(),
            worker_spans,
            pool_spans: Mutex::new(None),
            released_outputs_dropped: AtomicUsize::new(0),
            done: (Mutex::new(false), Condvar::new()),
            state: Mutex::new(runtime),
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
    /// Non-external tasks currently executing on DAG worker threads (used for
    /// `max_concurrency` so external `prepare`/writeback cannot overcount).
    running_cpu: usize,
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
    outputs_cleared: bool,
    published_top: Option<u8>,
    published_dl: Option<Instant>,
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
        let clear_len = self.state.len().min(continuations.len());
        for slot in &mut continuations[..clear_len] {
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

fn insert_external(rt: &mut Runtime, mut entry: InFlightExternal) -> (u64, u32) {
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
    if let Some(dl) = deadline {
        rt.external_deadlines.push(Reverse((dl, request_id)));
    }
    (request_id, generation)
}

fn take_external(rt: &mut Runtime, request_id: u64, generation: u32) -> Option<InFlightExternal> {
    let std::collections::hash_map::Entry::Occupied(id_entry) =
        rt.in_flight_by_id.entry(request_id)
    else {
        return None;
    };
    let slot = *id_entry.get();
    let idx = slot as usize;
    let entry_ref = rt.in_flight_external.get(idx)?.as_ref()?;
    if entry_ref.request_id != request_id || entry_ref.generation != generation {
        return None;
    }
    id_entry.remove();
    let entry = rt.in_flight_external[idx].take()?;
    rt.free_external.push(slot);
    rt.awaiting_external = rt.awaiting_external.saturating_sub(1);
    if rt.awaiting_external == 0 {
        rt.external_deadlines.clear();
    } else if rt.external_deadlines.len() > rt.awaiting_external.saturating_mul(2).max(64) {
        let mut old = std::mem::take(&mut rt.external_deadlines);
        let mut live = BinaryHeap::with_capacity(rt.awaiting_external);
        for item in old.drain() {
            if is_live_deadline(rt, item.0.1, item.0.0) {
                live.push(item);
            }
        }
        rt.external_deadlines = live;
    }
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
            if rt.external_deadlines.len() > rt.awaiting_external.saturating_mul(2).max(16) {
                let mut old = std::mem::take(&mut rt.external_deadlines);
                let mut live = BinaryHeap::with_capacity(rt.awaiting_external);
                for item in old.drain() {
                    if is_live_deadline(rt, item.0.1, item.0.0) {
                        live.push(item);
                    }
                }
                rt.external_deadlines = live;
            }
            return Some(dl);
        }
        rt.external_deadlines.pop();
    }
    None
}

impl DagRunner {
    /// Create a persistent worker pool using [`DagRunnerMode::Fast`] and
    /// default [`AdmissionConfig`] (`max_concurrent_jobs = CPU cores`).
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

    /// Create a runner with an explicit [`DagRunnerMode`] and default
    /// [`AdmissionConfig`].
    pub fn with_mode(workers: usize, mode: DagRunnerMode) -> Result<Self, DagRunnerError> {
        Self::with_config(workers, mode, AdmissionConfig::default())
    }

    /// Create a runner with an explicit [`DagRunnerMode`] and pool-wide
    /// [`AdmissionConfig`] (concurrency limit, bounded wait queue, and custom
    /// admission resource quotas).
    pub fn with_config(
        workers: usize,
        mode: DagRunnerMode,
        admission: AdmissionConfig,
    ) -> Result<Self, DagRunnerError> {
        if workers == 0 {
            return Err(DagRunnerError {
                workers,
                message: "workers must be >= 1".to_string(),
            });
        }
        if admission.max_concurrent_jobs == 0 {
            return Err(DagRunnerError {
                workers,
                message: "max_concurrent_jobs must be >= 1".to_string(),
            });
        }
        let shared = Arc::new(PoolShared {
            index: Mutex::new(PoolIndex::new(&admission)),
            cv: Condvar::new(),
            admission_cv: Condvar::new(),
            leases_cv: Condvar::new(),
            pool_epoch: Instant::now(),
            top_score: Arc::new(AlignedAtomicU64::new(0)),
            earliest_deadline_ns: Padded(AtomicU64::new(NO_DEADLINE_NS)),
            pool_waiters: Padded(AtomicUsize::new(0)),
            active_trace_jobs: Padded(AtomicUsize::new(0)),
            has_compute: Padded(AtomicBool::new(false)),
            compute_gen: Padded(AtomicU64::new(0)),
            draining: Padded(AtomicBool::new(false)),
            compute: RwLock::new(None),
            external_router: RwLock::new(None),
            hints: Mutex::new(PriorityHintCache::new(MAX_HINT_ENTRIES)),
            trace_epoch: Padded(AtomicU64::new(0)),
            exclusive_trace: RwLock::new(None),
            live: Padded(AtomicUsize::new(workers)),
            pool_cancel: Padded(AtomicBool::new(false)),
            preempt: Arc::new(AtomicBool::new(false)),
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
                    shared.pool_cancel.store(true, Ordering::Release);
                    {
                        let mut index = lock(&shared.index);
                        index.shutdown = true;
                    }
                    shared.cv.notify_all();
                    shared.admission_cv.notify_all();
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
        let mut admission_resource_index = HashMap::with_capacity(admission.resources.len());
        let mut admission_capacities = Vec::with_capacity(admission.resources.len());
        for (idx, (name, &cap)) in admission.resources.iter().enumerate() {
            admission_resource_index.insert(name.clone(), idx);
            admission_capacities.push(cap);
        }
        Ok(DagRunner {
            workers,
            mode,
            admission_config: admission,
            admission_resource_index,
            admission_capacities,
            shared,
            handles: Mutex::new(handles),
            compute_attachment: Mutex::new(None),
            scratches: Mutex::new(Vec::new()),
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

    pub fn admission_config(&self) -> &AdmissionConfig {
        &self.admission_config
    }

    pub fn max_concurrent_jobs(&self) -> usize {
        self.admission_config.max_concurrent_jobs
    }

    pub fn max_pending_jobs(&self) -> usize {
        self.admission_config.max_pending_jobs
    }

    /// Number of currently admitted jobs (including `AwaitingExternal` and
    /// retiring jobs holding worker leases).
    pub fn active_jobs(&self) -> usize {
        lock(&self.shared.index).admission.active_jobs
    }

    /// Number of callers currently waiting in the bounded admission queue.
    pub fn pending_jobs(&self) -> usize {
        lock(&self.shared.index).admission.pending.len()
    }

    /// Snapshot of currently reserved units for each configured admission resource.
    pub fn resource_usage(&self) -> BTreeMap<String, u64> {
        let index = lock(&self.shared.index);
        index
            .admission
            .resource_names
            .iter()
            .zip(index.admission.used.iter().copied())
            .map(|(name, used)| (name.clone(), used))
            .collect()
    }

    /// Attach the lane-only [`ComputeExecutor`] to this worker pool so idle
    /// DAG workers help drain unclaimed compute shards.
    ///
    /// Multiple `DagRunner` pools may attach to the same [`ComputeExecutor`]
    /// concurrently without overwriting each other's wake hooks or preemption
    /// targets. On drop (or re-attach), this runner's registrations are removed
    /// automatically.
    pub fn attach_compute_executor(&self, executor: Arc<ComputeExecutor>) {
        // Register hooks and preempt target into an RAII guard FIRST so a panic
        // cannot leak registrations or leave `shared.compute` half-wired.
        struct WakeHookGuard<'a> {
            exec: &'a ComputeExecutor,
            id: Option<u64>,
        }
        impl Drop for WakeHookGuard<'_> {
            fn drop(&mut self) {
                if let Some(id) = self.id.take() {
                    self.exec.unregister_wake_hook(id);
                }
            }
        }
        let weak_shared = Arc::downgrade(&self.shared);
        let wake_hook_id = executor.register_wake_hook(Arc::new(move || {
            let Some(shared) = weak_shared.upgrade() else {
                return;
            };
            if shared.pool_waiters.0.load(Ordering::SeqCst) > 0 {
                let index = lock(&shared.index);
                drop(index);
                shared.cv.notify_all();
            }
        }));
        let mut hook_guard = WakeHookGuard {
            exec: &executor,
            id: Some(wake_hook_id),
        };
        let preempt_id = executor.register_preempt_target(Arc::clone(&self.shared.preempt));
        hook_guard.id = None;
        drop(hook_guard);
        let new_attachment = ComputeAttachment {
            executor: Arc::clone(&executor),
            wake_hook_id,
            preempt_id,
            preempt_detached: false,
        };
        let (old_attachment, old_executor) = {
            let mut attachment = lock(&self.compute_attachment);
            let old_exec = self
                .shared
                .compute
                .write()
                .unwrap_or_else(recover_poisoned)
                .replace(Arc::clone(&executor));
            self.shared.has_compute.store(true, Ordering::Release);
            let mut old_att = attachment.replace(new_attachment);
            // Detach the previous preempt registration without clearing the flag
            // and re-sync from the newly installed executor while holding
            // `compute_attachment` so concurrent or single-threaded swaps never
            // leave `shared.preempt` stuck false or flicker `true -> false -> true`.
            if let Some(old) = old_att.as_mut() {
                old.preempt_detached = true;
                old.executor.detach_preempt_target(old.preempt_id);
            }
            executor.sync_preempt_target(preempt_id);
            // Bump after hooks and preempt target are registered so workers reload
            // only once the executor attachment is fully published. SeqCst pairs
            // with `pool_worker` reading `compute_gen` (SeqCst) after incrementing
            // `pool_waiters` (SeqCst).
            self.shared.compute_gen.0.fetch_add(1, Ordering::SeqCst);
            (old_att, old_exec)
        };
        if self.shared.pool_waiters.0.load(Ordering::SeqCst) > 0 {
            let index = lock(&self.shared.index);
            drop(index);
            self.shared.cv.notify_all();
        }
        drop(old_attachment);
        drop(old_executor);
    }

    /// Attach an [`ExternalRouter`] handling heterogeneous external DAG nodes.
    pub fn attach_external_router(&self, router: Arc<ExternalRouter>) {
        let old = self
            .shared
            .external_router
            .write()
            .unwrap_or_else(recover_poisoned)
            .replace(router);
        drop(old);
    }

    /// Register or replace the [`ExternalBackend`] for a single [`DeviceClass`].
    ///
    /// Clones the currently attached router (or creates a new one) so in-flight
    /// jobs continue seeing a consistent snapshot.
    pub fn attach_external_backend(&self, class: DeviceClass, backend: Arc<dyn ExternalBackend>) {
        let old = {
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
            slot.replace(Arc::new(router))
        };
        drop(old);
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

    /// Test hook: intentionally poison `PoolShared::index` to verify graceful
    /// recovery during shutdown.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn poison_state_for_test(&self) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = self
                .shared
                .index
                .lock()
                .expect("first lock should not be poisoned");
            panic!("poison_state_for_test: intentionally poisoning DagRunner::index");
        }));
    }

    /// Number of worker threads still alive.
    pub fn live_workers(&self) -> usize {
        self.shared.live.0.load(Ordering::Acquire)
    }

    /// Number of workers (and external callbacks) currently holding a job lease.
    pub fn active_workers(&self) -> usize {
        lock(&self.shared.index).total_leases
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
                admission_priority: 0,
                resource_demand: BTreeMap::new(),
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
                admission_priority: 0,
                resource_demand: BTreeMap::new(),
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
        let deadline = Instant::now().checked_add(DEFAULT_WAIT_TIMEOUT);
        let reservation = self.acquire_admission(
            &options.resource_demand,
            deadline,
            DEFAULT_WAIT_TIMEOUT,
            false,
        )?;
        let _guard = SlotCallerGuard {
            shared: &self.shared,
            slot: reservation.slot,
            job_id: reservation.job_id,
            active: true,
        };
        if compiled.is_empty() {
            return Ok(RunReport::empty());
        }
        let dropped_traces = {
            let mut index = lock(&self.shared.index);
            index.disable_exclusive_trace(&self.shared)
        };
        drop(dropped_traces);
        let profiled = self.mode == DagRunnerMode::Profiled;
        let router = if compiled.has_external() {
            read_external_router(&self.shared)
        } else {
            None
        };
        let compute = read_compute(&self.shared);
        let scratch = self.take_scratch();
        let job = Arc::new(Job::new(
            reservation.job_id,
            reservation.slot,
            Arc::clone(compiled.plan()),
            options,
            None,
            profiled,
            router,
            compute,
            Arc::clone(&self.shared.preempt),
            None,
            None,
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
            self.reclaim_scratch(scratch);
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

    /// Execute one run with a single-consumer owned input exposed via
    /// [`TaskContext::take_owned_input`] (keeps [`RunOptions`] `Clone`).
    pub fn run_compiled_with_owned_input(
        &self,
        compiled: &CompiledDag,
        options: RunOptions,
        owned_input: Box<dyn Any + Send + Sync>,
    ) -> Result<RunReport, RunError> {
        self.run_compiled_with_owned_and_timeout(
            compiled,
            options,
            Some(owned_input),
            DEFAULT_WAIT_TIMEOUT,
        )
    }

    /// Bounded execution entry returning [`RunError::TimedOut`] if admission
    /// wait, job execution, or post-completion lease wait exceeds `wait_timeout`,
    /// [`RunError::Busy`] if the bounded admission queue is full (or
    /// `max_pending_jobs == 0`), [`RunError::Shutdown`] if the pool is shutting
    /// down, [`RunError::TaskFailed`] on task failure,
    /// [`RunError::ResourceQuotaExceeded`] for unknown/oversized resource
    /// demands, or [`RunError::WorkerDied`] if all workers exit.
    pub fn run_compiled_with_timeout(
        &self,
        compiled: &CompiledDag,
        options: RunOptions,
        wait_timeout: Duration,
    ) -> Result<RunReport, RunError> {
        self.run_compiled_with_owned_and_timeout(compiled, options, None, wait_timeout)
    }

    fn run_compiled_with_owned_and_timeout(
        &self,
        compiled: &CompiledDag,
        options: RunOptions,
        owned_input: Option<Box<dyn Any + Send + Sync>>,
        wait_timeout: Duration,
    ) -> Result<RunReport, RunError> {
        let deadline = Instant::now().checked_add(wait_timeout);
        // Gate admission BEFORE calling `Job::new` so queued callers allocate
        // zero OutputStore / Runtime / EventStore / timing buffers.
        let reservation =
            self.acquire_admission(&options.resource_demand, deadline, wait_timeout, true)?;
        let mut slot_guard = SlotCallerGuard {
            shared: &self.shared,
            slot: reservation.slot,
            job_id: reservation.job_id,
            active: true,
        };
        if compiled.is_empty() {
            return Ok(RunReport::empty());
        }

        let profiled = self.mode == DagRunnerMode::Profiled;
        let priority_hints = if profiled {
            lock(&self.shared.hints).get(compiled.plan())
        } else {
            None
        };
        let router = if compiled.has_external() {
            read_external_router(&self.shared)
        } else {
            None
        };
        let compute = read_compute(&self.shared);
        let scratch = self.take_scratch();
        let job = Arc::new(Job::new(
            reservation.job_id,
            reservation.slot,
            Arc::clone(compiled.plan()),
            options,
            owned_input,
            profiled,
            router,
            compute,
            Arc::clone(&self.shared.preempt),
            Some(Arc::clone(&self.shared.top_score)),
            priority_hints,
            &self.empty_events,
            &self.empty_event_emits,
            scratch,
            self.workers,
        ));
        let initial_ready_len = compiled.plan().initial_ready().len();
        let max_ready_width = compiled.diagnostics().max_ready_width;
        let has_external = compiled.has_external();
        if !self.publish_job(
            &job,
            initial_ready_len,
            max_ready_width as usize,
            has_external,
        ) {
            return Err(RunError::Shutdown);
        }

        let mut done = lock(&job.done.0);
        loop {
            if *done {
                break;
            }
            let live = self.live_workers();
            if live == 0 {
                drop(done);
                self.retire_and_cancel_job(&job);
                slot_guard.active = false;
                return Err(RunError::WorkerDied { live });
            }
            let slice = if let Some(deadline) = deadline {
                let now = Instant::now();
                if now >= deadline {
                    drop(done);
                    self.retire_and_cancel_job_with_reason(&job, PREEMPT_BIT_TIMED_OUT);
                    slot_guard.active = false;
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

        let aborted = lock(&job.state).aborted;
        if !aborted {
            match self.wait_job_leases_and_release(job.slot, job.job_id, deadline, wait_timeout) {
                Ok(()) => slot_guard.active = false,
                Err(error) => {
                    self.mark_slot_retiring(job.slot, job.job_id);
                    slot_guard.active = false;
                    return Err(error);
                }
            }
        } else {
            // Explicitly release caller ownership (if `active_leases == 0`, slot and
            // admission resources are reclaimed immediately; otherwise they stay
            // reserved until the last lingering worker/callback drops its lease).
            slot_guard.release();
        }

        let (result, reclaimed) = match self.mode {
            DagRunnerMode::Fast => collect_report::<false>(&job, !aborted),
            DagRunnerMode::Profiled => collect_report::<true>(&job, !aborted),
        };
        if let Some(scratch) = reclaimed {
            self.reclaim_scratch(scratch);
        }
        let report = result?;
        if profiled {
            self.publish_greedy_hints(Arc::clone(compiled.plan()), &report);
        }
        Ok(report)
    }

    fn acquire_admission(
        &self,
        demand: &BTreeMap<String, u64>,
        deadline: Option<Instant>,
        wait_timeout: Duration,
        require_workers: bool,
    ) -> Result<SlotReservation, RunError> {
        if require_workers && self.live_workers() == 0 {
            return Err(RunError::WorkerDied { live: 0 });
        }
        // Validate and allocate claim outside `shared.index` lock.
        let claim = build_admission_claim(
            &self.admission_resource_index,
            &self.admission_capacities,
            demand,
        )?;
        let mut index = lock(&self.shared.index);
        if index.shutdown {
            return Err(RunError::Shutdown);
        }
        if index
            .admission
            .can_admit_claim(&claim, index.is_draining(), index.shutdown)
        {
            if require_workers && self.live_workers() == 0 {
                return Err(RunError::WorkerDied { live: 0 });
            }
            let (slot, job_id) = index.alloc_slot(claim);
            return Ok(SlotReservation { slot, job_id });
        }
        if index.admission.pending.len() >= index.admission.max_pending_jobs {
            let active_workers = index.total_leases.max(index.admission.active_jobs);
            return Err(RunError::Busy { active_workers });
        }
        if wait_timeout.is_zero() {
            return Err(RunError::TimedOut {
                waited: Duration::ZERO,
            });
        }
        let id = index.admission.next_waiter_id;
        index.admission.next_waiter_id = id.wrapping_add(1).max(1);
        index
            .admission
            .pending
            .push_back(PendingWaiter { id, claim });
        self.wait_for_grant(index, id, deadline, wait_timeout, require_workers)
    }

    fn wait_for_grant<'a>(
        &'a self,
        mut index: std::sync::MutexGuard<'a, PoolIndex>,
        waiter_id: u64,
        deadline: Option<Instant>,
        wait_timeout: Duration,
        require_workers: bool,
    ) -> Result<SlotReservation, RunError> {
        loop {
            if let Some((slot, job_id)) = index.admission.granted.remove(&waiter_id) {
                if index.shutdown {
                    let (wake_adm, wake_leases, dropped_job, dropped_trace) =
                        index.free_slot(slot, &self.shared);
                    drop(index);
                    let _notify = SlotNotifyGuard {
                        shared: &self.shared,
                        wake_adm,
                        wake_leases,
                    };
                    drop(dropped_job);
                    drop(dropped_trace);
                    return Err(RunError::Shutdown);
                }
                if require_workers && self.live_workers() == 0 {
                    let (wake_adm, wake_leases, dropped_job, dropped_trace) =
                        index.free_slot(slot, &self.shared);
                    drop(index);
                    let _notify = SlotNotifyGuard {
                        shared: &self.shared,
                        wake_adm,
                        wake_leases,
                    };
                    drop(dropped_job);
                    drop(dropped_trace);
                    return Err(RunError::WorkerDied { live: 0 });
                }
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    let (wake_adm, wake_leases, dropped_job, dropped_trace) =
                        index.free_slot(slot, &self.shared);
                    drop(index);
                    let _notify = SlotNotifyGuard {
                        shared: &self.shared,
                        wake_adm,
                        wake_leases,
                    };
                    drop(dropped_job);
                    drop(dropped_trace);
                    return Err(RunError::TimedOut {
                        waited: wait_timeout,
                    });
                }
                return Ok(SlotReservation { slot, job_id });
            }
            if index.shutdown {
                if let Some(pos) = index
                    .admission
                    .pending
                    .iter()
                    .position(|w| w.id == waiter_id)
                {
                    index.admission.pending.remove(pos);
                }
                return Err(RunError::Shutdown);
            }
            if require_workers && self.live_workers() == 0 {
                let mut wake_adm = false;
                if let Some(pos) = index
                    .admission
                    .pending
                    .iter()
                    .position(|w| w.id == waiter_id)
                {
                    index.admission.pending.remove(pos);
                    wake_adm = index.admit_next_waiters();
                }
                drop(index);
                if wake_adm {
                    self.shared.admission_cv.notify_all();
                }
                return Err(RunError::WorkerDied { live: 0 });
            }
            let slice = if let Some(deadline) = deadline {
                let now = Instant::now();
                if now >= deadline {
                    let wake_adm = if let Some(pos) = index
                        .admission
                        .pending
                        .iter()
                        .position(|w| w.id == waiter_id)
                    {
                        index.admission.pending.remove(pos);
                        index.admit_next_waiters()
                    } else {
                        false
                    };
                    drop(index);
                    if wake_adm {
                        self.shared.admission_cv.notify_all();
                    }
                    return Err(RunError::TimedOut {
                        waited: wait_timeout,
                    });
                }
                (deadline - now).min(POLL_SLICE)
            } else {
                POLL_SLICE
            };
            let (guard, _) = self
                .shared
                .admission_cv
                .wait_timeout(index, slice)
                .unwrap_or_else(recover_poisoned);
            index = guard;
        }
    }

    fn publish_job(
        &self,
        job: &Arc<Job>,
        initial_ready_len: usize,
        max_ready_width: usize,
        has_external: bool,
    ) -> bool {
        // Pre-allocate the exclusive trace buffers before locking `job.state` and
        // `shared.index` so an OOM cannot leave `ready_jobs`/`slots`/`top_score` half-published.
        let maybe_trace =
            (self.mode == DagRunnerMode::Profiled && job.options.collect_worker_trace).then(|| {
                (0..self.workers)
                    .map(|_| Mutex::new(Vec::new()))
                    .collect::<Vec<_>>()
            });
        let (wakes, pool_waiters, dropped_traces) = {
            let mut rt = lock(&job.state);
            let top_prio = highest_ready(&rt).map(|p| p as u8);
            let mut index = lock(&self.shared.index);
            if index.shutdown {
                return false;
            }
            let claim = match index.slots[job.slot].take() {
                Some(SlotEntry::Reserved { job_id, claim, .. }) if job_id == job.job_id => claim,
                other => {
                    index.slots[job.slot] = other;
                    unreachable!("publish_job called without matching SlotEntry::Reserved");
                }
            };
            let ready_seq = index.next_ready_seq;
            index.next_ready_seq = index.next_ready_seq.wrapping_add(1).max(1);
            let ready_key = top_prio.map(|prio| {
                let key = PoolKey::new(job.tier, prio, ready_seq, job.slot);
                index.ready_jobs.insert(key);
                key
            });
            rt.published_top = top_prio;
            rt.published_dl = None;
            index.slots[job.slot] = Some(SlotEntry::Active(JobSlot {
                job_id: job.job_id,
                job: Arc::clone(job),
                tier: job.tier,
                ready_seq,
                ready_key,
                published_dl: None,
                active_leases: 0,
                sealed: false,
                retiring: false,
                caller_done: false,
                claim,
            }));
            if !job.worker_spans.is_empty() {
                index.active_trace_jobs = index.active_trace_jobs.saturating_add(1);
                self.shared
                    .active_trace_jobs
                    .0
                    .store(index.active_trace_jobs, Ordering::Release);
            }
            index.sync_top_score(&self.shared.top_score);
            let dropped_traces = if index.admission.active_jobs == 1
                && let Some(buffers) = maybe_trace
            {
                let epoch = index.next_trace_epoch;
                index.next_trace_epoch = epoch.wrapping_add(1).max(1);
                let trace = Arc::new(ExclusivePoolTrace { epoch, buffers });
                index.exclusive_trace_owner = Some(job.job_id);
                *lock(&job.pool_spans) = Some(Arc::clone(&trace));
                let prev = self
                    .shared
                    .exclusive_trace
                    .write()
                    .unwrap_or_else(recover_poisoned)
                    .replace(trace);
                self.shared.trace_epoch.store(epoch, Ordering::Release);
                (prev, Vec::new())
            } else {
                index.disable_exclusive_trace(&self.shared)
            };
            let waiters = index.pool_waiters;
            let wakes = if initial_ready_len == 0 || waiters == 0 {
                0
            } else if max_ready_width <= 1 && !has_external {
                1
            } else if initial_ready_len >= waiters {
                usize::MAX
            } else {
                initial_ready_len
            };
            (wakes, waiters, dropped_traces)
        };
        drop(dropped_traces);
        if pool_waiters > 0 {
            fire_pool_wakes(&self.shared.cv, wakes);
        }
        true
    }

    fn mark_slot_retiring(&self, slot_idx: usize, job_id: u64) {
        let (wake_adm, wake_leases, dropped_job, dropped_trace) = {
            let mut index = lock(&self.shared.index);
            let (removed_key, removed_dl, free_now) = if let Some(SlotEntry::Active(slot)) =
                index.slots.get_mut(slot_idx).and_then(Option::as_mut)
                && slot.job_id == job_id
            {
                slot.retiring = true;
                slot.sealed = true;
                let key = slot.ready_key.take();
                let dl = slot.published_dl.take();
                (key, dl, slot.active_leases == 0)
            } else {
                (None, None, false)
            };
            if let Some(key) = removed_key {
                index.ready_jobs.remove(&key);
                index.sync_top_score(&self.shared.top_score);
            }
            if let Some(dl) = removed_dl {
                index.deadlines.remove(&(dl, slot_idx, job_id));
                let _ = index.sync_earliest_deadline(
                    self.shared.pool_epoch,
                    &self.shared.earliest_deadline_ns,
                );
            }
            let (wake_adm, wake_leases, dropped_job, dropped_trace) = if free_now {
                index.free_slot(slot_idx, &self.shared)
            } else {
                (false, false, None, None)
            };
            (wake_adm, wake_leases, dropped_job, dropped_trace)
        };
        let _notify = SlotNotifyGuard {
            shared: &self.shared,
            wake_adm,
            wake_leases,
        };
        drop(dropped_job);
        drop(dropped_trace);
    }

    fn retire_and_cancel_job(&self, job: &Arc<Job>) {
        self.retire_and_cancel_job_with_reason(job, PREEMPT_BIT_CANCELLED);
    }

    fn retire_and_cancel_job_with_reason(&self, job: &Arc<Job>, reason_bit: u8) {
        self.mark_slot_retiring(job.slot, job.job_id);
        job.preempt_flags.fetch_or(reason_bit, Ordering::Release);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cancel_in_flight_external(job);
        }));
    }

    fn wait_job_leases_and_release(
        &self,
        slot_idx: usize,
        job_id: u64,
        deadline: Option<Instant>,
        waited: Duration,
    ) -> Result<(), RunError> {
        let mut index = lock(&self.shared.index);
        loop {
            let active = match index.slots.get(slot_idx).and_then(Option::as_ref) {
                Some(SlotEntry::Active(slot)) if slot.job_id == job_id => slot.active_leases,
                _ => 0,
            };
            if active == 0 {
                let free_now = match index.slots.get_mut(slot_idx).and_then(Option::as_mut) {
                    Some(SlotEntry::Reserved {
                        job_id: existing, ..
                    }) if *existing == job_id => true,
                    Some(SlotEntry::Active(slot)) if slot.job_id == job_id => {
                        slot.caller_done = true;
                        true
                    }
                    _ => false,
                };
                let (wake_adm, wake_leases, dropped_job, dropped_trace) = if free_now {
                    index.free_slot(slot_idx, &self.shared)
                } else {
                    (false, false, None, None)
                };
                drop(index);
                let _notify = SlotNotifyGuard {
                    shared: &self.shared,
                    wake_adm,
                    wake_leases,
                };
                drop(dropped_job);
                drop(dropped_trace);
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
                .wait_timeout(index, slice)
                .unwrap_or_else(recover_poisoned);
            index = guard;
        }
    }

    fn take_scratch(&self) -> Option<RuntimeScratch> {
        lock(&self.scratches).pop()
    }

    fn reclaim_scratch(&self, mut scratch: RuntimeScratch) {
        if !scratch.is_within_limits() {
            return;
        }
        scratch.shrink_buckets();
        let mut pool = lock(&self.scratches);
        if pool.len() < self.admission_config.max_concurrent_jobs {
            pool.push(scratch);
        }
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
        for skipped in report.skipped() {
            let idx = skipped.id.index();
            if idx < n {
                duration[idx] = 0.0;
                seen[idx] = true;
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
        lock(&self.shared.hints).insert(plan, Arc::new(values));
    }

    /// Temporarily seal admission and new worker leases until all currently
    /// held worker/callback leases drain, or `timeout` elapses.
    ///
    /// External completion callback leases are intentionally allowed during
    /// drain so in-flight completions are never dropped.
    pub fn drain_workers(&self, timeout: Duration) -> Result<(), RunError> {
        {
            let mut index = lock(&self.shared.index);
            if index.shutdown {
                return Err(RunError::Shutdown);
            }
            index.drain_count = index.drain_count.saturating_add(1);
            self.shared.draining.store(true, Ordering::Release);
        }
        let _drain_guard = DrainGuard(&self.shared);
        let deadline = Instant::now().checked_add(timeout);
        self.wait_total_leases(deadline, timeout)
    }

    fn wait_workers_exited(&self, deadline: Option<Instant>) -> bool {
        let mut index = lock(&self.shared.index);
        loop {
            if self.shared.live.0.load(Ordering::Acquire) == 0 {
                return true;
            }
            if let Some(deadline) = deadline {
                let now = Instant::now();
                if now >= deadline {
                    return false;
                }
                let (next, _) = self
                    .shared
                    .leases_cv
                    .wait_timeout(index, deadline - now)
                    .unwrap_or_else(recover_poisoned);
                index = next;
            } else {
                index = self
                    .shared
                    .leases_cv
                    .wait(index)
                    .unwrap_or_else(recover_poisoned);
            }
        }
    }

    fn wait_total_leases(
        &self,
        deadline: Option<Instant>,
        waited: Duration,
    ) -> Result<(), RunError> {
        let mut index = lock(&self.shared.index);
        loop {
            if index.total_leases == 0 {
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
                .wait_timeout(index, slice)
                .unwrap_or_else(recover_poisoned);
            index = guard;
        }
    }
}

struct SlotReservation {
    slot: usize,
    job_id: u64,
}

struct SlotCallerGuard<'a> {
    shared: &'a PoolShared,
    slot: usize,
    job_id: u64,
    active: bool,
}

impl SlotCallerGuard<'_> {
    fn release(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let (wake_adm, wake_leases, dropped_job, dropped_trace) = {
            let mut index = lock(&self.shared.index);
            let free_now = match index.slots.get_mut(self.slot).and_then(Option::as_mut) {
                Some(SlotEntry::Reserved { job_id, .. }) if *job_id == self.job_id => true,
                Some(SlotEntry::Active(slot)) if slot.job_id == self.job_id => {
                    slot.caller_done = true;
                    slot.active_leases == 0
                }
                _ => false,
            };
            if free_now {
                index.free_slot(self.slot, self.shared)
            } else {
                (false, false, None, None)
            }
        };
        let _notify = SlotNotifyGuard {
            shared: self.shared,
            wake_adm,
            wake_leases,
        };
        drop(dropped_job);
        drop(dropped_trace);
    }
}

impl Drop for SlotCallerGuard<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

struct DrainGuard<'a>(&'a PoolShared);

impl Drop for DrainGuard<'_> {
    fn drop(&mut self) {
        let (wake_adm, wake_workers) = {
            let mut index = lock(&self.0.index);
            index.drain_count = index.drain_count.saturating_sub(1);
            let still_draining = index.is_draining();
            self.0.draining.store(still_draining, Ordering::Release);
            if still_draining {
                (false, false)
            } else {
                let granted = index.admit_next_waiters();
                let wake_workers = index.pool_waiters > 0
                    && (!index.ready_jobs.is_empty()
                        || index.peek_live_deadline().is_some()
                        || self.0.has_compute.load(Ordering::Acquire));
                (granted, wake_workers)
            }
        };
        if wake_adm {
            self.0.admission_cv.notify_all();
        }
        if wake_workers {
            self.0.cv.notify_all();
        }
    }
}

impl Drop for DagRunner {
    fn drop(&mut self) {
        let old_attachment = lock(&self.compute_attachment).take();
        drop(old_attachment);
        let old_compute = self
            .shared
            .compute
            .write()
            .unwrap_or_else(recover_poisoned)
            .take();
        self.shared.has_compute.store(false, Ordering::Release);
        self.shared.compute_gen.0.fetch_add(1, Ordering::Release);
        drop(old_compute);
        self.shared.pool_cancel.store(true, Ordering::Release);
        let live_jobs: Vec<Arc<Job>> = {
            let mut index = lock(&self.shared.index);
            index.shutdown = true;
            index.drain_count = index.drain_count.saturating_add(1);
            self.shared.draining.store(true, Ordering::Release);
            index.ready_jobs.clear();
            index.deadlines.clear();
            index.sync_top_score(&self.shared.top_score);
            self.shared
                .earliest_deadline_ns
                .store(NO_DEADLINE_NS, Ordering::Release);
            index
                .slots
                .iter_mut()
                .filter_map(|entry| match entry.as_mut() {
                    Some(SlotEntry::Active(slot)) => {
                        slot.retiring = true;
                        slot.sealed = true;
                        slot.ready_key = None;
                        slot.published_dl = None;
                        Some(Arc::clone(&slot.job))
                    }
                    _ => None,
                })
                .collect()
        };
        for job in &live_jobs {
            job.preempt_flags
                .fetch_or(PREEMPT_BIT_SHUTDOWN, Ordering::Release);
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                cancel_in_flight_external(job);
            }));
        }
        self.shared.cv.notify_all();
        self.shared.admission_cv.notify_all();
        // Wait for ALL worker threads to actually exit (not merely drop job leases)
        // so workers helping a hung `ComputeExecutor` shard (`total_leases == 0`)
        // cannot hang `handle.join()` indefinitely.
        let drained =
            self.wait_workers_exited(Instant::now().checked_add(DEFAULT_SHUTDOWN_TIMEOUT));
        let handles = std::mem::take(&mut *lock(&self.handles));
        if drained {
            for handle in handles {
                let _ = handle.join();
            }
        } else {
            let active = self.live_workers();
            if active > 0 {
                eprintln!(
                    "DagRunner::drop: {active} worker thread(s) still active after {:?} ({} lease(s)); \
                     detaching workers instead of joining forever",
                    DEFAULT_SHUTDOWN_TIMEOUT,
                    self.active_workers()
                );
            }
        }
        for job in live_jobs {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(job)));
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
fn cancel_class_isolated(router: &ExternalRouter, class: DeviceClass, req_id: u64) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        router.cancel_class(class, req_id);
    }));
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
        cancel_class_isolated(router, class, req_id);
    }
}

#[cold]
#[inline(never)]
fn cancel_in_flight_external(job: &Job) {
    let (to_cancel, clear_outputs) = {
        let mut rt = lock(&job.state);
        abort_locked(job, &mut rt);
        let to_cancel = if job.plan.has_external() {
            drain_cancels(&mut rt)
        } else {
            Vec::new()
        };
        let clear = rt.running == 0
            && (!job.plan.has_external() || rt.awaiting_external == 0)
            && !rt.outputs_cleared;
        if clear {
            rt.outputs_cleared = true;
        }
        (to_cancel, clear)
    };
    send_cancels(job.external_router.as_ref(), to_cancel);
    if clear_outputs {
        clear_job_outputs(&job.outputs);
    }
}

fn clear_job_outputs(outputs: &RwLock<OutputStore>) {
    let taken = std::mem::take(&mut *outputs.write().unwrap_or_else(recover_poisoned));
    drop(taken);
}

fn run_job_serial<const PROFILED: bool>(job: &Job) {
    let mut rt = lock(&job.state);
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
        if has_skip && try_skip_serial(job, &mut rt, id, &mut release_defaults, &mut release_named)
        {
            drop_released_outputs(
                &job.outputs,
                &job.released_outputs_dropped,
                &release_defaults,
                &release_named,
                &mut garbage,
            );
            continue;
        }

        let ctx = job
            .context
            .for_task_with_priority(id, rt.priorities[id.index()]);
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
                handle_failure(
                    job,
                    &job.plan,
                    &mut rt,
                    id,
                    task.name(),
                    TaskError::new("external task missing prepare closure"),
                    job.options.failure_policy,
                    &mut release_defaults,
                    &mut release_named,
                );
                drop_released_outputs(
                    &job.outputs,
                    &job.released_outputs_dropped,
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
                    handle_failure(
                        job,
                        &job.plan,
                        &mut rt,
                        id,
                        task.name(),
                        err,
                        job.options.failure_policy,
                        &mut release_defaults,
                        &mut release_named,
                    );
                    drop_released_outputs(
                        &job.outputs,
                        &job.released_outputs_dropped,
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
                    handle_failure(
                        job,
                        &job.plan,
                        &mut rt,
                        id,
                        task.name(),
                        TaskError::new("external prepare panicked"),
                        job.options.failure_policy,
                        &mut release_defaults,
                        &mut release_named,
                    );
                    drop_released_outputs(
                        &job.outputs,
                        &job.released_outputs_dropped,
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
                handle_failure(
                    job,
                    &job.plan,
                    &mut rt,
                    id,
                    task.name(),
                    err,
                    job.options.failure_policy,
                    &mut release_defaults,
                    &mut release_named,
                );
                drop_released_outputs(
                    &job.outputs,
                    &job.released_outputs_dropped,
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
            let mut panicked = false;
            let submit_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                router.submit(submission, sink)
            }))
            .unwrap_or_else(|_| {
                panicked = true;
                Err(TaskError::new("external backend submit panicked")
                    .with_code("external_submit_panicked"))
            });
            if panicked {
                cancel_class_isolated(&router, req_class, request_id);
            }
            let result = match submit_res {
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
                                cancel_class_isolated(&router, req_class, request_id);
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
                    rt = lock(&job.state);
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
                    handle_failure(
                        job,
                        &job.plan,
                        &mut rt,
                        id,
                        task.name(),
                        err,
                        job.options.failure_policy,
                        &mut release_defaults,
                        &mut release_named,
                    );
                    drop_released_outputs(
                        &job.outputs,
                        &job.released_outputs_dropped,
                        &release_defaults,
                        &release_named,
                        &mut garbage,
                    );
                    continue;
                }
            };
            rt = lock(&job.state);
            let succeeded = write_res.as_ref().is_some_and(Result::is_ok);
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
                    release_orphan_produced_outputs(
                        &job.plan,
                        &mut rt,
                        id,
                        &mut release_defaults,
                        &mut release_named,
                    );
                }
                Err(err) => {
                    handle_failure(
                        job,
                        &job.plan,
                        &mut rt,
                        id,
                        task.name(),
                        err,
                        job.options.failure_policy,
                        &mut release_defaults,
                        &mut release_named,
                    );
                }
            }
            drop_released_outputs(
                &job.outputs,
                &job.released_outputs_dropped,
                &release_defaults,
                &release_named,
                &mut garbage,
            );
            continue;
        }

        rt.max_concurrency = 1;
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
                        release_orphan_produced_outputs(
                            &job.plan,
                            &mut rt,
                            id,
                            &mut release_defaults,
                            &mut release_named,
                        );
                    }
                    Err(err) => {
                        handle_failure(
                            job,
                            &job.plan,
                            &mut rt,
                            id,
                            task.name(),
                            err,
                            job.options.failure_policy,
                            &mut release_defaults,
                            &mut release_named,
                        );
                    }
                }
                drop_released_outputs(
                    &job.outputs,
                    &job.released_outputs_dropped,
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
                propagate_skip(
                    &job.plan,
                    &mut rt,
                    id,
                    SkipReason::Pruned { task: id },
                    &mut release_defaults,
                    &mut release_named,
                );
                drop_released_outputs(
                    &job.outputs,
                    &job.released_outputs_dropped,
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
                handle_failure(
                    job,
                    &job.plan,
                    &mut rt,
                    id,
                    task.name(),
                    err,
                    job.options.failure_policy,
                    &mut release_defaults,
                    &mut release_named,
                );
                drop_released_outputs(
                    &job.outputs,
                    &job.released_outputs_dropped,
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
                handle_failure(
                    job,
                    &job.plan,
                    &mut rt,
                    id,
                    task.name(),
                    TaskError::new("serial runner cannot resume a yielded task"),
                    job.options.failure_policy,
                    &mut release_defaults,
                    &mut release_named,
                );
                drop_released_outputs(
                    &job.outputs,
                    &job.released_outputs_dropped,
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
                handle_failure(
                    job,
                    &job.plan,
                    &mut rt,
                    id,
                    task.name(),
                    TaskError::new("task panicked"),
                    job.options.failure_policy,
                    &mut release_defaults,
                    &mut release_named,
                );
                drop_released_outputs(
                    &job.outputs,
                    &job.released_outputs_dropped,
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
    let mut ends: Vec<Option<Duration>> = vec![None; n];
    let mut counts = vec![0usize; n];
    let mut any_multi = false;
    for timing in timings.iter() {
        let idx = timing.id.index();
        if let Some(slot) = ends.get_mut(idx) {
            let this_end = timing.started_at.saturating_add(timing.duration);
            *slot = Some(slot.map_or(this_end, |prev| prev.max(this_end)));
        }
        if let Some(c) = counts.get_mut(idx) {
            *c += 1;
            if *c > 1 {
                any_multi = true;
            }
        }
    }
    let dep_wait = |id: TaskId, started_at: Duration| {
        let dep_end = plan
            .deps()
            .get(id.index())
            .into_iter()
            .flatten()
            .filter_map(|&dep| ends.get(dep.index()).copied().flatten())
            .max()
            .unwrap_or(Duration::ZERO);
        started_at.saturating_sub(dep_end)
    };
    if !any_multi {
        for timing in timings.iter_mut() {
            timing.wait = dep_wait(timing.id, timing.started_at);
        }
        return;
    }
    let mut by_task: HashMap<usize, Vec<usize>> = HashMap::new();
    for (ti, timing) in timings.iter_mut().enumerate() {
        let idx = timing.id.index();
        if counts.get(idx).copied().unwrap_or(0) > 1 {
            by_task.entry(idx).or_default().push(ti);
        } else {
            timing.wait = dep_wait(timing.id, timing.started_at);
        }
    }
    for indices in by_task.values_mut() {
        indices.sort_unstable_by_key(|&ti| (timings[ti].started_at, ti));
        let mut prev_end: Option<Duration> = None;
        for &ti in indices.iter() {
            let timing = &mut timings[ti];
            timing.wait = match prev_end {
                None => dep_wait(timing.id, timing.started_at),
                Some(end) => timing.started_at.saturating_sub(end),
            };
            let this_end = timing.started_at.saturating_add(timing.duration);
            prev_end = Some(prev_end.map_or(this_end, |prev| prev.max(this_end)));
        }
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
        finish[id.index()] = dep_end.saturating_add(durations[id.index()]);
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
    let mut runtime = lock(&job.state);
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
    let released_outputs =
        runtime.released_outputs + job.released_outputs_dropped.load(Ordering::Relaxed);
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
        if let Some(trace) = lock(&job.pool_spans).take() {
            for (worker, pool_buf) in trace.buffers.iter().enumerate() {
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
        }
        spans_out.sort_unstable_by_key(|s| (s.worker, s.start, s.end));
        spans_out
    } else {
        Vec::new()
    };

    let outputs = std::mem::take(&mut *job.outputs.write().unwrap_or_else(recover_poisoned));
    (
        Ok(RunReport {
            job_id: job.job_id,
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
fn pool_trace_now<const PROFILED: bool>(shared: &PoolShared) -> Option<(u64, Instant)> {
    if PROFILED {
        let epoch = shared.trace_epoch.load(Ordering::Acquire);
        if epoch != 0 {
            return Some((epoch, Instant::now()));
        }
    }
    None
}

fn push_pool_span<const PROFILED: bool>(
    shared: &PoolShared,
    worker: usize,
    started: Option<(u64, Instant)>,
    ended: Instant,
    phase: WorkerPhase,
) {
    if PROFILED
        && let Some((epoch, started)) = started
        && shared.trace_epoch.load(Ordering::Acquire) == epoch
        && let Some(trace) = shared
            .exclusive_trace
            .read()
            .unwrap_or_else(recover_poisoned)
            .as_ref()
            .filter(|t| t.epoch == epoch)
        && let Some(buf) = trace.buffers.get(worker)
    {
        lock(buf).push((started, ended, phase));
    }
}

#[inline]
fn fire_pool_wakes(cv: &Condvar, wakes: usize) {
    if wakes == 0 {
        return;
    }
    if wakes == usize::MAX {
        cv.notify_all();
    } else {
        for _ in 0..wakes {
            cv.notify_one();
        }
    }
}

fn acquire_job_lease<'a>(
    shared: &'a PoolShared,
    slot_idx: usize,
    job_id: u64,
) -> Option<LeasedJob<'a>> {
    let mut index = lock(&shared.index);
    let job = {
        let slot = match index.slots.get_mut(slot_idx).and_then(Option::as_mut) {
            Some(SlotEntry::Active(slot)) if slot.job_id == job_id => slot,
            _ => return None,
        };
        if slot.retiring || slot.sealed {
            return None;
        }
        slot.active_leases += 1;
        Arc::clone(&slot.job)
    };
    index.total_leases += 1;
    Some(LeasedJob {
        job,
        _lease: JobLease {
            shared,
            slot: slot_idx,
            job_id,
        },
    })
}

fn poll_expired_deadlines<const PROFILED: bool>(shared: &Arc<PoolShared>) {
    if shared.draining.load(Ordering::Acquire) {
        return;
    }
    poll_expired_deadlines_unchecked::<PROFILED>(shared);
}

fn poll_expired_deadlines_unchecked<const PROFILED: bool>(shared: &Arc<PoolShared>) {
    let earliest_ns = shared.earliest_deadline_ns.load(Ordering::Acquire);
    if earliest_ns == NO_DEADLINE_NS {
        return;
    }
    let now = Instant::now();
    if instant_to_epoch_ns(shared.pool_epoch, now) < earliest_ns {
        return;
    }
    let expired: Vec<LeasedJob<'_>> = {
        let mut index = lock(&shared.index);
        if index.is_draining() {
            return;
        }
        let mut leased = Vec::new();
        while let Some(&(dl, slot_idx, job_id)) = index.deadlines.first() {
            if now < dl {
                break;
            }
            index.deadlines.pop_first();
            if !index.is_live_deadline(dl, slot_idx, job_id) {
                continue;
            }
            let job = {
                let Some(SlotEntry::Active(slot)) =
                    index.slots.get_mut(slot_idx).and_then(Option::as_mut)
                else {
                    continue;
                };
                slot.active_leases += 1;
                Arc::clone(&slot.job)
            };
            index.total_leases += 1;
            leased.push(LeasedJob {
                job,
                _lease: JobLease {
                    shared,
                    slot: slot_idx,
                    job_id,
                },
            });
        }
        let _ = index.sync_earliest_deadline(shared.pool_epoch, &shared.earliest_deadline_ns);
        leased
    };
    if expired.is_empty() {
        return;
    }
    let mut release_defaults = Vec::new();
    let mut release_named = Vec::new();
    let mut garbage = Vec::new();
    for leased in expired {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let job = &leased.job;
            let actions = {
                let mut rt = lock(&job.state);
                release_defaults.clear();
                release_named.clear();
                let (to_cancel, unblocked) = expire_external_deadlines::<PROFILED>(
                    job,
                    &mut rt,
                    now,
                    &mut release_defaults,
                    &mut release_named,
                );
                let mut actions = finalize_job_locked(job, shared, true, &mut rt, unblocked, 0);
                actions.to_cancel.extend(to_cancel);
                actions
            };
            execute_finalize_actions(
                job,
                shared,
                actions,
                &release_defaults,
                &release_named,
                &mut garbage,
            );
        }));
        if res.is_err() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                force_finish(&leased.job, shared);
            }));
        }
        // Isolate panicking user `env::drop()` on an expired job so it cannot
        // unwind into a healthy sibling job's `work_job`, drop remaining popped
        // deadlines in this batch, or kill the worker thread.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(leased)));
    }
}

fn pool_worker<const PROFILED: bool>(worker: usize, shared: &Arc<PoolShared>) {
    let _live = LiveWorker(shared);
    let mut cached_compute_gen = 0u64;
    let mut cached_compute: Option<Arc<ComputeExecutor>> = None;
    let mut busy_spins = 0u32;
    let mut help_deadline_tick = 0u32;
    loop {
        if shared.pool_cancel.load(Ordering::Acquire) {
            return;
        }
        if (help_deadline_tick & 63) == 0 {
            poll_expired_deadlines::<PROFILED>(shared);
        }

        let compute_gen = shared.compute_gen.0.load(Ordering::Acquire);
        if compute_gen != cached_compute_gen {
            cached_compute = read_compute(shared);
            cached_compute_gen = compute_gen;
        }
        if let Some(compute) = cached_compute.as_deref() {
            let active_dispatch = compute.has_active_dispatch();
            let compute_started = if PROFILED && active_dispatch {
                pool_trace_now::<PROFILED>(shared)
            } else {
                None
            };
            let status = if active_dispatch {
                compute.try_help_one_status(worker)
            } else {
                HelpOutcome::Idle
            };
            let helped = status == HelpOutcome::Helped;
            if PROFILED && compute_started.is_some() && (helped || busy_spins == 0) {
                let ended = Instant::now();
                push_pool_span::<PROFILED>(
                    shared,
                    worker,
                    compute_started,
                    ended,
                    if helped {
                        WorkerPhase::Compute
                    } else {
                        WorkerPhase::ComputeProbe
                    },
                );
            }
            if helped {
                busy_spins = 0;
                help_deadline_tick = 0;
                continue;
            }
            if status == HelpOutcome::Busy {
                busy_spins = busy_spins.wrapping_add(1);
                help_deadline_tick = help_deadline_tick.wrapping_add(1);
                if (busy_spins & 15) != 0 {
                    std::hint::spin_loop();
                    continue;
                }
            } else {
                busy_spins = 0;
                help_deadline_tick = 0;
            }
        } else {
            busy_spins = 0;
            help_deadline_tick = 0;
        }
        let compute = cached_compute.as_deref();

        let leased = {
            let pre_lease_ts =
                if PROFILED && shared.active_trace_jobs.0.load(Ordering::Relaxed) != 0 {
                    Some(Instant::now())
                } else {
                    None
                };
            let mut index = lock(&shared.index);
            if index.shutdown || shared.pool_cancel.load(Ordering::Acquire) {
                return;
            }
            #[cfg(any(test, feature = "test-hooks"))]
            if shared.fault.swap(false, Ordering::AcqRel) {
                drop(index);
                panic!("dag worker {worker} fault injection");
            }
            let picked = if index.is_draining() {
                None
            } else {
                index.ready_jobs.first().copied()
            };
            match picked {
                Some(key) => {
                    let lease_info = {
                        let Some(SlotEntry::Active(slot)) =
                            index.slots.get_mut(key.slot).and_then(Option::as_mut)
                        else {
                            index.ready_jobs.remove(&key);
                            index.sync_top_score(&shared.top_score);
                            continue;
                        };
                        if slot.sealed || slot.retiring {
                            slot.ready_key = None;
                            None
                        } else {
                            let lease_started = if PROFILED && slot.job.options.collect_worker_trace
                            {
                                pre_lease_ts
                            } else {
                                None
                            };
                            slot.active_leases += 1;
                            Some((lease_started, slot.job_id, Arc::clone(&slot.job)))
                        }
                    };
                    let Some((lease_started, job_id, job)) = lease_info else {
                        index.ready_jobs.remove(&key);
                        index.sync_top_score(&shared.top_score);
                        continue;
                    };
                    index.total_leases += 1;
                    drop(index);
                    let leased = LeasedJob {
                        job,
                        _lease: JobLease {
                            shared,
                            slot: key.slot,
                            job_id,
                        },
                    };
                    if PROFILED && let Some(started) = lease_started {
                        record_single_worker_span::<PROFILED>(
                            &leased.job,
                            worker,
                            WorkerPhase::Lease,
                            started,
                            Instant::now(),
                        );
                    }
                    leased
                }
                None => {
                    if !index.is_draining()
                        && compute.is_some_and(|compute| compute.has_available_work())
                    {
                        drop(index);
                        std::hint::spin_loop();
                        continue;
                    }
                    let next_dl = if index.is_draining() {
                        None
                    } else {
                        index
                            .sync_earliest_deadline(shared.pool_epoch, &shared.earliest_deadline_ns)
                    };
                    if let Some(dl) = next_dl {
                        let now = Instant::now();
                        if now >= dl {
                            drop(index);
                            poll_expired_deadlines::<PROFILED>(shared);
                            continue;
                        }
                        let wait_started = pool_trace_now::<PROFILED>(shared);
                        index.pool_waiters += 1;
                        shared.pool_waiters.0.fetch_add(1, Ordering::SeqCst);
                        // SeqCst Dekker re-check paired with `lane.closed.store(false, SeqCst)`
                        // and `compute_gen.fetch_add(1, SeqCst)` in `attach_compute_executor`.
                        if !index.is_draining()
                            && (shared.compute_gen.0.load(Ordering::SeqCst) != cached_compute_gen
                                || compute.is_some_and(|compute| compute.has_available_work()))
                        {
                            index.pool_waiters = index.pool_waiters.saturating_sub(1);
                            shared.pool_waiters.0.fetch_sub(1, Ordering::Release);
                            drop(index);
                            continue;
                        }
                        busy_spins = 0;
                        help_deadline_tick = 0;
                        let (guard, _) = shared
                            .cv
                            .wait_timeout(index, dl - now)
                            .unwrap_or_else(recover_poisoned);
                        let mut guard = guard;
                        guard.pool_waiters = guard.pool_waiters.saturating_sub(1);
                        shared.pool_waiters.0.fetch_sub(1, Ordering::Release);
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
                    let wait_started = pool_trace_now::<PROFILED>(shared);
                    index.pool_waiters += 1;
                    shared.pool_waiters.0.fetch_add(1, Ordering::SeqCst);
                    // SeqCst Dekker re-check paired with `lane.closed.store(false, SeqCst)`
                    // and `compute_gen.fetch_add(1, SeqCst)` in `attach_compute_executor`.
                    if !index.is_draining()
                        && (shared.compute_gen.0.load(Ordering::SeqCst) != cached_compute_gen
                            || compute.is_some_and(|compute| compute.has_available_work()))
                    {
                        index.pool_waiters = index.pool_waiters.saturating_sub(1);
                        shared.pool_waiters.0.fetch_sub(1, Ordering::Release);
                        drop(index);
                        continue;
                    }
                    busy_spins = 0;
                    help_deadline_tick = 0;
                    let mut guard = shared.cv.wait(index).unwrap_or_else(recover_poisoned);
                    guard.pool_waiters = guard.pool_waiters.saturating_sub(1);
                    shared.pool_waiters.0.fetch_sub(1, Ordering::Release);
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

        busy_spins = 0;
        help_deadline_tick = 0;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            work_job::<PROFILED>(worker, &leased.job, shared)
        }));
        let handoff_started = if PROFILED && leased.job.options.collect_worker_trace {
            Some(Instant::now())
        } else {
            None
        };
        let finished_here = match result {
            Ok(finished) => finished,
            Err(_) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                force_finish(&leased.job, shared)
            }))
            .unwrap_or(false),
        };

        #[cfg(any(test, feature = "test-hooks"))]
        if finished_here && shared.lease_hook_set.load(Ordering::Acquire) {
            let hook = lock(&shared.lease_hook).clone();
            if let Some(hook) = hook {
                hook();
            }
        }

        if PROFILED
            && !finished_here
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
        // Isolate panicking user `env::drop()` so finishing a timed-out/aborted
        // job never kills the worker thread.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(leased)));
    }
}

struct LeasedJob<'a> {
    job: Arc<Job>,
    /// Declared after `job` so `Arc<Job>` (and `RunOptions.env`) drops before
    /// the slot lease count reaches zero.
    _lease: JobLease<'a>,
}

struct JobLease<'a> {
    shared: &'a PoolShared,
    slot: usize,
    job_id: u64,
}

impl Drop for JobLease<'_> {
    fn drop(&mut self) {
        let (wake_adm, wake_leases, dropped_job, dropped_trace) = {
            let mut index = lock(&self.shared.index);
            index.total_leases = index.total_leases.saturating_sub(1);
            let mut free_now = false;
            if let Some(SlotEntry::Active(slot)) =
                index.slots.get_mut(self.slot).and_then(Option::as_mut)
                && slot.job_id == self.job_id
            {
                slot.active_leases = slot.active_leases.saturating_sub(1);
                if slot.active_leases == 0 && (slot.caller_done || slot.retiring) {
                    free_now = true;
                }
            }
            let (wake_adm, free_wake_leases, dropped_job, dropped_trace) = if free_now {
                index.free_slot(self.slot, self.shared)
            } else {
                (false, false, None, None)
            };
            let wake_leases = free_wake_leases
                || index.total_leases == 0
                || match index.slots.get(self.slot).and_then(Option::as_ref) {
                    Some(SlotEntry::Active(slot)) if slot.job_id == self.job_id => {
                        slot.active_leases == 0
                    }
                    _ => true,
                };
            (wake_adm, wake_leases, dropped_job, dropped_trace)
        };
        let _notify = SlotNotifyGuard {
            shared: self.shared,
            wake_adm,
            wake_leases,
        };
        drop(dropped_job);
        drop(dropped_trace);
    }
}

struct LiveWorker<'a>(&'a PoolShared);

impl Drop for LiveWorker<'_> {
    fn drop(&mut self) {
        let remaining = self
            .0
            .live
            .0
            .fetch_sub(1, Ordering::AcqRel)
            .saturating_sub(1);
        if remaining == 0 {
            let index = lock(&self.0.index);
            drop(index);
            self.0.admission_cv.notify_all();
            self.0.leases_cv.notify_all();
        }
    }
}

struct RunningTask<'a> {
    job: &'a Job,
    shared: &'a PoolShared,
    counted: bool,
    cpu_counted: bool,
}

impl<'a> RunningTask<'a> {
    #[inline]
    fn new(job: &'a Job, shared: &'a PoolShared) -> Self {
        RunningTask {
            job,
            shared,
            counted: false,
            cpu_counted: false,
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
    fn mark_cpu(&mut self, rt: &mut Runtime) {
        if !self.cpu_counted {
            self.cpu_counted = true;
            rt.running_cpu += 1;
        }
    }

    #[inline]
    fn release(&mut self, rt: &mut Runtime) {
        if self.cpu_counted {
            self.cpu_counted = false;
            rt.running_cpu = rt.running_cpu.saturating_sub(1);
        }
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
        let actions = {
            let mut rt = lock(&self.job.state);
            abort_locked(self.job, &mut rt);
            if self.cpu_counted {
                self.cpu_counted = false;
                rt.running_cpu = rt.running_cpu.saturating_sub(1);
            }
            rt.running = rt.running.saturating_sub(1);
            finalize_job_locked(
                self.job,
                self.shared,
                self.job.plan.has_external(),
                &mut rt,
                0,
                0,
            )
        };
        let mut garbage = Vec::new();
        execute_finalize_actions(self.job, self.shared, actions, &[], &[], &mut garbage);
    }
}

#[cold]
fn force_finish(job: &Job, shared: &PoolShared) -> bool {
    let actions = {
        let mut rt = lock(&job.state);
        abort_locked(job, &mut rt);
        let has_external = job.plan.has_external();
        let to_cancel = if has_external {
            drain_cancels(&mut rt)
        } else {
            Vec::new()
        };
        let clear_outputs =
            rt.running == 0 && (!has_external || rt.awaiting_external == 0) && !rt.outputs_cleared;
        if clear_outputs {
            rt.outputs_cleared = true;
        }
        // Seal and wake caller immediately on worker panic even if sibling tasks
        // are still unwinding; the slot remains reserved until all leases drop.
        let (wakes, _) = sync_job_in_pool(job, shared, &mut rt, 0, 0, true);
        FinalizeActions {
            to_cancel,
            wakes,
            finish: true,
            clear_outputs,
        }
    };
    let mut garbage = Vec::new();
    execute_finalize_actions(job, shared, actions, &[], &[], &mut garbage);
    true
}

#[cold]
fn abort_locked(job: &Job, rt: &mut Runtime) {
    rt.aborted = true;
    job.preempt_flags
        .fetch_or(PREEMPT_BIT_CANCELLED, Ordering::Release);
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

struct FinalizeActions {
    to_cancel: Vec<(DeviceClass, u64)>,
    wakes: usize,
    finish: bool,
    clear_outputs: bool,
}

/// Synchronize `job` into `PoolIndex` (lock order: `JobState -> PoolIndex`).
///
/// Updates the job's `PoolKey` if `top_prio` changed, updates its published
/// external deadline if changed, seals the slot if `finishing`, and computes
/// pool worker wakeups.
fn sync_job_in_pool(
    job: &Job,
    shared: &PoolShared,
    rt: &mut Runtime,
    ready_pushes: usize,
    self_claims: usize,
    finishing: bool,
) -> (usize, bool) {
    let new_top = if rt.aborted || finishing {
        None
    } else {
        highest_ready(rt).map(|p| p as u8)
    };
    let new_dl = if !job.plan.has_external() || rt.aborted || finishing {
        None
    } else {
        peek_earliest_deadline(rt)
    };
    let pending_wakes = std::mem::take(&mut rt.pending_wakes);
    let top_changed = new_top != rt.published_top;
    let dl_changed = new_dl != rt.published_dl;
    let need_wake_check =
        (ready_pushes > 0 || pending_wakes > 0) && shared.pool_waiters.0.load(Ordering::SeqCst) > 0;

    if !finishing && !top_changed && !dl_changed && !need_wake_check {
        return (0, false);
    }

    let mut index = lock(&shared.index);
    let (slot_tier, mut slot_ready_seq, old_key, old_dl, inactive, was_sealed) =
        match index.slots.get_mut(job.slot).and_then(Option::as_mut) {
            Some(SlotEntry::Active(slot)) if slot.job_id == job.job_id => {
                let was_sealed = slot.sealed;
                if finishing {
                    let old_key = slot.ready_key.take();
                    let old_dl = slot.published_dl.take();
                    slot.sealed = true;
                    (slot.tier, slot.ready_seq, old_key, old_dl, 1u8, was_sealed)
                } else if slot.sealed || slot.retiring {
                    let old_key = slot.ready_key.take();
                    let old_dl = slot.published_dl.take();
                    (slot.tier, slot.ready_seq, old_key, old_dl, 2u8, was_sealed)
                } else {
                    (
                        slot.tier,
                        slot.ready_seq,
                        slot.ready_key,
                        slot.published_dl,
                        0u8,
                        was_sealed,
                    )
                }
            }
            _ => {
                rt.published_top = new_top;
                rt.published_dl = new_dl;
                return (0, false);
            }
        };

    if inactive != 0 {
        if let Some(key) = old_key {
            index.ready_jobs.remove(&key);
            index.sync_top_score(&shared.top_score);
        }
        if let Some(dl) = old_dl {
            index.deadlines.remove(&(dl, job.slot, job.job_id));
            let _ = index.sync_earliest_deadline(shared.pool_epoch, &shared.earliest_deadline_ns);
        }
        rt.published_top = None;
        rt.published_dl = None;
        return (0, inactive == 1 && !was_sealed);
    }

    if top_changed {
        if let Some(old_key) = old_key {
            index.ready_jobs.remove(&old_key);
        }
        let new_key = new_top.map(|prio| {
            if old_key.is_none() && rt.published_top.is_none() {
                slot_ready_seq = index.next_ready_seq;
                index.next_ready_seq = index.next_ready_seq.wrapping_add(1).max(1);
            }
            let key = PoolKey::new(slot_tier, prio, slot_ready_seq, job.slot);
            index.ready_jobs.insert(key);
            key
        });
        if let Some(SlotEntry::Active(slot)) =
            index.slots.get_mut(job.slot).and_then(Option::as_mut)
        {
            slot.ready_seq = slot_ready_seq;
            slot.ready_key = new_key;
        }
        index.sync_top_score(&shared.top_score);
        rt.published_top = new_top;
    }

    let mut wake_all_deadline = false;
    if dl_changed {
        let prev_pool_dl = index.peek_live_deadline();
        if let Some(dl) = old_dl {
            index.deadlines.remove(&(dl, job.slot, job.job_id));
        }
        if let Some(SlotEntry::Active(slot)) =
            index.slots.get_mut(job.slot).and_then(Option::as_mut)
        {
            slot.published_dl = new_dl;
        }
        if let Some(dl) = new_dl {
            index.deadlines.insert((dl, job.slot, job.job_id));
            if prev_pool_dl.is_none_or(|prev| dl < prev) {
                wake_all_deadline = true;
            }
        }
        let _ = index.sync_earliest_deadline(shared.pool_epoch, &shared.earliest_deadline_ns);
        rt.published_dl = new_dl;
    }

    let wakes = if index.pool_waiters == 0 {
        0
    } else if wake_all_deadline {
        usize::MAX
    } else if new_top.is_none() {
        0
    } else {
        let should_switch = new_top.is_some_and(|p| {
            index
                .ready_jobs
                .first()
                .is_some_and(|k| pack_score(k.tier.0, k.prio.0) > pack_score(job.tier, p))
        });
        let effective_self = if should_switch { 0 } else { self_claims };
        ready_pushes
            .saturating_add(pending_wakes)
            .saturating_sub(effective_self)
            .min(index.pool_waiters)
    };
    (wakes, false)
}

#[inline]
fn finalize_job_locked(
    job: &Job,
    shared: &PoolShared,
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
        || (!rt.aborted
            && rt.running == 0
            && highest_ready(rt).is_none()
            && (!has_external || rt.awaiting_external == 0));
    let clear_outputs = rt.aborted
        && rt.running == 0
        && (!has_external || rt.awaiting_external == 0)
        && !rt.outputs_cleared;
    if clear_outputs {
        rt.outputs_cleared = true;
    }
    let (wakes, finish) = sync_job_in_pool(job, shared, rt, ready_pushes, self_claims, finishing);
    FinalizeActions {
        to_cancel,
        wakes,
        finish,
        clear_outputs,
    }
}

struct FinishGuard<'a> {
    job: &'a Job,
    armed: bool,
}

impl Drop for FinishGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.job.finish();
        }
    }
}

#[inline]
fn execute_finalize_actions(
    job: &Job,
    shared: &PoolShared,
    actions: FinalizeActions,
    release_defaults: &[TaskId],
    release_named: &[usize],
    garbage: &mut Vec<TaskOutput>,
) {
    let finish_guard = FinishGuard {
        job,
        armed: actions.finish,
    };
    fire_pool_wakes(&shared.cv, actions.wakes);
    send_cancels(job.external_router.as_ref(), actions.to_cancel);
    if actions.clear_outputs {
        clear_job_outputs(&job.outputs);
    } else {
        drop_released_outputs(
            &job.outputs,
            &job.released_outputs_dropped,
            release_defaults,
            release_named,
            garbage,
        );
    }
    drop(finish_guard);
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
/// callback thread validates and writes outputs without holding `job.state`.
struct VirtualRunningGuard<'a> {
    job: &'a Job,
    shared: &'a PoolShared,
    active: bool,
}

impl<'a> VirtualRunningGuard<'a> {
    #[inline]
    fn new(job: &'a Job, shared: &'a PoolShared, rt: &mut Runtime) -> Self {
        rt.running += 1;
        Self {
            job,
            shared,
            active: true,
        }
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
            let mut rt = lock(&self.job.state);
            abort_locked(self.job, &mut rt);
            rt.running = rt.running.saturating_sub(1);
            finalize_job_locked(
                self.job,
                self.shared,
                self.job.plan.has_external(),
                &mut rt,
                0,
                0,
            )
        };
        let mut garbage = Vec::new();
        execute_finalize_actions(self.job, self.shared, actions, &[], &[], &mut garbage);
    }
}

fn complete_external_request<const PROFILED: bool>(
    shared: &Arc<PoolShared>,
    slot_idx: usize,
    job_id: u64,
    result: ExternalResult,
) -> bool {
    let Some(leased) = acquire_job_lease(shared, slot_idx, job_id) else {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(result.outcome)));
        return false;
    };
    let finished = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        complete_external_request_inner::<PROFILED>(shared, &leased.job, result)
    }))
    .unwrap_or_else(|_| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            force_finish(&leased.job, shared)
        }))
        .unwrap_or(false)
    });
    // Isolate panicking user `env::drop()` so an external backend callback
    // thread is never unwound when releasing the final lease after caller timeout.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(leased)));
    finished
}

fn complete_external_request_inner<const PROFILED: bool>(
    shared: &Arc<PoolShared>,
    job: &Arc<Job>,
    result: ExternalResult,
) -> bool {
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
                let mut rt = lock(&job.state);
                let Some(entry) = take_external(&mut rt, request_id, generation) else {
                    drop(rt);
                    let _ =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(outputs)));
                    return false;
                };
                let vguard = VirtualRunningGuard::new(job, shared, &mut rt);
                (entry, vguard)
            };
            let res = validate_and_write_outputs(&job.plan, &job.outputs, entry.task, outputs);
            vguard.defuse();
            (entry, Some(res))
        }
        Err(err) => {
            let actions = {
                let mut rt = lock(&job.state);
                let Some(entry) = take_external(&mut rt, request_id, generation) else {
                    return false;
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
                    job,
                    &job.plan,
                    &mut rt,
                    id,
                    name,
                    err,
                    job.options.failure_policy,
                    &mut release_defaults,
                    &mut release_named,
                );
                finalize_job_locked(job, shared, true, &mut rt, unblocked, 0)
            };
            let finish = actions.finish;
            execute_finalize_actions(
                job,
                shared,
                actions,
                &release_defaults,
                &release_named,
                &mut garbage,
            );
            return finish;
        }
    };

    let actions = {
        let mut rt = lock(&job.state);
        rt.running = rt.running.saturating_sub(1);
        let id = entry.task;
        let succeeded = write_res.as_ref().is_some_and(Result::is_ok);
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
            succeeded,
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
                release_orphan_produced_outputs(
                    &job.plan,
                    &mut rt,
                    id,
                    &mut release_defaults,
                    &mut release_named,
                );
                if !rt.aborted {
                    ready_pushes += push_successors(&job.plan, &mut rt, id);
                }
            }
            Err(err) => {
                let name = job.plan.tasks()[id.index()].name();
                handle_failure(
                    job,
                    &job.plan,
                    &mut rt,
                    id,
                    name,
                    err,
                    job.options.failure_policy,
                    &mut release_defaults,
                    &mut release_named,
                );
            }
        }
        finalize_job_locked(job, shared, true, &mut rt, ready_pushes, 0)
    };

    let finish = actions.finish;
    execute_finalize_actions(
        job,
        shared,
        actions,
        &release_defaults,
        &release_named,
        &mut garbage,
    );
    finish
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
        if job.options.failure_policy == FailurePolicy::AbortRun {
            job.preempt_flags
                .fetch_or(PREEMPT_BIT_TIMED_OUT, Ordering::Release);
        }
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
        collect_consumed_releases_append(&job.plan, rt, id, release_defaults, release_named);
        let name = job.plan.tasks()[id.index()].name();
        handle_failure(
            job,
            &job.plan,
            rt,
            id,
            name,
            TaskError::new("external task timed out").with_code("external_timeout"),
            job.options.failure_policy,
            release_defaults,
            release_named,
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
    task_prio: u8,
    mut claimed: RunningTask<'_>,
    release_defaults: &mut Vec<TaskId>,
    release_named: &mut Vec<usize>,
    garbage: &mut Vec<TaskOutput>,
) -> bool {
    let task = &job.plan.tasks()[id.index()];
    let ctx = job.context.for_task_with_priority(id, task_prio);
    let prepare = task.external_prepare().cloned();

    let prepared = match prepare {
        Some(prepare) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare(&ctx))),
        None => Ok(Err(TaskError::new("external task missing prepare closure"))),
    };

    let req = match prepared {
        Ok(Ok(req)) => req,
        Ok(Err(_)) | Err(_) => {
            let err = match prepared {
                Ok(Err(err)) => err,
                _ => TaskError::new("external prepare panicked"),
            };
            let actions = {
                let mut rt = lock(&job.state);
                let unblocked = release_resources(&job.plan, &mut rt, id);
                collect_consumed_releases(&job.plan, &mut rt, id, release_defaults, release_named);
                handle_failure(
                    job,
                    &job.plan,
                    &mut rt,
                    id,
                    task.name(),
                    err,
                    job.options.failure_policy,
                    release_defaults,
                    release_named,
                );
                claimed.release(&mut rt);
                finalize_job_locked(
                    job,
                    shared,
                    true,
                    &mut rt,
                    unblocked,
                    self_claims_for(job.compute.as_deref()),
                )
            };
            let finish = actions.finish;
            execute_finalize_actions(
                job,
                shared,
                actions,
                release_defaults,
                release_named,
                garbage,
            );
            return finish;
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
            let mut rt = lock(&job.state);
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
                job,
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
                release_defaults,
                release_named,
            );
            claimed.release(&mut rt);
            finalize_job_locked(
                job,
                shared,
                true,
                &mut rt,
                unblocked,
                self_claims_for(job.compute.as_deref()),
            )
        };
        let finish = actions.finish;
        execute_finalize_actions(
            job,
            shared,
            actions,
            release_defaults,
            release_named,
            garbage,
        );
        return finish;
    };

    let (request_id, generation) = {
        let mut rt = lock(&job.state);
        if rt.aborted {
            let unblocked = release_resources(&job.plan, &mut rt, id);
            collect_consumed_releases(&job.plan, &mut rt, id, release_defaults, release_named);
            claimed.release(&mut rt);
            let actions = finalize_job_locked(
                job,
                shared,
                true,
                &mut rt,
                unblocked,
                self_claims_for(job.compute.as_deref()),
            );
            drop(rt);
            let finish = actions.finish;
            execute_finalize_actions(
                job,
                shared,
                actions,
                release_defaults,
                release_named,
                garbage,
            );
            return finish;
        }
        let (request_id, generation) = insert_external(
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
        claimed.release(&mut rt);
        let actions = finalize_job_locked(job, shared, true, &mut rt, 0, 0);
        drop(rt);
        fire_pool_wakes(&shared.cv, actions.wakes);
        (request_id, generation)
    };

    let weak_shared = Arc::downgrade(shared);
    let slot_idx = job.slot;
    let job_id = job.job_id;
    let sink = CompletionSink::new(move |result| {
        if let Some(shared) = weak_shared.upgrade() {
            complete_external_request::<PROFILED>(&shared, slot_idx, job_id, result);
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

    let mut panicked = false;
    let submit_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        router.submit(submission, sink)
    }))
    .unwrap_or_else(|_| {
        panicked = true;
        Err(TaskError::new("external backend submit panicked")
            .with_code("external_submit_panicked"))
    });
    match submit_res {
        Ok(()) => {
            let send_late_cancel = {
                let mut rt = lock(&job.state);
                if let Some(&slot) = rt.in_flight_by_id.get(&request_id)
                    && let Some(entry) = rt
                        .in_flight_external
                        .get_mut(slot as usize)
                        .and_then(Option::as_mut)
                    && entry.request_id == request_id
                    && entry.generation == generation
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
                cancel_class_isolated(&router, req_class, request_id);
            }
            false
        }
        Err(err) => {
            let send_late_cancel = {
                let mut rt = lock(&job.state);
                if let Some(pos) = rt
                    .cancelled_while_submitting
                    .iter()
                    .position(|&pending| pending == request_id)
                {
                    rt.cancelled_while_submitting.swap_remove(pos);
                }
                panicked
            };
            if send_late_cancel {
                cancel_class_isolated(&router, req_class, request_id);
            }
            complete_external_request::<PROFILED>(
                shared,
                slot_idx,
                job_id,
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
            )
        }
    }
}

enum TakeResult {
    Ready(TaskId),
    CheckSkip(TaskId),
}

/// Work on `job` until it finishes, runs out of ready work, is cancelled/draining,
/// or a strictly higher-ranked job appears in `PoolIndex` (`pool_top > current_prio`).
///
/// Returns `true` iff this call sealed and finished `job`.
fn work_job<const PROFILED: bool>(worker: usize, job: &Arc<Job>, shared: &Arc<PoolShared>) -> bool {
    let has_external = job.plan.has_external();
    let has_skip = job.plan.has_skip_policies();
    let mut flusher = SpanFlusher::new(job, worker);
    let mut release_defaults = Vec::new();
    let mut release_named = Vec::new();
    let mut garbage: Vec<TaskOutput> = Vec::new();

    let mut busy_spins = 0u32;
    'work: loop {
        if shared.pool_cancel.load(Ordering::Acquire) || shared.draining.load(Ordering::Acquire) {
            return false;
        }
        if busy_spins == 0 {
            poll_expired_deadlines_unchecked::<PROFILED>(shared);
        }
        if let Some(compute) = job.compute.as_deref()
            && compute.has_active_dispatch()
            && !shardag_graph::is_stopped_mask(job.preempt_flags.load(Ordering::Acquire))
        {
            let phase_started = trace_now::<PROFILED>(job);
            let status = compute.try_help_one_status(worker);
            match status {
                HelpOutcome::Helped => {
                    busy_spins = 0;
                    flusher.record::<PROFILED>(WorkerPhase::Compute, phase_started);
                    continue;
                }
                HelpOutcome::Busy => {
                    if busy_spins == 0 {
                        flusher.record::<PROFILED>(WorkerPhase::Scheduler, phase_started);
                    }
                    busy_spins = busy_spins.wrapping_add(1);
                    if (busy_spins & 15) != 0 {
                        std::hint::spin_loop();
                        continue 'work;
                    }
                }
                HelpOutcome::Idle => {
                    flusher.record::<PROFILED>(WorkerPhase::Scheduler, phase_started);
                }
            }
        }
        busy_spins = 0;

        let (id, task_prio, mut claimed, continuation, dispatch_ts) = {
            let lock_started = trace_now::<PROFILED>(job);
            let mut rt = lock(&job.state);
            let mut after_lock = flusher.record::<PROFILED>(WorkerPhase::LockWait, lock_started);

            if rt.aborted && rt.running == 0 {
                let actions = finalize_job_locked(job, shared, has_external, &mut rt, 0, 0);
                drop(rt);
                let finish = actions.finish;
                execute_finalize_actions(job, shared, actions, &[], &[], &mut garbage);
                return finish;
            }
            if shardag_graph::is_stopped_mask(job.preempt_flags.load(Ordering::Acquire)) {
                return false;
            }

            if !rt.aborted {
                // Strictly higher-ranked job preemption (`pool_top > current_prio`).
                // Running tasks observe `HigherPriority` live via `TaskContext`
                // comparing `shared.top_score` against `(job.tier, task_prio)`.
                if let Some(local_prio) = highest_ready(&rt) {
                    let pool_top =
                        (shared.top_score.load(Ordering::Acquire) >> PREEMPT_SCORE_SHIFT) as u32;
                    if pool_top > pack_score(job.tier, local_prio as u8) {
                        return false;
                    }
                }
                let ready_started = if PROFILED && job.options.collect_worker_trace {
                    Some(after_lock.unwrap_or_else(Instant::now))
                } else {
                    None
                };
                let taken = take_ready(&job.plan, &mut rt, job.options.order_shim, has_skip);
                if taken.is_none() {
                    flusher.record::<PROFILED>(WorkerPhase::ReadyScan, ready_started);
                    if rt.running == 0 && (!has_external || rt.awaiting_external == 0) {
                        let actions = finalize_job_locked(job, shared, has_external, &mut rt, 0, 0);
                        drop(rt);
                        let finish = actions.finish;
                        execute_finalize_actions(job, shared, actions, &[], &[], &mut garbage);
                        return finish;
                    }
                    let (wakes, _) = sync_job_in_pool(job, shared, &mut rt, 0, 0, false);
                    drop(rt);
                    fire_pool_wakes(&shared.cv, wakes);
                    return false;
                }
                // Pass `self_claims = 0` because this worker is already taking `taken`
                // and cannot also claim any `pending_wakes` unblocked while skipping.
                let (wakes, _) = sync_job_in_pool(job, shared, &mut rt, 0, 0, false);
                match taken {
                    Some(TakeResult::Ready(id)) => {
                        after_lock = flusher.record::<PROFILED>(WorkerPhase::Claim, ready_started);
                        let mut guard = RunningTask::new(job, shared);
                        guard.claim(&mut rt);
                        let task_prio = rt.priorities[id.index()];
                        if !has_external || !job.plan.tasks()[id.index()].is_external() {
                            guard.mark_cpu(&mut rt);
                            rt.max_concurrency = rt.max_concurrency.max(rt.running_cpu);
                        }
                        rt.state[id.index()] = TaskState::Running;
                        let continuation = rt.continuations[id.index()].take();
                        drop(rt);
                        fire_pool_wakes(&shared.cv, wakes);
                        (id, task_prio, guard, continuation, after_lock)
                    }
                    Some(TakeResult::CheckSkip(id)) => {
                        let mut guard = RunningTask::new(job, shared);
                        guard.claim(&mut rt);
                        let task_prio = rt.priorities[id.index()];
                        rt.state[id.index()] = TaskState::Running;
                        drop(rt);
                        fire_pool_wakes(&shared.cv, wakes);

                        let skip_started = trace_now::<PROFILED>(job);
                        let policy = job.plan.skip()[id.index()]
                            .as_ref()
                            .expect("CheckSkip only returned when policy exists");
                        let ctx = job.context.for_task_with_priority(id, task_prio);
                        let decision =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                policy.should_skip(&ctx)
                            }));
                        match decision {
                            Ok(false) => {
                                let after_skip = flusher
                                    .record::<PROFILED>(WorkerPhase::SkipCheck, skip_started);
                                rt = lock(&job.state);
                                if rt.aborted {
                                    let unblocked = release_resources(&job.plan, &mut rt, id);
                                    rt.state[id.index()] = TaskState::Pending;
                                    guard.release(&mut rt);
                                    let actions = finalize_job_locked(
                                        job,
                                        shared,
                                        has_external,
                                        &mut rt,
                                        unblocked,
                                        self_claims_for(job.compute.as_deref()),
                                    );
                                    drop(rt);
                                    let finish = actions.finish;
                                    execute_finalize_actions(
                                        job,
                                        shared,
                                        actions,
                                        &[],
                                        &[],
                                        &mut garbage,
                                    );
                                    if finish {
                                        return true;
                                    }
                                    continue 'work;
                                }
                                if !has_external || !job.plan.tasks()[id.index()].is_external() {
                                    guard.mark_cpu(&mut rt);
                                    rt.max_concurrency = rt.max_concurrency.max(rt.running_cpu);
                                }
                                let continuation = rt.continuations[id.index()].take();
                                (id, task_prio, guard, continuation, after_skip)
                            }
                            Ok(true) => {
                                let produced =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        policy.defaults(&ctx)
                                    }));
                                let write_res = produced.map(|values| {
                                    validate_and_write_outputs(&job.plan, &job.outputs, id, values)
                                });
                                let stale_cont;
                                let actions = {
                                    let mut rt = lock(&job.state);
                                    stale_cont = rt.continuations[id.index()].take();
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
                                            release_orphan_produced_outputs(
                                                &job.plan,
                                                &mut rt,
                                                id,
                                                &mut release_defaults,
                                                &mut release_named,
                                            );
                                            if !rt.aborted {
                                                ready_pushes +=
                                                    push_successors(&job.plan, &mut rt, id);
                                            }
                                        }
                                        Ok(Err(err)) => {
                                            handle_failure(
                                                job,
                                                &job.plan,
                                                &mut rt,
                                                id,
                                                job.plan.tasks()[id.index()].name(),
                                                err,
                                                job.options.failure_policy,
                                                &mut release_defaults,
                                                &mut release_named,
                                            );
                                        }
                                        Err(_) => {
                                            handle_failure(
                                                job,
                                                &job.plan,
                                                &mut rt,
                                                id,
                                                job.plan.tasks()[id.index()].name(),
                                                TaskError::new("skip default_outputs panicked"),
                                                job.options.failure_policy,
                                                &mut release_defaults,
                                                &mut release_named,
                                            );
                                        }
                                    }
                                    guard.release(&mut rt);
                                    finalize_job_locked(
                                        job,
                                        shared,
                                        has_external,
                                        &mut rt,
                                        ready_pushes,
                                        self_claims_for(job.compute.as_deref()),
                                    )
                                };
                                let finish = actions.finish;
                                execute_finalize_actions(
                                    job,
                                    shared,
                                    actions,
                                    &release_defaults,
                                    &release_named,
                                    &mut garbage,
                                );
                                if let Some(cont) = stale_cont {
                                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                        || drop(cont),
                                    ));
                                }
                                flusher.record::<PROFILED>(WorkerPhase::Skip, skip_started);
                                if finish {
                                    return true;
                                }
                                continue 'work;
                            }
                            Err(_) => {
                                let stale_cont;
                                let actions = {
                                    let mut rt = lock(&job.state);
                                    stale_cont = rt.continuations[id.index()].take();
                                    let unblocked = release_resources(&job.plan, &mut rt, id);
                                    collect_consumed_releases(
                                        &job.plan,
                                        &mut rt,
                                        id,
                                        &mut release_defaults,
                                        &mut release_named,
                                    );
                                    handle_failure(
                                        job,
                                        &job.plan,
                                        &mut rt,
                                        id,
                                        job.plan.tasks()[id.index()].name(),
                                        TaskError::new("skip predicate panicked"),
                                        job.options.failure_policy,
                                        &mut release_defaults,
                                        &mut release_named,
                                    );
                                    guard.release(&mut rt);
                                    finalize_job_locked(
                                        job,
                                        shared,
                                        has_external,
                                        &mut rt,
                                        unblocked,
                                        self_claims_for(job.compute.as_deref()),
                                    )
                                };
                                let finish = actions.finish;
                                execute_finalize_actions(
                                    job,
                                    shared,
                                    actions,
                                    &release_defaults,
                                    &release_named,
                                    &mut garbage,
                                );
                                if let Some(cont) = stale_cont {
                                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                        || drop(cont),
                                    ));
                                }
                                flusher.record::<PROFILED>(WorkerPhase::Skip, skip_started);
                                if finish {
                                    return true;
                                }
                                continue 'work;
                            }
                        }
                    }
                    None => unreachable!("handled above"),
                }
            } else {
                // `rt.aborted && rt.running > 0`: let other jobs use this worker.
                return false;
            }
        };

        if has_external && job.plan.tasks()[id.index()].is_external() {
            let finish = submit_external_task::<PROFILED>(
                worker,
                job,
                shared,
                id,
                task_prio,
                claimed,
                &mut release_defaults,
                &mut release_named,
                &mut garbage,
            );
            if finish {
                return true;
            }
            continue 'work;
        }

        if let Some(shim) = job.options.order_shim {
            perturb_order_delay(job, shim);
        }

        let dispatch_started = dispatch_ts;
        let ctx = job.context.for_task_with_priority(id, task_prio);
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
        let outcome = {
            let _trace = (PROFILED && job.options.collect_timings)
                .then(|| TaskTraceGuard::enter_job(job.job_id, id.index(), job.start));
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                job.plan.tasks()[id.index()].run_outcome_with_continuation(&ctx, continuation)
            }))
        };
        let after_task =
            if PROFILED && (job.options.collect_timings || job.options.collect_worker_trace) {
                Some(Instant::now())
            } else {
                None
            };
        let timing = timing.map(|scope| scope.finish_at(after_task.expect("clock read")));
        let finalize_started = after_task;

        // Validate and write Done outputs BEFORE locking `job.state`!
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
        let mut dropped_continuation: Option<TaskContinuation> = None;
        let mut rt = lock(&job.state);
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
                        release_orphan_produced_outputs(
                            &job.plan,
                            &mut rt,
                            id,
                            &mut release_defaults,
                            &mut release_named,
                        );
                        if rt.aborted {
                            unblocked
                        } else {
                            unblocked + push_successors(&job.plan, &mut rt, id)
                        }
                    }
                    Err(err) => {
                        handle_failure(
                            job,
                            &job.plan,
                            &mut rt,
                            id,
                            job.plan.tasks()[id.index()].name(),
                            err,
                            job.options.failure_policy,
                            &mut release_defaults,
                            &mut release_named,
                        );
                        unblocked
                    }
                }
            }
            DoneOutcome::Yield(continuation) => {
                let unblocked = release_resources(&job.plan, &mut rt, id);
                if rt.aborted {
                    dropped_continuation = Some(continuation);
                    collect_consumed_releases(
                        &job.plan,
                        &mut rt,
                        id,
                        &mut release_defaults,
                        &mut release_named,
                    );
                    unblocked
                } else {
                    release_defaults.clear();
                    release_named.clear();
                    rt.continuations[id.index()] = Some(continuation);
                    rt.state[id.index()] = TaskState::Pending;
                    push_ready(&mut rt, id);
                    unblocked + 1
                }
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
                propagate_skip(
                    &job.plan,
                    &mut rt,
                    id,
                    SkipReason::Pruned { task: id },
                    &mut release_defaults,
                    &mut release_named,
                );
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
                    job,
                    &job.plan,
                    &mut rt,
                    id,
                    job.plan.tasks()[id.index()].name(),
                    err,
                    job.options.failure_policy,
                    &mut release_defaults,
                    &mut release_named,
                );
                unblocked
            }
        };

        claimed.release(&mut rt);
        let actions = finalize_job_locked(
            job,
            shared,
            has_external,
            &mut rt,
            ready_pushes,
            self_claims_for(job.compute.as_deref()),
        );
        drop(rt);
        let finish = actions.finish;
        execute_finalize_actions(
            job,
            shared,
            actions,
            &release_defaults,
            &release_named,
            &mut garbage,
        );
        if let Some(cont) = dropped_continuation {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(cont)));
        }
        flusher.record::<PROFILED>(WorkerPhase::Finalize, finalize_started);
        if finish {
            return true;
        }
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
#[allow(clippy::too_many_arguments)]
fn handle_failure(
    job: &Job,
    plan: &CompiledPlan,
    rt: &mut Runtime,
    id: TaskId,
    name: &str,
    err: TaskError,
    policy: FailurePolicy,
    release_defaults: &mut Vec<TaskId>,
    release_named: &mut Vec<usize>,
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
            abort_locked(job, rt);
        }
        FailurePolicy::BranchSkip => {
            propagate_skip(
                plan,
                rt,
                id,
                SkipReason::Failed { task: id },
                release_defaults,
                release_named,
            );
        }
    }
}

#[cold]
#[inline(never)]
fn propagate_skip(
    plan: &CompiledPlan,
    rt: &mut Runtime,
    id: TaskId,
    reason: SkipReason,
    release_defaults: &mut Vec<TaskId>,
    release_named: &mut Vec<usize>,
) {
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
        debug_assert_ne!(
            rt.indegree[next.index()],
            0,
            "pending dependent of a skipped/pruned task cannot have indegree == 0"
        );
        rt.skipped.push(SkippedTask { id: next, reason });
        // Release dead-branch upstream outputs early. Producers still running
        // or awaiting external will drop their orphaned output in
        // `release_orphan_produced_outputs` upon finishing.
        collect_consumed_releases_append(plan, rt, next, release_defaults, release_named);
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
        debug_assert_ne!(
            rt.indegree[next.index()],
            0,
            "pending dependent must have non-zero indegree before predecessor completes"
        );
        rt.indegree[next.index()] -= 1;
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
    let ctx = job
        .context
        .for_task_with_priority(id, rt.priorities[id.index()]);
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
                        release_orphan_produced_outputs(
                            &job.plan,
                            rt,
                            id,
                            release_defaults,
                            release_named,
                        );
                    }
                    Err(err) => {
                        handle_failure(
                            job,
                            &job.plan,
                            rt,
                            id,
                            job.plan.tasks()[id.index()].name(),
                            err,
                            job.options.failure_policy,
                            release_defaults,
                            release_named,
                        );
                    }
                },
                Err(_) => {
                    handle_failure(
                        job,
                        &job.plan,
                        rt,
                        id,
                        job.plan.tasks()[id.index()].name(),
                        TaskError::new("skip default_outputs panicked"),
                        job.options.failure_policy,
                        release_defaults,
                        release_named,
                    );
                }
            }
            true
        }
        Err(_) => {
            collect_consumed_releases(&job.plan, rt, id, release_defaults, release_named);
            handle_failure(
                job,
                &job.plan,
                rt,
                id,
                job.plan.tasks()[id.index()].name(),
                TaskError::new("skip predicate panicked"),
                job.options.failure_policy,
                release_defaults,
                release_named,
            );
            true
        }
    }
}

fn build_admission_claim(
    resource_index: &HashMap<String, usize>,
    capacities: &[u64],
    demand: &BTreeMap<String, u64>,
) -> Result<Vec<u64>, RunError> {
    if demand.is_empty() {
        return Ok(Vec::new());
    }
    let mut claim: Option<Vec<u64>> = None;
    for (name, &requested) in demand {
        let Some(&idx) = resource_index.get(name) else {
            return Err(RunError::ResourceQuotaExceeded {
                resource: name.clone(),
                requested,
                capacity: 0,
            });
        };
        let capacity = capacities[idx];
        if requested > capacity {
            return Err(RunError::ResourceQuotaExceeded {
                resource: name.clone(),
                requested,
                capacity,
            });
        }
        if requested > 0 {
            claim.get_or_insert_with(|| vec![0u64; capacities.len()])[idx] = requested;
        }
    }
    Ok(claim.unwrap_or_default())
}

fn validate_and_write_outputs(
    plan: &CompiledPlan,
    outputs: &RwLock<OutputStore>,
    id: TaskId,
    values: TaskOutputs,
) -> Result<usize, TaskError> {
    validate_and_record_outputs_ref(
        plan.layout(),
        outputs,
        id,
        !plan.has_dependents()[id.index()],
        &plan.declared_outputs()[id.index()],
        &plan.id_output_ids()[id.index()],
        plan.default_consumer_counts(),
        plan.default_retained(),
        plan.named_consumer_counts(),
        plan.named_retained(),
        values,
    )
}

#[inline]
fn collect_consumed_releases(
    plan: &CompiledPlan,
    rt: &mut Runtime,
    id: TaskId,
    release_defaults: &mut Vec<TaskId>,
    release_named: &mut Vec<usize>,
) {
    release_defaults.clear();
    release_named.clear();
    collect_consumed_releases_append(plan, rt, id, release_defaults, release_named);
}

fn collect_consumed_releases_append(
    plan: &CompiledPlan,
    rt: &mut Runtime,
    id: TaskId,
    release_defaults: &mut Vec<TaskId>,
    release_named: &mut Vec<usize>,
) {
    for &producer in &plan.dep_default()[id.index()] {
        let count = &mut rt.default_consumer_counts[producer.index()];
        if *count > 0 {
            *count -= 1;
            if *count == 0
                && !plan.default_retained()[producer.index()]
                && rt.state[producer.index()] == TaskState::Done
            {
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
                    if *count == 0
                        && !plan.default_retained()[task.index()]
                        && rt.state[task.index()] == TaskState::Done
                    {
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
}

/// If a producer's downstream consumers were already skipped while the producer
/// was still running/awaiting external, drop its non-retained outputs right as
/// it finishes rather than pinning them in `OutputStore` until job end.
fn release_orphan_produced_outputs(
    plan: &CompiledPlan,
    rt: &mut Runtime,
    id: TaskId,
    release_defaults: &mut Vec<TaskId>,
    release_named: &mut Vec<usize>,
) {
    if !plan.has_dependents()[id.index()] {
        return;
    }
    let idx = id.index();
    if plan.default_consumer_counts()[idx] > 0
        && rt.default_consumer_counts[idx] == 0
        && !plan.default_retained()[idx]
    {
        release_defaults.push(id);
    }
    for &slot in &plan.producer_named_slots()[idx] {
        if plan.named_consumer_counts()[slot] > 0
            && rt.named_consumer_counts[slot] == 0
            && !plan.named_retained()[slot]
        {
            release_named.push(slot);
        }
    }
}

fn drop_released_outputs(
    outputs: &RwLock<OutputStore>,
    released_outputs_dropped: &AtomicUsize,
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
        if store.defaults.is_empty() && store.named.is_empty() {
            return;
        }
        for &producer in release_defaults {
            if let Some(slot) = store.defaults.get_mut(producer.index())
                && let Some(val) = slot.take()
            {
                garbage.push(val);
            }
        }
        for &slot_idx in release_named {
            if let Some(slot) = store.named.get_mut(slot_idx)
                && let Some(val) = slot.take()
            {
                garbage.push(val);
            }
        }
    }
    if !garbage.is_empty() {
        released_outputs_dropped.fetch_add(garbage.len(), Ordering::Relaxed);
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
    let mut unblocked = 0;
    for &resource in &plan.resource_use()[id.index()] {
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

/// Polling granularity while waiting on `job.done`, admission, or leases.
const POLL_SLICE: Duration = Duration::from_millis(5);

#[cold]
#[inline(never)]
fn recover_poisoned<T>(poisoned: std::sync::PoisonError<T>) -> T {
    poisoned.into_inner()
}

#[cold]
#[inline(never)]
fn perturb_order_delay(job: &Job, shim: OrderShim) {
    let bits = mix64(shim.seed ^ (job.state.lock().map(|rt| rt.order_counter).unwrap_or(0)));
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

#[cfg(test)]
mod admission_model_tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        fn range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
    }

    /// Independent brute-force conservative backfilling specification.
    fn ref_can_admit_pos(
        admission: &AdmissionState,
        pos: usize,
        draining: bool,
        shutdown: bool,
    ) -> bool {
        if shutdown || draining || admission.active_jobs >= admission.max_concurrent_jobs {
            return false;
        }
        let claim = &admission.pending[pos].claim;
        if !admission.claim_fits(claim) {
            return false;
        }
        if pos == 0 {
            return true;
        }
        if admission.capacities.is_empty() {
            return false;
        }
        let mut contested = vec![false; admission.capacities.len()];
        for i in 0..pos {
            let earlier = &admission.pending[i].claim;
            if earlier.is_empty() {
                return false;
            }
            let blocked = (0..admission.capacities.len()).any(|r| {
                earlier[r] > 0
                    && (contested[r]
                        || admission.used[r].saturating_add(earlier[r]) > admission.capacities[r])
            });
            if !blocked {
                return false;
            }
            for r in 0..admission.capacities.len() {
                if earlier[r] > 0 {
                    contested[r] = true;
                }
            }
        }
        claim
            .iter()
            .enumerate()
            .all(|(r, &req)| req == 0 || !contested[r])
    }

    fn make_claim(rng: &mut Rng, caps: &[u64]) -> Vec<u64> {
        if caps.is_empty() || rng.range(5) == 0 {
            return Vec::new();
        }
        caps.iter()
            .map(|&cap| {
                if rng.range(3) == 0 {
                    0
                } else {
                    rng.range(cap as usize + 1) as u64
                }
            })
            .collect()
    }

    #[test]
    fn admit_next_waiters_and_can_admit_claim_match_brute_force_model() {
        let mut rng = Rng(0x5eed_1234_abcd_ef01);
        for trial in 0..1000 {
            let dims = match trial % 5 {
                0 => 0,
                1 => 1,
                2 => 3,
                3 => 16,
                _ => 20, // exercises heap-allocated `contested` path (> 16)
            };
            let max_concurrent = 1 + rng.range(6);
            let mut cfg = AdmissionConfig::new(max_concurrent);
            for d in 0..dims {
                cfg = cfg.with_resource(format!("r{d}"), 1 + rng.range(6) as u64);
            }
            let mut pool = PoolIndex::new(&cfg);
            let mut ref_pool = PoolIndex::new(&cfg);

            // Seed some active resource usage.
            let initial_active = rng.range(max_concurrent + 1);
            for _ in 0..initial_active {
                let claim = make_claim(&mut rng, &pool.admission.capacities);
                if pool.admission.claim_fits(&claim) {
                    pool.alloc_slot(claim.clone());
                    ref_pool.alloc_slot(claim);
                }
            }

            // Seed pending waiters.
            let pending_len = rng.range(12);
            for id in 1..=pending_len as u64 {
                let claim = make_claim(&mut rng, &pool.admission.capacities);
                pool.admission.pending.push_back(PendingWaiter {
                    id,
                    claim: claim.clone(),
                });
                ref_pool
                    .admission
                    .pending
                    .push_back(PendingWaiter { id, claim });
            }

            let draining = rng.range(10) == 0;
            let shutdown = rng.range(10) == 0;
            if draining {
                pool.drain_count = 1;
                ref_pool.drain_count = 1;
            }
            pool.shutdown = shutdown;
            ref_pool.shutdown = shutdown;

            // 1. Check `can_admit_claim` for a fresh arriving claim.
            let probe = make_claim(&mut rng, &pool.admission.capacities);
            let actual_can = pool.admission.can_admit_claim(&probe, draining, shutdown);
            let pos = ref_pool.admission.pending.len();
            ref_pool.admission.pending.push_back(PendingWaiter {
                id: 9999,
                claim: probe,
            });
            let expected_can = ref_can_admit_pos(&ref_pool.admission, pos, draining, shutdown);
            ref_pool.admission.pending.pop_back();
            assert_eq!(actual_can, expected_can, "trial {trial} can_admit_claim");

            // 2. Compare `admit_next_waiters` against brute-force reference loop.
            let actual_granted = pool.admit_next_waiters();
            let mut ref_granted = false;
            let mut rpos = 0;
            while rpos < ref_pool.admission.pending.len() {
                if ref_can_admit_pos(&ref_pool.admission, rpos, draining, shutdown) {
                    let w = ref_pool.admission.pending.remove(rpos).unwrap();
                    let (slot, job_id) = ref_pool.alloc_slot(w.claim);
                    ref_pool.admission.granted.insert(w.id, (slot, job_id));
                    ref_granted = true;
                } else {
                    rpos += 1;
                }
            }

            assert_eq!(actual_granted, ref_granted, "trial {trial} granted flag");
            let mut actual_ids: Vec<u64> = pool.admission.granted.keys().copied().collect();
            let mut expected_ids: Vec<u64> = ref_pool.admission.granted.keys().copied().collect();
            actual_ids.sort_unstable();
            expected_ids.sort_unstable();
            assert_eq!(actual_ids, expected_ids, "trial {trial} granted ids");
            assert_eq!(
                pool.admission.used, ref_pool.admission.used,
                "trial {trial} resource usage"
            );
            assert_eq!(
                pool.admission.active_jobs, ref_pool.admission.active_jobs,
                "trial {trial} active jobs"
            );
            for d in 0..dims {
                assert!(pool.admission.used[d] <= pool.admission.capacities[d]);
            }
            assert!(pool.admission.active_jobs <= pool.admission.max_concurrent_jobs);
        }
    }
}
