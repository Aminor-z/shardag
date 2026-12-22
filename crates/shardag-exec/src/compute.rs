//! Shared CPU compute executor for scheduler nodes and intra-node parallel work.
//!
//! The executor owns one fixed set of compute threads. Two independent lanes
//! let primary and secondary fork/join phases overlap on the same threads
//! without serializing one behind the other. A lane hands each shard index out
//! exactly once through an atomic claim cursor, so a fast worker can take the
//! next shard instead of owning a fixed tail. `run` closes the lane and drains
//! its readers before the borrowed closure leaves the stack.
//!
//! A single lane is still single-flight; callers that need concurrent regions
//! use different lanes (`run` is lane 0, `run_secondary` is lane 1).
//!
//! # 每次派发的固定成本
//!
//! 领取是 `claimed` 上的 fetch_add，不是每个 shard 抢一把 `Mutex<VecDeque>`；完成只
//! 递增 `completed`，不给没人等待的条件变量发信号。caller 先领取、领不到才
//! park，绝不「先睡 100 µs 再领」，所以 helper 缺席时吞吐不会掉到一 shard /
//! 100 µs。空闲外部调度 worker 的 [`ComputeExecutor::try_help`] 也是 lock-free
//! 领取；`has_available_work` 只读原子量。

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

/// 池的线程数上限：再多只是与物理核争用。
const POOL_MAX_PARTS: usize = 64;
/// Maximum shard count for one dispatch. Shards may outnumber workers; this is
/// only a safety bound on the caller-supplied loop, not a worker budget.
const POOL_MAX_SHARDS: usize = 16 * 1024;
/// Maximum stages in one dispatch (fork/join phase barriers).
const POOL_MAX_STAGES: usize = 16;
const LANES: usize = 2;
const POOL_PARK_SLICE: Duration = Duration::from_millis(1);
/// caller 在 park 之前的自旋预算：短派发的 stage 屏障靠这段自旋立即翻转。
const CALLER_SPIN: u32 = 4_000;
/// caller 长时间等待完成时的轮询粒度。
const POLL_PARK: Duration = Duration::from_micros(50);
/// Staged dispatches use one claim cursor per stage; staged commits use 2.
const MAX_STAGES: usize = 16;

/// After a publish, owned workers keep spinning for this long (in addition to
/// `WORKER_SPIN`) so back-to-back dispatches inside one cycle never pay a futex
/// wake per phase. Idle cost is one bounded spin per burst.
const HOT_WINDOW_NANOS: u128 = 150_000;

/// owned worker 自旋耗尽后的等待粒度（正常路径由 publish condvar 立即唤醒）。
///
/// 实测把预算提到 2048 次并不会加快背靠背派发（futex 唤醒不在关键路径），
/// 反而让 8 个空闲 worker 吃掉约 0.7 个核；保持小预算。
const WORKER_SPIN: u32 = 64;
/// 死亡扫描的粒度（只在 owned pool 有 `dead` 表时才有代价）。
const DEATH_CHECK_EVERY: u32 = 256;

/// One internal compute-shard interval, relative to the owning run start.
///
/// `parent` is the opaque id of the scheduler task that called the executor. The
/// caller's helping shard has `worker == None`; pool shards carry the physical
/// compute worker index. Spans are recorded only while tracing is enabled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeSpan {
    pub parent: Option<usize>,
    pub lane: usize,
    pub shard: usize,
    pub worker: Option<usize>,
    pub start: Duration,
    pub end: Duration,
}

#[derive(Clone, Copy, Debug)]
struct TraceContext {
    parent: Option<usize>,
    origin: Instant,
}

thread_local! {
    static TRACE_CONTEXT: RefCell<Option<TraceContext>> = const { RefCell::new(None) };
}

/// Scope guard used by a scheduler around a profiled task body.
///
/// `origin` must be the same `Instant` used for the outer task timing so
/// compute shards and scheduler task bars share a time axis.
pub struct TaskTraceGuard {
    previous: Option<TraceContext>,
}

impl TaskTraceGuard {
    /// Mark the current thread as dispatching shards for task `parent`.
    ///
    /// The `origin` must match the scheduler's own task start so trace spans
    /// and task bars share one time axis.
    pub fn enter(parent: usize, origin: Instant) -> Self {
        let previous = TRACE_CONTEXT.with(|slot| {
            slot.replace(Some(TraceContext {
                parent: Some(parent),
                origin,
            }))
        });
        Self { previous }
    }
}

impl Drop for TaskTraceGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        TRACE_CONTEXT.with(|slot| {
            *slot.borrow_mut() = previous;
        });
    }
}

fn current_trace_context() -> Option<TraceContext> {
    TRACE_CONTEXT.with(|slot| *slot.borrow())
}

#[derive(Clone, Copy, Debug)]
struct TraceJob {
    parent: Option<usize>,
    origin: Instant,
}

/// Cache-line padded atomic wrapper for the fields every claiming worker
/// touches. `claimed`/`completed` are written by every shard, so sharing a line
/// with the read-mostly shape (`shards`/`stages`) makes 8 workers ping-pong the
/// same line on every claim.
#[repr(align(64))]
struct Padded<T>(T);

impl<T> std::ops::Deref for Padded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

struct Lane {
    /// Read-only during a dispatch; shared by every claimer.
    shape: Padded<(AtomicUsize, AtomicUsize)>,
    /// One fetch_add cursor per stage (padded; stage 0 is the hot one).
    /// Per-stage cursors keep the claim path a plain `fetch_add` instead of a
    /// CAS retry loop under 8-way contention.
    claimed: [Padded<AtomicUsize>; MAX_STAGES],
    /// Written by every shard completion (and read at stage barriers).
    completed: Padded<AtomicUsize>,
    /// Read by every helper; written once per dispatch entry/exit.
    readers: Padded<AtomicUsize>,
    epoch: AtomicU64,
    job: AtomicPtr<()>,
    closed: AtomicBool,
    /// Set when a shard body panicked: remaining stages are skipped and the
    /// caller resumes the panic after every reader leaves.
    aborted: Padded<AtomicBool>,
    /// Guards publication order: `job` may be swapped while `job_epoch` is 0;
    /// helpers only dereference it when `job_epoch == epoch`.
    job_epoch: AtomicU64,
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    /// Only used to unpark the caller once, when the queue is exhausted.
    /// A raw pointer is safe here: the caller keeps its own `Thread` alive
    /// until `readers` reaches zero, and this slot is cleared only afterwards.
    runner: AtomicPtr<thread::Thread>,
    /// First helper that exhausts the queue unparks the caller; the rest skip
    /// the (mutex-free but still syscall-bearing) unpark.
    runner_woken: Padded<AtomicBool>,
    run_lock: Mutex<()>,
}

impl Lane {
    fn new() -> Self {
        Self {
            shape: Padded((AtomicUsize::new(0), AtomicUsize::new(1))),
            claimed: std::array::from_fn(|_| Padded(AtomicUsize::new(0))),
            completed: Padded(AtomicUsize::new(0)),
            readers: Padded(AtomicUsize::new(0)),
            epoch: AtomicU64::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            closed: AtomicBool::new(true),
            aborted: Padded(AtomicBool::new(false)),
            job_epoch: AtomicU64::new(0),
            panic: Mutex::new(None),
            runner: AtomicPtr::new(std::ptr::null_mut()),
            runner_woken: Padded(AtomicBool::new(false)),
            run_lock: Mutex::new(()),
        }
    }

    #[inline]
    fn shards(&self) -> usize {
        let shape = &*self.shape;
        shape.0.load(Ordering::Acquire)
    }

    #[inline]
    fn stages(&self) -> usize {
        let shape = &*self.shape;
        shape.1.load(Ordering::Acquire)
    }

    #[inline]
    fn shards_relaxed(&self) -> usize {
        let shape = &*self.shape;
        shape.0.load(Ordering::Relaxed)
    }

    #[inline]
    fn stages_relaxed(&self) -> usize {
        let shape = &*self.shape;
        shape.1.load(Ordering::Relaxed)
    }

    #[inline]
    fn claimable_total_relaxed(&self) -> usize {
        self.shards_relaxed() * self.stages_relaxed()
    }

    /// Shards of any currently claimable stage. Zero means either the dispatch
    /// is done or the next stage barrier has not turned over yet.
    #[inline]
    fn claimable(&self) -> usize {
        if self.aborted.load(Ordering::Acquire) {
            return 0;
        }
        let shards = self.shards();
        if shards == 0 {
            return 0;
        }
        let stages = self.stages().min(MAX_STAGES);
        let completed = self.completed.load(Ordering::Acquire);
        let mut claimable = 0;
        for stage in 0..stages {
            if stage > 0 && completed < stage * shards {
                break;
            }
            let taken = self.claimed[stage].load(Ordering::Acquire);
            if taken < shards {
                claimable += shards - taken;
            }
        }
        claimable
    }

    /// Claim exactly one `(shard, stage)` pair, or `None` when the queue is
    /// empty or the next stage's barrier has not turned over yet.
    ///
    /// `fetch_add` on a per-stage cursor is unique by construction, so no CAS
    /// retry loop is needed. Stage `s` may only be claimed once every shard of
    /// stage `s-1` completed (`completed >= s*shards`) — the stage barrier.
    #[inline]
    fn claim(&self) -> Option<(usize, usize)> {
        if self.aborted.load(Ordering::Acquire) {
            return None;
        }
        // Callers either own the dispatch or already observed `job_epoch == epoch`
        // with Acquire, so the immutable-per-dispatch shape may be read Relaxed.
        let shards = self.shards_relaxed();
        if shards == 0 {
            return None;
        }
        let stages = self.stages_relaxed().min(MAX_STAGES);
        let completed = self.completed.load(Ordering::Acquire);
        for stage in 0..stages {
            if stage > 0 && completed < stage * shards {
                break;
            }
            if self.claimed[stage].load(Ordering::Relaxed) >= shards {
                continue;
            }
            let shard = self.claimed[stage].fetch_add(1, Ordering::AcqRel);
            if shard < shards {
                return Some((shard, stage));
            }
        }
        None
    }
}

struct PoolJob {
    f: *const (dyn Fn(usize, usize) + Sync),
    trace: Option<TraceJob>,
}

struct PoolShared {
    parts: usize,
    lanes: Vec<Lane>,
    dead: Vec<AtomicBool>,
    stop: AtomicBool,
    /// Sharded per-worker counters summed in `job_derefs()` to avoid bouncing
    /// one global cache line across every shard completion.
    job_derefs: Vec<Padded<AtomicU64>>,
    shard_mask: usize,
    trace_enabled: AtomicBool,
    /// Sharded trace buffers: owned worker `w` writes to `w & shard_mask`, and
    /// external/caller threads flush once per burst via a thread-local slot.
    trace_shards: Vec<Padded<Mutex<Vec<ComputeSpan>>>>,
    /// Non-owning workers (scheduler threads) that can help compute lanes.
    /// They are unparked on dispatch and poll `try_help` in their idle loop.
    wakers: Mutex<Vec<thread::Thread>>,
    /// Optional wake hook used to notify a condvar-based external scheduler.
    /// When set it replaces the per-thread `unpark` loop (one notify instead of
    /// one syscall per worker).
    /// Replaced by the scheduler at attach time; a rebuilt runner must take
    /// over wakeups from the previous one. The publish path clones the hook
    /// and drops the lock before calling it, so this is not re-entrant.
    wake_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// Fast flag avoiding `wake_hook` lock when no hook has been installed.
    has_wake_hook: AtomicBool,
    /// True once any waker was registered, so the no-hook path can skip the
    /// `wakers` lock entirely.
    has_wakers: AtomicBool,
    /// Optional flag observed by preemptible scheduler tasks. Set while a dispatch
    /// is in flight so a running task can yield at its next checkpoint.
    preempt_target: OnceLock<Arc<AtomicBool>>,
    /// Owned workers sleep on this pair; a dispatch publishes one `notify_all`
    /// only when at least one worker is actually asleep.
    publish_lock: Mutex<()>,
    publish_cv: Condvar,
    publish_sleepers: Padded<AtomicUsize>,
    /// Coarse time of the last publish, in nanoseconds since `origin`. Owned
    /// workers spin briefly while dispatches are back-to-back so a burst never
    /// pays a futex wake per dispatch, then park normally when the burst ends.
    origin: std::time::Instant,
    last_publish_nanos: AtomicU64,
}

pub struct ComputeExecutor {
    shared: Arc<PoolShared>,
    handles: Vec<thread::JoinHandle<()>>,
}

#[cold]
#[inline(never)]
fn recover_poisoned<T>(poisoned: std::sync::PoisonError<T>) -> T {
    poisoned.into_inner()
}

#[inline]
fn pool_lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(recover_poisoned)
}

#[inline]
fn caller_trace_slot() -> usize {
    thread_local! {
        static TRACE_SLOT: usize = {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            NEXT.fetch_add(1, Ordering::Relaxed)
        };
    }
    TRACE_SLOT.with(|slot| *slot)
}

#[inline]
fn shared_slot(shared: &PoolShared, worker: Option<usize>) -> usize {
    worker.unwrap_or_else(caller_trace_slot) & shared.shard_mask
}

#[cold]
#[inline(never)]
fn flush_trace(shared: &PoolShared, slot: usize, local: &mut Vec<ComputeSpan>) {
    if local.is_empty() {
        return;
    }
    let mut dst = pool_lock(&shared.trace_shards[slot]);
    if dst.is_empty() {
        std::mem::swap(&mut *dst, local);
    } else {
        dst.append(local);
    }
}

#[cold]
#[inline(never)]
fn wake_external_shared(shared: &PoolShared) {
    if shared.has_wake_hook.load(Ordering::Acquire) {
        let hook = pool_lock(&shared.wake_hook).clone();
        if let Some(hook) = hook {
            hook();
            return;
        }
    }
    if !shared.has_wakers.load(Ordering::Acquire) {
        return;
    }
    let wakers = pool_lock(&shared.wakers);
    for waker in wakers.iter() {
        waker.unpark();
    }
}

/// Wake parked owned workers; costless when nobody sleeps.
fn wake_parked(shared: &PoolShared) {
    if shared.publish_sleepers.load(Ordering::Acquire) > 0 {
        let _guard = pool_lock(&shared.publish_lock);
        shared.publish_cv.notify_all();
    }
}

/// Unpark the dispatch caller once per dispatch (first helper wins).
#[inline]
fn wake_caller(lane: &Lane) {
    if lane.runner_woken.swap(true, Ordering::AcqRel) {
        return;
    }
    let runner = lane.runner.load(Ordering::Acquire);
    if runner.is_null() {
        return;
    }
    // SAFETY: the caller keeps its `Thread` alive until `readers` reaches zero;
    // helpers only call this while holding a `LaneReader`.
    unsafe { &*runner }.unpark();
}

struct LaneReader<'a>(&'a AtomicUsize);

impl<'a> LaneReader<'a> {
    #[inline]
    fn new(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for LaneReader<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

// Per-thread nesting of compute dispatches. A task that is itself waiting for
// its own compute shards must not observe its own dispatch as preemption.
thread_local! {
    static LOCAL_DISPATCH_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct DispatchDepthGuard;

impl DispatchDepthGuard {
    #[inline]
    fn enter() -> Self {
        LOCAL_DISPATCH_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for DispatchDepthGuard {
    #[inline]
    fn drop(&mut self) {
        LOCAL_DISPATCH_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

/// True when the current thread is inside its own `run_on` dispatch.
///
/// Scheduler task bodies use this to avoid treating their own fork/join as a
/// preemption request (that would deadlock the dispatch).
#[inline]
pub fn local_dispatch_active() -> bool {
    LOCAL_DISPATCH_DEPTH.with(|depth| depth.get() > 0)
}

/// Clears the dispatch-wide preemption flag even if a shard panics.
///
/// The cloned handle is kept here so entering/exiting a dispatch needs no lock.
struct PreemptGuard(Option<Arc<AtomicBool>>);

impl Drop for PreemptGuard {
    fn drop(&mut self) {
        if let Some(target) = &self.0 {
            target.store(false, Ordering::Release);
        }
    }
}

impl ComputeExecutor {
    pub fn try_new(parts: usize) -> Result<Self, String> {
        Self::build(parts, true)
    }

    /// Create a lane-only executor. It owns no worker threads; an external
    /// scheduler (for example a DAG runner in `shardag_exec`) must call
    /// [`Self::try_help`] from its idle workers and register them with
    /// [`Self::register_waker`] so dispatches wake immediately.
    pub fn try_new_external(parts: usize) -> Result<Self, String> {
        Self::build(parts, false)
    }

    fn build(parts: usize, spawn_workers: bool) -> Result<Self, String> {
        if parts == 0 {
            return Err("ComputeExecutor 至少需要 1 个 worker".to_string());
        }
        let parts = parts.min(POOL_MAX_PARTS);
        let shard_count = parts.max(8).next_power_of_two();
        let shared = Arc::new(PoolShared {
            parts,
            lanes: (0..LANES).map(|_| Lane::new()).collect(),
            dead: (0..parts).map(|_| AtomicBool::new(false)).collect(),
            stop: AtomicBool::new(false),
            job_derefs: (0..shard_count)
                .map(|_| Padded(AtomicU64::new(0)))
                .collect(),
            shard_mask: shard_count - 1,
            trace_enabled: AtomicBool::new(false),
            trace_shards: (0..shard_count)
                .map(|_| Padded(Mutex::new(Vec::new())))
                .collect(),
            wakers: Mutex::new(Vec::new()),
            wake_hook: Mutex::new(None),
            has_wake_hook: AtomicBool::new(false),
            has_wakers: AtomicBool::new(false),
            preempt_target: OnceLock::new(),
            publish_lock: Mutex::new(()),
            publish_cv: Condvar::new(),
            publish_sleepers: Padded(AtomicUsize::new(0)),
            origin: std::time::Instant::now(),
            last_publish_nanos: AtomicU64::new(0),
        });
        let mut handles = Vec::with_capacity(if spawn_workers { parts } else { 0 });
        if spawn_workers {
            for w in 0..parts {
                let sh = Arc::clone(&shared);
                match thread::Builder::new()
                    .name(format!("compute-{w}"))
                    .spawn(move || worker(w, sh))
                {
                    Ok(handle) => handles.push(handle),
                    Err(err) => {
                        shared.stop.store(true, Ordering::Release);
                        for handle in handles {
                            handle.thread().unpark();
                            let _ = handle.join();
                        }
                        return Err(format!("spawn compute worker 失败: {err}"));
                    }
                }
            }
        }
        Ok(Self { shared, handles })
    }

    /// Register an external worker that should be unparked when a new
    /// dispatch is published. The worker is responsible for polling
    /// [`Self::try_help`] while it has no scheduler task.
    pub fn register_waker(&self, thread: thread::Thread) {
        let mut wakers = pool_lock(&self.shared.wakers);
        if !wakers.iter().any(|waker| waker.id() == thread.id()) {
            wakers.push(thread);
            self.shared.has_wakers.store(true, Ordering::Release);
        }
    }

    pub fn trace_enabled(&self) -> bool {
        self.shared.trace_enabled.load(Ordering::Acquire)
    }

    pub fn parts(&self) -> usize {
        self.shared.parts
    }

    pub fn set_trace_enabled(&self, enabled: bool) {
        self.shared.trace_enabled.store(enabled, Ordering::Release);
    }

    pub fn take_trace(&self) -> Vec<ComputeSpan> {
        let mut out = Vec::new();
        for shard in &self.shared.trace_shards {
            let mut guard = pool_lock(shard);
            if !guard.is_empty() {
                if out.is_empty() {
                    std::mem::swap(&mut out, &mut *guard);
                } else {
                    out.append(&mut *guard);
                }
            }
        }
        out
    }

    pub fn clear_trace(&self) {
        for shard in &self.shared.trace_shards {
            pool_lock(shard).clear();
        }
    }

    /// Lane 0: primary generic intra-node parallel work.
    pub fn run<F: Fn(usize) + Sync>(&self, parts: usize, f: F) {
        self.run_on(0, parts, f);
    }

    /// Lane 1: secondary fork/join work. Lane 1 can progress while lane 0 is busy.
    pub fn run_secondary<F: Fn(usize) + Sync>(&self, parts: usize, f: F) {
        self.run_on(1, parts, f);
    }

    /// Lane 0 multi-stage dispatch: stage `s` starts only after every shard of
    /// stages `0..=s-1` finished (a phase barrier).
    pub fn run_staged<F: Fn(usize, usize) + Sync>(&self, parts: usize, stages: usize, f: F) {
        self.run_on_staged(0, parts, stages, f);
    }

    /// Lane 1 multi-stage dispatch (secondary fork/join phase barriers).
    pub fn run_secondary_staged<F: Fn(usize, usize) + Sync>(
        &self,
        parts: usize,
        stages: usize,
        f: F,
    ) {
        self.run_on_staged(1, parts, stages, f);
    }

    /// Whether any active lane still has a shard that no worker has claimed.
    ///
    /// The unified scheduler uses this as a liveness gate: an idle scheduler
    /// worker must not park while claimable compute work exists.
    #[inline]
    pub fn has_available_work(&self) -> bool {
        if self.shared.stop.load(Ordering::Acquire) {
            return false;
        }
        self.shared.lanes.iter().any(|lane| {
            !lane.closed.load(Ordering::Acquire)
                && lane.epoch.load(Ordering::Acquire) != 0
                && lane.claimable() > 0
        })
    }

    /// Install a hook used by an external scheduler to wake its own waiting workers.
    ///
    /// Last attached runner owns wakeups; replaces a stale hook from a
    /// previous scheduler build.
    pub fn set_wake_hook(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        *pool_lock(&self.shared.wake_hook) = Some(hook);
        self.shared.has_wake_hook.store(true, Ordering::Release);
    }

    /// Record the task-level preemption flag used by cooperative checkpoints.
    ///
    /// Attach once; a second call is ignored.
    pub fn set_preempt_target(&self, target: Arc<AtomicBool>) {
        let _ = self.shared.preempt_target.set(target);
    }

    /// Wake outside helpers. When the scheduler installed a wake hook (condvar
    /// based), a single notify replaces one `unpark` syscall per worker.
    fn wake_external(&self) {
        wake_external_shared(&self.shared);
    }

    /// Wake parked owned workers after a publish. Costless when nobody sleeps.
    fn wake_pool(&self) {
        self.shared.last_publish_nanos.store(
            self.shared.origin.elapsed().as_nanos() as u64,
            Ordering::Relaxed,
        );
        if self.shared.publish_sleepers.load(Ordering::Acquire) > 0 {
            let _guard = pool_lock(&self.shared.publish_lock);
            self.shared.publish_cv.notify_all();
        }
    }

    /// Run unclaimed shards from either active lane, if any.
    pub fn try_help(&self, worker: usize) -> bool {
        self.try_help_limited(worker, usize::MAX)
    }

    /// Run at most one unclaimed shard, then return to the external scheduler.
    #[inline]
    pub fn try_help_one(&self, worker: usize) -> bool {
        self.try_help_limited(worker, 1)
    }

    fn try_help_limited(&self, worker: usize, max_shards: usize) -> bool {
        if self.shared.stop.load(Ordering::Acquire) {
            return false;
        }
        for (lane_index, lane) in self.shared.lanes.iter().enumerate() {
            if lane.closed.load(Ordering::Acquire) {
                continue;
            }
            let epoch = lane.epoch.load(Ordering::Acquire);
            if epoch == 0 || lane.job_epoch.load(Ordering::Acquire) != epoch {
                continue;
            }
            let raw = lane.job.load(Ordering::Acquire);
            if raw.is_null() {
                continue;
            }
            // Keep the stack job alive until this helper has finished using it.
            let _reader = LaneReader::new(&lane.readers);
            if lane.closed.load(Ordering::Acquire)
                || lane.job_epoch.load(Ordering::Acquire) != epoch
            {
                continue;
            }
            let job = unsafe { &*(raw as *const PoolJob) };
            let slot = shared_slot(&self.shared, Some(worker));
            let mut local_trace = Vec::new();
            let mut ran = false;
            let mut ran_count = 0usize;
            let mut waits = 0u32;
            loop {
                match lane.claim() {
                    Some((shard, stage)) => {
                        if lane.closed.load(Ordering::Acquire)
                            || lane.job_epoch.load(Ordering::Acquire) != epoch
                        {
                            break;
                        }
                        run_shard(
                            &self.shared,
                            job,
                            lane,
                            lane_index,
                            shard,
                            stage,
                            Some(worker),
                            slot,
                            &mut local_trace,
                        );
                        ran = true;
                        ran_count += 1;
                        waits = 0;
                        if ran_count >= max_shards {
                            flush_trace(&self.shared, slot, &mut local_trace);
                            return true;
                        }
                    }
                    None => {
                        if waits < 256
                            && !lane.closed.load(Ordering::Acquire)
                            && lane.claimable() > 0
                            && lane.completed.load(Ordering::Acquire)
                                < lane.claimable_total_relaxed()
                        {
                            waits += 1;
                            std::hint::spin_loop();
                            continue;
                        }
                        break;
                    }
                }
            }
            if ran {
                flush_trace(&self.shared, slot, &mut local_trace);
                return true;
            }
        }
        false
    }

    fn run_on<F: Fn(usize) + Sync>(&self, lane_index: usize, parts: usize, f: F) {
        self.run_on_staged(lane_index, parts, 1, move |shard, _stage| f(shard));
    }

    fn run_on_staged<F: Fn(usize, usize) + Sync>(
        &self,
        lane_index: usize,
        parts: usize,
        stages: usize,
        f: F,
    ) {
        let preempt = self.shared.preempt_target.get().cloned();
        if let Some(target) = &preempt {
            target.store(true, Ordering::Release);
        }
        let _preempt = PreemptGuard(preempt);
        let _dispatch_depth = DispatchDepthGuard::enter();
        let lane = &self.shared.lanes[lane_index];
        let _single_flight = pool_lock(&lane.run_lock);
        // `parts` is the number of shards, not the number of worker threads.
        // A caller may hand out more shards than there are workers; the atomic
        // claim cursor lets the workers drain them without leaving holes.
        let parts = parts.clamp(1, POOL_MAX_SHARDS);
        let stages = stages.clamp(1, POOL_MAX_STAGES);
        let total = parts * stages;
        let f_ref: &(dyn Fn(usize, usize) + Sync) = &f;
        // SAFETY: `run_on_staged` closes the lane and drains `readers` before
        // returning, so no worker can dereference this stack job afterwards.
        let f_static: &'static (dyn Fn(usize, usize) + Sync) =
            unsafe { std::mem::transmute(f_ref) };
        let trace = self
            .shared
            .trace_enabled
            .load(Ordering::Acquire)
            .then(current_trace_context)
            .flatten()
            .map(|context| TraceJob {
                parent: context.parent,
                origin: context.origin,
            });
        let job = PoolJob { f: f_static, trace };
        let caller_thread = thread::current();
        // SAFETY: `caller_thread` outlives the dispatch; helpers only read this
        // slot while holding a `LaneReader`, and `readers` is drained before
        // the slot is cleared below.
        lane.runner.store(
            &caller_thread as *const thread::Thread as *mut thread::Thread,
            Ordering::Release,
        );
        lane.runner_woken.store(false, Ordering::Release);
        let epoch = lane.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        lane.closed.store(false, Ordering::Release);
        let shape = &*lane.shape;
        shape.0.store(parts, Ordering::Release);
        shape.1.store(stages, Ordering::Release);
        for cursor in &lane.claimed[..stages] {
            cursor.store(0, Ordering::Release);
        }
        lane.completed.store(0, Ordering::Release);
        lane.aborted.store(false, Ordering::Release);
        // Publish the pointer before its epoch. A worker that observes the
        // old epoch value retries instead of dereferencing a pointer from the
        // previous dispatch.
        lane.job_epoch.store(0, Ordering::Release);
        lane.job
            .store(&job as *const PoolJob as *mut (), Ordering::Release);
        lane.job_epoch.store(epoch, Ordering::Release);
        self.wake_external();
        self.wake_pool();
        // The caller is also a compute resource: it claims and runs shards
        // before it parks, so a missing/slow helper never turns into a
        // 100 µs-per-shard stall. Short dispatches never sleep at all.
        let caller_slot = shared_slot(&self.shared, None);
        let mut local_trace = Vec::new();
        let mut spins = 0u32;
        let mut died: Option<usize> = None;
        let mut caller_shards = 0u32;
        loop {
            while let Some((shard, stage)) = lane.claim() {
                run_shard(
                    &self.shared,
                    &job,
                    lane,
                    lane_index,
                    shard,
                    stage,
                    None,
                    caller_slot,
                    &mut local_trace,
                );
                spins = 0;
                caller_shards = caller_shards.wrapping_add(1);
                // A long stage must keep waking helpers that fell asleep
                // between publishes; one nudge per 16 shards is noise.
                if caller_shards % 16 == 0 && lane.claimable() > 0 {
                    self.wake_external();
                    wake_parked(&self.shared);
                }
            }
            if lane.completed.load(Ordering::Acquire) >= total
                || lane.aborted.load(Ordering::Acquire)
            {
                break;
            }
            if !self.shared.dead.is_empty() && spins % DEATH_CHECK_EVERY == 0 {
                if let Some(worker) = self
                    .shared
                    .dead
                    .iter()
                    .position(|dead| dead.load(Ordering::Acquire))
                {
                    died.get_or_insert(worker);
                    break;
                }
            }
            if spins < CALLER_SPIN {
                spins += 1;
                std::hint::spin_loop();
                // Stage barriers turn over without a wake, but a helper that
                // parked after the first publish still needs a nudge.
                if spins % 64 == 0 && lane.claimable() > 0 {
                    self.wake_external();
                    wake_parked(&self.shared);
                }
            } else {
                thread::park_timeout(POLL_PARK);
            }
        }
        flush_trace(&self.shared, caller_slot, &mut local_trace);
        // No new shard can be claimed once the lane is closing; wait until
        // every worker that may touch the job has left before dropping it.
        lane.closed.store(true, Ordering::Release);
        while lane.readers.load(Ordering::Acquire) > 0 {
            if died.is_none() && !self.shared.dead.is_empty() {
                if let Some(worker) = self
                    .shared
                    .dead
                    .iter()
                    .position(|dead| dead.load(Ordering::Acquire))
                {
                    died = Some(worker);
                }
            }
            if spins < CALLER_SPIN {
                spins += 1;
                std::hint::spin_loop();
            } else {
                thread::park_timeout(POOL_PARK_SLICE);
            }
        }
        lane.job_epoch.store(0, Ordering::Release);
        lane.job.store(std::ptr::null_mut(), Ordering::Release);
        lane.runner.store(std::ptr::null_mut(), Ordering::Release);
        if lane.aborted.load(Ordering::Acquire) {
            resume_lane_panic(lane);
        }
        if let Some(worker) = died {
            panic_worker_died(worker, parts);
        }
    }

    pub fn job_derefs(&self) -> u64 {
        self.shared
            .job_derefs
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .sum()
    }
}

#[cold]
#[inline(never)]
fn record_panic(lane: &Lane, payload: Box<dyn std::any::Any + Send>) {
    // Abort the rest of the dispatch first: a stage body that panicked must
    // not let the next stage run on half-written state.
    lane.aborted.store(true, Ordering::Release);
    let mut panic_slot = pool_lock(&lane.panic);
    if panic_slot.is_none() {
        *panic_slot = Some(payload);
    }
}

#[cold]
#[inline(never)]
fn resume_lane_panic(lane: &Lane) {
    let payload = pool_lock(&lane.panic).take();
    if let Some(payload) = payload {
        resume_unwind(payload);
    }
}

#[cold]
#[inline(never)]
fn panic_worker_died(worker: usize, parts: usize) -> ! {
    panic!(
        "ComputeExecutor 并行池 worker {worker} 已退出，无法完成本次任务（parts={parts}）"
    );
}

#[cold]
#[inline(never)]
fn record_compute_span(
    trace: TraceJob,
    lane_index: usize,
    shard: usize,
    worker: Option<usize>,
    start: Duration,
    local_trace: &mut Vec<ComputeSpan>,
) {
    let end = trace.origin.elapsed();
    local_trace.push(ComputeSpan {
        parent: trace.parent,
        lane: lane_index,
        shard,
        worker,
        start,
        end,
    });
}

#[allow(clippy::too_many_arguments)]
fn run_shard(
    shared: &PoolShared,
    job: &PoolJob,
    lane: &Lane,
    lane_index: usize,
    shard: usize,
    stage: usize,
    worker: Option<usize>,
    slot: usize,
    local_trace: &mut Vec<ComputeSpan>,
) {
    // SAFETY: the closure lives until the dispatcher drains readers, and the
    // caller only closes the lane after every shard has been claimed.
    let f = unsafe { &*job.f };
    shared.job_derefs[slot].fetch_add(1, Ordering::Relaxed);
    let trace_start = job.trace.map(|trace| trace.origin.elapsed());
    let mut panicked = false;
    let _ = catch_unwind(AssertUnwindSafe(|| f(shard, stage))).map_err(|payload| {
        panicked = true;
        record_panic(lane, payload);
    });
    if let (Some(trace), Some(start)) = (job.trace, trace_start) {
        record_compute_span(trace, lane_index, shard, worker, start, local_trace);
    }
    let done = lane.completed.fetch_add(1, Ordering::Release) + 1;
    let shards = lane.shards_relaxed();
    let total = shards * lane.stages_relaxed();
    if worker.is_some() && (done >= total || panicked) {
        wake_caller(lane);
        return;
    }
    // A stage barrier just flipped: helpers that scanned an empty queue while
    // waiting for it may have parked, and nobody publishes after stage 0.
    if shards > 0 && done % shards == 0 && done < total && !lane.aborted.load(Ordering::Acquire) {
        wake_external_shared(shared);
        wake_parked(shared);
    }
}

impl Drop for ComputeExecutor {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        {
            let _guard = pool_lock(&self.shared.publish_lock);
            self.shared.publish_cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

fn worker(w: usize, sh: Arc<PoolShared>) {
    struct WorkerExit {
        worker: usize,
        shared: Arc<PoolShared>,
    }
    impl Drop for WorkerExit {
        fn drop(&mut self) {
            self.shared.dead[self.worker].store(true, Ordering::Release);
        }
    }
    let _exit = WorkerExit {
        worker: w,
        shared: Arc::clone(&sh),
    };

    let slot = shared_slot(&sh, Some(w));
    let mut local_trace = Vec::new();
    let mut spins = 0u32;
    loop {
        let mut worked = false;
        for (index, lane) in sh.lanes.iter().enumerate() {
            if lane.closed.load(Ordering::Acquire) {
                continue;
            }
            let epoch = lane.epoch.load(Ordering::Acquire);
            if epoch == 0 || lane.job_epoch.load(Ordering::Acquire) != epoch {
                continue;
            }
            let raw = lane.job.load(Ordering::Acquire);
            if raw.is_null() {
                continue;
            }
            // SAFETY: `job_epoch` was observed for this epoch and the caller
            // keeps the stack job alive until `readers` reaches zero.
            let job = unsafe { &*(raw as *const PoolJob) };
            let _reader = LaneReader::new(&lane.readers);
            if lane.closed.load(Ordering::Acquire)
                || lane.job_epoch.load(Ordering::Acquire) != epoch
            {
                continue;
            }
            while let Some((shard, stage)) = lane.claim() {
                if lane.closed.load(Ordering::Acquire)
                    || lane.job_epoch.load(Ordering::Acquire) != epoch
                {
                    break;
                }
                run_shard(
                    &sh,
                    job,
                    lane,
                    index,
                    shard,
                    stage,
                    Some(w),
                    slot,
                    &mut local_trace,
                );
            }
            flush_trace(&sh, slot, &mut local_trace);
            worked = true;
        }
        if sh.stop.load(Ordering::Acquire) {
            return;
        }
        if !worked {
            spins = spins.saturating_add(1);
            if spins <= WORKER_SPIN {
                std::hint::spin_loop();
                continue;
            }
            if (spins - WORKER_SPIN) % 64 == 1 {
                let since_publish = sh
                    .origin
                    .elapsed()
                    .as_nanos()
                    .saturating_sub(sh.last_publish_nanos.load(Ordering::Relaxed) as u128);
                if since_publish < HOT_WINDOW_NANOS {
                    std::hint::spin_loop();
                    continue;
                }
            } else {
                std::hint::spin_loop();
                continue;
            }
            // Sleep until a dispatch publishes. The lock is only taken to
            // make the sleeper registration visible to `wake_pool`, so no
            // wake can be lost between the check and the wait.
            let guard = pool_lock(&sh.publish_lock);
            sh.publish_sleepers.fetch_add(1, Ordering::AcqRel);
            drop(
                sh.publish_cv
                    .wait_timeout(guard, POOL_PARK_SLICE)
                    .unwrap_or_else(recover_poisoned),
            );
            sh.publish_sleepers.fetch_sub(1, Ordering::AcqRel);
            spins = 0;
        } else {
            spins = 0;
        }
    }
}

/// 惰性取得池：线程 spawn 失败或只有 1 个 worker 时返回 `None`（串行兜底，
/// 不 panic）。池按 `store_workers` 建一次；当 runtime 已注入共享 executor
/// 时直接使用它。
pub fn compute_pool<'a>(
    cell: &'a OnceLock<Option<ComputeExecutor>>,
    shared: Option<&'a Arc<ComputeExecutor>>,
    store_workers: usize,
    workers: usize,
) -> Option<&'a ComputeExecutor> {
    let parts = store_workers.clamp(1, POOL_MAX_PARTS);
    let wanted = workers.max(1).min(parts);
    if wanted <= 1 {
        return None;
    }
    if let Some(shared) = shared {
        return Some(shared.as_ref());
    }
    cell.get_or_init(|| ComputeExecutor::try_new(parts).ok())
        .as_ref()
}
