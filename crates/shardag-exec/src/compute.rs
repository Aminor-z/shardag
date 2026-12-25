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

use std::cell::Cell;
use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use shardag_graph::CancelSignal;

/// 池的线程数上限：再多只是与物理核争用。
const POOL_MAX_PARTS: usize = 64;
/// Maximum shard count for one dispatch. Shards may outnumber workers; this is
/// only a safety bound on the caller-supplied loop, not a worker budget.
const POOL_MAX_SHARDS: usize = 16 * 1024;
/// Maximum stages in one dispatch (fork/join phase barriers).
const POOL_MAX_STAGES: usize = 16;
const LANES: usize = 2;
/// caller 在 park 之前的自旋预算：短派发的 stage 屏障靠这段自旋立即翻转。
const CALLER_SPIN: u32 = 4_000;
/// caller 长时间等待完成时的轮询粒度。
const POLL_PARK: Duration = Duration::from_micros(50);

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
/// `job_id` identifies the owning `DagRunner` job when recorded inside a
/// profiled DAG run (`None` for standalone [`TaskTraceGuard::enter`]). `parent`
/// is the opaque id of the scheduler task that called the executor. The
/// caller's helping shard has `worker == None`; pool shards carry the physical
/// compute worker index. Spans are recorded only while tracing is enabled.
/// When a dispatch exceeds `POOL_MAX_SHARDS`, `shard` identifies the
/// auto-chunked shard index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeSpan {
    pub job_id: Option<u64>,
    pub parent: Option<usize>,
    pub lane: usize,
    pub shard: usize,
    pub worker: Option<usize>,
    pub start: Duration,
    pub end: Duration,
}

#[derive(Clone, Copy, Debug)]
struct TraceContext {
    job_id: Option<u64>,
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
        Self::enter_with_job(None, parent, origin)
    }

    /// Mark the current thread as dispatching shards for task `parent` within
    /// `job_id`, allowing concurrent profiled runs to isolate their spans via
    /// [`ComputeExecutor::take_trace_for_job`].
    pub fn enter_job(job_id: u64, parent: usize, origin: Instant) -> Self {
        Self::enter_with_job(Some(job_id), parent, origin)
    }

    fn enter_with_job(job_id: Option<u64>, parent: usize, origin: Instant) -> Self {
        let previous = TRACE_CONTEXT.with(|slot| {
            slot.replace(Some(TraceContext {
                job_id,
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
    job_id: Option<u64>,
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
    claimed: [Padded<AtomicUsize>; POOL_MAX_STAGES],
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
    /// Set when a preemptible dispatch's caller cancellation flag became true.
    preempted: Padded<AtomicBool>,
    /// Optional borrowed caller cancel flag valid while `_reader` is held;
    /// cleared in `LaneCloseGuard::drop` after draining all readers.
    /// When `cancel_mask == 0`, points to `AtomicBool`; otherwise points to `AtomicU8`.
    cancel: AtomicPtr<()>,
    cancel_mask: AtomicU8,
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
            preempted: Padded(AtomicBool::new(false)),
            cancel: AtomicPtr::new(std::ptr::null_mut()),
            cancel_mask: AtomicU8::new(0),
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

    /// Shards of any currently claimable stage. Zero means either the dispatch
    /// is done or the next stage barrier has not turned over yet.
    #[inline]
    fn claimable(&self) -> usize {
        let shards = self.shards();
        if shards == 0 {
            return 0;
        }
        let stages = self.stages().min(POOL_MAX_STAGES);
        let completed = self.completed.load(Ordering::SeqCst);
        // Check `aborted` AFTER `completed` (SeqCst pairs with `run_shard`
        // `completed.fetch_add(Release)` + `fence(SeqCst)` + `pool_waiters.load(SeqCst)`).
        if self.aborted.load(Ordering::Acquire) || self.preempted.load(Ordering::Acquire) {
            return 0;
        }
        let stage = completed / shards;
        if stage >= stages {
            return 0;
        }
        let taken = self.claimed[stage].load(Ordering::Relaxed);
        shards.saturating_sub(taken)
    }

    /// Claim exactly one `(shard, stage)` pair, or `None` when the queue is
    /// empty or the next stage's barrier has not turned over yet.
    ///
    /// `fetch_add` on a per-stage cursor is unique by construction, so no CAS
    /// retry loop is needed. Stage `s` may only be claimed once every shard of
    /// stage `s-1` completed (`completed >= s*shards`) — the stage barrier.
    #[inline]
    fn claim(&self) -> Option<(usize, usize)> {
        // Callers either own the dispatch or already observed `job_epoch == epoch`
        // with Acquire, so the immutable-per-dispatch shape may be read Relaxed.
        let shards = self.shards_relaxed();
        if shards == 0 {
            return None;
        }
        let stages = self.stages_relaxed().min(POOL_MAX_STAGES);
        let completed = self.completed.load(Ordering::Acquire);
        // Check `aborted` AFTER `completed` (Acquire): `record_panic` stores
        // `aborted = true (Release)` before `completed.fetch_add(1, Release)`,
        // preventing stage `s+1` from running after a panic in stage `s`.
        if self.aborted.load(Ordering::Acquire) || self.preempted.load(Ordering::Acquire) {
            return None;
        }
        let stage = completed / shards;
        if stage >= stages {
            return None;
        }
        if self.claimed[stage].load(Ordering::Relaxed) >= shards {
            return None;
        }
        let shard = self.claimed[stage].fetch_add(1, Ordering::Relaxed);
        if shard < shards {
            Some((shard, stage))
        } else {
            None
        }
    }
}

/// Result of a non-blocking single-shard cooperative help attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelpOutcome {
    /// Executed one shard (more may remain).
    Helped,
    /// A lane is open with claimable work, though no shard could be claimed yet.
    Busy,
    /// No active lane currently has claimable work.
    Idle,
}

type WakeHookFn = Arc<dyn Fn() + Send + Sync>;

struct WakeHooksState {
    next_id: u64,
    /// Manual single-hook slot used by [`ComputeExecutor::set_wake_hook`]
    /// (last call replaces previous manual hook).
    single: Option<WakeHookFn>,
    /// Multi-runner registered hooks; all attached runners are notified.
    registered: Vec<(u64, WakeHookFn)>,
    /// Snapshot rebuilt only on register/unregister so wakes allocate nothing.
    registered_snapshot: Arc<[WakeHookFn]>,
}

impl Default for WakeHooksState {
    fn default() -> Self {
        Self {
            next_id: 0,
            single: None,
            registered: Vec::new(),
            registered_snapshot: Arc::from([]),
        }
    }
}

impl WakeHooksState {
    fn rebuild_snapshot(&mut self) {
        self.registered_snapshot = self
            .registered
            .iter()
            .map(|(_, hook)| Arc::clone(hook))
            .collect();
    }
}

#[derive(Default)]
struct PreemptState {
    next_id: u64,
    active: usize,
    /// Manual single-target slot used by [`ComputeExecutor::set_preempt_target`].
    single: Option<Arc<AtomicBool>>,
    /// Multi-runner registered targets; every attached runner observes preemption.
    registered: Vec<(u64, Arc<AtomicBool>)>,
}

impl PreemptState {
    fn set_all(&self, value: bool) {
        if let Some(target) = &self.single {
            target.store(value, Ordering::Release);
        }
        for (_, target) in &self.registered {
            target.store(value, Ordering::Release);
        }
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
    /// Optional wake hooks installed by external schedulers. Supports one manual
    /// replacement slot ([`ComputeExecutor::set_wake_hook`]) plus any number of
    /// independently registered hooks ([`ComputeExecutor::register_wake_hook`])
    /// so multiple `DagRunner` pools can share one executor without clobbering
    /// each other. When any hook is installed, it replaces the per-thread
    /// `unpark` loop for [`ComputeExecutor::register_waker`]. Locks are always
    /// dropped before invoking hooks.
    wake_hooks: Mutex<WakeHooksState>,
    /// Fast flag avoiding `wake_hooks` lock when no hook has been installed.
    has_wake_hook: AtomicBool,
    /// True once any waker was registered, so the no-hook path can skip the
    /// `wakers` lock entirely.
    has_wakers: AtomicBool,
    /// Flags observed by preemptible scheduler tasks across all attached runners.
    /// Active dispatch count prevents one lane finishing early from clearing
    /// preemption while the other lane is still running.
    preempt_targets: Mutex<PreemptState>,
    /// Number of currently published dispatches across all lanes.
    active_dispatches: Padded<AtomicUsize>,
    /// True when this executor spawned its own worker threads.
    has_owned_workers: bool,
    /// Owned workers sleep on this pair; a dispatch publishes one `notify_all`
    /// only when at least one worker is actually asleep.
    publish_lock: Mutex<()>,
    publish_cv: Condvar,
    publish_seq: Padded<AtomicU64>,
    publish_sleepers: Padded<AtomicUsize>,
    /// Coarse time of the last publish, in nanoseconds since `origin`. Owned
    /// workers spin briefly while dispatches are back-to-back so a burst never
    /// pays a futex wake per dispatch, then park normally when the burst ends.
    origin: std::time::Instant,
    last_publish_nanos: Padded<AtomicU64>,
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
    let raw = match worker {
        Some(w) => w,
        None => caller_trace_slot().wrapping_add((shared.shard_mask + 1) >> 1),
    };
    raw & shared.shard_mask
}

/// Default per-shard cap preventing unbounded span retention when tracing is
/// left enabled without draining.
const DEFAULT_MAX_TRACE_SPANS_PER_SHARD: usize = 65_536;

#[cold]
#[inline(never)]
fn flush_trace(shared: &PoolShared, slot: usize, local: &mut Vec<ComputeSpan>) {
    if local.is_empty() {
        return;
    }
    let mut dst = pool_lock(&shared.trace_shards[slot]);
    let remaining = DEFAULT_MAX_TRACE_SPANS_PER_SHARD.saturating_sub(dst.len());
    if remaining == 0 {
        local.clear();
        return;
    }
    if dst.is_empty() && local.len() <= remaining {
        std::mem::swap(&mut *dst, local);
    } else if local.len() <= remaining {
        dst.append(local);
    } else {
        dst.extend(local.drain(..remaining));
        local.clear();
    }
}

#[cold]
#[inline(never)]
fn wake_external_shared(shared: &PoolShared) {
    // SeqCst pairs with `set_wake_hook`/`register_wake_hook` storing `true`
    // with SeqCst before `compute_gen` is bumped and `pool_waiters` is checked.
    if shared.has_wake_hook.load(Ordering::SeqCst) {
        let (single, registered) = {
            let state = pool_lock(&shared.wake_hooks);
            (state.single.clone(), Arc::clone(&state.registered_snapshot))
        };
        let mut called = false;
        if let Some(hook) = single {
            called = true;
            hook();
        }
        for hook in registered.iter() {
            called = true;
            hook();
        }
        if called {
            return;
        }
    }
    // SeqCst pairs with `register_waker` storing `true` with SeqCst.
    if !shared.has_wakers.load(Ordering::SeqCst) {
        return;
    }
    let wakers = pool_lock(&shared.wakers);
    for waker in wakers.iter() {
        waker.unpark();
    }
}

/// Wake parked owned workers; costless when nobody sleeps or no owned workers exist.
fn wake_parked(shared: &PoolShared) {
    if !shared.has_owned_workers {
        return;
    }
    shared
        .last_publish_nanos
        .0
        .store(shared.origin.elapsed().as_nanos() as u64, Ordering::Relaxed);
    shared.publish_seq.fetch_add(1, Ordering::Release);
    std::sync::atomic::fence(Ordering::SeqCst);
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
        // SeqCst pairs with `closed.store(true, SeqCst)` + `readers.load(SeqCst)`
        // in `LaneCloseGuard::drop` to prevent StoreLoad reordering (Dekker).
        counter.fetch_add(1, Ordering::SeqCst);
        Self(counter)
    }
}

impl Drop for LaneReader<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

thread_local! {
    /// Per-executor bitmask of lanes currently executing on this thread
    /// (caller, owned worker, or helping external worker). Enforces strict
    /// `0 -> 1` cross-lane ordering and prevents single-lane re-entrancy
    /// deadlocks without false collisions across distinct executors.
    static ACTIVE_LANES: std::cell::RefCell<Vec<(usize, u8)>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn executor_id(shared: &Arc<PoolShared>) -> usize {
    Arc::as_ptr(shared) as usize
}

/// True if this thread already holds a lane `>= lane_index` on `exec_id`.
///
/// Using `>= lane_index` enforces strict ascending lane order (`0 -> 1`),
/// preventing both same-lane re-entrancy deadlocks and cross-lane AB-BA /
/// `LaneReader`-`run_lock` deadlocks.
#[inline]
fn lane_is_blocked_on_thread(exec_id: usize, lane_index: usize) -> bool {
    let blocked_mask = !((1u8 << lane_index) - 1);
    ACTIVE_LANES.with(|entries| {
        let entries = entries.borrow();
        if entries.is_empty() {
            return false;
        }
        entries
            .iter()
            .any(|&(id, mask)| id == exec_id && (mask & blocked_mask) != 0)
    })
}

struct DispatchDepthGuard {
    exec_id: usize,
    prev_mask: u8,
    prev_global: bool,
    was_present: bool,
}

impl DispatchDepthGuard {
    #[inline]
    fn enter(exec_id: usize, lane_index: usize) -> Self {
        let bit = 1u8 << lane_index;
        let (prev_mask, was_present) = ACTIVE_LANES.with(|entries| {
            let mut entries = entries.borrow_mut();
            if let Some(entry) = entries.iter_mut().find(|(id, _)| *id == exec_id) {
                let prev = entry.1;
                entry.1 = prev | bit;
                (prev, true)
            } else {
                entries.push((exec_id, bit));
                (0, false)
            }
        });
        let prev_global = shardag_graph::set_local_dispatch_active(true);
        Self {
            exec_id,
            prev_mask,
            prev_global,
            was_present,
        }
    }
}

impl Drop for DispatchDepthGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_LANES.with(|entries| {
            let mut entries = entries.borrow_mut();
            if let Some(pos) = entries.iter().position(|(id, _)| *id == self.exec_id) {
                if !self.was_present && self.prev_mask == 0 {
                    entries.swap_remove(pos);
                } else {
                    entries[pos].1 = self.prev_mask;
                }
            }
        });
        shardag_graph::set_local_dispatch_active(self.prev_global);
    }
}

/// True when the current thread is inside its own `run_on` dispatch.
///
/// Scheduler task bodies use this to avoid treating their own fork/join as a
/// preemption request (that would deadlock the dispatch).
#[inline]
pub fn local_dispatch_active() -> bool {
    shardag_graph::local_dispatch_active()
}

/// Tracks active dispatch nesting across both lanes and clears preemption flags
/// only when the last active dispatch exits (even on panic).
struct PreemptGuard(Arc<PoolShared>);

impl PreemptGuard {
    #[inline]
    fn enter(shared: &Arc<PoolShared>) -> Self {
        let mut state = pool_lock(&shared.preempt_targets);
        if state.active == 0 {
            state.set_all(true);
        }
        state.active += 1;
        drop(state);
        Self(Arc::clone(shared))
    }
}

impl Drop for PreemptGuard {
    fn drop(&mut self) {
        let mut state = pool_lock(&self.0.preempt_targets);
        state.active = state.active.saturating_sub(1);
        if state.active == 0 {
            state.set_all(false);
        }
    }
}

/// Unwind-safe lane teardown: closes the lane, drains all readers using the
/// SeqCst Dekker pair, clears stack pointers, and decrements `active_dispatches`.
struct LaneCloseGuard<'a> {
    shared: &'a PoolShared,
    lane: &'a Lane,
    published: bool,
    died: Option<usize>,
}

impl Drop for LaneCloseGuard<'_> {
    fn drop(&mut self) {
        // SeqCst pairs with `LaneReader::new`'s `fetch_add(1, SeqCst)` + `closed.load(SeqCst)`.
        self.lane.closed.store(true, Ordering::SeqCst);
        let mut spins = 0u32;
        while self.lane.readers.load(Ordering::SeqCst) > 0 {
            if spins < CALLER_SPIN {
                spins += 1;
                std::hint::spin_loop();
            } else {
                thread::park_timeout(POLL_PARK);
            }
        }
        self.lane.job_epoch.store(0, Ordering::Release);
        self.lane.job.store(std::ptr::null_mut(), Ordering::Release);
        self.lane
            .runner
            .store(std::ptr::null_mut(), Ordering::Release);
        self.lane
            .cancel
            .store(std::ptr::null_mut(), Ordering::Release);
        self.lane.cancel_mask.store(0, Ordering::Release);
        if self.published {
            self.shared
                .active_dispatches
                .fetch_sub(1, Ordering::Release);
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
            dead: if spawn_workers {
                (0..parts).map(|_| AtomicBool::new(false)).collect()
            } else {
                Vec::new()
            },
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
            wake_hooks: Mutex::new(WakeHooksState::default()),
            has_wake_hook: AtomicBool::new(false),
            has_wakers: AtomicBool::new(false),
            preempt_targets: Mutex::new(PreemptState::default()),
            active_dispatches: Padded(AtomicUsize::new(0)),
            has_owned_workers: spawn_workers,
            publish_lock: Mutex::new(()),
            publish_cv: Condvar::new(),
            publish_seq: Padded(AtomicU64::new(0)),
            publish_sleepers: Padded(AtomicUsize::new(0)),
            origin: std::time::Instant::now(),
            last_publish_nanos: Padded(AtomicU64::new(u64::MAX)),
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
                        {
                            let _guard = pool_lock(&shared.publish_lock);
                            shared.publish_cv.notify_all();
                        }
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
            self.shared.has_wakers.store(true, Ordering::SeqCst);
        }
    }

    /// Remove a previously registered external worker thread handle.
    pub fn unregister_waker(&self, id: thread::ThreadId) {
        let mut wakers = pool_lock(&self.shared.wakers);
        if let Some(pos) = wakers.iter().position(|waker| waker.id() == id) {
            wakers.swap_remove(pos);
            if wakers.is_empty() {
                self.shared.has_wakers.store(false, Ordering::Release);
            }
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

    /// Drain and return all recorded [`ComputeSpan`]s across every job.
    ///
    /// For concurrent profiled runs on one `DagRunner`, prefer
    /// [`Self::take_trace_for_job`] with `report.job_id()` so spans from
    /// sibling jobs remain intact.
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

    /// Drain and return only the [`ComputeSpan`]s recorded for `job_id`,
    /// leaving spans belonging to other concurrent jobs untouched.
    ///
    /// Note: uses `swap_remove`, so returned spans are not guaranteed to be in
    /// chronological or shard insertion order.
    pub fn take_trace_for_job(&self, job_id: u64) -> Vec<ComputeSpan> {
        let mut out = Vec::new();
        for shard in &self.shared.trace_shards {
            let mut guard = pool_lock(shard);
            let mut i = 0;
            while i < guard.len() {
                if guard[i].job_id == Some(job_id) {
                    out.push(guard.swap_remove(i));
                } else {
                    i += 1;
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

    /// Whether any lane currently has an active published dispatch.
    #[inline]
    pub fn has_active_dispatch(&self) -> bool {
        !self.shared.stop.load(Ordering::Acquire)
            && self.shared.active_dispatches.load(Ordering::Acquire) > 0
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
            // Check `closed` (SeqCst) FIRST so the Dekker pair with
            // `lane.closed.store(false, SeqCst)` + `pool_waiters.load(SeqCst)`
            // cannot short-circuit on a stale `epoch == 0`.
            if lane.closed.load(Ordering::SeqCst) {
                return false;
            }
            let epoch = lane.epoch.load(Ordering::Acquire);
            epoch != 0
                && lane.job_epoch.load(Ordering::Acquire) == epoch
                && !lane.job.load(Ordering::Acquire).is_null()
                && lane.claimable() > 0
        })
    }

    /// Install a single replacement wake hook (replaces any prior hook set via
    /// this method). For multiple `DagRunner` pools sharing one executor, prefer
    /// [`Self::register_wake_hook`] so hooks do not overwrite each other.
    pub fn set_wake_hook(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        let old = {
            let mut state = pool_lock(&self.shared.wake_hooks);
            let old = state.single.replace(hook);
            self.shared.has_wake_hook.store(true, Ordering::SeqCst);
            old
        };
        drop(old);
    }

    /// Register an additional wake hook invoked alongside all other registered
    /// hooks. Returns an id that can be passed to [`Self::unregister_wake_hook`].
    pub fn register_wake_hook(&self, hook: Arc<dyn Fn() + Send + Sync>) -> u64 {
        let old_snapshot = {
            let mut state = pool_lock(&self.shared.wake_hooks);
            let id = state.next_id;
            state.next_id = state.next_id.wrapping_add(1);
            state.registered.push((id, hook));
            let old_snapshot = Arc::clone(&state.registered_snapshot);
            state.rebuild_snapshot();
            self.shared.has_wake_hook.store(true, Ordering::SeqCst);
            (id, old_snapshot)
        };
        drop(old_snapshot.1);
        old_snapshot.0
    }

    /// Remove a wake hook previously added via [`Self::register_wake_hook`].
    pub fn unregister_wake_hook(&self, id: u64) {
        let (removed, old_snapshot) = {
            let mut state = pool_lock(&self.shared.wake_hooks);
            let removed = state
                .registered
                .iter()
                .position(|(entry, _)| *entry == id)
                .map(|pos| state.registered.swap_remove(pos).1);
            let old_snapshot = if removed.is_some() {
                let prev = Arc::clone(&state.registered_snapshot);
                state.rebuild_snapshot();
                Some(prev)
            } else {
                None
            };
            if state.single.is_none() && state.registered.is_empty() {
                self.shared.has_wake_hook.store(false, Ordering::Release);
            }
            (removed, old_snapshot)
        };
        drop(old_snapshot);
        drop(removed);
    }

    /// Install or replace the single manual task-level preemption flag used by
    /// cooperative checkpoints. For multiple runners, prefer
    /// [`Self::register_preempt_target`].
    pub fn set_preempt_target(&self, target: Arc<AtomicBool>) {
        let mut state = pool_lock(&self.shared.preempt_targets);
        if state.active > 0 {
            if let Some(old) = &state.single
                && !Arc::ptr_eq(old, &target)
                && !state.registered.iter().any(|(_, r)| Arc::ptr_eq(old, r))
            {
                old.store(false, Ordering::Release);
            }
            target.store(true, Ordering::Release);
        }
        state.single = Some(target);
    }

    /// Register an additional preemption flag kept in sync with all active
    /// dispatches. Returns an id for [`Self::unregister_preempt_target`].
    pub fn register_preempt_target(&self, target: Arc<AtomicBool>) -> u64 {
        let mut state = pool_lock(&self.shared.preempt_targets);
        let id = state.next_id;
        state.next_id = state.next_id.wrapping_add(1);
        if state.active > 0 {
            target.store(true, Ordering::Release);
        }
        state.registered.push((id, target));
        id
    }

    /// Remove a preemption target previously added via [`Self::register_preempt_target`].
    pub fn unregister_preempt_target(&self, id: u64) {
        let mut state = pool_lock(&self.shared.preempt_targets);
        if let Some(pos) = state.registered.iter().position(|(entry, _)| *entry == id) {
            let (_, target) = state.registered.swap_remove(pos);
            let still_tracked = state
                .single
                .as_ref()
                .is_some_and(|single| Arc::ptr_eq(single, &target))
                || state
                    .registered
                    .iter()
                    .any(|(_, other)| Arc::ptr_eq(other, &target));
            if !still_tracked {
                target.store(false, Ordering::Release);
            }
        }
    }

    /// Remove a registered preemption target without touching the flag value;
    /// callers must immediately follow with [`Self::sync_preempt_target`] on the
    /// replacement executor so swaps never flicker `true -> false -> true`.
    pub(crate) fn detach_preempt_target(&self, id: u64) {
        let mut state = pool_lock(&self.shared.preempt_targets);
        if let Some(pos) = state.registered.iter().position(|(entry, _)| *entry == id) {
            state.registered.swap_remove(pos);
        }
    }

    /// Re-synchronize a registered preemption target with this executor's
    /// active dispatch count (used after detaching a previous executor sharing
    /// the same flag).
    pub(crate) fn sync_preempt_target(&self, id: u64) {
        let state = pool_lock(&self.shared.preempt_targets);
        if let Some((_, target)) = state.registered.iter().find(|(entry, _)| *entry == id) {
            target.store(state.active > 0, Ordering::Release);
        }
    }

    /// Wake outside helpers. When the scheduler installed a wake hook (condvar
    /// based), a single notify replaces one `unpark` syscall per worker.
    fn wake_external(&self) {
        wake_external_shared(&self.shared);
    }

    /// Wake parked owned workers after a publish. Costless when nobody sleeps
    /// or when this is a lane-only external executor.
    #[inline]
    fn wake_pool(&self) {
        wake_parked(&self.shared);
    }

    /// Run unclaimed shards from either active lane, if any.
    pub fn try_help(&self, worker: usize) -> bool {
        matches!(
            self.try_help_limited(worker, usize::MAX),
            HelpOutcome::Helped
        )
    }

    /// Run at most one unclaimed shard, then return to the external scheduler.
    #[inline]
    pub fn try_help_one(&self, worker: usize) -> bool {
        matches!(self.try_help_limited(worker, 1), HelpOutcome::Helped)
    }

    /// Single-scan cooperative help returning whether a shard ran, claimable
    /// work is transiently busy, or all lanes are idle.
    #[inline]
    pub fn try_help_one_status(&self, worker: usize) -> HelpOutcome {
        self.try_help_limited(worker, 1)
    }

    fn try_help_limited(&self, worker: usize, max_shards: usize) -> HelpOutcome {
        if self.shared.stop.load(Ordering::Acquire)
            || self.shared.active_dispatches.load(Ordering::Acquire) == 0
        {
            return HelpOutcome::Idle;
        }
        let exec_id = executor_id(&self.shared);
        let lane_count = self.shared.lanes.len();
        let start_lane = if lane_count > 1 {
            thread_local! {
                static NEXT_HELP_LANE: Cell<usize> = const { Cell::new(0) };
            }
            NEXT_HELP_LANE.with(|cell| {
                let idx = (worker.wrapping_add(cell.get())) % lane_count;
                cell.set((cell.get() + 1) % lane_count);
                idx
            })
        } else {
            0
        };
        let mut saw_busy = false;
        for offset in 0..lane_count {
            let lane_index = (start_lane + offset) % lane_count;
            let lane = &self.shared.lanes[lane_index];
            if lane.closed.load(Ordering::Acquire) {
                continue;
            }
            if lane_is_blocked_on_thread(exec_id, lane_index) {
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
            if lane.closed.load(Ordering::SeqCst) || lane.job_epoch.load(Ordering::SeqCst) != epoch
            {
                continue;
            }
            // SAFETY: `_reader` was acquired and `closed`/`job_epoch` rechecked
            // with SeqCst Dekker ordering before materializing `&PoolJob`.
            let job = unsafe { &*(raw as *const PoolJob) };
            let _lane_guard = DispatchDepthGuard::enter(exec_id, lane_index);
            let slot = shared_slot(&self.shared, Some(worker));
            let mut local_trace = Vec::new();
            let mut ran = false;
            let mut ran_count = 0usize;
            let mut waits = 0u32;
            loop {
                match lane.claim() {
                    Some((shard, stage)) => {
                        if lane.closed.load(Ordering::Acquire) {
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
                            // Flush trace BEFORE releasing `_reader` so the
                            // dispatcher cannot return and miss these spans.
                            if !local_trace.is_empty() {
                                flush_trace(&self.shared, slot, &mut local_trace);
                            }
                            drop(_reader);
                            return HelpOutcome::Helped;
                        }
                    }
                    None => {
                        if !lane.closed.load(Ordering::Acquire) {
                            let claimable = lane.claimable();
                            if claimable > 0 {
                                if waits < 256 {
                                    waits += 1;
                                    std::hint::spin_loop();
                                    continue;
                                }
                                saw_busy = true;
                            }
                        }
                        break;
                    }
                }
            }
            if !local_trace.is_empty() {
                flush_trace(&self.shared, slot, &mut local_trace);
            }
            drop(_reader);
            if ran {
                return HelpOutcome::Helped;
            }
        }
        if saw_busy {
            HelpOutcome::Busy
        } else {
            HelpOutcome::Idle
        }
    }

    fn run_on<F: Fn(usize) + Sync>(&self, lane_index: usize, parts: usize, f: F) {
        self.run_on_staged(lane_index, parts, 1, move |shard, _stage| f(shard));
    }

    /// Lane 0 dispatch with cooperative cancellation at shard boundaries.
    ///
    /// `cancel` must be monotonic (once `true`, do not reset to `false` during
    /// this dispatch). Returns `true` if the dispatch completed without
    /// observing `cancel`, or `false` if `cancel` was observed before return.
    pub fn run_preemptible<F: Fn(usize) + Sync, C: CancelSignal>(
        &self,
        parts: usize,
        cancel: &C,
        f: F,
    ) -> bool {
        self.run_on_staged_preemptible(0, parts, 1, cancel, move |shard, _stage| f(shard))
    }

    /// Multi-stage dispatch with cooperative cancellation at shard boundaries.
    ///
    /// `cancel` must be monotonic (once `true`, do not reset to `false` during
    /// this dispatch). Returns `true` if the dispatch completed without
    /// observing `cancel`, or `false` if `cancel` was observed before return.
    pub fn run_on_staged_preemptible<F: Fn(usize, usize) + Sync, C: CancelSignal>(
        &self,
        lane_index: usize,
        parts: usize,
        stages: usize,
        cancel: &C,
        f: F,
    ) -> bool {
        let (ptr, mask) = cancel.as_raw_flag();
        self.run_on_staged_with_cancel(lane_index, parts, stages, Some((ptr, mask)), f)
    }

    #[inline]
    fn raw_cancel_active(raw: Option<(*const (), u8)>) -> bool {
        let Some((ptr, mask)) = raw else {
            return false;
        };
        if ptr.is_null() {
            return false;
        }
        // SAFETY: callers only pass pointers from live `CancelSignal` references
        // that outlive this dispatch (pinned by `LaneCloseGuard` for helpers).
        unsafe { Self::load_raw_cancel(ptr, mask) }
    }

    #[inline]
    unsafe fn load_raw_cancel(ptr: *const (), mask: u8) -> bool {
        if mask == 0 {
            unsafe { &*(ptr as *const AtomicBool) }.load(Ordering::Acquire)
        } else {
            (unsafe { &*(ptr as *const AtomicU8) }.load(Ordering::Acquire) & mask) != 0
        }
    }

    #[cold]
    #[inline(never)]
    fn run_on_staged_chunked<F: Fn(usize, usize) + Sync>(
        &self,
        lane_index: usize,
        parts: usize,
        stages: usize,
        cancel: Option<(*const (), u8)>,
        f: F,
    ) -> bool {
        #[derive(Clone, Copy)]
        struct SyncRawCancel(Option<(*const (), u8)>);
        impl SyncRawCancel {
            #[inline]
            fn get(self) -> Option<(*const (), u8)> {
                self.0
            }
        }
        // SAFETY: The raw pointer targets a `CancelSignal: Sync` reference that
        // outlives `run_on_staged_inner`, which joins all shards before returning.
        unsafe impl Sync for SyncRawCancel {}

        let num_chunks = POOL_MAX_SHARDS.min(parts);
        let base = parts / num_chunks;
        let rem = parts % num_chunks;
        let f_ref = &f;
        let raw_cancel = SyncRawCancel(cancel);
        // Latch observed cancellation locally so a non-monotonic `false -> true -> false`
        // pulse never skips indices and then enters later stages or reports `true`.
        let latched = AtomicBool::new(false);
        let latched_ref = &latched;
        let completed = self.run_on_staged_inner(
            lane_index,
            num_chunks,
            stages,
            cancel,
            move |chunk, stage| {
                if latched_ref.load(Ordering::Acquire) {
                    return;
                }
                let start = chunk.saturating_mul(base).saturating_add(chunk.min(rem));
                let len = base.saturating_add(usize::from(chunk < rem));
                let end = start.saturating_add(len).min(parts);
                let cancel_sig = raw_cancel.get();
                for idx in start..end {
                    if Self::raw_cancel_active(cancel_sig) {
                        latched_ref.store(true, Ordering::Release);
                        return;
                    }
                    f_ref(idx, stage);
                }
            },
        );
        completed && !latched.load(Ordering::Acquire)
    }

    fn run_on_staged<F: Fn(usize, usize) + Sync>(
        &self,
        lane_index: usize,
        parts: usize,
        stages: usize,
        f: F,
    ) {
        let _ = self.run_on_staged_with_cancel(lane_index, parts, stages, None, f);
    }

    fn run_on_staged_with_cancel<F: Fn(usize, usize) + Sync>(
        &self,
        lane_index: usize,
        parts: usize,
        stages: usize,
        cancel: Option<(*const (), u8)>,
        f: F,
    ) -> bool {
        assert!(
            lane_index < LANES,
            "ComputeExecutor lane_index {lane_index} must be < {LANES}"
        );
        if parts == 0 || stages == 0 {
            return true;
        }
        assert!(
            (1..=POOL_MAX_STAGES).contains(&stages),
            "ComputeExecutor stages {stages} must be within 1..={POOL_MAX_STAGES}"
        );
        if Self::raw_cancel_active(cancel) {
            return false;
        }
        // Same-lane re-entrancy or inverted cross-lane nesting (`>= lane_index`)
        // could deadlock on `run_lock` / `LaneReader`; run sequentially inline.
        if lane_is_blocked_on_thread(executor_id(&self.shared), lane_index) {
            for stage in 0..stages {
                for shard in 0..parts {
                    if Self::raw_cancel_active(cancel) {
                        return false;
                    }
                    f(shard, stage);
                }
            }
            return !Self::raw_cancel_active(cancel);
        }
        if parts > POOL_MAX_SHARDS {
            return self.run_on_staged_chunked(lane_index, parts, stages, cancel, f);
        }
        self.run_on_staged_inner(lane_index, parts, stages, cancel, f)
    }

    fn run_on_staged_inner<F: Fn(usize, usize) + Sync>(
        &self,
        lane_index: usize,
        parts: usize,
        stages: usize,
        cancel: Option<(*const (), u8)>,
        f: F,
    ) -> bool {
        let total = parts * stages;
        let _preempt = PreemptGuard::enter(&self.shared);
        let _dispatch_depth = DispatchDepthGuard::enter(executor_id(&self.shared), lane_index);
        let lane = &self.shared.lanes[lane_index];
        let _single_flight = pool_lock(&lane.run_lock);
        if Self::raw_cancel_active(cancel) {
            return false;
        }
        if total == 1 {
            let trace = self
                .shared
                .trace_enabled
                .load(Ordering::Acquire)
                .then(current_trace_context)
                .flatten();
            let trace_start = trace.map(|context| context.origin.elapsed());
            let res = catch_unwind(AssertUnwindSafe(|| f(0, 0)));
            if let (Some(context), Some(start)) = (trace, trace_start) {
                let end = context.origin.elapsed();
                let slot = shared_slot(&self.shared, None);
                let mut dst = pool_lock(&self.shared.trace_shards[slot]);
                if dst.len() < DEFAULT_MAX_TRACE_SPANS_PER_SHARD {
                    dst.push(ComputeSpan {
                        job_id: context.job_id,
                        parent: context.parent,
                        lane: lane_index,
                        shard: 0,
                        worker: None,
                        start,
                        end,
                    });
                }
            }
            if let Err(payload) = res {
                resume_unwind(payload);
            }
            return !Self::raw_cancel_active(cancel);
        }
        // `parts` is the number of shards, not the number of worker threads.
        let f_ref: &(dyn Fn(usize, usize) + Sync) = &f;
        // SAFETY: `LaneCloseGuard` closes the lane and drains `readers` before
        // returning (including on unwind), so no worker can dereference this
        // stack job afterwards.
        let f_static: &'static (dyn Fn(usize, usize) + Sync) =
            unsafe { std::mem::transmute(f_ref) };
        let trace = self
            .shared
            .trace_enabled
            .load(Ordering::Acquire)
            .then(current_trace_context)
            .flatten()
            .map(|context| TraceJob {
                job_id: context.job_id,
                parent: context.parent,
                origin: context.origin,
            });
        let job = PoolJob { f: f_static, trace };
        let caller_thread = thread::current();
        let mut close_guard = LaneCloseGuard {
            shared: &self.shared,
            lane,
            published: false,
            died: None,
        };
        // SAFETY: `caller_thread` outlives the dispatch; helpers only read this
        // slot while holding a `LaneReader`, and `close_guard` drains `readers`
        // before clearing the slot on drop.
        lane.runner.store(
            &caller_thread as *const thread::Thread as *mut thread::Thread,
            Ordering::Release,
        );
        lane.runner_woken.store(false, Ordering::Release);
        let epoch = lane.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let shape = &*lane.shape;
        shape.0.store(parts, Ordering::Release);
        shape.1.store(stages, Ordering::Release);
        for cursor in &lane.claimed[..stages] {
            cursor.store(0, Ordering::Release);
        }
        lane.completed.store(0, Ordering::Release);
        lane.aborted.store(false, Ordering::Release);
        lane.preempted.store(false, Ordering::Release);
        let (cancel_ptr, cancel_mask) = match cancel {
            Some((ptr, mask)) => (ptr as *mut (), mask),
            None => (std::ptr::null_mut(), 0),
        };
        lane.cancel.store(cancel_ptr, Ordering::Release);
        lane.cancel_mask.store(cancel_mask, Ordering::Release);
        // Publish pointer and epoch while lane is still closed, then open the lane
        // so helpers never observe half-initialized shape/claimed/completed fields.
        lane.job
            .store(&job as *const PoolJob as *mut (), Ordering::Release);
        lane.job_epoch.store(epoch, Ordering::Release);
        self.shared
            .active_dispatches
            .fetch_add(1, Ordering::Release);
        close_guard.published = true;
        // SeqCst pairs with `pool_worker` incrementing `pool_waiters` (SeqCst)
        // before re-checking `has_available_work()`.
        lane.closed.store(false, Ordering::SeqCst);
        self.wake_external();
        self.wake_pool();
        // The caller is also a compute resource: it claims and runs shards
        // before it parks, so a missing/slow helper never turns into a
        // 100 µs-per-shard stall. Short dispatches never sleep at all.
        let caller_slot = shared_slot(&self.shared, None);
        let mut local_trace = Vec::new();
        let mut spins = 0u32;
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
            let cancelled = Self::raw_cancel_active(cancel);
            if cancelled {
                lane.preempted.store(true, Ordering::Release);
                break;
            }
            if lane.completed.load(Ordering::Acquire) >= total
                || lane.aborted.load(Ordering::Acquire)
                || lane.preempted.load(Ordering::Acquire)
            {
                break;
            }
            if !self.shared.dead.is_empty()
                && (spins % DEATH_CHECK_EVERY == 0 || spins >= CALLER_SPIN)
            {
                if let Some(worker) = self
                    .shared
                    .dead
                    .iter()
                    .position(|dead| dead.load(Ordering::Acquire))
                {
                    close_guard.died.get_or_insert(worker);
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
        if !local_trace.is_empty() {
            flush_trace(&self.shared, caller_slot, &mut local_trace);
        }
        let died = close_guard.died;
        drop(close_guard);
        let was_preempted =
            lane.preempted.load(Ordering::Acquire) || Self::raw_cancel_active(cancel);
        if lane.aborted.load(Ordering::Acquire) {
            resume_lane_panic(lane);
        }
        if let Some(worker) = died {
            panic_worker_died(worker, parts);
        }
        !was_preempted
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
    // Store the panic payload before publishing `aborted`; drop any discarded
    // duplicate payload outside `lane.panic`.
    let discarded = {
        let mut panic_slot = pool_lock(&lane.panic);
        if panic_slot.is_none() {
            *panic_slot = Some(payload);
            None
        } else {
            Some(payload)
        }
    };
    drop(discarded);
    lane.aborted.store(true, Ordering::Release);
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
    panic!("ComputeExecutor 并行池 worker {worker} 已退出，无法完成本次任务（parts={parts}）");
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
        job_id: trace.job_id,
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
    // `lane.cancel` / `cancel_mask` are written before opening the lane and only read
    // after `job_epoch` Acquire, so Relaxed suffices to load them.
    let cancel_ptr = lane.cancel.load(Ordering::Relaxed);
    let cancel_mask = lane.cancel_mask.load(Ordering::Relaxed);
    if !cancel_ptr.is_null() {
        // SAFETY: `cancel_ptr` stays valid until `LaneCloseGuard::drop` drains
        // all `LaneReader`s, and workers/helpers hold a reader throughout `run_shard`.
        if unsafe { ComputeExecutor::load_raw_cancel(cancel_ptr, cancel_mask) } {
            lane.preempted.store(true, Ordering::Release);
            let _ = lane.completed.fetch_add(1, Ordering::Release);
            if worker.is_some() {
                wake_caller(lane);
            }
            return;
        }
    }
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
    let preempted = if !cancel_ptr.is_null() {
        // SAFETY: same `LaneReader` lifetime invariant as above.
        let hit = unsafe { ComputeExecutor::load_raw_cancel(cancel_ptr, cancel_mask) };
        if hit {
            lane.preempted.store(true, Ordering::Release);
        }
        hit
    } else {
        false
    };
    if worker.is_some() && (done >= total || panicked || preempted) {
        wake_caller(lane);
        return;
    }
    // A stage barrier just flipped: helpers that scanned an empty queue while
    // waiting for it may have parked, and nobody publishes after stage 0.
    if shards > 0
        && done % shards == 0
        && done < total
        && !lane.aborted.load(Ordering::Acquire)
        && !lane.preempted.load(Ordering::Acquire)
    {
        std::sync::atomic::fence(Ordering::SeqCst);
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
    let mut next_lane = if sh.lanes.len() > 1 {
        w % sh.lanes.len()
    } else {
        0
    };
    loop {
        // Snapshot `publish_seq` BEFORE scanning lanes so a publish racing
        // between the scan and parking never gets missed.
        let seen_publish = sh.publish_seq.load(Ordering::Acquire);
        let lane_count = sh.lanes.len();
        let start_lane = next_lane;
        if lane_count > 1 {
            next_lane = (next_lane + 1) % lane_count;
        }
        let mut worked = false;
        for offset in 0..lane_count {
            let index = (start_lane + offset) % lane_count;
            let lane = &sh.lanes[index];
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
            let _reader = LaneReader::new(&lane.readers);
            if lane.closed.load(Ordering::SeqCst) || lane.job_epoch.load(Ordering::SeqCst) != epoch
            {
                continue;
            }
            // SAFETY: `_reader` was acquired and `closed`/`job_epoch` rechecked
            // with SeqCst Dekker ordering before materializing `&PoolJob`.
            let job = unsafe { &*(raw as *const PoolJob) };
            let _lane_guard = DispatchDepthGuard::enter(executor_id(&sh), index);
            let mut claimed_any = false;
            while let Some((shard, stage)) = lane.claim() {
                if lane.closed.load(Ordering::Acquire) {
                    break;
                }
                claimed_any = true;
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
            if !local_trace.is_empty() {
                flush_trace(&sh, slot, &mut local_trace);
            }
            drop(_reader);
            if claimed_any {
                worked = true;
            }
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
                let last_publish = sh.last_publish_nanos.0.load(Ordering::Relaxed);
                if last_publish != u64::MAX {
                    let since_publish = sh
                        .origin
                        .elapsed()
                        .as_nanos()
                        .saturating_sub(last_publish as u128);
                    if since_publish < HOT_WINDOW_NANOS {
                        // Reset to `WORKER_SPIN + 1` so the next iteration hits
                        // `WORKER_SPIN + 2` (63 spins before the next clock read)
                        // while never saturating at `u32::MAX`.
                        spins = WORKER_SPIN + 1;
                        std::hint::spin_loop();
                        continue;
                    }
                }
            } else {
                std::hint::spin_loop();
                continue;
            }
            let guard = pool_lock(&sh.publish_lock);
            sh.publish_sleepers.fetch_add(1, Ordering::SeqCst);
            std::sync::atomic::fence(Ordering::SeqCst);
            if !sh.stop.load(Ordering::Acquire)
                && sh.publish_seq.load(Ordering::Acquire) == seen_publish
            {
                drop(sh.publish_cv.wait(guard).unwrap_or_else(recover_poisoned));
            }
            sh.publish_sleepers.fetch_sub(1, Ordering::Release);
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
