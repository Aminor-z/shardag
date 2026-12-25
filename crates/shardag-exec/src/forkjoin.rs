//! Persistent std-only fork/join pool.
//!
//! Safety: `run` blocks until every participating worker has finished, so the
//! erased lifetime of the closure cannot outlive its borrow. Jobs are
//! single-flight per pool; workers are fixed and indexed by worker number,
//! preserving the same deterministic partition as `thread::scope`.
//!
//! Liveness: a worker that dies (panic inside the pool bookkeeping, lock
//! poisoning, OS-level thread failure) records itself in `dead`. `run` polls
//! that flag and returns [`ForkJoinError::WorkerDied`] instead of spinning
//! forever, so a caller can never hang on a pool with no worker left.
//!
//! # 派发开销（为什么不是「逐 worker unpark + 逐 worker park」）
//!
//! 旧实现在每次 `run` 里对**每一个** worker `unpark`（每次一个 futex 唤醒
//! 系统调用），worker 完成后再去锁 `runner` 互斥量 `unpark` 主线程 —— 16 个
//! worker 时实测空任务派发 p50 ≈ 58 µs / p99 ≈ 2 ms（核数上限 + 机器有其它
//! 负载时 mutex 竞争 + 16 次唤醒）。现在：
//!
//! * 唤醒只做 **一次** `notify_all`（一个 futex 唤醒系统调用，无 sleepers
//!   时连这个都省掉），worker 全部阻塞在同一条件变量上；
//! * 结束信号走 `remaining` 原子计数器：最后一个完成者才 `notify_one` 一次，
//!   worker 不再逐次争用同一个互斥量；
//! * 主线程等待只轮询 `remaining`（自旋 → 有界 park），不再为每个 worker
//!   维护一个 `arrived` 数组。
//!
//! ## 为什么要 `run_parts`（epoch 编码的分片数）
//!
//! 不参与本次任务的 worker **绝不**解引用 `job`（它可能是下一次派发的
//! 指针），所以主线程只等参与者到达即可。为了不引入「旧 epoch 读到新分片数
//! 于是重复执行一片」的竞态，分片数按 `(epoch << 16) | parts` 编码：worker 读
//! 到的分片数 epoch 必须与它观察到的 epoch 完全相等才执行，否则说明它是落后的
//! 旁观者，直接跳过并重新读 epoch。
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use crate::compute::ComputeExecutor;

/// 自旋预算耗尽后每次 park 的时长；完成信号会 `notify_one` 立即唤醒，
/// 所以这个值只决定「没有进展时」的 CPU 占用与死亡检测的粒度。
const PARK_SLICE: Duration = Duration::from_millis(1);
/// `run` 在 park 之前允许的自旋（约几十微秒）。用真实周期的 commit 段
/// 实测：自旋再多只是白烧 CPU，唤醒延迟由完成者的 `notify_one` 兜住。
const MAIN_SPIN: u32 = 4_000;
/// 屏障的短自旋预算（约 20~40 µs）：小任务的不平衡在这里补齐，不进内核。
const BARRIER_SPIN: u32 = 3_000;
/// `run_parts` 里分片数占用的位数（epoch 在高位）。
const PARTS_BITS: u32 = 16;
const PARTS_MASK: u64 = (1 << PARTS_BITS) - 1;
/// `run_parts` 能编码的最大 epoch（高 48 位）。
///
/// 第 `2^48` 次派发时 `epoch << PARTS_BITS` 会丢掉最高位，worker 的
/// `run_parts >> PARTS_BITS == epoch` 校验将永远不成立。到达上限时
/// [`ForkJoin::try_run_staged`] 会将 `epoch` 回绕到 1（实际运行中几乎不可达）。
const MAX_EPOCH: u64 = 1 << (64 - PARTS_BITS);

#[repr(align(64))]
struct Padded<T>(T);

impl<T> std::ops::Deref for Padded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

struct Job {
    f: *const (dyn Fn(usize, usize) + Sync),
    stages: usize,
}

struct Shared {
    parts: usize,
    epoch: AtomicU64,
    /// `(epoch << PARTS_BITS) | parts`：本次派发的参与 worker 数（带 epoch 校验）。
    run_parts: AtomicU64,
    job: AtomicPtr<()>,
    /// 本次派发尚未完成的参与者数（含所有 stage）。
    remaining: Padded<AtomicUsize>,
    /// 屏障：已完成的 stage 次数（跨 worker 累计）。
    barrier: Padded<AtomicUsize>,
    /// 本次派发已中止（某个 stage body panic）：所有参与者都跳过剩余 stage，
    /// 只递减 `remaining`。下一次派发开始时清零。
    aborted: Padded<AtomicBool>,
    /// 该 worker 最近完成的派发 epoch（缓存行填充避免派发结束时伪共享）。
    done_epoch: Vec<Padded<AtomicU64>>,
    /// 该 worker 的线程已经退出（正常停止或 panic）；`run` 据此拒绝无限等待。
    dead: Vec<AtomicBool>,
    /// 快速哨兵：只有任一 worker 退出后才扫描 `dead[..]`。
    any_dead: AtomicBool,
    /// 测试/故障注入：下一个循环让该 worker panic 退出。
    fault: Vec<AtomicBool>,
    stop: AtomicBool,
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    /// 条件变量等待者计数；只为「没有等待者时跳过 `notify_all`」而存在。
    sleepers: Padded<AtomicUsize>,
    sleepers_lock: Mutex<()>,
    /// stage 屏障的等待锁；屏障等待必须**睡着等**，不能自旋 —— 阶段之间往往
    /// 有毫秒级的不平衡，早完成的 worker 自旋会和还在干活的 worker 抢核。
    stage: Mutex<()>,
    stage_cv: Condvar,
    /// 屏障等待者计数（只在 >0 时才需要 `notify_all`）。
    stage_sleepers: Padded<AtomicUsize>,
    /// 主线程睡眠位（避免未睡眠时的 `done` 锁与 `notify_one`）。
    main_sleeping: Padded<AtomicBool>,
    done: Mutex<()>,
    finish: Condvar,
    /// run() 单飞：ForkJoin 是 Sync，但同一时刻只能有一个任务。
    run_lock: Mutex<()>,
    cv: Condvar,
    spin_limit: u32,
}

pub struct ForkJoin {
    shared: Option<Arc<Shared>>,
    handles: Vec<thread::JoinHandle<()>>,
    /// When set, this is an adapter over a runtime-owned compute executor;
    /// `shared`/`handles` are `None`/empty and no private threads are created.
    compute: Option<Arc<ComputeExecutor>>,
}

/// 池子不可用时返回的错误（spawn 失败、worker 死亡）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ForkJoinError {
    InvalidParts,
    Spawn { message: String },
    WorkerDied { worker: usize, parts: usize },
}

impl std::fmt::Display for ForkJoinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ForkJoinError::InvalidParts => {
                write!(f, "ForkJoin worker 数必须在 1..={PARTS_MASK} 之间")
            }
            ForkJoinError::Spawn { message } => write!(f, "spawn fj worker 失败: {message}"),
            ForkJoinError::WorkerDied { worker, parts } => write!(
                f,
                "fork/join worker {worker} 已退出，无法完成本任务（parts={parts}）"
            ),
        }
    }
}

impl std::error::Error for ForkJoinError {}

impl ForkJoin {
    /// 创建池子；spawn 失败或 `parts == 0` 时 panic（文档化行为）。
    ///
    /// 需要把失败上抛为错误时用 [`Self::try_new`]。
    pub fn new(parts: usize, spin_limit: u32) -> Self {
        match Self::try_new(parts, spin_limit) {
            Ok(pool) => pool,
            Err(err) => panic!("ForkJoin::new: {err}"),
        }
    }

    /// 创建池子并把失败作为 [`ForkJoinError`] 返回（不 panic）。
    pub fn try_new(parts: usize, spin_limit: u32) -> Result<Self, ForkJoinError> {
        if parts == 0 || parts > PARTS_MASK as usize {
            return Err(ForkJoinError::InvalidParts);
        }
        let shared = Arc::new(Shared {
            parts,
            epoch: AtomicU64::new(0),
            run_parts: AtomicU64::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            remaining: Padded(AtomicUsize::new(0)),
            barrier: Padded(AtomicUsize::new(0)),
            aborted: Padded(AtomicBool::new(false)),
            done_epoch: (0..parts).map(|_| Padded(AtomicU64::new(0))).collect(),
            dead: (0..parts).map(|_| AtomicBool::new(false)).collect(),
            any_dead: AtomicBool::new(false),
            fault: (0..parts).map(|_| AtomicBool::new(false)).collect(),
            stop: AtomicBool::new(false),
            panic: Mutex::new(None),
            sleepers: Padded(AtomicUsize::new(0)),
            sleepers_lock: Mutex::new(()),
            stage: Mutex::new(()),
            stage_cv: Condvar::new(),
            stage_sleepers: Padded(AtomicUsize::new(0)),
            main_sleeping: Padded(AtomicBool::new(false)),
            done: Mutex::new(()),
            finish: Condvar::new(),
            run_lock: Mutex::new(()),
            cv: Condvar::new(),
            spin_limit,
        });
        let mut handles = Vec::with_capacity(parts);
        for w in 0..parts {
            let sh = Arc::clone(&shared);
            match thread::Builder::new()
                .name(format!("fj-{w}"))
                .spawn(move || worker(w, sh))
            {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    shared.stop.store(true, Ordering::Release);
                    {
                        let _g = lock(&shared.sleepers_lock);
                        shared.cv.notify_all();
                    }
                    for handle in handles {
                        handle.thread().unpark();
                        let _ = handle.join();
                    }
                    return Err(ForkJoinError::Spawn {
                        message: err.to_string(),
                    });
                }
            }
        }
        Ok(ForkJoin {
            shared: Some(shared),
            handles,
            compute: None,
        })
    }

    /// Build a non-owning adapter over a shared compute executor. The caller
    /// owns the worker lifetime; this object must not outlive it.
    ///
    /// Unlike an owned [`ForkJoin`], this adapter delegates to
    /// `ComputeExecutor::run_secondary_staged` (which supports re-entrancy,
    /// shard auto-chunking, and `stages <= 16`), and `alive_workers` /
    /// `worker_is_dead` reflect the executor's configured part count rather
    /// than per-worker exit flags.
    pub fn from_executor(executor: Arc<ComputeExecutor>) -> Self {
        Self {
            shared: None,
            handles: Vec::new(),
            compute: Some(executor),
        }
    }

    #[inline]
    pub fn parts(&self) -> usize {
        self.compute.as_ref().map_or_else(
            || self.shared.as_ref().expect("owned ForkJoin").parts,
            |compute| compute.parts(),
        )
    }

    /// The shared compute executor backing this fork/join adapter, if any.
    /// Used when the owning runtime rebuilds its DAG runner for profiling.
    pub fn compute_executor(&self) -> Option<Arc<ComputeExecutor>> {
        self.compute.as_ref().map(Arc::clone)
    }

    /// 仍然存活的 worker 数（诊断/回归测试用）。
    pub fn alive_workers(&self) -> usize {
        if let Some(compute) = &self.compute {
            return compute.parts();
        }
        self.shared
            .as_ref()
            .expect("owned ForkJoin")
            .dead
            .iter()
            .filter(|flag| !flag.load(Ordering::Acquire))
            .count()
    }

    /// 指定 worker 是否已经退出。
    pub fn worker_is_dead(&self, worker: usize) -> bool {
        if self.compute.is_some() {
            return false;
        }
        self.shared
            .as_ref()
            .expect("owned ForkJoin")
            .dead
            .get(worker)
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    /// 故障注入（测试/诊断）：下一个循环让 `worker` panic 退出，用来验证
    /// `run` 在 worker 死亡时是有界返回而不是 100% CPU 自旋。
    #[doc(hidden)]
    pub fn inject_worker_fault(&self, worker: usize) {
        let Some(shared) = &self.shared else {
            return;
        };
        if let Some(flag) = shared.fault.get(worker) {
            flag.store(true, Ordering::Release);
        }
        {
            let _guard = lock(&shared.sleepers_lock);
            shared.cv.notify_all();
        }
        for h in &self.handles {
            h.thread().unpark();
        }
    }

    /// 执行 `parts` 片任务；worker 死亡或 spawn 失败时 panic。
    ///
    /// 任务体内的 panic 会被原样 `resume_unwind` 给调用者（与旧行为一致）。
    pub fn run<F: Fn(usize) + Sync>(&self, parts: usize, f: F) {
        if let Err(err) = self.try_run(parts, f) {
            panic!("ForkJoin::run 失败: {err}");
        }
    }

    /// [`Self::run`] 的可失败版本：worker 死亡时返回错误而不是 panic。
    pub fn try_run<F: Fn(usize) + Sync>(&self, parts: usize, f: F) -> Result<(), ForkJoinError> {
        self.try_run_staged(parts, 1, |w, _| f(w))
    }

    /// 一次派发跑多个 stage：stage 之间是**全屏障**（所有参与者都完成 stage s
    /// 之后才有人进入 stage s+1）。
    ///
    /// 用来把同一周期里「先后依赖但不需要主线程参与」的两段并行工作合并成
    /// 一次唤醒，省掉一次完整的派发开销（旧实现 w16 每周期两次 `run`
    /// 各付约 58 µs）。无 panic 时语义与「两次 `run`」逐位一致：分片归属不变、
    /// 屏障等价于两次 `run` 的 join。
    ///
    /// stage body 必须可被中止：任一参与者 panic（被 `catch_unwind` 记下）或
    /// 死亡后，本派发置 `aborted`，**所有**参与者都跳过剩余 stage、只递减
    /// `remaining`，主线程随后 `resume_unwind`。因此后续 stage 绝不会在半提交
    /// 状态上继续执行（旧实现会让存活者接着跑下一 stage，污染已部分写入的状态）。
    ///
    /// 任一参与者死亡时：屏障等待方看到 `dead` 立刻放行（不会永久阻塞），
    /// 主线程在有界时间内返回 [`ForkJoinError::WorkerDied`]。
    pub fn run_staged<F: Fn(usize, usize) + Sync>(&self, parts: usize, stages: usize, f: F) {
        if let Err(err) = self.try_run_staged(parts, stages, f) {
            panic!("ForkJoin::run_staged 失败: {err}");
        }
    }

    /// [`Self::run_staged`] 的可失败版本。
    pub fn try_run_staged<F: Fn(usize, usize) + Sync>(
        &self,
        parts: usize,
        stages: usize,
        f: F,
    ) -> Result<(), ForkJoinError> {
        if let Some(compute) = &self.compute {
            assert!(parts > 0 && stages > 0);
            compute.run_secondary_staged(parts, stages, &f);
            return Ok(());
        }
        // 上一个任务 panic 会让守卫在 unwind 中释放并中毒；池本身仍可用，
        // 所以这里取回 poisoned 内部值而不是再次 panic。
        let shared = self.shared.as_ref().expect("owned ForkJoin");
        let _single_flight = lock(&shared.run_lock);
        assert!(parts <= shared.parts);
        assert!(parts > 0 && stages > 0);
        if shared.any_dead.load(Ordering::Acquire)
            && let Some(worker) = (0..parts).position(|w| shared.dead[w].load(Ordering::Acquire))
        {
            return Err(ForkJoinError::WorkerDied { worker, parts });
        }
        // SAFETY: the main thread blocks in `run` until every participant has
        // finished every stage (or every non-finished participant has died),
        // so the borrow of `f` outlives all worker uses.
        let f_ref: &(dyn Fn(usize, usize) + Sync) = &f;
        let f_static: &'static (dyn Fn(usize, usize) + Sync) =
            unsafe { std::mem::transmute(f_ref) };
        let job = Job {
            f: f_static,
            stages,
        };
        shared.job.store(
            &job as *const Job as *mut (),
            // Release：worker 读到 epoch 之后看到的 `job`/`run_parts` 一定是本次的。
            Ordering::Release,
        );
        shared.remaining.store(parts, Ordering::Relaxed);
        shared.barrier.store(0, Ordering::Relaxed);
        shared.aborted.store(false, Ordering::Relaxed);
        shared.main_sleeping.store(false, Ordering::Relaxed);
        // 顺序很重要：`run_parts` 必须**先于** epoch 发布落盘，否则 worker 看到
        // 新 epoch 却读到旧分片数会把自己判成旁观者、永不递减 `remaining`
        // （主线程随即永久等待）。`run_lock` 保证单飞，所以 load+store 安全。
        let mut epoch = shared.epoch.load(Ordering::Relaxed) + 1;
        if epoch >= MAX_EPOCH {
            // `run_parts` stores `epoch` in the top 48 bits; wrap back to 1
            // after clearing `epoch`/`run_parts`/`done_epoch`. Practical
            // reachability requires 2^48 dispatches while a worker never observes
            // an intermediate epoch.
            shared.run_parts.store(0, Ordering::Release);
            shared.epoch.store(0, Ordering::Release);
            for slot in &shared.done_epoch {
                slot.0.store(0, Ordering::Release);
            }
            epoch = 1;
        }
        debug_assert!(epoch < MAX_EPOCH, "ForkJoin epoch 超出 48 位编码上限");
        shared
            .run_parts
            .store((epoch << PARTS_BITS) | parts as u64, Ordering::Release);
        // Release 发布：看到本 epoch 的 worker 一定能看到本次的 job / run_parts。
        shared.epoch.store(epoch, Ordering::Release);
        // Dekker 屏障：防止「发布 epoch 与读取 sleepers」和「worker 递增 sleepers
        // 与重读 epoch」同时重排导致丢唤醒。
        fence(Ordering::SeqCst);
        // 一次 futex 唤醒所有睡着的 worker；没人睡就完全不进内核也不拿锁。
        if shared.sleepers.load(Ordering::Acquire) > 0 {
            let _g = lock(&shared.sleepers_lock);
            shared.cv.notify_all();
        }
        let mut spins = 0u32;
        let mut died: Option<usize> = None;
        loop {
            if shared.remaining.load(Ordering::Acquire) == 0 {
                break;
            }
            // 死亡扫描不便宜（每个参与者一次原子读），先看 `any_dead` 快速位。
            if shared.any_dead.load(Ordering::Acquire)
                && (spins % 512 == 0 || spins >= MAIN_SPIN)
                && let Some(worker) = scan_dead_if_fatal(shared, parts, epoch)
            {
                died = Some(worker);
                break;
            }
            if spins < MAIN_SPIN {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            // 完成信号由「最后一个完成者」置位并按需 notify_one，超时只用于死亡检测粒度。
            if park_for_finish(shared, parts, epoch) {
                break;
            }
        }
        if let Some(worker) = died {
            if shared.aborted.load(Ordering::Acquire) {
                maybe_resume_panic(shared);
            }
            return Err(ForkJoinError::WorkerDied { worker, parts });
        }
        if shared.aborted.load(Ordering::Acquire) {
            maybe_resume_panic(shared);
        }
        Ok(())
    }
}

impl Drop for ForkJoin {
    fn drop(&mut self) {
        if let Some(shared) = &self.shared {
            shared.stop.store(true, Ordering::Release);
            {
                let _g = lock(&shared.sleepers_lock);
                shared.cv.notify_all();
            }
        }
        for h in self.handles.drain(..) {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

#[cold]
#[inline(never)]
fn recover_poisoned<T>(poisoned: std::sync::PoisonError<T>) -> T {
    poisoned.into_inner()
}

/// 取锁但不因中毒而 panic：worker 死亡留下的中毒锁仍应可用。
#[inline]
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(recover_poisoned)
}

#[cold]
#[inline(never)]
fn scan_dead_if_fatal(sh: &Shared, parts: usize, epoch: u64) -> Option<usize> {
    let mut first_dead = None;
    for w in 0..parts {
        if sh.done_epoch[w].0.load(Ordering::Acquire) == epoch {
            continue;
        }
        if sh.dead[w].load(Ordering::Acquire) {
            first_dead.get_or_insert(w);
            continue;
        }
        // A living worker has not finished this epoch yet; keep waiting so we
        // never drop the stack `Job` while it may still execute `f`.
        return None;
    }
    first_dead
}

#[cold]
#[inline(never)]
fn any_worker_dead(sh: &Shared, parts: usize) -> bool {
    (0..parts).any(|w| sh.dead[w].load(Ordering::Acquire))
}

#[cold]
#[inline(never)]
fn maybe_resume_panic(sh: &Shared) {
    let payload = lock(&sh.panic).take();
    if let Some(payload) = payload {
        resume_unwind(payload);
    }
}

#[cold]
#[inline(never)]
fn record_worker_panic(sh: &Shared, payload: Box<dyn std::any::Any + Send>) {
    let discarded = {
        let mut slot = lock(&sh.panic);
        let discarded = if slot.is_none() {
            *slot = Some(payload);
            None
        } else {
            Some(payload)
        };
        // 先置中止位再唤醒屏障等待者：所有参与者都必须走同一
        // 条 abort 路径，绝不能让存活者继续下一个 stage（那会
        // 在 stage 0 的半提交状态上继续写）。
        sh.aborted.store(true, Ordering::Release);
        discarded
    };
    drop(discarded);
    let _guard = lock(&sh.stage);
    sh.stage_cv.notify_all();
}

#[cold]
#[inline(never)]
fn park_for_finish(sh: &Shared, parts: usize, epoch: u64) -> bool {
    let guard = lock(&sh.done);
    sh.main_sleeping.store(true, Ordering::Release);
    fence(Ordering::SeqCst);
    if sh.remaining.load(Ordering::Acquire) == 0
        || (sh.any_dead.load(Ordering::Acquire) && scan_dead_if_fatal(sh, parts, epoch).is_some())
    {
        sh.main_sleeping.store(false, Ordering::Release);
        return sh.remaining.load(Ordering::Acquire) == 0;
    }
    let _ = sh
        .finish
        .wait_timeout(guard, PARK_SLICE)
        .unwrap_or_else(recover_poisoned);
    sh.main_sleeping.store(false, Ordering::Release);
    sh.remaining.load(Ordering::Acquire) == 0
}

#[cold]
#[inline(never)]
fn park_worker(sh: &Shared, w: usize, seen: u64) {
    let guard = lock(&sh.sleepers_lock);
    sh.sleepers.fetch_add(1, Ordering::AcqRel);
    fence(Ordering::SeqCst);
    if sh.epoch.load(Ordering::Acquire) == seen
        && !sh.stop.load(Ordering::Acquire)
        && !sh.fault[w].load(Ordering::Acquire)
    {
        drop(sh.cv.wait(guard).unwrap_or_else(recover_poisoned));
    }
    sh.sleepers.fetch_sub(1, Ordering::Release);
}

/// 测试/故障注入：被点名的 worker 在下一个安全点 panic 退出。
fn check_fault(w: usize, sh: &Shared) {
    if sh.fault[w].load(Ordering::Acquire) && sh.fault[w].swap(false, Ordering::AcqRel) {
        panic!("fork/join worker {w} 故障注入");
    }
}

/// worker 退出（含 panic unwind）时写下死亡哨兵。
struct WorkerExit {
    worker: usize,
    shared: Arc<Shared>,
}

impl Drop for WorkerExit {
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        self.shared.dead[self.worker].store(true, Ordering::Release);
        self.shared.any_dead.store(true, Ordering::Release);
        fence(Ordering::SeqCst);
        {
            let _done = lock(&self.shared.done);
            self.shared.finish.notify_one();
        }
        {
            let _stage = lock(&self.shared.stage);
            self.shared.stage_cv.notify_all();
        }
    }
}

/// 屏障等待：等 `target` 个 stage 完成计数。
///
/// 返回 `true` 表示可以进入下一个 stage；返回 `false` 表示本派发已中止
/// （某个 stage body panic）或有参与者死亡，调用方必须跳过剩余 stage、
/// 直接递减 `remaining`。**所有**参与者看到同一个中止位，因此不会出现
/// 「一部分人跑 stage 1、另一部分人跑 stage 2」的半提交污染。
///
/// 睡着等而不是自旋：stage 之间常有不平衡（phase1 的重尾巴），早完成的
/// worker 自旋会和还在干活的 worker 抢核，实测把 1M 稀疏 w16 的 commit
/// 从 1.5 ms 推到 3.2 ms。`wait_timeout` 只是中止/死亡检测的粒度，正常路径由
/// 最后一个参与者 `notify_all` 立即唤醒。
fn barrier_wait(sh: &Shared, parts: usize, target: usize) -> bool {
    // 先短自旋：小任务（100k 口径每片只有几十微秒）的不平衡在自旋内就补齐，
    // 完全不进内核；大任务的不平衡是毫秒级，自旋预算用完后转睡觉等，避免像
    // 旧版 `yield_now` 循环那样把还在干活的 worker 抢掉。
    let mut spins = 0u32;
    loop {
        if sh.aborted.load(Ordering::Acquire) {
            return false;
        }
        if sh.barrier.load(Ordering::Acquire) >= target {
            return !sh.aborted.load(Ordering::Acquire);
        }
        if sh.any_dead.load(Ordering::Acquire) && any_worker_dead(sh, parts) {
            return false;
        }
        if spins < BARRIER_SPIN {
            spins += 1;
            std::hint::spin_loop();
            continue;
        }
        return barrier_wait_slow(sh, parts, target);
    }
}

#[cold]
#[inline(never)]
fn barrier_wait_slow(sh: &Shared, parts: usize, target: usize) -> bool {
    let mut guard = lock(&sh.stage);
    loop {
        if sh.aborted.load(Ordering::Acquire) {
            return false;
        }
        if sh.barrier.load(Ordering::Acquire) >= target {
            return !sh.aborted.load(Ordering::Acquire);
        }
        if sh.any_dead.load(Ordering::Acquire) && any_worker_dead(sh, parts) {
            return false;
        }
        sh.stage_sleepers.fetch_add(1, Ordering::AcqRel);
        fence(Ordering::SeqCst);
        if sh.aborted.load(Ordering::Acquire) {
            sh.stage_sleepers.fetch_sub(1, Ordering::Release);
            return false;
        }
        if sh.barrier.load(Ordering::Acquire) >= target {
            sh.stage_sleepers.fetch_sub(1, Ordering::Release);
            return !sh.aborted.load(Ordering::Acquire);
        }
        let (next, _) = sh
            .stage_cv
            .wait_timeout(guard, PARK_SLICE)
            .unwrap_or_else(recover_poisoned);
        sh.stage_sleepers.fetch_sub(1, Ordering::Release);
        guard = next;
    }
}

/// stage 完成计数 + 唤醒屏障等待者。
///
/// 只有「本 stage 的最后一个完成者」才进锁 `notify_all`：否则阶段边界上 16 个
/// worker 会各自抢一次屏障锁（实测这就是 w16 小任务反而变慢的主因）。
#[inline]
fn barrier_release(sh: &Shared, parts: usize) {
    let count = sh.barrier.fetch_add(1, Ordering::AcqRel) + 1;
    if count % parts == 0 {
        barrier_notify_waiters(sh);
    }
}

#[cold]
#[inline(never)]
fn barrier_notify_waiters(sh: &Shared) {
    fence(Ordering::SeqCst);
    if sh.stage_sleepers.load(Ordering::Acquire) > 0 {
        let _guard = lock(&sh.stage);
        sh.stage_cv.notify_all();
    }
}

fn worker(w: usize, sh: Arc<Shared>) {
    let _exit = WorkerExit {
        worker: w,
        shared: Arc::clone(&sh),
    };
    let mut seen = 0u64;
    let mut spins = 0u32;
    loop {
        check_fault(w, &sh);
        let e = sh.epoch.load(Ordering::Acquire);
        if e != seen {
            seen = e;
            spins = 0;
            let run_parts = sh.run_parts.load(Ordering::Acquire);
            // 只有「分片数与本 epoch 完全匹配」的 worker 才触碰 `job`：
            // `job` 指针可能已经指向下一次派发，落后 worker 一律跳过。
            if run_parts >> PARTS_BITS == e {
                let parts = (run_parts & PARTS_MASK) as usize;
                if w < parts {
                    let job = unsafe { &*(sh.job.load(Ordering::Acquire) as *const Job) };
                    let f = unsafe { &*job.f };
                    for stage in 0..job.stages {
                        if stage > 0 && !barrier_wait(&sh, parts, stage * parts) {
                            // 本派发已中止（别的 stage body panic 或 worker 死亡）：
                            // 跳过剩余 stage，只递减 remaining。
                            break;
                        }
                        let result = catch_unwind(AssertUnwindSafe(|| f(w, stage)));
                        if let Err(payload) = result {
                            record_worker_panic(&sh, payload);
                            break;
                        }
                        if sh.aborted.load(Ordering::Acquire) {
                            // 其他参与者在 stage body 期间中止了本派发。
                            break;
                        }
                        // stage 完成计数：最后一个 stage 没有后续等待者，跳过屏障。
                        if stage + 1 < job.stages {
                            barrier_release(&sh, parts);
                        }
                    }
                    // Decrement `remaining` BEFORE publishing `done_epoch[w] = e`
                    // so `scan_dead_if_fatal` observing `done_epoch[w] == e`
                    // guarantees this worker cannot issue a stale decrement into
                    // the next epoch after `WorkerDied`.
                    let prev_remaining = sh.remaining.fetch_sub(1, Ordering::Release);
                    sh.done_epoch[w].0.store(e, Ordering::Release);
                    if prev_remaining == 1 {
                        fence(Ordering::SeqCst);
                        if sh.main_sleeping.load(Ordering::Acquire) {
                            let _done = lock(&sh.done);
                            sh.finish.notify_one();
                        }
                    }
                }
            }
            // 屏障在 stage 之间由 worker 自己计数，主线程不参与。
            continue;
        }
        if sh.stop.load(Ordering::Acquire) {
            return;
        }
        if spins < sh.spin_limit {
            spins += 1;
            std::hint::spin_loop();
        } else {
            park_worker(&sh, w, seen);
        }
    }
}
