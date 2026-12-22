//! `run_staged` 的中止语义回归。
//!
//! 旧实现把 stage body 的 panic `catch_unwind` 记下后仍然 `barrier_release`
//! 并继续执行后续 stage：存活 worker 会在 stage 0 已部分提交的世界状态上跑
//! stage 1，造成数据污染（旧路径两次 `run` panic 会立即 `resume_unwind`，
//! 根本不会跑第二段）。修复后任一 stage body panic / 参与者死亡都会置本派发
//! 的 aborted 位，所有参与者跳过剩余 stage。

use shardag_exec::compute::ComputeExecutor;
use shardag_exec::forkjoin::{ForkJoin, ForkJoinError};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

/// stage 0 里 worker 0 panic：stage 1 一次都不能执行，主线程收到 panic，
/// 池子保持可复用。
#[test]
fn staged_panic_aborts_remaining_stages_and_pool_is_reusable() {
    let pool = Arc::new(ForkJoin::new(8, 100));
    let stage1_runs = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::channel();
    {
        let pool = Arc::clone(&pool);
        let stage1_runs = Arc::clone(&stage1_runs);
        thread::spawn(move || {
            let caught = catch_unwind(AssertUnwindSafe(|| {
                pool.run_staged(8, 2, |worker, stage| {
                    if stage == 0 && worker == 0 {
                        panic!("stage 0 body boom");
                    }
                    if stage == 1 {
                        stage1_runs.fetch_add(1, Ordering::SeqCst);
                    }
                });
            }));
            let _ = tx.send(caught.is_err());
        });
    }
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)),
        Ok(true),
        "stage 0 panic 必须在有界时间内传播给主线程"
    );
    assert_eq!(
        stage1_runs.load(Ordering::SeqCst),
        0,
        "stage 0 panic 后 stage 1 不得执行（旧实现会让存活 worker 继续）"
    );
    assert_eq!(
        pool.alive_workers(),
        8,
        "stage body panic 不允许杀死 worker"
    );

    // 中止标记只能影响本次派发，下一次正常派发必须跑满所有 stage。
    let runs = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::channel();
    {
        let pool = Arc::clone(&pool);
        let runs = Arc::clone(&runs);
        thread::spawn(move || {
            let result = pool.try_run_staged(8, 2, |_, stage| {
                if stage == 1 {
                    runs.fetch_add(1, Ordering::SeqCst);
                }
            });
            let _ = tx.send(result.is_ok());
        });
    }
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)),
        Ok(true),
        "panic 之后池子必须可复用"
    );
    assert_eq!(
        runs.load(Ordering::SeqCst),
        8,
        "重新派发后 stage 1 应该被全部 8 个参与者执行"
    );
}

/// 故障注入让 worker 0 死亡后跑 staged 任务：必须有界返回 `WorkerDied`
/// 而不是挂死，且 stage 1 不执行。
#[test]
fn staged_with_dead_worker_returns_and_skips_remaining_stages() {
    let pool = Arc::new(ForkJoin::new(8, 100));
    pool.inject_worker_fault(0);
    let deadline_started = std::time::Instant::now();
    while !pool.worker_is_dead(0) {
        assert!(
            deadline_started.elapsed() < Duration::from_secs(5),
            "被注入故障的 worker 没有退出"
        );
        thread::yield_now();
    }
    let stage1_runs = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::channel();
    {
        let pool = Arc::clone(&pool);
        let stage1_runs = Arc::clone(&stage1_runs);
        thread::spawn(move || {
            let result = pool.try_run_staged(8, 2, |_, stage| {
                if stage == 1 {
                    stage1_runs.fetch_add(1, Ordering::SeqCst);
                }
            });
            let _ = tx.send(result);
        });
    }
    let result = rx.recv_timeout(Duration::from_secs(5));
    assert!(
        matches!(result, Ok(Err(ForkJoinError::WorkerDied { worker: 0, .. }))),
        "死亡 worker 参与的 staged 任务必须有界返回 WorkerDied，实际 {result:?}"
    );
    assert_eq!(
        stage1_runs.load(Ordering::SeqCst),
        0,
        "worker 死亡后 stage 1 不得执行"
    );
}

/// adapter（共享 ComputeExecutor）路径同样必须：stage 屏障按序、stage 0 panic
/// 后 stage 1 一次都不执行、panic 之后池子仍可复用。
#[test]
fn compute_adapter_staged_barrier_and_abort_semantics() {
    let executor = Arc::new(ComputeExecutor::try_new(4).expect("executor"));

    // 1) 屏障：stage 1 开始时，stage 0 的所有 shard 都已结束。
    let stage0_done = Arc::new(AtomicUsize::new(0));
    let stage1_violations = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::channel();
    {
        let adapter_stage = ForkJoin::from_executor(Arc::clone(&executor));
        let stage0_done = Arc::clone(&stage0_done);
        let stage1_violations = Arc::clone(&stage1_violations);
        thread::spawn(move || {
            let result = adapter_stage.try_run_staged(4, 2, |_, stage| {
                if stage == 0 {
                    stage0_done.fetch_add(1, Ordering::SeqCst);
                } else if stage0_done.load(Ordering::SeqCst) != 4 {
                    stage1_violations.fetch_add(1, Ordering::SeqCst);
                }
            });
            let _ = tx.send(result.is_ok());
        });
    }
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(true));
    assert_eq!(
        stage1_violations.load(Ordering::SeqCst),
        0,
        "stage 1 不得在 stage 0 全部完成前开始"
    );

    // 2) 中止：stage 0 panic 后 stage 1 不得执行，panic 传播给调用方。
    let stage1_runs = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::channel();
    {
        let adapter = ForkJoin::from_executor(Arc::clone(&executor));
        let stage1_runs = Arc::clone(&stage1_runs);
        thread::spawn(move || {
            let caught = catch_unwind(AssertUnwindSafe(|| {
                adapter.run_staged(4, 2, |worker, stage| {
                    if stage == 0 && worker == 0 {
                        panic!("adapter stage 0 boom");
                    }
                    if stage == 1 {
                        stage1_runs.fetch_add(1, Ordering::SeqCst);
                    }
                });
            }));
            let _ = tx.send(caught.is_err());
        });
    }
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)),
        Ok(true),
        "stage 0 panic 必须在有界时间内传播给调用方"
    );
    assert_eq!(
        stage1_runs.load(Ordering::SeqCst),
        0,
        "adapter 路径 stage 0 panic 后 stage 1 不得执行"
    );

    // 3) 中止位只影响本次派发：下一次派发两个 stage 都跑满。
    let runs = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::channel();
    {
        let adapter = ForkJoin::from_executor(Arc::clone(&executor));
        let runs = Arc::clone(&runs);
        thread::spawn(move || {
            let _ = adapter.try_run_staged(4, 2, |_, stage| {
                if stage == 1 {
                    runs.fetch_add(1, Ordering::SeqCst);
                }
            });
            let _ = tx.send(());
        });
    }
    rx.recv_timeout(Duration::from_secs(5)).expect("reuse");
    assert_eq!(
        runs.load(Ordering::SeqCst),
        4,
        "panic 之后 adapter 必须可复用，stage 1 应被 4 个参与者执行"
    );

    let _ = AtomicBool::new(true);
}
