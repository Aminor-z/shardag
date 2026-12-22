//! ForkJoin 的活性回归：worker 死亡时 `run` 必须报错返回而不是 100% CPU 自旋，
//! 且 panic/锁中毒之后池子仍可复用。
//!
//! 所有可能挂住的调用都放在 `thread::spawn` + `recv_timeout` 里断言，旧实现
//! 挂住时测试有界失败而不是把套件拖死。
use shardag_exec::forkjoin::{ForkJoin, ForkJoinError};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// worker 死亡后 `try_run` 必须毫秒级返回 `WorkerDied`（旧实现永久自旋）。
#[test]
fn dead_worker_fails_fast_instead_of_spinning() {
    let pool = Arc::new(ForkJoin::new(2, 10));
    // 空闲 worker 被点名后在下一次循环 panic 退出。
    pool.inject_worker_fault(1);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !pool.worker_is_dead(1) {
        assert!(Instant::now() < deadline, "被注入故障的 worker 没有退出");
        thread::yield_now();
    }
    assert_eq!(pool.alive_workers(), 1);

    let started_at = Instant::now();
    let err = pool.try_run(2, |_| {}).expect_err("缺少 worker 必须报错");
    assert!(
        matches!(err, ForkJoinError::WorkerDied { worker: 1, .. }),
        "期望 WorkerDied，得到 {err:?}"
    );
    assert!(
        started_at.elapsed() < Duration::from_secs(1),
        "worker 死后必须有界返回，实际 {:?}",
        started_at.elapsed()
    );
}

/// 只用到存活 worker 的分片数仍然可用：死亡 worker 不参与本次任务时可以安全跳过。
#[test]
fn pool_stays_usable_for_partitions_that_skip_dead_worker() {
    let pool = Arc::new(ForkJoin::new(2, 10));
    pool.inject_worker_fault(1);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !pool.worker_is_dead(1) {
        assert!(Instant::now() < deadline, "被注入故障的 worker 没有退出");
        thread::yield_now();
    }
    let sum = Arc::new(AtomicU64::new(0));
    let (tx, rx) = mpsc::channel();
    {
        let pool = Arc::clone(&pool);
        let sum = Arc::clone(&sum);
        thread::spawn(move || {
            let result = pool.try_run(1, |_| {
                sum.fetch_add(1, Ordering::SeqCst);
            });
            let _ = tx.send(result.is_ok());
        });
    }
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)),
        Ok(true),
        "只使用存活 worker 的分片必须能跑完"
    );
    assert_eq!(sum.load(Ordering::SeqCst), 1);
}

/// 任务 panic 会 resume_unwind（旧语义），但池子必须仍可复用。
#[test]
fn task_panic_propagates_and_pool_is_reusable() {
    let pool = Arc::new(ForkJoin::new(2, 10));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.try_run(2, |w| {
            if w == 0 {
                panic!("worker body boom");
            }
        })
        .unwrap();
    }));
    assert!(caught.is_err(), "任务 panic 必须传播给调用者");
    assert_eq!(pool.alive_workers(), 2, "任务 panic 不允许杀死 worker");

    let started_at = Instant::now();
    let (tx, rx) = mpsc::channel();
    {
        let pool = Arc::clone(&pool);
        thread::spawn(move || {
            let result = pool.try_run(2, |_| {});
            let _ = tx.send(result.is_ok());
        });
    }
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)),
        Ok(true),
        "panic 之后池子必须可复用"
    );
    assert!(started_at.elapsed() < Duration::from_secs(1));
}

/// 锁中毒（run_lock 在 resume_unwind 期间被中毒）之后池子仍可复用。
#[test]
fn poisoned_run_lock_stays_usable() {
    let pool = Arc::new(ForkJoin::new(2, 10));
    // 任务 panic 时 run() 正在持有 run_lock，resume_unwind 会把 run_lock 中毒。
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.run(2, |w| {
            if w == 0 {
                panic!("poison run lock");
            }
        });
    }));
    assert_eq!(pool.alive_workers(), 2);
    let (tx, rx) = mpsc::channel();
    {
        let pool = Arc::clone(&pool);
        thread::spawn(move || {
            let _ = tx.send(pool.try_run(2, |_| {}).is_ok());
        });
    }
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)),
        Ok(true),
        "run_lock 中毒后池子必须仍可复用"
    );
}

/// `try_new(0, ..)` 返回错误而不是 panic（原来 `new` 里是 assert）。
#[test]
fn zero_parts_is_a_config_error_not_a_panic() {
    assert!(matches!(
        ForkJoin::try_new(0, 10),
        Err(ForkJoinError::InvalidParts)
    ));
}

/// 反复 run 的正常路径不被 park 退让拖慢（worker 完成会 unpark 主线程）。
#[test]
fn repeated_runs_stay_fast() {
    let pool = ForkJoin::new(8, 200);
    let started_at = Instant::now();
    for _ in 0..10_000 {
        pool.run(8, |_| std::hint::spin_loop());
    }
    let elapsed = started_at.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "10k 次空 run 不应超过 10s（实际 {elapsed:?}）"
    );
}
