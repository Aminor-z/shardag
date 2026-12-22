//! 派发地板回归：固定「每 shard 记账成本」与「helper 缺席时的 caller 吞吐」。
//!
//! 这两条钉住 2026-11 的两次退化：
//! 1. 每个 shard 完成时做 O(wakers) 唤醒 + 三把锁 → 每 shard 100 ns 级；
//! 2. caller 先 `park_timeout(100 µs)` 再领取 → helper 缺席时一 shard 150 µs。
//!
//! 断言给 10–100× 余量，只拦「量级回归」，不做墙钟微基准。

use shardag_exec::compute::ComputeExecutor;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

fn spawn_parked_wakers(n: usize) -> (Vec<thread::JoinHandle<()>>, Arc<AtomicBool>) {
    let stop = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();
    let mut ready = Vec::new();
    for _ in 0..n {
        let (tx, rx) = mpsc::channel();
        let stop = Arc::clone(&stop);
        handles.push(thread::spawn(move || {
            let _ = tx.send(());
            while !stop.load(Ordering::Acquire) {
                thread::park();
            }
        }));
        ready.push(rx);
    }
    for rx in ready {
        let _ = rx.recv();
    }
    (handles, stop)
}

fn stop_wakers(handles: Vec<thread::JoinHandle<()>>, stop: Arc<AtomicBool>) {
    stop.store(true, Ordering::Release);
    for handle in &handles {
        handle.thread().unpark();
    }
    for handle in handles {
        let _ = handle.join();
    }
}

/// helper 全部在睡（最坏情况）：caller 必须自己把 128 个 shard 跑完，
/// 不能每个 shard 先睡 100 µs（旧实现约 20 ms）。
#[test]
fn caller_never_parks_while_a_shard_is_claimable() {
    let (handles, stop) = spawn_parked_wakers(8);
    let executor = ComputeExecutor::try_new_external(8).expect("executor");
    for handle in &handles {
        executor.register_waker(handle.thread().clone());
    }
    executor.run(128, |_| {});
    let started = Instant::now();
    executor.run(128, |_| {});
    let elapsed = started.elapsed();
    stop_wakers(handles, stop);
    assert!(
        elapsed < Duration::from_millis(2),
        "128 个空 shard 在 helper 缺席时用了 {elapsed:?}（旧实现约 20 ms）"
    );
}

/// 每 shard 的收尾成本：1024 个空 shard 总量必须远低于「每 shard 一次唤醒 /
/// 一次锁」的量级（旧实现有 waker 时约 160 ms）。
#[test]
fn per_shard_bookkeeping_stays_cheap() {
    let (handles, stop) = spawn_parked_wakers(8);
    let executor = ComputeExecutor::try_new_external(8).expect("executor");
    for handle in &handles {
        executor.register_waker(handle.thread().clone());
    }
    executor.run(1024, |_| {});
    let started = Instant::now();
    executor.run(1024, |_| {});
    let elapsed = started.elapsed();
    stop_wakers(handles, stop);
    assert!(
        elapsed < Duration::from_millis(10),
        "1024 个空 shard 用了 {elapsed:?}（旧实现有 waker 时约 160 ms）"
    );
}
