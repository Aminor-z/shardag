//! ForkJoin 派发固定开销：空任务 `run` 的 p50/p99（w8 / w16 / 少分片）。
//!
//! 跑法（必须 release，否则测的是 debug 的 spin/park 路径）：
//! ```text
//! cargo test --release -p shardag-exec --test dispatch_overhead -- --nocapture
//! ```
//!
//! 三组数字说明同一件事：
//! 1. worker 还在自旋时（`pool8/parts8`、`pool16/parts8…12`）派发是 O(1)：
//!    一次 `run_parts` 发布 + 一次 `notify_all`，p50 ≈ 1 µs；
//! 2. worker 已经 park 时，成本由「把 N 个线程调度起来」的延迟决定，在这台
//!    16 核 / load 6–10 的机器上 p50 ≈ 57–61 µs、p99 数百 µs（旧实现是逐 worker
//!    `unpark` + 每个 worker 完成后抢 `runner` 互斥量：p50 ≈ 58 µs / p99 ≈ 2.05 ms，
//!    差别在 p99 与少分片路径）；
//! 3. 所以同一份代码的 p50 会在 1 µs 和 60 µs 之间跳变 —— 断言只兜「挂住 /
//!    量级崩坏」，具体数字看 stdout。
use shardag_exec::forkjoin::ForkJoin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    if sorted.is_empty() {
        return Duration::ZERO;
    }
    let index = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[index]
}

fn measure(pool: &Arc<ForkJoin>, parts: usize, iterations: usize) -> (Duration, Duration) {
    let sink = AtomicU64::new(0);
    for _ in 0..1000 {
        pool.run(parts, |w| {
            sink.fetch_add(w as u64, Ordering::Relaxed);
        });
    }
    let mut samples = Vec::with_capacity(iterations);
    for i in 0..iterations {
        let started = Instant::now();
        pool.run(parts, |w| {
            sink.fetch_add(w as u64 + i as u64, Ordering::Relaxed);
        });
        samples.push(started.elapsed());
    }
    samples.sort();
    (percentile(&samples, 0.5), percentile(&samples, 0.99))
}

#[test]
fn empty_dispatch_overhead_is_bounded() {
    let cases = [(8usize, 8usize), (16, 8), (16, 12), (16, 16)];
    let mut report = Vec::new();
    for (pool_n, parts) in cases {
        let pool = Arc::new(ForkJoin::new(pool_n, 200));
        let (p50, p99) = measure(&pool, parts, 3000);
        println!(
            "empty dispatch pool{pool_n} parts{parts}: p50 {:.2} us, p99 {:.2} us",
            p50.as_secs_f64() * 1e6,
            p99.as_secs_f64() * 1e6
        );
        report.push((pool_n, parts, p50, p99));
    }
    for (pool_n, parts, p50, p99) in report {
        // 数字依赖「派发时 worker 是否还在自旋」以及机器负载：同一台机器上
        // 同一份代码的 p50 会在 1 µs / 60 µs 之间跳（parked 状态要等调度）。
        // 所以这里只兜住「挂住 / 逐 worker 唤醒量级崩坏」，具体数字看 stdout。
        let _ = (pool_n, parts);
        // 这里只兜「挂住 / 量级崩坏」：空派发在 16 核机上会随外部负载在
        // 1 µs（worker 还在自旋）到几十 µs（已 park 待调度）之间跳，CI 上
        // 偶发的调度尖峰不应把测试打红。真正的 liveness 由
        // `forkjoin_liveness.rs` 的有界超时用例负责。
        assert!(
            p50 < Duration::from_millis(5),
            "pool{pool_n} parts{parts} 空派发 p50 = {p50:?} 疑似挂住"
        );
        assert!(
            p99 < Duration::from_millis(50),
            "pool{pool_n} parts{parts} 空派发 p99 = {p99:?} 疑似挂住"
        );
    }
}
