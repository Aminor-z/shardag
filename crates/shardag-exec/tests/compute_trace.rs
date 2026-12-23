//! `ComputeExecutor` 追踪与 claim 行为回归（原 `src/compute.rs` 内联测试）。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use shardag_exec::compute::{ComputeExecutor, TaskTraceGuard};

#[test]
fn trace_records_caller_and_pool_shards_with_parent() {
    let executor = ComputeExecutor::try_new(4).expect("executor");
    executor.set_trace_enabled(true);
    let _guard = TaskTraceGuard::enter(7, Instant::now());
    executor.run(4, |_| std::thread::sleep(Duration::from_millis(1)));
    drop(_guard);

    let spans = executor.take_trace();
    assert_eq!(spans.len(), 4);
    assert!(spans.iter().all(|span| span.parent == Some(7)));
    assert!(spans.iter().all(|span| span.lane == 0));
    assert!(spans.iter().all(|span| span.end >= span.start));
    assert!(spans.iter().any(|span| span.worker.is_none()));
    assert!(spans.iter().any(|span| span.worker.is_some()));
}

#[test]
fn trace_is_off_by_default() {
    let executor = ComputeExecutor::try_new(2).expect("executor");
    let _guard = TaskTraceGuard::enter(9, Instant::now());
    executor.run(2, |_| {});
    drop(_guard);
    assert!(executor.take_trace().is_empty());
}

#[test]
fn shards_can_outnumber_workers() {
    let executor = ComputeExecutor::try_new(2).expect("executor");
    let seen = std::sync::Mutex::new(Vec::new());
    executor.run(16, |shard| {
        seen.lock().unwrap().push(shard);
    });
    let mut seen = seen.into_inner().unwrap();
    seen.sort_unstable();
    assert_eq!(seen, (0..16).collect::<Vec<_>>());
}

#[test]
fn replacing_wake_hook_targets_rebuilt_scheduler() {
    let executor = ComputeExecutor::try_new_external(2).expect("lane-only executor");
    let old = Arc::new(AtomicUsize::new(0));
    let new = Arc::new(AtomicUsize::new(0));
    let old_hook = Arc::clone(&old);
    executor.set_wake_hook(Arc::new(move || {
        old_hook.fetch_add(1, Ordering::Relaxed);
    }));
    let new_hook = Arc::clone(&new);
    executor.set_wake_hook(Arc::new(move || {
        new_hook.fetch_add(1, Ordering::Relaxed);
    }));

    executor.run(4, |_| std::thread::sleep(Duration::from_millis(1)));

    assert_eq!(
        old.load(Ordering::Relaxed),
        0,
        "the stale hook from the previous DAG runner must not be called"
    );
    assert!(
        new.load(Ordering::Relaxed) > 0,
        "the replacement hook must wake the rebuilt DAG runner"
    );
}

#[test]
fn fair_claim_visits_each_helper_before_second_round() {
    let executor = Arc::new(ComputeExecutor::try_new_external(8).expect("lane-only executor"));
    let stop = Arc::new(AtomicBool::new(false));
    let hits = Arc::new((0..4).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
    let barrier = Arc::new(std::sync::Barrier::new(5));
    let mut helpers = Vec::new();
    for worker in 0..4 {
        let executor = Arc::clone(&executor);
        let stop = Arc::clone(&stop);
        let hits = Arc::clone(&hits);
        let barrier = Arc::clone(&barrier);
        helpers.push(std::thread::spawn(move || {
            barrier.wait();
            while !stop.load(Ordering::Acquire) {
                if executor.try_help(worker) {
                    hits[worker].fetch_add(1, Ordering::Relaxed);
                } else {
                    std::thread::yield_now();
                }
            }
        }));
    }
    barrier.wait();
    executor.run(8, |_| std::thread::sleep(Duration::from_millis(2)));
    stop.store(true, Ordering::Release);
    for helper in helpers {
        helper.join().unwrap();
    }
    assert!(
        hits.iter().all(|hit| hit.load(Ordering::Relaxed) > 0),
        "fair claim must give every helper a turn before a second shard: {hits:?}"
    );
}

#[test]
fn external_workers_can_help_compute_lanes() {
    let executor = Arc::new(ComputeExecutor::try_new_external(2).expect("lane-only executor"));
    let stop = Arc::new(AtomicBool::new(false));
    let hits = Arc::new((0..2).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
    let mut helpers = Vec::new();
    for worker in 0..2 {
        let executor = Arc::clone(&executor);
        let stop = Arc::clone(&stop);
        let hits = Arc::clone(&hits);
        helpers.push(std::thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                if executor.try_help(worker) {
                    hits[worker].fetch_add(1, Ordering::Relaxed);
                } else {
                    std::thread::yield_now();
                }
            }
        }));
    }
    executor.run(8, |_| std::thread::sleep(Duration::from_millis(1)));
    stop.store(true, Ordering::Release);
    for helper in helpers {
        helper.join().unwrap();
    }
    assert!(
        hits.iter()
            .map(|hit| hit.load(Ordering::Relaxed))
            .sum::<usize>()
            > 0
    );
}

#[test]
fn multiple_registered_wake_hooks_all_fire_and_unregister() {
    let executor = ComputeExecutor::try_new_external(2).expect("lane-only executor");
    let a = Arc::new(AtomicUsize::new(0));
    let b = Arc::new(AtomicUsize::new(0));
    let a_hook = Arc::clone(&a);
    let b_hook = Arc::clone(&b);
    let id_a = executor.register_wake_hook(Arc::new(move || {
        a_hook.fetch_add(1, Ordering::Relaxed);
    }));
    let _id_b = executor.register_wake_hook(Arc::new(move || {
        b_hook.fetch_add(1, Ordering::Relaxed);
    }));

    executor.run(4, |_| std::thread::sleep(Duration::from_millis(1)));
    assert!(a.load(Ordering::Relaxed) > 0, "hook A must fire");
    assert!(b.load(Ordering::Relaxed) > 0, "hook B must fire");

    executor.unregister_wake_hook(id_a);
    let a_before = a.load(Ordering::Relaxed);
    let b_before = b.load(Ordering::Relaxed);
    executor.run(4, |_| std::thread::sleep(Duration::from_millis(1)));
    assert_eq!(
        a.load(Ordering::Relaxed),
        a_before,
        "unregistered hook A must not fire"
    );
    assert!(
        b.load(Ordering::Relaxed) > b_before,
        "hook B must continue firing"
    );
}

#[test]
fn reentrant_same_lane_dispatch_runs_inline_without_deadlock() {
    let executor = Arc::new(ComputeExecutor::try_new(2).expect("compute executor"));
    let total = Arc::new(AtomicUsize::new(0));
    let inner_exec = Arc::clone(&executor);
    let inner_total = Arc::clone(&total);
    executor.run(4, move |outer| {
        assert!(shardag_exec::local_dispatch_active());
        inner_exec.run(3, |inner| {
            inner_total.fetch_add(outer * 10 + inner + 1, Ordering::Relaxed);
        });
    });
    assert!(!shardag_exec::local_dispatch_active());
    // sum_{outer=0..4} sum_{inner=0..3} (outer*10 + inner + 1) = 4*(6) + 3*(60) = 204
    assert_eq!(total.load(Ordering::Relaxed), 204);
}
