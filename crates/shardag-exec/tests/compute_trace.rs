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
    // Cooperative helping uses greedy `fetch_add` (not strict round-robin).
    // Hold the caller inside its first shard until all 4 helpers have claimed
    // one shard each (with a bounded wait timeout) so the test is deterministic
    // and deadlock-free without relying on wall-clock sleeps.
    use std::sync::{Condvar, Mutex};

    let executor = Arc::new(ComputeExecutor::try_new_external(8).expect("lane-only executor"));
    let stop = Arc::new(AtomicBool::new(false));
    let hits = Arc::new((0..4).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
    let start_gate = Arc::new(std::sync::Barrier::new(5));
    let seen_helpers = Arc::new((Mutex::new(0usize), Condvar::new()));
    let caller_id = std::thread::current().id();
    let mut helpers = Vec::new();
    for worker in 0..4 {
        let executor = Arc::clone(&executor);
        let stop = Arc::clone(&stop);
        let hits = Arc::clone(&hits);
        let start_gate = Arc::clone(&start_gate);
        helpers.push(std::thread::spawn(move || {
            let mut helped_once = false;
            start_gate.wait();
            while !stop.load(Ordering::Acquire) {
                if !helped_once && executor.try_help_one(worker) {
                    hits[worker].fetch_add(1, Ordering::Relaxed);
                    helped_once = true;
                } else {
                    std::thread::yield_now();
                }
            }
        }));
    }
    start_gate.wait();
    let seen_ref = Arc::clone(&seen_helpers);
    executor.run(8, move |_| {
        if std::thread::current().id() == caller_id {
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            let mut count = seen_ref.0.lock().unwrap();
            while *count < 4 {
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let (next, _) = seen_ref.1.wait_timeout(count, deadline - now).unwrap();
                count = next;
            }
        } else {
            let mut count = seen_ref.0.lock().unwrap();
            *count += 1;
            if *count >= 4 {
                seen_ref.1.notify_all();
            }
        }
    });
    stop.store(true, Ordering::Release);
    for helper in helpers {
        helper.join().unwrap();
    }
    assert!(
        hits.iter().all(|hit| hit.load(Ordering::Relaxed) > 0),
        "cooperative help must let all 4 helpers claim work: {hits:?}"
    );
}

#[test]
fn external_workers_can_help_compute_lanes() {
    let executor = Arc::new(ComputeExecutor::try_new_external(2).expect("lane-only executor"));
    let stop = Arc::new(AtomicBool::new(false));
    let hits = Arc::new((0..2).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
    let start_gate = Arc::new(std::sync::Barrier::new(3));
    let mut helpers = Vec::new();
    for worker in 0..2 {
        let executor = Arc::clone(&executor);
        let stop = Arc::clone(&stop);
        let hits = Arc::clone(&hits);
        let start_gate = Arc::clone(&start_gate);
        helpers.push(std::thread::spawn(move || {
            start_gate.wait();
            while !stop.load(Ordering::Acquire) {
                if executor.try_help(worker) {
                    hits[worker].fetch_add(1, Ordering::Relaxed);
                } else {
                    std::thread::yield_now();
                }
            }
        }));
    }
    start_gate.wait();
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

#[test]
fn zero_parts_is_noop_and_over_limit_parts_auto_chunk_with_barriers() {
    let executor = Arc::new(ComputeExecutor::try_new(2).expect("compute executor"));
    let ran = AtomicUsize::new(0);
    executor.run(0, |_| {
        ran.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(ran.load(Ordering::Relaxed), 0);

    let parts = 16_385usize;
    let sum = AtomicUsize::new(0);
    executor.run(parts, |i| {
        sum.fetch_add(i, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), parts * (parts - 1) / 2);

    let stage0_done = AtomicUsize::new(0);
    let stage1_saw_all = std::sync::atomic::AtomicBool::new(true);
    executor.run_staged(parts, 2, |_, stage| {
        if stage == 0 {
            stage0_done.fetch_add(1, Ordering::Relaxed);
        } else if stage0_done.load(Ordering::Acquire) != parts {
            stage1_saw_all.store(false, Ordering::Relaxed);
        }
    });
    assert_eq!(stage0_done.load(Ordering::Relaxed), parts);
    assert!(stage1_saw_all.load(Ordering::Relaxed));

    // Re-entrant dispatch with `parts > POOL_MAX_SHARDS` also runs cleanly.
    let inner_exec = Arc::clone(&executor);
    let inner_hits = Arc::new(AtomicUsize::new(0));
    let inner_hits_c = Arc::clone(&inner_hits);
    executor.run(1, move |_| {
        inner_exec.run(parts, |_| {
            inner_hits_c.fetch_add(1, Ordering::Relaxed);
        });
    });
    assert_eq!(inner_hits.load(Ordering::Relaxed), parts);
}

#[test]
fn concurrent_profiled_jobs_isolate_compute_spans_by_job_id() {
    use shardag_exec::{AdmissionConfig, DagRunner, DagRunnerMode, RunOptions};
    use shardag_graph::{DagBuilder, output};
    use shardag_plan::CompiledDag;

    let compute = Arc::new(ComputeExecutor::try_new(2).expect("compute executor"));
    compute.set_trace_enabled(true);
    let runner = Arc::new(
        DagRunner::with_config(2, DagRunnerMode::Profiled, AdmissionConfig::new(2)).unwrap(),
    );
    runner.attach_compute_executor(Arc::clone(&compute));

    let barrier = Arc::new(std::sync::Barrier::new(2));
    let make_job = |shards: usize| {
        let compute = Arc::clone(&compute);
        let barrier = Arc::clone(&barrier);
        let mut b = DagBuilder::new();
        b.add("compute_task", move |_| {
            barrier.wait();
            compute.run(shards, |_| {
                std::hint::spin_loop();
            });
            Ok(output(shards as u32))
        });
        Arc::new(CompiledDag::compile(&b.build().unwrap()))
    };
    let dag_a = make_job(3);
    let dag_b = make_job(5);

    let r1 = Arc::clone(&runner);
    let t1 = std::thread::spawn(move || r1.run_compiled_with(&dag_a, RunOptions::profiled()));
    let r2 = Arc::clone(&runner);
    let t2 = std::thread::spawn(move || r2.run_compiled_with(&dag_b, RunOptions::profiled()));

    let rep_a = t1.join().unwrap().unwrap();
    let rep_b = t2.join().unwrap().unwrap();
    assert_ne!(rep_a.job_id(), 0);
    assert_ne!(rep_b.job_id(), 0);
    assert_ne!(rep_a.job_id(), rep_b.job_id());

    let spans_a = compute.take_trace_for_job(rep_a.job_id());
    assert_eq!(spans_a.len(), 3);
    assert!(spans_a.iter().all(|s| s.job_id == Some(rep_a.job_id())));

    // Job B's spans must still remain intact after draining job A.
    let spans_b = compute.take_trace_for_job(rep_b.job_id());
    assert_eq!(spans_b.len(), 5);
    assert!(spans_b.iter().all(|s| s.job_id == Some(rep_b.job_id())));
    assert!(compute.take_trace().is_empty());
}

#[test]
fn cross_lane_inverted_nesting_runs_inline_without_deadlock() {
    let executor = Arc::new(ComputeExecutor::try_new(2).expect("compute executor"));
    let total = Arc::new(AtomicUsize::new(0));
    let inner = Arc::clone(&executor);
    let inner_total = Arc::clone(&total);
    executor.run_secondary(2, move |outer| {
        inner.run(3, |i| {
            inner_total.fetch_add(outer * 10 + i + 1, Ordering::Relaxed);
        });
    });
    // outer=0: 1+2+3=6, outer=1: 11+12+13=36 -> 42
    assert_eq!(total.load(Ordering::Relaxed), 42);
}

#[test]
fn unregister_wake_hook_drops_closure_outside_lock_without_deadlock() {
    struct ReentrantHook(Arc<ComputeExecutor>, Arc<AtomicUsize>);
    impl Drop for ReentrantHook {
        fn drop(&mut self) {
            // Re-entering `unregister_wake_hook` inside Drop must not deadlock.
            self.0.unregister_wake_hook(999_999);
            self.1.fetch_add(1, Ordering::SeqCst);
        }
    }

    let executor = Arc::new(ComputeExecutor::try_new_external(1).expect("executor"));
    let dropped = Arc::new(AtomicUsize::new(0));
    let guard = ReentrantHook(Arc::clone(&executor), Arc::clone(&dropped));
    let id = executor.register_wake_hook(Arc::new(move || {
        let _keep = &guard;
    }));
    executor.unregister_wake_hook(id);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);

    let dropped2 = Arc::new(AtomicUsize::new(0));
    let guard2 = ReentrantHook(Arc::clone(&executor), Arc::clone(&dropped2));
    executor.set_wake_hook(Arc::new(move || {
        let _keep = &guard2;
    }));
    executor.set_wake_hook(Arc::new(|| {}));
    assert_eq!(dropped2.load(Ordering::SeqCst), 1);
}

#[test]
fn unregister_preempt_target_preserves_duplicate_flag_when_active() {
    let executor = Arc::new(ComputeExecutor::try_new_external(2).expect("executor"));
    let flag = Arc::new(AtomicBool::new(false));
    let id1 = executor.register_preempt_target(Arc::clone(&flag));
    let id2 = executor.register_preempt_target(Arc::clone(&flag));
    let seen_after_unregister = Arc::new(AtomicBool::new(false));
    let seen_clone = Arc::clone(&seen_after_unregister);
    let flag_clone = Arc::clone(&flag);
    let exec_clone = Arc::clone(&executor);
    executor.run(1, move |_| {
        exec_clone.unregister_preempt_target(id1);
        seen_clone.store(flag_clone.load(Ordering::Acquire), Ordering::Release);
    });
    assert!(
        seen_after_unregister.load(Ordering::Acquire),
        "unregistering one duplicate id must keep the shared flag active while another id remains"
    );
    executor.unregister_preempt_target(id2);
}

#[test]
fn preempt_token_cancels_run_preemptible_with_bitmask() {
    use shardag_graph::{
        PREEMPT_BIT_CANCELLED, PREEMPT_BIT_COMPUTE, PREEMPT_STOP_MASK, PreemptToken,
    };
    use std::sync::atomic::AtomicU8;

    let executor = Arc::new(ComputeExecutor::try_new(2).expect("compute executor"));
    let flags = Arc::new(AtomicU8::new(0));
    let stop_token = PreemptToken::new(Arc::clone(&flags), PREEMPT_STOP_MASK);
    let ran_after_stop = Arc::new(AtomicUsize::new(0));

    // Non-stop bit (PREEMPT_BIT_COMPUTE) must NOT cancel a stop-mask token.
    flags.store(PREEMPT_BIT_COMPUTE, Ordering::Release);
    let ran_c = Arc::clone(&ran_after_stop);
    let done = executor.run_preemptible(4, &stop_token, move |_| {
        ran_c.fetch_add(1, Ordering::Relaxed);
    });
    assert!(done);
    assert_eq!(ran_after_stop.load(Ordering::Relaxed), 4);

    // Stop bit cancels immediately before remaining shards start.
    flags.store(PREEMPT_BIT_CANCELLED, Ordering::Release);
    let ran_c2 = Arc::clone(&ran_after_stop);
    let done2 = executor.run_preemptible(4, &stop_token, move |_| {
        ran_c2.fetch_add(1, Ordering::Relaxed);
    });
    assert!(!done2);
    assert_eq!(ran_after_stop.load(Ordering::Relaxed), 4);
    assert_eq!(stop_token.bits(), PREEMPT_BIT_CANCELLED);

    // Zero mask must never alias AtomicBool (even when flags holds bits >= 2) or cancel.
    let zero_token = PreemptToken::new(Arc::clone(&flags), 0);
    assert!(!zero_token.is_cancelled());
    let ran_zero = Arc::new(AtomicUsize::new(0));
    let ran_zero_c = Arc::clone(&ran_zero);
    assert!(executor.run_preemptible(4, &zero_token, move |_| {
        ran_zero_c.fetch_add(1, Ordering::Relaxed);
    }));
    assert_eq!(ran_zero.load(Ordering::Relaxed), 4);
    flags.store(PREEMPT_BIT_COMPUTE, Ordering::Release);
    assert!(executor.run_preemptible(2, &zero_token, |_| {}));

    // Safe custom CancelSignal relying on default `as_flag_ref() -> None` cancels soundly.
    struct CustomSignal(AtomicBool);
    impl shardag_graph::CancelSignal for CustomSignal {
        fn is_cancelled(&self) -> bool {
            self.0.load(Ordering::Acquire)
        }
    }
    let custom = CustomSignal(AtomicBool::new(true));
    let custom_ran = AtomicUsize::new(0);
    assert!(!executor.run_preemptible(4, &custom, |_| {
        custom_ran.fetch_add(1, Ordering::Relaxed);
    }));
    assert_eq!(custom_ran.load(Ordering::Relaxed), 0);

    // Non-'static custom CancelSignal flipping mid-dispatch (normal and chunked).
    let local_flag = AtomicBool::new(false);
    struct BorrowedSignal<'a>(&'a AtomicBool);
    impl shardag_graph::CancelSignal for BorrowedSignal<'_> {
        fn is_cancelled(&self) -> bool {
            self.0.load(Ordering::Acquire)
        }
    }
    let borrowed = BorrowedSignal(&local_flag);
    assert!(!executor.run_preemptible(8, &borrowed, |i| {
        if i == 0 {
            local_flag.store(true, Ordering::Release);
        }
    }));
    local_flag.store(false, Ordering::Release);
    assert!(!executor.run_preemptible(16_385, &borrowed, |i| {
        if i == 0 {
            local_flag.store(true, Ordering::Release);
        }
    }));

    // Panicking custom CancelSignal propagates cleanly without hanging external or bricking owned pool.
    struct PanicAfterOne(AtomicUsize);
    impl shardag_graph::CancelSignal for PanicAfterOne {
        fn is_cancelled(&self) -> bool {
            let n = self.0.fetch_add(1, Ordering::AcqRel);
            if n >= 2 {
                panic!("boom inside CancelSignal");
            }
            false
        }
    }
    let panic_sig = PanicAfterOne(AtomicUsize::new(0));
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        executor.run_preemptible(4, &panic_sig, |_| {});
    }));
    assert!(panic_res.is_err());
    // Owned pool remains fully reusable and never retains the stale panic payload.
    let ok = AtomicUsize::new(0);
    executor.run(4, |_| {
        ok.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(ok.load(Ordering::Relaxed), 4);
    let fresh = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        executor.run(4, |_| panic!("fresh panic"));
    }));
    let fresh_msg = fresh
        .expect_err("fresh panic must unwind")
        .downcast_ref::<&str>()
        .copied()
        .unwrap_or("");
    assert_eq!(fresh_msg, "fresh panic");

    // External (lane-only) executor also isolates panicking CancelSignal without hanging.
    let ext = Arc::new(ComputeExecutor::try_new_external(1).expect("external executor"));
    let ext_help = Arc::clone(&ext);
    let stop_ext = Arc::new(AtomicBool::new(false));
    let stop_ext_c = Arc::clone(&stop_ext);
    let helper = std::thread::spawn(move || {
        while !stop_ext_c.load(Ordering::Acquire) {
            if !ext_help.try_help_one(0) {
                std::thread::yield_now();
            }
        }
    });
    let ext_sig = PanicAfterOne(AtomicUsize::new(0));
    let ext_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ext.run_preemptible(4, &ext_sig, |_| {});
    }));
    stop_ext.store(true, Ordering::Release);
    helper.join().unwrap();
    assert!(ext_res.is_err());
}
