//! Pure-`std` stress and interleaving tests for concurrency-critical primitives:
//! `ComputeExecutor`, `ForkJoin`, `ThreadedExternalBackend`, and `DagRunner`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use shardag_exec::{
    AdmissionConfig, ComputeExecutor, DagRunner, DagRunnerMode, ExternalBackend, FailurePolicy,
    ForkJoin, RunOptions, ThreadedExternalBackend,
};
use shardag_graph::{DagBuilder, DeviceClass, TaskError, TaskResult, output};
use shardag_plan::CompiledDag;

#[test]
fn compute_executor_multi_stage_panic_never_executes_next_stage_and_handles_reentrancy() {
    let exec = Arc::new(ComputeExecutor::try_new(4).expect("executor"));
    exec.set_trace_enabled(true);

    // 1. Rapid multi-stage dispatches + stage-0 panic never enters stage 1.
    for round in 0..80 {
        let stage1_ran = Arc::new(AtomicBool::new(false));
        let ran_cb = Arc::clone(&stage1_ran);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            exec.run_staged(16, 2, |shard, stage| {
                if stage == 1 {
                    ran_cb.store(true, Ordering::SeqCst);
                } else if shard == (round % 16) {
                    panic!("stage0 boom");
                }
            });
        }));
        assert!(res.is_err());
        assert!(
            !stage1_ran.load(Ordering::SeqCst),
            "round {round}: stage 1 ran after stage 0 panic"
        );
    }

    // 2. Concurrent lane 0 + lane 1 + inverted cross-lane nesting (1 -> 0) + wake hook churn.
    let exec_hook = Arc::clone(&exec);
    let hook_thread = thread::spawn(move || {
        for _ in 0..100 {
            let id = exec_hook.register_wake_hook(Arc::new(|| {}));
            thread::yield_now();
            exec_hook.unregister_wake_hook(id);
        }
    });

    let exec_a = Arc::clone(&exec);
    let t_a = thread::spawn(move || {
        for _ in 0..40 {
            let sum = AtomicUsize::new(0);
            exec_a.run(1, |s| {
                sum.fetch_add(s + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 1);
            exec_a.run(8, |s| {
                exec_a.run_secondary(3, |inner| {
                    sum.fetch_add(s + inner + 1, Ordering::Relaxed);
                });
            });
            assert!(sum.load(Ordering::Relaxed) > 1);
        }
    });

    let exec_b = Arc::clone(&exec);
    let t_b = thread::spawn(move || {
        for _ in 0..40 {
            let hits = AtomicUsize::new(0);
            exec_b.run_secondary(4, |_| {
                // Inverted cross-lane nesting `1 -> 0` must run inline without deadlock.
                exec_b.run(4, |_| {
                    hits.fetch_add(1, Ordering::Relaxed);
                });
            });
            assert_eq!(hits.load(Ordering::Relaxed), 16);
        }
    });

    hook_thread.join().unwrap();
    t_a.join().unwrap();
    t_b.join().unwrap();
}

#[test]
fn fork_join_multi_stage_panic_aborts_cleanly_and_matches_from_executor() {
    let owned = ForkJoin::new(4, 64);
    for round in 0..60 {
        let stage1_ran = AtomicBool::new(false);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            owned.run_staged(4, 2, |w, stage| {
                if stage == 1 {
                    stage1_ran.store(true, Ordering::SeqCst);
                } else if w == (round % 4) {
                    panic!("fj panic");
                }
            });
        }));
        assert!(res.is_err());
        assert!(!stage1_ran.load(Ordering::SeqCst));
    }

    // Adapter parity with ComputeExecutor.
    let exec = Arc::new(ComputeExecutor::try_new(4).expect("exec"));
    let adapted = ForkJoin::from_executor(exec);
    let sum = AtomicUsize::new(0);
    adapted
        .try_run_staged(16, 3, |shard, stage| {
            sum.fetch_add(shard + stage * 100, Ordering::Relaxed);
        })
        .expect("adapted ok");
    let expected: usize = (0..3)
        .flat_map(|stage| (0..16).map(move |shard| shard + stage * 100))
        .sum();
    assert_eq!(sum.load(Ordering::Relaxed), expected);
}

#[test]
fn threaded_external_backend_concurrent_calls_cancels_and_timeouts_never_hang() {
    let backend = Arc::new(ThreadedExternalBackend::for_closures(2, 8).expect("backend"));
    let completed = Arc::new(AtomicUsize::new(0));
    let mut workers = Vec::new();
    for tid in 0..4 {
        let b = Arc::clone(&backend);
        let done = Arc::clone(&completed);
        workers.push(thread::spawn(move || {
            for i in 0..60 {
                let idx = tid * 100 + i;
                match i % 4 {
                    0 => {
                        let v = b
                            .call_fn(DeviceClass::Gpu, move || Ok(idx + 1))
                            .expect("call_fn");
                        assert_eq!(v, idx + 1);
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                    1 => {
                        let h = b.submit_fn(DeviceClass::DiskIo, move || {
                            thread::sleep(Duration::from_millis(2));
                            Ok(idx)
                        });
                        if let Ok(handle) = h {
                            handle.cancel();
                            let _ = handle.wait_timeout(Duration::from_secs(1));
                        }
                    }
                    2 => {
                        let res = b.call_fn_timeout(
                            DeviceClass::NetIo,
                            Duration::from_millis(1),
                            move || {
                                thread::sleep(Duration::from_millis(20));
                                Ok(idx)
                            },
                        );
                        if let Err(err) = res {
                            assert!(matches!(
                                err.code(),
                                Some(
                                    "external_timeout"
                                        | "external_queue_full"
                                        | "external_cancelled"
                                )
                            ));
                        }
                    }
                    _ => {
                        let res = b.call_fn(DeviceClass::Gpu, || -> Result<usize, TaskError> {
                            Err(TaskError::new("boom").with_code("custom"))
                        });
                        assert!(res.is_err());
                    }
                }
            }
        }));
    }
    for w in workers {
        w.join().unwrap();
    }
    assert_eq!(completed.load(Ordering::Relaxed), 60);
    ExternalBackend::shutdown(&*backend);
}

#[test]
fn concurrent_runner_stress_drain_quotas_profiled_traces_and_branch_skip() {
    let config = AdmissionConfig::new(4)
        .with_max_pending_jobs(32)
        .with_resource("ram", 8)
        .with_resource("vram", 4);
    let runner = Arc::new(DagRunner::with_config(4, DagRunnerMode::Profiled, config).unwrap());
    let exec = Arc::new(ComputeExecutor::try_new_external(4).unwrap());
    exec.set_trace_enabled(true);
    runner.attach_compute_executor(Arc::clone(&exec));

    let mut b = DagBuilder::new();
    let a = b.add("a", |_| Ok(output(10u32)));
    let exec_task = Arc::clone(&exec);
    let p = b.add_prunable("prune_branch", &[a], move |_| {
        let acc = AtomicUsize::new(0);
        exec_task.run(8, |s| {
            acc.fetch_add(s + 1, Ordering::Relaxed);
        });
        assert_eq!(acc.load(Ordering::Relaxed), 36);
        TaskResult::prune("stress")
    });
    let _dead = b.add_with_deps("dead", &[p], |_| Ok(output(99u32)));
    let live = b.add_with_deps("live", &[a], move |ctx| Ok(output(*ctx.get::<u32>(a)? + 5)));
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let seen_jobs = Arc::new(Mutex::new(Vec::new()));
    let mut threads = Vec::new();
    for tid in 0..6 {
        let r = Arc::clone(&runner);
        let c = Arc::clone(&compiled);
        let sj = Arc::clone(&seen_jobs);
        let e = Arc::clone(&exec);
        threads.push(thread::spawn(move || {
            for i in 0..15 {
                let mut opts = RunOptions::profiled()
                    .with_failure_policy(FailurePolicy::BranchSkip)
                    .with_admission_priority((tid % 2) as u8);
                if i % 2 == 0 {
                    opts = opts.with_resource("ram", 2).with_resource("vram", 1);
                } else {
                    opts = opts.with_resource("ram", 3);
                }
                let report = r
                    .run_compiled_with_timeout(&c, opts, Duration::from_secs(10))
                    .expect("stress run ok");
                assert_eq!(*report.get::<u32>(live).unwrap(), 15);
                let job_id = report.job_id();
                let spans = e.take_trace_for_job(job_id);
                assert!(spans.iter().all(|s| s.job_id == Some(job_id)));
                sj.lock().unwrap().push(job_id);
            }
        }));
    }

    // Concurrent drain calls interleaved with active jobs.
    let r_drain = Arc::clone(&runner);
    let drainer = thread::spawn(move || {
        let start = Instant::now();
        for _ in 0..8 {
            r_drain
                .drain_workers(Duration::from_secs(5))
                .expect("drain ok");
            thread::yield_now();
        }
        assert!(start.elapsed() < Duration::from_secs(10));
    });

    for t in threads {
        t.join().unwrap();
    }
    drainer.join().unwrap();

    let mut ids = seen_jobs.lock().unwrap().clone();
    ids.sort_unstable();
    let total = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), total, "every job must receive a unique job_id");
    assert_eq!(runner.active_jobs(), 0);
    assert_eq!(runner.pending_jobs(), 0);
    assert!(
        exec.take_trace().is_empty(),
        "all job traces must be drained"
    );
}
