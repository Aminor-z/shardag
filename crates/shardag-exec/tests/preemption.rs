//! Cooperative preemption: a task may yield at a checkpoint and resume from
//! its continuation without losing inputs or duplicating outputs.

use shardag_exec::{ComputeExecutor, DagRunner};
use shardag_graph::{DagRegistry, TaskResult, output};
use shardag_plan::CompileRegistryExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[test]
fn yielded_task_resumes_from_continuation_and_runs_to_done() {
    let mut reg = DagRegistry::new("");
    let invocations = Arc::new(AtomicUsize::new(0));
    let invocations_for_task = Arc::clone(&invocations);
    let task = reg
        .register_continuation_with_skip(
            "yield_then_done",
            &[],
            move |_ctx, continuation| {
                invocations_for_task.fetch_add(1, Ordering::SeqCst);
                let mut step = continuation
                    .and_then(|state| state.downcast::<usize>().ok())
                    .map(|state| *state)
                    .unwrap_or(0);
                step += 1;
                if step < 3 {
                    TaskResult::yielded(step)
                } else {
                    TaskResult::done(output(step as u32))
                }
            },
            |_| false,
            || output(0u32),
        )
        .unwrap();

    let compiled = reg.compile().unwrap();
    let report = DagRunner::new(4).unwrap().run_compiled(&compiled).unwrap();

    assert_eq!(invocations.load(Ordering::SeqCst), 3);
    assert_eq!(*report.get::<u32>(task).unwrap(), 3);
}

#[test]
fn task_observes_preemption_request_from_another_compute_dispatch() {
    let executor = Arc::new(ComputeExecutor::try_new_external(2).unwrap());
    let runner = DagRunner::new(4).unwrap();
    runner.attach_compute_executor(Arc::clone(&executor));

    let started = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let yielded = Arc::new(AtomicUsize::new(0));
    let mut reg = DagRegistry::new("");

    let started_for_waiter = Arc::clone(&started);
    let release_for_holder = Arc::clone(&release);
    let executor_for_holder = Arc::clone(&executor);
    let _holder = reg
        .register("holder", move |_| {
            while !started_for_waiter.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            executor_for_holder.run(1, |_| {
                while !release_for_holder.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            });
            Ok(output(1u32))
        })
        .unwrap();

    let started_for_task = Arc::clone(&started);
    let release_for_task = Arc::clone(&release);
    let yielded_for_task = Arc::clone(&yielded);
    let _yielder = reg
        .register_continuation_with_skip(
            "yielder",
            &[],
            move |ctx, continuation| {
                if continuation.is_some() {
                    return TaskResult::done(output(2u32));
                }
                started_for_task.store(true, Ordering::Release);
                let deadline = Instant::now() + Duration::from_millis(500);
                while Instant::now() < deadline {
                    if ctx.preempt_requested() {
                        yielded_for_task.fetch_add(1, Ordering::SeqCst);
                        release_for_task.store(true, Ordering::Release);
                        return TaskResult::yielded(());
                    }
                    std::thread::yield_now();
                }
                TaskResult::failed("did not observe compute preemption request")
            },
            |_| false,
            || output(0u32),
        )
        .unwrap();

    let compiled = reg.compile().unwrap();
    runner.run_compiled(&compiled).unwrap();
    assert_eq!(yielded.load(Ordering::SeqCst), 1);
}

#[test]
fn compute_run_preemptible_stops_before_remaining_shards() {
    let executor = ComputeExecutor::try_new(2).unwrap();
    let cancel = AtomicBool::new(false);
    let ran = AtomicUsize::new(0);
    let completed = executor.run_preemptible(64, &cancel, |_| {
        ran.fetch_add(1, Ordering::SeqCst);
        cancel.store(true, Ordering::Release);
    });
    assert!(!completed, "dispatch should report preemption");
    assert!(
        ran.load(Ordering::SeqCst) < 64,
        "preempted dispatch should stop launching remaining shards"
    );
}

#[test]
fn runner_timeout_signals_timed_out_preempt_reason() {
    use shardag_exec::RunError;
    use shardag_graph::PreemptReason;
    use std::sync::Mutex;

    let observed: Arc<Mutex<Option<PreemptReason>>> = Arc::new(Mutex::new(None));
    let observed_w = Arc::clone(&observed);
    let mut reg = DagRegistry::new("");
    reg.register("wait_timeout", move |ctx| {
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if let Err(reason) = ctx.check_preempt() {
                *observed_w.lock().unwrap() = Some(reason);
                return Ok(output(1u32));
            }
            std::thread::yield_now();
        }
        Ok(output(0u32))
    })
    .unwrap();
    let compiled = reg.compile().unwrap();
    let runner = DagRunner::new(1).unwrap();
    let err = runner
        .run_compiled_with_timeout(
            &compiled,
            shardag_exec::RunOptions::default(),
            Duration::from_millis(25),
        )
        .unwrap_err();
    assert!(matches!(err, RunError::TimedOut { .. }));
    let wait_end = Instant::now() + Duration::from_secs(2);
    while observed.lock().unwrap().is_none() && Instant::now() < wait_end {
        std::thread::yield_now();
    }
    assert_eq!(*observed.lock().unwrap(), Some(PreemptReason::TimedOut));
}

#[test]
fn run_on_staged_preemptible_covers_stages_chunking_and_invalid_lane() {
    let executor = ComputeExecutor::try_new(2).unwrap();

    // 1. Multi-stage completion with no cancellation.
    let no_cancel = AtomicBool::new(false);
    let stage_hits = AtomicUsize::new(0);
    let completed = executor.run_on_staged_preemptible(0, 8, 3, &no_cancel, |_shard, _stage| {
        stage_hits.fetch_add(1, Ordering::SeqCst);
    });
    assert!(completed);
    assert_eq!(stage_hits.load(Ordering::SeqCst), 24);

    // 2. Chunked dispatch (`parts > 16_384`) stops early on cancel and returns false.
    let cancel = AtomicBool::new(false);
    let ran = AtomicUsize::new(0);
    let completed = executor.run_on_staged_preemptible(0, 20_000, 2, &cancel, |_shard, _stage| {
        ran.fetch_add(1, Ordering::SeqCst);
        cancel.store(true, Ordering::Release);
    });
    assert!(!completed);
    assert!(ran.load(Ordering::SeqCst) < 40_000);

    // 3. Non-monotonic cancel pulse (`false -> true -> false`) in chunked path
    //    must remain latched so it never enters later stages or reports `true`.
    let pulse = AtomicBool::new(false);
    let stage1_hits = AtomicUsize::new(0);
    let pulsed = AtomicBool::new(false);
    let peer_seen = AtomicBool::new(false);
    let completed_pulse =
        executor.run_on_staged_preemptible(0, 40_000, 2, &pulse, |_shard, stage| {
            if stage == 1 {
                stage1_hits.fetch_add(1, Ordering::SeqCst);
            } else if !pulsed.swap(true, Ordering::AcqRel) {
                pulse.store(true, Ordering::Release);
                let deadline = Instant::now() + Duration::from_millis(200);
                while !peer_seen.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                // Let the peer return from its shard and observe `pulse == true`
                // on its next chunk index check before clearing `pulse` back to `false`.
                std::thread::sleep(Duration::from_millis(25));
                pulse.store(false, Ordering::Release);
            } else if pulse.load(Ordering::Acquire) {
                peer_seen.store(true, Ordering::Release);
            }
        });
    assert!(!completed_pulse);
    assert_eq!(stage1_hits.load(Ordering::SeqCst), 0);
}

#[test]
#[should_panic(expected = "lane_index")]
fn run_on_staged_preemptible_rejects_invalid_lane_index() {
    let executor = ComputeExecutor::try_new(2).unwrap();
    let cancel = AtomicBool::new(false);
    let _ = executor.run_on_staged_preemptible(8, 0, 1, &cancel, |_, _| {});
}

#[test]
fn runner_signals_live_higher_priority_with_single_worker_and_clears_after_done() {
    use shardag_exec::{AdmissionConfig, DagRunnerMode, RunOptions};
    use shardag_graph::{DagBuilder, PreemptReason};
    use shardag_plan::CompiledDag;
    use std::sync::Mutex;

    let runner =
        Arc::new(DagRunner::with_config(1, DagRunnerMode::Fast, AdmissionConfig::new(2)).unwrap());
    let started = Arc::new(AtomicBool::new(false));
    let observed = Arc::new(Mutex::new(None));

    let mut low_b = DagBuilder::new();
    let s = Arc::clone(&started);
    let obs = Arc::clone(&observed);
    low_b.add("low_solo", move |ctx| {
        s.store(true, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if let Some(reason) = ctx.preempt_reason() {
                *obs.lock().unwrap() = Some(reason);
                // Yielding cooperatively lets the higher-priority job finish on the sole worker.
                return Ok(output(1u32));
            }
            std::thread::yield_now();
        }
        Ok(output(0u32))
    });
    let low = Arc::new(CompiledDag::compile(&low_b.build().unwrap()));

    let mut high_b = DagBuilder::new();
    high_b.add("high", |_| Ok(output(9u32)));
    let high = Arc::new(CompiledDag::compile(&high_b.build().unwrap()));

    let r1 = Arc::clone(&runner);
    let l = Arc::clone(&low);
    let t_low = std::thread::spawn(move || {
        r1.run_compiled_with(&l, RunOptions::default().with_admission_priority(1))
    });
    let wait_end = Instant::now() + Duration::from_secs(2);
    while !started.load(Ordering::Acquire) && Instant::now() < wait_end {
        std::thread::yield_now();
    }
    assert!(started.load(Ordering::Acquire));

    let r2 = Arc::clone(&runner);
    let h = Arc::clone(&high);
    let t_high = std::thread::spawn(move || {
        r2.run_compiled_with(&h, RunOptions::default().with_admission_priority(5))
    });

    t_low.join().unwrap().unwrap();
    t_high.join().unwrap().unwrap();
    assert_eq!(
        *observed.lock().unwrap(),
        Some(PreemptReason::HigherPriority),
        "single-task low-priority job must observe HigherPriority live while high job is queued"
    );

    // Subsequent low-priority run after high job completes must NOT see stale HigherPriority.
    let mut check_b = DagBuilder::new();
    check_b.add("verify_clean", |ctx| {
        assert_eq!(ctx.preempt_reason(), None);
        Ok(output(3u32))
    });
    let check = CompiledDag::compile(&check_b.build().unwrap());
    runner
        .run_compiled_with(&check, RunOptions::default().with_admission_priority(1))
        .unwrap();

    // Solo job with a higher-priority sibling task ACTUALLY sitting in `ready_jobs`
    // must NOT falsely report `PreemptReason::HigherPriority` against itself.
    let solo_runner = DagRunner::new(2).unwrap();
    let mut solo_b = DagBuilder::new();
    let low_saw_preempt = Arc::new(AtomicBool::new(false));
    let low_started = Arc::new(AtomicBool::new(false));
    let high_ready = Arc::new(AtomicBool::new(false));
    let high_b_ran = Arc::new(AtomicBool::new(false));
    let low_checked = Arc::new(AtomicBool::new(false));
    let low_id = solo_b.add("low", {
        let saw = Arc::clone(&low_saw_preempt);
        let st = Arc::clone(&low_started);
        let hr = Arc::clone(&high_ready);
        let hbr = Arc::clone(&high_b_ran);
        let lc = Arc::clone(&low_checked);
        move |ctx| {
            st.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(2);
            while !hr.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::yield_now();
            }
            if ctx.preempt_reason().is_some() {
                saw.store(true, Ordering::Release);
            }
            assert!(
                !hbr.load(Ordering::Acquire),
                "high_b must still be queued in ready_jobs while low checks preempt_reason"
            );
            lc.store(true, Ordering::Release);
            Ok(output(1u32))
        }
    });
    let unlock = solo_b.add("unlock", {
        let st = Arc::clone(&low_started);
        move |_| {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !st.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::yield_now();
            }
            Ok(output(0u32))
        }
    });
    let high_a = solo_b.add_with_deps("high_a", &[unlock], {
        let hr = Arc::clone(&high_ready);
        let lc = Arc::clone(&low_checked);
        move |_| {
            hr.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(2);
            while !lc.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::yield_now();
            }
            Ok(output(2u32))
        }
    });
    // `high_a` (prio 201) runs before `high_b` (prio 200), so `high_b` sits
    // strictly in `ready_jobs` (publishing `(tier, 200, solo_job_id)`) while
    // worker 0 is inside `low` (prio 1) and worker 1 holds `high_a`.
    let high_b = solo_b.add_with_deps("high_b", &[unlock], {
        let hbr = Arc::clone(&high_b_ran);
        move |_| {
            hbr.store(true, Ordering::Release);
            Ok(output(3u32))
        }
    });
    solo_b.set_priority(low_id, 1);
    solo_b.set_priority(unlock, 1);
    solo_b.set_priority(high_a, 201);
    solo_b.set_priority(high_b, 200);
    let solo = CompiledDag::compile(&solo_b.build().unwrap());
    solo_runner.run_compiled(&solo).unwrap();
    assert!(
        high_ready.load(Ordering::Acquire),
        "high_a must have started while low was running"
    );
    assert!(
        !low_saw_preempt.load(Ordering::Acquire),
        "solo job must not self-preempt on its own higher-priority sibling task"
    );
}
