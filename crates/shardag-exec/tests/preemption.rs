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
