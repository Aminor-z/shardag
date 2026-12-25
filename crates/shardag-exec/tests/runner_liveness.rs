//! DagRunner liveness regressions: worker death, lock poisoning, bounded waits,
//! missed notifications, and serial/parallel report parity.

use shardag_exec::*;
use shardag_graph::*;
use shardag_plan::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

struct Gate {
    open: Mutex<bool>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Self {
        Gate {
            open: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn wait(&self, limit: Duration) -> bool {
        let deadline = Instant::now() + limit;
        let mut open = self.open.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if *open {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (guard, _) = self
                .cv
                .wait_timeout(open, deadline - now)
                .unwrap_or_else(|p| p.into_inner());
            open = guard;
        }
    }

    fn open(&self) {
        *self.open.lock().unwrap_or_else(|p| p.into_inner()) = true;
        self.cv.notify_all();
    }
}

struct BoomDrop {
    armed: Arc<AtomicBool>,
}

impl Drop for BoomDrop {
    fn drop(&mut self) {
        if self.armed.swap(false, Ordering::SeqCst) {
            panic!("BoomDrop: panic while releasing output");
        }
    }
}

fn simple_dag() -> CompiledDag {
    let mut b = DagBuilder::new();
    b.add("A", |_| Ok(output(1u32)));
    CompiledDag::compile(&b.build().unwrap())
}

#[cfg(feature = "test-hooks")]
#[test]
fn all_workers_dead_returns_worker_died_instead_of_hanging() {
    let runner = Arc::new(DagRunner::new(1).unwrap());
    let gate = Arc::new(Gate::new());
    let started = Arc::new(AtomicBool::new(false));
    let mut b = DagBuilder::new();
    {
        let gate = Arc::clone(&gate);
        let started = Arc::clone(&started);
        b.add("blocking", move |_| {
            started.store(true, Ordering::SeqCst);
            assert!(gate.wait(Duration::from_secs(5)));
            Ok(output(1u32))
        });
    }
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let (tx, rx) = mpsc::channel();
    let first = {
        let runner = Arc::clone(&runner);
        let compiled = Arc::clone(&compiled);
        thread::spawn(move || {
            let report = runner.run_compiled_with(&compiled, RunOptions::default());
            let _ = tx.send(report.is_ok());
        })
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while !started.load(Ordering::SeqCst) {
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    runner.inject_worker_fault();
    gate.open();
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(true));
    first.join().unwrap();

    let started_at = Instant::now();
    let err = runner
        .run_compiled_with_timeout(&simple_dag(), RunOptions::default(), Duration::from_secs(2))
        .unwrap_err();
    assert!(matches!(err, RunError::WorkerDied { live: 0 }));
    assert!(started_at.elapsed() < Duration::from_secs(1));
    assert_eq!(runner.live_workers(), 0);
}

#[test]
fn drop_with_stuck_job_is_bounded_and_detaches() {
    let runner = DagRunner::new(1).unwrap();
    let gate = Arc::new(Gate::new());
    let started = Arc::new(AtomicBool::new(false));
    let mut b = DagBuilder::new();
    {
        let gate = Arc::clone(&gate);
        let started = Arc::clone(&started);
        b.add("stuck", move |_| {
            started.store(true, Ordering::SeqCst);
            let _ = gate.wait(Duration::from_secs(10));
            Ok(output(1u32))
        });
    }
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let err = runner
        .run_compiled_with_timeout(&compiled, RunOptions::default(), Duration::from_millis(80))
        .expect_err("blocked task should time out");
    assert!(matches!(err, RunError::TimedOut { .. }));
    assert!(started.load(Ordering::SeqCst));

    let (tx, rx) = mpsc::channel();
    let started_at = Instant::now();
    let dropper = thread::spawn(move || {
        drop(runner);
        let _ = tx.send(started_at.elapsed());
    });
    let elapsed = rx
        .recv_timeout(Duration::from_secs(7))
        .expect("DagRunner::drop hung");
    assert!(elapsed < Duration::from_secs(7));
    gate.open();
    dropper.join().unwrap();
}

#[test]
fn poisoned_locks_after_output_drop_panic_keep_runner_usable() {
    let runner = Arc::new(DagRunner::new(1).unwrap());
    let armed = Arc::new(AtomicBool::new(true));
    let mut b = DagBuilder::new();
    {
        let armed = Arc::clone(&armed);
        b.add("producer", move |_| {
            Ok(output(BoomDrop {
                armed: Arc::clone(&armed),
            }))
        });
    }
    let producer = TaskId::new(0);
    b.add_with_deps("consumer", &[producer], |_| Ok(output(2u32)));
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let first_err = runner
        .run_compiled_with_timeout(&compiled, RunOptions::default(), Duration::from_secs(5))
        .expect_err("BoomDrop panic must fail run");
    assert!(matches!(first_err, RunError::TaskFailed { .. }));

    let (tx, rx) = mpsc::channel();
    {
        let runner = Arc::clone(&runner);
        thread::spawn(move || {
            let result = runner.run_compiled_with_timeout(
                &simple_dag(),
                RunOptions::default(),
                Duration::from_secs(2),
            );
            let _ = tx.send(result.is_ok());
        });
    }
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(true));
    assert_eq!(runner.live_workers(), 1);
}

#[cfg(feature = "test-hooks")]
#[test]
fn drop_after_poisoned_state_lock_still_joins_workers() {
    let runner = DagRunner::new(2).unwrap();
    runner.poison_state_for_test();

    let (tx, rx) = mpsc::channel();
    let dropper = thread::spawn(move || {
        drop(runner);
        let _ = tx.send(());
    });
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(()));
    dropper.join().unwrap();
}

#[test]
fn blocked_task_times_out_with_explicit_error() {
    let runner = Arc::new(DagRunner::new(1).unwrap());
    let gate = Arc::new(Gate::new());
    let mut b = DagBuilder::new();
    {
        let gate = Arc::clone(&gate);
        b.add("stuck", move |_| {
            let _ = gate.wait(Duration::from_secs(3));
            Ok(output(1u32))
        });
    }
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let started_at = Instant::now();
    let err = runner
        .run_compiled_with_timeout(&compiled, RunOptions::default(), Duration::from_millis(80))
        .unwrap_err();
    let elapsed = started_at.elapsed();
    gate.open();
    assert!(matches!(err, RunError::TimedOut { .. }));
    assert!(elapsed < Duration::from_secs(1));
}

#[test]
fn unblocked_tasks_wake_idle_workers() {
    let long_started = Arc::new(Gate::new());
    let long_gate = Arc::new(Gate::new());
    let waiter_gate = Arc::new(Gate::new());
    let (probe_tx, probe_rx) = mpsc::channel();
    let mut b = DagBuilder::new();

    let holder = b.add_with_resources("holder", &[], &["oven", "mill"], {
        let long_started = Arc::clone(&long_started);
        move |_| {
            assert!(long_started.wait(Duration::from_secs(2)));
            Ok(output(1u32))
        }
    });
    let long = b.add("long", {
        let long_started = Arc::clone(&long_started);
        let long_gate = Arc::clone(&long_gate);
        move |_| {
            long_started.open();
            assert!(long_gate.wait(Duration::from_secs(5)));
            Ok(output(3u32))
        }
    });
    let waiter_a = b.add_with_resources("waiter_a", &[], &["oven"], {
        let probe_tx = probe_tx.clone();
        let waiter_gate = Arc::clone(&waiter_gate);
        move |_| {
            let _ = probe_tx.send("a");
            assert!(waiter_gate.wait(Duration::from_secs(5)));
            Ok(output(5u32))
        }
    });
    let waiter_b = b.add_with_resources("waiter_b", &[], &["mill"], move |_| {
        let _ = probe_tx.send("b");
        Ok(output(7u32))
    });
    b.set_priority(holder, 255);
    b.set_priority(long, 10);
    b.set_priority(waiter_a, 5);
    b.set_priority(waiter_b, 4);
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let runner = Arc::new(DagRunner::new(3).unwrap());

    let (tx, rx) = mpsc::channel();
    {
        let runner = Arc::clone(&runner);
        thread::spawn(move || {
            let result = runner.run_compiled_with_timeout(
                &compiled,
                RunOptions::default(),
                Duration::from_secs(6),
            );
            let _ = tx.send(result);
        });
    }
    let first = probe_rx.recv_timeout(Duration::from_secs(1));
    let second = probe_rx.recv_timeout(Duration::from_secs(1));
    waiter_gate.open();
    long_gate.open();
    assert!(first.is_ok() && second.is_ok());
    let report = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
    assert!(report.failures().is_empty());
    assert_eq!(report.completed_tasks().len(), 4);
}

#[test]
fn serial_and_parallel_reports_agree_on_timings_and_release() {
    let mut b = DagBuilder::new();
    let a = b.add("A", |_| Ok(output(7u32)));
    b.add_with_deps("B", &[a], |_| Err(TaskError::new("boom")));
    b.add("C", |_| Ok(output(9u32)));
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let runner = DagRunner::profiled(2).unwrap();

    let options = RunOptions {
        collect_timings: false,
        failure_policy: FailurePolicy::BranchSkip,
        ..RunOptions::default()
    };
    let serial = runner
        .run_compiled_serial_with(&compiled, options.clone())
        .unwrap();
    let parallel = runner.run_compiled_with(&compiled, options).unwrap();
    assert!(serial.timings.is_empty());
    assert!(parallel.timings.is_empty());
    assert_eq!(serial.released_outputs, parallel.released_outputs);
    assert_eq!(serial.output_count(), parallel.output_count());
    assert_eq!(serial.failures().len(), 1);
    assert_eq!(parallel.failures().len(), 1);

    let timed = RunOptions {
        collect_timings: true,
        failure_policy: FailurePolicy::BranchSkip,
        ..RunOptions::default()
    };
    let serial = runner
        .run_compiled_serial_with(&compiled, timed.clone())
        .unwrap();
    let parallel = runner.run_compiled_with(&compiled, timed).unwrap();
    let serial_ids: Vec<TaskId> = serial.timings.iter().map(|t| t.id).collect();
    let parallel_ids: Vec<TaskId> = parallel.timings.iter().map(|t| t.id).collect();
    assert_eq!(serial_ids, parallel_ids);
    assert!(!serial_ids.is_empty());
    assert_eq!(serial.released_outputs, parallel.released_outputs);
}

struct TestRunner {
    inner: Option<Arc<DagRunner>>,
}

impl TestRunner {
    fn new(workers: usize) -> Self {
        TestRunner {
            inner: Some(Arc::new(DagRunner::new(workers).unwrap())),
        }
    }

    fn get(&self) -> &DagRunner {
        self.inner.as_ref().expect("runner dropped").as_ref()
    }

    fn arc(&self) -> Arc<DagRunner> {
        Arc::clone(self.inner.as_ref().expect("runner dropped"))
    }

    fn drop_bounded(mut self, limit: Duration) {
        let runner = self.inner.take().expect("runner dropped");
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            drop(runner);
            let _ = tx.send(());
        });
        assert!(rx.recv_timeout(limit).is_ok());
    }
}

impl Drop for TestRunner {
    fn drop(&mut self) {
        if let Some(runner) = self.inner.take() {
            thread::spawn(move || drop(runner));
        }
    }
}

#[test]
fn output_drop_panic_with_concurrent_blocker_keeps_pool_alive() {
    let runner = TestRunner::new(2);
    let armed = Arc::new(AtomicBool::new(true));
    let blocker_started = Arc::new(Gate::new());
    let blocker_gate = Arc::new(Gate::new());

    let mut b = DagBuilder::new();
    let blocker = b.add("blocker", {
        let started = Arc::clone(&blocker_started);
        let gate = Arc::clone(&blocker_gate);
        move |_| {
            started.open();
            assert!(gate.wait(Duration::from_secs(10)));
            Ok(output(1u32))
        }
    });
    let producer = b.add("producer", {
        let started = Arc::clone(&blocker_started);
        let armed = Arc::clone(&armed);
        move |_| {
            assert!(started.wait(Duration::from_secs(10)));
            Ok(output(BoomDrop {
                armed: Arc::clone(&armed),
            }))
        }
    });
    b.add_with_deps("consumer", &[producer], |_| Ok(output(2u32)));
    b.set_priority(producer, 255);
    b.set_priority(blocker, 254);
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let first = runner
        .get()
        .run_compiled_with_timeout(&compiled, RunOptions::default(), Duration::from_secs(5))
        .expect_err("BoomDrop panic must abort job");
    assert!(matches!(first, RunError::TaskFailed { .. }));

    blocker_gate.open();
    runner
        .get()
        .drain_workers(Duration::from_secs(5))
        .expect("blocker should drain after gate opens");

    let next_gate = Arc::new(Gate::new());
    let (started_tx, started_rx) = mpsc::channel();
    let mut next = DagBuilder::new();
    for i in 0..2u32 {
        let tx = started_tx.clone();
        let gate = Arc::clone(&next_gate);
        next.add(&format!("p{i}"), move |_| {
            let _ = tx.send(i);
            assert!(gate.wait(Duration::from_secs(10)));
            Ok(output(i))
        });
    }
    let next = Arc::new(CompiledDag::compile(&next.build().unwrap()));

    let (result_tx, result_rx) = mpsc::channel();
    {
        let runner = runner.arc();
        let next = Arc::clone(&next);
        thread::spawn(move || {
            let result = runner.run_compiled_with_timeout(
                &next,
                RunOptions::default(),
                Duration::from_secs(5),
            );
            let _ = result_tx.send(result);
        });
    }

    let first_started = started_rx.recv_timeout(Duration::from_secs(5));
    let second_started = started_rx.recv_timeout(Duration::from_secs(5));
    next_gate.open();
    let result = result_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(first_started.is_ok() && second_started.is_ok());
    let report = result.unwrap();
    assert_eq!(report.completed_tasks().len(), 2);
    assert_eq!(runner.get().live_workers(), 2);

    runner.drop_bounded(Duration::from_secs(5));
}

#[test]
fn timed_out_old_job_can_finish_then_next_run_completes() {
    let runner = TestRunner::new(1);
    let gate = Arc::new(Gate::new());
    let started = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(Gate::new());

    let mut b = DagBuilder::new();
    b.add("stuck", {
        let gate = Arc::clone(&gate);
        let started = Arc::clone(&started);
        let finished = Arc::clone(&finished);
        move |_| {
            started.store(true, Ordering::SeqCst);
            assert!(gate.wait(Duration::from_secs(10)));
            finished.open();
            Ok(output(1u32))
        }
    });
    let stuck = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let err = runner
        .get()
        .run_compiled_with_timeout(&stuck, RunOptions::default(), Duration::from_millis(100))
        .unwrap_err();
    assert!(matches!(err, RunError::TimedOut { .. }));
    assert!(started.load(Ordering::SeqCst));
    assert_eq!(runner.get().live_workers(), 1);

    gate.open();
    assert!(finished.wait(Duration::from_secs(5)));

    let deadline = Instant::now() + Duration::from_secs(5);
    let report = loop {
        match runner.get().run_compiled_with_timeout(
            &simple_dag(),
            RunOptions::default(),
            Duration::from_secs(5),
        ) {
            Ok(report) => break report,
            Err(RunError::Busy { .. }) if Instant::now() < deadline => thread::yield_now(),
            Err(error) => panic!("next run should succeed: {error:?}"),
        }
    };
    assert_eq!(report.completed_tasks().len(), 1);

    let report = runner
        .get()
        .run_compiled_with_timeout(&simple_dag(), RunOptions::default(), Duration::from_secs(5))
        .expect("runner remains reusable");
    assert_eq!(report.completed_tasks().len(), 1);

    runner.drop_bounded(Duration::from_secs(5));
}

#[test]
fn many_resource_waiters_all_complete() {
    let done = Arc::new(AtomicUsize::new(0));
    let mut b = DagBuilder::new();
    b.add_with_resources("holder", &[], &["oven"], |_| Ok(output(0u32)));
    for i in 0..32u32 {
        let done = Arc::clone(&done);
        b.add_with_resources(&format!("waiter_{i}"), &[], &["oven"], move |_| {
            done.fetch_add(1, Ordering::SeqCst);
            Ok(output(i))
        });
    }
    let dag = b.build().unwrap();
    let report = DagRunner::new(4).unwrap().run(&dag).unwrap();
    assert_eq!(done.load(Ordering::SeqCst), 32);
    assert_eq!(report.completed_tasks().len(), 33);
}

#[test]
fn drop_waits_for_worker_exited_when_stuck_helping_compute_shard() {
    use shardag_exec::ComputeExecutor;

    let compute = Arc::new(ComputeExecutor::try_new_external(1).expect("external compute"));
    let shard_entered = Arc::new(Gate::new());
    let release_shard = Arc::new(Gate::new());
    let helper_entered = Arc::new(Gate::new());
    let runner = Arc::new(DagRunner::new(1).expect("runner"));
    runner.attach_compute_executor(Arc::clone(&compute));

    // Spawn an external caller that publishes 2 shards on the compute lane:
    // the caller blocks on shard 0 while the runner's idle worker helps shard 1
    // (total_leases == 0 because the worker is NOT running a DAG job!).
    let compute_bg = Arc::clone(&compute);
    let shard_entered_bg = Arc::clone(&shard_entered);
    let helper_entered_bg = Arc::clone(&helper_entered);
    let release_bg = Arc::clone(&release_shard);
    let caller_thread = thread::spawn(move || {
        let my_id = thread::current().id();
        compute_bg.run(2, move |_| {
            if thread::current().id() == my_id {
                shard_entered_bg.open();
            } else {
                helper_entered_bg.open();
            }
            let _ = release_bg.wait(Duration::from_secs(15));
        });
    });

    assert!(shard_entered.wait(Duration::from_secs(5)));
    assert!(helper_entered.wait(Duration::from_secs(5)));

    let drop_start = Instant::now();
    drop(runner);
    let elapsed = drop_start.elapsed();
    // `DEFAULT_SHUTDOWN_TIMEOUT` is 5s; dropping must wait until the timeout rather than
    // returning immediately while `total_leases == 0` with the helper thread still active.
    assert!(
        elapsed >= Duration::from_secs(4),
        "DagRunner::drop returned too early while worker was helping compute shard: {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "DagRunner::drop did not detach after DEFAULT_SHUTDOWN_TIMEOUT: {elapsed:?}"
    );

    release_shard.open();
    caller_thread.join().unwrap();
}
