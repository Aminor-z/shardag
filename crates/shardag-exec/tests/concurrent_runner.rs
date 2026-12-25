//! Regression and contract tests for multi-job concurrent `DagRunner`,
//! bounded admission queues, generic custom resource quotas, cross-job
//! external deadlines, early output release, and weak priority hints.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use shardag_exec::*;
use shardag_graph::*;
use shardag_plan::*;

struct Gate {
    open: Mutex<bool>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Self {
        Self {
            open: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn open(&self) {
        let mut open = self.open.lock().unwrap();
        *open = true;
        self.cv.notify_all();
    }

    fn wait(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut open = self.open.lock().unwrap();
        while !*open {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (guard, _) = self.cv.wait_timeout(open, deadline - now).unwrap();
            open = guard;
        }
        true
    }
}

struct DropProbe(Arc<AtomicBool>);

impl Drop for DropProbe {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn wait_until<F>(limit: Duration, mut pred: F) -> bool
where
    F: FnMut() -> bool,
{
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        if pred() {
            return true;
        }
        thread::sleep(Duration::from_millis(2));
    }
    pred()
}

#[test]
fn default_max_concurrent_jobs_matches_available_parallelism() {
    let expected = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let runner = DagRunner::new(2).unwrap();
    assert_eq!(runner.max_concurrent_jobs(), expected);
    assert_eq!(runner.max_pending_jobs(), expected.saturating_mul(4));
}

#[test]
fn concurrent_jobs_execute_in_parallel_on_single_runner() {
    let runner =
        Arc::new(DagRunner::with_config(2, DagRunnerMode::Fast, AdmissionConfig::new(2)).unwrap());
    let barrier = Arc::new(Barrier::new(2));

    let make_dag = |label: &'static str| {
        let barrier = Arc::clone(&barrier);
        let mut b = DagBuilder::new();
        b.add(label, move |_| {
            barrier.wait();
            Ok(output(label))
        });
        Arc::new(CompiledDag::compile(&b.build().unwrap()))
    };

    let dag_a = make_dag("a");
    let dag_b = make_dag("b");

    let r1 = Arc::clone(&runner);
    let t1 = thread::spawn(move || r1.run_compiled(&dag_a));
    let r2 = Arc::clone(&runner);
    let t2 = thread::spawn(move || r2.run_compiled(&dag_b));

    let rep1 = t1.join().unwrap().expect("job A completes concurrently");
    let rep2 = t2.join().unwrap().expect("job B completes concurrently");
    assert_eq!(rep1.completed_tasks().len(), 1);
    assert_eq!(rep2.completed_tasks().len(), 1);
    assert_eq!(runner.active_jobs(), 0);
}

#[test]
fn higher_admission_priority_preempts_between_tasks() {
    let runner =
        Arc::new(DagRunner::with_config(1, DagRunnerMode::Fast, AdmissionConfig::new(2)).unwrap());
    let first_started = Arc::new(Gate::new());
    let release_first = Arc::new(Gate::new());
    let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));

    let mut low_b = DagBuilder::new();
    let l1 = low_b.add("l1", {
        let started = Arc::clone(&first_started);
        let gate = Arc::clone(&release_first);
        let log = Arc::clone(&log);
        move |_| {
            log.lock().unwrap().push("low1");
            started.open();
            assert!(gate.wait(Duration::from_secs(5)));
            Ok(output(1u32))
        }
    });
    low_b.add_with_deps("l2", &[l1], {
        let log = Arc::clone(&log);
        move |_| {
            log.lock().unwrap().push("low2");
            Ok(output(2u32))
        }
    });
    let low = Arc::new(CompiledDag::compile(&low_b.build().unwrap()));

    let mut high_b = DagBuilder::new();
    high_b.add("h1", {
        let log = Arc::clone(&log);
        move |_| {
            log.lock().unwrap().push("high1");
            Ok(output(10u32))
        }
    });
    let high = Arc::new(CompiledDag::compile(&high_b.build().unwrap()));

    let r_low = Arc::clone(&runner);
    let t_low = thread::spawn(move || {
        r_low.run_compiled_with(&low, RunOptions::default().with_admission_priority(1))
    });
    assert!(first_started.wait(Duration::from_secs(5)));

    let r_high = Arc::clone(&runner);
    let t_high = thread::spawn(move || {
        r_high.run_compiled_with(&high, RunOptions::default().with_admission_priority(5))
    });
    assert!(wait_until(Duration::from_secs(5), || {
        runner.active_jobs() == 2
    }));
    release_first.open();

    t_high.join().unwrap().expect("high-priority job");
    t_low.join().unwrap().expect("low-priority job");
    assert_eq!(*log.lock().unwrap(), vec!["low1", "high1", "low2"]);
}

#[test]
fn bounded_admission_queue_enforces_busy_and_timeout_without_stalling_followers() {
    let config = AdmissionConfig::new(1).with_max_pending_jobs(2);
    let runner = Arc::new(DagRunner::with_config(1, DagRunnerMode::Fast, config).unwrap());
    let started = Arc::new(Gate::new());
    let gate = Arc::new(Gate::new());

    let mut block_b = DagBuilder::new();
    block_b.add("hold", {
        let started = Arc::clone(&started);
        let gate = Arc::clone(&gate);
        move |_| {
            started.open();
            assert!(gate.wait(Duration::from_secs(5)));
            Ok(output(1u32))
        }
    });
    let hold = Arc::new(CompiledDag::compile(&block_b.build().unwrap()));

    let mut fast_b = DagBuilder::new();
    fast_b.add("fast", |_| Ok(output(2u32)));
    let fast = Arc::new(CompiledDag::compile(&fast_b.build().unwrap()));

    let r0 = Arc::clone(&runner);
    let h0 = Arc::clone(&hold);
    let t0 = thread::spawn(move || r0.run_compiled(&h0));
    assert!(started.wait(Duration::from_secs(5)));

    // Waiter 1 times out in the bounded admission queue (long enough for waiter 2
    // to reliably enqueue before waiter 1 expires under CI load).
    let r1 = Arc::clone(&runner);
    let f1 = Arc::clone(&fast);
    let t1 = thread::spawn(move || {
        r1.run_compiled_with_timeout(&f1, RunOptions::default(), Duration::from_millis(250))
    });
    assert!(wait_until(Duration::from_secs(2), || {
        runner.pending_jobs() == 1
    }));

    // Waiter 2 fills the bounded queue and waits behind waiter 1.
    let r2 = Arc::clone(&runner);
    let f2 = Arc::clone(&fast);
    let t2 = thread::spawn(move || {
        r2.run_compiled_with_timeout(&f2, RunOptions::default(), Duration::from_secs(5))
    });
    assert!(wait_until(Duration::from_secs(2), || {
        runner.pending_jobs() == 2
    }));

    // Third waiter exceeds `max_pending_jobs == 2` and fails fast with Busy.
    let busy =
        runner.run_compiled_with_timeout(&fast, RunOptions::default(), Duration::from_secs(1));
    assert!(matches!(busy, Err(RunError::Busy { .. })));
    assert_eq!(runner.pending_jobs(), 2);

    assert!(matches!(t1.join().unwrap(), Err(RunError::TimedOut { .. })));
    gate.open();
    t0.join().unwrap().expect("holder completes");
    t2.join()
        .unwrap()
        .expect("follower completes after timed-out waiter");
    assert_eq!(runner.active_jobs(), 0);
    assert_eq!(runner.pending_jobs(), 0);
}

#[test]
fn custom_resource_quotas_enforce_capacity_and_reject_unknown_or_oversized() {
    let config = AdmissionConfig::new(4)
        .with_max_pending_jobs(4)
        .with_resource("ram_mb", 16)
        .with_resource("vram_mb", 12)
        .with_resource("disk_gb", 50)
        .with_resource("license_slots", 1);
    let runner = Arc::new(DagRunner::with_config(2, DagRunnerMode::Fast, config).unwrap());

    let mut b = DagBuilder::new();
    b.add("noop", |_| Ok(output(1u32)));
    let simple = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let err_unknown = runner
        .run_compiled_with(
            &simple,
            RunOptions::default().with_resource("typo_quota", 0),
        )
        .unwrap_err();
    assert!(matches!(
        err_unknown,
        RunError::ResourceQuotaExceeded {
            ref resource,
            requested: 0,
            capacity: 0,
        } if resource == "typo_quota"
    ));

    let err_over = runner
        .run_compiled_with(&simple, RunOptions::default().with_resource("vram_mb", 13))
        .unwrap_err();
    assert!(matches!(
        err_over,
        RunError::ResourceQuotaExceeded {
            ref resource,
            requested: 13,
            capacity: 12,
        } if resource == "vram_mb"
    ));

    let started = Arc::new(Gate::new());
    let gate = Arc::new(Gate::new());
    let mut hold_b = DagBuilder::new();
    hold_b.add("hold", {
        let started = Arc::clone(&started);
        let gate = Arc::clone(&gate);
        move |_| {
            started.open();
            assert!(gate.wait(Duration::from_secs(5)));
            Ok(output(1u32))
        }
    });
    let hold = Arc::new(CompiledDag::compile(&hold_b.build().unwrap()));

    let r1 = Arc::clone(&runner);
    let h1 = Arc::clone(&hold);
    let t1 = thread::spawn(move || {
        r1.run_compiled_with(
            &h1,
            RunOptions::default()
                .with_resource("ram_mb", 10)
                .with_resource("vram_mb", 8)
                .with_resource("disk_gb", 20)
                .with_resource("license_slots", 1),
        )
    });
    assert!(started.wait(Duration::from_secs(5)));
    let usage = runner.resource_usage();
    assert_eq!(usage.get("ram_mb"), Some(&10));
    assert_eq!(usage.get("vram_mb"), Some(&8));
    assert_eq!(usage.get("disk_gb"), Some(&20));
    assert_eq!(usage.get("license_slots"), Some(&1));

    // A second job needing `vram_mb = 5` must wait until job 1 releases `8`.
    let r2 = Arc::clone(&runner);
    let s2 = Arc::clone(&simple);
    let t2 = thread::spawn(move || {
        r2.run_compiled_with(&s2, RunOptions::default().with_resource("vram_mb", 5))
    });
    assert!(wait_until(Duration::from_secs(2), || {
        runner.pending_jobs() == 1
    }));

    gate.open();
    t1.join().unwrap().expect("job 1 completes");
    t2.join()
        .unwrap()
        .expect("job 2 completes after quota frees");
    let final_usage = runner.resource_usage();
    assert!(final_usage.values().all(|&v| v == 0));
}

#[test]
fn conservative_backfilling_bypasses_disjoint_resource_and_prevents_starvation() {
    let config = AdmissionConfig::new(4)
        .with_max_pending_jobs(8)
        .with_resource("ram_mb", 10)
        .with_resource("vram_mb", 8);
    let runner = Arc::new(DagRunner::with_config(3, DagRunnerMode::Fast, config).unwrap());

    let hold_started = Arc::new(Gate::new());
    let hold_gate = Arc::new(Gate::new());
    let mut hold_b = DagBuilder::new();
    hold_b.add("hold", {
        let s = Arc::clone(&hold_started);
        let g = Arc::clone(&hold_gate);
        move |_| {
            s.open();
            assert!(g.wait(Duration::from_secs(5)));
            Ok(output(0u32))
        }
    });
    let hold = Arc::new(CompiledDag::compile(&hold_b.build().unwrap()));

    let mut noop_b = DagBuilder::new();
    noop_b.add("noop", |_| Ok(output(1u32)));
    let noop = Arc::new(CompiledDag::compile(&noop_b.build().unwrap()));

    // Job 1 holds ram=4 (free: ram=6, vram=8).
    let r1 = Arc::clone(&runner);
    let h1 = Arc::clone(&hold);
    let t1 = thread::spawn(move || {
        r1.run_compiled_with(&h1, RunOptions::default().with_resource("ram_mb", 4))
    });
    assert!(hold_started.wait(Duration::from_secs(5)));

    // Job 2 needs ram=9 (> free 6) -> waits at head of pending queue.
    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let make_ordered = |tag: &'static str| {
        let order = Arc::clone(&order);
        let mut b = DagBuilder::new();
        b.add(tag, move |_| {
            order.lock().unwrap().push(tag);
            Ok(output(1u32))
        });
        Arc::new(CompiledDag::compile(&b.build().unwrap()))
    };
    let big_dag = make_ordered("big_ram");
    let small_ram_dag = make_ordered("small_ram");

    let r2 = Arc::clone(&runner);
    let t2 = thread::spawn(move || {
        r2.run_compiled_with(&big_dag, RunOptions::default().with_resource("ram_mb", 9))
    });
    assert!(wait_until(Duration::from_secs(2), || {
        runner.pending_jobs() == 1
    }));

    // Job 3 needs only ram=2 (fits free 6), MUST wait behind big_ram to prevent starvation.
    let r3 = Arc::clone(&runner);
    let t3 = thread::spawn(move || {
        r3.run_compiled_with(
            &small_ram_dag,
            RunOptions::default().with_resource("ram_mb", 2),
        )
    });
    assert!(wait_until(Duration::from_secs(2), || {
        runner.pending_jobs() == 2
    }));

    // Job 4 needs only vram=4 (disjoint from contested ram) -> bypasses immediately!
    runner
        .run_compiled_with(&noop, RunOptions::default().with_resource("vram_mb", 4))
        .expect("disjoint vram job bypasses ram-blocked waiter");
    assert_eq!(
        runner.pending_jobs(),
        2,
        "both ram waiters must remain queued while vram bypasses"
    );

    hold_gate.open();
    t1.join().unwrap().unwrap();
    t2.join().unwrap().unwrap();
    t3.join().unwrap().unwrap();
    assert_eq!(*order.lock().unwrap(), vec!["big_ram", "small_ram"]);
}

#[test]
fn awaiting_external_job_keeps_admission_slot_and_resource_quota() {
    let config = AdmissionConfig::new(1)
        .with_max_pending_jobs(0)
        .with_resource("disk_gb", 10);
    let runner = Arc::new(DagRunner::with_config(1, DagRunnerMode::Fast, config).unwrap());
    let backend = Arc::new(ManualExternalBackend::new());
    runner.attach_external_backend(DeviceClass::DiskIo, Arc::clone(&backend) as _);

    let mut b = DagBuilder::new();
    b.add_external(
        "ext",
        DeviceClass::DiskIo,
        &[],
        Arc::new(|_| Ok(ExternalSubmitRequest::typed(DeviceClass::DiskIo, 1u32))),
    );
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let r = Arc::clone(&runner);
    let c = Arc::clone(&compiled);
    let handle = thread::spawn(move || {
        r.run_compiled_with(&c, RunOptions::default().with_resource("disk_gb", 6))
    });

    assert!(wait_until(Duration::from_secs(5), || {
        backend.pending_count() == 1
    }));
    assert_eq!(runner.active_jobs(), 1);
    assert_eq!(runner.resource_usage().get("disk_gb"), Some(&6));

    // Slot is still held while awaiting external I/O.
    let mut noop_b = DagBuilder::new();
    noop_b.add("noop", |_| Ok(output(1u32)));
    let noop = CompiledDag::compile(&noop_b.build().unwrap());
    assert!(matches!(
        runner.run_compiled_with_timeout(&noop, RunOptions::default(), Duration::from_millis(50)),
        Err(RunError::Busy { .. })
    ));

    // Complete externally when no worker holds a lease on the job.
    let submitted = backend.submitted();
    assert_eq!(submitted.len(), 1);
    assert!(backend.complete(submitted[0].request_id, Ok(output(99u32))));
    let report = handle.join().unwrap().expect("external job finishes");
    assert_eq!(report.completed_tasks().len(), 1);
    assert_eq!(runner.active_jobs(), 0);
    assert_eq!(runner.resource_usage().get("disk_gb"), Some(&0));
}

#[test]
fn short_external_deadline_expires_while_other_job_runs_cpu_tasks() {
    let runner =
        Arc::new(DagRunner::with_config(1, DagRunnerMode::Fast, AdmissionConfig::new(2)).unwrap());
    let backend = Arc::new(ManualExternalBackend::new());
    runner.attach_external_backend(DeviceClass::NetIo, Arc::clone(&backend) as _);

    let mut ext_b = DagBuilder::new();
    ext_b.add_external(
        "slow_net",
        DeviceClass::NetIo,
        &[],
        Arc::new(|_| {
            Ok(ExternalSubmitRequest::typed(DeviceClass::NetIo, 1u32)
                .with_deadline(Duration::from_millis(60)))
        }),
    );
    let ext = Arc::new(CompiledDag::compile(&ext_b.build().unwrap()));

    let r_ext = Arc::clone(&runner);
    let ext_clone = Arc::clone(&ext);
    let (tx, rx) = mpsc::channel();
    let t_ext = thread::spawn(move || {
        let start = Instant::now();
        let res = r_ext.run_compiled_with_timeout(
            &ext_clone,
            RunOptions::default(),
            Duration::from_secs(5),
        );
        let _ = tx.send((res, start.elapsed()));
    });

    assert!(wait_until(Duration::from_secs(5), || {
        backend.pending_count() == 1
    }));

    // Keep the single worker busy with short CPU jobs well past 60ms.
    let mut cpu_b = DagBuilder::new();
    cpu_b.add("cpu", |_| {
        thread::sleep(Duration::from_millis(5));
        Ok(output(7u32))
    });
    let cpu = CompiledDag::compile(&cpu_b.build().unwrap());
    let mut completed_cpu = 0usize;
    let res = loop {
        if let Ok(done) = rx.try_recv() {
            break done;
        }
        runner.run_compiled(&cpu).expect("cpu job succeeds");
        completed_cpu += 1;
        assert!(completed_cpu < 400, "external deadline never fired");
    };
    t_ext.join().unwrap();
    let (ext_res, elapsed) = res;
    let err = ext_res.expect_err("external task must time out");
    assert!(matches!(
        err,
        RunError::TaskFailed { failure, .. } if failure.code() == Some("external_timeout")
    ));
    assert!(elapsed < Duration::from_secs(2));
}

#[test]
fn job_panic_and_failure_do_not_affect_concurrent_sibling_job() {
    let runner =
        Arc::new(DagRunner::with_config(2, DagRunnerMode::Fast, AdmissionConfig::new(2)).unwrap());
    let sibling_started = Arc::new(Gate::new());
    let sibling_gate = Arc::new(Gate::new());

    let mut bad_b = DagBuilder::new();
    bad_b.add("boom", |_| panic!("job A panic"));
    let bad = Arc::new(CompiledDag::compile(&bad_b.build().unwrap()));

    let mut good_b = DagBuilder::new();
    good_b.add("good", {
        let s = Arc::clone(&sibling_started);
        let g = Arc::clone(&sibling_gate);
        move |_| {
            s.open();
            assert!(g.wait(Duration::from_secs(5)));
            Ok(output(42u32))
        }
    });
    let good = Arc::new(CompiledDag::compile(&good_b.build().unwrap()));

    let r_good = Arc::clone(&runner);
    let t_good = thread::spawn(move || r_good.run_compiled(&good));
    assert!(sibling_started.wait(Duration::from_secs(5)));

    let err = runner.run_compiled(&bad).expect_err("bad job panics");
    assert!(matches!(err, RunError::TaskFailed { .. }));

    sibling_gate.open();
    let report = t_good.join().unwrap().expect("sibling job unaffected");
    assert_eq!(report.completed_tasks().len(), 1);
}

#[test]
fn branch_skip_and_prune_release_upstream_outputs_early() {
    let runner = DagRunner::new(2).unwrap();

    // Case 1: upstream finishes BEFORE downstream is skipped via sibling failure.
    let done_dropped = Arc::new(AtomicBool::new(false));
    let up_done = Arc::new(Gate::new());
    let hold_gate = Arc::new(Gate::new());
    let dropped_seen_while_running = Arc::new(AtomicBool::new(false));
    let mut b = DagBuilder::new();
    let up = b.add("up", {
        let d = Arc::clone(&done_dropped);
        let u = Arc::clone(&up_done);
        move |_| {
            u.open();
            Ok(output(DropProbe(Arc::clone(&d))))
        }
    });
    let fail = b.add("fail", {
        let u = Arc::clone(&up_done);
        move |_| {
            assert!(u.wait(Duration::from_secs(5)));
            Err(TaskError::new("branch boom"))
        }
    });
    b.add_with_deps("dead_consumer", &[up, fail], |_| Ok(output(1u32)));
    b.add("holder", {
        let d = Arc::clone(&done_dropped);
        let seen = Arc::clone(&dropped_seen_while_running);
        let hold = Arc::clone(&hold_gate);
        move |_| {
            let ok = wait_until(Duration::from_secs(2), || d.load(Ordering::SeqCst));
            seen.store(ok, Ordering::SeqCst);
            hold.open();
            Ok(output(2u32))
        }
    });
    let report = runner
        .run_compiled_with(
            &CompiledDag::compile(&b.build().unwrap()),
            RunOptions::branch_skip(),
        )
        .expect("branch skip completes");
    assert!(hold_gate.wait(Duration::from_secs(1)));
    assert!(
        dropped_seen_while_running.load(Ordering::SeqCst),
        "upstream output must drop before unrelated sibling finishes"
    );
    assert!(done_dropped.load(Ordering::SeqCst));
    assert_eq!(report.failures().len(), 1);

    // Case 2: upstream finishes AFTER its sole consumer was already skipped.
    let late_dropped = Arc::new(AtomicBool::new(false));
    let fail_done = Arc::new(Gate::new());
    let late_seen = Arc::new(AtomicBool::new(false));
    let mut b2 = DagBuilder::new();
    let up2 = b2.add("up2", {
        let d = Arc::clone(&late_dropped);
        let fd = Arc::clone(&fail_done);
        move |_| {
            assert!(fd.wait(Duration::from_secs(5)));
            Ok(output(DropProbe(Arc::clone(&d))))
        }
    });
    let fail2 = b2.add("fail2", {
        let fd = Arc::clone(&fail_done);
        move |_| {
            fd.open();
            Err(TaskError::new("early fail"))
        }
    });
    b2.add_with_deps("dead_consumer2", &[up2, fail2], |_| Ok(output(1u32)));
    b2.add("holder2", {
        let d = Arc::clone(&late_dropped);
        let seen = Arc::clone(&late_seen);
        move |_| {
            let ok = wait_until(Duration::from_secs(2), || d.load(Ordering::SeqCst));
            seen.store(ok, Ordering::SeqCst);
            Ok(output(2u32))
        }
    });
    let report2 = runner
        .run_compiled_with(
            &CompiledDag::compile(&b2.build().unwrap()),
            RunOptions::branch_skip(),
        )
        .expect("branch skip case 2 completes");
    assert!(
        late_seen.load(Ordering::SeqCst),
        "late-finishing orphan producer output must drop before job ends"
    );
    assert!(late_dropped.load(Ordering::SeqCst));
    assert_eq!(report2.failures().len(), 1);

    // Case 3: `TaskResult::Prune` drops upstream output before sibling finishes.
    let prune_dropped = Arc::new(AtomicBool::new(false));
    let prune_up_done = Arc::new(Gate::new());
    let prune_seen = Arc::new(AtomicBool::new(false));
    let mut b3 = DagBuilder::new();
    let up3 = b3.add("up3", {
        let d = Arc::clone(&prune_dropped);
        let u = Arc::clone(&prune_up_done);
        move |_| {
            u.open();
            Ok(output(DropProbe(Arc::clone(&d))))
        }
    });
    let pruner = b3.add_prunable("pruner", &[], {
        let u = Arc::clone(&prune_up_done);
        move |_| {
            assert!(u.wait(Duration::from_secs(5)));
            shardag_graph::TaskResult::Prune(shardag_graph::PruneReason::new("empty"))
        }
    });
    b3.add_with_deps("pruned_consumer", &[up3, pruner], |_| Ok(output(1u32)));
    b3.add("holder3", {
        let d = Arc::clone(&prune_dropped);
        let seen = Arc::clone(&prune_seen);
        move |_| {
            let ok = wait_until(Duration::from_secs(2), || d.load(Ordering::SeqCst));
            seen.store(ok, Ordering::SeqCst);
            Ok(output(2u32))
        }
    });
    let report3 = runner
        .run_compiled(&CompiledDag::compile(&b3.build().unwrap()))
        .expect("prune completes");
    assert!(
        prune_seen.load(Ordering::SeqCst),
        "pruned consumer must release upstream output before sibling finishes"
    );
    assert!(prune_dropped.load(Ordering::SeqCst));
    assert!(!report3.pruned().is_empty());
}

#[test]
fn concurrent_profiled_jobs_keep_worker_spans_isolated() {
    let runner = Arc::new(
        DagRunner::with_config(2, DagRunnerMode::Profiled, AdmissionConfig::new(2)).unwrap(),
    );
    let barrier = Arc::new(Barrier::new(2));
    let make = |label: &'static str| {
        let barrier = Arc::clone(&barrier);
        let mut b = DagBuilder::new();
        b.add(label, move |_| {
            barrier.wait();
            Ok(output(1u32))
        });
        Arc::new(CompiledDag::compile(&b.build().unwrap()))
    };
    let a = make("a");
    let b = make("b");

    let r1 = Arc::clone(&runner);
    let t1 = thread::spawn(move || r1.run_compiled_with(&a, RunOptions::profiled()));
    let r2 = Arc::clone(&runner);
    let t2 = thread::spawn(move || r2.run_compiled_with(&b, RunOptions::profiled()));

    let rep1 = t1.join().unwrap().unwrap();
    let rep2 = t2.join().unwrap().unwrap();
    assert_eq!(rep1.timings.len(), 1);
    assert_eq!(rep2.timings.len(), 1);
    for (name, rep) in [("rep1", &rep1), ("rep2", &rep2)] {
        for span in &rep.worker_spans {
            assert!(
                !matches!(
                    span.phase,
                    shardag_exec::WorkerPhase::Parked
                        | shardag_exec::WorkerPhase::Compute
                        | shardag_exec::WorkerPhase::ComputeProbe
                ),
                "{name} leaked exclusive pool phase {:?}",
                span.phase
            );
        }
    }
}

#[test]
fn hint_cache_uses_weak_refs_and_releases_dropped_plans() {
    let runner = DagRunner::profiled(2).unwrap();
    let mut b = DagBuilder::new();
    b.add("work", |_| Ok(output(1u32)));
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let weak_plan = Arc::downgrade(compiled.plan());
    runner
        .run_compiled_with(&compiled, RunOptions::profiled())
        .unwrap();
    drop(compiled);
    assert!(
        weak_plan.upgrade().is_none(),
        "PriorityHintCache must not strongly retain dropped CompiledPlan"
    );
}

#[cfg(feature = "test-hooks")]
#[test]
fn retiring_job_keeps_admission_slot_and_resource_quota_and_drops_aborted_outputs() {
    let config = AdmissionConfig::new(1)
        .with_max_pending_jobs(0)
        .with_resource("vram_mb", 8);
    let runner = Arc::new(DagRunner::with_config(1, DagRunnerMode::Fast, config).unwrap());
    let hook_started = Arc::new(Gate::new());
    let hook_gate = Arc::new(Gate::new());
    {
        let s = Arc::clone(&hook_started);
        let g = Arc::clone(&hook_gate);
        runner.set_worker_lease_hook_for_test(move || {
            s.open();
            assert!(g.wait(Duration::from_secs(5)));
        });
    }

    let dropped = Arc::new(AtomicBool::new(false));
    let mut b = DagBuilder::new();
    let p = b.add("produce", {
        let d = Arc::clone(&dropped);
        move |_| Ok(output(DropProbe(Arc::clone(&d))))
    });
    b.add_with_deps("fail_after", &[p], |_| Err(TaskError::new("abort now")));
    // Retain `produce` so it is only freed by `AbortRun` early output clearing.
    b.retain_default_output(p);
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let r = Arc::clone(&runner);
    let c = Arc::clone(&compiled);
    let handle = thread::spawn(move || {
        r.run_compiled_with_timeout(
            &c,
            RunOptions::default().with_resource("vram_mb", 8),
            Duration::from_millis(120),
        )
    });
    assert!(hook_started.wait(Duration::from_secs(5)));
    let res = handle.join().unwrap();
    assert!(
        matches!(
            res,
            Err(RunError::TaskFailed { .. }) | Err(RunError::TimedOut { .. })
        ),
        "unexpected result: {res:?}"
    );
    assert!(
        dropped.load(Ordering::SeqCst),
        "AbortRun must drop outputs even while retiring worker still holds lease"
    );
    assert_eq!(runner.active_jobs(), 1);
    assert_eq!(runner.resource_usage().get("vram_mb"), Some(&8));

    let mut noop_b = DagBuilder::new();
    noop_b.add("noop", |_| Ok(output(1u32)));
    let noop = CompiledDag::compile(&noop_b.build().unwrap());
    assert!(matches!(
        runner.run_compiled_with_timeout(
            &noop,
            RunOptions::default().with_resource("vram_mb", 1),
            Duration::from_millis(50)
        ),
        Err(RunError::Busy { .. })
    ));

    hook_gate.open();
    runner.clear_worker_lease_hook_for_test();
    assert!(wait_until(Duration::from_secs(5), || {
        runner.active_jobs() == 0 && runner.resource_usage().get("vram_mb") == Some(&0)
    }));
}

#[test]
fn drain_workers_is_refcounted_and_wakes_external_deadline_after_release() {
    let runner =
        Arc::new(DagRunner::with_config(1, DagRunnerMode::Fast, AdmissionConfig::new(2)).unwrap());
    let backend = Arc::new(ManualExternalBackend::new());
    runner.attach_external_backend(DeviceClass::NetIo, Arc::clone(&backend) as _);

    let mut b = DagBuilder::new();
    b.add_external(
        "short_dl",
        DeviceClass::NetIo,
        &[],
        Arc::new(|_| {
            Ok(ExternalSubmitRequest::typed(DeviceClass::NetIo, 1u32)
                .with_deadline(Duration::from_millis(80)))
        }),
    );
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let r = Arc::clone(&runner);
    let c = Arc::clone(&compiled);
    let job_t = thread::spawn(move || {
        r.run_compiled_with_timeout(&c, RunOptions::default(), Duration::from_secs(5))
    });
    assert!(wait_until(Duration::from_secs(2), || {
        backend.pending_count() == 1
    }));

    // Overlapping drains must both succeed without unsealing early, and once
    // both finish, idle workers must wake up so the 80ms external deadline fires.
    let drain_barrier = Arc::new(Barrier::new(2));
    let r_d1 = Arc::clone(&runner);
    let r_d2 = Arc::clone(&runner);
    let db1 = Arc::clone(&drain_barrier);
    let db2 = Arc::clone(&drain_barrier);
    let d1 = thread::spawn(move || {
        db1.wait();
        r_d1.drain_workers(Duration::from_millis(30))
    });
    let d2 = thread::spawn(move || {
        db2.wait();
        r_d2.drain_workers(Duration::from_millis(30))
    });
    d1.join().unwrap().expect("drain 1");
    d2.join().unwrap().expect("drain 2");

    let start = Instant::now();
    let res = job_t.join().unwrap();
    assert!(matches!(
        res,
        Err(RunError::TaskFailed { failure, .. }) if failure.code() == Some("external_timeout")
    ));
    assert!(start.elapsed() < Duration::from_secs(2));
}

#[test]
fn audit3b_u64_max_quota_and_env_drop_reentrancy() {
    // 1. `u64::MAX` quota must not admit two jobs simultaneously or corrupt `used`.
    let cfg = AdmissionConfig::new(2)
        .with_max_pending_jobs(2)
        .with_resource("mem", u64::MAX);
    let runner = Arc::new(DagRunner::with_config(2, DagRunnerMode::Fast, cfg).unwrap());
    let entered = Arc::new(Gate::new());
    let release = Arc::new(Gate::new());
    let mut b = DagBuilder::new();
    b.add("hold", {
        let entered = Arc::clone(&entered);
        let release = Arc::clone(&release);
        move |_| {
            entered.open();
            assert!(release.wait(Duration::from_secs(5)));
            Ok(output(1u32))
        }
    });
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));
    let r1 = Arc::clone(&runner);
    let c1 = Arc::clone(&compiled);
    let t1 = thread::spawn(move || {
        let opts = RunOptions::default().with_resource("mem", u64::MAX);
        r1.run_compiled_with(&c1, opts)
    });
    assert!(entered.wait(Duration::from_secs(2)));
    let opts2 = RunOptions::default().with_resource("mem", u64::MAX);
    let err2 = runner
        .run_compiled_with_timeout(&compiled, opts2, Duration::from_millis(20))
        .unwrap_err();
    assert!(matches!(err2, RunError::TimedOut { .. }), "got {err2:?}");
    release.open();
    assert!(t1.join().unwrap().is_ok());
    assert_eq!(runner.resource_usage().get("mem").copied(), Some(0));

    // 2. Dropping `RunOptions.env` after a timed-out job must not self-deadlock
    //    when its `Drop` calls `DagRunner` methods locking `shared.index`.
    struct ReentrantEnv(Arc<DagRunner>, Arc<AtomicBool>);
    impl Drop for ReentrantEnv {
        fn drop(&mut self) {
            let _ = self.0.active_jobs();
            self.1.store(true, Ordering::SeqCst);
        }
    }
    let runner2 = Arc::new(DagRunner::new(1).unwrap());
    let started = Arc::new(Gate::new());
    let finish = Arc::new(Gate::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let mut b2 = DagBuilder::new();
    b2.add("slow", {
        let started = Arc::clone(&started);
        let finish = Arc::clone(&finish);
        move |_ctx| {
            started.open();
            assert!(finish.wait(Duration::from_secs(5)));
            Ok(output(1u32))
        }
    });
    let c2 = CompiledDag::compile(&b2.build().unwrap());
    let env = Arc::new(ReentrantEnv(Arc::clone(&runner2), Arc::clone(&dropped)));
    let opts = RunOptions::with_env(env);
    let err = runner2
        .run_compiled_with_timeout(&c2, opts, Duration::from_millis(30))
        .unwrap_err();
    assert!(matches!(err, RunError::TimedOut { .. }));
    finish.open();
    assert!(wait_until(Duration::from_secs(2), || dropped.load(Ordering::SeqCst)));
}

#[test]
fn audit5_concurrent_attach_compute_executor_preserves_active_preempt() {
    use shardag_exec::ComputeExecutor;
    use std::sync::Barrier;

    let runner = Arc::new(DagRunner::new(2).unwrap());
    let exec_a = Arc::new(ComputeExecutor::try_new_external(2).unwrap());
    let exec_b = Arc::new(ComputeExecutor::try_new_external(2).unwrap());
    let exec_c = Arc::new(ComputeExecutor::try_new_external(2).unwrap());

    runner.attach_compute_executor(Arc::clone(&exec_a));
    let gate = Arc::new(Barrier::new(2));
    let gate_w = Arc::clone(&gate);
    let exec_b_w = Arc::clone(&exec_b);
    let exec_c_w = Arc::clone(&exec_c);
    let r1 = Arc::clone(&runner);
    let r2 = Arc::clone(&runner);

    let t1 = thread::spawn(move || {
        gate_w.wait();
        for _ in 0..20 {
            r1.attach_compute_executor(Arc::clone(&exec_b_w));
        }
    });
    let t2 = thread::spawn(move || {
        gate.wait();
        for _ in 0..20 {
            r2.attach_compute_executor(Arc::clone(&exec_c_w));
        }
    });
    t1.join().unwrap();
    t2.join().unwrap();

    // Hold an active dispatch on `exec_active` while swapping from the idle executor
    // (`exec_b` or `exec_c`) and verify the running DAG task observes `preempt_requested() == true`.
    let active_started = Arc::new(Gate::new());
    let active_release = Arc::new(Gate::new());
    let exec_active = Arc::new(ComputeExecutor::try_new_external(2).unwrap());
    let exec_active_w = Arc::clone(&exec_active);
    let as_w = Arc::clone(&active_started);
    let ar_w = Arc::clone(&active_release);
    let disp = thread::spawn(move || {
        exec_active_w.run(1, move |_| {
            as_w.open();
            assert!(ar_w.wait(Duration::from_secs(5)));
        });
    });
    assert!(active_started.wait(Duration::from_secs(2)));
    runner.attach_compute_executor(Arc::clone(&exec_active));

    let mut b = DagBuilder::new();
    let t = b.add("check_preempt", |ctx| Ok(output(ctx.preempt_requested())));
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let report = runner.run_compiled(&compiled).unwrap();
    assert!(
        *report.get::<bool>(t).unwrap(),
        "swapping to an executor with an active dispatch must keep preempt active"
    );
    active_release.open();
    disp.join().unwrap();
}

#[test]
fn audit6_panicking_env_drop_on_expired_job_does_not_abort_sibling_or_drop_deadlines() {
    use shardag_exec::ManualExternalBackend;
    use shardag_graph::{DeviceClass, ExternalSubmitRequest};

    struct PanicEnv(Arc<AtomicBool>);
    impl Drop for PanicEnv {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
            panic!("boom on expired env drop");
        }
    }

    let backend = Arc::new(ManualExternalBackend::new());
    let runner =
        Arc::new(DagRunner::with_config(2, DagRunnerMode::Fast, AdmissionConfig::new(3)).unwrap());
    runner.attach_external_backend(DeviceClass::Gpu, backend);

    let mut ext_b = DagBuilder::new();
    ext_b.add_external(
        "wait_gpu",
        DeviceClass::Gpu,
        &[],
        Arc::new(|_ctx| {
            Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(()))
                .with_deadline(Duration::from_millis(25)))
        }),
    );
    let ext_compiled = Arc::new(CompiledDag::compile(&ext_b.build().unwrap()));

    let mut sib_b = DagBuilder::new();
    let sib_ok = sib_b.add("sib_ok", |_| {
        thread::sleep(Duration::from_millis(80));
        Ok(output(42u32))
    });
    let sib_compiled = Arc::new(CompiledDag::compile(&sib_b.build().unwrap()));

    let env_dropped = Arc::new(AtomicBool::new(false));
    let env_dropped_w = Arc::clone(&env_dropped);
    let r_b = Arc::clone(&runner);
    let c_b = Arc::clone(&ext_compiled);
    let tb = thread::spawn(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            r_b.run_compiled_with(
                &c_b,
                RunOptions::with_env(Arc::new(PanicEnv(env_dropped_w))),
            )
        }))
    });
    let r_c = Arc::clone(&runner);
    let c_c = Arc::clone(&ext_compiled);
    let tc = thread::spawn(move || r_c.run_compiled(&c_c));
    let r_a = Arc::clone(&runner);
    let c_a = Arc::clone(&sib_compiled);
    let ta = thread::spawn(move || r_a.run_compiled(&c_a));

    let res_b = tb.join().unwrap();
    let res_c = tc.join().unwrap();
    let res_a = ta.join().unwrap();

    if let Ok(res_b) = res_b {
        assert!(
            matches!(res_b, Err(RunError::TaskFailed { ref failure, .. }) if failure.code() == Some("external_timeout")),
            "job B should fail with external_timeout: {res_b:?}"
        );
    }
    assert!(
        matches!(res_c, Err(RunError::TaskFailed { ref failure, .. }) if failure.code() == Some("external_timeout")),
        "job C deadline must not be lost after job B panicking drop: {res_c:?}"
    );
    assert_eq!(
        *res_a
            .expect("sibling job A must remain unaffected")
            .get::<u32>(sib_ok)
            .unwrap(),
        42
    );
    assert!(
        wait_until(Duration::from_secs(2), || env_dropped
            .load(Ordering::SeqCst)),
        "expired job env must be dropped"
    );
    assert_eq!(
        runner.live_workers(),
        2,
        "all worker threads must survive panicking env drop"
    );
}

#[test]
fn stale_ok_outputs_panicking_drop_does_not_abort_branch_skip_job() {
    struct BoomDrop;
    impl Drop for BoomDrop {
        fn drop(&mut self) {
            if !thread::panicking() {
                panic!("boom dropping stale Ok output");
            }
        }
    }

    let runner = Arc::new(DagRunner::new(2).unwrap());
    let backend = Arc::new(ManualExternalBackend::new());
    runner.attach_external_backend(DeviceClass::Gpu, Arc::clone(&backend) as _);
    let sibling_gate = Arc::new(Gate::new());

    let mut b = DagBuilder::new();
    b.add_external(
        "ext_timeout",
        DeviceClass::Gpu,
        &[],
        Arc::new(|_| {
            Ok(ExternalSubmitRequest::typed(DeviceClass::Gpu, 1u32)
                .with_deadline(Duration::from_millis(60)))
        }),
    );
    let ok_task = b.add("healthy_sibling", {
        let g = Arc::clone(&sibling_gate);
        move |_| {
            assert!(g.wait(Duration::from_secs(5)));
            Ok(output(77u32))
        }
    });
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let r = Arc::clone(&runner);
    let c = Arc::clone(&compiled);
    let job_t = thread::spawn(move || r.run_compiled_with(&c, RunOptions::branch_skip()));

    assert!(wait_until(Duration::from_secs(2), || {
        backend.pending_count() == 1
    }));
    // Wait until the external request times out and is cancelled (removed from in-flight).
    assert!(wait_until(Duration::from_secs(2), || {
        !backend.cancelled_ids().is_empty()
    }));
    let req_id = backend.submitted()[0].request_id;
    let generation = backend.submitted()[0].generation;
    // Deliver a stale Ok(BoomDrop) completion while the BranchSkip job is still alive.
    let stale_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        backend.complete_raw(ExternalResult {
            request_id: req_id,
            generation,
            outcome: Ok(output(BoomDrop)),
            started_at: None,
            completed_at: Instant::now(),
        })
    }));
    assert!(matches!(stale_res, Ok(true)));

    sibling_gate.open();
    let report = job_t
        .join()
        .unwrap()
        .expect("healthy BranchSkip job must survive stale Ok output drop panic");
    assert_eq!(report.get::<u32>(ok_task).as_deref(), Some(&77u32));
    assert_eq!(report.failures().len(), 1);
}

#[test]
fn retire_and_cancel_isolates_panicking_external_cancel() {
    use std::sync::atomic::AtomicUsize;

    struct PanicCancelBackend {
        pending_tx: Mutex<Option<CompletionSink>>,
        cancels: AtomicUsize,
    }
    impl ExternalBackend for PanicCancelBackend {
        fn submit(&self, _req: ExternalSubmission, sink: CompletionSink) -> Result<(), TaskError> {
            *self.pending_tx.lock().unwrap() = Some(sink);
            Ok(())
        }
        fn cancel(&self, _request_id: u64) {
            self.cancels.fetch_add(1, Ordering::SeqCst);
            panic!("boom in external cancel");
        }
        fn shutdown(&self) {}
    }

    let runner = DagRunner::new(1).unwrap();
    let backend = Arc::new(PanicCancelBackend {
        pending_tx: Mutex::new(None),
        cancels: AtomicUsize::new(0),
    });
    runner.attach_external_backend(DeviceClass::DiskIo, Arc::clone(&backend) as _);

    let mut b = DagBuilder::new();
    b.add_external(
        "hang_ext",
        DeviceClass::DiskIo,
        &[],
        Arc::new(|_| Ok(ExternalSubmitRequest::typed(DeviceClass::DiskIo, 1u32))),
    );
    let compiled = CompiledDag::compile(&b.build().unwrap());

    // Wait timeout invokes `retire_and_cancel_job_with_reason` -> `cancel()` which
    // panics; caller must still receive `Err(RunError::TimedOut)` instead of unwinding.
    let err = runner
        .run_compiled_with_timeout(&compiled, RunOptions::default(), Duration::from_millis(40))
        .expect_err("must return TimedOut");
    assert!(matches!(err, RunError::TimedOut { .. }), "got {err:?}");
    assert_eq!(backend.cancels.load(Ordering::SeqCst), 1);

    // Dropping the runner while the retiring slot is still active must also
    // isolate any panic and join workers cleanly.
    drop(runner);
    drop(backend.pending_tx.lock().unwrap().take());
}
