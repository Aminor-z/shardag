//! Job lease regression tests: before a non-aborted `run_compiled*` returns
//! `Ok`, every worker must have dropped its `Arc<Job>` (and thus `RunOptions.env`).
//! On aborted or timed-out runs, the caller returns promptly while lingering
//! workers retain their admission slot until their lease drops.

#![cfg(feature = "test-hooks")]

use shardag_exec::*;
use shardag_graph::*;
use shardag_plan::*;
use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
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

struct DropProbe {
    dropped: Arc<AtomicBool>,
}

impl Drop for DropProbe {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
    }
}

struct ProbeEnv {
    _probe: DropProbe,
    _buffers: Vec<u8>,
}

fn probe_env() -> (Arc<dyn Any + Send + Sync>, Arc<AtomicBool>) {
    let dropped = Arc::new(AtomicBool::new(false));
    let env: Arc<dyn Any + Send + Sync> = Arc::new(ProbeEnv {
        _probe: DropProbe {
            dropped: Arc::clone(&dropped),
        },
        _buffers: vec![0u8; 64 * 1024],
    });
    (env, dropped)
}

fn single_task_dag() -> CompiledDag {
    let mut b = DagBuilder::new();
    b.add("only", |_| Ok(output(1u32)));
    CompiledDag::compile(&b.build().unwrap())
}

#[test]
fn job_lease_holds_until_worker_drops_env() {
    let runner = Arc::new(DagRunner::new(1).unwrap());
    let hook_started = Arc::new(Gate::new());
    let hook_gate = Arc::new(Gate::new());
    {
        let started = Arc::clone(&hook_started);
        let gate = Arc::clone(&hook_gate);
        runner.set_worker_lease_hook_for_test(move || {
            started.open();
            assert!(gate.wait(Duration::from_secs(5)), "lease hook gate stuck");
        });
    }

    let compiled = Arc::new(single_task_dag());
    let (env, dropped) = probe_env();
    let (tx, rx) = mpsc::channel();
    {
        let runner = Arc::clone(&runner);
        let compiled = Arc::clone(&compiled);
        thread::spawn(move || {
            let result = runner.run_compiled_with_env(&compiled, env);
            let _ = tx.send(result.is_ok());
        });
    }

    assert!(hook_started.wait(Duration::from_secs(5)));
    match rx.recv_timeout(Duration::from_millis(200)) {
        Err(RecvTimeoutError::Timeout) => {}
        Ok(result) => panic!("run returned while worker still held env (ok={result})"),
        Err(RecvTimeoutError::Disconnected) => panic!("run thread exited unexpectedly"),
    }
    assert!(!dropped.load(Ordering::SeqCst));

    hook_gate.open();
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(true));
    assert!(dropped.load(Ordering::SeqCst));
}

#[test]
fn next_run_starts_after_previous_env_is_dropped() {
    let runner = DagRunner::new(1).unwrap();
    let compiled = single_task_dag();

    let (first_env, first_dropped) = probe_env();
    runner
        .run_compiled_with_env(&compiled, first_env)
        .expect("first run");
    assert!(first_dropped.load(Ordering::SeqCst));

    let (second_env, second_dropped) = probe_env();
    runner
        .run_compiled_with_env(&compiled, second_env)
        .expect("second run");
    assert!(second_dropped.load(Ordering::SeqCst));
}

#[test]
fn lease_wait_times_out_and_runner_stays_usable() {
    let runner = Arc::new(
        DagRunner::with_config(1, DagRunnerMode::Fast, AdmissionConfig::single_flight()).unwrap(),
    );
    let hook_started = Arc::new(Gate::new());
    let hook_gate = Arc::new(Gate::new());
    {
        let started = Arc::clone(&hook_started);
        let gate = Arc::clone(&hook_gate);
        runner.set_worker_lease_hook_for_test(move || {
            started.open();
            assert!(gate.wait(Duration::from_secs(5)));
        });
    }

    let compiled = Arc::new(single_task_dag());
    let (env, first_dropped) = probe_env();
    let (tx, rx) = mpsc::channel();
    {
        let runner = Arc::clone(&runner);
        let compiled = Arc::clone(&compiled);
        thread::spawn(move || {
            let result = runner.run_compiled_with_timeout(
                &compiled,
                RunOptions::with_env(env),
                Duration::from_millis(120),
            );
            let _ = tx.send(result);
        });
    }

    assert!(hook_started.wait(Duration::from_secs(5)));
    let started_at = Instant::now();
    let result = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("bounded wait");
    assert!(matches!(result, Err(RunError::TimedOut { .. })));
    assert!(started_at.elapsed() < Duration::from_secs(1));
    assert!(!first_dropped.load(Ordering::SeqCst));

    hook_gate.open();
    runner.clear_worker_lease_hook_for_test();
    let deadline = Instant::now() + Duration::from_secs(5);
    let (report, second_dropped) = loop {
        let (env, second_dropped) = probe_env();
        match runner.run_compiled_with_timeout(
            &compiled,
            RunOptions::with_env(env),
            Duration::from_secs(5),
        ) {
            Ok(report) => break (report, second_dropped),
            Err(RunError::Busy { .. }) if Instant::now() < deadline => thread::yield_now(),
            Err(error) => panic!("runner should remain usable after timeout: {error:?}"),
        }
    };
    assert_eq!(report.completed_tasks().len(), 1);
    assert!(first_dropped.load(Ordering::SeqCst));
    assert!(second_dropped.load(Ordering::SeqCst));
}

#[test]
fn timed_out_job_keeps_runner_busy_until_lease_is_released() {
    let runner = Arc::new(
        DagRunner::with_config(1, DagRunnerMode::Fast, AdmissionConfig::single_flight()).unwrap(),
    );
    let hook_started = Arc::new(Gate::new());
    let hook_gate = Arc::new(Gate::new());
    {
        let started = Arc::clone(&hook_started);
        let gate = Arc::clone(&hook_gate);
        runner.set_worker_lease_hook_for_test(move || {
            started.open();
            assert!(gate.wait(Duration::from_secs(5)));
        });
    }
    let compiled = Arc::new(single_task_dag());
    let (env, _) = probe_env();
    let (tx, rx) = mpsc::channel();
    {
        let runner = Arc::clone(&runner);
        let compiled = Arc::clone(&compiled);
        thread::spawn(move || {
            let result = runner.run_compiled_with_timeout(
                &compiled,
                RunOptions::with_env(env),
                Duration::from_millis(120),
            );
            let _ = tx.send(result);
        });
    }
    assert!(hook_started.wait(Duration::from_secs(5)));
    let first = rx.recv_timeout(Duration::from_secs(2)).expect("first run");
    assert!(matches!(first, Err(RunError::TimedOut { .. })));

    let (env, _) = probe_env();
    let busy = runner.run_compiled_with_timeout(
        &compiled,
        RunOptions::with_env(env),
        Duration::from_secs(1),
    );
    assert!(matches!(busy, Err(RunError::Busy { .. })));

    let (env, _) = probe_env();
    let busy_serial = runner.run_compiled_serial_with(&compiled, RunOptions::with_env(env));
    assert!(matches!(busy_serial, Err(RunError::Busy { .. })));

    hook_gate.open();
    runner.clear_worker_lease_hook_for_test();
    let deadline = Instant::now() + Duration::from_secs(5);
    let report = loop {
        let (env, _) = probe_env();
        match runner.run_compiled_with_timeout(
            &compiled,
            RunOptions::with_env(env),
            Duration::from_secs(5),
        ) {
            Ok(report) => break report,
            Err(RunError::Busy { .. }) if Instant::now() < deadline => thread::yield_now(),
            Err(error) => panic!("runner did not recover: {error:?}"),
        }
    };
    assert_eq!(report.completed_tasks().len(), 1);
}

#[test]
fn worker_panic_after_finish_releases_lease() {
    let runner = Arc::new(DagRunner::new(1).unwrap());
    let armed = Arc::new(AtomicBool::new(true));
    {
        let armed = Arc::clone(&armed);
        runner.set_worker_lease_hook_for_test(move || {
            if armed.swap(false, Ordering::SeqCst) {
                panic!("intentional lease hook panic");
            }
        });
    }

    let compiled = Arc::new(single_task_dag());
    let (env, dropped) = probe_env();
    let (tx, rx) = mpsc::channel();
    {
        let runner = Arc::clone(&runner);
        let compiled = Arc::clone(&compiled);
        thread::spawn(move || {
            let result = runner.run_compiled_with_env(&compiled, env);
            let _ = tx.send(result.is_ok());
        });
    }

    assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(true));
    assert!(dropped.load(Ordering::SeqCst));
}
