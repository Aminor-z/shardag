//! End-to-end tests for OS-level hard preemption (`SIGKILL`) via `SubprocessBackend`.
//!
//! Uses `harness = false` so the child worker shares this test binary without
//! libtest writing anything to stdout (which carries the framed IPC protocol).

use std::sync::Arc;
use std::time::{Duration, Instant};

use shardag_exec::{
    CompletionSink, DagRunner, ExternalBackend, ExternalSubmission, SubprocessBackend,
    SubprocessConfig, SubprocessRequest, SubprocessResponse, run_subprocess_worker_loop,
};
use shardag_graph::{DagBuilder, DeviceClass, ExternalSubmitRequest, TaskId};
use shardag_plan::CompiledDag;

fn worker_main() {
    run_subprocess_worker_loop(|req| match req {
        b"spin" => loop {
            std::hint::spin_loop();
        },
        b"err" => Err("child rejected input".to_string()),
        b"crash" => std::process::exit(2),
        other => Ok(other.to_vec()),
    })
    .expect("subprocess worker loop");
}

fn backend(workers: usize, queue_capacity: usize) -> SubprocessBackend {
    let exe = std::env::current_exe().expect("current_exe");
    let cfg = SubprocessConfig::new(exe)
        .with_env("SHARDAG_SUBPROC_WORKER", "1")
        .with_workers(workers)
        .with_queue_capacity(queue_capacity);
    SubprocessBackend::new(cfg).expect("SubprocessBackend::new")
}

fn test_echo_and_dag_integration() {
    let be = Arc::new(backend(1, 8));
    let got = be
        .call_bytes(b"hello".to_vec(), Duration::from_secs(5))
        .expect("echo");
    assert_eq!(got, b"hello");

    let runner = DagRunner::new(1).expect("runner");
    runner.attach_external_backend(
        DeviceClass::Custom(42),
        Arc::clone(&be) as Arc<dyn ExternalBackend>,
    );

    let mut builder = DagBuilder::new();
    let task = builder.add_external(
        "subproc_echo",
        DeviceClass::Custom(42),
        &[],
        Arc::new(|_| {
            Ok(ExternalSubmitRequest::new(
                DeviceClass::Custom(42),
                Arc::new(SubprocessRequest::new(b"dag-payload".to_vec())),
            )
            .with_deadline(Duration::from_secs(5)))
        }),
    );
    let compiled = CompiledDag::compile(&builder.build().expect("dag"));
    let report = runner.run_compiled(&compiled).expect("run");
    let resp = report.get::<SubprocessResponse>(task).expect("response");
    assert_eq!(resp.bytes, b"dag-payload");
    assert_eq!(be.pending(), 0);
}

fn test_hard_timeout_kills_uncooperative_spin_and_respawns() {
    let be = backend(1, 8);
    let started = Instant::now();
    let err = be
        .call_bytes(b"spin".to_vec(), Duration::from_millis(80))
        .expect_err("spin must time out");
    assert_eq!(err.code(), Some("external_timeout"));
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "SIGKILL timeout took too long: {:?}",
        started.elapsed()
    );

    // Wait briefly for the worker to reap the killed child and accept a fresh request.
    let resp = be
        .call_bytes(b"after-kill".to_vec(), Duration::from_secs(5))
        .expect("respawn echo");
    assert_eq!(resp, b"after-kill");
    assert_eq!(be.pending(), 0);
}

fn test_error_and_crash_and_respawn() {
    let be = backend(1, 8);
    let err = be
        .call_bytes(b"err".to_vec(), Duration::from_secs(5))
        .expect_err("err expected");
    assert_eq!(err.code(), Some("external_subprocess_error"));
    assert!(err.message.contains("child rejected input"));

    let crash = be
        .call_bytes(b"crash".to_vec(), Duration::from_secs(5))
        .expect_err("crash expected");
    assert_eq!(crash.code(), Some("external_subprocess_crashed"));

    let ok = be
        .call_bytes(b"alive".to_vec(), Duration::from_secs(5))
        .expect("respawn after crash");
    assert_eq!(ok, b"alive");
}

fn test_hard_cancel_and_shutdown_drain() {
    let be = backend(1, 4);
    let (tx_done, _rx_done) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 99_001,
            generation: 1,
            task: TaskId::new(0),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"spin".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx_done.send(r);
        }),
    )
    .expect("submit spin");
    std::thread::sleep(Duration::from_millis(30));
    be.cancel(99_001);

    // Verify backend respawns cleanly right after cancel().
    let ok = be
        .call_bytes(b"post-cancel".to_vec(), Duration::from_secs(5))
        .expect("post cancel");
    assert_eq!(ok, b"post-cancel");

    // Queue a spin and a follower, then shut down immediately; follower fails with external_shutdown.
    let (tx1, _rx1) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 99_002,
            generation: 1,
            task: TaskId::new(0),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"spin".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx1.send(r);
        }),
    )
    .expect("submit active spin");
    let (tx2, rx2) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 99_003,
            generation: 1,
            task: TaskId::new(1),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"queued".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx2.send(r);
        }),
    )
    .expect("submit queued");

    let shut_start = Instant::now();
    be.shutdown();
    assert!(
        shut_start.elapsed() < Duration::from_secs(2),
        "shutdown hung on spinning child: {:?}",
        shut_start.elapsed()
    );
    let r2 = rx2
        .recv_timeout(Duration::from_secs(2))
        .expect("queued shutdown completion");
    assert_eq!(
        r2.outcome.expect_err("should fail on shutdown").code(),
        Some("external_shutdown")
    );
    assert_eq!(be.pending(), 0);
}

fn main() {
    if std::env::var_os("SHARDAG_SUBPROC_WORKER").is_some() {
        worker_main();
        return;
    }
    test_echo_and_dag_integration();
    test_hard_timeout_kills_uncooperative_spin_and_respawns();
    test_error_and_crash_and_respawn();
    test_hard_cancel_and_shutdown_drain();
    println!("subprocess_preempt: all 4 tests passed");
}
