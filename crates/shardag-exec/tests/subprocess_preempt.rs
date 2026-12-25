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
        b"grandchild" => {
            // Spawn a grandchild inheriting stdout so only process-group killpg releases EOF.
            let _ = std::process::Command::new("sleep")
                .arg("60")
                .stdout(std::process::Stdio::inherit())
                .spawn();
            loop {
                std::hint::spin_loop();
            }
        }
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

fn test_fifo_after_cancel_reuse_no_respawn_and_grandchild_killpg() {
    // 1. Cancel + reuse request_id must preserve FIFO order (43 runs before reused 42).
    let be = backend(1, 4);
    let (order_tx, order_rx) = std::sync::mpsc::channel();
    let tx_b = order_tx.clone();
    let tx_c = order_tx.clone();
    let tx_d = order_tx.clone();
    be.submit(
        ExternalSubmission {
            request_id: 100,
            generation: 1,
            task: TaskId::new(0),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"spin".to_vec())),
            deadline: None,
        },
        CompletionSink::new(|_| {}),
    )
    .unwrap();
    be.submit(
        ExternalSubmission {
            request_id: 42,
            generation: 1,
            task: TaskId::new(1),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"A".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx_b.send((42u64, r.outcome.is_ok()));
        }),
    )
    .unwrap();
    be.submit(
        ExternalSubmission {
            request_id: 43,
            generation: 1,
            task: TaskId::new(2),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"B".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx_c.send((43u64, r.outcome.is_ok()));
        }),
    )
    .unwrap();
    be.cancel(42);
    be.submit(
        ExternalSubmission {
            request_id: 42,
            generation: 2,
            task: TaskId::new(3),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"C".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx_d.send((42u64, r.outcome.is_ok()));
        }),
    )
    .unwrap();
    std::thread::sleep(Duration::from_millis(30));
    be.cancel(100);
    let first = order_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let second = order_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(first, (43, true), "43 must execute before reused 42");
    assert_eq!(second, (42, true));
    be.shutdown();

    // 2. respawn == false kills worker on cancel and rejects subsequent work with external_subprocess_dead.
    let exe = std::env::current_exe().unwrap();
    let no_respawn = SubprocessBackend::new(
        SubprocessConfig::new(exe)
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_workers(1)
            .with_respawn(false),
    )
    .unwrap();
    no_respawn
        .submit(
            ExternalSubmission {
                request_id: 200,
                generation: 1,
                task: TaskId::new(0),
                class: DeviceClass::Custom(1),
                payload: Arc::new(SubprocessRequest::new(b"spin".to_vec())),
                deadline: None,
            },
            CompletionSink::new(|_| {}),
        )
        .unwrap();
    std::thread::sleep(Duration::from_millis(30));
    no_respawn.cancel(200);
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match no_respawn.call_bytes(b"after".to_vec(), Duration::from_millis(200)) {
            Err(err) if err.code() == Some("external_subprocess_dead") => break,
            Ok(_) => panic!("respawn=false must not respawn after cancel"),
            Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            Err(err) => panic!("unexpected error: {err:?}"),
        }
    }

    // 3. On Unix, process-group killpg terminates grandchild inheriting stdout promptly.
    #[cfg(unix)]
    {
        let gp_be = backend(1, 4);
        let started = Instant::now();
        let err = gp_be
            .call_bytes(b"grandchild".to_vec(), Duration::from_millis(80))
            .expect_err("grandchild must time out");
        assert_eq!(err.code(), Some("external_timeout"));
        gp_be.shutdown();
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "process-group killpg did not terminate grandchild promptly: {:?}",
            started.elapsed()
        );
    }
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
    test_fifo_after_cancel_reuse_no_respawn_and_grandchild_killpg();
    println!("subprocess_preempt: all 5 tests passed");
}
