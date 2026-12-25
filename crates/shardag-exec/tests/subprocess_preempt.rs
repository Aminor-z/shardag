//! End-to-end tests for OS-level hard preemption (`SIGKILL`) via `SubprocessBackend`.
//!
//! Uses `harness = false` so the child worker shares this test binary without
//! libtest writing anything to stdout (which carries the framed IPC protocol).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use shardag_exec::{
    CompletionSink, DagRunner, ExternalBackend, ExternalSubmission, SubprocessBackend,
    SubprocessConfig, SubprocessRequest, SubprocessResponse,
    run_subprocess_multiplexed_worker_loop, run_subprocess_worker_loop,
    run_subprocess_worker_loop_with_limit,
};
use shardag_graph::{DagBuilder, DeviceClass, ExternalSubmitRequest, TaskId};
use shardag_plan::CompiledDag;

fn write_ready_atomic(path: &std::path::Path, content: &str) {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp-{}-{seq}", std::process::id()));
    let _ = std::fs::write(&tmp, content);
    let _ = std::fs::rename(&tmp, path);
}

fn write_ready_env(var: &str, content: &str) {
    if let Some(path) = std::env::var_os(var) {
        write_ready_atomic(std::path::Path::new(&path), content);
    }
}

struct TempFileGuard(std::path::PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn worker_main() {
    if std::env::var_os("SHARDAG_SUBPROC_MUX").is_some() {
        let concurrency = std::env::var("SHARDAG_SUBPROC_MUX")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        let pid = std::process::id();
        let pid_s = pid.to_string();
        let res = run_subprocess_multiplexed_worker_loop(
            concurrency,
            move |req: &[u8], cancel: &AtomicBool| match req {
                b"pid" => Ok(pid.to_le_bytes().to_vec()),
                b"fast" => Ok(format!("fast:{pid}").into_bytes()),
                b"coop_slow" => {
                    write_ready_env("SHARDAG_SUBPROC_READY_FILE", &pid_s);
                    while !cancel.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err("cancelled cooperatively".to_string())
                }
                b"coop_delayed" => {
                    write_ready_env("SHARDAG_SUBPROC_READY_FILE", &pid_s);
                    while !cancel.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    std::thread::sleep(Duration::from_millis(30));
                    Ok(b"OLD".to_vec())
                }
                b"spin_ready" => {
                    write_ready_env("SHARDAG_SUBPROC_READY_FILE", &pid_s);
                    loop {
                        std::hint::spin_loop();
                    }
                }
                b"wait_sibling" => {
                    write_ready_env("SHARDAG_SUBPROC_SIBLING_READY", &pid_s);
                    while !cancel.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err("sibling cancelled".to_string())
                }
                other => Ok(other.to_vec()),
            },
        );
        res.expect("multiplexed subprocess worker loop");
        return;
    }
    let handler = |req: &[u8]| match req {
        b"spin" => loop {
            std::hint::spin_loop();
        },
        b"spin_ready" => {
            write_ready_env("SHARDAG_SUBPROC_READY_FILE", "ready");
            loop {
                std::hint::spin_loop();
            }
        }
        b"grandchild" => {
            // Spawn a grandchild inheriting stdout so only process-group killpg releases EOF.
            let _ = std::process::Command::new("sleep")
                .arg("60")
                .stdout(std::process::Stdio::inherit())
                .spawn();
            write_ready_env("SHARDAG_SUBPROC_READY_FILE", "grandchild_ready");
            loop {
                std::hint::spin_loop();
            }
        }
        b"err" => Err("child rejected input".to_string()),
        b"!" => Err("overflow".to_string()),
        b"big_err" => Err("E".repeat(64)),
        b"panic" => panic!("boom in child handler with a message longer than sixteen bytes"),
        b"crash" => std::process::exit(2),
        other => Ok(other.to_vec()),
    };
    let res = match std::env::var("SHARDAG_SUBPROC_MAX_FRAME")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(limit) => run_subprocess_worker_loop_with_limit(limit, handler),
        None => run_subprocess_worker_loop(handler),
    };
    res.expect("subprocess worker loop");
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
    let ready_file = unique_temp_path("hard-cancel");
    let _guard = TempFileGuard(ready_file.clone());
    let exe = std::env::current_exe().expect("current_exe");
    let be = SubprocessBackend::new(
        SubprocessConfig::new(exe)
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_env(
                "SHARDAG_SUBPROC_READY_FILE",
                ready_file.to_string_lossy().into_owned(),
            )
            .with_workers(1)
            .with_queue_capacity(4),
    )
    .expect("SubprocessBackend::new");
    let (tx_done, rx_done) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 99_001,
            generation: 1,
            task: TaskId::new(0),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"spin_ready".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx_done.send(r);
        }),
    )
    .expect("submit spin");
    let _ = wait_for_file(&ready_file);
    be.cancel(99_001);

    // Verify backend respawns cleanly right after cancel() and cancelled sink stayed silent.
    let ok = be
        .call_bytes(b"post-cancel".to_vec(), Duration::from_secs(5))
        .expect("post cancel");
    assert_eq!(ok, b"post-cancel");
    assert!(
        rx_done.try_recv().is_err(),
        "cancelled request must not invoke completion sink"
    );

    // Queue a spin and a follower, then shut down; both fail with external_shutdown.
    let (tx1, rx1) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 99_002,
            generation: 1,
            task: TaskId::new(0),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"spin_ready".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx1.send(r);
        }),
    )
    .expect("submit active spin");
    let _ = wait_for_file(&ready_file);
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
    let r1 = rx1
        .recv_timeout(Duration::from_secs(2))
        .expect("active shutdown completion");
    assert_eq!(
        r1.outcome
            .expect_err("active should fail on shutdown")
            .code(),
        Some("external_shutdown")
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
    let ready_fifo = unique_temp_path("fifo-ready");
    let _guard_fifo = TempFileGuard(ready_fifo.clone());
    let exe = std::env::current_exe().unwrap();
    let be = SubprocessBackend::new(
        SubprocessConfig::new(exe.clone())
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_env(
                "SHARDAG_SUBPROC_READY_FILE",
                ready_fifo.to_string_lossy().into_owned(),
            )
            .with_workers(1)
            .with_queue_capacity(4),
    )
    .unwrap();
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
            payload: Arc::new(SubprocessRequest::new(b"spin_ready".to_vec())),
            deadline: None,
        },
        CompletionSink::new(|_| {}),
    )
    .unwrap();
    let _ = wait_for_file(&ready_fifo);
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
            let _ = tx_b.send((42u64, r.generation, Vec::new()));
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
            let bytes = r
                .outcome
                .unwrap()
                .into_parts()
                .0
                .unwrap()
                .downcast::<SubprocessResponse>()
                .unwrap()
                .bytes
                .clone();
            let _ = tx_c.send((43u64, r.generation, bytes));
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
            let bytes = r
                .outcome
                .unwrap()
                .into_parts()
                .0
                .unwrap()
                .downcast::<SubprocessResponse>()
                .unwrap()
                .bytes
                .clone();
            let _ = tx_d.send((42u64, r.generation, bytes));
        }),
    )
    .unwrap();
    be.cancel(100);
    let first = order_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let second = order_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(
        first,
        (43, 1, b"B".to_vec()),
        "43 must execute before reused 42"
    );
    assert_eq!(second, (42, 2, b"C".to_vec()));
    be.shutdown();

    // 2. respawn == false kills worker on cancel and rejects subsequent work with external_subprocess_dead.
    let ready_no_respawn = unique_temp_path("no-respawn");
    let _guard_nr = TempFileGuard(ready_no_respawn.clone());
    let no_respawn = SubprocessBackend::new(
        SubprocessConfig::new(exe.clone())
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_env(
                "SHARDAG_SUBPROC_READY_FILE",
                ready_no_respawn.to_string_lossy().into_owned(),
            )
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
                payload: Arc::new(SubprocessRequest::new(b"spin_ready".to_vec())),
                deadline: None,
            },
            CompletionSink::new(|_| {}),
        )
        .unwrap();
    let _ = wait_for_file(&ready_no_respawn);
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
        let ready_gp = unique_temp_path("grandchild");
        let _guard_gp = TempFileGuard(ready_gp.clone());
        let gp_be = SubprocessBackend::new(
            SubprocessConfig::new(exe)
                .with_env("SHARDAG_SUBPROC_WORKER", "1")
                .with_env(
                    "SHARDAG_SUBPROC_READY_FILE",
                    ready_gp.to_string_lossy().into_owned(),
                )
                .with_workers(1)
                .with_queue_capacity(4),
        )
        .unwrap();
        let (tx_gp, _rx_gp) = std::sync::mpsc::channel();
        gp_be
            .submit(
                ExternalSubmission {
                    request_id: 300,
                    generation: 1,
                    task: TaskId::new(0),
                    class: DeviceClass::Custom(1),
                    payload: Arc::new(SubprocessRequest::new(b"grandchild".to_vec())),
                    deadline: None,
                },
                CompletionSink::new(move |r| {
                    let _ = tx_gp.send(r);
                }),
            )
            .unwrap();
        let _ = wait_for_file(&ready_gp);
        let started = Instant::now();
        gp_be.cancel(300);
        gp_be.shutdown();
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "process-group killpg did not terminate grandchild promptly: {:?}",
            started.elapsed()
        );
    }
}

fn test_small_max_frame_bytes_and_expired_queue_eviction() {
    let exe = std::env::current_exe().unwrap();
    // 1. Small max_frame_bytes (16): oversized error/panic response is truncated
    //    to <= 16 bytes without killing the healthy child worker.
    let small = SubprocessBackend::new(
        SubprocessConfig::new(exe)
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_env("SHARDAG_SUBPROC_MAX_FRAME", "16")
            .with_workers(1)
            .with_max_frame_bytes(16),
    )
    .expect("small frame backend");
    let big_err = small
        .call_bytes(b"big_err".to_vec(), Duration::from_secs(5))
        .expect_err("oversized err");
    assert_eq!(big_err.code(), Some("external_subprocess_error"));
    assert!(!big_err.message.is_empty() && big_err.message.len() <= 16);
    assert!(big_err.message.starts_with("response frame "));

    let panic_err = small
        .call_bytes(b"panic".to_vec(), Duration::from_secs(5))
        .expect_err("oversized panic");
    assert_eq!(panic_err.code(), Some("external_subprocess_error"));
    assert!(!panic_err.message.is_empty() && panic_err.message.len() <= 16);
    assert!(panic_err.message.starts_with("response frame "));

    let ok = small
        .call_bytes(b"ok".to_vec(), Duration::from_secs(5))
        .expect("child stayed healthy");
    assert_eq!(ok, b"ok");
    small.shutdown();

    // 2. Reject max_frame_bytes > u32::MAX on 64-bit targets.
    #[cfg(target_pointer_width = "64")]
    {
        let too_big = SubprocessConfig::new(std::env::current_exe().unwrap())
            .with_max_frame_bytes((u32::MAX as usize) + 1);
        assert!(SubprocessBackend::new(too_big).is_err());
    }

    // 3. Expired queued request is evicted when queue_capacity == 1 and worker is busy.
    let ready_file = unique_temp_path("ready");
    let _guard_q = TempFileGuard(ready_file.clone());
    let exe = std::env::current_exe().unwrap();
    let be = SubprocessBackend::new(
        SubprocessConfig::new(exe)
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_env(
                "SHARDAG_SUBPROC_READY_FILE",
                ready_file.to_string_lossy().into_owned(),
            )
            .with_workers(1)
            .with_queue_capacity(1),
    )
    .expect("ready-file backend");
    be.submit(
        ExternalSubmission {
            request_id: 700,
            generation: 1,
            task: TaskId::new(0),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"spin_ready".to_vec())),
            deadline: None,
        },
        CompletionSink::new(|_| {}),
    )
    .unwrap();
    // Deterministic barrier: wait until child is actively running 700 (queue is empty).
    let _ = wait_for_file(&ready_file);
    let (tx_exp, rx_exp) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 701,
            generation: 1,
            task: TaskId::new(1),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"q1".to_vec())),
            deadline: Some(Instant::now() + Duration::from_millis(40)),
        },
        CompletionSink::new(move |r| {
            let _ = tx_exp.send(r);
        }),
    )
    .unwrap();
    let exp_res = rx_exp
        .recv_timeout(Duration::from_secs(2))
        .expect("reaper must expire queued request while worker is blocked");
    assert_eq!(
        exp_res.outcome.expect_err("expired").code(),
        Some("external_timeout")
    );
    assert!(
        exp_res.started_at.is_none(),
        "expired queued request must report started_at == None"
    );
    let (tx_next, rx_next) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 702,
            generation: 1,
            task: TaskId::new(2),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"q2".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx_next.send(r);
        }),
    )
    .expect("fresh submit succeeds after expired queued eviction");
    be.cancel(700);
    assert!(
        rx_next
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .outcome
            .is_ok()
    );
    be.shutdown();
}

fn unique_temp_path(tag: &str) -> std::path::PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "shardag-subproc-{tag}-{}-{seq}-{:?}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

fn wait_for_file(path: &std::path::Path) -> String {
    let end = Instant::now() + Duration::from_secs(5);
    loop {
        if let Ok(content) = std::fs::read_to_string(path)
            && !content.trim().is_empty()
        {
            let _ = std::fs::remove_file(path);
            return content;
        }
        assert!(
            Instant::now() < end,
            "ready file did not appear with content: {}",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn parse_pid_bytes(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().expect("4-byte pid"))
}

fn test_multiplexed_out_of_order_and_cooperative_cancel_and_timeout() {
    let ready_file = unique_temp_path("mux-coop");
    let _guard = TempFileGuard(ready_file.clone());
    let _ = std::fs::remove_file(&ready_file);
    let exe = std::env::current_exe().unwrap();
    let be = SubprocessBackend::new(
        SubprocessConfig::new(exe)
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_env("SHARDAG_SUBPROC_MUX", "4")
            .with_env(
                "SHARDAG_SUBPROC_READY_FILE",
                ready_file.to_string_lossy().into_owned(),
            )
            .with_workers(1)
            .with_queue_capacity(8)
            .with_max_inflight_per_process(4)
            .with_cancel_grace(Duration::from_millis(500)),
    )
    .expect("mux backend");

    let initial_pid = parse_pid_bytes(
        &be.call_bytes(b"pid".to_vec(), Duration::from_secs(5))
            .unwrap(),
    );

    // 1. Out-of-order completion + cooperative cancel preserves the same child PID.
    let (tx_slow, rx_slow) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 5001,
            generation: 1,
            task: TaskId::new(0),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"coop_slow".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx_slow.send(r);
        }),
    )
    .unwrap();
    let slow_pid: u32 = wait_for_file(&ready_file).parse().expect("pid");
    assert_eq!(slow_pid, initial_pid);

    let fast_resp = be
        .call_bytes(b"fast".to_vec(), Duration::from_secs(5))
        .expect("fast must complete out of order while coop_slow is running");
    assert_eq!(fast_resp, format!("fast:{initial_pid}").into_bytes());
    assert!(
        rx_slow.try_recv().is_err(),
        "coop_slow must still be running"
    );

    be.cancel(5001);
    let after_cancel_pid = parse_pid_bytes(
        &be.call_bytes(b"pid".to_vec(), Duration::from_secs(5))
            .unwrap(),
    );
    assert_eq!(
        after_cancel_pid, initial_pid,
        "cooperative cancel must not SIGKILL or respawn the child"
    );
    let drain_end = Instant::now() + Duration::from_secs(1);
    while be.pending() != 0 && Instant::now() < drain_end {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(be.pending(), 0);
    let after_drain_pid = parse_pid_bytes(
        &be.call_bytes(b"pid".to_vec(), Duration::from_secs(5))
            .unwrap(),
    );
    assert_eq!(
        after_drain_pid, initial_pid,
        "cooperative cancel must keep the same child PID after draining"
    );

    // 2. Cooperative timeout on slow request leaves sibling and child PID healthy.
    let _guard_to = TempFileGuard(ready_file.clone());
    let (tx_to, rx_to) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 5002,
            generation: 1,
            task: TaskId::new(1),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"coop_slow".to_vec())),
            deadline: Some(Instant::now() + Duration::from_millis(250)),
        },
        CompletionSink::new(move |r| {
            let _ = tx_to.send(r);
        }),
    )
    .unwrap();
    let _ = wait_for_file(&ready_file);
    let fast_during_to = be
        .call_bytes(b"fast".to_vec(), Duration::from_secs(5))
        .expect("sibling fast succeeds");
    assert_eq!(fast_during_to, format!("fast:{initial_pid}").into_bytes());
    let to_res = rx_to
        .recv_timeout(Duration::from_secs(2))
        .expect("timeout completion");
    assert_eq!(
        to_res.outcome.expect_err("must time out").code(),
        Some("external_timeout")
    );
    let after_to_pid = parse_pid_bytes(
        &be.call_bytes(b"pid".to_vec(), Duration::from_secs(5))
            .unwrap(),
    );
    assert_eq!(
        after_to_pid, initial_pid,
        "cooperative timeout must not kill or respawn the child"
    );
    assert_eq!(be.pending(), 0);
    be.shutdown();
}

fn test_multiplexed_cancel_grace_escalation_and_zero_grace() {
    let ready_file = unique_temp_path("mux-esc");
    let sib_file = unique_temp_path("mux-sib");
    let _guard_r = TempFileGuard(ready_file.clone());
    let _guard_s = TempFileGuard(sib_file.clone());
    let _ = std::fs::remove_file(&ready_file);
    let _ = std::fs::remove_file(&sib_file);
    let exe = std::env::current_exe().unwrap();
    let be = SubprocessBackend::new(
        SubprocessConfig::new(exe.clone())
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_env("SHARDAG_SUBPROC_MUX", "2")
            .with_env(
                "SHARDAG_SUBPROC_READY_FILE",
                ready_file.to_string_lossy().into_owned(),
            )
            .with_env(
                "SHARDAG_SUBPROC_SIBLING_READY",
                sib_file.to_string_lossy().into_owned(),
            )
            .with_workers(1)
            .with_queue_capacity(8)
            .with_max_inflight_per_process(2)
            .with_cancel_grace(Duration::from_millis(60)),
    )
    .expect("mux escalation backend");

    let initial_pid = parse_pid_bytes(
        &be.call_bytes(b"pid".to_vec(), Duration::from_secs(5))
            .unwrap(),
    );
    let (tx_sib, rx_sib) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 6001,
            generation: 1,
            task: TaskId::new(0),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"spin_ready".to_vec())),
            deadline: None,
        },
        CompletionSink::new(|_| {}),
    )
    .unwrap();
    be.submit(
        ExternalSubmission {
            request_id: 6002,
            generation: 1,
            task: TaskId::new(1),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"wait_sibling".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx_sib.send(r);
        }),
    )
    .unwrap();
    let _ = wait_for_file(&ready_file);
    let _ = wait_for_file(&sib_file);

    let esc_start = Instant::now();
    be.cancel(6001);
    let sib_res = rx_sib
        .recv_timeout(Duration::from_secs(2))
        .expect("sibling must fail once uncooperative spin triggers SIGKILL");
    assert_eq!(
        sib_res.outcome.expect_err("sibling crashed").code(),
        Some("external_subprocess_crashed")
    );
    assert!(
        esc_start.elapsed() < Duration::from_secs(2),
        "cancel_grace escalation took too long: {:?}",
        esc_start.elapsed()
    );
    let new_pid = parse_pid_bytes(
        &be.call_bytes(b"pid".to_vec(), Duration::from_secs(5))
            .unwrap(),
    );
    assert_ne!(
        new_pid, initial_pid,
        "uncooperative spin must trigger SIGKILL and respawn a new child PID"
    );
    be.shutdown();

    // cancel_grace == Duration::ZERO kills immediately without waiting for grace.
    let zero_be = SubprocessBackend::new(
        SubprocessConfig::new(exe)
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_env("SHARDAG_SUBPROC_MUX", "2")
            .with_workers(1)
            .with_max_inflight_per_process(2)
            .with_cancel_grace(Duration::ZERO),
    )
    .expect("zero grace backend");
    let pid0 = parse_pid_bytes(
        &zero_be
            .call_bytes(b"pid".to_vec(), Duration::from_secs(5))
            .unwrap(),
    );
    let err = zero_be
        .call_bytes(b"coop_slow".to_vec(), Duration::from_millis(200))
        .expect_err("zero grace must hard timeout");
    assert_eq!(err.code(), Some("external_timeout"));
    let pid1 = parse_pid_bytes(
        &zero_be
            .call_bytes(b"pid".to_vec(), Duration::from_secs(5))
            .unwrap(),
    );
    assert_ne!(pid1, pid0, "cancel_grace == 0 must SIGKILL immediately");
    zero_be.shutdown();
}

fn test_multiplexed_cancel_reuse_request_id_no_stale_collision() {
    let ready_file = unique_temp_path("mux-reuse");
    let _guard = TempFileGuard(ready_file.clone());
    let _ = std::fs::remove_file(&ready_file);
    let exe = std::env::current_exe().unwrap();
    let be = SubprocessBackend::new(
        SubprocessConfig::new(exe)
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_env("SHARDAG_SUBPROC_MUX", "2")
            .with_env(
                "SHARDAG_SUBPROC_READY_FILE",
                ready_file.to_string_lossy().into_owned(),
            )
            .with_workers(1)
            .with_max_inflight_per_process(2)
            .with_cancel_grace(Duration::from_millis(500)),
    )
    .expect("mux reuse backend");

    let (tx_old, rx_old) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 777,
            generation: 1,
            task: TaskId::new(0),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"coop_delayed".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx_old.send(r);
        }),
    )
    .unwrap();
    let _ = wait_for_file(&ready_file);
    be.cancel(777);

    let (tx_new, rx_new) = std::sync::mpsc::channel();
    be.submit(
        ExternalSubmission {
            request_id: 777,
            generation: 2,
            task: TaskId::new(1),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"NEW".to_vec())),
            deadline: None,
        },
        CompletionSink::new(move |r| {
            let _ = tx_new.send(r);
        }),
    )
    .unwrap();
    let new_res = rx_new
        .recv_timeout(Duration::from_secs(5))
        .expect("reused request_id response");
    assert_eq!(new_res.generation, 2);
    let resp = new_res
        .outcome
        .expect("new ok")
        .into_parts()
        .0
        .unwrap()
        .downcast::<SubprocessResponse>()
        .unwrap();
    assert_eq!(resp.bytes, b"NEW");
    // Give the cancelled old request time to emit its delayed response; it must be dropped.
    let drain_end = Instant::now() + Duration::from_secs(1);
    while be.pending() != 0 && Instant::now() < drain_end {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(be.pending(), 0);
    assert!(
        rx_old.try_recv().is_err(),
        "stale cancelled response must never invoke old sink"
    );
    be.shutdown();
}

fn test_config_validation_max_inflight_zero() {
    let cfg =
        SubprocessConfig::new(std::env::current_exe().unwrap()).with_max_inflight_per_process(0);
    assert!(SubprocessBackend::new(cfg).is_err());
}

fn test_multi_worker_one_byte_frame_and_infinite_grace_overflow() {
    // 1. workers = 2 runs concurrently without deadlock or lost wakeups.
    let multi = Arc::new(backend(2, 8));
    let mut threads = Vec::new();
    for i in 0..8u8 {
        let m = Arc::clone(&multi);
        threads.push(std::thread::spawn(move || {
            let msg = vec![i; 4];
            let got = m.call_bytes(msg.clone(), Duration::from_secs(5)).unwrap();
            assert_eq!(got, msg);
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(multi.pending(), 0);
    multi.shutdown();

    // 2. max_frame_bytes == 1 truncates error cleanly to 1 byte without breaking the worker.
    let exe = std::env::current_exe().unwrap();
    let one = SubprocessBackend::new(
        SubprocessConfig::new(exe.clone())
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_env("SHARDAG_SUBPROC_MAX_FRAME", "1")
            .with_workers(1)
            .with_max_frame_bytes(1),
    )
    .expect("1-byte frame backend");
    let err = one
        .call_bytes(b"!".to_vec(), Duration::from_secs(5))
        .expect_err("1-byte truncated err");
    assert_eq!(err.code(), Some("external_subprocess_error"));
    assert_eq!(err.message, "r");
    assert_eq!(
        one.call_bytes(b"x".to_vec(), Duration::from_secs(5))
            .expect("1-byte echo after truncated err"),
        b"x"
    );
    one.shutdown();

    // 3. Duration::MAX cancel_grace handles checked_add overflow cleanly without duplicate cancel/panic.
    let ready = unique_temp_path("inf-grace");
    let _guard = TempFileGuard(ready.clone());
    let inf = SubprocessBackend::new(
        SubprocessConfig::new(exe)
            .with_env("SHARDAG_SUBPROC_WORKER", "1")
            .with_env("SHARDAG_SUBPROC_MUX", "2")
            .with_env(
                "SHARDAG_SUBPROC_READY_FILE",
                ready.to_string_lossy().into_owned(),
            )
            .with_workers(1)
            .with_max_inflight_per_process(2)
            .with_cancel_grace(Duration::MAX),
    )
    .expect("inf grace backend");
    let initial_pid = parse_pid_bytes(
        &inf.call_bytes(b"pid".to_vec(), Duration::from_secs(5))
            .unwrap(),
    );
    let (tx, rx) = std::sync::mpsc::channel();
    inf.submit(
        ExternalSubmission {
            request_id: 888,
            generation: 1,
            task: TaskId::new(0),
            class: DeviceClass::Custom(1),
            payload: Arc::new(SubprocessRequest::new(b"coop_slow".to_vec())),
            deadline: Some(Instant::now() + Duration::from_millis(200)),
        },
        CompletionSink::new(move |r| {
            let _ = tx.send(r);
        }),
    )
    .unwrap();
    let _ = wait_for_file(&ready);
    // Timeout triggers cooperative cancel with Duration::MAX grace (checked_add == None).
    let res = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("cooperative timeout with Duration::MAX grace");
    assert_eq!(
        res.outcome.expect_err("timeout").code(),
        Some("external_timeout")
    );
    let after_pid = parse_pid_bytes(
        &inf.call_bytes(b"pid".to_vec(), Duration::from_secs(5))
            .unwrap(),
    );
    assert_eq!(after_pid, initial_pid);
    inf.shutdown();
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
    test_small_max_frame_bytes_and_expired_queue_eviction();
    test_multiplexed_out_of_order_and_cooperative_cancel_and_timeout();
    test_multiplexed_cancel_grace_escalation_and_zero_grace();
    test_multiplexed_cancel_reuse_request_id_no_stale_collision();
    test_config_validation_max_inflight_zero();
    test_multi_worker_one_byte_frame_and_infinite_grace_overflow();
    println!("subprocess_preempt: all 11 tests passed");
}
