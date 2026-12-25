//! Integrated heterogeneous external-node tests on `DagRunner` (zero sleeps).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use shardag_exec::{
    CompiledGraph, DagRunner, ExternalResult, ExternalRouter, GraphEnv, ManualExternalBackend,
    RunError, RunOptions, ThreadedExternalBackend,
};
use shardag_graph::{
    DagBuilder, DagRegistry, DeviceClass, ExternalOp, ExternalSubmitRequest, TaskError,
    TaskOutputs, TypedOutput, output,
};
use shardag_plan::{CompileRegistryExt, CompiledDag};

#[derive(Default)]
struct Log {
    entries: Mutex<Vec<&'static str>>,
    cv: Condvar,
}

impl Log {
    fn push(&self, entry: &'static str) {
        self.entries.lock().unwrap().push(entry);
        self.cv.notify_all();
    }

    fn contains(&self, entry: &str) -> bool {
        self.entries.lock().unwrap().contains(&entry)
    }

    fn wait_for(&self, entry: &str, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self.entries.lock().unwrap();
        while !guard.contains(&entry) {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, _) = self.cv.wait_timeout(guard, deadline - now).unwrap();
            guard = next;
        }
        true
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GpuBuffer {
    label: String,
    values: Vec<i32>,
}

struct LeaseBuffer {
    payload: u32,
    drops: Arc<AtomicUsize>,
}

impl Drop for LeaseBuffer {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

/// 1. External wait releases CPU worker (`workers = 1`): unrelated CPU branch
///    runs to completion while the external node is awaiting completion.
#[test]
fn external_wait_releases_single_cpu_worker() {
    let log = Arc::new(Log::default());
    let mut b = DagBuilder::new();

    let submit_log = Arc::clone(&log);
    let submit = b.add("cpu.submit", move |_| {
        submit_log.push("submit");
        Ok(output(7u32))
    });

    let gpu = b.add_external(
        "gpu.wait",
        DeviceClass::Gpu,
        &[submit],
        Arc::new(move |ctx| {
            let seed = *ctx.get::<u32>(submit)?;
            Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(seed)))
        }),
    );

    let apply_log = Arc::clone(&log);
    let apply = b.add_with_deps("cpu.apply", &[gpu], move |ctx| {
        let val = *ctx.get::<u32>(gpu)?;
        apply_log.push("apply");
        Ok(output(val + 1))
    });

    let other_log = Arc::clone(&log);
    let other = b.add("cpu.other", move |_| {
        other_log.push("other");
        Ok(output(99u32))
    });

    let compiled = CompiledDag::compile(&b.build().unwrap());
    let backend = Arc::new(ManualExternalBackend::new());
    let runner = Arc::new(DagRunner::new(1).unwrap());
    runner.attach_external_backend(DeviceClass::Gpu, backend.clone());

    let run = {
        let runner = Arc::clone(&runner);
        thread::spawn(move || runner.run_compiled(&compiled))
    };

    let reqs = backend.wait_for_submissions(1, Duration::from_secs(2));
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].class, DeviceClass::Gpu);
    assert_eq!(*reqs[0].payload.downcast_ref::<u32>().unwrap(), 7);
    assert!(log.wait_for("submit", Duration::from_secs(2)));
    assert!(
        log.wait_for("other", Duration::from_secs(2)),
        "single CPU worker must run unrelated ready CPU node while GPU waits"
    );
    assert!(!log.contains("apply"));

    assert!(backend.complete(reqs[0].request_id, Ok(output(20u32))));
    let report = run.join().unwrap().unwrap();
    assert_eq!(*report.get::<u32>(apply).unwrap(), 21);
    assert_eq!(*report.get::<u32>(other).unwrap(), 99);
    assert!(log.contains("apply"));
}

/// 2. Interleaved chain CPU0 -> GPU1 -> CPU2 -> IO3 -> CPU4 with typed outputs.
#[test]
fn interleaved_chain_preserves_typed_outputs() {
    let mut b = DagBuilder::new();
    let cpu0 = b.add("cpu0", |_| Ok(output("seed".to_string())));
    let gpu1 = b.add_external(
        "gpu1",
        DeviceClass::Gpu,
        &[cpu0],
        Arc::new(move |ctx| {
            let s = ctx.get::<String>(cpu0)?;
            Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, s))
        }),
    );
    let cpu2 = b.add_with_deps("cpu2", &[gpu1], move |ctx| {
        let buf = ctx.get::<GpuBuffer>(gpu1)?;
        Ok(output(format!("{}:{}", buf.label, buf.values.len())))
    });
    let io3 = b.add_external(
        "io3",
        DeviceClass::DiskIo,
        &[cpu2],
        Arc::new(move |ctx| {
            let tag = ctx.get::<String>(cpu2)?;
            Ok(ExternalSubmitRequest::new(DeviceClass::DiskIo, tag))
        }),
    );
    let cpu4 = b.add_with_deps("cpu4", &[io3], move |ctx| {
        let final_buf = ctx.get::<GpuBuffer>(io3)?;
        Ok(output(final_buf.as_ref().clone()))
    });

    let compiled = CompiledDag::compile(&b.build().unwrap());
    let gpu_backend = Arc::new(ManualExternalBackend::new());
    let io_backend = Arc::new(ManualExternalBackend::new());
    let runner = Arc::new(DagRunner::new(2).unwrap());
    let mut router = ExternalRouter::new();
    router.register(DeviceClass::Gpu, gpu_backend.clone());
    router.register(DeviceClass::DiskIo, io_backend.clone());
    runner.attach_external_router(Arc::new(router));

    let run = {
        let runner = Arc::clone(&runner);
        thread::spawn(move || runner.run_compiled(&compiled))
    };

    let gpu_reqs = gpu_backend.wait_for_submissions(1, Duration::from_secs(2));
    assert_eq!(gpu_reqs.len(), 1);
    assert_eq!(gpu_reqs[0].task, gpu1);
    assert_eq!(
        gpu_reqs[0].payload.downcast_ref::<String>().unwrap(),
        "seed"
    );
    assert!(gpu_backend.complete(
        gpu_reqs[0].request_id,
        Ok(output(GpuBuffer {
            label: "gpu-out".to_string(),
            values: vec![1, 2, 3],
        }))
    ));

    let io_reqs = io_backend.wait_for_submissions(1, Duration::from_secs(2));
    assert_eq!(io_reqs.len(), 1);
    assert_eq!(io_reqs[0].task, io3);
    assert_eq!(
        io_reqs[0].payload.downcast_ref::<String>().unwrap(),
        "gpu-out:3"
    );
    assert!(io_backend.complete(
        io_reqs[0].request_id,
        Ok(output(GpuBuffer {
            label: "io-final".to_string(),
            values: vec![10, 20],
        }))
    ));

    let report = run.join().unwrap().unwrap();
    assert_eq!(
        *report.get::<GpuBuffer>(cpu4).unwrap(),
        GpuBuffer {
            label: "io-final".to_string(),
            values: vec![10, 20],
        }
    );
}

/// 3. Out-of-order completions produce deterministic outputs.
#[test]
fn out_of_order_completions_keep_deterministic_outputs() {
    let mut b = DagBuilder::new();
    let a = b.add_external(
        "a.gpu",
        DeviceClass::Gpu,
        &[],
        Arc::new(|_| Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new("A")))),
    );
    let c = b.add_external(
        "c.gpu",
        DeviceClass::Gpu,
        &[],
        Arc::new(|_| Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new("C")))),
    );
    let join = b.add_with_deps("join", &[a, c], move |ctx| {
        Ok(output(format!(
            "{}|{}",
            ctx.get::<String>(a)?,
            ctx.get::<String>(c)?
        )))
    });

    let compiled = CompiledDag::compile(&b.build().unwrap());
    let backend = Arc::new(ManualExternalBackend::new());
    let runner = Arc::new(DagRunner::new(2).unwrap());
    runner.attach_external_backend(DeviceClass::Gpu, backend.clone());

    let run = {
        let runner = Arc::clone(&runner);
        thread::spawn(move || runner.run_compiled(&compiled))
    };

    let reqs = backend.wait_for_submissions(2, Duration::from_secs(2));
    assert_eq!(reqs.len(), 2);
    let req_a = reqs.iter().find(|r| r.task == a).unwrap();
    let req_c = reqs.iter().find(|r| r.task == c).unwrap();

    // Complete C before A.
    assert!(backend.complete(req_c.request_id, Ok(output("second".to_string()))));
    assert!(backend.complete(req_a.request_id, Ok(output("first".to_string()))));

    let report = run.join().unwrap().unwrap();
    assert_eq!(&*report.get::<String>(join).unwrap(), "first|second");
}

/// 4. DeviceClass routing sends Gpu and DiskIo to distinct backends.
#[test]
fn device_class_routing_hits_distinct_backends() {
    let mut b = DagBuilder::new();
    let gpu = b.add_external(
        "gpu",
        DeviceClass::Gpu,
        &[],
        Arc::new(|_| Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(1u8)))),
    );
    let disk = b.add_external(
        "disk",
        DeviceClass::DiskIo,
        &[],
        Arc::new(|_| {
            Ok(ExternalSubmitRequest::new(
                DeviceClass::DiskIo,
                Arc::new(2u8),
            ))
        }),
    );

    let compiled = CompiledDag::compile(&b.build().unwrap());
    let gpu_backend = Arc::new(ManualExternalBackend::new());
    let disk_backend = Arc::new(ManualExternalBackend::new());
    let runner = Arc::new(DagRunner::new(2).unwrap());
    runner.attach_external_backend(DeviceClass::Gpu, gpu_backend.clone());
    runner.attach_external_backend(DeviceClass::DiskIo, disk_backend.clone());

    let run = {
        let runner = Arc::clone(&runner);
        thread::spawn(move || runner.run_compiled(&compiled))
    };

    let gpu_reqs = gpu_backend.wait_for_submissions(1, Duration::from_secs(2));
    let disk_reqs = disk_backend.wait_for_submissions(1, Duration::from_secs(2));
    assert_eq!(gpu_reqs.len(), 1);
    assert_eq!(disk_reqs.len(), 1);
    assert_eq!(gpu_reqs[0].task, gpu);
    assert_eq!(disk_reqs[0].task, disk);

    assert!(gpu_backend.complete(gpu_reqs[0].request_id, Ok(output("g".to_string()))));
    assert!(disk_backend.complete(disk_reqs[0].request_id, Ok(output("d".to_string()))));

    let report = run.join().unwrap().unwrap();
    assert_eq!(&*report.get::<String>(gpu).unwrap(), "g");
    assert_eq!(&*report.get::<String>(disk).unwrap(), "d");
}

/// 5. Stale / mismatched-generation / duplicate completions are safely ignored.
#[test]
fn stale_and_duplicate_completions_are_dropped_safely() {
    let mut b = DagBuilder::new();
    let ext = b.add_external(
        "ext",
        DeviceClass::Gpu,
        &[],
        Arc::new(|_| Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(0u32)))),
    );
    let consumer = b.add_with_deps("consumer", &[ext], move |ctx| {
        Ok(output(*ctx.get::<u32>(ext)?))
    });

    let compiled = CompiledDag::compile(&b.build().unwrap());
    let backend = Arc::new(ManualExternalBackend::new());
    let runner = Arc::new(DagRunner::new(1).unwrap());
    runner.attach_external_backend(DeviceClass::Gpu, backend.clone());

    let run = {
        let runner = Arc::clone(&runner);
        thread::spawn(move || runner.run_compiled(&compiled))
    };

    let reqs = backend.wait_for_submissions(1, Duration::from_secs(2));
    let req = &reqs[0];

    // Wrong generation must be dropped (task remains pending).
    assert!(backend.complete_raw(ExternalResult {
        request_id: req.request_id,
        generation: req.generation + 99,
        outcome: Ok(output(999u32)),
        started_at: None,
        completed_at: Instant::now(),
    }));
    // Valid completion wins.
    assert!(backend.complete(req.request_id, Ok(output(42u32))));
    // Duplicate completion after completion must be silently ignored.
    assert!(backend.complete_raw(ExternalResult {
        request_id: req.request_id,
        generation: req.generation,
        outcome: Err(TaskError::new("late duplicate failure")),
        started_at: None,
        completed_at: Instant::now(),
    }));

    let report = run.join().unwrap().unwrap();
    assert_eq!(*report.get::<u32>(consumer).unwrap(), 42);
}

/// 6. Deadline timeout cancels request and fails with `external_timeout` under
///    both `AbortRun` and `BranchSkip`.
#[test]
fn deadline_timeout_cancels_request_for_abort_and_branch_skip() {
    // Case A: AbortRun
    {
        let mut b = DagBuilder::new();
        let ext = b.add_external(
            "slow_gpu",
            DeviceClass::Gpu,
            &[],
            Arc::new(|_| {
                Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(1u32))
                    .with_deadline(Duration::from_millis(40)))
            }),
        );
        let compiled = CompiledDag::compile(&b.build().unwrap());
        let backend = Arc::new(ManualExternalBackend::new());
        let runner = DagRunner::new(1).unwrap();
        runner.attach_external_backend(DeviceClass::Gpu, backend.clone());

        let err = runner.run_compiled(&compiled).unwrap_err();
        match err {
            RunError::TaskFailed { failure, .. } => {
                assert_eq!(failure.task(), ext);
                assert_eq!(failure.code(), Some("external_timeout"));
            }
            other => panic!("expected TaskFailed timeout, got {other:?}"),
        }
        assert_eq!(backend.cancelled_ids().len(), 1);
    }

    // Case B: BranchSkip
    {
        let mut b = DagBuilder::new();
        let ext = b.add_external(
            "slow_gpu",
            DeviceClass::Gpu,
            &[],
            Arc::new(|_| {
                Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(1u32))
                    .with_deadline(Duration::from_millis(40)))
            }),
        );
        let downstream = b.add_with_deps("after", &[ext], |_| Ok(output(10u32)));
        let independent = b.add("independent", |_| Ok(output(77u32)));

        let compiled = CompiledDag::compile(&b.build().unwrap());
        let backend = Arc::new(ManualExternalBackend::new());
        let runner = DagRunner::new(1).unwrap();
        runner.attach_external_backend(DeviceClass::Gpu, backend.clone());

        let report = runner
            .run_compiled_with(&compiled, RunOptions::branch_skip())
            .unwrap();
        assert_eq!(report.failures().len(), 1);
        assert_eq!(report.failures()[0].task(), ext);
        assert_eq!(report.failures()[0].code(), Some("external_timeout"));
        assert!(report.skipped().iter().any(|s| s.id == downstream));
        assert_eq!(*report.get::<u32>(independent).unwrap(), 77);
        assert_eq!(backend.cancelled_ids().len(), 1);
    }
}

/// 7. Immediate submit error propagates cleanly without deadlock.
#[test]
fn immediate_submit_error_propagates_without_deadlock() {
    let mut b = DagBuilder::new();
    let ext = b.add_external(
        "gpu",
        DeviceClass::Gpu,
        &[],
        Arc::new(|_| Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(1u32)))),
    );
    b.add_with_deps("after", &[ext], |_| Ok(output(2u32)));

    let compiled = CompiledDag::compile(&b.build().unwrap());
    let backend = Arc::new(ManualExternalBackend::new());
    backend.set_reject_submit(Some("queue saturated".to_string()));
    let runner = DagRunner::new(1).unwrap();
    runner.attach_external_backend(DeviceClass::Gpu, backend);

    let err = runner.run_compiled(&compiled).unwrap_err();
    match err {
        RunError::TaskFailed { failure, .. } => {
            assert_eq!(failure.task(), ext);
            assert!(failure.message().contains("queue saturated"));
        }
        other => panic!("expected TaskFailed, got {other:?}"),
    }
}

/// 8. `AbortRun` cancels other in-flight external requests and returns promptly.
#[test]
fn abort_run_cancels_other_in_flight_external_requests() {
    let mut b = DagBuilder::new();
    let e1 = b.add_external(
        "ext1",
        DeviceClass::Gpu,
        &[],
        Arc::new(|_| Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(1u32)))),
    );
    let e2 = b.add_external(
        "ext2",
        DeviceClass::Gpu,
        &[],
        Arc::new(|_| Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(2u32)))),
    );

    let compiled = CompiledDag::compile(&b.build().unwrap());
    let backend = Arc::new(ManualExternalBackend::new());
    let runner = Arc::new(DagRunner::new(2).unwrap());
    runner.attach_external_backend(DeviceClass::Gpu, backend.clone());

    let run = {
        let runner = Arc::clone(&runner);
        thread::spawn(move || runner.run_compiled(&compiled))
    };

    let reqs = backend.wait_for_submissions(2, Duration::from_secs(2));
    assert_eq!(reqs.len(), 2);
    let req1 = reqs.iter().find(|r| r.task == e1).unwrap();
    let req2 = reqs.iter().find(|r| r.task == e2).unwrap();

    // Failing e1 must cancel e2 and finish without waiting for e2.
    assert!(backend.complete(req1.request_id, Err(TaskError::new("gpu lost"))));

    let err = run.join().unwrap().unwrap_err();
    match err {
        RunError::TaskFailed { failure, .. } => {
            assert_eq!(failure.task(), e1);
            assert!(failure.message().contains("gpu lost"));
        }
        other => panic!("expected TaskFailed, got {other:?}"),
    }
    assert!(backend.cancelled_ids().contains(&req2.request_id));
}

/// 9. `ThreadedExternalBackend` end-to-end run in `Profiled` mode records
///    `ExternalSpan`s and `TaskTiming`s.
#[test]
fn threaded_external_backend_records_profiled_spans_and_timings() {
    let mut b = DagBuilder::new();
    let cpu0 = b.add("cpu0", |_| Ok(output(12u32)));
    let gpu = b.add_external(
        "gpu.compute",
        DeviceClass::Gpu,
        &[cpu0],
        Arc::new(move |ctx| {
            let v = *ctx.get::<u32>(cpu0)?;
            Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(v)))
        }),
    );
    let cpu1 = b.add_with_deps("cpu1", &[gpu], move |ctx| {
        Ok(output(*ctx.get::<u32>(gpu)? + 3))
    });

    let compiled = CompiledDag::compile(&b.build().unwrap());
    let backend = Arc::new(
        ThreadedExternalBackend::new(2, 8, |req| {
            let input = *req.payload.downcast_ref::<u32>().unwrap();
            Ok(TaskOutputs::single(input * 4))
        })
        .unwrap(),
    );

    let runner = DagRunner::profiled(2).unwrap();
    runner.attach_external_backend(DeviceClass::Gpu, backend);

    let report = runner
        .run_compiled_with(
            &compiled,
            RunOptions {
                collect_timings: true,
                ..RunOptions::default()
            },
        )
        .unwrap();

    assert_eq!(*report.get::<u32>(cpu1).unwrap(), 51);
    assert_eq!(report.external_spans().len(), 1);
    let span = &report.external_spans()[0];
    assert_eq!(span.task, gpu);
    assert_eq!(span.class, DeviceClass::Gpu);
    assert!(span.succeeded);
    assert!(span.started_at.is_some());
    assert!(span.completed_at >= span.submitted_at);
    assert!(span.woken_at >= span.completed_at);
    assert!(report.timings().iter().any(|t| t.id == gpu));
    assert!(!report.critical_path().is_empty());
}

/// 10. Refcounted buffer lease outputs are dropped right after their last consumer.
#[test]
fn external_buffer_lease_drops_on_last_consumer() {
    let drops = Arc::new(AtomicUsize::new(0));
    let drops_for_backend = Arc::clone(&drops);

    let mut b = DagBuilder::new();
    let gpu = b.add_external(
        "gpu.alloc",
        DeviceClass::Gpu,
        &[],
        Arc::new(|_| Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(7u32)))),
    );
    let c1 = b.add_with_deps("c1", &[gpu], move |ctx| {
        Ok(output(ctx.get::<LeaseBuffer>(gpu)?.payload + 1))
    });
    let c2 = b.add_with_deps("c2", &[gpu], move |ctx| {
        Ok(output(ctx.get::<LeaseBuffer>(gpu)?.payload + 2))
    });
    let join = b.add_with_deps("join", &[c1, c2], move |ctx| {
        Ok(output(*ctx.get::<u32>(c1)? + *ctx.get::<u32>(c2)?))
    });

    let compiled = CompiledDag::compile(&b.build().unwrap());
    let backend = Arc::new(
        ThreadedExternalBackend::new(1, 4, move |req| {
            let v = *req.payload.downcast_ref::<u32>().unwrap();
            Ok(output(LeaseBuffer {
                payload: v,
                drops: Arc::clone(&drops_for_backend),
            }))
        })
        .unwrap(),
    );

    let runner = DagRunner::new(2).unwrap();
    runner.attach_external_backend(DeviceClass::Gpu, backend);

    let report = runner.run_compiled(&compiled).unwrap();
    assert_eq!(*report.get::<u32>(join).unwrap(), 17);
    assert!(!report.contains(gpu));
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

struct ScaleOp;
impl ExternalOp for ScaleOp {
    type Req = u32;
    type Resp = u64;
    const CLASS: DeviceClass = DeviceClass::Custom(42);
    const NAME: &'static str = "scale";
}

struct AddOp;
impl ExternalOp for AddOp {
    type Req = (i32, i32);
    type Resp = i32;
    const CLASS: DeviceClass = DeviceClass::Custom(43);
}

/// 11. `ExternalOp` end-to-end with `DagRegistry::register_external_op`,
///     `ThreadedExternalBackend::for_op`, and `ExternalRouter::with_op`.
#[test]
fn external_op_end_to_end_with_threaded_backend_and_router() {
    let mut reg = DagRegistry::new("");
    let src = reg.register("src", |_| Ok(output(21u32))).unwrap();
    let scaled = reg
        .register_external_op::<ScaleOp, _>(
            "scale_op",
            &[src],
            &[],
            Some(Duration::from_secs(2)),
            move |ctx| Ok(*ctx.get::<u32>(src)?),
        )
        .unwrap();
    let doubled = reg
        .register_with_deps("double", &[scaled.task()], move |ctx| {
            Ok(output(*ctx.get::<u64>(scaled.task())? + 8))
        })
        .unwrap();

    let compiled = reg.compile().unwrap();
    let backend = Arc::new(
        ThreadedExternalBackend::for_op::<ScaleOp, _>(2, 4, |req| Ok((*req as u64) * 3)).unwrap(),
    );
    let router = ExternalRouter::new().with_op::<ScaleOp>(backend);
    let runner = DagRunner::new(2).unwrap();
    runner.attach_external_router(Arc::new(router));

    let report = runner.run_compiled(&compiled).unwrap();
    assert_eq!(*report.get::<u64>(doubled).unwrap(), 71);
}

/// 12. `ThreadedExternalBackend::for_op` reports payload mismatch cleanly.
#[test]
fn threaded_external_backend_for_op_rejects_mismatched_payload() {
    let mut b = DagBuilder::new();
    let ext = b.add_external(
        "wrong_payload",
        ScaleOp::CLASS,
        &[],
        Arc::new(|_| {
            Ok(ExternalSubmitRequest::new(
                ScaleOp::CLASS,
                Arc::new("not-a-u32".to_string()),
            ))
        }),
    );
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let backend = Arc::new(
        ThreadedExternalBackend::for_op::<ScaleOp, _>(1, 4, |req| Ok(*req as u64)).unwrap(),
    );
    let router = ExternalRouter::new().with_op::<ScaleOp>(backend);
    let runner = DagRunner::new(1).unwrap();
    runner.attach_external_router(Arc::new(router));

    let err = runner.run_compiled(&compiled).unwrap_err();
    match err {
        RunError::TaskFailed { failure, .. } => {
            assert_eq!(failure.task(), ext);
            assert_eq!(failure.code(), Some("external_payload_mismatch"));
            assert!(failure.message().contains("scale"));
        }
        other => panic!("expected TaskFailed mismatch, got {other:?}"),
    }
}

/// 13. `ManualExternalBackend::request_as::<Op>` & `complete_op::<Op>`.
#[test]
fn manual_external_backend_typed_op_helpers() {
    let mut reg = DagRegistry::new("");
    let op_out = reg
        .register_external_op::<AddOp, _>("add_op", &[], &[], None, |_| Ok((19i32, 23i32)))
        .unwrap();
    let compiled = reg.compile().unwrap();
    let backend = Arc::new(ManualExternalBackend::new());
    let router = ExternalRouter::new().with_op::<AddOp>(backend.clone());
    let runner = Arc::new(DagRunner::new(1).unwrap());
    runner.attach_external_router(Arc::new(router));

    let run = {
        let runner = Arc::clone(&runner);
        thread::spawn(move || runner.run_compiled(&compiled))
    };

    let reqs = backend.wait_for_submissions(1, Duration::from_secs(2));
    assert_eq!(reqs.len(), 1);
    assert!(ManualExternalBackend::request_as::<ScaleOp>(&reqs[0]).is_none());
    let &(a, b) = ManualExternalBackend::request_as::<AddOp>(&reqs[0]).unwrap();
    assert_eq!((a, b), (19, 23));
    assert!(backend.complete_op::<AddOp>(reqs[0].request_id, Ok(a + b)));

    let report = run.join().unwrap().unwrap();
    assert_eq!(*report.get_output(op_out).unwrap(), 42);
}

/// 14. `RunReport::get_typed` matching & mismatch.
#[test]
fn run_report_get_typed_matches_and_rejects_mismatch() {
    let mut reg = DagRegistry::new("");
    let a = reg
        .register_id_task("A", &[], &["val"], &[], |h| {
            let val: TypedOutput<u32> = TypedOutput::new(h.output(0));
            move |_ctx| Ok(TaskOutputs::new().with_typed(val, 123u32))
        })
        .unwrap();
    let handle = a.output(0);
    let typed_ok: TypedOutput<u32> = TypedOutput::new(handle);
    let typed_wrong: TypedOutput<String> = TypedOutput::new(handle);

    let compiled = reg.compile().unwrap();
    let report = DagRunner::new(1).unwrap().run_compiled(&compiled).unwrap();
    assert_eq!(report.get_typed(typed_ok).as_deref(), Some(&123u32));
    assert!(report.get_typed(typed_wrong).is_none());
}

/// 15. `CompiledGraph<I, E>` injects `GraphEnv` cleanly without collisions.
#[test]
fn compiled_graph_run_with_env_and_run_output_with_env() {
    let mut b = DagBuilder::new();
    let out = b.add("combine", |ctx| {
        let ge = ctx
            .env::<GraphEnv<u32, u32>>()
            .ok_or_else(|| TaskError::new("missing GraphEnv"))?;
        Ok(output(*ge.input * 10 + *ge.env))
    });
    let typed_out = shardag_graph::Output::<u32>::new(out);
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let graph: CompiledGraph<u32, u32> = CompiledGraph::with_workers(compiled, 1).unwrap();

    let report = graph.run_with_env(4u32, Arc::new(7u32)).unwrap();
    assert_eq!(*report.get_output(typed_out).unwrap(), 47);

    let value = graph
        .run_output_with_env(5u32, Arc::new(3u32), typed_out)
        .unwrap();
    assert_eq!(value, 53);
}

#[test]
fn shared_threaded_backend_across_multiple_runners_never_collides() {
    use shardag_exec::ThreadedExternalBackend;

    let backend = Arc::new(
        ThreadedExternalBackend::new(2, 64, |req| {
            let v = *req.payload.downcast_ref::<u64>().unwrap();
            std::thread::sleep(Duration::from_millis(1));
            Ok(output(v * 2))
        })
        .unwrap(),
    );
    let router = Arc::new(ExternalRouter::new().with_backend(DeviceClass::Gpu, backend));

    let mut b = DagBuilder::new();
    let ext = b.add_external(
        "ext",
        DeviceClass::Gpu,
        &[],
        Arc::new(|ctx: &shardag_graph::TaskContext| {
            let v = *ctx.env::<u64>().expect("env");
            Ok(ExternalSubmitRequest::typed(DeviceClass::Gpu, v))
        }),
    );
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));

    let mut threads = Vec::new();
    for runner_idx in 0..4u64 {
        let compiled = Arc::clone(&compiled);
        let router = Arc::clone(&router);
        threads.push(std::thread::spawn(move || {
            let runner = DagRunner::new(2).unwrap();
            runner.attach_external_router(router);
            for iter in 0..8u64 {
                let input = runner_idx * 100 + iter;
                let report = runner
                    .run_compiled_with_env(&compiled, Arc::new(input))
                    .expect("shared backend run must not collide or timeout");
                assert_eq!(*report.get::<u64>(ext).unwrap(), input * 2);
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    router.shutdown();
}

#[test]
fn multiple_runners_sharing_compute_executor_keep_preempt_and_wake_isolated() {
    use shardag_exec::ComputeExecutor;
    use shardag_graph::TaskId;

    let executor = Arc::new(ComputeExecutor::try_new_external(2).unwrap());
    let runner_a = DagRunner::new(2).unwrap();
    let runner_b = DagRunner::new(2).unwrap();
    runner_a.attach_compute_executor(Arc::clone(&executor));
    runner_b.attach_compute_executor(Arc::clone(&executor));

    let mut b = DagBuilder::new();
    let seen = Arc::new(Mutex::new(false));
    let seen_ref = Arc::clone(&seen);
    let exec_ref = Arc::clone(&executor);
    b.add("check", move |ctx| {
        let saw_preempt = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&saw_preempt);
        exec_ref.run(4, move |_| {
            let _ = flag.load(Ordering::Relaxed);
        });
        assert!(!ctx.preempt_requested());
        *seen_ref.lock().unwrap() = true;
        Ok(output(7u32))
    });
    let compiled = CompiledDag::compile(&b.build().unwrap());
    let _ = runner_a.run_compiled(&compiled).unwrap();
    drop(runner_a);
    let report = runner_b.run_compiled(&compiled).unwrap();
    assert!(*seen.lock().unwrap());
    assert_eq!(*report.get::<u32>(TaskId::new(0)).unwrap(), 7);
}

#[test]
fn external_output_drop_panic_fails_promptly_instead_of_timing_out() {
    struct PanicOnDrop(#[allow(dead_code)] u32);
    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("intentional drop panic");
        }
    }

    let backend = Arc::new(ManualExternalBackend::new());
    let router =
        Arc::new(ExternalRouter::new().with_backend(DeviceClass::Gpu, Arc::clone(&backend) as _));
    let mut b = DagBuilder::new();
    let ext = b.add_external(
        "ext",
        DeviceClass::Gpu,
        &[],
        Arc::new(|_| Ok(ExternalSubmitRequest::typed(DeviceClass::Gpu, 1u32))),
    );
    // Downstream node makes `ext` non-leaf so its unconsumed default output is
    // dropped immediately inside `validate_and_write_outputs` on the callback thread.
    let _after = b.add_with_deps("after", &[ext], |_| Ok(output(1u32)));
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));
    let runner = Arc::new(DagRunner::new(2).unwrap());
    runner.attach_external_router(router);

    let r = Arc::clone(&runner);
    let c = Arc::clone(&compiled);
    let handle = std::thread::spawn(move || {
        r.run_compiled_with_timeout(&c, RunOptions::default(), Duration::from_secs(5))
    });

    let reqs = backend.wait_for_submissions(1, Duration::from_secs(2));
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].task, ext);
    // Unconsumed external output is dropped inside `complete_external_request`.
    let callback = std::thread::spawn(move || {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            backend.complete(reqs[0].request_id, Ok(output(PanicOnDrop(9))));
        }));
    });
    callback.join().unwrap();

    let result = handle.join().unwrap();
    assert!(
        matches!(result, Err(shardag_exec::RunError::TaskFailed { .. })),
        "expected prompt TaskFailed instead of timeout, got {result:?}"
    );
}

#[test]
fn threaded_external_backend_for_op_owned_and_error_codes() {
    use shardag_exec::{CompletionSink, ExternalBackend, ExternalSubmission};

    struct NonCloneReq(u32);
    struct ConsumeOp;
    impl ExternalOp for ConsumeOp {
        type Req = NonCloneReq;
        type Resp = u64;
        const CLASS: DeviceClass = DeviceClass::Custom(91);
        const NAME: &'static str = "consume_owned";
    }

    let mut reg = DagRegistry::new("owned");
    let out: shardag_graph::Output<u64> = reg
        .register_external_op_owned::<ConsumeOp, _>(
            "owned_op",
            &[],
            &[],
            Some(Duration::from_secs(2)),
            |_| Ok(NonCloneReq(17)),
        )
        .unwrap();
    let compiled = reg.compile().unwrap();
    let backend = Arc::new(
        ThreadedExternalBackend::for_op_owned::<ConsumeOp, _>(2, 8, |req| {
            let NonCloneReq(v) = req;
            Ok((v as u64) * 5)
        })
        .unwrap(),
    );
    let router = ExternalRouter::new().with_op::<ConsumeOp>(Arc::clone(&backend) as _);
    let runner = DagRunner::new(2).unwrap();
    runner.attach_external_router(Arc::new(router));

    let report = runner.run_compiled(&compiled).unwrap();
    assert_eq!(*report.get_output(out).unwrap(), 85);

    // Mismatch error code when non-OwnedReq payload is submitted.
    let (tx, rx) = std::sync::mpsc::channel();
    let sink = CompletionSink::new(move |res| {
        let _ = tx.send(res);
    });
    backend
        .submit(
            ExternalSubmission {
                request_id: 1,
                generation: 1,
                task: shardag_graph::TaskId::new(0),
                class: ConsumeOp::CLASS,
                payload: Arc::new(NonCloneReq(1)),
                deadline: None,
            },
            sink,
        )
        .unwrap();
    let res = rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let err = res.outcome.unwrap_err();
    assert_eq!(err.code(), Some("external_payload_mismatch"));
    assert!(err.message.contains("consume_owned"));

    // Double-take error code when the same OwnedReq payload is submitted twice.
    let shared_payload: shardag_graph::ExternalPayload =
        Arc::new(shardag_graph::OwnedReq::new(NonCloneReq(4)));
    let (tx1, rx1) = std::sync::mpsc::channel();
    backend
        .submit(
            ExternalSubmission {
                request_id: 2,
                generation: 1,
                task: shardag_graph::TaskId::new(0),
                class: ConsumeOp::CLASS,
                payload: Arc::clone(&shared_payload),
                deadline: None,
            },
            CompletionSink::new(move |res| {
                let _ = tx1.send(res);
            }),
        )
        .unwrap();
    let first = rx1.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(first.outcome.is_ok());

    let (tx2, rx2) = std::sync::mpsc::channel();
    backend
        .submit(
            ExternalSubmission {
                request_id: 3,
                generation: 1,
                task: shardag_graph::TaskId::new(0),
                class: ConsumeOp::CLASS,
                payload: shared_payload,
                deadline: None,
            },
            CompletionSink::new(move |res| {
                let _ = tx2.send(res);
            }),
        )
        .unwrap();
    let second = rx2.recv_timeout(Duration::from_secs(2)).unwrap();
    let err = second.outcome.unwrap_err();
    assert_eq!(err.code(), Some("external_payload_consumed"));
    assert!(err.message.contains("consume_owned"));
}

#[test]
fn threaded_external_backend_for_closures_and_mismatch_error() {
    use shardag_exec::{CompletionSink, ExternalBackend, ExternalSubmission};

    struct NonCloneToken(u32);

    let mut reg = DagRegistry::new("closures");
    let job_out = reg
        .register_external_fn(
            "fn_job",
            DeviceClass::Gpu,
            &[],
            &[],
            Some(Duration::from_secs(2)),
            |_| {
                let token = NonCloneToken(21);
                Ok(move || {
                    let NonCloneToken(v) = token;
                    Ok(v * 2)
                })
            },
        )
        .unwrap();
    let compiled = reg.compile().unwrap();
    let backend = Arc::new(ThreadedExternalBackend::for_closures(2, 8).unwrap());
    let runner = DagRunner::new(2).unwrap();
    runner.attach_external_backend(DeviceClass::Gpu, Arc::clone(&backend) as _);

    let report = runner.run_compiled(&compiled).unwrap();
    assert_eq!(*report.get_output(job_out).unwrap(), 42);

    // Mismatch error code when payload is not a DynExternalJob.
    let (tx, rx) = std::sync::mpsc::channel();
    backend
        .submit(
            ExternalSubmission {
                request_id: 1,
                generation: 1,
                task: shardag_graph::TaskId::new(0),
                class: DeviceClass::Gpu,
                payload: Arc::new(123u32),
                deadline: None,
            },
            CompletionSink::new(move |res| {
                let _ = tx.send(res);
            }),
        )
        .unwrap();
    let res = rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(
        res.outcome.unwrap_err().code(),
        Some("external_payload_mismatch")
    );

    // Double-run error code when the same DynExternalJob payload is submitted twice.
    let shared_job: shardag_graph::ExternalPayload =
        Arc::new(shardag_graph::DynExternalJob::new(|| Ok(output(7u32))));
    let (tx1, rx1) = std::sync::mpsc::channel();
    backend
        .submit(
            ExternalSubmission {
                request_id: 2,
                generation: 1,
                task: shardag_graph::TaskId::new(0),
                class: DeviceClass::Gpu,
                payload: Arc::clone(&shared_job),
                deadline: None,
            },
            CompletionSink::new(move |res| {
                let _ = tx1.send(res);
            }),
        )
        .unwrap();
    assert!(
        rx1.recv_timeout(Duration::from_secs(2))
            .unwrap()
            .outcome
            .is_ok()
    );

    let (tx2, rx2) = std::sync::mpsc::channel();
    backend
        .submit(
            ExternalSubmission {
                request_id: 3,
                generation: 1,
                task: shardag_graph::TaskId::new(0),
                class: DeviceClass::Gpu,
                payload: shared_job,
                deadline: None,
            },
            CompletionSink::new(move |res| {
                let _ = tx2.send(res);
            }),
        )
        .unwrap();
    assert_eq!(
        rx2.recv_timeout(Duration::from_secs(2))
            .unwrap()
            .outcome
            .unwrap_err()
            .code(),
        Some("external_payload_consumed")
    );
}

#[test]
fn run_report_take_owned_preserves_output_on_errors_for_non_clone() {
    #[derive(Debug, PartialEq, Eq)]
    struct UniqueBuf(Vec<u8>);

    let mut reg = DagRegistry::new("take_owned");
    let def_task = reg
        .register("def", |_| Ok(output(UniqueBuf(vec![1, 2, 3]))))
        .unwrap();
    let named_task = reg
        .register("named", |_| {
            Ok(TaskOutputs::new().with("buf", UniqueBuf(vec![9, 8])))
        })
        .unwrap();
    reg.retain_output(named_task, "buf");
    let compiled = reg.compile().unwrap();
    let mut report = DagRunner::new(1).unwrap().run_compiled(&compiled).unwrap();

    // Missing output returns Err.
    assert!(
        report
            .take_named_owned::<UniqueBuf>(def_task, "nope")
            .is_err()
    );

    // Type mismatch must NOT destroy stored output.
    let err = report.take_owned::<String>(def_task).unwrap_err();
    assert!(err.message.contains("type mismatch"));
    assert!(report.contains(def_task));

    // Held extra Arc must NOT destroy stored output.
    let held = report.get::<UniqueBuf>(def_task).unwrap();
    let err = report
        .take_output_owned(shardag_graph::Output::<UniqueBuf>::new(def_task))
        .unwrap_err();
    assert!(err.message.contains("still has other readers"));
    assert!(report.contains(def_task));

    // Once extra Arc drops, moving extraction succeeds without Clone.
    drop(held);
    let owned = report
        .take_output_owned(shardag_graph::Output::<UniqueBuf>::new(def_task))
        .unwrap();
    assert_eq!(owned, UniqueBuf(vec![1, 2, 3]));
    assert!(!report.contains(def_task));
    assert!(report.take_owned::<UniqueBuf>(def_task).is_err());

    // Named moving extraction also preserves on error then succeeds.
    assert!(
        report
            .take_named_owned::<u32>(named_task, "buf")
            .unwrap_err()
            .message
            .contains("type mismatch")
    );
    let held_named = report.get_named::<UniqueBuf>(named_task, "buf").unwrap();
    assert!(
        report
            .take_named_owned::<UniqueBuf>(named_task, "buf")
            .unwrap_err()
            .message
            .contains("still has other readers")
    );
    drop(held_named);
    assert_eq!(
        report
            .take_named_owned::<UniqueBuf>(named_task, "buf")
            .unwrap(),
        UniqueBuf(vec![9, 8])
    );
    assert!(!report.contains_named(named_task, "buf"));
}

#[test]
fn threaded_closure_backend_direct_submit_call_and_timeout_share_ids_with_runner() {
    #[derive(Debug, PartialEq, Eq)]
    struct NonCloneOut(u64);

    let backend = Arc::new(ThreadedExternalBackend::for_closures(2, 16).unwrap());
    let handle = backend
        .submit_fn(DeviceClass::DiskIo, || Ok(NonCloneOut(41)))
        .expect("submit_fn");
    assert_eq!(handle.wait().expect("wait"), NonCloneOut(41));

    let direct = backend
        .call_fn(DeviceClass::Gpu, || Ok(std::cell::RefCell::new(77u64)))
        .expect("call_fn with !Sync return");
    assert_eq!(direct.into_inner(), 77);

    let err = backend
        .call_fn_timeout(DeviceClass::NetIo, Duration::from_millis(40), || {
            thread::sleep(Duration::from_millis(300));
            Ok(1u32)
        })
        .expect_err("timeout expected");
    assert_eq!(err.code(), Some("external_timeout"));

    // Sharing one backend between direct `call_fn` and `DagRunner` never collides on request_id.
    let runner = Arc::new(DagRunner::new(2).unwrap());
    runner.attach_external_backend(DeviceClass::DiskIo, Arc::clone(&backend) as _);
    let mut b = DagBuilder::new();
    b.add_external(
        "dag_ext",
        DeviceClass::DiskIo,
        &[],
        Arc::new(|_| {
            Ok(ExternalSubmitRequest::closure(DeviceClass::DiskIo, || {
                Ok(5u32)
            }))
        }),
    );
    let compiled = Arc::new(CompiledDag::compile(&b.build().unwrap()));
    let r = Arc::clone(&runner);
    let c = Arc::clone(&compiled);
    let t = thread::spawn(move || r.run_compiled(&c));
    let mut sum = 0u64;
    for i in 0..20u64 {
        sum += backend
            .call_fn(DeviceClass::DiskIo, move || Ok(i))
            .expect("direct call alongside runner");
    }
    let report = t.join().unwrap().expect("dag run alongside direct calls");
    assert_eq!(
        *report.get::<u32>(shardag_graph::TaskId::new(0)).unwrap(),
        5u32
    );
    assert_eq!(sum, (0..20u64).sum::<u64>());
    shardag_exec::ExternalBackend::shutdown(&*backend);
}

#[test]
fn direct_call_cancel_resolves_promptly_and_reports_mismatch_on_non_closure_backend() {
    struct ReentrantDrop(Arc<ThreadedExternalBackend>, u64);
    impl Drop for ReentrantDrop {
        fn drop(&mut self) {
            // Must not deadlock when dropping cancelled request payload outside lock.
            let _ = self.0.pending();
            shardag_exec::ExternalBackend::cancel(&*self.0, self.1);
        }
    }

    let backend = Arc::new(ThreadedExternalBackend::for_closures(1, 8).unwrap());
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let gate_w = Arc::clone(&gate);
    let blocker = backend
        .submit_fn(DeviceClass::DiskIo, move || {
            let _ = started_tx.send(());
            let mut open = gate_w.0.lock().unwrap();
            while !*open {
                open = gate_w.1.wait(open).unwrap();
            }
            Ok(1u32)
        })
        .expect("blocker");
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    let drop_probe = ReentrantDrop(Arc::clone(&backend), 999_999);
    let queued = backend
        .submit_fn(DeviceClass::DiskIo, move || {
            let _keep = drop_probe;
            Ok(2u32)
        })
        .expect("queued");
    queued.cancel();
    let q_err = queued
        .wait_timeout(Duration::from_secs(1))
        .expect_err("queued cancel resolves immediately");
    assert_eq!(q_err.code(), Some("external_cancelled"));

    // Cancelling the active direct call resolves immediately and suppresses `Ok(1)`.
    blocker.cancel();
    let a_err = blocker
        .wait_timeout(Duration::from_secs(1))
        .expect_err("active cancel resolves immediately");
    assert_eq!(a_err.code(), Some("external_cancelled"));
    {
        let mut open = gate.0.lock().unwrap();
        *open = true;
        gate.1.notify_all();
    }
    shardag_exec::ExternalBackend::shutdown(&*backend);

    // Calling `submit_fn` against a non-closure backend returning `Ok` reports mismatch.
    let non_closure =
        ThreadedExternalBackend::new(1, 4, |_| Ok(output(123u32))).expect("non-closure backend");
    let err = non_closure
        .call_fn(DeviceClass::Gpu, || Ok(9u32))
        .expect_err("non-closure backend must report mismatch");
    assert_eq!(err.code(), Some("external_payload_mismatch"));
    shardag_exec::ExternalBackend::shutdown(&non_closure);
}

#[test]
fn threaded_external_backend_skips_expired_queued_requests() {
    use shardag_exec::{CompletionSink, ExternalBackend, ExternalSubmission};
    use shardag_graph::TaskId;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, Ordering};
    let ran = Arc::new(AtomicBool::new(false));
    let ran_cb = Arc::clone(&ran);
    let gate = Arc::new(Barrier::new(2));
    let gate_w = Arc::clone(&gate);
    let entered = Arc::new(AtomicBool::new(false));
    let entered_w = Arc::clone(&entered);
    let backend = ThreadedExternalBackend::new(1, 4, move |sub| {
        if sub.request_id == 777_001 {
            entered_w.store(true, Ordering::Release);
            gate_w.wait();
            Ok(output(1u32))
        } else {
            ran_cb.store(true, Ordering::SeqCst);
            Ok(output(2u32))
        }
    })
    .expect("backend");

    let sink1 = CompletionSink::new(|_| {});
    backend
        .submit(
            ExternalSubmission {
                request_id: 777_001,
                generation: 1,
                task: TaskId::new(0),
                class: DeviceClass::Gpu,
                payload: Arc::new(()),
                deadline: None,
            },
            sink1,
        )
        .expect("submit blocker");
    let wait_start = Instant::now();
    while !entered.load(Ordering::Acquire) {
        assert!(wait_start.elapsed() < Duration::from_secs(2));
        thread::yield_now();
    }

    let (tx, rx) = std::sync::mpsc::channel();
    let sink2 = CompletionSink::new(move |res| {
        let _ = tx.send(res);
    });
    backend
        .submit(
            ExternalSubmission {
                request_id: 777_002,
                generation: 1,
                task: TaskId::new(1),
                class: DeviceClass::Gpu,
                payload: Arc::new(()),
                deadline: Some(Instant::now() + Duration::from_millis(10)),
            },
            sink2,
        )
        .expect("submit expiring");
    std::thread::sleep(Duration::from_millis(25));
    gate.wait();

    let res = rx.recv_timeout(Duration::from_secs(2)).expect("completion");
    assert_eq!(
        res.outcome.expect_err("should expire").code(),
        Some("external_timeout")
    );
    assert!(
        !ran.load(Ordering::SeqCst),
        "expired queued request must not execute"
    );
    shardag_exec::ExternalBackend::shutdown(&backend);
}

#[test]
fn audit2_batch2_direct_call_consumed_and_pipelined_partial_poll_wakes() {
    use shardag_exec::{PipelinedBackend, PipelinedRequest, ThreadedPipelinedBackend};

    // 1. `wait` / `wait_timeout` after `try_recv` returns `external_result_consumed`.
    let backend = ThreadedExternalBackend::for_closures(1, 4).expect("closures");
    let handle = backend
        .submit_fn(DeviceClass::Gpu, || Ok(42u32))
        .expect("submit_fn");
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if let Some(res) = handle.try_recv() {
            assert_eq!(res.unwrap(), 42u32);
            break;
        }
        assert!(Instant::now() < deadline, "direct call timed out");
        thread::yield_now();
    }
    assert_eq!(
        handle.wait().unwrap_err().code(),
        Some("external_result_consumed")
    );
    let handle2 = backend
        .submit_fn(DeviceClass::Gpu, || Ok(43u32))
        .expect("submit_fn 2");
    loop {
        if let Some(res) = handle2.try_recv() {
            assert_eq!(res.unwrap(), 43u32);
            break;
        }
        assert!(Instant::now() < deadline, "direct call 2 timed out");
        thread::yield_now();
    }
    assert_eq!(
        handle2
            .wait_timeout(Duration::from_millis(50))
            .unwrap_err()
            .code(),
        Some("external_result_consumed")
    );
    shardag_exec::ExternalBackend::shutdown(&backend);

    // 2. `ThreadedPipelinedBackend::poll(1)` keeps waking workers across
    //    consecutive non-full polls when completions were buffered.
    let pipe =
        ThreadedPipelinedBackend::new(1, 4, 2, |req: PipelinedRequest<u32>| Ok(req.payload * 10))
            .expect("pipe");
    assert!(
        pipe.submit(PipelinedRequest {
            id: 1,
            class: DeviceClass::Gpu,
            payload: 1
        })
        .is_ok()
    );
    assert!(
        pipe.submit(PipelinedRequest {
            id: 2,
            class: DeviceClass::Gpu,
            payload: 2
        })
        .is_ok()
    );
    assert!(
        pipe.submit(PipelinedRequest {
            id: 3,
            class: DeviceClass::Gpu,
            payload: 3
        })
        .is_ok()
    );
    let mut got = Vec::new();
    let p_deadline = Instant::now() + Duration::from_secs(2);
    while got.len() < 3 {
        let batch = pipe.poll(1);
        for item in batch {
            got.push((item.id, item.result.unwrap()));
        }
        if got.len() < 3 {
            assert!(
                Instant::now() < p_deadline,
                "pipelined poll stalled: {got:?}"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }
    got.sort_unstable();
    assert_eq!(got, vec![(1, 10), (2, 20), (3, 30)]);
    pipe.shutdown();
}

#[test]
fn audit4_router_cancel_panic_pipelined_shutdown_and_expired_queue_eviction() {
    use shardag_exec::{
        CompletionSink, ExternalBackend, ExternalRouter, ExternalSubmission, PipelinedBackend,
        PipelinedRequest, ThreadedPipelinedBackend,
    };
    use shardag_graph::TaskId;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;

    // 1. ExternalRouter::cancel_class swallows panicking backend cancel().
    struct PanicCancelBackend;
    impl ExternalBackend for PanicCancelBackend {
        fn submit(&self, _req: ExternalSubmission, _sink: CompletionSink) -> Result<(), TaskError> {
            Ok(())
        }
        fn cancel(&self, _request_id: u64) {
            panic!("backend cancel boom");
        }
    }
    let mut router = ExternalRouter::new();
    router.register(DeviceClass::Gpu, Arc::new(PanicCancelBackend));
    router.cancel_class(DeviceClass::Gpu, 123);

    // 2. ThreadedPipelinedBackend::shutdown drains queued requests into error completions.
    let gate = Arc::new(Barrier::new(2));
    let gate_worker = Arc::clone(&gate);
    let entered = Arc::new(AtomicBool::new(false));
    let entered_worker = Arc::clone(&entered);
    let pipe = ThreadedPipelinedBackend::new(1, 2, 1, move |req: PipelinedRequest<u32>| {
        if req.id == 1 {
            entered_worker.store(true, Ordering::Release);
            gate_worker.wait();
        }
        Ok(req.payload)
    })
    .expect("pipe");
    pipe.submit(PipelinedRequest {
        id: 1,
        class: DeviceClass::Gpu,
        payload: 1,
    })
    .unwrap();
    let start = Instant::now();
    while !entered.load(Ordering::Acquire) {
        assert!(start.elapsed() < Duration::from_secs(2));
        thread::yield_now();
    }
    pipe.submit(PipelinedRequest {
        id: 2,
        class: DeviceClass::Gpu,
        payload: 2,
    })
    .unwrap();
    let pipe = Arc::new(pipe);
    let pipe_sh = Arc::clone(&pipe);
    let shut = thread::spawn(move || pipe_sh.shutdown());
    thread::sleep(Duration::from_millis(5));
    gate.wait();
    shut.join().unwrap();
    assert_eq!(pipe.pending(), 0);
    let mut drained = pipe.poll(8);
    drained.sort_by_key(|c| c.id);
    assert_eq!(drained.len(), 2);
    assert_eq!(drained[0].result, Ok(1));
    assert_eq!(
        drained[1].result,
        Err("pipelined backend shut down".to_string())
    );

    // 3. ThreadedExternalBackend evicts expired queued entries when full.
    let blk_gate = Arc::new(Barrier::new(2));
    let blk_w = Arc::clone(&blk_gate);
    let blk_entered = Arc::new(AtomicBool::new(false));
    let blk_ew = Arc::clone(&blk_entered);
    let ran_third = Arc::new(AtomicBool::new(false));
    let ran_third_w = Arc::clone(&ran_third);
    let backend = ThreadedExternalBackend::new(1, 1, move |sub| {
        if sub.request_id == 900_001 {
            blk_ew.store(true, Ordering::Release);
            blk_w.wait();
        } else if sub.request_id == 900_003 {
            ran_third_w.store(true, Ordering::Release);
        }
        Ok(TaskOutputs::new())
    })
    .expect("backend");
    let (tx1, rx1) = std::sync::mpsc::channel();
    backend
        .submit(
            ExternalSubmission {
                request_id: 900_001,
                generation: 1,
                task: TaskId::new(0),
                class: DeviceClass::Gpu,
                payload: Arc::new(()),
                deadline: None,
            },
            CompletionSink::new(move |r| {
                let _ = tx1.send(r);
            }),
        )
        .unwrap();
    let wstart = Instant::now();
    while !blk_entered.load(Ordering::Acquire) {
        assert!(wstart.elapsed() < Duration::from_secs(2));
        thread::yield_now();
    }
    let (tx2, rx2) = std::sync::mpsc::channel();
    backend
        .submit(
            ExternalSubmission {
                request_id: 900_002,
                generation: 1,
                task: TaskId::new(1),
                class: DeviceClass::Gpu,
                payload: Arc::new(()),
                deadline: Some(Instant::now() + Duration::from_millis(20)),
            },
            CompletionSink::new(move |r| {
                let _ = tx2.send(r);
            }),
        )
        .unwrap();
    thread::sleep(Duration::from_millis(35));
    let (tx3, rx3) = std::sync::mpsc::channel();
    backend
        .submit(
            ExternalSubmission {
                request_id: 900_003,
                generation: 1,
                task: TaskId::new(2),
                class: DeviceClass::Gpu,
                payload: Arc::new(()),
                deadline: None,
            },
            CompletionSink::new(move |r| {
                let _ = tx3.send(r);
            }),
        )
        .expect("expired queued item should be evicted to admit new submission");
    let r2 = rx2
        .recv_timeout(Duration::from_secs(2))
        .expect("evicted timeout");
    assert_eq!(r2.outcome.unwrap_err().code(), Some("external_timeout"));
    blk_gate.wait();
    assert!(
        rx1.recv_timeout(Duration::from_secs(2))
            .unwrap()
            .outcome
            .is_ok()
    );
    assert!(
        rx3.recv_timeout(Duration::from_secs(2))
            .unwrap()
            .outcome
            .is_ok()
    );
    assert!(ran_third.load(Ordering::Acquire));
    // Already-expired submission rejected without enqueueing.
    let err = backend
        .submit(
            ExternalSubmission {
                request_id: 900_004,
                generation: 1,
                task: TaskId::new(3),
                class: DeviceClass::Gpu,
                payload: Arc::new(()),
                deadline: Some(Instant::now()),
            },
            CompletionSink::new(|_| {}),
        )
        .unwrap_err();
    assert_eq!(err.code(), Some("external_timeout"));
    shardag_exec::ExternalBackend::shutdown(&backend);
}

#[test]
fn audit5_router_panic_isolation_and_threaded_shutdown_drains_queued() {
    use shardag_exec::{CompletionSink, ExternalBackend, ExternalRouter, ExternalSubmission};
    use shardag_graph::TaskId;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;

    // 1. ExternalRouter::cancel and shutdown still reach subsequent backends if the first panics.
    struct PanicAll;
    impl ExternalBackend for PanicAll {
        fn submit(&self, _req: ExternalSubmission, _sink: CompletionSink) -> Result<(), TaskError> {
            Ok(())
        }
        fn cancel(&self, _request_id: u64) {
            panic!("cancel boom");
        }
        fn shutdown(&self) {
            panic!("shutdown boom");
        }
    }
    struct RecordAll(AtomicBool, AtomicBool);
    impl ExternalBackend for RecordAll {
        fn submit(&self, _req: ExternalSubmission, _sink: CompletionSink) -> Result<(), TaskError> {
            Ok(())
        }
        fn cancel(&self, _request_id: u64) {
            self.0.store(true, Ordering::Release);
        }
        fn shutdown(&self) {
            self.1.store(true, Ordering::Release);
        }
    }
    let rec = Arc::new(RecordAll(AtomicBool::new(false), AtomicBool::new(false)));
    let mut router = ExternalRouter::new();
    router.register(DeviceClass::Gpu, Arc::new(PanicAll));
    router.register(
        DeviceClass::DiskIo,
        Arc::clone(&rec) as Arc<dyn ExternalBackend>,
    );
    router.cancel(1);
    router.shutdown();
    assert!(
        rec.0.load(Ordering::Acquire),
        "second backend cancel must run"
    );
    assert!(
        rec.1.load(Ordering::Acquire),
        "second backend shutdown must run"
    );

    // 2. ThreadedExternalBackend::shutdown immediately fails unstarted queued requests.
    let gate = Arc::new(Barrier::new(2));
    let gate_w = Arc::clone(&gate);
    let entered = Arc::new(AtomicBool::new(false));
    let entered_w = Arc::clone(&entered);
    let ran_queued = Arc::new(AtomicBool::new(false));
    let ran_queued_w = Arc::clone(&ran_queued);
    let backend = Arc::new(
        ThreadedExternalBackend::new(1, 2, move |sub| {
            if sub.request_id == 950_001 {
                entered_w.store(true, Ordering::Release);
                gate_w.wait();
            } else {
                ran_queued_w.store(true, Ordering::Release);
            }
            Ok(TaskOutputs::new())
        })
        .expect("backend"),
    );
    let (tx1, rx1) = std::sync::mpsc::channel();
    backend
        .submit(
            ExternalSubmission {
                request_id: 950_001,
                generation: 1,
                task: TaskId::new(0),
                class: DeviceClass::Gpu,
                payload: Arc::new(()),
                deadline: None,
            },
            CompletionSink::new(move |r| {
                let _ = tx1.send(r);
            }),
        )
        .unwrap();
    let start = Instant::now();
    while !entered.load(Ordering::Acquire) {
        assert!(start.elapsed() < Duration::from_secs(2));
        thread::yield_now();
    }
    let (tx2, rx2) = std::sync::mpsc::channel();
    backend
        .submit(
            ExternalSubmission {
                request_id: 950_002,
                generation: 1,
                task: TaskId::new(1),
                class: DeviceClass::Gpu,
                payload: Arc::new(()),
                deadline: None,
            },
            CompletionSink::new(move |r| {
                let _ = tx2.send(r);
            }),
        )
        .unwrap();
    let b_sh = Arc::clone(&backend);
    let sh = thread::spawn(move || b_sh.shutdown());
    let r2 = rx2
        .recv_timeout(Duration::from_secs(2))
        .expect("drained error");
    assert_eq!(r2.outcome.unwrap_err().code(), Some("external_shutdown"));
    assert!(!ran_queued.load(Ordering::Acquire));
    gate.wait();
    sh.join().unwrap();
    assert!(
        rx1.recv_timeout(Duration::from_secs(2))
            .unwrap()
            .outcome
            .is_ok()
    );
}
