//! End-to-end integration tests through the `shardag` facade crate.

use std::sync::Arc;
use std::time::Duration;

use shardag::prelude::*;

#[test]
fn typed_dag_graph_to_graph_run() {
    let mut graph = DagGraph::<u32>::new("facade");
    let seed = graph
        .register("seed", |ctx| {
            let input = *ctx.env::<u32>().expect("u32 input");
            Ok(TaskOutputs::single(input + 10))
        })
        .expect("register seed");
    let doubled = graph
        .register_with_deps("double", &[seed], move |ctx| {
            let v = *ctx.get::<u32>(seed)?;
            Ok(TaskOutputs::single(v * 2))
        })
        .expect("register double");

    let run = graph
        .compile_run::<u32>(2, Output::new(doubled))
        .expect("compile_run");

    assert_eq!(run.run(5).expect("run 5"), 30);
    assert_eq!(run.run(12).expect("run 12"), 44);
    assert_eq!(run.dag().len(), 2);
}

#[test]
fn dynamic_graphs_and_event_bus_integration() {
    let mut bus = EventBus::new(8, 4, 2).expect("event bus");
    bus.begin_step(1);
    let sym = bus.intern("frame.ready").expect("intern");
    bus.publish::<u64>(sym, TaskId::new(0), 42)
        .expect("publish");
    let entries = bus.read::<u64>(sym).expect("read");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].0, TaskId::new(0));
    assert_eq!(*entries[0].1, 42);
    bus.end_step();

    let mut reg = DagRegistry::new("dyn");
    let task = reg
        .register("ping", |_ctx| Ok(TaskOutputs::single(7u64)))
        .expect("register");
    let compiled = Arc::new(reg.compile().expect("compile"));

    let mut dynamic = DynamicGraphs::new(4, 2).expect("dynamic graphs");
    dynamic.begin_step(1);
    let key = GraphKey::new("dyn/ping");
    let cached = dynamic
        .register(key.clone(), Arc::clone(&compiled), 1)
        .expect("register dynamic");
    assert!(cached.is_none(), "first registration should be queued");
    let activated = dynamic.activate_due();
    assert_eq!(activated.len(), 1);
    assert_eq!(activated[0].0, key);
    let handle = activated[0].1;
    dynamic.end_boundary();

    let runner = DagRunner::fast(2).expect("runner");
    let report = runner
        .run_compiled(dynamic.get(handle).expect("get"))
        .expect("run");
    assert_eq!(report.get::<u64>(task).as_deref(), Some(&7u64));

    dynamic.begin_step(2);
    dynamic.release(handle).expect("release");
    assert!(matches!(
        dynamic.get(handle),
        Err(DynamicError::GraphClosed { .. })
    ));
}

#[test]
fn heterogeneous_gpu_and_disk_execution() {
    let gpu = Arc::new(
        ThreadedExternalBackend::new(1, 8, |req| {
            let x = *req.payload.downcast_ref::<u64>().expect("gpu payload");
            std::thread::sleep(Duration::from_millis(2));
            Ok(TaskOutputs::single(x * 3))
        })
        .expect("gpu backend"),
    );
    let disk = Arc::new(
        ThreadedExternalBackend::new(1, 8, |req| {
            let x = *req.payload.downcast_ref::<u64>().expect("disk payload");
            std::thread::sleep(Duration::from_millis(2));
            Ok(TaskOutputs::single(x + 100))
        })
        .expect("disk backend"),
    );
    let router = Arc::new(
        ExternalRouter::new()
            .with_backend(DeviceClass::Gpu, gpu)
            .with_backend(DeviceClass::DiskIo, disk),
    );

    let runner = DagRunner::profiled(2).expect("runner");
    runner.attach_external_router(Arc::clone(&router));

    let mut graph = DagGraph::<()>::new("hetero");
    let root = graph
        .register("root", |_ctx| Ok(TaskOutputs::single(10u64)))
        .expect("root");
    let gpu_task = graph
        .register_external("gpu", DeviceClass::Gpu, &[root], move |ctx| {
            let v = *ctx.get::<u64>(root)?;
            Ok(ExternalSubmitRequest::typed(DeviceClass::Gpu, v))
        })
        .expect("gpu");
    let disk_task = graph
        .register_external("disk", DeviceClass::DiskIo, &[root], move |ctx| {
            let v = *ctx.get::<u64>(root)?;
            Ok(ExternalSubmitRequest::typed(DeviceClass::DiskIo, v))
        })
        .expect("disk");
    let merge = graph
        .register_with_deps("merge", &[gpu_task, disk_task], move |ctx| {
            let g = *ctx.get::<u64>(gpu_task)?;
            let d = *ctx.get::<u64>(disk_task)?;
            Ok(TaskOutputs::single(g + d))
        })
        .expect("merge");

    let compiled = graph.compile().expect("compile");
    let report = runner
        .run_compiled_with(&compiled, RunOptions::profiled())
        .expect("run");
    assert_eq!(report.get::<u64>(merge).as_deref(), Some(&140u64));
    assert_eq!(report.external_spans.len(), 2);

    router.shutdown();
}

#[test]
fn dag_error_runner_variant_and_compile_profiled() {
    use std::error::Error as _;

    let runner_err = DagRunnerError {
        workers: 4,
        message: "spawn denied".to_string(),
    };
    let dag_err: DagError = runner_err.clone().into();
    assert_eq!(dag_err, DagError::Runner(runner_err.clone()));
    assert_eq!(dag_err.to_string(), runner_err.to_string());
    assert!(dag_err.source().is_some());

    let mut graph = DagGraph::<u32>::new("profiled_builder");
    let root = graph
        .register("root", |ctx| {
            let input = *ctx.env::<u32>().expect("u32 input");
            Ok(TaskOutputs::single(input + 1))
        })
        .expect("register root");
    let compiled = graph.compile_profiled(2).expect("compile_profiled");
    assert_eq!(compiled.runner().mode(), DagRunnerMode::Profiled);
    let report = compiled
        .runner()
        .run_compiled_with(
            compiled.dag(),
            RunOptions {
                env: Some(Arc::new(41u32)),
                ..RunOptions::profiled()
            },
        )
        .expect("run profiled");
    assert_eq!(report.get::<u32>(root).as_deref(), Some(&42u32));
    assert!(!report.timings.is_empty());
}

#[cfg(feature = "viz")]
#[test]
fn viz_renders_three_lane_svg() {
    let gpu = Arc::new(
        ThreadedExternalBackend::new(1, 4, |req| {
            let x = *req.payload.downcast_ref::<u64>().expect("gpu payload");
            std::thread::sleep(Duration::from_millis(2));
            Ok(TaskOutputs::single(x + 1))
        })
        .expect("gpu backend"),
    );
    let compute = Arc::new(ComputeExecutor::try_new_external(2).expect("compute"));
    compute.set_trace_enabled(true);

    let router = Arc::new(ExternalRouter::new().with_backend(DeviceClass::Gpu, gpu));
    let runner = DagRunner::profiled(2).expect("runner");
    runner.attach_compute_executor(Arc::clone(&compute));
    runner.attach_external_router(Arc::clone(&router));

    let mut graph = DagGraph::<()>::new("viz");
    let root = graph
        .register("cpu", |_ctx| Ok(TaskOutputs::single(5u64)))
        .expect("cpu");
    let compute_ref = Arc::clone(&compute);
    let sharded = graph
        .register_with_deps("shards", &[root], move |ctx| {
            let v = *ctx.get::<u64>(root)?;
            compute_ref.run(4, |_s| {
                let _ = v.wrapping_mul(3);
            });
            Ok(TaskOutputs::single(v))
        })
        .expect("shards");
    let ext = graph
        .register_external("gpu", DeviceClass::Gpu, &[root], move |ctx| {
            let v = *ctx.get::<u64>(root)?;
            Ok(ExternalSubmitRequest::typed(DeviceClass::Gpu, v))
        })
        .expect("gpu");
    let _merge = graph
        .register_with_deps("merge", &[sharded, ext], move |ctx| {
            let a = *ctx.get::<u64>(sharded)?;
            let b = *ctx.get::<u64>(ext)?;
            Ok(TaskOutputs::single(a + b))
        })
        .expect("merge");

    let compiled = graph.compile().expect("compile");
    let report = runner
        .run_compiled_with(&compiled, RunOptions::profiled())
        .expect("run");

    let spans = compute.take_trace();
    let svg =
        render_run_svg(&report, &compiled, spans, Some("viz test")).expect("render_run_svg output");

    assert!(svg.starts_with("<svg"), "expected SVG root element");
    assert!(svg.contains("</svg>"), "expected closing SVG tag");
    assert!(svg.contains("viz test"), "expected title in SVG");
    assert!(svg.contains("util "), "expected summary utilization metric");
    assert!(svg.contains("conc "), "expected summary concurrency metric");
    assert!(
        svg.contains("Worker phase totals"),
        "expected wrapped worker phase totals section"
    );
    assert!(svg.contains("<title>"), "expected SVG tooltips");

    router.shutdown();
}

#[test]
fn typed_external_op_with_router_and_threaded_backend() {
    struct DoubleGpuOp;
    impl ExternalOp for DoubleGpuOp {
        type Req = u64;
        type Resp = u64;
        const CLASS: DeviceClass = DeviceClass::Gpu;
        const NAME: &'static str = "double_gpu";
    }

    struct BiasDiskOp;
    impl ExternalOp for BiasDiskOp {
        type Req = u64;
        type Resp = u64;
        const CLASS: DeviceClass = DeviceClass::DiskIo;
        const NAME: &'static str = "bias_disk";
    }

    let gpu = Arc::new(
        ThreadedExternalBackend::for_op::<DoubleGpuOp, _>(1, 8, |&x| Ok(x * 2))
            .expect("gpu op backend"),
    );
    let disk = Arc::new(
        ThreadedExternalBackend::for_op::<BiasDiskOp, _>(1, 8, |&x| Ok(x + 100))
            .expect("disk op backend"),
    );
    let router = Arc::new(
        ExternalRouter::new()
            .with_op::<DoubleGpuOp>(gpu)
            .with_op::<BiasDiskOp>(disk),
    );

    let runner = DagRunner::profiled(2).expect("runner");
    runner.attach_external_router(Arc::clone(&router));

    let mut graph = DagGraph::<()>::new("typed_ext");
    let root = graph
        .register("root", |_ctx| Ok(TaskOutputs::single(21u64)))
        .expect("root");
    let doubled = graph
        .register_external_op::<DoubleGpuOp, _>("gpu_double", &[root], &[], None, move |ctx| {
            Ok(*ctx.get::<u64>(root)?)
        })
        .expect("register gpu op");
    let biased = graph
        .register_external_op::<BiasDiskOp, _>(
            "disk_bias",
            &[doubled.task()],
            &[],
            Some(Duration::from_secs(1)),
            move |ctx| Ok(*ctx.get::<u64>(doubled.task())?),
        )
        .expect("register disk op");

    let compiled = graph.compile().expect("compile");
    let report = runner
        .run_compiled_with(&compiled, RunOptions::profiled())
        .expect("run");

    assert_eq!(report.get_output(biased).as_deref(), Some(&142u64));
    assert_eq!(report.external_spans.len(), 2);

    router.shutdown();
}

#[test]
fn dag_graph_with_typed_env_prevents_collision() {
    struct AppEnv {
        scale: u32,
        offset: u32,
    }

    let mut graph = DagGraph::<u32, AppEnv>::with_env("typed_env");
    let input = graph.register_input_with_env("input").expect("input");
    let scaled = graph
        .register_with_env("scale", &[input.task()], move |ctx, env| {
            let x = *ctx.get::<u32>(input.task())?;
            Ok(x * env.scale)
        })
        .expect("scale");
    let out = graph
        .register_with_env("offset", &[scaled.task()], move |ctx, env| {
            let x = *ctx.get::<u32>(scaled.task())?;
            Ok(x + env.offset)
        })
        .expect("offset");

    let run = graph.compile_run(2, out).expect("compile_run");
    let env = Arc::new(AppEnv {
        scale: 3,
        offset: 7,
    });
    assert_eq!(run.run_with_env(5, Arc::clone(&env)).expect("run 5"), 22);
    assert_eq!(
        run.run_report_with_env(10, env)
            .expect("run report 10")
            .get_output(out)
            .as_deref(),
        Some(&37u32)
    );
}

#[test]
fn typed_events_symbols_locks_and_scopes() {
    const TOPIC: EventTopic<u64> = EventTopic::new("frame", "score");
    const LOCK: ResourceLock = ResourceLock::new("gpu.queue");
    const SCOPE: ScopeName = ScopeName::new("world.state");
    const ENV_KEY: EnvKey<u64> = EnvKey::new();

    let mut bus = EventBus::new(8, 4, 2).expect("event bus");
    bus.begin_step(1);
    let sym: TypedSymbol<u64> = bus.intern_typed("entity.42").expect("intern_typed");
    bus.publish_typed(sym, TaskId::new(1), 99)
        .expect("publish_typed");
    let entries = bus.read_typed(sym).expect("read_typed");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].0, TaskId::new(1));
    assert_eq!(*entries[0].1, 99);
    bus.end_step();

    let mut reg = DagRegistry::new("typed_misc");
    let producer = reg
        .register_with_locks("producer", &[], &[LOCK], |ctx| {
            let bonus = *ctx.env_key(ENV_KEY)?;
            ctx.emit_topic(TOPIC, 10 + bonus)?;
            Ok(TaskOutputs::single(bonus))
        })
        .expect("producer");
    reg.emit_topic(producer, TOPIC);
    reg.set_phase(producer, shardag::graph::TaskPhase::Run);
    reg.declare_write_scope(producer, SCOPE);

    let consumer = reg
        .register("consumer", |ctx| {
            let events = ctx.events_topic(TOPIC)?;
            let sum: u64 = events.iter().map(|(_, v)| **v).sum();
            Ok(TaskOutputs::single(sum))
        })
        .expect("consumer");
    reg.join_topic(consumer, TOPIC);
    reg.set_phase(consumer, shardag::graph::TaskPhase::PostCommit);
    reg.declare_read_scope(consumer, SCOPE);

    let compiled = reg.compile().expect("compile");
    let runner = DagRunner::fast(2).expect("runner");
    let report = runner
        .run_compiled_with_env(&compiled, Arc::new(32u64))
        .expect("run");
    assert_eq!(report.get::<u64>(consumer).as_deref(), Some(&42u64));
}

#[test]
fn facade_exports_local_dispatch_active_and_retain_output() {
    assert!(!shardag::local_dispatch_active());

    let mut graph = DagGraph::<()>::new("pin");
    let seed = graph
        .register("seed", |_| Ok(TaskOutputs::single(123u64)))
        .unwrap();
    graph.retain_default_output(seed);
    let leaf = graph
        .register_with_deps("leaf", &[seed], move |ctx| {
            let v = *ctx.get::<u64>(seed)?;
            Ok(TaskOutputs::single(v + 1))
        })
        .unwrap();
    let compiled = graph.compile_default().unwrap();
    let report = compiled.run(()).unwrap();
    assert_eq!(report.get::<u64>(seed).as_deref(), Some(&123u64));
    assert_eq!(report.get::<u64>(leaf).as_deref(), Some(&124u64));
}

#[test]
fn dag_graph_owned_op_closure_pool_and_non_clone_take_output_owned() {
    #[derive(Debug, PartialEq, Eq)]
    struct UniqueHandle(u64);

    struct MoveOp;
    impl ExternalOp for MoveOp {
        type Req = UniqueHandle;
        type Resp = UniqueHandle;
        const CLASS: DeviceClass = DeviceClass::Custom(201);
        const NAME: &'static str = "move_op";
    }

    let owned_backend = Arc::new(
        ThreadedExternalBackend::for_op_owned::<MoveOp, _>(1, 4, |req| {
            let UniqueHandle(v) = req;
            Ok(UniqueHandle(v + 10))
        })
        .expect("owned backend"),
    );
    let closure_backend =
        Arc::new(ThreadedExternalBackend::for_closures(1, 4).expect("closure backend"));
    let router = Arc::new(
        ExternalRouter::new()
            .with_op::<MoveOp>(owned_backend)
            .with_backend(DeviceClass::Gpu, closure_backend),
    );

    let runner = DagRunner::new(2).expect("runner");
    runner.attach_external_router(Arc::clone(&router));

    let mut graph = DagGraph::<()>::new("p22_facade");
    let moved = graph
        .register_external_op_owned::<MoveOp, _>(
            "move_op",
            &[],
            &[],
            Some(Duration::from_secs(2)),
            |_| Ok(UniqueHandle(7)),
        )
        .expect("register_external_op_owned");
    let closed = graph
        .register_external_fn(
            "closure_job",
            DeviceClass::Gpu,
            &[moved.task()],
            &[],
            Some(Duration::from_secs(2)),
            move |ctx| {
                let v = ctx.get_output(moved)?.0;
                let captured = UniqueHandle(v * 3);
                Ok(move || {
                    let UniqueHandle(inner) = captured;
                    Ok(UniqueHandle(inner + 1))
                })
            },
        )
        .expect("register_external_fn");

    let compiled = graph.compile().expect("compile");
    let mut report = runner.run_compiled(&compiled).expect("run");

    // Failed type mismatch and held Arc keep the `!Clone` output intact.
    assert!(report.take_owned::<u64>(closed.task()).is_err());
    let held = report.get_output(closed).expect("held arc");
    assert!(report.take_output_owned(closed).is_err());
    drop(held);
    assert_eq!(
        report.take_output_owned(closed).expect("take_output_owned"),
        UniqueHandle(52)
    );

    // Ensure `OwnedReq`, `DynExternalJob`, and `ExternalCallHandle` are re-exported from prelude.
    let _req: OwnedReq<UniqueHandle> = OwnedReq::new(UniqueHandle(1));
    let _job: DynExternalJob = DynExternalJob::new(|| Ok(output(1u32)));
    let _handle_ty: Option<ExternalCallHandle<u32>> = None;

    router.shutdown();
}

#[test]
fn task_context_take_output_moves_unique_handle() {
    #[derive(Debug, PartialEq, Eq)]
    struct Sole(u64);

    let mut b = DagBuilder::new();
    let src_id = b.add("src", |_| Ok(output(Sole(99))));
    let src = Output::<Sole>::new(src_id);
    let dst_id = b.add_with_deps("dst", &[src_id], move |ctx| {
        let owned = ctx.take_output(src)?;
        Ok(output(owned.0 + 1))
    });
    let dst = Output::<u64>::new(dst_id);
    let compiled = CompiledDag::compile(&b.build().expect("build"));
    let report = DagRunner::new(1)
        .unwrap()
        .run_compiled(&compiled)
        .expect("run");
    assert_eq!(report.get_output(dst).as_deref(), Some(&100u64));
}

#[test]
fn compile_run_retains_non_leaf_output_and_validates_before_spawning() {
    let mut g = DagGraph::<u32>::new("non_leaf");
    let inp = g
        .register("in", |ctx| {
            let v = *ctx.env::<u32>().expect("u32 input");
            Ok(TaskOutputs::single(v))
        })
        .expect("input");
    let mid_id = g
        .register_with_deps("mid", &[inp], move |ctx| {
            Ok(TaskOutputs::single(*ctx.get::<u32>(inp)? + 10))
        })
        .expect("mid");
    let mid = Output::<u32>::new(mid_id);
    let _sink = g
        .register_with_deps("sink", &[mid.task()], move |ctx| {
            Ok(TaskOutputs::single(*ctx.get_output(mid)? + 1))
        })
        .expect("sink");
    let run = g.compile_run(1, mid).expect("compile_run non-leaf");
    assert_eq!(run.run(5).expect("run"), 15);

    let g_bad = DagGraph::<u32>::new("bad_out");
    let err = g_bad
        .compile_run(0, Output::<u32>::new(TaskId::new(99)))
        .err()
        .expect("missing task before runner spawn");
    assert!(matches!(
        err,
        DagError::Registry(RegistryError::Graph(
            shardag::GraphError::MissingTask { .. }
        ))
    ));
}

#[test]
fn dag_graph_vec_input_and_run_helpers_support_custom_env() {
    struct Scale(u32);

    let mut g = DagGraph::<Vec<u32>, Scale>::with_env("vec_env");
    let data = g.input("items").expect("input with custom env");
    let sum = g
        .register_with_env("sum", &[data.task()], move |ctx, scale| {
            let cols = ctx.get::<ShardColumns<u32>>(data.task())?;
            let total: u32 = cols.values().iter().copied().sum();
            Ok(total * scale.0)
        })
        .expect("sum");
    let run = g.compile_run(2, sum).expect("compile_run");

    assert_eq!(
        run.run_with_env(vec![1, 2, 3], Arc::new(Scale(10)))
            .expect("run_with_env"),
        60
    );
    assert_eq!(
        run.run_shared_with_env(Arc::new(vec![4, 5]), Arc::new(Scale(3)))
            .expect("run_shared_with_env"),
        27
    );

    // Non-env paths (`run_slice` / `run_shared`) also work on `GraphRun<Vec<T>, O, E>`.
    let mut g_plain = DagGraph::<Vec<u32>, Scale>::with_env("vec_plain");
    let data_plain = g_plain.input("items").expect("input plain");
    let raw_sum_id = g_plain
        .register_with_deps("raw_sum", &[data_plain.task()], move |ctx| {
            let cols = ctx.get::<ShardColumns<u32>>(data_plain.task())?;
            Ok(TaskOutputs::single(
                cols.values().iter().copied().sum::<u32>(),
            ))
        })
        .expect("raw_sum");
    let run_plain = g_plain
        .compile_run(2, Output::<u32>::new(raw_sum_id))
        .expect("compile_run plain");
    assert_eq!(run_plain.run_slice(&[2, 3, 4]).expect("run_slice"), 9);
    assert_eq!(
        run_plain
            .run_shared(Arc::new(vec![7, 8]))
            .expect("run_shared"),
        15
    );
}

#[test]
fn compile_run_owned_supports_non_clone_and_try_run_owned_preserves_error() {
    struct NoClone(u32);

    let mut g = DagGraph::<u32>::new("owned_run");
    let root = g
        .register("make", |ctx| {
            let v = *ctx.env::<u32>().expect("u32");
            Ok(TaskOutputs::single(NoClone(v + 7)))
        })
        .expect("make");
    let out = Output::<NoClone>::new(root);
    let run = g.compile_run_owned(1, out).expect("compile_run_owned");
    assert_eq!(run.run_owned(5).expect("run_owned").0, 12);
    assert_eq!(
        run.try_run_owned(9).expect("exec ok").expect("take ok").0,
        16
    );
}

#[test]
fn facade_reexports_preemption_and_subprocess_items() {
    use std::sync::atomic::AtomicBool;

    let _reason = PreemptReason::Compute;
    let _stop_mask = PREEMPT_STOP_MASK;
    let _bits = PREEMPT_BIT_COMPUTE
        | PREEMPT_BIT_HIGHER_PRIORITY
        | PREEMPT_BIT_CANCELLED
        | PREEMPT_BIT_TIMED_OUT
        | PREEMPT_BIT_SHUTDOWN;
    assert!(is_stopped_mask(PREEMPT_BIT_CANCELLED));
    assert!(!is_stopped_mask(PREEMPT_BIT_COMPUTE));
    let _ = _bits;
    let _cfg = SubprocessConfig::new("/bin/true");
    let _req = SubprocessRequest::new(vec![1u8, 2u8]);
    let _resp = SubprocessResponse { bytes: vec![3u8] };
    let _ctor: fn(SubprocessConfig) -> Result<SubprocessBackend, String> = SubprocessBackend::new;
    type HandlerFn = fn(&[u8]) -> Result<Vec<u8>, String>;
    let _loop_fn: fn(HandlerFn) -> std::io::Result<()> = run_subprocess_worker_loop;
    let _limit_fn: fn(usize, HandlerFn) -> std::io::Result<()> =
        run_subprocess_worker_loop_with_limit;
    type MuxHandlerFn = fn(&[u8], &AtomicBool) -> Result<Vec<u8>, String>;
    let _mux_fn: fn(usize, MuxHandlerFn) -> std::io::Result<()> =
        run_subprocess_multiplexed_worker_loop;
    let _mux_limit_fn: fn(usize, usize, MuxHandlerFn) -> std::io::Result<()> =
        run_subprocess_multiplexed_worker_loop_with_limit;
    let _aligned = AlignedAtomicU64::new(1);
    let _ = (
        _reason,
        _stop_mask,
        _cfg,
        _req,
        _resp,
        _ctor,
        _loop_fn,
        _limit_fn,
        _mux_fn,
        _mux_limit_fn,
        _aligned,
        core::any::type_name::<PreemptToken>(),
        core::any::type_name::<dyn CancelSignal>(),
        core::any::type_name::<DagTaskGroup>(),
        core::any::type_name::<DataHandle<u32>>(),
    );
}

#[test]
fn dag_graph_vec_input_zero_clone_and_shared_parity() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CLONES: AtomicUsize = AtomicUsize::new(0);

    #[derive(Debug, PartialEq, Eq)]
    struct Counted(u32);

    impl Clone for Counted {
        fn clone(&self) -> Self {
            CLONES.fetch_add(1, Ordering::Relaxed);
            Self(self.0)
        }
    }

    let mut g = DagGraph::<Vec<Counted>>::new("zero_clone");
    let data = g.input("items").expect("input");
    let sum = g
        .register_with_deps("sum", &[data.task()], move |ctx| {
            let cols = ctx.get::<ShardColumns<Counted>>(data.task())?;
            let total: u32 = cols.values().iter().map(|c| c.0).sum();
            Ok(TaskOutputs::single(total))
        })
        .expect("sum");
    let run = g.compile_run(2, Output::<u32>::new(sum)).expect("compile");

    CLONES.store(0, Ordering::Relaxed);
    assert_eq!(
        run.run(vec![Counted(1), Counted(2), Counted(3)]).unwrap(),
        6
    );
    assert_eq!(
        CLONES.load(Ordering::Relaxed),
        0,
        "run() must be zero-clone"
    );

    CLONES.store(0, Ordering::Relaxed);
    assert_eq!(run.run_owned(vec![Counted(4), Counted(5)]).unwrap(), 9);
    assert_eq!(
        CLONES.load(Ordering::Relaxed),
        0,
        "run_owned() must be zero-clone"
    );

    CLONES.store(0, Ordering::Relaxed);
    let rep = run.run_report(vec![Counted(7), Counted(8)]).unwrap();
    assert_eq!(*rep.get::<u32>(sum).unwrap(), 15);
    assert_eq!(
        CLONES.load(Ordering::Relaxed),
        0,
        "run_report() must be zero-clone"
    );

    CLONES.store(0, Ordering::Relaxed);
    assert_eq!(
        run.run_slice(&[Counted(2), Counted(3), Counted(4)])
            .unwrap(),
        9
    );
    assert_eq!(
        CLONES.load(Ordering::Relaxed),
        3,
        "run_slice() must clone each element exactly once"
    );

    // Parity methods on GraphRun<Vec<T>, O, E>.
    let shared_rep = run
        .run_shared_report(Arc::new(vec![Counted(10), Counted(20)]))
        .unwrap();
    assert_eq!(*shared_rep.get::<u32>(sum).unwrap(), 30);
    assert_eq!(
        run.run_shared_owned(Arc::new(vec![Counted(5), Counted(6)]))
            .unwrap(),
        11
    );
    assert_eq!(
        run.try_run_shared_owned(Arc::new(vec![Counted(8), Counted(9)]))
            .unwrap()
            .unwrap(),
        17
    );

    struct Mult(u32);
    let mut ge = DagGraph::<Vec<u32>, Mult>::with_env("shared_env_parity");
    let di = ge.input("items").expect("input");
    let prod = ge
        .register_with_env("prod", &[di.task()], move |ctx, m| {
            let cols = ctx.get::<ShardColumns<u32>>(di.task())?;
            Ok(cols.values().iter().copied().sum::<u32>() * m.0)
        })
        .expect("prod");
    let rune = ge.compile_run(2, prod).expect("compile");
    let er = rune
        .run_shared_report_with_env(Arc::new(vec![2, 3]), Arc::new(Mult(4)))
        .unwrap();
    assert_eq!(*er.get::<u32>(prod.task()).unwrap(), 20);
    assert_eq!(
        rune.run_shared_owned_with_env(Arc::new(vec![3, 4]), Arc::new(Mult(2)))
            .unwrap(),
        14
    );
    assert_eq!(
        rune.try_run_shared_owned_with_env(Arc::new(vec![1, 5]), Arc::new(Mult(5)))
            .unwrap()
            .unwrap(),
        30
    );

    // Mixing `DagGraph::input` with `input_projected` disables owned_input so both succeed.
    let mut gm = DagGraph::<Vec<u32>>::new("mixed_input_and_projected");
    let di_m = gm.input("owned").expect("input");
    let dp_m = gm
        .input_projected("proj", |v: &Vec<u32>| v.as_slice())
        .expect("input_projected");
    let both = gm
        .register_with_deps("both", &[di_m.task(), dp_m.task()], move |ctx| {
            let a: u32 = ctx
                .get::<ShardColumns<u32>>(di_m.task())?
                .values()
                .iter()
                .copied()
                .sum();
            let b: u32 = ctx
                .get::<ShardColumns<u32>>(dp_m.task())?
                .values()
                .iter()
                .copied()
                .sum();
            Ok(TaskOutputs::single(a + b))
        })
        .expect("both");
    let runm = gm
        .compile_run(2, Output::<u32>::new(both))
        .expect("compile mixed");
    assert_eq!(runm.run(vec![1, 2, 3]).expect("mixed run"), 12);
    assert_eq!(runm.run_slice(&[4, 5]).expect("mixed slice"), 18);
}
