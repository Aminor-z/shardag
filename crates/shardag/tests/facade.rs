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
    bus.publish::<u64>(sym, 0, 42).expect("publish");
    let entries = bus.read::<u64>(sym).expect("read");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].0, 0);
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
    let svg = render_run_svg(&report, &compiled, spans, Some("viz test"))
        .expect("render_run_svg output");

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
