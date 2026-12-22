//! End-to-end heterogeneous 3-plane DAG example with Gantt SVG export.
//!
//! Runs a single compiled DAG exercising all three execution planes:
//! 1. **CPU scheduler plane**: root fan-out and final merge tasks on `DagRunner::profiled(4)`.
//! 2. **Compute data plane**: sharded work dispatched via an attached `ComputeExecutor`
//!    with tracing enabled so `ComputeSpan`s share the run's time axis.
//! 3. **Heterogeneous external plane**: `DeviceClass::Gpu` and `DeviceClass::DiskIo` nodes
//!    executed off the CPU pool by `ThreadedExternalBackend`s routed via `ExternalRouter`.
//!
//! Usage:
//! ```text
//! cargo run -p shardag --example hetero_gantt -- [output.svg]
//! ```

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use shardag::prelude::*;

fn spin_work(iters: usize) -> u64 {
    let mut acc: u64 = 0x9e37_79b9_7f4a_7c15;
    for i in 0..iters {
        acc = acc
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(i as u64 ^ 1);
    }
    acc
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_path = std::env::args()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("shardag_hetero_gantt.svg"));

    // Attach a lane-only ComputeExecutor to the profiled 4-worker DAG runner.
    let compute = Arc::new(ComputeExecutor::try_new_external(4)?);
    compute.set_trace_enabled(true);

    // Heterogeneous external backends: GPU + DiskIo.
    let gpu_backend = Arc::new(ThreadedExternalBackend::new(2, 16, |req| {
        let started = Instant::now();
        let value = *req
            .payload
            .downcast_ref::<u64>()
            .ok_or_else(|| TaskError::new("expected u64 GPU payload"))?;
        thread::sleep(Duration::from_millis(12));
        let out = spin_work(40_000) ^ value;
        let _ = started;
        Ok(TaskOutputs::single(out))
    })?);

    let disk_backend = Arc::new(ThreadedExternalBackend::new(1, 16, |req| {
        let value = *req
            .payload
            .downcast_ref::<u64>()
            .ok_or_else(|| TaskError::new("expected u64 DiskIo payload"))?;
        thread::sleep(Duration::from_millis(18));
        let out = value.rotate_left(7) ^ 0x517c_c1b7_2722_0a95;
        Ok(TaskOutputs::single(out))
    })?);

    let router = Arc::new(
        ExternalRouter::new()
            .with_backend(DeviceClass::Gpu, gpu_backend)
            .with_backend(DeviceClass::DiskIo, disk_backend),
    );

    let runner = DagRunner::profiled(4)?;
    runner.attach_compute_executor(Arc::clone(&compute));
    runner.attach_external_router(Arc::clone(&router));

    // Build a 3-plane DAG.
    let mut graph = DagGraph::<()>::new("hetero");
    let root = graph.register("cpu_root", |_ctx| {
        let seed = spin_work(20_000);
        Ok(TaskOutputs::single(seed))
    })?;

    let compute_for_task = Arc::clone(&compute);
    let sharded = graph.register_with_deps("compute_shards", &[root], move |ctx| {
        let seed = *ctx.get::<u64>(root)?;
        let shards = 12usize;
        let partial = Arc::new(std::sync::Mutex::new(Vec::with_capacity(shards)));
        compute_for_task.run(shards, |shard| {
            let v = spin_work(60_000 + (shard % 3) * 15_000) ^ seed ^ shard as u64;
            partial.lock().expect("partial lock").push(v);
        });
        let sum = partial
            .lock()
            .expect("partial lock")
            .iter()
            .copied()
            .fold(0u64, u64::wrapping_add);
        Ok(TaskOutputs::single(sum))
    })?;

    let gpu = graph.register_external("gpu_kernel", DeviceClass::Gpu, &[root], move |ctx| {
        let seed = *ctx.get::<u64>(root)?;
        Ok(ExternalSubmitRequest::new(DeviceClass::Gpu, Arc::new(seed)))
    })?;

    let disk = graph.register_external("disk_flush", DeviceClass::DiskIo, &[root], move |ctx| {
        let seed = *ctx.get::<u64>(root)?;
        Ok(ExternalSubmitRequest::new(DeviceClass::DiskIo, Arc::new(seed)))
    })?;

    let merge = graph.register_with_deps("cpu_merge", &[sharded, gpu, disk], move |ctx| {
        let a = *ctx.get::<u64>(sharded)?;
        let b = *ctx.get::<u64>(gpu)?;
        let c = *ctx.get::<u64>(disk)?;
        Ok(TaskOutputs::single(a ^ b ^ c))
    })?;

    let compiled = graph.compile()?;
    let options = RunOptions {
        collect_timings: true,
        collect_worker_trace: true,
        ..RunOptions::default()
    };
    let report = runner.run_compiled_with(&compiled, options)?;
    let result = *report
        .get::<u64>(merge)
        .ok_or("merge output missing")?;

    let compute_spans = compute.take_trace();
    let compute_summary = summarize_compute_trace(&compute_spans);
    let stats = DagParallelStats::from_report(&report, runner.workers())
        .ok_or("profiled run should yield DagParallelStats")?;

    let critical_path_names: Vec<String> = report
        .critical_path
        .iter()
        .map(|&id| compiled.task_key(id).to_string())
        .collect();

    let timeline =
        DagTimeline::from_report_with_names(&report, |id| compiled.task_key(id).to_string())
            .ok_or("profiled run should yield a DagTimeline")?;

    let svg_options = SvgOptions::from_dag(&compiled, &stats)
        .with_title("shardag heterogeneous 3-plane timeline")
        .with_critical_path(critical_path_names.clone())
        .with_compute_spans(compute_spans.clone());
    let svg = timeline.to_svg(&svg_options);
    std::fs::write(&out_path, &svg)?;

    println!("result: 0x{result:016x}");
    println!("elapsed: {:.2} ms", report.elapsed.as_secs_f64() * 1000.0);
    println!("critical_path: {:?}", critical_path_names);
    println!("external_spans: {}", report.external_spans.len());
    println!("compute_spans: {}", compute_spans.len());
    for entry in &compute_summary {
        println!(
            "  compute parent={} ({}): spans={} busy={:.2}ms wall={:.2}ms imbalance={:.2}",
            entry.parent,
            compiled.task_key(entry.parent),
            entry.spans,
            entry.busy.as_secs_f64() * 1000.0,
            entry.wall.as_secs_f64() * 1000.0,
            entry.imbalance,
        );
    }
    println!("svg: {} bytes -> {}", svg.len(), out_path.display());

    router.shutdown();
    Ok(())
}
