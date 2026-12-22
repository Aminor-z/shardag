# shardag

Pure-`std`, zero-dependency, deterministic sharded DAG execution engine for Rust (Edition 2024, MSRV 1.85).

## Architecture

`shardag` is organized as four focused library crates plus a thin default facade:

```text
                ┌─────────────────────────┐
                │        shardag          │  facade + DagGraph/GraphRun + prelude
                │  (default feat: `viz`)  │
                └────────────┬────────────┘
         ┌───────────┬───────┴────────┬───────────┐
         ▼           ▼                ▼           ▼
  shardag-graph  shardag-plan    shardag-exec  shardag-viz (opt)
  - DAG / tasks  - CompiledDag   - DagRunner   - DagProfile
  - sharding     - diagnostics   - ComputeExec - DagParallelStats
  - stage plan   - DynamicGraphs - hetero I/O  - DagTimeline
  - EventBus                     - ForkJoin    - 3-lane Gantt SVG
```

## Key Features

- **Deterministic static compilation**: topological ordering, weighted bottom-level priority hints, conflict/phase barriers, and compile-time `PlanDiagnostics`.
- **Refcounted output lifetimes**: `OutputLayout` + `OutputLiveness` release unconsumed and finished outputs immediately during execution.
- **Unified 3-plane execution**:
  - CPU DAG workers (`DagRunner`)
  - Lane-only data-plane `ComputeExecutor` whose shards are cooperatively helped by idle DAG workers
  - Heterogeneous external nodes (`DeviceClass::Gpu`, `DiskIo`, `NetIo`, `Custom(u16)`) routed via `ExternalRouter` (`ThreadedExternalBackend`, `ManualExternalBackend`, and cross-epoch `ExternalQueue`)
- **Static & bounded dynamic events**: compile-time event joins plus step-bounded `EventBus` with symbol interning and TTL reaping.
- **Dynamic sub-DAG lifecycle**: `DynamicGraphs` enforces step-boundary mutation, generation-checked `GraphHandle`s, template caching, and per-step activation caps.
- **Zero-overhead `Fast` / `Profiled` modes**: `DagRunner::fast(n)` avoids per-task clock reads; `DagRunner::profiled(n)` captures task timings, worker phase spans, critical path, and external wait spans.
- **Strong compile-time typing**: distinct `TaskId`/`ResourceId`/`OutputId` newtypes (never interchangeable with each other or raw `usize`), `TypedOutput<T>`, `EventTopic<T>`, `TypedSymbol<T>`, `ResourceLock`, `ScopeName`, `EnvKey<E>`, typed `ExternalOp` contracts (zero manual downcasting), and `DagGraph<I, E>`/`GraphRun<I, O, E>` separating per-run input from shared environment via `GraphEnv<I, E>`.
- **3-lane Gantt SVG visualization** (`viz` feature, enabled by default): renders CPU scheduler lanes, `ComputeExecutor` shard lanes, and heterogeneous external device lanes on one shared time axis.

## Quick Start

```rust
use shardag::prelude::*;

fn main() -> Result<(), DagError> {
    let mut graph = DagGraph::<u32>::new("demo");
    let seed = graph.register("seed", |ctx| {
        let input = *ctx.env::<u32>().expect("input");
        Ok(TaskOutputs::single(input + 10))
    })?;
    let out = graph.register_with_deps("double", &[seed], move |ctx| {
        let v = *ctx.get::<u32>(seed)?;
        Ok(TaskOutputs::single(v * 2))
    })?;

    let run = graph.compile_run::<u32>(2, Output::new(out))?;
    assert_eq!(run.run(5)?, 30);
    Ok(())
}
```

### Profiling & Gantt SVG Export

```rust
use shardag::prelude::*;

fn export_profiled_svg(graph: DagGraph<()>) -> Result<Option<String>, DagError> {
    let compiled = graph.compile_profiled(4)?;
    let report = compiled
        .runner()
        .run_compiled_with(compiled.dag(), RunOptions::profiled())?;
    Ok(render_run_svg(
        &report,
        compiled.dag(),
        Vec::new(),
        Some("shardag timeline"),
    ))
}
```

## Build & Run

```bash
# Test everything (including viz)
cargo test --workspace

# Check facade without viz
cargo check -p shardag --no-default-features

# Run the 3-plane heterogeneous Gantt SVG example
cargo run -p shardag --example hetero_gantt -- target/hetero_gantt.svg
```
