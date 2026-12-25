//! Lightweight facade for the `shardag` workspace.
//!
//! Re-exports the four pure-`std` layers behind a single dependency:
//! - [`graph`] (`shardag-graph`): DAG primitives, sharding, stage planning, events, registry.
//! - [`plan`] (`shardag-plan`): deterministic static compilation & dynamic graph lifecycle.
//! - [`exec`] (`shardag-exec`): unified CPU, compute-shard, and heterogeneous external execution.
//! - `viz` (`shardag-viz`, enabled by default via the `viz` feature): profiling, timelines,
//!   and 3-lane Gantt SVG rendering.
//!
//! # Strong Identifier Separation
//!
//! `TaskId`, `ResourceId`, and `OutputId` are distinct newtypes and cannot be
//! mixed with each other or with raw `usize`:
//!
//! ```compile_fail
//! use shardag::{ResourceId, TaskId};
//! let t = TaskId::new(0);
//! let r: ResourceId = t;
//! let _ = r;
//! ```
//!
//! ```compile_fail
//! use shardag::TaskId;
//! let t: TaskId = 0usize;
//! let _ = t;
//! ```

pub use shardag_exec as exec;
pub use shardag_graph as graph;
pub use shardag_plan as plan;
#[cfg(feature = "viz")]
pub use shardag_viz as viz;

pub mod error;
pub mod graph_builder;
pub mod prelude;

// Local facade types.
pub use error::DagError;
pub use graph_builder::{DagGraph, GraphRun};

// Layer 1: shardag-graph
pub use shardag_graph::{
    AlignedAtomicU64, CancelSignal, DEFAULT_OUTPUT, Dag, DagBuilder, DagModules, DagRegistry,
    DagTaskGroup, DataHandle, DataInput, DeviceClass, DynExternalJob, EnvKey, EventBus,
    EventBusError, EventTopic, ExecKind, ExternalOp, ExternalPayload, ExternalSubmitRequest,
    GraphError, LocalDispatchGuard, Output, OutputHandle, OutputId, OutputKey, OwnedReq,
    PREEMPT_BIT_CANCELLED, PREEMPT_BIT_COMPUTE, PREEMPT_BIT_HIGHER_PRIORITY, PREEMPT_BIT_SHUTDOWN,
    PREEMPT_BIT_TIMED_OUT, PREEMPT_STOP_MASK, PreemptReason, PreemptToken, PruneReason,
    RegistryError, ResourceId, ResourceLock, ScopeName, ShardColumns, ShardLayout, Sharded,
    SkipPolicy, StageAccess, StageLoad, StagePolicy, SymbolHandle, TaskContext, TaskError, TaskId,
    TaskOutputs, TaskPhase, TaskRegistration, TaskResult, TypedOutput, TypedSymbol, WriteScope,
    is_stopped_mask, local_dispatch_active, named_output, output,
};

// Layer 2: shardag-plan
pub use shardag_plan::{
    CompileRegistryExt, CompiledDag, CompiledPlan, DynamicError, DynamicGraphs, GraphHandle,
    GraphId, GraphKey, PlanDiagnostics, compile_registry,
};

// Layer 3: shardag-exec
pub use shardag_exec::{
    AdmissionConfig, CompiledGraph, CompletionSink, ComputeExecutor, ComputeSpan, DagRunner,
    DagRunnerError, DagRunnerMode, ExternalBackend, ExternalCallHandle, ExternalQueue,
    ExternalResult, ExternalRouter, ExternalSpan, ExternalSubmission, Failure, FailurePolicy,
    ForkJoin, ForkJoinError, GraphEnv, HelpOutcome, ManualExternalBackend, OrderShim,
    PipelinedBackend, PipelinedCompletion, PipelinedRequest, PrunedTask, RunError, RunOptions,
    RunReport, SkipReason, SkippedTask, SubprocessBackend, SubprocessConfig, SubprocessRequest,
    SubprocessResponse, TaskTiming, TaskTraceGuard, ThreadedExternalBackend,
    ThreadedPipelinedBackend, WorkerPhase, WorkerSpan, compute_pool,
    run_subprocess_multiplexed_worker_loop, run_subprocess_multiplexed_worker_loop_with_limit,
    run_subprocess_worker_loop, run_subprocess_worker_loop_with_limit,
};

// Layer 4: shardag-viz (optional, default-enabled)
#[cfg(feature = "viz")]
pub use shardag_viz::parallel::{
    ComputeParentStats, DagParallelProfile, DagParallelSample, DagParallelSnapshot,
    DagParallelStats, DagTimeline, DagTimelineSegment, DagTimelineTask, DagWorkerStat,
    ExternalClassStats, ExternalTraceStats, WorkerTraceStats, WorkerTraceWorkerStat,
    summarize_compute_trace, summarize_compute_trace_for_job,
};
#[cfg(feature = "viz")]
pub use shardag_viz::profile::{DagGroupStats, DagNodeStats, DagProfile, DagProfileSnapshot};
#[cfg(feature = "viz")]
pub use shardag_viz::svg::{
    SvgOptions, render_run_svg, render_run_svg_with_workers, render_timeline_svg,
};
