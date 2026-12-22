//! Convenience prelude for common `shardag` workflows.

pub use crate::{
    CompileRegistryExt, CompiledDag, CompiledGraph, ComputeExecutor, ComputeSpan,
    DEFAULT_OUTPUT, Dag, DagBuilder, DagError, DagGraph, DagModules, DagRegistry, DagRunner,
    DagRunnerError, DagRunnerMode, DeviceClass, DynamicError, DynamicGraphs, EventBus,
    EventBusError, ExecKind, ExternalBackend, ExternalPayload, ExternalResult, ExternalRouter,
    ExternalSpan, ExternalSubmitRequest, FailurePolicy, GraphHandle, GraphId, GraphKey, GraphRun,
    ManualExternalBackend, Output, OutputHandle, OutputId, OutputKey, PlanDiagnostics,
    PruneReason, RegistryError, RunError, RunOptions, RunReport, ShardColumns, ShardLayout,
    Sharded, SkipPolicy, SymbolHandle, TaskContext, TaskError, TaskId, TaskOutputs, TaskResult,
    TaskTiming, ThreadedExternalBackend, WorkerPhase, WorkerSpan, compile_registry, named_output,
    output,
};

#[cfg(feature = "viz")]
pub use crate::{
    ComputeParentStats, DagGroupStats, DagNodeStats, DagParallelProfile, DagParallelSnapshot,
    DagParallelStats, DagProfile, DagProfileSnapshot, DagTimeline, ExternalClassStats,
    ExternalTraceStats, SvgOptions, render_timeline_svg, summarize_compute_trace,
};
