//! Convenience prelude for common `shardag` workflows.

pub use crate::{
    CompileRegistryExt, CompiledDag, CompiledGraph, CompletionSink, ComputeExecutor, ComputeSpan,
    DEFAULT_OUTPUT, Dag, DagBuilder, DagError, DagGraph, DagModules, DagRegistry, DagRunner,
    DagRunnerError, DagRunnerMode, DeviceClass, DynamicError, DynamicGraphs, EventBus,
    EventBusError, ExecKind, ExternalBackend, ExternalPayload, ExternalQueue, ExternalResult,
    ExternalRouter, ExternalSpan, ExternalSubmission, ExternalSubmitRequest, FailurePolicy,
    ForkJoin, GraphHandle, GraphId, GraphKey, GraphRun, ManualExternalBackend, OrderShim, Output,
    OutputHandle, OutputId, OutputKey, PipelinedBackend, PipelinedCompletion, PipelinedRequest,
    PlanDiagnostics, PruneReason, RegistryError, RunError, RunOptions, RunReport, ShardColumns,
    ShardLayout, Sharded, SkipPolicy, SymbolHandle, TaskContext, TaskError, TaskId, TaskOutputs,
    TaskResult, TaskTiming, TaskTraceGuard, ThreadedExternalBackend, ThreadedPipelinedBackend,
    WorkerPhase, WorkerSpan, compile_registry, named_output, output,
};

#[cfg(feature = "viz")]
pub use crate::{
    ComputeParentStats, DagGroupStats, DagNodeStats, DagParallelProfile, DagParallelSnapshot,
    DagParallelStats, DagProfile, DagProfileSnapshot, DagTimeline, ExternalClassStats,
    ExternalTraceStats, SvgOptions, render_run_svg, render_timeline_svg, summarize_compute_trace,
};
