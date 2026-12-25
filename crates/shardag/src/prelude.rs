//! Convenience prelude for common `shardag` workflows.

pub use crate::{
    AdmissionConfig, CompileRegistryExt, CompiledDag, CompiledGraph, CompletionSink,
    ComputeExecutor, ComputeSpan, DEFAULT_OUTPUT, Dag, DagBuilder, DagError, DagGraph, DagModules,
    DagRegistry, DagRunner, DagRunnerError, DagRunnerMode, DeviceClass, DynExternalJob,
    DynamicError, DynamicGraphs, EnvKey, EventBus, EventBusError, EventTopic, ExecKind,
    ExternalBackend, ExternalCallHandle, ExternalOp, ExternalPayload, ExternalQueue,
    ExternalResult, ExternalRouter, ExternalSpan, ExternalSubmission, ExternalSubmitRequest,
    Failure, FailurePolicy, ForkJoin, ForkJoinError, GraphEnv, GraphError, GraphHandle, GraphId,
    GraphKey, GraphRun, ManualExternalBackend, OrderShim, Output, OutputHandle, OutputId,
    OutputKey, OwnedReq, PipelinedBackend, PipelinedCompletion, PipelinedRequest, PlanDiagnostics,
    PreemptReason, PruneReason, RegistryError, ResourceId, ResourceLock, RunError, RunOptions,
    RunReport, ScopeName, ShardColumns, ShardLayout, Sharded, SkipPolicy, SubprocessBackend,
    SubprocessConfig, SubprocessRequest, SubprocessResponse, SymbolHandle, TaskContext, TaskError,
    TaskId, TaskOutputs, TaskResult, TaskTiming, TaskTraceGuard, ThreadedExternalBackend,
    ThreadedPipelinedBackend, TypedOutput, TypedSymbol, WorkerPhase, WorkerSpan, compile_registry,
    local_dispatch_active, named_output, output, run_subprocess_worker_loop,
    run_subprocess_worker_loop_with_limit,
};

#[cfg(feature = "viz")]
pub use crate::{
    ComputeParentStats, DagGroupStats, DagNodeStats, DagParallelProfile, DagParallelSample,
    DagParallelSnapshot, DagParallelStats, DagProfile, DagProfileSnapshot, DagTimeline,
    DagTimelineSegment, DagTimelineTask, DagWorkerStat, ExternalClassStats, ExternalTraceStats,
    SvgOptions, WorkerTraceStats, WorkerTraceWorkerStat, render_run_svg,
    render_run_svg_with_workers, render_timeline_svg, summarize_compute_trace,
    summarize_compute_trace_for_job,
};
