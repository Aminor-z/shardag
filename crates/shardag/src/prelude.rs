//! Convenience prelude for common `shardag` workflows.

pub use crate::{
    AdmissionConfig, AlignedAtomicU64, CancelSignal, CompileRegistryExt, CompiledDag,
    CompiledGraph, CompletionSink, ComputeExecutor, ComputeSpan, DEFAULT_OUTPUT, Dag, DagBuilder,
    DagError, DagGraph, DagModules, DagRegistry, DagRunner, DagRunnerError, DagRunnerMode,
    DagTaskGroup, DataHandle, DeviceClass, DynExternalJob, DynamicError, DynamicGraphs, EnvKey,
    EventBus, EventBusError, EventTopic, ExecKind, ExternalBackend, ExternalCallHandle, ExternalOp,
    ExternalPayload, ExternalQueue, ExternalResult, ExternalRouter, ExternalSpan,
    ExternalSubmission, ExternalSubmitRequest, Failure, FailurePolicy, ForkJoin, ForkJoinError,
    GraphEnv, GraphError, GraphHandle, GraphId, GraphKey, GraphRun, ManualExternalBackend,
    OrderShim, Output, OutputHandle, OutputId, OutputKey, OwnedReq, PREEMPT_BIT_CANCELLED,
    PREEMPT_BIT_COMPUTE, PREEMPT_BIT_HIGHER_PRIORITY, PREEMPT_BIT_SHUTDOWN, PREEMPT_BIT_TIMED_OUT,
    PREEMPT_STOP_MASK, PipelinedBackend, PipelinedCompletion, PipelinedRequest, PlanDiagnostics,
    PreemptReason, PreemptToken, PruneReason, RegistryError, ResourceId, ResourceLock, RunError,
    RunOptions, RunReport, ScopeName, ShardColumns, ShardLayout, Sharded, SkipPolicy,
    SubprocessBackend, SubprocessConfig, SubprocessRequest, SubprocessResponse, SymbolHandle,
    TaskContext, TaskError, TaskId, TaskOutputs, TaskRegistration, TaskResult, TaskTiming,
    TaskTraceGuard, ThreadedExternalBackend, ThreadedPipelinedBackend, TypedOutput, TypedSymbol,
    WorkerPhase, WorkerSpan, compile_registry, is_stopped_mask, local_dispatch_active,
    named_output, output, run_subprocess_multiplexed_worker_loop,
    run_subprocess_multiplexed_worker_loop_with_limit, run_subprocess_worker_loop,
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
