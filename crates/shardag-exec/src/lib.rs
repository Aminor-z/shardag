//! Unified CPU, data-plane compute, and heterogeneous external DAG execution engine.

pub mod compiled_graph;
pub mod compute;
pub mod forkjoin;
pub mod hetero;
pub mod report;
pub mod runner;
pub mod subprocess;

pub use compiled_graph::{CompiledGraph, GraphEnv};
pub use compute::{
    ComputeExecutor, ComputeSpan, HelpOutcome, TaskTraceGuard, compute_pool, local_dispatch_active,
};
pub use forkjoin::{ForkJoin, ForkJoinError};
pub use hetero::{
    CompletionSink, ExternalBackend, ExternalCallHandle, ExternalQueue, ExternalResult,
    ExternalRouter, ExternalSubmission, ManualExternalBackend, PipelinedBackend,
    PipelinedCompletion, PipelinedRequest, ThreadedExternalBackend, ThreadedPipelinedBackend,
};
pub use report::{
    ExternalSpan, Failure, PrunedTask, RunError, RunReport, SkipReason, SkippedTask, TaskTiming,
    WorkerPhase, WorkerSpan,
};
pub use runner::{
    AdmissionConfig, DEFAULT_SHUTDOWN_TIMEOUT, DEFAULT_WAIT_TIMEOUT, DagRunner, DagRunnerError,
    DagRunnerMode, FailurePolicy, OrderShim, RunOptions,
};
pub use subprocess::{
    SubprocessBackend, SubprocessConfig, SubprocessRequest, SubprocessResponse,
    run_subprocess_multiplexed_worker_loop, run_subprocess_multiplexed_worker_loop_with_limit,
    run_subprocess_worker_loop, run_subprocess_worker_loop_with_limit,
};
