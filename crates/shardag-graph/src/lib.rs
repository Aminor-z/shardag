//! Layer 1 (`shardag-graph`): pure-`std` DAG primitives, task contracts,
//! heterogeneous external-node descriptors, static/dynamic events,
//! deterministic sharding, stage planning, registry, and module composition.

pub mod events;
pub mod graph;
pub mod modules;
pub mod registry;
pub mod shard;
pub mod stage;
pub mod task;

pub use events::{EventBus, EventBusError, EventStore, EventTopic, SymbolHandle, TypedSymbol};
pub use graph::{
    Dag, DagBuilder, DagParts, DagPruneReason, EventEmit, EventJoin, EventMode, GraphError,
    RangedScope, TaskAccess, TaskPhase, WriteScope,
};
pub use modules::{DagModules, ModuleInfo, ModuleRegistry};
pub use registry::{
    DagRegistry, DagTaskGroup, DataBundle, DataBundleView, DataHandle, DataInput, DataKey,
    DataShard, RegistryError, ShardTaskGroup,
};
pub use shard::{
    DEFAULT_SHARD_TASKS, RangePlan, RangeSlice, SHARD_ITEMS_PER_WORKER, ShardClaimer, ShardColumns,
    ShardColumnsView, ShardCursor, ShardLayout, ShardLayoutError, ShardPart, ShardParts,
    ShardRange, ShardView, Sharded,
};
pub use stage::{ItemCost, ParallelPlan, StageAccess, StageLoad, StagePolicy};
pub use task::{
    AlignedAtomicU64, CancelFlagRef, CancelSignal, DEFAULT_OUTPUT, DagTask, DeviceClass,
    DynExternalJob, EnvKey, ExecKind, ExternalOp, ExternalPayload, ExternalPrepareFn,
    ExternalSubmitRequest, ExternalTask, LocalDispatchGuard, Output, OutputHandle, OutputId,
    OutputKey, OutputLayout, OutputLiveness, OutputSlot, OutputStore, OwnedReq,
    PREEMPT_BIT_CANCELLED, PREEMPT_BIT_COMPUTE, PREEMPT_BIT_HIGHER_PRIORITY, PREEMPT_BIT_SHUTDOWN,
    PREEMPT_BIT_TIMED_OUT, PREEMPT_JOB_TAG_MASK, PREEMPT_SCORE_SHIFT, PREEMPT_STOP_MASK,
    PreemptReason, PreemptToken, PruneReason, ResourceId, ResourceLock, ScopeName, SkipPolicy,
    TaskContext, TaskContinuation, TaskError, TaskId, TaskOutput, TaskOutputParts, TaskOutputs,
    TaskRegistration, TaskResult, TypedOutput, is_stopped_mask, local_dispatch_active,
    named_output, output, pack_preempt_score, pack_preempt_top_score, set_local_dispatch_active,
    validate_and_record_outputs, validate_and_record_outputs_ref, validate_task_outputs,
};
