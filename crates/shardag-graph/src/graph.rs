//! Mutable DAG builder, static dependency validation, phase/scope conflict
//! checks, and read-only validated [`Dag`] representation.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use crate::events::EventTopic;
use crate::task::{
    ClosureTask, ContinuationTask, DEFAULT_OUTPUT, DagTask, DeviceClass, ExternalPrepareFn,
    OutcomeTask, OutputHandle, OutputId, PruneReason, ResourceLock, ScopeName, SkipPolicy,
    TaskContext, TaskContinuation, TaskError, TaskId, TaskOutputs, TaskRegistration, TaskResult,
};

/// Event join completion semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventMode {
    /// Wait for all statically registered producers of `(event, key)`.
    AllProducers,
}

/// Static event emission declared by a task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventEmit {
    pub event: String,
    pub key: String,
}

/// Static event dependency declared by a task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventJoin {
    pub event: String,
    pub key: String,
}

/// Execution phase within a step.
///
/// Phases express ordering and access permissions (`Prepare`/`Arbitrate` are
/// read-only, `Run` writes staging, `Commit` is the sole authoritative write
/// sink, `PostCommit` runs after commit).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TaskPhase {
    Prepare,
    Arbitrate,
    Run,
    Commit,
    PostCommit,
}

impl TaskPhase {
    pub const ALL: [TaskPhase; 5] = [
        TaskPhase::Prepare,
        TaskPhase::Arbitrate,
        TaskPhase::Run,
        TaskPhase::Commit,
        TaskPhase::PostCommit,
    ];

    #[inline]
    pub const fn rank(self) -> u8 {
        match self {
            TaskPhase::Prepare => 0,
            TaskPhase::Arbitrate => 1,
            TaskPhase::Run => 2,
            TaskPhase::Commit => 3,
            TaskPhase::PostCommit => 4,
        }
    }

    #[inline]
    pub const fn access(self) -> TaskAccess {
        match self {
            TaskPhase::Prepare | TaskPhase::Arbitrate => TaskAccess::ReadOnly,
            TaskPhase::Run => TaskAccess::StagedWrite,
            TaskPhase::Commit | TaskPhase::PostCommit => TaskAccess::AuthoritativeWrite,
        }
    }
}

/// Declared access permission for a [`TaskPhase`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskAccess {
    ReadOnly,
    StagedWrite,
    AuthoritativeWrite,
}

/// Opaque write scope key checked for ordering conflicts at build time.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WriteScope(pub String);

impl WriteScope {
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into())
    }

    pub fn key(&self) -> &str {
        &self.0
    }
}

/// Read/write scope restricted to a stable half-open range `[start, end)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RangedScope {
    key: String,
    start: u32,
    end: u32,
}

impl RangedScope {
    /// Construct a half-open range `[start, end)`. Ranges with `start >= end`
    /// remain empty and never overlap any other scope.
    pub fn new(key: impl Into<String>, start: u32, end: u32) -> Self {
        Self {
            key: key.into(),
            start,
            end,
        }
    }

    pub fn key(&self) -> &str {
        &self.key
    }

    pub fn start(&self) -> u32 {
        self.start
    }

    pub fn end(&self) -> u32 {
        self.end
    }

    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.key == other.key
            && self.start < other.end
            && other.start < self.end
    }

    fn label(&self) -> String {
        format!("{}[{}..{})", self.key, self.start, self.end)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    MissingDependency {
        task: TaskId,
        dependency: TaskId,
    },
    DuplicateDependency {
        task: TaskId,
        dependency: TaskId,
    },
    PhaseOrder {
        task: TaskId,
        task_phase: TaskPhase,
        dependency: TaskId,
        dependency_phase: TaskPhase,
    },
    MissingPhase {
        task: TaskId,
    },
    MultipleCommitSinks {
        first: TaskId,
        second: TaskId,
    },
    ReadOnlyPhaseWrite {
        task: TaskId,
        phase: TaskPhase,
        scope: String,
    },
    WriteConflict {
        first: TaskId,
        second: TaskId,
        scope: String,
    },
    ReadWriteConflict {
        reader: TaskId,
        writer: TaskId,
        scope: String,
    },
    MissingProducer {
        task: TaskId,
        resource: String,
    },
    DuplicateProducer {
        resource: String,
        first: TaskId,
        second: TaskId,
    },
    Cycle {
        nodes: Vec<TaskId>,
    },
    UnknownTaskTag {
        task: TaskId,
        tag: String,
    },
    UnknownOutputTag {
        task: TaskId,
        tag: String,
    },
    MissingEventProducer {
        task: TaskId,
        event: String,
        key: String,
    },
    OutputCapacityExceeded,
    MissingTask {
        task: TaskId,
    },
    MissingOutputId {
        id: OutputId,
    },
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphError::MissingDependency { task, dependency } => {
                write!(f, "task {task} depends on missing task {dependency}")
            }
            GraphError::DuplicateDependency { task, dependency } => {
                write!(f, "task {task} has duplicate dependency on {dependency}")
            }
            GraphError::PhaseOrder {
                task,
                task_phase,
                dependency,
                dependency_phase,
            } => write!(
                f,
                "task {task} ({task_phase:?}) depends on later-phase task {dependency} ({dependency_phase:?})"
            ),
            GraphError::MissingPhase { task } => {
                write!(
                    f,
                    "task {task} is missing phase metadata; phased graphs require all tasks to declare a phase"
                )
            }
            GraphError::MultipleCommitSinks { first, second } => {
                write!(
                    f,
                    "phased graph has multiple commit sinks: {first}, {second}"
                )
            }
            GraphError::ReadOnlyPhaseWrite { task, phase, scope } => {
                write!(
                    f,
                    "read-only phase {phase:?} task {task} declared write to {scope:?}"
                )
            }
            GraphError::WriteConflict {
                first,
                second,
                scope,
            } => write!(
                f,
                "tasks {first} and {second} both write {scope:?} without an ordering dependency"
            ),
            GraphError::ReadWriteConflict {
                reader,
                writer,
                scope,
            } => write!(
                f,
                "task {reader} reads {scope:?} and task {writer} writes {scope:?} without an ordering dependency"
            ),
            GraphError::MissingProducer { task, resource } => {
                write!(
                    f,
                    "task {task} requires resource {resource:?} with no producer"
                )
            }
            GraphError::DuplicateProducer {
                resource,
                first,
                second,
            } => write!(
                f,
                "resource {resource:?} has multiple producers: {first}, {second}"
            ),
            GraphError::Cycle { nodes } => write!(f, "dependency cycle involving nodes: {nodes:?}"),
            GraphError::UnknownTaskTag { task, tag } => {
                write!(f, "task {task} waits on unknown task tag {tag:?}")
            }
            GraphError::UnknownOutputTag { task, tag } => {
                write!(f, "task {task} joins unknown output tag {tag:?}")
            }
            GraphError::MissingEventProducer { task, event, key } => {
                write!(
                    f,
                    "task {task} joins event {event:?}/{key:?} with no static producer"
                )
            }
            GraphError::OutputCapacityExceeded => {
                write!(f, "DAG output id space exhausted (u32::MAX outputs)")
            }
            GraphError::MissingTask { task } => write!(f, "task {task} does not exist"),
            GraphError::MissingOutputId { id } => write!(f, "output id {id} does not exist"),
        }
    }
}

impl std::error::Error for GraphError {}

/// Validated DAG ready to be compiled by `shardag-plan` (`CompiledDag::compile`).
#[derive(Clone)]
pub struct Dag {
    tasks: Vec<Arc<dyn DagTask>>,
    deps: Vec<Vec<TaskId>>,
    dep_outputs: Vec<Vec<(TaskId, String)>>,
    resources: Vec<Vec<String>>,
    resource_inputs: Vec<Vec<String>>,
    declared_outputs: Vec<Vec<String>>,
    output_names: Vec<Vec<String>>,
    retained_outputs: BTreeMap<TaskId, BTreeSet<String>>,
    id_names: Vec<String>,
    id_defaults: Vec<OutputId>,
    id_outputs: Vec<Vec<OutputId>>,
    id_deps: Vec<Vec<OutputId>>,
    retained_ids: BTreeSet<OutputId>,
    task_keys: Vec<String>,
    task_phases: Vec<Option<TaskPhase>>,
    phase_barriers: bool,
    conflict_phase_barriers: bool,
    writes: Vec<Vec<WriteScope>>,
    reads: Vec<Vec<String>>,
    range_writes: Vec<Vec<RangedScope>>,
    range_reads: Vec<Vec<RangedScope>>,
    priorities: Vec<u8>,
    priority_explicit: Vec<bool>,
    auto_priority: bool,
    skip: Vec<Option<SkipPolicy>>,
    task_tags: Vec<Vec<String>>,
    output_tags: Vec<(TaskId, String, String)>,
    after_task_tags: Vec<Vec<String>>,
    join_output_tags: Vec<Vec<String>>,
    event_emits: Vec<Vec<EventEmit>>,
    event_joins: Vec<Vec<EventJoin>>,
    event_modes: BTreeMap<String, EventMode>,
    pipe_resources: bool,
}

impl std::fmt::Debug for Dag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dag")
            .field("tasks", &self.tasks.len())
            .field("deps", &self.deps)
            .field("task_keys", &self.task_keys)
            .finish()
    }
}

/// Owned fields extracted from a validated [`Dag`] via [`Dag::into_parts`].
///
/// Exposed for zero-clone compilation in `shardag-plan`.
pub struct DagParts {
    pub tasks: Vec<Arc<dyn DagTask>>,
    pub deps: Vec<Vec<TaskId>>,
    pub dep_outputs: Vec<Vec<(TaskId, String)>>,
    pub resources: Vec<Vec<String>>,
    pub resource_inputs: Vec<Vec<String>>,
    pub declared_outputs: Vec<Vec<String>>,
    pub output_names: Vec<Vec<String>>,
    pub retained_outputs: BTreeMap<TaskId, BTreeSet<String>>,
    pub id_names: Vec<String>,
    pub id_defaults: Vec<OutputId>,
    pub id_outputs: Vec<Vec<OutputId>>,
    pub id_deps: Vec<Vec<OutputId>>,
    pub retained_ids: BTreeSet<OutputId>,
    pub task_keys: Vec<String>,
    pub task_phases: Vec<Option<TaskPhase>>,
    pub phase_barriers: bool,
    pub conflict_phase_barriers: bool,
    pub writes: Vec<Vec<WriteScope>>,
    pub reads: Vec<Vec<String>>,
    pub range_writes: Vec<Vec<RangedScope>>,
    pub range_reads: Vec<Vec<RangedScope>>,
    pub priorities: Vec<u8>,
    pub priority_explicit: Vec<bool>,
    pub auto_priority: bool,
    pub skip: Vec<Option<SkipPolicy>>,
    pub task_tags: Vec<Vec<String>>,
    pub output_tags: Vec<(TaskId, String, String)>,
    pub after_task_tags: Vec<Vec<String>>,
    pub join_output_tags: Vec<Vec<String>>,
    pub event_emits: Vec<Vec<EventEmit>>,
    pub event_joins: Vec<Vec<EventJoin>>,
    pub event_modes: BTreeMap<String, EventMode>,
    pub pipe_resources: bool,
}

impl Dag {
    pub fn into_parts(self) -> DagParts {
        DagParts {
            tasks: self.tasks,
            deps: self.deps,
            dep_outputs: self.dep_outputs,
            resources: self.resources,
            resource_inputs: self.resource_inputs,
            declared_outputs: self.declared_outputs,
            output_names: self.output_names,
            retained_outputs: self.retained_outputs,
            id_names: self.id_names,
            id_defaults: self.id_defaults,
            id_outputs: self.id_outputs,
            id_deps: self.id_deps,
            retained_ids: self.retained_ids,
            task_keys: self.task_keys,
            task_phases: self.task_phases,
            phase_barriers: self.phase_barriers,
            conflict_phase_barriers: self.conflict_phase_barriers,
            writes: self.writes,
            reads: self.reads,
            range_writes: self.range_writes,
            range_reads: self.range_reads,
            priorities: self.priorities,
            priority_explicit: self.priority_explicit,
            auto_priority: self.auto_priority,
            skip: self.skip,
            task_tags: self.task_tags,
            output_tags: self.output_tags,
            after_task_tags: self.after_task_tags,
            join_output_tags: self.join_output_tags,
            event_emits: self.event_emits,
            event_joins: self.event_joins,
            event_modes: self.event_modes,
            pipe_resources: self.pipe_resources,
        }
    }

    pub fn builder() -> DagBuilder {
        DagBuilder::new()
    }

    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    pub fn task(&self, id: TaskId) -> &Arc<dyn DagTask> {
        &self.tasks[id.index()]
    }

    pub fn tasks(&self) -> &[Arc<dyn DagTask>] {
        &self.tasks
    }

    pub fn has_external(&self) -> bool {
        self.tasks.iter().any(|t| t.is_external())
    }

    pub fn external_task_count(&self) -> usize {
        self.tasks.iter().filter(|t| t.is_external()).count()
    }

    pub fn dependencies(&self, id: TaskId) -> &[TaskId] {
        &self.deps[id.index()]
    }

    pub fn all_deps(&self) -> &[Vec<TaskId>] {
        &self.deps
    }

    pub fn dependency_outputs(&self, id: TaskId) -> &[(TaskId, String)] {
        &self.dep_outputs[id.index()]
    }

    pub fn all_dep_outputs(&self) -> &[Vec<(TaskId, String)>] {
        &self.dep_outputs
    }

    pub fn all_resources(&self) -> &[Vec<String>] {
        &self.resources
    }

    pub fn all_resource_inputs(&self) -> &[Vec<String>] {
        &self.resource_inputs
    }

    pub fn all_declared_outputs(&self) -> &[Vec<String>] {
        &self.declared_outputs
    }

    pub fn all_output_names(&self) -> &[Vec<String>] {
        &self.output_names
    }

    pub fn retained_outputs(&self) -> &BTreeMap<TaskId, BTreeSet<String>> {
        &self.retained_outputs
    }

    pub fn id_names(&self) -> &[String] {
        &self.id_names
    }

    pub fn id_defaults(&self) -> &[OutputId] {
        &self.id_defaults
    }

    pub fn id_outputs(&self) -> &[Vec<OutputId>] {
        &self.id_outputs
    }

    pub fn id_deps(&self) -> &[Vec<OutputId>] {
        &self.id_deps
    }

    pub fn retained_ids(&self) -> &BTreeSet<OutputId> {
        &self.retained_ids
    }

    pub fn name(&self, id: TaskId) -> &str {
        self.tasks[id.index()].name()
    }

    /// Stable task key used for logs, diagnostics, and deterministic ordering.
    pub fn task_key(&self, id: TaskId) -> &str {
        &self.task_keys[id.index()]
    }

    pub fn task_keys(&self) -> &[String] {
        &self.task_keys
    }

    pub fn task_phase(&self, id: TaskId) -> Option<TaskPhase> {
        self.task_phases[id.index()]
    }

    pub fn task_phases(&self) -> &[Option<TaskPhase>] {
        &self.task_phases
    }

    pub fn phase_barriers(&self) -> bool {
        self.phase_barriers
    }

    pub fn conflict_phase_barriers(&self) -> bool {
        self.conflict_phase_barriers
    }

    pub fn writes(&self, id: TaskId) -> &[WriteScope] {
        &self.writes[id.index()]
    }

    pub fn all_writes(&self) -> &[Vec<WriteScope>] {
        &self.writes
    }

    pub fn reads(&self, id: TaskId) -> &[String] {
        &self.reads[id.index()]
    }

    pub fn all_reads(&self) -> &[Vec<String>] {
        &self.reads
    }

    pub fn range_writes(&self, id: TaskId) -> &[RangedScope] {
        &self.range_writes[id.index()]
    }

    pub fn all_range_writes(&self) -> &[Vec<RangedScope>] {
        &self.range_writes
    }

    pub fn range_reads(&self, id: TaskId) -> &[RangedScope] {
        &self.range_reads[id.index()]
    }

    pub fn all_range_reads(&self) -> &[Vec<RangedScope>] {
        &self.range_reads
    }

    pub fn priorities(&self) -> &[u8] {
        &self.priorities
    }

    pub fn priority_explicit(&self) -> &[bool] {
        &self.priority_explicit
    }

    pub fn auto_priority(&self) -> bool {
        self.auto_priority
    }

    pub fn skip_policies(&self) -> &[Option<SkipPolicy>] {
        &self.skip
    }

    pub fn task_tags(&self) -> &[Vec<String>] {
        &self.task_tags
    }

    pub fn output_tags(&self) -> &[(TaskId, String, String)] {
        &self.output_tags
    }

    pub fn after_task_tags(&self) -> &[Vec<String>] {
        &self.after_task_tags
    }

    pub fn join_output_tags(&self) -> &[Vec<String>] {
        &self.join_output_tags
    }

    pub fn event_emits(&self) -> &[Vec<EventEmit>] {
        &self.event_emits
    }

    pub fn event_joins(&self) -> &[Vec<EventJoin>] {
        &self.event_joins
    }

    pub fn event_modes(&self) -> &BTreeMap<String, EventMode> {
        &self.event_modes
    }

    pub fn pipe_resources(&self) -> bool {
        self.pipe_resources
    }

    /// Debug helper: resolve an [`OutputId`] back to its registration name.
    pub fn output_name(&self, id: OutputId) -> Option<&str> {
        self.id_names.get(id.index()).map(String::as_str)
    }
}

/// Low-level DAG builder; prefer [`crate::DagRegistry`] when unique task names
/// or typed sharded data helpers are desired.
#[derive(Clone, Default)]
pub struct DagBuilder {
    namespace: String,
    tasks: Vec<Arc<dyn DagTask>>,
    deps: Vec<Vec<TaskId>>,
    dep_outputs: Vec<Vec<(TaskId, String)>>,
    resources: Vec<Vec<String>>,
    resource_inputs: Vec<Vec<String>>,
    declared_outputs: Vec<Vec<String>>,
    output_names: Vec<Vec<String>>,
    external_inputs: BTreeSet<String>,
    retained_outputs: BTreeMap<TaskId, BTreeSet<String>>,
    id_names: Vec<String>,
    id_defaults: Vec<OutputId>,
    id_outputs: Vec<Vec<OutputId>>,
    id_deps: Vec<Vec<OutputId>>,
    id_input_handles: Vec<(TaskId, OutputHandle)>,
    retained_id_handles: Vec<OutputHandle>,
    retained_ids: BTreeSet<OutputId>,
    task_keys: Vec<String>,
    task_phases: Vec<Option<TaskPhase>>,
    phase_barriers: bool,
    conflict_phase_barriers: bool,
    writes: Vec<Vec<WriteScope>>,
    reads: Vec<Vec<String>>,
    range_writes: Vec<Vec<RangedScope>>,
    range_reads: Vec<Vec<RangedScope>>,
    priorities: Vec<u8>,
    priority_explicit: Vec<bool>,
    auto_priority: bool,
    skip: Vec<Option<SkipPolicy>>,
    task_tags: Vec<Vec<String>>,
    output_tags: Vec<(TaskId, String, String)>,
    after_task_tags: Vec<Vec<String>>,
    join_output_tags: Vec<Vec<String>>,
    event_emits: Vec<Vec<EventEmit>>,
    event_joins: Vec<Vec<EventJoin>>,
    event_modes: BTreeMap<String, EventMode>,
    pipe_resources: bool,
    next_output_id: OutputId,
    output_capacity_exceeded: bool,
    invalid_task: Option<TaskId>,
    invalid_dependency: Option<(TaskId, TaskId)>,
    duplicate: Option<(TaskId, TaskId)>,
    checkpoint_depth: usize,
    skip_undo: Vec<(usize, Option<SkipPolicy>)>,
    priority_undo: Vec<(usize, u8, bool)>,
    phase_undo: Vec<(usize, Option<TaskPhase>)>,
    /// Undo log `(vec_kind, task_idx, prev_len)` for existing-task inner vecs.
    task_vec_undo: Vec<(u8, usize, usize)>,
    ext_inputs_undo: Vec<String>,
    retained_outputs_undo: Vec<(TaskId, String)>,
    retained_ids_undo: Vec<OutputId>,
    event_modes_undo: Vec<String>,
}

/// Lightweight snapshot allowing [`crate::DagModules`] to roll back a failed
/// or panicking module registration in O(mutations since checkpoint) without
/// cloning per-task vectors or metadata sets/maps.
pub(crate) struct BuilderCheckpoint {
    tasks_len: usize,
    id_names_len: usize,
    id_input_handles_len: usize,
    retained_id_handles_len: usize,
    output_tags_len: usize,
    skip_undo_len: usize,
    priority_undo_len: usize,
    phase_undo_len: usize,
    task_vec_undo_len: usize,
    ext_inputs_undo_len: usize,
    retained_outputs_undo_len: usize,
    retained_ids_undo_len: usize,
    event_modes_undo_len: usize,
    phase_barriers: bool,
    conflict_phase_barriers: bool,
    auto_priority: bool,
    pipe_resources: bool,
    next_output_id: OutputId,
    output_capacity_exceeded: bool,
    invalid_task: Option<TaskId>,
    invalid_dependency: Option<(TaskId, TaskId)>,
    duplicate: Option<(TaskId, TaskId)>,
}

impl DagBuilder {
    #[inline]
    fn record_vec_undo(&mut self, kind: u8, task_idx: usize, prev_len: usize) {
        if self.checkpoint_depth > 0 {
            self.task_vec_undo.push((kind, task_idx, prev_len));
        }
    }

    pub(crate) fn checkpoint(&mut self) -> BuilderCheckpoint {
        self.checkpoint_depth += 1;
        BuilderCheckpoint {
            tasks_len: self.tasks.len(),
            id_names_len: self.id_names.len(),
            id_input_handles_len: self.id_input_handles.len(),
            retained_id_handles_len: self.retained_id_handles.len(),
            output_tags_len: self.output_tags.len(),
            skip_undo_len: self.skip_undo.len(),
            priority_undo_len: self.priority_undo.len(),
            phase_undo_len: self.phase_undo.len(),
            task_vec_undo_len: self.task_vec_undo.len(),
            ext_inputs_undo_len: self.ext_inputs_undo.len(),
            retained_outputs_undo_len: self.retained_outputs_undo.len(),
            retained_ids_undo_len: self.retained_ids_undo.len(),
            event_modes_undo_len: self.event_modes_undo.len(),
            phase_barriers: self.phase_barriers,
            conflict_phase_barriers: self.conflict_phase_barriers,
            auto_priority: self.auto_priority,
            pipe_resources: self.pipe_resources,
            next_output_id: self.next_output_id,
            output_capacity_exceeded: self.output_capacity_exceeded,
            invalid_task: self.invalid_task,
            invalid_dependency: self.invalid_dependency,
            duplicate: self.duplicate,
        }
    }

    pub(crate) fn commit_checkpoint(&mut self, _cp: BuilderCheckpoint) {
        self.checkpoint_depth = self.checkpoint_depth.saturating_sub(1);
        if self.checkpoint_depth == 0 {
            self.skip_undo.clear();
            self.priority_undo.clear();
            self.phase_undo.clear();
            self.task_vec_undo.clear();
            self.ext_inputs_undo.clear();
            self.retained_outputs_undo.clear();
            self.retained_ids_undo.clear();
            self.event_modes_undo.clear();
        }
    }

    pub(crate) fn rollback(&mut self, cp: BuilderCheckpoint) {
        let n = cp.tasks_len;
        self.tasks.truncate(n);
        self.deps.truncate(n);
        self.dep_outputs.truncate(n);
        self.resources.truncate(n);
        self.resource_inputs.truncate(n);
        self.declared_outputs.truncate(n);
        self.output_names.truncate(n);
        self.id_defaults.truncate(n);
        self.id_outputs.truncate(n);
        self.id_deps.truncate(n);
        self.task_keys.truncate(n);
        self.writes.truncate(n);
        self.reads.truncate(n);
        self.range_writes.truncate(n);
        self.range_reads.truncate(n);
        self.skip.truncate(n);
        self.task_tags.truncate(n);
        self.after_task_tags.truncate(n);
        self.join_output_tags.truncate(n);
        self.event_emits.truncate(n);
        self.event_joins.truncate(n);
        for (kind, idx, prev_len) in self.task_vec_undo.drain(cp.task_vec_undo_len..).rev() {
            if idx >= n {
                continue;
            }
            match kind {
                0 => self.deps[idx].truncate(prev_len),
                1 => self.dep_outputs[idx].truncate(prev_len),
                2 => self.writes[idx].truncate(prev_len),
                3 => self.reads[idx].truncate(prev_len),
                4 => self.range_writes[idx].truncate(prev_len),
                5 => self.range_reads[idx].truncate(prev_len),
                6 => self.task_tags[idx].truncate(prev_len),
                7 => self.after_task_tags[idx].truncate(prev_len),
                8 => self.join_output_tags[idx].truncate(prev_len),
                9 => self.event_emits[idx].truncate(prev_len),
                10 => self.event_joins[idx].truncate(prev_len),
                _ => {}
            }
        }
        self.id_names.truncate(cp.id_names_len);
        self.id_input_handles.truncate(cp.id_input_handles_len);
        self.retained_id_handles
            .truncate(cp.retained_id_handles_len);
        self.output_tags.truncate(cp.output_tags_len);
        self.priorities.truncate(n);
        self.priority_explicit.truncate(n);
        self.task_phases.truncate(n);
        for (idx, prev) in self.skip_undo.drain(cp.skip_undo_len..).rev() {
            if idx < self.skip.len() {
                self.skip[idx] = prev;
            }
        }
        for (idx, prev_prio, prev_explicit) in
            self.priority_undo.drain(cp.priority_undo_len..).rev()
        {
            if idx < self.priorities.len() {
                self.priorities[idx] = prev_prio;
                self.priority_explicit[idx] = prev_explicit;
            }
        }
        for (idx, prev) in self.phase_undo.drain(cp.phase_undo_len..).rev() {
            if idx < self.task_phases.len() {
                self.task_phases[idx] = prev;
            }
        }
        for key in self.ext_inputs_undo.drain(cp.ext_inputs_undo_len..).rev() {
            self.external_inputs.remove(&key);
        }
        for (task, name) in self
            .retained_outputs_undo
            .drain(cp.retained_outputs_undo_len..)
            .rev()
        {
            if let Some(names) = self.retained_outputs.get_mut(&task) {
                names.remove(&name);
                if names.is_empty() {
                    self.retained_outputs.remove(&task);
                }
            }
        }
        for key in self
            .retained_ids_undo
            .drain(cp.retained_ids_undo_len..)
            .rev()
        {
            self.retained_ids.remove(&key);
        }
        for key in self.event_modes_undo.drain(cp.event_modes_undo_len..).rev() {
            self.event_modes.remove(&key);
        }
        self.checkpoint_depth = self.checkpoint_depth.saturating_sub(1);
        if self.checkpoint_depth == 0 {
            self.skip_undo.clear();
            self.priority_undo.clear();
            self.phase_undo.clear();
            self.task_vec_undo.clear();
            self.ext_inputs_undo.clear();
            self.retained_outputs_undo.clear();
            self.retained_ids_undo.clear();
            self.event_modes_undo.clear();
        }
        self.phase_barriers = cp.phase_barriers;
        self.conflict_phase_barriers = cp.conflict_phase_barriers;
        self.auto_priority = cp.auto_priority;
        self.pipe_resources = cp.pipe_resources;
        self.next_output_id = cp.next_output_id;
        self.output_capacity_exceeded = cp.output_capacity_exceeded;
        self.invalid_task = cp.invalid_task;
        self.invalid_dependency = cp.invalid_dependency;
        self.duplicate = cp.duplicate;
    }

    pub fn new() -> Self {
        Self::default()
    }

    /// Prefix task names with a registry namespace.
    pub fn set_namespace(&mut self, namespace: impl Into<String>) {
        self.namespace = namespace.into();
    }

    fn qualify(&self, name: &str) -> String {
        qualify_name(&self.namespace, name)
    }

    pub fn task_key(&self, task: TaskId) -> Option<&str> {
        self.task_keys.get(task.index()).map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    pub fn add<F>(&mut self, name: &str, f: F) -> TaskId
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.add_with_deps(name, &[], f)
    }

    pub fn add_with_deps<F>(&mut self, name: &str, deps: &[TaskId], f: F) -> TaskId
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        self.add_with_output_deps(name, &outputs, &[], f)
    }

    pub fn add_with_resources<F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        resources: &[&str],
        f: F,
    ) -> TaskId
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        self.add_with_output_deps(name, &outputs, resources, f)
    }

    pub fn add_with_locks<F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        locks: &[ResourceLock],
        f: F,
    ) -> TaskId
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        let names: Vec<&str> = locks.iter().map(|lock| lock.as_str()).collect();
        self.add_with_resources(name, deps, &names, f)
    }

    pub fn add_with_output_deps<F>(
        &mut self,
        name: &str,
        deps: &[(TaskId, &str)],
        resources: &[&str],
        f: F,
    ) -> TaskId
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        let name = self.qualify(name);
        let name = name.as_str();
        self.push_task(
            name,
            deps,
            resources,
            Arc::new(ClosureTask {
                name: name.to_string(),
                f,
            }),
        )
    }

    /// Add a heterogeneous external node that prepares an external request on
    /// CPU and waits for completion outside the CPU worker pool.
    pub fn add_external(
        &mut self,
        name: &str,
        class: DeviceClass,
        deps: &[TaskId],
        prepare: ExternalPrepareFn,
    ) -> TaskId {
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        self.add_external_full(name, class, &outputs, &[], prepare)
    }

    /// Add a heterogeneous external node with explicit output dependencies and locks.
    pub fn add_external_full(
        &mut self,
        name: &str,
        class: DeviceClass,
        deps: &[(TaskId, &str)],
        resources: &[&str],
        prepare: ExternalPrepareFn,
    ) -> TaskId {
        let name = self.qualify(name);
        let name = name.as_str();
        let task = <dyn DagTask>::new_external(name, class, prepare);
        self.push_task(name, deps, resources, task)
    }

    pub fn add_with_skip<F, S, D>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        f: F,
        skip_if: S,
        default_outputs: D,
    ) -> TaskId
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
        S: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        D: Fn() -> TaskOutputs + Send + Sync + 'static,
    {
        let id = self.add_with_deps(name, deps, f);
        self.set_skip_policy(id, SkipPolicy::new(skip_if, default_outputs));
        id
    }

    pub fn add_with_skip_ctx<F, S, D>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        f: F,
        skip_if: S,
        default_outputs: D,
    ) -> TaskId
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
        S: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        D: Fn(&TaskContext) -> TaskOutputs + Send + Sync + 'static,
    {
        let id = self.add_with_deps(name, deps, f);
        self.set_skip_policy(id, SkipPolicy::with_context(skip_if, default_outputs));
        id
    }

    pub fn add_prunable<F>(&mut self, name: &str, deps: &[TaskId], f: F) -> TaskId
    where
        F: Fn(&TaskContext) -> TaskResult + Send + Sync + 'static,
    {
        self.add_prunable_full(name, deps, &[], f)
    }

    pub fn add_prunable_full<F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        resources: &[&str],
        f: F,
    ) -> TaskId
    where
        F: Fn(&TaskContext) -> TaskResult + Send + Sync + 'static,
    {
        let name = self.qualify(name);
        let name = name.as_str();
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        self.push_task(
            name,
            &outputs,
            resources,
            Arc::new(OutcomeTask {
                name: name.to_string(),
                f,
            }),
        )
    }

    pub fn add_continuation_full<F>(
        &mut self,
        name: &str,
        deps: &[(TaskId, &str)],
        resources: &[&str],
        f: F,
    ) -> TaskId
    where
        F: Fn(&TaskContext, Option<TaskContinuation>) -> TaskResult + Send + Sync + 'static,
    {
        let name = self.qualify(name);
        let name = name.as_str();
        self.push_task(
            name,
            deps,
            resources,
            Arc::new(ContinuationTask {
                name: name.to_string(),
                f,
            }),
        )
    }

    fn push_task(
        &mut self,
        name: &str,
        deps: &[(TaskId, &str)],
        resources: &[&str],
        task: Arc<dyn DagTask>,
    ) -> TaskId {
        let id = TaskId::new(self.tasks.len());
        let default_id = self.alloc_output(&format!("{name}.{DEFAULT_OUTPUT}"));
        let mut dep_ids = Vec::new();
        let mut requirements: Vec<(TaskId, String)> = Vec::new();
        if deps.len() > 8 {
            let mut dep_seen = HashSet::with_capacity(deps.len());
            let mut req_seen: HashSet<(TaskId, &str)> = HashSet::with_capacity(deps.len());
            for &(dep, output) in deps {
                if dep_seen.insert(dep) {
                    dep_ids.push(dep);
                }
                if req_seen.insert((dep, output)) {
                    requirements.push((dep, output.to_string()));
                } else {
                    self.duplicate = Some((id, dep));
                }
            }
        } else {
            for &(dep, output) in deps {
                if !dep_ids.contains(&dep) {
                    dep_ids.push(dep);
                }
                if requirements.iter().any(|(d, o)| *d == dep && o == output) {
                    self.duplicate = Some((id, dep));
                } else {
                    requirements.push((dep, output.to_string()));
                }
            }
        }
        self.tasks.push(task);
        self.deps.push(dep_ids);
        self.dep_outputs.push(requirements);

        let mut names: Vec<String> = resources.iter().map(|s| s.to_string()).collect();
        names.sort();
        names.dedup();
        self.resources.push(names);
        self.resource_inputs.push(Vec::new());
        self.declared_outputs.push(Vec::new());
        self.output_names.push(Vec::new());
        self.id_defaults.push(default_id);
        self.id_outputs.push(Vec::new());
        self.id_deps.push(Vec::new());
        self.task_keys.push(name.to_string());
        self.task_phases.push(None);
        self.writes.push(Vec::new());
        self.reads.push(Vec::new());
        self.range_writes.push(Vec::new());
        self.range_reads.push(Vec::new());
        self.priorities.push(0);
        self.priority_explicit.push(false);
        self.skip.push(None);
        self.task_tags.push(Vec::new());
        self.after_task_tags.push(Vec::new());
        self.join_output_tags.push(Vec::new());
        self.event_emits.push(Vec::new());
        self.event_joins.push(Vec::new());
        id
    }

    fn alloc_output(&mut self, debug_name: &str) -> OutputId {
        if self.output_capacity_exceeded {
            return OutputId::MAX;
        }
        let id = self.next_output_id;
        match self.next_output_id.raw().checked_add(1) {
            Some(next) => self.next_output_id = OutputId::from_u32(next),
            None => self.output_capacity_exceeded = true,
        }
        self.id_names.push(debug_name.to_string());
        id
    }

    fn push_id_task_inner<B, R>(
        &mut self,
        name: &str,
        inputs: &[OutputHandle],
        outputs: &[&str],
        locks: &[&str],
        build: B,
        make_task: impl FnOnce(String, R) -> Arc<dyn DagTask>,
    ) -> TaskRegistration
    where
        B: FnOnce(TaskRegistration) -> R,
    {
        let name = self.qualify(name);
        let name = name.as_str();
        let id = TaskId::new(self.tasks.len());
        let default_id = self.alloc_output(&format!("{name}.{DEFAULT_OUTPUT}"));
        let mut handles = Vec::with_capacity(outputs.len());
        let mut output_ids = Vec::with_capacity(outputs.len());
        let mut output_names = Vec::with_capacity(outputs.len());
        for &name_out in outputs {
            let output_id = self.alloc_output(&format!("{name}.{name_out}"));
            handles.push(OutputHandle::new(output_id, id));
            output_ids.push(output_id);
            output_names.push(name_out.to_string());
        }
        let registration = TaskRegistration {
            task: id,
            default: OutputHandle::new(default_id, id),
            outputs: handles,
            output_names,
        };
        let built = build(registration.clone());

        let mut dep_ids = Vec::new();
        let mut id_deps = Vec::new();
        for handle in inputs {
            self.id_input_handles.push((id, *handle));
        }
        if inputs.len() > 8 {
            let mut dep_seen = HashSet::with_capacity(inputs.len());
            let mut id_seen = HashSet::with_capacity(inputs.len());
            for handle in inputs {
                if dep_seen.insert(handle.producer()) {
                    dep_ids.push(handle.producer());
                }
                if id_seen.insert(handle.id()) {
                    id_deps.push(handle.id());
                }
            }
        } else {
            for handle in inputs {
                if !dep_ids.contains(&handle.producer()) {
                    dep_ids.push(handle.producer());
                }
                if !id_deps.contains(&handle.id()) {
                    id_deps.push(handle.id());
                }
            }
        }

        self.tasks.push(make_task(name.to_string(), built));
        self.deps.push(dep_ids);
        self.dep_outputs.push(Vec::new());
        let mut lock_names: Vec<String> = locks.iter().map(|s| s.to_string()).collect();
        lock_names.sort();
        lock_names.dedup();
        self.resources.push(lock_names);
        self.resource_inputs.push(Vec::new());
        self.declared_outputs.push(Vec::new());
        self.output_names.push(registration.output_names.clone());
        self.id_defaults.push(default_id);
        self.id_outputs.push(output_ids);
        self.id_deps.push(id_deps);
        self.task_keys.push(name.to_string());
        self.task_phases.push(None);
        self.writes.push(Vec::new());
        self.reads.push(Vec::new());
        self.range_writes.push(Vec::new());
        self.range_reads.push(Vec::new());
        self.priorities.push(0);
        self.priority_explicit.push(false);
        self.skip.push(None);
        self.task_tags.push(Vec::new());
        self.after_task_tags.push(Vec::new());
        self.join_output_tags.push(Vec::new());
        self.event_emits.push(Vec::new());
        self.event_joins.push(Vec::new());
        registration
    }

    pub fn add_id_task<B, F>(
        &mut self,
        name: &str,
        inputs: &[OutputHandle],
        outputs: &[&str],
        locks: &[&str],
        build: B,
    ) -> TaskRegistration
    where
        B: FnOnce(TaskRegistration) -> F,
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.push_id_task_inner(name, inputs, outputs, locks, build, |name, f| {
            Arc::new(ClosureTask { name, f })
        })
    }

    pub fn add_id_prunable_task<B, F>(
        &mut self,
        name: &str,
        inputs: &[OutputHandle],
        outputs: &[&str],
        locks: &[&str],
        build: B,
    ) -> TaskRegistration
    where
        B: FnOnce(TaskRegistration) -> F,
        F: Fn(&TaskContext) -> TaskResult + Send + Sync + 'static,
    {
        self.push_id_task_inner(name, inputs, outputs, locks, build, |name, f| {
            Arc::new(OutcomeTask { name, f })
        })
    }

    /// Register a heterogeneous external node addressed by [`OutputHandle`]s.
    pub fn add_id_external_task<B>(
        &mut self,
        name: &str,
        class: DeviceClass,
        inputs: &[OutputHandle],
        outputs: &[&str],
        locks: &[&str],
        build: B,
    ) -> TaskRegistration
    where
        B: FnOnce(TaskRegistration) -> ExternalPrepareFn,
    {
        self.push_id_task_inner(name, inputs, outputs, locks, build, |name, prepare| {
            <dyn DagTask>::new_external(name, class, prepare)
        })
    }

    pub fn add_resource_task<F>(
        &mut self,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        locks: &[&str],
        f: F,
    ) -> TaskId
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        let id = self.add_with_output_deps(name, &[], locks, f);
        let mut in_names: Vec<String> = inputs.iter().map(|s| s.to_string()).collect();
        in_names.sort();
        in_names.dedup();
        let mut out_names: Vec<String> = outputs.iter().map(|s| s.to_string()).collect();
        out_names.sort();
        out_names.dedup();
        self.resource_inputs[id.index()] = in_names;
        self.declared_outputs[id.index()] = out_names.clone();
        self.output_names[id.index()] = out_names;
        id
    }

    pub fn declare_external_resource(&mut self, resource: &str) {
        if !self.external_inputs.contains(resource) {
            let key = resource.to_string();
            if self.checkpoint_depth > 0 {
                self.ext_inputs_undo.push(key.clone());
            }
            self.external_inputs.insert(key);
        }
    }

    pub fn add_dependency(&mut self, task: TaskId, dependency: TaskId) {
        self.add_output_dependency(task, dependency, DEFAULT_OUTPUT)
    }

    pub fn add_output_dependency(&mut self, task: TaskId, dependency: TaskId, output: &str) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        if dependency.index() >= self.tasks.len() {
            self.invalid_dependency = Some((task, dependency));
            return;
        }
        let idx = task.index();
        if !self.deps[idx].contains(&dependency) {
            let prev = self.deps[idx].len();
            self.record_vec_undo(0, idx, prev);
            self.deps[idx].push(dependency);
        }
        if self.dep_outputs[idx]
            .iter()
            .any(|(d, o)| *d == dependency && o == output)
        {
            self.duplicate = Some((task, dependency));
        } else {
            let prev = self.dep_outputs[idx].len();
            self.record_vec_undo(1, idx, prev);
            self.dep_outputs[idx].push((dependency, output.to_string()));
        }
    }

    pub fn retain_output(&mut self, task: TaskId, output: &str) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let names = self.retained_outputs.entry(task).or_default();
        if !names.contains(output) {
            let owned = output.to_string();
            if self.checkpoint_depth > 0 {
                self.retained_outputs_undo.push((task, owned.clone()));
            }
            names.insert(owned);
        }
    }

    pub fn retain_default_output(&mut self, task: TaskId) {
        self.retain_output(task, DEFAULT_OUTPUT);
    }

    pub fn retain_id_output(&mut self, handle: OutputHandle) {
        self.retained_id_handles.push(handle);
        if self.retained_ids.insert(handle.id()) && self.checkpoint_depth > 0 {
            self.retained_ids_undo.push(handle.id());
        }
    }

    pub fn tag_task(&mut self, task: TaskId, tags: &[&str]) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        for tag in tags {
            if !self.task_tags[idx].iter().any(|existing| existing == tag) {
                let prev = self.task_tags[idx].len();
                self.record_vec_undo(6, idx, prev);
                self.task_tags[idx].push(tag.to_string());
            }
        }
    }

    pub fn tag_output(&mut self, task: TaskId, output: &str, tags: &[&str]) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        for tag in tags {
            self.output_tags
                .push((task, output.to_string(), tag.to_string()));
        }
    }

    pub fn after_task_tag(&mut self, task: TaskId, tag: &str) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        if !self.after_task_tags[idx]
            .iter()
            .any(|existing| existing == tag)
        {
            let prev = self.after_task_tags[idx].len();
            self.record_vec_undo(7, idx, prev);
            self.after_task_tags[idx].push(tag.to_string());
        }
    }

    pub fn join_output_tag(&mut self, task: TaskId, tag: &str) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        if !self.join_output_tags[idx]
            .iter()
            .any(|existing| existing == tag)
        {
            let prev = self.join_output_tags[idx].len();
            self.record_vec_undo(8, idx, prev);
            self.join_output_tags[idx].push(tag.to_string());
        }
    }

    pub fn set_auto_priority(&mut self, enabled: bool) {
        self.auto_priority = enabled;
    }

    pub fn set_priority(&mut self, task: TaskId, priority: u8) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        if self.checkpoint_depth > 0 {
            self.priority_undo
                .push((idx, self.priorities[idx], self.priority_explicit[idx]));
        }
        self.priorities[idx] = priority;
        self.priority_explicit[idx] = true;
    }

    pub fn set_skip_policy(&mut self, task: TaskId, policy: SkipPolicy) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        let prev = self.skip[idx].replace(policy);
        if self.checkpoint_depth > 0 {
            self.skip_undo.push((idx, prev));
        }
    }

    pub fn set_phase(&mut self, task: TaskId, phase: TaskPhase) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        let prev = self.task_phases[idx].replace(phase);
        if self.checkpoint_depth > 0 {
            self.phase_undo.push((idx, prev));
        }
    }

    pub fn declare_write(&mut self, task: TaskId, scope: &str) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        let scope = WriteScope::new(scope);
        if !self.writes[idx].contains(&scope) {
            let prev = self.writes[idx].len();
            self.record_vec_undo(2, idx, prev);
            self.writes[idx].push(scope);
        }
    }

    pub fn declare_write_scope(&mut self, task: TaskId, scope: ScopeName) {
        self.declare_write(task, scope.as_str());
    }

    pub fn declare_read(&mut self, task: TaskId, scope: &str) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        if !self.reads[idx].iter().any(|existing| existing == scope) {
            let prev = self.reads[idx].len();
            self.record_vec_undo(3, idx, prev);
            self.reads[idx].push(scope.to_string());
        }
    }

    pub fn declare_read_scope(&mut self, task: TaskId, scope: ScopeName) {
        self.declare_read(task, scope.as_str());
    }

    pub fn declare_write_range(&mut self, task: TaskId, scope: &str, start: u32, end: u32) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        let range = RangedScope::new(scope, start, end);
        if !self.range_writes[idx].contains(&range) {
            let prev = self.range_writes[idx].len();
            self.record_vec_undo(4, idx, prev);
            self.range_writes[idx].push(range);
        }
    }

    pub fn declare_read_range(&mut self, task: TaskId, scope: &str, start: u32, end: u32) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        let range = RangedScope::new(scope, start, end);
        if !self.range_reads[idx].contains(&range) {
            let prev = self.range_reads[idx].len();
            self.record_vec_undo(5, idx, prev);
            self.range_reads[idx].push(range);
        }
    }

    pub fn enforce_phase_barriers(&mut self) {
        self.phase_barriers = true;
        self.conflict_phase_barriers = false;
    }

    pub fn enforce_conflict_phase_barriers(&mut self) {
        self.phase_barriers = false;
        self.conflict_phase_barriers = true;
    }

    pub fn emit_event(&mut self, task: TaskId, event: &str, key: &str) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        let emit = EventEmit {
            event: event.to_string(),
            key: key.to_string(),
        };
        if !self.event_emits[idx].contains(&emit) {
            let prev = self.event_emits[idx].len();
            self.record_vec_undo(9, idx, prev);
            self.event_emits[idx].push(emit);
        }
        if !self.event_modes.contains_key(event) {
            let event_key = event.to_string();
            if self.checkpoint_depth > 0 {
                self.event_modes_undo.push(event_key.clone());
            }
            self.event_modes.insert(event_key, EventMode::AllProducers);
        }
    }

    pub fn emit_topic<T>(&mut self, task: TaskId, topic: EventTopic<T>) {
        self.emit_event(task, topic.event(), topic.key());
    }

    pub fn join_event(&mut self, task: TaskId, event: &str, key: &str) {
        if task.index() >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let idx = task.index();
        let join = EventJoin {
            event: event.to_string(),
            key: key.to_string(),
        };
        if !self.event_joins[idx].contains(&join) {
            let prev = self.event_joins[idx].len();
            self.record_vec_undo(10, idx, prev);
            self.event_joins[idx].push(join);
        }
        if !self.event_modes.contains_key(event) {
            let event_key = event.to_string();
            if self.checkpoint_depth > 0 {
                self.event_modes_undo.push(event_key.clone());
            }
            self.event_modes.insert(event_key, EventMode::AllProducers);
        }
    }

    pub fn join_topic<T>(&mut self, task: TaskId, topic: EventTopic<T>) {
        self.join_event(task, topic.event(), topic.key());
    }

    pub fn use_pipes(&mut self, enabled: bool) {
        self.pipe_resources = enabled;
    }

    pub fn build(self) -> Result<Dag, GraphError> {
        if let Some(task) = self.invalid_task {
            return Err(GraphError::MissingTask { task });
        }
        if let Some((task, dependency)) = self.invalid_dependency {
            return Err(GraphError::MissingDependency { task, dependency });
        }
        if self.output_capacity_exceeded {
            return Err(GraphError::OutputCapacityExceeded);
        }

        let DagBuilder {
            namespace: _,
            tasks,
            mut deps,
            mut dep_outputs,
            resources,
            resource_inputs,
            declared_outputs,
            output_names,
            external_inputs,
            retained_outputs,
            id_names,
            id_defaults,
            id_outputs,
            id_deps,
            id_input_handles,
            retained_id_handles,
            retained_ids,
            task_keys,
            task_phases,
            phase_barriers,
            conflict_phase_barriers,
            writes,
            reads,
            range_writes,
            range_reads,
            priorities,
            priority_explicit,
            auto_priority,
            skip,
            task_tags,
            mut output_tags,
            after_task_tags,
            join_output_tags,
            event_emits,
            event_joins,
            event_modes,
            pipe_resources,
            ..
        } = self;

        let n = tasks.len();
        // Validate task and output ID bounds before any lowering pass indexes by them.
        for (task_idx, task_deps) in deps.iter().enumerate() {
            let task = TaskId::new(task_idx);
            for &dep in task_deps {
                if dep.index() >= n {
                    return Err(GraphError::MissingDependency {
                        task,
                        dependency: dep,
                    });
                }
            }
        }
        for (task_idx, reqs) in dep_outputs.iter().enumerate() {
            let task = TaskId::new(task_idx);
            for (producer, _) in reqs {
                if producer.index() >= n {
                    return Err(GraphError::MissingDependency {
                        task,
                        dependency: *producer,
                    });
                }
            }
        }
        if let Some((task, dependency)) = self.duplicate {
            return Err(GraphError::DuplicateDependency { task, dependency });
        }
        // Build O(1) owner table for output-id handle validation.
        let mut output_owner = vec![TaskId::MAX; id_names.len()];
        for (task_idx, &default_id) in id_defaults.iter().enumerate() {
            if let Some(slot) = output_owner.get_mut(default_id.index()) {
                *slot = TaskId::new(task_idx);
            }
        }
        for (task_idx, ids) in id_outputs.iter().enumerate() {
            let task = TaskId::new(task_idx);
            for &oid in ids {
                if let Some(slot) = output_owner.get_mut(oid.index()) {
                    *slot = task;
                }
            }
        }
        for (task, handle) in id_input_handles {
            let producer = handle.producer();
            let oid = handle.id();
            if producer.index() >= n {
                return Err(GraphError::MissingDependency {
                    task,
                    dependency: producer,
                });
            }
            if output_owner.get(oid.index()).copied() != Some(producer) {
                return Err(GraphError::MissingOutputId { id: oid });
            }
        }
        for handle in retained_id_handles {
            let producer = handle.producer();
            let oid = handle.id();
            if producer.index() >= n {
                return Err(GraphError::MissingTask { task: producer });
            }
            if output_owner.get(oid.index()).copied() != Some(producer) {
                return Err(GraphError::MissingOutputId { id: oid });
            }
        }
        let mut dep_stamp = vec![0u32; n];
        let mut dep_gen = 0u32;

        // Resource producers: each resource may have at most one producer.
        let mut producers: HashMap<&str, TaskId> = HashMap::new();
        for (task_idx, outputs) in declared_outputs.iter().enumerate() {
            let task = TaskId::new(task_idx);
            for output in outputs {
                if let Some(first) = producers.insert(output.as_str(), task) {
                    return Err(GraphError::DuplicateProducer {
                        resource: output.clone(),
                        first,
                        second: task,
                    });
                }
            }
        }

        // Resource inputs -> producer dependency edges.
        for (task_idx, inputs) in resource_inputs.iter().enumerate() {
            if inputs.is_empty() {
                continue;
            }
            let task = TaskId::new(task_idx);
            let mark = stamp_existing(&deps[task_idx], &mut dep_stamp, &mut dep_gen);
            let existing_outputs = &dep_outputs[task_idx];
            let mut seen_outputs: Option<HashSet<(TaskId, &str)>> =
                if inputs.len() + existing_outputs.len() > 8 {
                    Some(
                        existing_outputs
                            .iter()
                            .map(|(p, r)| (*p, r.as_str()))
                            .collect(),
                    )
                } else {
                    None
                };
            let mut added_outputs: Vec<(TaskId, String)> = Vec::new();
            for resource in inputs {
                match producers.get(resource.as_str()) {
                    Some(&producer) => {
                        if producer == task {
                            return Err(GraphError::Cycle { nodes: vec![task] });
                        }
                        if dep_stamp[producer.index()] != mark {
                            dep_stamp[producer.index()] = mark;
                            deps[task_idx].push(producer);
                        }
                        let is_new = match seen_outputs.as_mut() {
                            Some(set) => set.insert((producer, resource.as_str())),
                            None => {
                                !existing_outputs
                                    .iter()
                                    .any(|(p, r)| *p == producer && r == resource)
                                    && !added_outputs
                                        .iter()
                                        .any(|(p, r)| *p == producer && r == resource)
                            }
                        };
                        if is_new {
                            added_outputs.push((producer, resource.clone()));
                        }
                    }
                    None if external_inputs.contains(resource) => {}
                    None => {
                        return Err(GraphError::MissingProducer {
                            task,
                            resource: resource.clone(),
                        });
                    }
                }
            }
            drop(seen_outputs);
            if !added_outputs.is_empty() {
                dep_outputs[task_idx].extend(added_outputs);
            }
        }

        // Task tag joins.
        let mut task_tag_members: HashMap<&str, Vec<TaskId>> = HashMap::new();
        for (task_idx, tags) in task_tags.iter().enumerate() {
            let task = TaskId::new(task_idx);
            for tag in tags {
                task_tag_members.entry(tag.as_str()).or_default().push(task);
            }
        }
        for (task_idx, tags) in after_task_tags.iter().enumerate() {
            if tags.is_empty() {
                continue;
            }
            let task = TaskId::new(task_idx);
            let mark = stamp_existing(&deps[task_idx], &mut dep_stamp, &mut dep_gen);
            for tag in tags {
                let members = task_tag_members.get(tag.as_str()).ok_or_else(|| {
                    GraphError::UnknownTaskTag {
                        task,
                        tag: tag.clone(),
                    }
                })?;
                for &member in members {
                    if member != task && dep_stamp[member.index()] != mark {
                        dep_stamp[member.index()] = mark;
                        deps[task_idx].push(member);
                    }
                }
            }
        }

        // Output tag joins: dedup lazily in place preserving first-seen order.
        if output_tags.len() > 1 {
            let mut seen: HashSet<(TaskId, &str, &str)> = HashSet::with_capacity(output_tags.len());
            let mut keep = Vec::with_capacity(output_tags.len());
            for (task, output, tag) in &output_tags {
                keep.push(seen.insert((*task, output.as_str(), tag.as_str())));
            }
            drop(seen);
            let mut iter = keep.into_iter();
            output_tags.retain(|_| iter.next().unwrap_or(false));
        }
        let mut output_tag_members: HashMap<&str, Vec<(TaskId, &str)>> = HashMap::new();
        for (task, output, tag) in &output_tags {
            output_tag_members
                .entry(tag.as_str())
                .or_default()
                .push((*task, output.as_str()));
        }
        for (task_idx, tags) in join_output_tags.iter().enumerate() {
            if tags.is_empty() {
                continue;
            }
            let task = TaskId::new(task_idx);
            let mark = stamp_existing(&deps[task_idx], &mut dep_stamp, &mut dep_gen);
            let total_members: usize = tags
                .iter()
                .filter_map(|t| output_tag_members.get(t.as_str()).map(Vec::len))
                .sum();
            let use_out_set = dep_outputs[task_idx].len() + total_members > 8;
            let mut out_seen: HashSet<(TaskId, &str)> = if use_out_set {
                dep_outputs[task_idx]
                    .iter()
                    .map(|(p, o)| (*p, o.as_str()))
                    .collect()
            } else {
                HashSet::new()
            };
            let mut extra_outputs: Vec<(TaskId, &str)> = Vec::new();
            for tag in tags {
                let members = output_tag_members.get(tag.as_str()).ok_or_else(|| {
                    GraphError::UnknownOutputTag {
                        task,
                        tag: tag.clone(),
                    }
                })?;
                for &(producer, output) in members {
                    if producer == task {
                        continue;
                    }
                    if dep_stamp[producer.index()] != mark {
                        dep_stamp[producer.index()] = mark;
                        deps[task_idx].push(producer);
                    }
                    let missing = if use_out_set {
                        out_seen.insert((producer, output))
                    } else {
                        !dep_outputs[task_idx]
                            .iter()
                            .any(|(p, o)| *p == producer && o == output)
                            && !extra_outputs.contains(&(producer, output))
                    };
                    if missing {
                        extra_outputs.push((producer, output));
                    }
                }
            }
            drop(out_seen);
            for (producer, output) in extra_outputs {
                dep_outputs[task_idx].push((producer, output.to_string()));
            }
        }

        // Static event edges.
        let mut event_producers: HashMap<(&str, &str), Vec<TaskId>> = HashMap::new();
        for (task_idx, emits) in event_emits.iter().enumerate() {
            let task = TaskId::new(task_idx);
            for emit in emits {
                let list = event_producers
                    .entry((emit.event.as_str(), emit.key.as_str()))
                    .or_default();
                if list.last() != Some(&task) {
                    list.push(task);
                }
            }
        }
        for (task_idx, joins) in event_joins.iter().enumerate() {
            if joins.is_empty() {
                continue;
            }
            let task = TaskId::new(task_idx);
            let mark = stamp_existing(&deps[task_idx], &mut dep_stamp, &mut dep_gen);
            for join in joins {
                let members = event_producers
                    .get(&(join.event.as_str(), join.key.as_str()))
                    .ok_or_else(|| GraphError::MissingEventProducer {
                        task,
                        event: join.event.clone(),
                        key: join.key.clone(),
                    })?;
                for &producer in members {
                    if producer != task && dep_stamp[producer.index()] != mark {
                        dep_stamp[producer.index()] = mark;
                        deps[task_idx].push(producer);
                    }
                }
            }
        }

        // Pipe: order same-resource tasks by (phase rank if phased, priority desc, task_key asc).
        if pipe_resources {
            let has_phases = task_phases.iter().any(Option::is_some);
            let mut resource_users: BTreeMap<&str, Vec<TaskId>> = BTreeMap::new();
            for (task_idx, task_resources) in resources.iter().enumerate() {
                let task = TaskId::new(task_idx);
                for resource in task_resources {
                    resource_users
                        .entry(resource.as_str())
                        .or_default()
                        .push(task);
                }
            }
            for mut users in resource_users.into_values() {
                users.sort_by(|&a, &b| {
                    let phase_ord = if has_phases {
                        task_phases[a.index()]
                            .map_or(u8::MAX, TaskPhase::rank)
                            .cmp(&task_phases[b.index()].map_or(u8::MAX, TaskPhase::rank))
                    } else {
                        std::cmp::Ordering::Equal
                    };
                    phase_ord
                        .then_with(|| priorities[b.index()].cmp(&priorities[a.index()]))
                        .then_with(|| task_keys[a.index()].cmp(&task_keys[b.index()]))
                });
                for pair in users.windows(2) {
                    let (before, after) = (pair[0], pair[1]);
                    if before != after && !deps[after.index()].contains(&before) {
                        deps[after.index()].push(before);
                    }
                }
            }
        }

        // Phased graphs: all or none; no backward edges; single commit sink.
        let has_phases = task_phases.iter().any(Option::is_some);
        if has_phases {
            if let Some(task) = task_phases
                .iter()
                .position(Option::is_none)
                .map(TaskId::new)
            {
                return Err(GraphError::MissingPhase { task });
            }
            let mut commit_sink = None;
            for (task_idx, phase) in task_phases.iter().enumerate() {
                let task = TaskId::new(task_idx);
                if *phase == Some(TaskPhase::Commit) {
                    if let Some(first) = commit_sink {
                        return Err(GraphError::MultipleCommitSinks {
                            first,
                            second: task,
                        });
                    }
                    commit_sink = Some(task);
                }
            }
            for (task_idx, task_deps) in deps.iter().enumerate() {
                let task = TaskId::new(task_idx);
                let task_phase = task_phases[task_idx].expect("phases validated complete");
                for &dependency in task_deps {
                    let dependency_phase =
                        task_phases[dependency.index()].expect("phases validated complete");
                    if dependency_phase.rank() > task_phase.rank() {
                        return Err(GraphError::PhaseOrder {
                            task,
                            task_phase,
                            dependency,
                            dependency_phase,
                        });
                    }
                }
            }
            if phase_barriers {
                let mut by_phase: [Vec<TaskId>; 5] = Default::default();
                for (task_idx, phase) in task_phases.iter().enumerate() {
                    let task = TaskId::new(task_idx);
                    by_phase[phase.expect("phases validated complete").rank() as usize].push(task);
                }
                for (task_idx, phase) in task_phases.iter().enumerate() {
                    let task = TaskId::new(task_idx);
                    let rank = phase.expect("phases validated complete").rank() as usize;
                    if rank == 0 {
                        continue;
                    }
                    let mark = stamp_existing(&deps[task_idx], &mut dep_stamp, &mut dep_gen);
                    // Link only to the nearest preceding non-empty phase; earlier
                    // phases are ordered transitively without redundant edges.
                    if let Some(earlier) = by_phase[..rank]
                        .iter()
                        .rev()
                        .find(|members| !members.is_empty())
                    {
                        for &dependency in earlier {
                            if dependency != task && dep_stamp[dependency.index()] != mark {
                                dep_stamp[dependency.index()] = mark;
                                deps[task_idx].push(dependency);
                            }
                        }
                    }
                }
            } else if conflict_phase_barriers {
                let mut by_phase: [Vec<TaskId>; 5] = Default::default();
                for (task_idx, phase) in task_phases.iter().enumerate() {
                    let task = TaskId::new(task_idx);
                    by_phase[phase.expect("phases validated complete").rank() as usize].push(task);
                }
                let mut plain_writers: HashMap<&str, Vec<(u8, TaskId)>> = HashMap::new();
                let mut plain_readers: HashMap<&str, Vec<(u8, TaskId)>> = HashMap::new();
                let mut ranged_writers: HashMap<&str, Vec<(u8, TaskId, &RangedScope)>> =
                    HashMap::new();
                let mut ranged_readers: HashMap<&str, Vec<(u8, TaskId, &RangedScope)>> =
                    HashMap::new();
                for (rank, members) in by_phase.iter().enumerate() {
                    let rank = rank as u8;
                    for &task in members {
                        for w in &writes[task.index()] {
                            plain_writers.entry(w.key()).or_default().push((rank, task));
                        }
                        for r in &reads[task.index()] {
                            plain_readers
                                .entry(r.as_str())
                                .or_default()
                                .push((rank, task));
                        }
                        for rw in &range_writes[task.index()] {
                            if !rw.is_empty() {
                                ranged_writers
                                    .entry(rw.key())
                                    .or_default()
                                    .push((rank, task, rw));
                            }
                        }
                        for rr in &range_reads[task.index()] {
                            if !rr.is_empty() {
                                ranged_readers
                                    .entry(rr.key())
                                    .or_default()
                                    .push((rank, task, rr));
                            }
                        }
                    }
                }
                let mut candidates: Vec<(u8, TaskId)> = Vec::new();
                for (task_idx, phase) in task_phases.iter().enumerate() {
                    let task = TaskId::new(task_idx);
                    let task_rank = phase.expect("phases validated complete").rank();
                    if task_rank == 0 {
                        continue;
                    }
                    candidates.clear();
                    for w in &writes[task_idx] {
                        let key = w.key();
                        if let Some(list) = plain_writers.get(key) {
                            for &(r, d) in list {
                                if r >= task_rank {
                                    break;
                                }
                                candidates.push((r, d));
                            }
                        }
                        if let Some(list) = plain_readers.get(key) {
                            for &(r, d) in list {
                                if r >= task_rank {
                                    break;
                                }
                                candidates.push((r, d));
                            }
                        }
                        if let Some(list) = ranged_writers.get(key) {
                            for &(r, d, _) in list {
                                if r >= task_rank {
                                    break;
                                }
                                candidates.push((r, d));
                            }
                        }
                        if let Some(list) = ranged_readers.get(key) {
                            for &(r, d, _) in list {
                                if r >= task_rank {
                                    break;
                                }
                                candidates.push((r, d));
                            }
                        }
                    }
                    for read in &reads[task_idx] {
                        let key = read.as_str();
                        if let Some(list) = plain_writers.get(key) {
                            for &(r, d) in list {
                                if r >= task_rank {
                                    break;
                                }
                                candidates.push((r, d));
                            }
                        }
                        if let Some(list) = ranged_writers.get(key) {
                            for &(r, d, _) in list {
                                if r >= task_rank {
                                    break;
                                }
                                candidates.push((r, d));
                            }
                        }
                    }
                    for range in &range_writes[task_idx] {
                        if range.is_empty() {
                            continue;
                        }
                        let key = range.key();
                        if let Some(list) = plain_writers.get(key) {
                            for &(r, d) in list {
                                if r >= task_rank {
                                    break;
                                }
                                candidates.push((r, d));
                            }
                        }
                        if let Some(list) = plain_readers.get(key) {
                            for &(r, d) in list {
                                if r >= task_rank {
                                    break;
                                }
                                candidates.push((r, d));
                            }
                        }
                        if let Some(list) = ranged_writers.get(key) {
                            for &(r, d, other) in list {
                                if r >= task_rank {
                                    break;
                                }
                                if range.overlaps(other) {
                                    candidates.push((r, d));
                                }
                            }
                        }
                        if let Some(list) = ranged_readers.get(key) {
                            for &(r, d, other) in list {
                                if r >= task_rank {
                                    break;
                                }
                                if range.overlaps(other) {
                                    candidates.push((r, d));
                                }
                            }
                        }
                    }
                    for range in &range_reads[task_idx] {
                        if range.is_empty() {
                            continue;
                        }
                        let key = range.key();
                        if let Some(list) = plain_writers.get(key) {
                            for &(r, d) in list {
                                if r >= task_rank {
                                    break;
                                }
                                candidates.push((r, d));
                            }
                        }
                        if let Some(list) = ranged_writers.get(key) {
                            for &(r, d, other) in list {
                                if r >= task_rank {
                                    break;
                                }
                                if range.overlaps(other) {
                                    candidates.push((r, d));
                                }
                            }
                        }
                    }
                    if !candidates.is_empty() {
                        candidates.sort_unstable();
                        candidates.dedup();
                        let mark = stamp_existing(&deps[task_idx], &mut dep_stamp, &mut dep_gen);
                        for &(_, dependency) in &candidates {
                            if dependency != task && dep_stamp[dependency.index()] != mark {
                                dep_stamp[dependency.index()] = mark;
                                deps[task_idx].push(dependency);
                            }
                        }
                    }
                }
            }
        }

        // Validate structure & acyclicity once before conflict checks so reachability
        // queries can use topological positions to check at most one direction.
        let topo_order = validate_with_topo(n, &deps, &mut dep_stamp, &mut dep_gen)?;

        let has_plain_writes = writes.iter().any(|w| !w.is_empty());
        let has_ranged_writes = range_writes.iter().any(|s| !s.is_empty());

        if has_plain_writes || has_ranged_writes {
            let mut topo_pos = vec![0usize; n];
            for (pos, &task) in topo_order.iter().enumerate() {
                topo_pos[task.index()] = pos;
            }
            let mut reach = Reachability::new(n, &topo_order);

            // Build writer_by_scope once for both plain and ranged conflict checks.
            let mut writer_by_scope: BTreeMap<&str, Vec<TaskId>> = BTreeMap::new();
            if has_plain_writes {
                for (task_idx, task_writes) in writes.iter().enumerate() {
                    if task_writes.is_empty() {
                        continue;
                    }
                    let task = TaskId::new(task_idx);
                    let phase = task_phases[task_idx].ok_or(GraphError::MissingPhase { task })?;
                    if matches!(phase, TaskPhase::Prepare | TaskPhase::Arbitrate)
                        && let Some(scope) = task_writes.first()
                    {
                        return Err(GraphError::ReadOnlyPhaseWrite {
                            task,
                            phase,
                            scope: scope.key().to_string(),
                        });
                    }
                    for scope in task_writes {
                        writer_by_scope.entry(scope.key()).or_default().push(task);
                    }
                }
                for (&scope, tasks_in_scope) in &writer_by_scope {
                    for i in 0..tasks_in_scope.len() {
                        for j in (i + 1)..tasks_in_scope.len() {
                            let first = tasks_in_scope[i];
                            let second = tasks_in_scope[j];
                            if !reach.ordered(first, second, &deps, &topo_pos) {
                                return Err(GraphError::WriteConflict {
                                    first,
                                    second,
                                    scope: scope.to_string(),
                                });
                            }
                        }
                    }
                }
                for (reader_idx, task_reads) in reads.iter().enumerate() {
                    let reader = TaskId::new(reader_idx);
                    for scope in task_reads {
                        let Some(writers) = writer_by_scope.get(scope.as_str()) else {
                            continue;
                        };
                        for &writer in writers {
                            if reader == writer
                                || writes[reader_idx].iter().any(|w| w.key() == scope.as_str())
                            {
                                continue;
                            }
                            if !reach.ordered(reader, writer, &deps, &topo_pos) {
                                return Err(GraphError::ReadWriteConflict {
                                    reader,
                                    writer,
                                    scope: scope.clone(),
                                });
                            }
                        }
                    }
                }
            }

            // Collect non-empty ranged writes outside the branch so ranged_reads
            // are always checked against plain writes even when `!has_ranged_writes`.
            let mut ranged_writers_by_key: BTreeMap<&str, Vec<(TaskId, &RangedScope)>> =
                BTreeMap::new();
            if has_ranged_writes {
                for (task_idx, ranges) in range_writes.iter().enumerate() {
                    if ranges.is_empty() {
                        continue;
                    }
                    let task = TaskId::new(task_idx);
                    let phase = task_phases[task_idx].ok_or(GraphError::MissingPhase { task })?;
                    if matches!(phase, TaskPhase::Prepare | TaskPhase::Arbitrate) {
                        let scope = ranges.first().map(RangedScope::label).unwrap_or_default();
                        return Err(GraphError::ReadOnlyPhaseWrite { task, phase, scope });
                    }
                }

                for (task_idx, ranges) in range_writes.iter().enumerate() {
                    let task = TaskId::new(task_idx);
                    for range in ranges {
                        if !range.is_empty() {
                            ranged_writers_by_key
                                .entry(range.key())
                                .or_default()
                                .push((task, range));
                        }
                    }
                }
                for writers in ranged_writers_by_key.values_mut() {
                    writers.sort_unstable_by_key(|&(task, range)| (range.start(), task));
                }

                // Ranged write vs plain write.
                for (&key, writers) in &ranged_writers_by_key {
                    if let Some(plain_writers) = writer_by_scope.get(key) {
                        for &(task, range) in writers {
                            for &other in plain_writers {
                                if other == task {
                                    continue;
                                }
                                let (first, second) = if task < other {
                                    (task, other)
                                } else {
                                    (other, task)
                                };
                                if !reach.ordered(first, second, &deps, &topo_pos) {
                                    return Err(GraphError::WriteConflict {
                                        first,
                                        second,
                                        scope: range.label(),
                                    });
                                }
                            }
                        }
                    }
                    // Ranged write vs ranged write sweep-line (`start`-sorted).
                    for i in 0..writers.len() {
                        let (task, range) = writers[i];
                        let end = range.end();
                        for &(other, other_range) in &writers[(i + 1)..] {
                            if other_range.start() >= end {
                                break;
                            }
                            if other == task {
                                continue;
                            }
                            let (first, second) = if task < other {
                                (task, other)
                            } else {
                                (other, task)
                            };
                            if !reach.ordered(first, second, &deps, &topo_pos) {
                                return Err(GraphError::WriteConflict {
                                    first,
                                    second,
                                    scope: range.label(),
                                });
                            }
                        }
                    }
                }
            }

            // Ranged read vs plain/ranged write (runs even when `!has_ranged_writes`).
            for (reader_idx, ranges) in range_reads.iter().enumerate() {
                if ranges.is_empty() {
                    continue;
                }
                let reader = TaskId::new(reader_idx);
                for range in ranges {
                    if range.is_empty() {
                        continue;
                    }
                    let key = range.key();
                    if let Some(plain_writers) = writer_by_scope.get(key) {
                        for &writer in plain_writers {
                            if writer != reader && !reach.ordered(reader, writer, &deps, &topo_pos)
                            {
                                return Err(GraphError::ReadWriteConflict {
                                    reader,
                                    writer,
                                    scope: range.label(),
                                });
                            }
                        }
                    }
                    if let Some(other_ranged) = ranged_writers_by_key.get(key) {
                        let start = range.start();
                        let end = range.end();
                        for &(writer, other_range) in other_ranged {
                            if other_range.start() >= end {
                                break;
                            }
                            if other_range.end() <= start || writer == reader {
                                continue;
                            }
                            if !reach.ordered(reader, writer, &deps, &topo_pos) {
                                return Err(GraphError::ReadWriteConflict {
                                    reader,
                                    writer,
                                    scope: range.label(),
                                });
                            }
                        }
                    }
                }
            }

            // Plain read vs ranged write.
            if !ranged_writers_by_key.is_empty() {
                for (reader_idx, task_reads) in reads.iter().enumerate() {
                    if task_reads.is_empty() {
                        continue;
                    }
                    let reader = TaskId::new(reader_idx);
                    for scope in task_reads {
                        let Some(other_ranged) = ranged_writers_by_key.get(scope.as_str()) else {
                            continue;
                        };
                        for &(writer, range) in other_ranged {
                            if writer != reader && !reach.ordered(reader, writer, &deps, &topo_pos)
                            {
                                return Err(GraphError::ReadWriteConflict {
                                    reader,
                                    writer,
                                    scope: range.label(),
                                });
                            }
                        }
                    }
                }
            }
        }

        Ok(Dag {
            tasks,
            deps,
            dep_outputs,
            resources,
            resource_inputs,
            declared_outputs,
            output_names,
            retained_outputs,
            id_names,
            id_defaults,
            id_outputs,
            id_deps,
            retained_ids,
            task_keys,
            task_phases,
            phase_barriers,
            conflict_phase_barriers,
            writes,
            reads,
            range_writes,
            range_reads,
            priorities,
            priority_explicit,
            auto_priority,
            skip,
            task_tags,
            output_tags,
            after_task_tags,
            join_output_tags,
            event_emits,
            event_joins,
            event_modes,
            pipe_resources,
        })
    }
}

#[inline]
fn next_generation(stamp: &mut [u32], generation: &mut u32) -> u32 {
    *generation = generation.wrapping_add(1);
    if *generation == 0 {
        stamp.fill(0);
        *generation = 1;
    }
    *generation
}

#[inline]
fn stamp_existing(existing: &[TaskId], stamp: &mut [u32], generation: &mut u32) -> u32 {
    let mark = next_generation(stamp, generation);
    for &id in existing {
        stamp[id.index()] = mark;
    }
    mark
}

pub(crate) fn qualify_name(namespace: &str, name: &str) -> String {
    let namespace = namespace.trim_end_matches('.');
    if namespace.is_empty() {
        name.to_string()
    } else {
        format!("{namespace}.{name}")
    }
}

struct Reachability<'a> {
    seen: Vec<u32>,
    generation: u32,
    stack: Vec<TaskId>,
    topo_order: &'a [TaskId],
    queries: usize,
    ancestors: Option<Vec<u64>>,
    words: usize,
}

impl<'a> Reachability<'a> {
    fn new(n: usize, topo_order: &'a [TaskId]) -> Self {
        Self {
            seen: vec![0; n],
            generation: 0,
            stack: Vec::new(),
            topo_order,
            queries: 0,
            ancestors: None,
            words: n.div_ceil(64),
        }
    }

    fn ensure_bitset(&mut self, deps: &[Vec<TaskId>]) {
        let n = self.topo_order.len();
        let threshold = n.clamp(32, 256);
        if self.ancestors.is_some() || !(32..=8192).contains(&n) || self.queries < threshold {
            return;
        }
        let words = self.words;
        let mut bits = vec![0u64; n * words];
        for &task in self.topo_order {
            let t = task.index();
            let base = t * words;
            bits[base + (t / 64)] |= 1u64 << (t % 64);
            for &dep in &deps[t] {
                let d_base = dep.index() * words;
                for w in 0..words {
                    bits[base + w] |= bits[d_base + w];
                }
            }
        }
        self.ancestors = Some(bits);
    }

    #[inline]
    fn ordered(&mut self, a: TaskId, b: TaskId, deps: &[Vec<TaskId>], topo_pos: &[usize]) -> bool {
        if a == b {
            return true;
        }
        let (hi, lo) = if topo_pos[b.index()] < topo_pos[a.index()] {
            (a, b)
        } else if topo_pos[a.index()] < topo_pos[b.index()] {
            (b, a)
        } else {
            return false;
        };
        if self.ancestors.is_none() && (32..=8192).contains(&self.topo_order.len()) {
            self.queries += 1;
            self.ensure_bitset(deps);
        }
        if let Some(bits) = &self.ancestors {
            let word = hi.index() * self.words + (lo.index() / 64);
            return (bits[word] & (1u64 << (lo.index() % 64))) != 0;
        }
        self.has_path(hi, lo, deps, topo_pos)
    }

    fn has_path(
        &mut self,
        from: TaskId,
        to: TaskId,
        deps: &[Vec<TaskId>],
        topo_pos: &[usize],
    ) -> bool {
        let target_pos = topo_pos[to.index()];
        let mark = next_generation(&mut self.seen, &mut self.generation);
        self.stack.clear();
        self.stack.push(from);
        self.seen[from.index()] = mark;
        while let Some(task) = self.stack.pop() {
            for &dep in &deps[task.index()] {
                if dep == to {
                    return true;
                }
                if topo_pos[dep.index()] > target_pos && self.seen[dep.index()] != mark {
                    self.seen[dep.index()] = mark;
                    self.stack.push(dep);
                }
            }
        }
        false
    }
}

fn validate_with_topo(
    n: usize,
    deps: &[Vec<TaskId>],
    dep_stamp: &mut [u32],
    dep_gen: &mut u32,
) -> Result<Vec<TaskId>, GraphError> {
    for (task_idx, task_deps) in deps.iter().enumerate() {
        let task = TaskId::new(task_idx);
        let mark = next_generation(dep_stamp, dep_gen);
        for &dep in task_deps {
            if dep.index() >= n {
                return Err(GraphError::MissingDependency {
                    task,
                    dependency: dep,
                });
            }
            if dep_stamp[dep.index()] == mark {
                return Err(GraphError::DuplicateDependency {
                    task,
                    dependency: dep,
                });
            }
            dep_stamp[dep.index()] = mark;
        }
    }

    let mut indegree = vec![0u32; n];
    let mut dependents = vec![Vec::new(); n];
    for (task_idx, task_deps) in deps.iter().enumerate() {
        let task = TaskId::new(task_idx);
        indegree[task_idx] = task_deps.len() as u32;
        for &dep in task_deps {
            dependents[dep.index()].push(task);
        }
    }
    let mut ready: Vec<TaskId> = Vec::with_capacity(n);
    for (i, &deg) in indegree.iter().enumerate() {
        if deg == 0 {
            ready.push(TaskId::new(i));
        }
    }
    let mut cursor = 0usize;
    while cursor < ready.len() {
        let id = ready[cursor];
        cursor += 1;
        for &next in &dependents[id.index()] {
            indegree[next.index()] -= 1;
            if indegree[next.index()] == 0 {
                ready.push(next);
            }
        }
    }
    if ready.len() != n {
        let nodes = (0..n)
            .filter(|&i| indegree[i] > 0)
            .map(TaskId::new)
            .collect();
        return Err(GraphError::Cycle { nodes });
    }
    Ok(ready)
}

/// Public alias kept for downstream error types that reference prune reasons.
pub type DagPruneReason = PruneReason;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_task_registration_is_a_build_error_not_a_panic() {
        let mut builder = DagBuilder::new();
        builder.set_priority(TaskId::new(42), 1);
        assert!(matches!(
            builder.build(),
            Err(GraphError::MissingTask { task: TaskId(42) })
        ));
    }

    #[test]
    fn output_capacity_exhaustion_is_a_build_error_not_a_panic() {
        let mut builder = DagBuilder::new();
        builder.next_output_id = OutputId::MAX;
        builder.add("one", |_| Ok(TaskOutputs::default()));
        assert!(matches!(
            builder.build(),
            Err(GraphError::OutputCapacityExceeded)
        ));
    }

    #[test]
    fn checkpoint_rollback_restores_overwritten_skip_priority_and_phase() {
        let mut builder = DagBuilder::new();
        let a = builder.add("a", |_| Ok(TaskOutputs::default()));
        builder.set_priority(a, 7);
        builder.set_phase(a, TaskPhase::Prepare);
        builder.set_skip_policy(a, SkipPolicy::new(|_| true, TaskOutputs::default));

        let cp = builder.checkpoint();
        let _b = builder.add("b", |_| Ok(TaskOutputs::default()));
        builder.set_priority(a, 99);
        builder.set_phase(a, TaskPhase::Commit);
        builder.set_skip_policy(a, SkipPolicy::new(|_| false, TaskOutputs::default));
        builder.rollback(cp);

        assert_eq!(builder.len(), 1);
        assert_eq!(builder.priorities[0], 7);
        assert!(builder.priority_explicit[0]);
        assert_eq!(builder.task_phases[0], Some(TaskPhase::Prepare));
        assert!(builder.skip[0].is_some());
        assert!(builder.skip_undo.is_empty());
        assert!(builder.priority_undo.is_empty());
        assert!(builder.phase_undo.is_empty());

        let cp2 = builder.checkpoint();
        builder.set_priority(a, 12);
        builder.commit_checkpoint(cp2);
        assert_eq!(builder.priorities[0], 12);
        assert!(builder.priority_undo.is_empty());
    }

    #[test]
    fn retained_outputs_map_rollback_preserves_siblings_and_cleans_empty_entry() {
        let mut b = DagBuilder::new();
        let a = b.add("a", |_| {
            Ok(TaskOutputs::new().with("o1", 1u32).with("o2", 2u32))
        });
        b.retain_output(a, "o1");
        b.retain_output(a, "o1"); // duplicate must be idempotent
        assert!(b.retained_outputs_undo.is_empty());
        let cp1 = b.checkpoint();
        b.retain_output(a, "o2");
        b.retain_output(a, "o2"); // duplicate under checkpoint must not push undo
        assert_eq!(b.retained_outputs_undo.len(), 1);
        b.rollback(cp1);
        let dag1 = b.build().unwrap();
        assert_eq!(dag1.retained_outputs().len(), 1);
        assert_eq!(
            dag1.retained_outputs()[&a]
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec!["o1"]
        );

        let mut b2 = DagBuilder::new();
        let x = b2.add("x", |_| Ok(TaskOutputs::new().with("only", 1u32)));
        let cp = b2.checkpoint();
        b2.retain_output(x, "only");
        b2.rollback(cp);
        let dag2 = b2.build().unwrap();
        assert!(
            dag2.retained_outputs().is_empty(),
            "rolling back the last output must remove the empty TaskId entry"
        );

        // Nested checkpoint: committing inner then rolling back outer reverts both.
        let mut b3 = DagBuilder::new();
        let n = b3.add("n", |_| {
            Ok(TaskOutputs::new().with("a", 1u32).with("b", 2u32))
        });
        let cp_outer = b3.checkpoint();
        b3.retain_output(n, "a");
        let cp_inner = b3.checkpoint();
        b3.retain_output(n, "b");
        b3.commit_checkpoint(cp_inner);
        b3.rollback(cp_outer);
        let dag3 = b3.build().unwrap();
        assert!(dag3.retained_outputs().is_empty());
    }
}
