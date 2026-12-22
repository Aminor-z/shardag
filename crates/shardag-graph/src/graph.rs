//! Mutable DAG builder, static dependency validation, phase/scope conflict
//! checks, and read-only validated [`Dag`] representation.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::task::{
    ClosureTask, ContinuationTask, DEFAULT_OUTPUT, DagTask, DeviceClass, ExternalPrepareFn,
    OutcomeTask, OutputHandle, OutputId, PruneReason, SkipPolicy, TaskContext, TaskContinuation,
    TaskError, TaskId, TaskOutputs, TaskRegistration, TaskResult,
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
    pub fn new(key: impl Into<String>, start: u32, end: u32) -> Self {
        let (start, end) = if start <= end {
            (start, end)
        } else {
            (end, start)
        };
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
        self.key == other.key && self.start < other.end && other.start < self.end
    }

    fn conflicts_with_plain(&self, plain: &WriteScope) -> bool {
        self.key == plain.key()
    }

    fn label(&self) -> String {
        format!("{}[{}..{}]", self.key, self.start, self.end)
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
                write!(f, "phased graph has multiple commit sinks: {first}, {second}")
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
                write!(f, "task {task} requires resource {resource:?} with no producer")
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
        }
    }
}

impl std::error::Error for GraphError {}

/// Validated DAG ready to be compiled by `shardag-plan` (`CompiledDag::compile`).
pub struct Dag {
    tasks: Vec<Arc<dyn DagTask>>,
    deps: Vec<Vec<TaskId>>,
    dep_outputs: Vec<Vec<(TaskId, String)>>,
    resources: Vec<Vec<String>>,
    resource_inputs: Vec<Vec<String>>,
    declared_outputs: Vec<Vec<String>>,
    output_names: Vec<Vec<String>>,
    retained_outputs: BTreeSet<(TaskId, String)>,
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

impl Clone for Dag {
    fn clone(&self) -> Self {
        Dag {
            tasks: self.tasks.clone(),
            deps: self.deps.clone(),
            dep_outputs: self.dep_outputs.clone(),
            resources: self.resources.clone(),
            resource_inputs: self.resource_inputs.clone(),
            declared_outputs: self.declared_outputs.clone(),
            output_names: self.output_names.clone(),
            retained_outputs: self.retained_outputs.clone(),
            id_names: self.id_names.clone(),
            id_defaults: self.id_defaults.clone(),
            id_outputs: self.id_outputs.clone(),
            id_deps: self.id_deps.clone(),
            retained_ids: self.retained_ids.clone(),
            task_keys: self.task_keys.clone(),
            task_phases: self.task_phases.clone(),
            phase_barriers: self.phase_barriers,
            conflict_phase_barriers: self.conflict_phase_barriers,
            writes: self.writes.clone(),
            reads: self.reads.clone(),
            range_writes: self.range_writes.clone(),
            range_reads: self.range_reads.clone(),
            priorities: self.priorities.clone(),
            priority_explicit: self.priority_explicit.clone(),
            auto_priority: self.auto_priority,
            skip: self.skip.clone(),
            task_tags: self.task_tags.clone(),
            output_tags: self.output_tags.clone(),
            after_task_tags: self.after_task_tags.clone(),
            join_output_tags: self.join_output_tags.clone(),
            event_emits: self.event_emits.clone(),
            event_joins: self.event_joins.clone(),
            event_modes: self.event_modes.clone(),
            pipe_resources: self.pipe_resources,
        }
    }
}

impl Dag {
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
        &self.tasks[id]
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
        &self.deps[id]
    }

    pub fn all_deps(&self) -> &[Vec<TaskId>] {
        &self.deps
    }

    pub fn dependency_outputs(&self, id: TaskId) -> &[(TaskId, String)] {
        &self.dep_outputs[id]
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

    pub fn retained_outputs(&self) -> &BTreeSet<(TaskId, String)> {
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
        self.tasks[id].name()
    }

    /// Stable task key used for logs, diagnostics, and deterministic ordering.
    pub fn task_key(&self, id: TaskId) -> &str {
        &self.task_keys[id]
    }

    pub fn task_keys(&self) -> &[String] {
        &self.task_keys
    }

    pub fn task_phase(&self, id: TaskId) -> Option<TaskPhase> {
        self.task_phases[id]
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
        &self.writes[id]
    }

    pub fn all_writes(&self) -> &[Vec<WriteScope>] {
        &self.writes
    }

    pub fn reads(&self, id: TaskId) -> &[String] {
        &self.reads[id]
    }

    pub fn all_reads(&self) -> &[Vec<String>] {
        &self.reads
    }

    pub fn range_writes(&self, id: TaskId) -> &[RangedScope] {
        &self.range_writes[id]
    }

    pub fn all_range_writes(&self) -> &[Vec<RangedScope>] {
        &self.range_writes
    }

    pub fn range_reads(&self, id: TaskId) -> &[RangedScope] {
        &self.range_reads[id]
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
        self.id_names.get(id as usize).map(String::as_str)
    }
}

/// Low-level DAG builder; prefer [`crate::DagRegistry`] when unique task names
/// or typed sharded data helpers are desired.
#[derive(Default)]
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
    retained_outputs: BTreeSet<(TaskId, String)>,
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
    next_output_id: OutputId,
    output_capacity_exceeded: bool,
    invalid_task: Option<TaskId>,
    invalid_dependency: Option<(TaskId, TaskId)>,
    duplicate: Option<(TaskId, TaskId)>,
}

impl DagBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Prefix task names with a registry namespace.
    pub fn set_namespace(&mut self, namespace: impl Into<String>) {
        self.namespace = namespace.into();
    }

    fn qualify(&self, name: &str) -> String {
        let namespace = self.namespace.trim_end_matches('.');
        if namespace.is_empty() || name == namespace || name.starts_with(&format!("{namespace}.")) {
            name.to_string()
        } else {
            format!("{namespace}.{name}")
        }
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
        let name = self.qualify(name);
        let name = name.as_str();
        let id = self.tasks.len();
        let default_id = self.alloc_output(&format!("{name}.{DEFAULT_OUTPUT}"));
        let mut dep_ids = Vec::new();
        let mut requirements: Vec<(TaskId, String)> = Vec::new();
        for &(dep, output) in deps {
            if !dep_ids.contains(&dep) {
                dep_ids.push(dep);
            }
            let req = (dep, output.to_string());
            if requirements.contains(&req) {
                self.duplicate = Some((id, dep));
            } else {
                requirements.push(req);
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
        match self.next_output_id.checked_add(1) {
            Some(next) => self.next_output_id = next,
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
        let id = self.tasks.len();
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
            if !dep_ids.contains(&handle.producer()) {
                dep_ids.push(handle.producer());
            }
            if !id_deps.contains(&handle.id()) {
                id_deps.push(handle.id());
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
        self.resource_inputs[id] = in_names;
        self.declared_outputs[id] = out_names.clone();
        self.output_names[id] = out_names;
        id
    }

    pub fn declare_external_resource(&mut self, resource: &str) {
        self.external_inputs.insert(resource.to_string());
    }

    pub fn add_dependency(&mut self, task: TaskId, dependency: TaskId) {
        self.add_output_dependency(task, dependency, DEFAULT_OUTPUT)
    }

    pub fn add_output_dependency(&mut self, task: TaskId, dependency: TaskId, output: &str) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        if dependency >= self.tasks.len() {
            self.invalid_dependency = Some((task, dependency));
            return;
        }
        if !self.deps[task].contains(&dependency) {
            self.deps[task].push(dependency);
        }
        let req = (dependency, output.to_string());
        if self.dep_outputs[task].contains(&req) {
            self.duplicate = Some((task, dependency));
        } else {
            self.dep_outputs[task].push(req);
        }
    }

    pub fn retain_output(&mut self, task: TaskId, output: &str) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        self.retained_outputs.insert((task, output.to_string()));
    }

    pub fn retain_default_output(&mut self, task: TaskId) {
        self.retain_output(task, DEFAULT_OUTPUT);
    }

    pub fn retain_id_output(&mut self, handle: OutputHandle) {
        self.retained_ids.insert(handle.id());
    }

    pub fn tag_task(&mut self, task: TaskId, tags: &[&str]) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        for tag in tags {
            if !self.task_tags[task].iter().any(|existing| existing == tag) {
                self.task_tags[task].push(tag.to_string());
            }
        }
    }

    pub fn tag_output(&mut self, task: TaskId, output: &str, tags: &[&str]) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        for tag in tags {
            let entry = (task, output.to_string(), tag.to_string());
            if !self.output_tags.contains(&entry) {
                self.output_tags.push(entry);
            }
        }
    }

    pub fn after_task_tag(&mut self, task: TaskId, tag: &str) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        if !self.after_task_tags[task]
            .iter()
            .any(|existing| existing == tag)
        {
            self.after_task_tags[task].push(tag.to_string());
        }
    }

    pub fn join_output_tag(&mut self, task: TaskId, tag: &str) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        if !self.join_output_tags[task]
            .iter()
            .any(|existing| existing == tag)
        {
            self.join_output_tags[task].push(tag.to_string());
        }
    }

    pub fn set_auto_priority(&mut self, enabled: bool) {
        self.auto_priority = enabled;
    }

    pub fn set_priority(&mut self, task: TaskId, priority: u8) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        self.priorities[task] = priority;
        self.priority_explicit[task] = true;
    }

    pub fn set_skip_policy(&mut self, task: TaskId, policy: SkipPolicy) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        self.skip[task] = Some(policy);
    }

    pub fn set_phase(&mut self, task: TaskId, phase: TaskPhase) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        self.task_phases[task] = Some(phase);
    }

    pub fn declare_write(&mut self, task: TaskId, scope: &str) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let scope = WriteScope::new(scope);
        if !self.writes[task].contains(&scope) {
            self.writes[task].push(scope);
        }
    }

    pub fn declare_read(&mut self, task: TaskId, scope: &str) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        if !self.reads[task].iter().any(|existing| existing == scope) {
            self.reads[task].push(scope.to_string());
        }
    }

    pub fn declare_write_range(&mut self, task: TaskId, scope: &str, start: u32, end: u32) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let range = RangedScope::new(scope, start, end);
        if !self.range_writes[task].contains(&range) {
            self.range_writes[task].push(range);
        }
    }

    pub fn declare_read_range(&mut self, task: TaskId, scope: &str, start: u32, end: u32) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let range = RangedScope::new(scope, start, end);
        if !self.range_reads[task].contains(&range) {
            self.range_reads[task].push(range);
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
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let emit = EventEmit {
            event: event.to_string(),
            key: key.to_string(),
        };
        if !self.event_emits[task].contains(&emit) {
            self.event_emits[task].push(emit);
        }
        self.event_modes
            .entry(event.to_string())
            .or_insert(EventMode::AllProducers);
    }

    pub fn join_event(&mut self, task: TaskId, event: &str, key: &str) {
        if task >= self.tasks.len() {
            self.invalid_task = Some(task);
            return;
        }
        let join = EventJoin {
            event: event.to_string(),
            key: key.to_string(),
        };
        if !self.event_joins[task].contains(&join) {
            self.event_joins[task].push(join);
        }
        self.event_modes
            .entry(event.to_string())
            .or_insert(EventMode::AllProducers);
    }

    pub fn use_pipes(&mut self, enabled: bool) {
        self.pipe_resources = enabled;
    }

    pub fn build(mut self) -> Result<Dag, GraphError> {
        if let Some(task) = self.invalid_task {
            return Err(GraphError::MissingTask { task });
        }
        if let Some((task, dependency)) = self.invalid_dependency {
            return Err(GraphError::MissingDependency { task, dependency });
        }
        if self.output_capacity_exceeded {
            return Err(GraphError::OutputCapacityExceeded);
        }
        if let Some((task, dependency)) = self.duplicate {
            return Err(GraphError::DuplicateDependency { task, dependency });
        }

        // Resource producers: each resource may have at most one producer.
        let mut producers: BTreeMap<String, TaskId> = BTreeMap::new();
        for (task, outputs) in self.declared_outputs.iter().enumerate() {
            for output in outputs {
                if let Some(first) = producers.insert(output.clone(), task) {
                    return Err(GraphError::DuplicateProducer {
                        resource: output.clone(),
                        first,
                        second: task,
                    });
                }
            }
        }

        // Resource inputs -> producer dependency edges.
        for (task, inputs) in self.resource_inputs.iter().enumerate() {
            for resource in inputs {
                match producers.get(resource) {
                    Some(&producer) => {
                        if producer == task {
                            return Err(GraphError::MissingProducer {
                                task,
                                resource: resource.clone(),
                            });
                        }
                        if !self.deps[task].contains(&producer) {
                            self.deps[task].push(producer);
                        }
                        let req = (producer, resource.clone());
                        if !self.dep_outputs[task].contains(&req) {
                            self.dep_outputs[task].push(req);
                        }
                    }
                    None if self.external_inputs.contains(resource) => {}
                    None => {
                        return Err(GraphError::MissingProducer {
                            task,
                            resource: resource.clone(),
                        });
                    }
                }
            }
        }

        // Task tag joins.
        let mut task_tag_members: BTreeMap<String, Vec<TaskId>> = BTreeMap::new();
        for (task, tags) in self.task_tags.iter().enumerate() {
            for tag in tags {
                task_tag_members.entry(tag.clone()).or_default().push(task);
            }
        }
        for (task, tags) in self.after_task_tags.clone().iter().enumerate() {
            for tag in tags {
                let members =
                    task_tag_members
                        .get(tag)
                        .ok_or_else(|| GraphError::UnknownTaskTag {
                            task,
                            tag: tag.clone(),
                        })?;
                for &member in members {
                    if member == task {
                        continue;
                    }
                    if !self.deps[task].contains(&member) {
                        self.deps[task].push(member);
                    }
                }
            }
        }

        // Output tag joins.
        let mut output_tag_members: BTreeMap<String, Vec<(TaskId, String)>> = BTreeMap::new();
        for (task, output, tag) in &self.output_tags {
            let members = output_tag_members.entry(tag.clone()).or_default();
            let member = (*task, output.clone());
            if !members.contains(&member) {
                members.push(member);
            }
        }
        for (task, tags) in self.join_output_tags.clone().iter().enumerate() {
            for tag in tags {
                let members =
                    output_tag_members
                        .get(tag)
                        .ok_or_else(|| GraphError::UnknownOutputTag {
                            task,
                            tag: tag.clone(),
                        })?;
                for (producer, output) in members {
                    if *producer == task {
                        continue;
                    }
                    if !self.deps[task].contains(producer) {
                        self.deps[task].push(*producer);
                    }
                    let req = (*producer, output.clone());
                    if !self.dep_outputs[task].contains(&req) {
                        self.dep_outputs[task].push(req);
                    }
                }
            }
        }

        // Static event edges.
        let mut event_producers: BTreeMap<(String, String), Vec<TaskId>> = BTreeMap::new();
        for (task, emits) in self.event_emits.iter().enumerate() {
            for emit in emits {
                let key = (emit.event.clone(), emit.key.clone());
                let list = event_producers.entry(key).or_default();
                if !list.contains(&task) {
                    list.push(task);
                }
            }
        }
        for (task, joins) in self.event_joins.clone().iter().enumerate() {
            for join in joins {
                let key = (join.event.clone(), join.key.clone());
                let members =
                    event_producers
                        .get(&key)
                        .ok_or_else(|| GraphError::MissingEventProducer {
                            task,
                            event: join.event.clone(),
                            key: join.key.clone(),
                        })?;
                for &producer in members {
                    if producer != task && !self.deps[task].contains(&producer) {
                        self.deps[task].push(producer);
                    }
                }
            }
        }

        // Pipe: order same-resource tasks by (priority desc, task_key asc).
        if self.pipe_resources {
            let mut resource_users: BTreeMap<String, Vec<TaskId>> = BTreeMap::new();
            for (task, resources) in self.resources.iter().enumerate() {
                for resource in resources {
                    resource_users
                        .entry(resource.clone())
                        .or_default()
                        .push(task);
                }
            }
            for users in resource_users.values() {
                let mut ordered = users.clone();
                ordered.sort_by(|&a, &b| {
                    self.priorities[b]
                        .cmp(&self.priorities[a])
                        .then_with(|| self.task_keys[a].cmp(&self.task_keys[b]))
                });
                for pair in ordered.windows(2) {
                    let (before, after) = (pair[0], pair[1]);
                    if !self.deps[after].contains(&before) {
                        self.deps[after].push(before);
                    }
                }
            }
        }

        // Phased graphs: all or none; no backward edges; single commit sink.
        let has_phases = self.task_phases.iter().any(Option::is_some);
        if has_phases {
            if let Some(task) = self.task_phases.iter().position(Option::is_none) {
                return Err(GraphError::MissingPhase { task });
            }
            let mut commit_sink = None;
            for (task, phase) in self.task_phases.iter().enumerate() {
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
            for (task, deps) in self.deps.iter().enumerate() {
                let task_phase = self.task_phases[task].expect("phases validated complete");
                for &dependency in deps {
                    let dependency_phase =
                        self.task_phases[dependency].expect("phases validated complete");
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
            if self.phase_barriers || self.conflict_phase_barriers {
                let mut by_phase: [Vec<TaskId>; 5] = Default::default();
                for (task, phase) in self.task_phases.iter().enumerate() {
                    by_phase[phase.expect("phases validated complete").rank() as usize].push(task);
                }
                let writes: Vec<BTreeSet<&str>> = self
                    .writes
                    .iter()
                    .map(|scopes| scopes.iter().map(WriteScope::key).collect())
                    .collect();
                let reads: Vec<BTreeSet<&str>> = self
                    .reads
                    .iter()
                    .map(|scopes| scopes.iter().map(String::as_str).collect())
                    .collect();
                for (task, phase) in self.task_phases.iter().enumerate() {
                    let rank = phase.expect("phases validated complete").rank() as usize;
                    for earlier in by_phase.iter().take(rank) {
                        for &dependency in earlier {
                            if dependency == task || self.deps[task].contains(&dependency) {
                                continue;
                            }
                            let conflicts = if self.phase_barriers {
                                true
                            } else {
                                !writes[task].is_disjoint(&writes[dependency])
                                    || !writes[task].is_disjoint(&reads[dependency])
                                    || !writes[dependency].is_disjoint(&reads[task])
                                    || self.range_writes[task].iter().any(|range| {
                                        self.writes[dependency]
                                            .iter()
                                            .any(|plain| range.conflicts_with_plain(plain))
                                            || self.range_writes[dependency]
                                                .iter()
                                                .any(|other| range.overlaps(other))
                                            || self.reads[dependency]
                                                .iter()
                                                .any(|read| read == range.key())
                                            || self.range_reads[dependency]
                                                .iter()
                                                .any(|other| range.overlaps(other))
                                    })
                                    || self.range_reads[task].iter().any(|range| {
                                        self.writes[dependency]
                                            .iter()
                                            .any(|plain| range.conflicts_with_plain(plain))
                                            || self.range_writes[dependency]
                                                .iter()
                                                .any(|other| range.overlaps(other))
                                    })
                                    || self.range_writes[dependency].iter().any(|range| {
                                        self.reads[task].iter().any(|read| read == range.key())
                                            || self.range_reads[task]
                                                .iter()
                                                .any(|other| range.overlaps(other))
                                    })
                            };
                            if conflicts {
                                self.deps[task].push(dependency);
                            }
                        }
                    }
                }
            }
        }

        // Write scopes.
        if self.writes.iter().any(|writes| !writes.is_empty()) {
            for (task, writes) in self.writes.iter().enumerate() {
                let phase = self.task_phases[task].ok_or(GraphError::MissingPhase { task })?;
                if matches!(phase, TaskPhase::Prepare | TaskPhase::Arbitrate) {
                    if let Some(scope) = writes.first() {
                        return Err(GraphError::ReadOnlyPhaseWrite {
                            task,
                            phase,
                            scope: scope.key().to_string(),
                        });
                    }
                }
            }
            let mut by_scope: BTreeMap<String, Vec<TaskId>> = BTreeMap::new();
            for (task, writes) in self.writes.iter().enumerate() {
                for scope in writes {
                    by_scope
                        .entry(scope.key().to_string())
                        .or_default()
                        .push(task);
                }
            }
            for (scope, tasks) in by_scope {
                for i in 0..tasks.len() {
                    for j in (i + 1)..tasks.len() {
                        let first = tasks[i];
                        let second = tasks[j];
                        if !has_path(first, second, &self.deps)
                            && !has_path(second, first, &self.deps)
                        {
                            return Err(GraphError::WriteConflict {
                                first,
                                second,
                                scope,
                            });
                        }
                    }
                }
            }
            let mut writer_by_scope: BTreeMap<&str, Vec<TaskId>> = BTreeMap::new();
            for (task, writes) in self.writes.iter().enumerate() {
                for scope in writes {
                    writer_by_scope.entry(scope.key()).or_default().push(task);
                }
            }
            for (reader, reads) in self.reads.iter().enumerate() {
                for scope in reads {
                    let Some(writers) = writer_by_scope.get(scope.as_str()) else {
                        continue;
                    };
                    for &writer in writers {
                        if reader == writer
                            || self.writes[reader]
                                .iter()
                                .any(|w| w.key() == scope.as_str())
                        {
                            continue;
                        }
                        if !has_path(reader, writer, &self.deps)
                            && !has_path(writer, reader, &self.deps)
                        {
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

        // Ranged scopes.
        if self.range_writes.iter().any(|scopes| !scopes.is_empty())
            || self.range_reads.iter().any(|scopes| !scopes.is_empty())
        {
            for (task, ranges) in self.range_writes.iter().enumerate() {
                if ranges.is_empty() {
                    continue;
                }
                let phase = self.task_phases[task].ok_or(GraphError::MissingPhase { task })?;
                if matches!(phase, TaskPhase::Prepare | TaskPhase::Arbitrate) {
                    let scope = ranges.first().map(RangedScope::label).unwrap_or_default();
                    return Err(GraphError::ReadOnlyPhaseWrite { task, phase, scope });
                }
            }
            for first in 0..self.tasks.len() {
                for second in (first + 1)..self.tasks.len() {
                    if has_path(first, second, &self.deps) || has_path(second, first, &self.deps) {
                        continue;
                    }
                    let conflict = self.range_writes[first]
                        .iter()
                        .find_map(|range| {
                            self.writes[second]
                                .iter()
                                .find(|plain| range.conflicts_with_plain(plain))
                                .map(|_| range.label())
                                .or_else(|| {
                                    self.range_writes[second]
                                        .iter()
                                        .find(|other| range.overlaps(other))
                                        .map(RangedScope::label)
                                })
                        })
                        .or_else(|| {
                            self.range_writes[second].iter().find_map(|range| {
                                self.writes[first]
                                    .iter()
                                    .find(|plain| range.conflicts_with_plain(plain))
                                    .map(|_| range.label())
                            })
                        });
                    if let Some(scope) = conflict {
                        return Err(GraphError::WriteConflict {
                            first,
                            second,
                            scope,
                        });
                    }
                }
            }
            for reader in 0..self.tasks.len() {
                for writer in 0..self.tasks.len() {
                    if reader == writer
                        || has_path(reader, writer, &self.deps)
                        || has_path(writer, reader, &self.deps)
                    {
                        continue;
                    }
                    let conflict = self.range_reads[reader]
                        .iter()
                        .find_map(|range| {
                            self.writes[writer]
                                .iter()
                                .find(|plain| range.conflicts_with_plain(plain))
                                .map(|_| range.label())
                                .or_else(|| {
                                    self.range_writes[writer]
                                        .iter()
                                        .find(|other| range.overlaps(other))
                                        .map(RangedScope::label)
                                })
                        })
                        .or_else(|| {
                            self.reads[reader].iter().find_map(|scope| {
                                self.range_writes[writer]
                                    .iter()
                                    .find(|range| range.key() == scope)
                                    .map(RangedScope::label)
                            })
                        });
                    if let Some(scope) = conflict {
                        return Err(GraphError::ReadWriteConflict {
                            reader,
                            writer,
                            scope,
                        });
                    }
                }
            }
        }

        validate(self.tasks.len(), &self.deps)?;
        for (task, reqs) in self.dep_outputs.iter().enumerate() {
            for (producer, _) in reqs {
                if *producer >= self.tasks.len() {
                    return Err(GraphError::MissingDependency {
                        task,
                        dependency: *producer,
                    });
                }
            }
        }
        Ok(Dag {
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
        })
    }
}

fn has_path(from: TaskId, to: TaskId, deps: &[Vec<TaskId>]) -> bool {
    let mut stack = vec![from];
    let mut seen = vec![false; deps.len()];
    while let Some(task) = stack.pop() {
        if task == to {
            return true;
        }
        if std::mem::replace(&mut seen[task], true) {
            continue;
        }
        stack.extend(deps[task].iter().copied());
    }
    false
}

pub(crate) fn validate(n: usize, deps: &[Vec<TaskId>]) -> Result<(), GraphError> {
    for (task, task_deps) in deps.iter().enumerate() {
        let mut seen = BTreeSet::new();
        for &dep in task_deps {
            if dep >= n {
                return Err(GraphError::MissingDependency {
                    task,
                    dependency: dep,
                });
            }
            if !seen.insert(dep) {
                return Err(GraphError::DuplicateDependency {
                    task,
                    dependency: dep,
                });
            }
        }
    }

    let mut indegree = vec![0u32; n];
    let mut dependents = vec![Vec::new(); n];
    for (task, task_deps) in deps.iter().enumerate() {
        indegree[task] = task_deps.len() as u32;
        for &dep in task_deps {
            dependents[dep].push(task);
        }
    }
    let mut ready: Vec<TaskId> = (0..n).filter(|&i| indegree[i] == 0).collect();
    let mut visited = 0usize;
    let mut cursor = 0usize;
    while cursor < ready.len() {
        let id = ready[cursor];
        cursor += 1;
        visited += 1;
        for &next in &dependents[id] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                ready.push(next);
            }
        }
    }
    if visited != n {
        let nodes = (0..n).filter(|&i| indegree[i] > 0).collect();
        return Err(GraphError::Cycle { nodes });
    }
    Ok(())
}

/// Public alias kept for downstream error types that reference prune reasons.
pub type DagPruneReason = PruneReason;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_task_registration_is_a_build_error_not_a_panic() {
        let mut builder = DagBuilder::new();
        builder.set_priority(42, 1);
        assert!(matches!(
            builder.build(),
            Err(GraphError::MissingTask { task: 42 })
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
}
