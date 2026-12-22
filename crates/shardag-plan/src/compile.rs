//! Static DAG compiler producing immutable execution plans and compile-time
//! diagnostics.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use shardag_graph::{
    DEFAULT_OUTPUT, Dag, DagRegistry, DagTask, ExecKind, OutputId, OutputKey, OutputLayout,
    OutputLiveness, OutputSlot, RegistryError, ResourceId, SkipPolicy, TaskId, TaskPhase,
    WriteScope,
};

/// Compile-time diagnostics used for tuning and debugging.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanDiagnostics {
    /// Longest dependency chain counted in tasks.
    pub critical_path: u32,
    /// Maximum in-degree of any single task.
    pub max_fan_in: u32,
    /// Maximum width of any topological level.
    pub max_ready_width: u32,
    /// Total compiled task dependency edges.
    pub task_edges: u32,
    /// Total declared output dependency edges.
    pub output_edges: u32,
    /// Total static event join edges.
    pub event_edges: u32,
    /// Total task/output tag join declarations.
    pub tag_edges: u32,
    /// Number of tasks assigned to each [`TaskPhase`].
    pub phase_counts: [u32; 5],
    /// Number of heterogeneous external device nodes.
    pub external_tasks: u32,
}

/// Compile a [`DagRegistry`] in one step into a [`CompiledDag`].
pub fn compile_registry(registry: DagRegistry) -> Result<CompiledDag, RegistryError> {
    let dag = registry.build()?;
    Ok(CompiledDag::compile(&dag))
}

/// Convenience extension trait adding `.compile()` to [`DagRegistry`].
pub trait CompileRegistryExt {
    fn compile(self) -> Result<CompiledDag, RegistryError>;
}

impl CompileRegistryExt for DagRegistry {
    fn compile(self) -> Result<CompiledDag, RegistryError> {
        compile_registry(self)
    }
}

/// Compiled immutable DAG plan shared across runs via `Arc`.
pub struct CompiledDag {
    plan: Arc<CompiledPlan>,
}

impl Clone for CompiledDag {
    fn clone(&self) -> Self {
        CompiledDag {
            plan: Arc::clone(&self.plan),
        }
    }
}

impl std::fmt::Debug for CompiledDag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledDag")
            .field("tasks", &self.plan.tasks.len())
            .field("levels", &self.plan.levels.len())
            .field("resources", &self.plan.resource_names)
            .field("default_outputs", &self.plan.layout.tasks())
            .field("named_outputs", &self.plan.layout.named_count())
            .field("has_external", &self.plan.has_external)
            .field("external_tasks", &self.plan.external_task_count)
            .finish()
    }
}

impl CompiledDag {
    /// Compile a validated [`Dag`] into an immutable static plan.
    pub fn compile(dag: &Dag) -> CompiledDag {
        CompiledDag {
            plan: Arc::new(CompiledPlan::build(dag)),
        }
    }

    /// Alias for [`Self::compile`].
    pub fn from_dag(dag: &Dag) -> Self {
        Self::compile(dag)
    }

    /// Access the underlying immutable [`CompiledPlan`].
    #[inline]
    pub fn plan(&self) -> &Arc<CompiledPlan> {
        &self.plan
    }

    pub fn len(&self) -> usize {
        self.plan.tasks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.plan.tasks.is_empty()
    }

    pub fn has_external(&self) -> bool {
        self.plan.has_external
    }

    pub fn external_task_count(&self) -> usize {
        self.plan.external_task_count
    }

    pub fn task_exec_kind(&self, id: TaskId) -> ExecKind {
        self.plan.tasks[id].exec_kind()
    }

    pub fn is_external(&self, id: TaskId) -> bool {
        self.plan.tasks[id].is_external()
    }

    pub fn name(&self, id: TaskId) -> &str {
        self.plan.tasks[id].name()
    }

    pub fn task_key(&self, id: TaskId) -> &str {
        &self.plan.task_keys[id]
    }

    pub fn task_id(&self, key: &str) -> Option<TaskId> {
        self.plan.task_ids.get(key).copied()
    }

    pub fn output_key(&self, task: TaskId, name: &str) -> Option<OutputKey> {
        self.plan.layout.slot(task, name).map(OutputKey::from_slot)
    }

    pub fn scheduler_priority(&self, id: TaskId) -> u8 {
        self.plan.priorities[id]
    }

    pub fn bottom_level(&self, id: TaskId) -> u32 {
        self.plan.bottom_levels[id]
    }

    pub fn task_phase(&self, id: TaskId) -> Option<TaskPhase> {
        self.plan.task_phases[id]
    }

    pub fn phase_barriers(&self) -> bool {
        self.plan.phase_barriers
    }

    pub fn conflict_phase_barriers(&self) -> bool {
        self.plan.conflict_phase_barriers
    }

    pub fn writes(&self, id: TaskId) -> &[WriteScope] {
        &self.plan.writes[id]
    }

    pub fn reads(&self, id: TaskId) -> &[String] {
        &self.plan.reads[id]
    }

    pub fn dependencies(&self, id: TaskId) -> &[TaskId] {
        &self.plan.deps[id]
    }

    pub fn dependency_outputs(&self, id: TaskId) -> &[(TaskId, String)] {
        &self.plan.dep_outputs[id]
    }

    pub fn topological_order(&self) -> &[TaskId] {
        &self.plan.topo_order
    }

    pub fn levels(&self) -> &[Vec<TaskId>] {
        &self.plan.levels
    }

    pub fn resource_names(&self) -> &[String] {
        &self.plan.resource_names
    }

    pub fn task_resources(&self, id: TaskId) -> &[ResourceId] {
        &self.plan.resource_use[id]
    }

    pub fn declared_outputs(&self, id: TaskId) -> &[String] {
        &self.plan.declared_outputs[id]
    }

    pub fn consumer_count_id(&self, id: OutputId) -> u32 {
        self.plan
            .layout
            .slot_for_id(id)
            .map(|slot| self.plan.count_for(slot))
            .unwrap_or(0)
    }

    pub fn output_name(&self, id: OutputId) -> Option<&str> {
        self.plan.id_names.get(id as usize).map(String::as_str)
    }

    pub fn consumer_count(&self, producer: TaskId, output: &str) -> u32 {
        self.plan
            .layout
            .slot(producer, output)
            .map(|slot| self.plan.count_for(slot))
            .unwrap_or(0)
    }

    pub fn output_is_consumed(&self, producer: TaskId, output: &str) -> bool {
        self.plan
            .layout
            .slot(producer, output)
            .is_some_and(|slot| self.plan.liveness.consumed(slot))
    }

    pub fn diagnostics(&self) -> &PlanDiagnostics {
        &self.plan.diagnostics
    }
}

/// Immutable compiled execution plan consumed by `shardag-exec` and `shardag-viz`.
pub struct CompiledPlan {
    tasks: Vec<Arc<dyn DagTask>>,
    deps: Vec<Vec<TaskId>>,
    dep_outputs: Vec<Vec<(TaskId, String)>>,
    dependents: Vec<Vec<TaskId>>,
    has_dependents: Vec<bool>,
    layout: Arc<OutputLayout>,
    liveness: Arc<OutputLiveness>,
    default_consumer_counts: Vec<u32>,
    default_retained: Vec<bool>,
    named_consumer_counts: Vec<u32>,
    named_retained: Vec<bool>,
    dep_default: Vec<Vec<TaskId>>,
    dep_named: Vec<Vec<usize>>,
    id_dep_slots: Vec<Vec<OutputSlot>>,
    id_output_ids: Vec<Vec<OutputId>>,
    id_names: Vec<String>,
    declared_outputs: Vec<Vec<String>>,
    event_emits: Vec<Vec<(String, String)>>,
    resource_use: Vec<Vec<ResourceId>>,
    resource_names: Vec<String>,
    topo_order: Vec<TaskId>,
    levels: Vec<Vec<TaskId>>,
    initial_ready: Vec<TaskId>,
    task_keys: Vec<String>,
    task_ids: BTreeMap<String, TaskId>,
    task_phases: Vec<Option<TaskPhase>>,
    phase_barriers: bool,
    conflict_phase_barriers: bool,
    writes: Vec<Vec<WriteScope>>,
    reads: Vec<Vec<String>>,
    priorities: Vec<u8>,
    priority_explicit: Vec<bool>,
    bottom_levels: Vec<u32>,
    skip: Vec<Option<SkipPolicy>>,
    has_external: bool,
    external_task_count: usize,
    diagnostics: PlanDiagnostics,
}

impl CompiledPlan {
    #[inline]
    pub fn tasks(&self) -> &[Arc<dyn DagTask>] {
        &self.tasks
    }

    #[inline]
    pub fn deps(&self) -> &[Vec<TaskId>] {
        &self.deps
    }

    #[inline]
    pub fn dep_outputs(&self) -> &[Vec<(TaskId, String)>] {
        &self.dep_outputs
    }

    #[inline]
    pub fn dependents(&self) -> &[Vec<TaskId>] {
        &self.dependents
    }

    /// Alias for [`Self::dependents`].
    #[inline]
    pub fn successors(&self) -> &[Vec<TaskId>] {
        &self.dependents
    }

    #[inline]
    pub fn has_dependents(&self) -> &[bool] {
        &self.has_dependents
    }

    #[inline]
    pub fn layout(&self) -> &Arc<OutputLayout> {
        &self.layout
    }

    #[inline]
    pub fn liveness(&self) -> &Arc<OutputLiveness> {
        &self.liveness
    }

    #[inline]
    pub fn default_consumer_counts(&self) -> &[u32] {
        &self.default_consumer_counts
    }

    #[inline]
    pub fn default_retained(&self) -> &[bool] {
        &self.default_retained
    }

    #[inline]
    pub fn named_consumer_counts(&self) -> &[u32] {
        &self.named_consumer_counts
    }

    #[inline]
    pub fn named_retained(&self) -> &[bool] {
        &self.named_retained
    }

    #[inline]
    pub fn dep_default(&self) -> &[Vec<TaskId>] {
        &self.dep_default
    }

    #[inline]
    pub fn dep_named(&self) -> &[Vec<usize>] {
        &self.dep_named
    }

    #[inline]
    pub fn id_dep_slots(&self) -> &[Vec<OutputSlot>] {
        &self.id_dep_slots
    }

    #[inline]
    pub fn id_output_ids(&self) -> &[Vec<OutputId>] {
        &self.id_output_ids
    }

    #[inline]
    pub fn id_names(&self) -> &[String] {
        &self.id_names
    }

    #[inline]
    pub fn declared_outputs(&self) -> &[Vec<String>] {
        &self.declared_outputs
    }

    #[inline]
    pub fn event_emits(&self) -> &[Vec<(String, String)>] {
        &self.event_emits
    }

    #[inline]
    pub fn resource_use(&self) -> &[Vec<ResourceId>] {
        &self.resource_use
    }

    /// Alias for [`Self::resource_use`].
    #[inline]
    pub fn task_resources(&self) -> &[Vec<ResourceId>] {
        &self.resource_use
    }

    #[inline]
    pub fn resource_names(&self) -> &[String] {
        &self.resource_names
    }

    #[inline]
    pub fn topo_order(&self) -> &[TaskId] {
        &self.topo_order
    }

    #[inline]
    pub fn levels(&self) -> &[Vec<TaskId>] {
        &self.levels
    }

    #[inline]
    pub fn initial_ready(&self) -> &[TaskId] {
        &self.initial_ready
    }

    #[inline]
    pub fn task_keys(&self) -> &[String] {
        &self.task_keys
    }

    #[inline]
    pub fn task_ids(&self) -> &BTreeMap<String, TaskId> {
        &self.task_ids
    }

    #[inline]
    pub fn task_phases(&self) -> &[Option<TaskPhase>] {
        &self.task_phases
    }

    #[inline]
    pub fn phase_barriers(&self) -> bool {
        self.phase_barriers
    }

    #[inline]
    pub fn conflict_phase_barriers(&self) -> bool {
        self.conflict_phase_barriers
    }

    #[inline]
    pub fn writes(&self) -> &[Vec<WriteScope>] {
        &self.writes
    }

    #[inline]
    pub fn reads(&self) -> &[Vec<String>] {
        &self.reads
    }

    #[inline]
    pub fn priorities(&self) -> &[u8] {
        &self.priorities
    }

    #[inline]
    pub fn priority_explicit(&self) -> &[bool] {
        &self.priority_explicit
    }

    #[inline]
    pub fn bottom_levels(&self) -> &[u32] {
        &self.bottom_levels
    }

    #[inline]
    pub fn skip_policies(&self) -> &[Option<SkipPolicy>] {
        &self.skip
    }

    /// Alias for [`Self::skip_policies`].
    #[inline]
    pub fn skip(&self) -> &[Option<SkipPolicy>] {
        &self.skip
    }

    #[inline]
    pub fn has_external(&self) -> bool {
        self.has_external
    }

    #[inline]
    pub fn external_task_count(&self) -> usize {
        self.external_task_count
    }

    #[inline]
    pub fn count_for(&self, slot: OutputSlot) -> u32 {
        match slot {
            OutputSlot::Default(task) => self.default_consumer_counts[task],
            OutputSlot::Named(slot) => self.named_consumer_counts[slot],
        }
    }

    #[inline]
    pub fn diagnostics(&self) -> &PlanDiagnostics {
        &self.diagnostics
    }

    fn build(dag: &Dag) -> Self {
        let tasks = dag.tasks().to_vec();
        let deps = dag.all_deps().to_vec();
        let dep_outputs = dag.all_dep_outputs().to_vec();
        let n = tasks.len();

        let mut dependents = vec![Vec::new(); n];
        for (task, task_deps) in deps.iter().enumerate() {
            for &dep in task_deps {
                dependents[dep].push(task);
            }
        }
        let has_dependents: Vec<bool> = dependents.iter().map(|d| !d.is_empty()).collect();

        let id_names = dag.id_names().to_vec();
        let mut layout = OutputLayout::new(n, id_names.len());
        for (task, &id) in dag.id_defaults().iter().enumerate() {
            layout.bind_default_id(task, id);
        }
        for id in 0..id_names.len() {
            layout.ensure_id(
                u32::try_from(id).expect("DAG output id space exhausted (u32::MAX outputs)"),
            );
        }
        for (task, ids) in dag.id_outputs().iter().enumerate() {
            for &id in ids {
                layout.bind_producer(task, id);
            }
        }
        let declared_outputs = dag.all_declared_outputs().to_vec();
        for (task, outputs) in declared_outputs.iter().enumerate() {
            for name in outputs.iter().filter(|name| *name != DEFAULT_OUTPUT) {
                layout.ensure_named(task, name);
            }
        }
        for reqs in &dep_outputs {
            for (producer, name) in reqs.iter().filter(|(_, name)| name != DEFAULT_OUTPUT) {
                layout.ensure_named(*producer, name);
            }
        }
        for (producer, name, _) in dag.output_tags() {
            if name != DEFAULT_OUTPUT {
                layout.ensure_named(*producer, name);
            }
        }
        for (task, name) in dag
            .retained_outputs()
            .iter()
            .filter(|(_, name)| name != DEFAULT_OUTPUT)
        {
            layout.ensure_named(*task, name);
        }

        let mut default_consumer_counts = vec![0u32; n];
        let mut named_consumer_counts = vec![0u32; layout.named_count()];
        let mut dep_default = vec![Vec::new(); n];
        let mut dep_named = vec![Vec::new(); n];
        let mut output_edges = 0u32;
        for (task, reqs) in dep_outputs.iter().enumerate() {
            for (producer, name) in reqs {
                output_edges += 1;
                match layout
                    .slot(*producer, name)
                    .expect("layout allocated all declared dependency outputs")
                {
                    OutputSlot::Default(producer) => {
                        default_consumer_counts[producer] += 1;
                        dep_default[task].push(producer);
                    }
                    OutputSlot::Named(slot) => {
                        named_consumer_counts[slot] += 1;
                        dep_named[task].push(slot);
                    }
                }
            }
        }

        let mut default_retained = vec![false; n];
        let mut named_retained = vec![false; layout.named_count()];
        for (task, name) in dag.retained_outputs() {
            if let Some(slot) = layout.slot(*task, name) {
                match slot {
                    OutputSlot::Default(task) => default_retained[task] = true,
                    OutputSlot::Named(slot) => named_retained[slot] = true,
                }
            }
        }
        for &id in dag.retained_ids() {
            match layout.ensure_id(id) {
                OutputSlot::Default(task) => default_retained[task] = true,
                OutputSlot::Named(slot) => named_retained[slot] = true,
            }
        }

        let mut id_dep_slots = vec![Vec::new(); n];
        for (task, ids) in dag.id_deps().iter().enumerate() {
            for &id in ids {
                let slot = layout.ensure_id(id);
                match slot {
                    OutputSlot::Default(task) => default_consumer_counts[task] += 1,
                    OutputSlot::Named(slot) => named_consumer_counts[slot] += 1,
                }
                id_dep_slots[task].push(slot);
            }
        }
        for ids in dag.id_outputs() {
            for &id in ids {
                layout.ensure_id(id);
            }
        }

        let mut default_consumed: Vec<bool> = default_consumer_counts
            .iter()
            .map(|count| *count > 0)
            .collect();
        for (task, retained) in default_retained.iter().enumerate() {
            default_consumed[task] |= *retained;
        }
        let mut named_consumed: Vec<bool> = named_consumer_counts
            .iter()
            .map(|count| *count > 0)
            .collect();
        for (slot, retained) in named_retained.iter().enumerate() {
            named_consumed[slot] |= *retained;
        }
        let liveness = Arc::new(OutputLiveness::new(default_consumed, named_consumed));

        let mut indegree: Vec<u32> = deps.iter().map(|d| d.len() as u32).collect();
        let mut current: Vec<TaskId> = (0..n).filter(|&i| indegree[i] == 0).collect();
        let mut levels = Vec::new();
        let mut topo_order = Vec::with_capacity(n);
        let mut max_ready_width = 0u32;
        while !current.is_empty() {
            current.sort_unstable();
            max_ready_width = max_ready_width.max(current.len() as u32);
            levels.push(current.clone());
            let mut next = Vec::new();
            for &id in &current {
                topo_order.push(id);
                for &dep in &dependents[id] {
                    indegree[dep] -= 1;
                    if indegree[dep] == 0 {
                        next.push(dep);
                    }
                }
            }
            current = next;
        }

        let mut longest = vec![1u32; n];
        for &id in &topo_order {
            for &next in &dependents[id] {
                longest[next] = longest[next].max(longest[id] + 1);
            }
        }
        let critical_path = longest.iter().copied().max().unwrap_or(0);

        let mut bottom_levels = vec![1u32; n];
        for &id in topo_order.iter().rev() {
            for &next in &dependents[id] {
                bottom_levels[id] = bottom_levels[id].max(bottom_levels[next] + 1);
            }
        }

        let mut scheduler_priorities = dag.priorities().to_vec();
        let priority_explicit = dag.priority_explicit().to_vec();
        for id in 0..n {
            if dag.auto_priority() && !priority_explicit[id] {
                scheduler_priorities[id] = bottom_levels[id].min(u8::MAX as u32) as u8;
            }
        }

        let max_fan_in = deps
            .iter()
            .map(|task_deps| task_deps.len() as u32)
            .max()
            .unwrap_or(0);
        let task_edges = deps.iter().map(|task_deps| task_deps.len() as u32).sum();

        let mut all_names = BTreeSet::new();
        for resources in dag.all_resources() {
            for name in resources {
                all_names.insert(name.clone());
            }
        }
        let resource_names: Vec<String> = all_names.into_iter().collect();
        let name_to_resource: BTreeMap<String, ResourceId> = resource_names
            .iter()
            .cloned()
            .enumerate()
            .map(|(id, name)| (name, id))
            .collect();
        let resource_use: Vec<Vec<ResourceId>> = dag
            .all_resources()
            .iter()
            .map(|resources| {
                let mut ids: Vec<ResourceId> = resources
                    .iter()
                    .map(|name| name_to_resource[name])
                    .collect();
                ids.sort_unstable();
                ids
            })
            .collect();

        let event_emits: Vec<Vec<(String, String)>> = dag
            .event_emits()
            .iter()
            .map(|emits| {
                emits
                    .iter()
                    .map(|emit| (emit.event.clone(), emit.key.clone()))
                    .collect()
            })
            .collect();
        let event_edges: u32 = dag
            .event_joins()
            .iter()
            .map(|joins| joins.len() as u32)
            .sum();

        let task_phases = dag.task_phases().to_vec();
        let mut phase_counts = [0u32; 5];
        for phase in task_phases.iter().flatten() {
            phase_counts[phase.rank() as usize] += 1;
        }

        let external_task_count = tasks.iter().filter(|t| t.is_external()).count();
        let has_external = external_task_count > 0;

        let task_keys = dag.task_keys().to_vec();
        let task_ids = task_keys
            .iter()
            .enumerate()
            .map(|(index, key)| (key.clone(), index))
            .collect();

        let diagnostics = PlanDiagnostics {
            critical_path,
            max_fan_in,
            max_ready_width,
            task_edges,
            output_edges,
            event_edges,
            tag_edges: dag
                .after_task_tags()
                .iter()
                .map(|tags| tags.len() as u32)
                .sum::<u32>()
                + dag
                    .join_output_tags()
                    .iter()
                    .map(|tags| tags.len() as u32)
                    .sum::<u32>(),
            phase_counts,
            external_tasks: external_task_count as u32,
        };

        CompiledPlan {
            tasks,
            deps,
            dep_outputs,
            dependents,
            has_dependents,
            layout: Arc::new(layout),
            liveness,
            default_consumer_counts,
            default_retained,
            named_consumer_counts,
            named_retained,
            dep_default,
            dep_named,
            id_dep_slots,
            id_output_ids: dag.id_outputs().to_vec(),
            id_names,
            declared_outputs,
            event_emits,
            resource_use,
            resource_names,
            initial_ready: levels.first().cloned().unwrap_or_default(),
            topo_order,
            levels,
            task_keys,
            task_ids,
            task_phases,
            phase_barriers: dag.phase_barriers(),
            conflict_phase_barriers: dag.conflict_phase_barriers(),
            writes: dag.all_writes().to_vec(),
            reads: dag.all_reads().to_vec(),
            priorities: scheduler_priorities,
            priority_explicit,
            bottom_levels,
            skip: dag.skip_policies().to_vec(),
            has_external,
            external_task_count,
            diagnostics,
        }
    }
}
