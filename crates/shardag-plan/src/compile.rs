//! Static DAG compiler producing immutable execution plans and compile-time
//! diagnostics.

use std::collections::{BTreeMap, HashMap};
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
    Ok(CompiledDag::compile_owned(dag))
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
    #[inline]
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

    /// Compile an owned validated [`Dag`] without deep-cloning its storage.
    pub fn compile_owned(dag: Dag) -> CompiledDag {
        CompiledDag {
            plan: Arc::new(CompiledPlan::build_owned(dag)),
        }
    }

    /// Alias for [`Self::compile`].
    pub fn from_dag(dag: &Dag) -> Self {
        Self::compile(dag)
    }

    /// Alias for [`Self::compile_owned`].
    pub fn from_dag_owned(dag: Dag) -> Self {
        Self::compile_owned(dag)
    }

    /// Access the underlying immutable [`CompiledPlan`].
    #[inline]
    pub fn plan(&self) -> &Arc<CompiledPlan> {
        &self.plan
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.plan.tasks.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.plan.tasks.is_empty()
    }

    #[inline]
    pub fn has_external(&self) -> bool {
        self.plan.has_external
    }

    #[inline]
    pub fn external_task_count(&self) -> usize {
        self.plan.external_task_count
    }

    #[inline]
    pub fn task_exec_kind(&self, id: TaskId) -> ExecKind {
        self.plan.tasks[id.index()].exec_kind()
    }

    #[inline]
    pub fn is_external(&self, id: TaskId) -> bool {
        self.plan.tasks[id.index()].is_external()
    }

    #[inline]
    pub fn name(&self, id: TaskId) -> &str {
        self.plan.tasks[id.index()].name()
    }

    #[inline]
    pub fn task_key(&self, id: TaskId) -> &str {
        &self.plan.task_keys[id.index()]
    }

    #[inline]
    pub fn task_id(&self, key: &str) -> Option<TaskId> {
        self.plan.task_ids.get(key).copied()
    }

    #[inline]
    pub fn output_key(&self, task: TaskId, name: &str) -> Option<OutputKey> {
        self.plan.layout.slot(task, name).map(OutputKey::from_slot)
    }

    #[inline]
    pub fn scheduler_priority(&self, id: TaskId) -> u8 {
        self.plan.priorities[id.index()]
    }

    #[inline]
    pub fn bottom_level(&self, id: TaskId) -> u32 {
        self.plan.bottom_levels[id.index()]
    }

    #[inline]
    pub fn task_phase(&self, id: TaskId) -> Option<TaskPhase> {
        self.plan.task_phases[id.index()]
    }

    #[inline]
    pub fn phase_barriers(&self) -> bool {
        self.plan.phase_barriers
    }

    #[inline]
    pub fn conflict_phase_barriers(&self) -> bool {
        self.plan.conflict_phase_barriers
    }

    #[inline]
    pub fn writes(&self, id: TaskId) -> &[WriteScope] {
        &self.plan.writes[id.index()]
    }

    #[inline]
    pub fn reads(&self, id: TaskId) -> &[String] {
        &self.plan.reads[id.index()]
    }

    #[inline]
    pub fn dependencies(&self, id: TaskId) -> &[TaskId] {
        &self.plan.deps[id.index()]
    }

    #[inline]
    pub fn dependency_outputs(&self, id: TaskId) -> &[(TaskId, String)] {
        &self.plan.dep_outputs[id.index()]
    }

    #[inline]
    pub fn topological_order(&self) -> &[TaskId] {
        &self.plan.topo_order
    }

    #[inline]
    pub fn levels(&self) -> &[Vec<TaskId>] {
        &self.plan.levels
    }

    #[inline]
    pub fn resource_names(&self) -> &[String] {
        &self.plan.resource_names
    }

    #[inline]
    pub fn task_resources(&self, id: TaskId) -> &[ResourceId] {
        &self.plan.resource_use[id.index()]
    }

    #[inline]
    pub fn declared_outputs(&self, id: TaskId) -> &[String] {
        &self.plan.declared_outputs[id.index()]
    }

    #[inline]
    pub fn consumer_count_id(&self, id: OutputId) -> u32 {
        self.plan
            .layout
            .slot_for_id(id)
            .map(|slot| self.plan.count_for(slot))
            .unwrap_or(0)
    }

    #[inline]
    pub fn output_name(&self, id: OutputId) -> Option<&str> {
        self.plan.id_names.get(id.index()).map(String::as_str)
    }

    #[inline]
    pub fn consumer_count(&self, producer: TaskId, output: &str) -> u32 {
        self.plan
            .layout
            .slot(producer, output)
            .map(|slot| self.plan.count_for(slot))
            .unwrap_or(0)
    }

    #[inline]
    pub fn output_is_consumed(&self, producer: TaskId, output: &str) -> bool {
        self.plan
            .layout
            .slot(producer, output)
            .is_some_and(|slot| self.plan.liveness.consumed(slot))
    }

    #[inline]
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
    producer_named_slots: Vec<Vec<usize>>,
    dep_default: Vec<Vec<TaskId>>,
    dep_named: Vec<Vec<usize>>,
    id_dep_slots: Vec<Vec<OutputSlot>>,
    id_output_ids: Vec<Vec<OutputId>>,
    id_names: Vec<String>,
    declared_outputs: Vec<Vec<String>>,
    event_emits: Arc<Vec<Vec<(String, String)>>>,
    resource_use: Vec<Vec<ResourceId>>,
    resource_names: Vec<String>,
    topo_order: Vec<TaskId>,
    levels: Vec<Vec<TaskId>>,
    initial_ready: Vec<TaskId>,
    initial_indegree: Vec<u32>,
    task_keys: Vec<String>,
    task_ids: BTreeMap<String, TaskId>,
    task_phases: Vec<Option<TaskPhase>>,
    phase_barriers: bool,
    conflict_phase_barriers: bool,
    writes: Vec<Vec<WriteScope>>,
    reads: Vec<Vec<String>>,
    priorities: Arc<Vec<u8>>,
    priority_explicit: Vec<bool>,
    bottom_levels: Vec<u32>,
    skip: Vec<Option<SkipPolicy>>,
    has_events: bool,
    has_skip_policies: bool,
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
    pub fn producer_named_slots(&self) -> &[Vec<usize>] {
        &self.producer_named_slots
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
    pub fn event_emits_arc(&self) -> &Arc<Vec<Vec<(String, String)>>> {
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
    pub fn initial_indegree(&self) -> &[u32] {
        &self.initial_indegree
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
    pub fn priorities_arc(&self) -> &Arc<Vec<u8>> {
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
    pub fn has_events(&self) -> bool {
        self.has_events
    }

    #[inline]
    pub fn has_skip_policies(&self) -> bool {
        self.has_skip_policies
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
            OutputSlot::Default(task) => self.default_consumer_counts[task.index()],
            OutputSlot::Named(slot) => self.named_consumer_counts[slot],
        }
    }

    #[inline]
    pub fn diagnostics(&self) -> &PlanDiagnostics {
        &self.diagnostics
    }

    fn build(dag: &Dag) -> Self {
        Self::build_owned(dag.clone())
    }

    fn build_owned(dag: Dag) -> Self {
        let parts = dag.into_parts();
        let tasks = parts.tasks;
        let deps = parts.deps;
        let dep_outputs = parts.dep_outputs;
        let n = tasks.len();

        let mut dependents = vec![Vec::new(); n];
        let mut initial_indegree = vec![0u32; n];
        let mut max_fan_in = 0u32;
        let mut task_edges = 0u32;
        for (task, task_deps) in deps.iter().enumerate() {
            let deg = u32::try_from(task_deps.len()).unwrap_or(u32::MAX);
            initial_indegree[task] = deg;
            max_fan_in = max_fan_in.max(deg);
            task_edges = task_edges.saturating_add(deg);
            for &dep in task_deps {
                dependents[dep.index()].push(TaskId::new(task));
            }
        }
        let has_dependents: Vec<bool> = dependents.iter().map(|d| !d.is_empty()).collect();

        let id_names = parts.id_names;
        let mut layout = OutputLayout::new(n, id_names.len());
        for (task, &id) in parts.id_defaults.iter().enumerate() {
            layout.bind_default_id(TaskId::new(task), id);
        }
        for (task, ids) in parts.id_outputs.iter().enumerate() {
            for &id in ids {
                layout.bind_producer(TaskId::new(task), id);
            }
        }
        let declared_outputs = parts.declared_outputs;
        for (task, outputs) in declared_outputs.iter().enumerate() {
            for name in outputs.iter().filter(|name| *name != DEFAULT_OUTPUT) {
                layout.ensure_named(TaskId::new(task), name);
            }
        }
        for reqs in &dep_outputs {
            for (producer, name) in reqs.iter().filter(|(_, name)| name != DEFAULT_OUTPUT) {
                layout.ensure_named(*producer, name);
            }
        }
        for (&task, names) in &parts.retained_outputs {
            for name in names.iter().filter(|name| name.as_str() != DEFAULT_OUTPUT) {
                layout.ensure_named(task, name);
            }
        }

        for &id in &parts.retained_ids {
            layout.ensure_id(id);
        }
        for ids in &parts.id_deps {
            for &id in ids {
                layout.ensure_id(id);
            }
        }

        let mut default_consumer_counts = vec![0u32; n];
        let mut named_consumer_counts = vec![0u32; layout.named_count()];
        let mut default_sole_owner: Vec<Option<TaskId>> = vec![None; n];
        let mut named_sole_owner: Vec<Option<TaskId>> = vec![None; layout.named_count()];
        let mut dep_default = vec![Vec::new(); n];
        let mut dep_named = vec![Vec::new(); n];
        let mut output_edges = 0u32;
        for (task, reqs) in dep_outputs.iter().enumerate() {
            let consumer = TaskId::new(task);
            for (producer, name) in reqs {
                output_edges = output_edges.saturating_add(1);
                match layout
                    .slot(*producer, name)
                    .expect("layout allocated all declared dependency outputs")
                {
                    OutputSlot::Default(producer) => {
                        let count = &mut default_consumer_counts[producer.index()];
                        *count = count.saturating_add(1);
                        default_sole_owner[producer.index()] =
                            if *count == 1 { Some(consumer) } else { None };
                        dep_default[task].push(producer);
                    }
                    OutputSlot::Named(slot) => {
                        let count = &mut named_consumer_counts[slot];
                        *count = count.saturating_add(1);
                        named_sole_owner[slot] = if *count == 1 { Some(consumer) } else { None };
                        dep_named[task].push(slot);
                    }
                }
            }
        }

        let mut default_retained = vec![false; n];
        let mut named_retained = vec![false; layout.named_count()];
        for (&task, names) in &parts.retained_outputs {
            for name in names {
                if let Some(slot) = layout.slot(task, name) {
                    match slot {
                        OutputSlot::Default(task) => default_retained[task.index()] = true,
                        OutputSlot::Named(slot) => named_retained[slot] = true,
                    }
                }
            }
        }
        for &id in &parts.retained_ids {
            let slot = layout
                .slot_for_id(id)
                .expect("layout allocated all retained ids");
            match slot {
                OutputSlot::Default(task) => default_retained[task.index()] = true,
                OutputSlot::Named(slot) => named_retained[slot] = true,
            }
        }

        let mut id_dep_slots = vec![Vec::new(); n];
        for (task, ids) in parts.id_deps.iter().enumerate() {
            let consumer = TaskId::new(task);
            let default_set: Option<std::collections::HashSet<TaskId>> =
                if ids.len() > 8 && dep_default[task].len() > 8 {
                    Some(dep_default[task].iter().copied().collect())
                } else {
                    None
                };
            for &id in ids {
                let slot = layout
                    .slot_for_id(id)
                    .expect("layout allocated all dependency ids");
                // Deduplicate DEFAULT_OUTPUT aliasing when the same task also
                // references `(producer, DEFAULT_OUTPUT)` via `dep_outputs`.
                if let OutputSlot::Default(producer) = slot {
                    let already = match &default_set {
                        Some(set) => set.contains(&producer),
                        None => dep_default[task].contains(&producer),
                    };
                    if already {
                        continue;
                    }
                }
                output_edges = output_edges.saturating_add(1);
                match slot {
                    OutputSlot::Default(task) => {
                        let count = &mut default_consumer_counts[task.index()];
                        *count = count.saturating_add(1);
                        default_sole_owner[task.index()] =
                            if *count == 1 { Some(consumer) } else { None };
                    }
                    OutputSlot::Named(slot) => {
                        let count = &mut named_consumer_counts[slot];
                        *count = count.saturating_add(1);
                        named_sole_owner[slot] = if *count == 1 { Some(consumer) } else { None };
                    }
                }
                id_dep_slots[task].push(slot);
            }
        }

        let default_consumed: Vec<bool> = default_consumer_counts
            .iter()
            .zip(&default_retained)
            .map(|(&count, &retained)| count > 0 || retained)
            .collect();
        let named_consumed: Vec<bool> = named_consumer_counts
            .iter()
            .zip(&named_retained)
            .map(|(&count, &retained)| count > 0 || retained)
            .collect();
        for (owner, &retained) in default_sole_owner.iter_mut().zip(&default_retained) {
            if retained {
                *owner = None;
            }
        }
        for (owner, &retained) in named_sole_owner.iter_mut().zip(&named_retained) {
            if retained {
                *owner = None;
            }
        }
        let liveness = Arc::new(
            OutputLiveness::new(default_consumed, named_consumed)
                .with_sole_consumer(default_sole_owner, named_sole_owner),
        );

        let mut indegree = initial_indegree.clone();
        let mut current: Vec<TaskId> = (0..n)
            .filter(|&i| indegree[i] == 0)
            .map(TaskId::new)
            .collect();
        let mut levels: Vec<Vec<TaskId>> = Vec::new();
        let mut topo_order = Vec::with_capacity(n);
        let mut max_ready_width = 0u32;
        let mut first_wave = true;
        while !current.is_empty() {
            if !first_wave {
                current.sort_unstable();
            }
            first_wave = false;
            max_ready_width = max_ready_width.max(u32::try_from(current.len()).unwrap_or(u32::MAX));
            let mut next = Vec::new();
            for &id in &current {
                topo_order.push(id);
                for &dep in &dependents[id.index()] {
                    indegree[dep.index()] -= 1;
                    if indegree[dep.index()] == 0 {
                        next.push(dep);
                    }
                }
            }
            levels.push(std::mem::replace(&mut current, next));
        }

        let mut bottom_levels = vec![1u32; n];
        for &id in topo_order.iter().rev() {
            for &next in &dependents[id.index()] {
                bottom_levels[id.index()] =
                    bottom_levels[id.index()].max(bottom_levels[next.index()].saturating_add(1));
            }
        }
        let critical_path = bottom_levels.iter().copied().max().unwrap_or(0);

        let mut scheduler_priorities = parts.priorities;
        let priority_explicit = parts.priority_explicit;
        if parts.auto_priority {
            for id in 0..n {
                if !priority_explicit[id] {
                    scheduler_priorities[id] = bottom_levels[id].min(u8::MAX as u32) as u8;
                }
            }
        }

        let mut all_names: Vec<&str> = Vec::new();
        for resources in &parts.resources {
            for name in resources {
                all_names.push(name.as_str());
            }
        }
        all_names.sort_unstable();
        all_names.dedup();
        let resource_names: Vec<String> = all_names.into_iter().map(str::to_owned).collect();
        let name_to_resource: HashMap<&str, ResourceId> = resource_names
            .iter()
            .enumerate()
            .map(|(id, name)| (name.as_str(), ResourceId::new(id)))
            .collect();
        let resource_use: Vec<Vec<ResourceId>> = parts
            .resources
            .iter()
            .map(|resources| {
                let mut ids: Vec<ResourceId> = resources
                    .iter()
                    .map(|name| name_to_resource[name.as_str()])
                    .collect();
                if !ids.is_sorted() {
                    ids.sort_unstable();
                }
                ids
            })
            .collect();

        let event_emits: Vec<Vec<(String, String)>> = parts
            .event_emits
            .into_iter()
            .map(|emits| {
                emits
                    .into_iter()
                    .map(|emit| (emit.event, emit.key))
                    .collect()
            })
            .collect();
        let event_edges: u32 = parts.event_joins.iter().fold(0u32, |acc, joins| {
            acc.saturating_add(u32::try_from(joins.len()).unwrap_or(u32::MAX))
        });
        let has_events = event_edges > 0 || event_emits.iter().any(|emits| !emits.is_empty());

        let task_phases = parts.task_phases;
        let mut phase_counts = [0u32; 5];
        for phase in task_phases.iter().flatten() {
            phase_counts[phase.rank() as usize] =
                phase_counts[phase.rank() as usize].saturating_add(1);
        }

        let external_task_count = tasks.iter().filter(|t| t.is_external()).count();
        let has_external = external_task_count > 0;
        let has_skip_policies = parts.skip.iter().any(Option::is_some);

        let task_keys = parts.task_keys;
        let task_ids = task_keys
            .iter()
            .enumerate()
            .map(|(index, key)| (key.clone(), TaskId::new(index)))
            .collect();

        let diagnostics = PlanDiagnostics {
            critical_path,
            max_fan_in,
            max_ready_width,
            task_edges,
            output_edges,
            event_edges,
            tag_edges: parts
                .after_task_tags
                .iter()
                .fold(0u32, |acc, tags| {
                    acc.saturating_add(u32::try_from(tags.len()).unwrap_or(u32::MAX))
                })
                .saturating_add(parts.join_output_tags.iter().fold(0u32, |acc, tags| {
                    acc.saturating_add(u32::try_from(tags.len()).unwrap_or(u32::MAX))
                })),
            phase_counts,
            external_tasks: u32::try_from(external_task_count).unwrap_or(u32::MAX),
        };

        let producer_named_slots = layout.named_slots_by_producer();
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
            producer_named_slots,
            dep_default,
            dep_named,
            id_dep_slots,
            id_output_ids: parts.id_outputs,
            id_names,
            declared_outputs,
            event_emits: Arc::new(event_emits),
            resource_use,
            resource_names,
            initial_ready: levels.first().cloned().unwrap_or_default(),
            initial_indegree,
            topo_order,
            levels,
            task_keys,
            task_ids,
            task_phases,
            phase_barriers: parts.phase_barriers,
            conflict_phase_barriers: parts.conflict_phase_barriers,
            writes: parts.writes,
            reads: parts.reads,
            priorities: Arc::new(scheduler_priorities),
            priority_explicit,
            bottom_levels,
            skip: parts.skip,
            has_events,
            has_skip_policies,
            has_external,
            external_task_count,
            diagnostics,
        }
    }
}
