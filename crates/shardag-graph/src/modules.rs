//! Static module composition: multiple subsystem graphs fuse into one flat
//! [`Dag`] at registration time with `module/`-prefixed task keys and scoped
//! tags.

use std::collections::BTreeMap;

use crate::events::EventTopic;
use crate::graph::{Dag, TaskPhase};
use crate::registry::{DagRegistry, RegistryError};
use crate::task::{
    DeviceClass, ExternalSubmitRequest, OutputHandle, TaskContext, TaskError, TaskId, TaskOutputs,
    TaskRegistration, TaskResult,
};

/// Scoped task registration handle for a single module inside a [`DagRegistry`].
pub struct ModuleRegistry<'a> {
    registry: &'a mut DagRegistry,
    module: String,
}

impl ModuleRegistry<'_> {
    pub fn module(&self) -> &str {
        &self.module
    }

    pub fn key(&self, name: &str) -> String {
        format!("{}/{}", self.module, name)
    }

    pub fn register<F>(&mut self, name: &str, f: F) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.registry.register(&self.key(name), f)
    }

    pub fn register_with_deps<F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        f: F,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.registry.register_with_deps(&self.key(name), deps, f)
    }

    pub fn register_with<F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        resources: &[&str],
        f: F,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_with(&self.key(name), deps, resources, f)
    }

    pub fn register_with_output_deps<F>(
        &mut self,
        name: &str,
        deps: &[(TaskId, &str)],
        f: F,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_with_output_deps(&self.key(name), deps, f)
    }

    pub fn register_prunable<F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        f: F,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> TaskResult + Send + Sync + 'static,
    {
        self.registry.register_prunable(&self.key(name), deps, f)
    }

    pub fn register_external<F>(
        &mut self,
        name: &str,
        class: DeviceClass,
        deps: &[TaskId],
        prepare: F,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<ExternalSubmitRequest, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_external(&self.key(name), class, deps, prepare)
    }

    pub fn register_id_task<B, F>(
        &mut self,
        name: &str,
        inputs: &[OutputHandle],
        outputs: &[&str],
        locks: &[&str],
        build: B,
    ) -> Result<TaskRegistration, RegistryError>
    where
        B: FnOnce(TaskRegistration) -> F,
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_id_task(&self.key(name), inputs, outputs, locks, build)
    }

    pub fn register_external_id_task<B, F>(
        &mut self,
        name: &str,
        class: DeviceClass,
        inputs: &[OutputHandle],
        outputs: &[&str],
        locks: &[&str],
        build: B,
    ) -> Result<TaskRegistration, RegistryError>
    where
        B: FnOnce(TaskRegistration) -> F,
        F: Fn(&TaskContext) -> Result<ExternalSubmitRequest, TaskError> + Send + Sync + 'static,
    {
        self.registry.register_external_id_task(
            &self.key(name),
            class,
            inputs,
            outputs,
            locks,
            build,
        )
    }

    pub fn tag_task(&mut self, task: TaskId, tags: &[&str]) {
        if tags.is_empty() {
            self.registry.tag_task(task, &[]);
            return;
        }
        for tag in tags {
            let full = self.key(tag);
            self.registry.tag_task(task, &[full.as_str()]);
        }
    }

    pub fn tag_task_global(&mut self, task: TaskId, tags: &[&str]) {
        self.registry.tag_task(task, tags);
    }

    pub fn tag_output(&mut self, task: TaskId, output: &str, tags: &[&str]) {
        if tags.is_empty() {
            self.registry.tag_output(task, output, &[]);
            return;
        }
        for tag in tags {
            let full = self.key(tag);
            self.registry.tag_output(task, output, &[full.as_str()]);
        }
    }

    pub fn tag_output_global(&mut self, task: TaskId, output: &str, tags: &[&str]) {
        self.registry.tag_output(task, output, tags);
    }

    pub fn after_task_tag(&mut self, task: TaskId, tag: &str) {
        let full = self.key(tag);
        self.registry.after_task_tag(task, &full);
    }

    pub fn after_global_task_tag(&mut self, task: TaskId, tag: &str) {
        self.registry.after_task_tag(task, tag);
    }

    pub fn join_output_tag(&mut self, task: TaskId, tag: &str) {
        let full = self.key(tag);
        self.registry.join_output_tag(task, &full);
    }

    pub fn join_global_output_tag(&mut self, task: TaskId, tag: &str) {
        self.registry.join_output_tag(task, tag);
    }

    pub fn set_priority(&mut self, task: TaskId, priority: u8) {
        self.registry.set_priority(task, priority);
    }

    pub fn set_phase(&mut self, task: TaskId, phase: TaskPhase) {
        self.registry.set_phase(task, phase);
    }

    /// Note: mutates the global [`DagRegistry`] phase-barrier flag across all modules.
    pub fn enforce_phase_barriers(&mut self) {
        self.registry.enforce_phase_barriers();
    }

    /// Note: mutates the global [`DagRegistry`] conflict-phase-barrier flag across all modules.
    pub fn enforce_conflict_phase_barriers(&mut self) {
        self.registry.enforce_conflict_phase_barriers();
    }

    pub fn declare_write(&mut self, task: TaskId, scope: &str) {
        self.registry.declare_write(task, scope);
    }

    pub fn declare_read(&mut self, task: TaskId, scope: &str) {
        self.registry.declare_read(task, scope);
    }

    pub fn emit_event(&mut self, task: TaskId, event: &str, key: &str) {
        self.registry.emit_event(task, event, key);
    }

    pub fn emit_topic<T>(&mut self, task: TaskId, topic: EventTopic<T>) {
        self.registry.emit_topic(task, topic);
    }

    pub fn join_event(&mut self, task: TaskId, event: &str, key: &str) {
        self.registry.join_event(task, event, key);
    }

    pub fn join_topic<T>(&mut self, task: TaskId, topic: EventTopic<T>) {
        self.registry.join_topic(task, topic);
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModuleInfo {
    pub tasks: usize,
}

/// Multi-module static DAG composer.
#[derive(Default)]
pub struct DagModules {
    modules: BTreeMap<String, ModuleInfo>,
}

impl DagModules {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn define<E, F>(
        &mut self,
        registry: &mut DagRegistry,
        name: &str,
        build: F,
    ) -> Result<(), E>
    where
        F: FnOnce(&mut ModuleRegistry<'_>) -> Result<(), E>,
        E: From<RegistryError>,
    {
        if name.is_empty() || name.contains('/') {
            return Err(RegistryError::InvalidGraph(format!(
                "invalid module name {name:?}: must be non-empty and not contain '/'"
            ))
            .into());
        }
        if self.modules.contains_key(name) {
            return Err(
                RegistryError::InvalidGraph(format!("duplicate module name {name:?}")).into(),
            );
        }
        struct RollbackOnPanic<'a> {
            registry: &'a mut DagRegistry,
            cp: Option<crate::graph::BuilderCheckpoint>,
        }
        impl Drop for RollbackOnPanic<'_> {
            fn drop(&mut self) {
                if let Some(cp) = self.cp.take() {
                    self.registry.rollback(cp);
                }
            }
        }
        let checkpoint = registry.checkpoint();
        let before = registry.task_count();
        let mut guard = RollbackOnPanic {
            registry,
            cp: Some(checkpoint),
        };
        let mut scope = ModuleRegistry {
            registry: guard.registry,
            module: name.to_string(),
        };
        if let Err(err) = build(&mut scope) {
            drop(scope);
            if let Some(cp) = guard.cp.take() {
                guard.registry.rollback(cp);
            }
            return Err(err);
        }
        let ModuleRegistry {
            module: module_name,
            ..
        } = scope;
        if let Some(cp) = guard.cp.take() {
            guard.registry.commit_checkpoint(cp);
        }
        let tasks = guard.registry.task_count() - before;
        let info = self.modules.entry(module_name).or_default();
        info.tasks += tasks;
        Ok(())
    }

    pub fn module_names(&self) -> impl Iterator<Item = &str> {
        self.modules.keys().map(String::as_str)
    }

    pub fn module(&self, name: &str) -> Option<&ModuleInfo> {
        self.modules.get(name)
    }

    pub fn module_count(&self) -> usize {
        self.modules.len()
    }

    /// Build the fused [`Dag`] from the shared registry; compile with
    /// `shardag_plan::CompiledDag::compile`.
    pub fn build(self, registry: DagRegistry) -> Result<Dag, RegistryError> {
        registry.build()
    }
}

impl DagRegistry {
    /// Return the module prefix of `task` if its key contains a `'/'` separator
    /// (after stripping the registry's namespace prefix, if any).
    ///
    /// Non-module task names should not contain `'/'`.
    pub fn module_of(&self, task: TaskId) -> Option<&str> {
        let key = self.task_key(task)?;
        let ns = self.namespace().trim_end_matches('.');
        let local = if !ns.is_empty() {
            key.strip_prefix(ns)
                .and_then(|rest| rest.strip_prefix('.'))
                .unwrap_or(key)
        } else {
            key
        };
        local
            .split_once('/')
            .and_then(|(module, _)| (!module.is_empty()).then_some(module))
    }
}
