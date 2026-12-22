//! Typed graph builder facade.
//!
//! [`DagGraph<I>`] fixes the graph input type once and owns the underlying
//! [`DagRegistry`], so upper layers don't repeat the input type across
//! registration and compilation.

use std::any::Any;
use std::marker::PhantomData;
use std::sync::Arc;

use shardag_exec::{CompiledGraph, DagRunner, RunReport};
use shardag_graph::{
    DagRegistry, DagTaskGroup, DataHandle, DataInput, DeviceClass, ExternalSubmitRequest, Output,
    RegistryError, ShardColumns, Sharded, TaskContext, TaskError, TaskId, TaskOutputs,
};
use shardag_plan::{CompiledDag, compile_registry};

use crate::error::DagError;

/// Typed builder owning a [`DagRegistry`] for a graph with input type `I`.
pub struct DagGraph<I> {
    registry: DagRegistry,
    _marker: PhantomData<fn() -> I>,
}

/// A compiled graph whose single typed output is part of the run contract.
///
/// This is the upper-layer `graph(input) -> output` form: callers don't carry
/// an [`Output<T>`] handle next to the compiled graph.
pub struct GraphRun<I, O> {
    graph: CompiledGraph<I>,
    output: Output<O>,
}

impl<I, O> GraphRun<I, O>
where
    I: Any + Send + Sync + 'static,
    O: Any + Clone + Send + Sync + 'static,
{
    /// Execute one run and return the registered output directly.
    pub fn run(&self, input: I) -> Result<O, DagError> {
        self.graph
            .run_output(input, self.output)
            .map_err(DagError::Run)
    }

    /// Execute one run and return the full [`RunReport`].
    pub fn run_report(&self, input: I) -> Result<RunReport, DagError> {
        self.graph.run(input).map_err(DagError::Run)
    }

    pub fn dag(&self) -> &CompiledDag {
        self.graph.dag()
    }

    pub fn runner(&self) -> &DagRunner {
        self.graph.runner()
    }

    pub fn output_handle(&self) -> Output<O> {
        self.output
    }
}

impl<I> DagGraph<I>
where
    I: Any + Send + Sync + 'static,
{
    pub fn new(namespace: impl Into<String>) -> Self {
        Self {
            registry: DagRegistry::new(namespace),
            _marker: PhantomData,
        }
    }

    pub fn registry(&self) -> &DagRegistry {
        &self.registry
    }

    pub fn registry_mut(&mut self) -> &mut DagRegistry {
        &mut self.registry
    }

    /// Register a root CPU task.
    pub fn register<F>(&mut self, name: &str, f: F) -> Result<TaskId, DagError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.registry.register(name, f).map_err(DagError::Registry)
    }

    /// Register a CPU task with default output dependencies.
    pub fn register_with_deps<F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        f: F,
    ) -> Result<TaskId, DagError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_with_deps(name, deps, f)
            .map_err(DagError::Registry)
    }

    /// Register a heterogeneous external node executed outside the CPU pool.
    pub fn register_external<F>(
        &mut self,
        name: &str,
        class: DeviceClass,
        deps: &[TaskId],
        prepare: F,
    ) -> Result<TaskId, DagError>
    where
        F: Fn(&TaskContext) -> Result<ExternalSubmitRequest, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_external(name, class, deps, prepare)
            .map_err(DagError::Registry)
    }

    /// Compile the registry into an immutable [`CompiledDag`] without spawning a runner.
    pub fn compile(self) -> Result<CompiledDag, DagError> {
        compile_registry(self.registry).map_err(DagError::Registry)
    }

    /// Compile with a graph-owned worker pool.
    pub fn compile_with_workers(self, workers: usize) -> Result<CompiledGraph<I>, DagError> {
        let dag = compile_registry(self.registry).map_err(DagError::Registry)?;
        CompiledGraph::with_workers(dag, workers.max(1))
            .map_err(|err| DagError::Registry(RegistryError::InvalidGraph(err.to_string())))
    }

    /// Compile with the default two-worker runner.
    pub fn compile_default(self) -> Result<CompiledGraph<I>, DagError> {
        self.compile_with_workers(2)
    }

    /// Compile a single-output graph: `graph.run(input)` returns `O` directly.
    pub fn compile_run<O>(
        self,
        workers: usize,
        output: Output<O>,
    ) -> Result<GraphRun<I, O>, DagError>
    where
        O: Any + Clone + Send + Sync + 'static,
    {
        let graph = self.compile_with_workers(workers)?;
        Ok(GraphRun { graph, output })
    }

    /// Alias for [`Self::compile_run`].
    pub fn compile_with_output<O>(
        self,
        workers: usize,
        output: Output<O>,
    ) -> Result<GraphRun<I, O>, DagError>
    where
        O: Any + Clone + Send + Sync + 'static,
    {
        self.compile_run(workers, output)
    }

    /// Compile a single-output graph with the default two-worker runner.
    pub fn compile_default_with_output<O>(
        self,
        output: Output<O>,
    ) -> Result<GraphRun<I, O>, DagError>
    where
        O: Any + Clone + Send + Sync + 'static,
    {
        self.compile_run(2, output)
    }

    pub fn input_projected<T, F>(
        &mut self,
        name: &str,
        source: F,
    ) -> Result<DataHandle<ShardColumns<T>>, DagError>
    where
        T: Any + Clone + Send + Sync + 'static,
        F: for<'a> Fn(&'a I) -> &'a [T] + Send + Sync + 'static,
    {
        self.registry
            .register_input_projected(name, source)
            .map_err(DagError::Registry)
    }

    pub fn data<T, It>(
        &mut self,
        name: &str,
        items: It,
    ) -> Result<DataHandle<ShardColumns<T>>, DagError>
    where
        T: Any + Clone + Send + Sync + 'static,
        It: IntoIterator<Item = T>,
    {
        self.registry
            .register_data(name, items)
            .map_err(DagError::Registry)
    }

    pub fn data_with_key<T, K, It>(
        &mut self,
        name: &str,
        items: It,
        slot_of: K,
    ) -> Result<DataHandle<ShardColumns<T>>, DagError>
    where
        T: Any + Clone + Send + Sync + 'static,
        It: IntoIterator<Item = T>,
        K: Fn(&T) -> u32 + Send + Sync + 'static,
    {
        self.registry
            .register_data_with_key(name, items, slot_of)
            .map_err(DagError::Registry)
    }

    /// Register a slice task and return only its typed default output.
    pub fn task_slice_output<T, O, F, In>(
        &mut self,
        name: &str,
        data: In,
        body: F,
    ) -> Result<Output<Vec<O>>, DagError>
    where
        T: Any + Clone + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        In: DataInput<T>,
        F: for<'a> Fn(&'a [T]) -> Result<Vec<O>, TaskError> + Send + Sync + 'static,
    {
        let group = self.task_slice(name, data, body)?;
        Ok(group.output())
    }

    /// Infallible slice task returning its typed output directly.
    pub fn task_slice_output_infallible<T, O, F, In>(
        &mut self,
        name: &str,
        data: In,
        body: F,
    ) -> Result<Output<Vec<O>>, DagError>
    where
        T: Any + Clone + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        In: DataInput<T>,
        F: for<'a> Fn(&'a [T]) -> Vec<O> + Send + Sync + 'static,
    {
        let group = self
            .registry
            .register_task_slice_infallible(name, data, body)
            .map_err(DagError::Registry)?;
        Ok(group.output())
    }

    /// Infallible shard-view task.
    pub fn task_infallible<D, O, F>(
        &mut self,
        name: &str,
        data: DataHandle<D>,
        body: F,
    ) -> Result<DagTaskGroup, DagError>
    where
        D: Sharded + Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        F: for<'a> Fn(D::View<'a>) -> Vec<O> + Send + Sync + 'static,
    {
        self.registry
            .register_task_infallible(name, data, body)
            .map_err(DagError::Registry)
    }

    pub fn task_slice<T, O, F, In>(
        &mut self,
        name: &str,
        data: In,
        body: F,
    ) -> Result<DagTaskGroup, DagError>
    where
        T: Any + Clone + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        In: DataInput<T>,
        F: for<'a> Fn(&'a [T]) -> Result<Vec<O>, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_task_slice(name, data, body)
            .map_err(DagError::Registry)
    }

    pub fn task<D, O, F>(
        &mut self,
        name: &str,
        data: DataHandle<D>,
        body: F,
    ) -> Result<DagTaskGroup, DagError>
    where
        D: Sharded + Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        F: for<'a> Fn(&TaskContext, D::View<'a>) -> Result<Vec<O>, TaskError>
            + Send
            + Sync
            + 'static,
    {
        self.registry
            .register_task(name, data, body)
            .map_err(DagError::Registry)
    }

    pub fn output<T>(&self, group: &DagTaskGroup) -> Output<T> {
        group.output()
    }

    /// Convenience for slice tasks that need extra control dependencies.
    pub fn task_slice_with_deps<T, O, F, In>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        data: In,
        body: F,
    ) -> Result<DagTaskGroup, DagError>
    where
        T: Any + Clone + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        In: DataInput<T>,
        F: for<'a> Fn(&'a [T]) -> Result<Vec<O>, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_task_slice_with_deps(name, deps, data, body)
            .map_err(DagError::Registry)
    }
}

impl<T, O> GraphRun<Vec<T>, O>
where
    T: Any + Clone + Send + Sync + 'static,
    O: Any + Clone + Send + Sync + 'static,
{
    /// Run from a borrowed slice; only the shard input is cloned internally.
    pub fn run_slice(&self, input: &[T]) -> Result<O, DagError> {
        self.run(input.to_vec())
    }

    /// Run from shared input, cloning the vector at the boundary.
    pub fn run_shared(&self, input: Arc<Vec<T>>) -> Result<O, DagError> {
        self.run((*input).clone())
    }
}

impl<T> DagGraph<Vec<T>>
where
    T: Any + Clone + Send + Sync + 'static,
{
    /// Register the graph's whole `Vec<T>` input without a projection closure.
    pub fn input(&mut self, name: &str) -> Result<DataHandle<ShardColumns<T>>, DagError> {
        self.registry
            .register_input::<T>(name)
            .map_err(DagError::Registry)
    }

    pub fn input_with_deps(
        &mut self,
        name: &str,
        deps: &[TaskId],
    ) -> Result<DataHandle<ShardColumns<T>>, DagError> {
        self.registry
            .register_input_with_deps::<T>(name, deps)
            .map_err(DagError::Registry)
    }
}
