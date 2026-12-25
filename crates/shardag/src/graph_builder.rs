//! Typed graph builder facade.
//!
//! [`DagGraph<I, E>`] fixes the graph input type (and optional shared
//! environment type `E`) once and owns the underlying [`DagRegistry`], so upper
//! layers don't repeat those types across registration and compilation.

use std::any::Any;
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

use shardag_exec::{CompiledGraph, DagRunner, GraphEnv, RunReport};
use shardag_graph::{
    DagRegistry, DagTaskGroup, DataHandle, DataInput, DeviceClass, EnvKey, ExternalOp,
    ExternalSubmitRequest, Output, OutputHandle, ShardColumns, Sharded, TaskContext, TaskError,
    TaskId, TaskOutputs, TaskRegistration, TypedOutput,
};
use shardag_plan::{CompiledDag, compile_registry};

use crate::error::DagError;

/// Typed builder owning a [`DagRegistry`] for a graph with input type `I`.
///
/// # Example
///
/// ```
/// use shardag::prelude::*;
///
/// # fn main() -> Result<(), DagError> {
/// let mut graph = DagGraph::<u32>::new("doc");
/// let seed = graph.register("seed", |ctx| {
///     let input = *ctx.env::<u32>().expect("u32 input");
///     Ok(TaskOutputs::single(input + 10))
/// })?;
/// let doubled = graph.register_with_deps("double", &[seed], move |ctx| {
///     let value = *ctx.get::<u32>(seed)?;
///     Ok(TaskOutputs::single(value * 2))
/// })?;
///
/// let run = graph.compile_run::<u32>(2, Output::new(doubled))?;
/// assert_eq!(run.run(5)?, 30);
/// # Ok(())
/// # }
/// ```
pub struct DagGraph<I, E = ()> {
    registry: DagRegistry,
    input_node_count: usize,
    has_env_input: bool,
    _marker: PhantomData<fn() -> (I, E)>,
}

/// A compiled graph whose single typed output is part of the run contract.
///
/// This is the upper-layer `graph(input) -> output` form: callers don't carry
/// an [`Output<T>`] handle next to the compiled graph.
pub struct GraphRun<I, O, E = ()> {
    graph: CompiledGraph<I, E>,
    output: Output<O>,
    uses_owned_input: bool,
}

impl<I, O, E> GraphRun<I, O, E>
where
    I: Any + Send + Sync + 'static,
    O: Any + Send + Sync + 'static,
{
    #[inline]
    fn exec_report(&self, input: I) -> Result<RunReport, DagError> {
        let res = if self.uses_owned_input {
            self.graph.run_with_owned_input(input)
        } else {
            self.graph.run(input)
        };
        res.map_err(DagError::Run)
    }

    /// Execute one run and move the registered `!Clone` output out directly,
    /// discarding detailed extraction error reasons into `RunError::MissingOutput`.
    /// Use [`Self::try_run_owned`] to preserve the [`TaskError`].
    #[inline]
    pub fn run_owned(&self, input: I) -> Result<O, DagError> {
        let mut report = self.exec_report(input)?;
        report.take_output_owned(self.output).map_err(|_| {
            DagError::Run(shardag_exec::RunError::MissingOutput {
                task: self.output.task(),
            })
        })
    }

    /// Execute one run and move the registered `!Clone` output out directly,
    /// preserving the detailed [`TaskError`] on extraction failure.
    #[inline]
    pub fn try_run_owned(&self, input: I) -> Result<Result<O, TaskError>, DagError> {
        let mut report = self.exec_report(input)?;
        Ok(report.take_output_owned(self.output))
    }

    /// Execute one run and return the full [`RunReport`].
    #[inline]
    pub fn run_report(&self, input: I) -> Result<RunReport, DagError> {
        self.exec_report(input)
    }

    #[inline]
    pub fn dag(&self) -> &CompiledDag {
        self.graph.dag()
    }

    #[inline]
    pub fn runner(&self) -> &DagRunner {
        self.graph.runner()
    }

    #[inline]
    pub fn output_handle(&self) -> Output<O> {
        self.output
    }
}

impl<I, O, E> GraphRun<I, O, E>
where
    I: Any + Send + Sync + 'static,
    O: Any + Send + Sync + 'static,
    E: Any + Send + Sync + 'static,
{
    /// Execute one run with a typed shared environment wrapped alongside `input`
    /// in [`GraphEnv<I, E>`], returning the full [`RunReport`].
    #[inline]
    pub fn run_report_with_env(&self, input: I, env: Arc<E>) -> Result<RunReport, DagError> {
        self.graph.run_with_env(input, env).map_err(DagError::Run)
    }

    /// Execute one run with a typed shared environment and move the `!Clone`
    /// output out directly, discarding detailed extraction error reasons into
    /// `RunError::MissingOutput`. Use [`Self::try_run_owned_with_env`] to preserve
    /// the [`TaskError`].
    #[inline]
    pub fn run_owned_with_env(&self, input: I, env: Arc<E>) -> Result<O, DagError> {
        let mut report = self.graph.run_with_env(input, env).map_err(DagError::Run)?;
        report.take_output_owned(self.output).map_err(|_| {
            DagError::Run(shardag_exec::RunError::MissingOutput {
                task: self.output.task(),
            })
        })
    }

    /// Execute one run with a typed shared environment and move the `!Clone`
    /// output out directly, preserving the detailed [`TaskError`].
    #[inline]
    pub fn try_run_owned_with_env(
        &self,
        input: I,
        env: Arc<E>,
    ) -> Result<Result<O, TaskError>, DagError> {
        let mut report = self.graph.run_with_env(input, env).map_err(DagError::Run)?;
        Ok(report.take_output_owned(self.output))
    }
}

impl<I, O, E> GraphRun<I, O, E>
where
    I: Any + Send + Sync + 'static,
    O: Any + Clone + Send + Sync + 'static,
{
    /// Execute one run and return the registered output directly (zero-clone
    /// input partitioning when a single [`DagGraph::input`] or
    /// [`DagGraph::input_with_deps`] node is used without `input_projected`,
    /// `register_input_with_env`, or `disable_owned_input`).
    #[inline]
    pub fn run(&self, input: I) -> Result<O, DagError> {
        let mut report = self.exec_report(input)?;
        take_required_output(&mut report, self.output)
    }
}

impl<I, O, E> GraphRun<I, O, E>
where
    I: Any + Send + Sync + 'static,
    O: Any + Clone + Send + Sync + 'static,
    E: Any + Send + Sync + 'static,
{
    /// Execute one run with a typed shared environment wrapped alongside `input`
    /// in [`GraphEnv<I, E>`], returning the registered output directly.
    #[inline]
    pub fn run_with_env(&self, input: I, env: Arc<E>) -> Result<O, DagError> {
        self.graph
            .run_output_with_env(input, env, self.output)
            .map_err(DagError::Run)
    }
}

impl<I, E> DagGraph<I, E>
where
    I: Any + Send + Sync + 'static,
    E: Any + Send + Sync + 'static,
{
    /// Create a graph builder with explicit input type `I` and shared environment type `E`.
    pub fn with_env(namespace: impl Into<String>) -> Self {
        Self::new(namespace)
    }

    /// Register a root CPU task that reads the typed input `I` from [`GraphEnv<I, E>`].
    pub fn register_input_with_env(&mut self, name: &str) -> Result<Output<I>, DagError>
    where
        I: Clone,
    {
        let id = self
            .registry
            .register(name, |ctx| {
                let graph_env = ctx.env_key::<GraphEnv<I, E>>(EnvKey::new())?;
                Ok(TaskOutputs::single(graph_env.input.as_ref().clone()))
            })
            .map_err(DagError::Registry)?;
        self.has_env_input = true;
        Ok(Output::new(id))
    }

    /// Register a CPU task receiving the typed shared environment `&E` from [`GraphEnv<I, E>`].
    pub fn register_with_env<T, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        f: F,
    ) -> Result<Output<T>, DagError>
    where
        T: Any + Send + Sync + 'static,
        F: Fn(&TaskContext, &E) -> Result<T, TaskError> + Send + Sync + 'static,
    {
        let id = self
            .registry
            .register_with_deps(name, deps, move |ctx| {
                let graph_env = ctx.env_key::<GraphEnv<I, E>>(EnvKey::new())?;
                let value = f(ctx, graph_env.env.as_ref())?;
                Ok(TaskOutputs::single(value))
            })
            .map_err(DagError::Registry)?;
        Ok(Output::new(id))
    }
}

impl<I, E> DagGraph<I, E>
where
    I: Any + Send + Sync + 'static,
{
    pub fn new(namespace: impl Into<String>) -> Self {
        Self {
            registry: DagRegistry::new(namespace),
            input_node_count: 0,
            has_env_input: false,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn registry(&self) -> &DagRegistry {
        &self.registry
    }

    #[inline]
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

    /// Register a heterogeneous external node with explicit named output deps and locks.
    pub fn register_external_full<F>(
        &mut self,
        name: &str,
        class: DeviceClass,
        deps: &[(TaskId, &str)],
        locks: &[&str],
        prepare: F,
    ) -> Result<TaskId, DagError>
    where
        F: Fn(&TaskContext) -> Result<ExternalSubmitRequest, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_external_full(name, class, deps, locks, prepare)
            .map_err(DagError::Registry)
    }

    /// Register a heterogeneous external node returning typed [`OutputHandle`]s.
    pub fn register_external_id_task<B, F>(
        &mut self,
        name: &str,
        class: DeviceClass,
        inputs: &[OutputHandle],
        outputs: &[&str],
        locks: &[&str],
        build: B,
    ) -> Result<TaskRegistration, DagError>
    where
        B: FnOnce(TaskRegistration) -> F,
        F: Fn(&TaskContext) -> Result<ExternalSubmitRequest, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_external_id_task(name, class, inputs, outputs, locks, build)
            .map_err(DagError::Registry)
    }

    /// Register a heterogeneous external node whose backend completion produces `T`.
    pub fn register_external_data_task<T, F>(
        &mut self,
        name: &str,
        class: DeviceClass,
        deps: &[TaskId],
        prepare: F,
    ) -> Result<DataHandle<T>, DagError>
    where
        T: Any + Send + Sync + 'static,
        F: Fn(&TaskContext) -> Result<ExternalSubmitRequest, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_external_data_task(name, class, deps, prepare)
            .map_err(DagError::Registry)
    }

    /// Register a strongly-typed heterogeneous external operation defined by [`ExternalOp`].
    pub fn register_external_op<Op, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        locks: &[&str],
        deadline: Option<Duration>,
        prepare: F,
    ) -> Result<Output<Op::Resp>, DagError>
    where
        Op: ExternalOp,
        Op::Req: Sync,
        F: Fn(&TaskContext) -> Result<Op::Req, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_external_op::<Op, F>(name, deps, locks, deadline, prepare)
            .map_err(DagError::Registry)
    }

    /// Register a strongly-typed heterogeneous external operation defined by [`ExternalOp`]
    /// whose request payload is consumed by value via [`shardag_graph::OwnedReq`].
    pub fn register_external_op_owned<Op, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        locks: &[&str],
        deadline: Option<Duration>,
        prepare: F,
    ) -> Result<Output<Op::Resp>, DagError>
    where
        Op: ExternalOp,
        F: Fn(&TaskContext) -> Result<Op::Req, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_external_op_owned::<Op, F>(name, deps, locks, deadline, prepare)
            .map_err(DagError::Registry)
    }

    /// Register a heterogeneous external node backed by a one-shot closure job.
    pub fn register_external_fn<R, F, J>(
        &mut self,
        name: &str,
        class: DeviceClass,
        deps: &[TaskId],
        locks: &[&str],
        deadline: Option<Duration>,
        prepare: F,
    ) -> Result<Output<R>, DagError>
    where
        R: Any + Send + Sync + 'static,
        F: Fn(&TaskContext) -> Result<J, TaskError> + Send + Sync + 'static,
        J: FnOnce() -> Result<R, TaskError> + Send + 'static,
    {
        self.registry
            .register_external_fn::<R, F, J>(name, class, deps, locks, deadline, prepare)
            .map_err(DagError::Registry)
    }

    /// Pin a task's output so reference-count reclamation keeps it readable in [`RunReport`].
    pub fn retain_output<T>(&mut self, output: Output<T>) {
        self.registry
            .retain_output(output.task(), shardag_graph::DEFAULT_OUTPUT);
    }

    /// Pin a task's default output so it remains readable in [`RunReport`].
    pub fn retain_default_output(&mut self, task: TaskId) {
        self.registry
            .retain_output(task, shardag_graph::DEFAULT_OUTPUT);
    }

    /// Pin a task's named output so reference-count reclamation keeps it readable in [`RunReport`].
    pub fn retain_named_output(&mut self, task: TaskId, output: &str) {
        self.registry.retain_output(task, output);
    }

    /// Pin an [`OutputHandle`] so reference-count reclamation keeps it readable in [`RunReport`].
    pub fn retain_id_output(&mut self, handle: shardag_graph::OutputHandle) {
        self.registry.retain_id_output(handle);
    }

    /// Pin a strongly-typed output handle so it remains readable in [`RunReport`].
    pub fn retain_typed_output<T>(&mut self, output: TypedOutput<T>) {
        self.registry.retain_typed_output(output);
    }

    /// Compile the registry into an immutable [`CompiledDag`] without spawning a runner.
    pub fn compile(self) -> Result<CompiledDag, DagError> {
        compile_registry(self.registry).map_err(DagError::Registry)
    }

    /// Compile with a graph-owned worker pool.
    pub fn compile_with_workers(self, workers: usize) -> Result<CompiledGraph<I, E>, DagError> {
        let dag = compile_registry(self.registry).map_err(DagError::Registry)?;
        let runner = DagRunner::new(workers).map_err(DagError::Runner)?;
        Ok(CompiledGraph::new(dag, runner))
    }

    /// Compile with a graph-owned profiled worker pool.
    pub fn compile_profiled(self, workers: usize) -> Result<CompiledGraph<I, E>, DagError> {
        let dag = compile_registry(self.registry).map_err(DagError::Registry)?;
        let runner = DagRunner::profiled(workers).map_err(DagError::Runner)?;
        Ok(CompiledGraph::new(dag, runner))
    }

    /// Compile and attach an externally constructed [`DagRunner`].
    pub fn compile_with_runner(self, runner: DagRunner) -> Result<CompiledGraph<I, E>, DagError> {
        let dag = compile_registry(self.registry).map_err(DagError::Registry)?;
        Ok(CompiledGraph::new(dag, runner))
    }

    /// Compile with the default two-worker runner.
    pub fn compile_default(self) -> Result<CompiledGraph<I, E>, DagError> {
        self.compile_with_workers(2)
    }

    /// Compile a single-output graph without requiring `O: Clone` (use
    /// [`GraphRun::run_owned`] or [`GraphRun::try_run_owned`]).
    ///
    /// Automatically retains `output` and validates it before spawning worker threads.
    pub fn compile_run_owned<O>(
        mut self,
        workers: usize,
        output: Output<O>,
    ) -> Result<GraphRun<I, O, E>, DagError>
    where
        O: Any + Send + Sync + 'static,
    {
        self.retain_output(output);
        let uses_owned_input = self.input_node_count == 1 && !self.has_env_input;
        let dag = compile_registry(self.registry).map_err(DagError::Registry)?;
        let runner = DagRunner::new(workers).map_err(DagError::Runner)?;
        let graph = CompiledGraph::new(dag, runner);
        Ok(GraphRun {
            graph,
            output,
            uses_owned_input,
        })
    }

    /// Compile a single-output graph: `graph.run(input)` returns `O` directly.
    ///
    /// Automatically retains `output` (so non-leaf outputs are never reclaimed)
    /// and validates `output` before spawning worker threads.
    pub fn compile_run<O>(
        self,
        workers: usize,
        output: Output<O>,
    ) -> Result<GraphRun<I, O, E>, DagError>
    where
        O: Any + Clone + Send + Sync + 'static,
    {
        self.compile_run_owned(workers, output)
    }

    /// Alias for [`Self::compile_run`].
    pub fn compile_with_output<O>(
        self,
        workers: usize,
        output: Output<O>,
    ) -> Result<GraphRun<I, O, E>, DagError>
    where
        O: Any + Clone + Send + Sync + 'static,
    {
        self.compile_run(workers, output)
    }

    /// Compile a single-output graph with the default two-worker runner.
    pub fn compile_default_with_output<O>(
        self,
        output: Output<O>,
    ) -> Result<GraphRun<I, O, E>, DagError>
    where
        O: Any + Clone + Send + Sync + 'static,
    {
        self.compile_run(2, output)
    }

    /// Register a projected input reading from `ctx.env::<I>()`.
    ///
    /// Disables the single-node `owned_input` zero-clone fast path on
    /// [`DagGraph<Vec<T>, E>::input`] so both nodes can read `ctx.env`.
    pub fn input_projected<T, F>(
        &mut self,
        name: &str,
        source: F,
    ) -> Result<DataHandle<ShardColumns<T>>, DagError>
    where
        T: Any + Clone + Send + Sync + 'static,
        F: for<'a> Fn(&'a I) -> &'a [T] + Send + Sync + 'static,
    {
        let handle = self
            .registry
            .register_input_projected(name, source)
            .map_err(DagError::Registry)?;
        self.has_env_input = true;
        Ok(handle)
    }

    /// Explicitly opt out of the zero-clone `owned_input` fast path (for
    /// example when a task registered via [`Self::registry_mut`] or a manual
    /// closure reads `ctx.env::<Vec<T>>()` alongside [`DagGraph<Vec<T>, E>::input`]).
    #[inline]
    pub fn disable_owned_input(&mut self) {
        self.has_env_input = true;
    }

    pub fn data<T, It>(
        &mut self,
        name: &str,
        items: It,
    ) -> Result<DataHandle<ShardColumns<T>>, DagError>
    where
        T: Any + Send + Sync + 'static,
        It: IntoIterator<Item = T>,
    {
        self.registry
            .register_data(name, items)
            .map_err(DagError::Registry)
    }

    pub fn register_data_with_deps<T, It>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        items: It,
    ) -> Result<DataHandle<ShardColumns<T>>, DagError>
    where
        T: Any + Send + Sync + 'static,
        It: IntoIterator<Item = T>,
    {
        self.registry
            .register_data_with_deps(name, deps, items)
            .map_err(DagError::Registry)
    }

    pub fn data_with_key<T, K, It>(
        &mut self,
        name: &str,
        items: It,
        slot_of: K,
    ) -> Result<DataHandle<ShardColumns<T>>, DagError>
    where
        T: Any + Send + Sync + 'static,
        It: IntoIterator<Item = T>,
        K: Fn(&T) -> u32,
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
        T: Any + Send + Sync + 'static,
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
        T: Any + Send + Sync + 'static,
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
        T: Any + Send + Sync + 'static,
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

    pub fn register_task_with_deps<D, O, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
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
            .register_task_with_deps(name, deps, data, body)
            .map_err(DagError::Registry)
    }

    pub fn register_task_slice_ctx<T, O, F, In>(
        &mut self,
        name: &str,
        data: In,
        body: F,
    ) -> Result<DagTaskGroup, DagError>
    where
        T: Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        In: DataInput<T>,
        F: for<'a> Fn(&TaskContext, &'a [T]) -> Result<Vec<O>, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_task_slice_ctx(name, data, body)
            .map_err(DagError::Registry)
    }

    #[inline]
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
        T: Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        In: DataInput<T>,
        F: for<'a> Fn(&'a [T]) -> Result<Vec<O>, TaskError> + Send + Sync + 'static,
    {
        self.registry
            .register_task_slice_with_deps(name, deps, data, body)
            .map_err(DagError::Registry)
    }
}

impl<T, O, E> GraphRun<Vec<T>, O, E>
where
    T: Any + Clone + Send + Sync + 'static,
    O: Any + Clone + Send + Sync + 'static,
{
    /// Run from a borrowed slice. Copies `input` into a `Vec<T>` once; when a
    /// single `DagGraph::input` / `input_with_deps` node is registered (without
    /// `input_projected`, `register_input_with_env`, or `disable_owned_input`),
    /// partitioning moves that `Vec<T>` with no second clone. Otherwise
    /// `DagGraph::input` clones again from `ctx.env`.
    #[inline]
    pub fn run_slice(&self, input: &[T]) -> Result<O, DagError> {
        self.run(input.to_vec())
    }
}

fn take_required_output<O: Any + Clone + Send + Sync + 'static>(
    report: &mut RunReport,
    output: Output<O>,
) -> Result<O, DagError> {
    report
        .take_output(output)
        .ok_or(DagError::Run(shardag_exec::RunError::MissingOutput {
            task: output.task(),
        }))
}

impl<T, O, E> GraphRun<Vec<T>, O, E>
where
    T: Any + Send + Sync + 'static,
    O: Any + Send + Sync + 'static,
{
    /// Run from shared input and return the full [`RunReport`].
    #[inline]
    pub fn run_shared_report(&self, input: Arc<Vec<T>>) -> Result<RunReport, DagError> {
        self.graph
            .runner()
            .run_compiled_with_env(self.graph.dag(), input)
            .map_err(DagError::Run)
    }

    /// Run from shared input and move the `!Clone` output out directly.
    #[inline]
    pub fn run_shared_owned(&self, input: Arc<Vec<T>>) -> Result<O, DagError> {
        let mut report = self.run_shared_report(input)?;
        report.take_output_owned(self.output).map_err(|_| {
            DagError::Run(shardag_exec::RunError::MissingOutput {
                task: self.output.task(),
            })
        })
    }

    /// Run from shared input and move the `!Clone` output out directly,
    /// preserving the detailed [`TaskError`].
    #[inline]
    pub fn try_run_shared_owned(
        &self,
        input: Arc<Vec<T>>,
    ) -> Result<Result<O, TaskError>, DagError> {
        let mut report = self.run_shared_report(input)?;
        Ok(report.take_output_owned(self.output))
    }
}

impl<T, O, E> GraphRun<Vec<T>, O, E>
where
    T: Any + Send + Sync + 'static,
    O: Any + Clone + Send + Sync + 'static,
{
    /// Run from shared input without cloning the underlying vector.
    #[inline]
    pub fn run_shared(&self, input: Arc<Vec<T>>) -> Result<O, DagError> {
        let mut report = self.run_shared_report(input)?;
        take_required_output(&mut report, self.output)
    }
}

impl<T, O, E> GraphRun<Vec<T>, O, E>
where
    T: Any + Send + Sync + 'static,
    O: Any + Send + Sync + 'static,
    E: Any + Send + Sync + 'static,
{
    /// Run from shared input paired with a shared environment (`GraphEnv<Vec<T>, E>`)
    /// and return the full [`RunReport`].
    #[inline]
    pub fn run_shared_report_with_env(
        &self,
        input: Arc<Vec<T>>,
        env: Arc<E>,
    ) -> Result<RunReport, DagError> {
        let combined = Arc::new(GraphEnv { input, env });
        self.graph
            .runner()
            .run_compiled_with_env(self.graph.dag(), combined)
            .map_err(DagError::Run)
    }

    /// Run from shared input paired with a shared environment and move the
    /// `!Clone` output out directly.
    #[inline]
    pub fn run_shared_owned_with_env(
        &self,
        input: Arc<Vec<T>>,
        env: Arc<E>,
    ) -> Result<O, DagError> {
        let mut report = self.run_shared_report_with_env(input, env)?;
        report.take_output_owned(self.output).map_err(|_| {
            DagError::Run(shardag_exec::RunError::MissingOutput {
                task: self.output.task(),
            })
        })
    }

    /// Run from shared input paired with a shared environment and move the
    /// `!Clone` output out directly, preserving the detailed [`TaskError`].
    #[inline]
    pub fn try_run_shared_owned_with_env(
        &self,
        input: Arc<Vec<T>>,
        env: Arc<E>,
    ) -> Result<Result<O, TaskError>, DagError> {
        let mut report = self.run_shared_report_with_env(input, env)?;
        Ok(report.take_output_owned(self.output))
    }
}

impl<T, O, E> GraphRun<Vec<T>, O, E>
where
    T: Any + Send + Sync + 'static,
    O: Any + Clone + Send + Sync + 'static,
    E: Any + Send + Sync + 'static,
{
    /// Run from shared input paired with a shared environment (`GraphEnv<Vec<T>, E>`)
    /// without cloning the underlying vector.
    #[inline]
    pub fn run_shared_with_env(&self, input: Arc<Vec<T>>, env: Arc<E>) -> Result<O, DagError> {
        let mut report = self.run_shared_report_with_env(input, env)?;
        take_required_output(&mut report, self.output)
    }
}

impl<T, E> DagGraph<Vec<T>, E>
where
    T: Any + Clone + Send + Sync + 'static,
    E: Any + Send + Sync + 'static,
{
    /// Register the graph's whole `Vec<T>` input without a projection closure.
    ///
    /// When a single `input`/`input_with_deps` node is registered (without
    /// `input_projected`, `register_input_with_env`, or `disable_owned_input`),
    /// `run`, `run_owned`, `try_run_owned`, `run_report`, and `run_slice` move
    /// ownership directly via [`TaskContext::take_owned_input`] for zero-clone
    /// partitioning (rather than populating `ctx.env::<Vec<T>>()`). Multiple
    /// input nodes, `input_projected`, `register_input_with_env`,
    /// `disable_owned_input`, `run_shared*`, and `*_with_env` fall back to `ctx.env`.
    pub fn input(&mut self, name: &str) -> Result<DataHandle<ShardColumns<T>>, DagError> {
        self.input_with_deps(name, &[])
    }

    /// Like [`Self::input`], ordering this input node after `deps`.
    pub fn input_with_deps(
        &mut self,
        name: &str,
        deps: &[TaskId],
    ) -> Result<DataHandle<ShardColumns<T>>, DagError> {
        let handle = self
            .registry
            .register_data_task_with_deps(name, deps, |ctx| {
                if let Some(vec) = ctx.take_owned_input::<Vec<T>>() {
                    DagRegistry::partition_input(vec)
                } else if let Some(input) = ctx.env::<Vec<T>>() {
                    DagRegistry::partition_input_slice(&input)
                } else if let Some(graph_env) = ctx.env::<GraphEnv<Vec<T>, E>>() {
                    DagRegistry::partition_input_slice(&graph_env.input)
                } else {
                    Err(TaskError::new(format!(
                        "missing graph input Vec<{}> (or GraphEnv<Vec<{}>, {}>)",
                        std::any::type_name::<T>(),
                        std::any::type_name::<T>(),
                        std::any::type_name::<E>(),
                    )))
                }
            })
            .map_err(DagError::Registry)?;
        self.input_node_count = self.input_node_count.saturating_add(1);
        Ok(handle)
    }
}
