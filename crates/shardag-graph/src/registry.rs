//! Named task registry with typed data handles, automatic sharding groups, and
//! heterogeneous external node registration.

use std::any::{Any, TypeId, type_name};
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::events::EventTopic;
use crate::graph::{Dag, DagBuilder, EventMode, GraphError, TaskPhase};
use crate::shard::{
    DEFAULT_SHARD_TASKS, ShardClaimer, ShardColumns, ShardLayout, ShardPart, ShardParts,
    ShardRange, ShardView, Sharded,
};
use crate::stage::{StageAccess, StagePolicy};
use crate::task::{
    DEFAULT_OUTPUT, DeviceClass, ExternalOp, ExternalPrepareFn, ExternalSubmitRequest, Output,
    OutputHandle, ResourceLock, ScopeName, SkipPolicy, TaskContext, TaskContinuation, TaskError,
    TaskId, TaskOutputs, TaskRegistration, TaskResult, TypedOutput, output,
};

/// Registry enforcing unique task names; call [`Self::build`] to obtain a
/// validated [`Dag`] (compile it with `shardag-plan`).
#[derive(Clone, Default)]
pub struct DagRegistry {
    builder: DagBuilder,
    names: BTreeMap<String, TaskId>,
    data_names: BTreeMap<String, DataSlot>,
    namespace: String,
}

#[derive(Clone, Copy, Debug)]
struct DataSlot {
    task: TaskId,
    type_id: TypeId,
    type_name: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagTaskGroup {
    pub tasks: Vec<TaskId>,
    pub merge: TaskId,
}

impl DagTaskGroup {
    pub fn output<T>(&self) -> crate::task::Output<T> {
        crate::task::Output::new(self.merge)
    }
}

/// Task group claiming shard ranges from a shared [`ShardClaimer`].
#[derive(Clone, Debug)]
pub struct ShardTaskGroup {
    pub tasks: Vec<TaskId>,
    pub merge: TaskId,
    pub claimer: Arc<ShardClaimer>,
}

/// Typed handle to a DAG data product.
#[derive(Debug)]
pub struct DataHandle<T> {
    task: TaskId,
    _marker: PhantomData<fn() -> T>,
}

impl<T> PartialEq for DataHandle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.task == other.task
    }
}

impl<T> Eq for DataHandle<T> {}

impl<T> Clone for DataHandle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for DataHandle<T> {}

impl<T> DataHandle<T> {
    pub(crate) fn new(task: TaskId) -> Self {
        Self {
            task,
            _marker: PhantomData,
        }
    }

    pub fn from_task(task: TaskId) -> Self {
        Self::new(task)
    }

    pub fn task(self) -> TaskId {
        self.task
    }
}

impl<T: Any + Send + Sync> DataHandle<T> {
    pub fn get(self, ctx: &TaskContext) -> Result<Arc<T>, TaskError> {
        ctx.get(self.task)
    }
}

/// Compile-time typed data key resolved with [`DagRegistry::data_key`].
pub struct DataKey<T> {
    name: &'static str,
    _marker: PhantomData<fn() -> T>,
}

impl<T> DataKey<T> {
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            _marker: PhantomData,
        }
    }

    pub const fn name(self) -> &'static str {
        self.name
    }
}

impl<T> Clone for DataKey<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for DataKey<T> {}

impl<T> std::fmt::Debug for DataKey<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("DataKey").field(&self.name).finish()
    }
}

/// Input accepted by slice registration helpers.
pub trait DataInput<T> {
    fn resolve(self, registry: &DagRegistry) -> Result<DataHandle<ShardColumns<T>>, RegistryError>;
}

impl<T> DataInput<T> for DataHandle<ShardColumns<T>> {
    fn resolve(self, _registry: &DagRegistry) -> Result<Self, RegistryError> {
        Ok(self)
    }
}

impl<T> DataInput<T> for &str
where
    T: Any + Send + Sync + 'static,
{
    fn resolve(self, registry: &DagRegistry) -> Result<DataHandle<ShardColumns<T>>, RegistryError> {
        registry.data_handle::<ShardColumns<T>>(self)
    }
}

impl<T> DataInput<T> for String
where
    T: Any + Send + Sync + 'static,
{
    fn resolve(self, registry: &DagRegistry) -> Result<DataHandle<ShardColumns<T>>, RegistryError> {
        registry.data_handle::<ShardColumns<T>>(&self)
    }
}

/// Dynamically sized set of typed sharded data handles consumed by one task.
pub struct DataBundle {
    entries: Vec<Box<dyn BundleEntry>>,
}

impl Default for DataBundle {
    fn default() -> Self {
        Self::new()
    }
}

impl DataBundle {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn add<T>(&mut self, handle: DataHandle<T>)
    where
        T: Sharded + Any + Send + Sync + 'static,
    {
        if self
            .entries
            .iter()
            .any(|entry| entry.task() == handle.task())
        {
            return;
        }
        self.entries.push(Box::new(TypedBundleEntry { handle }));
    }

    pub fn from_handles<T>(handles: impl IntoIterator<Item = DataHandle<T>>) -> Self
    where
        T: Sharded + Any + Send + Sync + 'static,
    {
        let mut bundle = Self::new();
        for handle in handles {
            bundle.add(handle);
        }
        bundle
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn task_ids(&self) -> Vec<TaskId> {
        self.entries.iter().map(|entry| entry.task()).collect()
    }

    pub(crate) fn view<'a>(&'a self, ctx: &'a TaskContext, index: u32) -> DataBundleView<'a> {
        DataBundleView {
            ctx,
            bundle: self,
            index,
        }
    }
}

trait BundleEntry: Send + Sync {
    fn task(&self) -> TaskId;
    fn shard_count(&self, ctx: &TaskContext) -> Result<u32, TaskError>;
    fn is_empty(&self, ctx: &TaskContext, index: u32) -> Result<bool, TaskError>;
    fn shard_count_and_is_empty(
        &self,
        ctx: &TaskContext,
        index: u32,
    ) -> Result<(u32, bool), TaskError>;
}

struct TypedBundleEntry<T> {
    handle: DataHandle<T>,
}

impl<T> BundleEntry for TypedBundleEntry<T>
where
    T: Sharded + Any + Send + Sync + 'static,
{
    fn task(&self) -> TaskId {
        self.handle.task()
    }

    fn shard_count(&self, ctx: &TaskContext) -> Result<u32, TaskError> {
        Ok(ctx.get::<T>(self.handle.task())?.shard_count())
    }

    fn is_empty(&self, ctx: &TaskContext, index: u32) -> Result<bool, TaskError> {
        let source = ctx.get::<T>(self.handle.task())?;
        Ok(source.view(index).is_none_or(|view| view.is_empty()))
    }

    fn shard_count_and_is_empty(
        &self,
        ctx: &TaskContext,
        index: u32,
    ) -> Result<(u32, bool), TaskError> {
        let source = ctx.get::<T>(self.handle.task())?;
        Ok((
            source.shard_count(),
            source.view(index).is_none_or(|view| view.is_empty()),
        ))
    }
}

/// Borrowed shard handle keeping its backing `Arc<T>` alive.
pub struct DataShard<T> {
    data: Arc<T>,
    index: u32,
}

impl<T: Sharded> DataShard<T> {
    pub fn view(&self) -> Option<T::View<'_>> {
        self.data.view(self.index)
    }

    pub fn shard_count(&self) -> u32 {
        self.data.shard_count()
    }
}

/// Per-shard view over a [`DataBundle`].
pub struct DataBundleView<'a> {
    ctx: &'a TaskContext,
    bundle: &'a DataBundle,
    index: u32,
}

impl DataBundleView<'_> {
    pub fn index(&self) -> u32 {
        self.index
    }

    pub fn get<T>(&self, handle: DataHandle<T>) -> Result<DataShard<T>, TaskError>
    where
        T: Sharded + Any + Send + Sync + 'static,
    {
        if !self
            .bundle
            .entries
            .iter()
            .any(|entry| entry.task() == handle.task())
        {
            return Err(TaskError::new("data handle was not added to this bundle"));
        }
        let data = self.ctx.get::<T>(handle.task())?;
        Ok(DataShard {
            data,
            index: self.index,
        })
    }

    pub fn shard_count(&self) -> Result<u32, TaskError> {
        let mut count = 0;
        for entry in &self.bundle.entries {
            count = count.max(entry.shard_count(self.ctx)?);
        }
        Ok(count)
    }

    pub fn is_empty(&self) -> Result<bool, TaskError> {
        for entry in &self.bundle.entries {
            if !entry.is_empty(self.ctx, self.index)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn shard_count_and_is_empty(&self) -> Result<(u32, bool), TaskError> {
        let mut count = 0;
        let mut empty = true;
        for entry in &self.bundle.entries {
            let (entry_count, entry_empty) =
                entry.shard_count_and_is_empty(self.ctx, self.index)?;
            count = count.max(entry_count);
            empty &= entry_empty;
        }
        Ok((count, empty))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegistryError {
    DuplicateName {
        name: String,
    },
    InvalidGraph(String),
    UnknownData {
        name: String,
    },
    DataTypeMismatch {
        name: String,
        expected: &'static str,
        actual: &'static str,
    },
    Graph(GraphError),
}

impl std::fmt::Display for RegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RegistryError::DuplicateName { name } => write!(f, "duplicate task name: {name}"),
            RegistryError::InvalidGraph(message) => {
                write!(f, "graph violates contract: {message}")
            }
            RegistryError::UnknownData { name } => write!(f, "unknown data name: {name}"),
            RegistryError::DataTypeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "data name {name} type mismatch: expected {expected}, actual {actual}"
            ),
            RegistryError::Graph(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for RegistryError {}

impl From<GraphError> for RegistryError {
    fn from(value: GraphError) -> Self {
        RegistryError::Graph(value)
    }
}

impl DagRegistry {
    pub fn new(namespace: impl Into<String>) -> Self {
        let namespace = namespace.into();
        let mut builder = DagBuilder::new();
        builder.set_namespace(namespace.clone());
        Self {
            builder,
            names: BTreeMap::new(),
            data_names: BTreeMap::new(),
            namespace,
        }
    }

    pub(crate) fn namespace(&self) -> &str {
        &self.namespace
    }

    pub(crate) fn checkpoint(&mut self) -> crate::graph::BuilderCheckpoint {
        self.builder.checkpoint()
    }

    pub(crate) fn commit_checkpoint(&mut self, cp: crate::graph::BuilderCheckpoint) {
        self.builder.commit_checkpoint(cp);
    }

    pub(crate) fn rollback(&mut self, cp: crate::graph::BuilderCheckpoint) {
        let before = self.builder.len();
        self.builder.rollback(cp);
        let after = self.builder.len();
        if after < before {
            self.names.retain(|_, id| id.index() < after);
            self.data_names.retain(|_, slot| slot.task.index() < after);
        }
    }

    fn qualified(&self, name: &str) -> String {
        crate::graph::qualify_name(&self.namespace, name)
    }

    pub fn register<F>(&mut self, name: &str, f: F) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.register_with(name, &[], &[], f)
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
        self.register_with(name, deps, &[], f)
    }

    /// Register a heterogeneous external node with a [`DeviceClass`], default
    /// task dependencies, and a non-blocking prepare closure.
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
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        self.register_external_full(name, class, &outputs, &[], prepare)
    }

    /// Register a heterogeneous external node with explicit named output deps and locks.
    pub fn register_external_full<F>(
        &mut self,
        name: &str,
        class: DeviceClass,
        deps: &[(TaskId, &str)],
        locks: &[&str],
        prepare: F,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<ExternalSubmitRequest, TaskError> + Send + Sync + 'static,
    {
        self.check_name(name)?;
        let id = self
            .builder
            .add_external_full(name, class, deps, locks, Arc::new(prepare));
        self.names.insert(self.qualified(name), id);
        Ok(id)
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
    ) -> Result<TaskRegistration, RegistryError>
    where
        B: FnOnce(TaskRegistration) -> F,
        F: Fn(&TaskContext) -> Result<ExternalSubmitRequest, TaskError> + Send + Sync + 'static,
    {
        self.check_name(name)?;
        let registration =
            self.builder
                .add_id_external_task(name, class, inputs, outputs, locks, |reg| {
                    let prepare: ExternalPrepareFn = Arc::new(build(reg));
                    prepare
                });
        self.names.insert(self.qualified(name), registration.task);
        Ok(registration)
    }

    /// Register a heterogeneous external node whose backend completion produces `T`.
    pub fn register_external_data_task<T, F>(
        &mut self,
        name: &str,
        class: DeviceClass,
        deps: &[TaskId],
        prepare: F,
    ) -> Result<DataHandle<T>, RegistryError>
    where
        T: Any + Send + Sync + 'static,
        F: Fn(&TaskContext) -> Result<ExternalSubmitRequest, TaskError> + Send + Sync + 'static,
    {
        let full_name = self.check_name_qualified(name)?;
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        let task = self
            .builder
            .add_external_full(name, class, &outputs, &[], Arc::new(prepare));
        self.names.insert(full_name.clone(), task);
        self.data_names.insert(
            full_name,
            DataSlot {
                task,
                type_id: TypeId::of::<T>(),
                type_name: type_name::<T>(),
            },
        );
        Ok(DataHandle::new(task))
    }

    /// Register a strongly-typed heterogeneous external operation defined by [`ExternalOp`].
    ///
    /// Automatically binds `Op::CLASS` and `deadline`, wraps `Op::Req` via
    /// [`ExternalSubmitRequest::typed`], and returns a typed `Output<Op::Resp>`.
    pub fn register_external_op<Op, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        locks: &[&str],
        deadline: Option<std::time::Duration>,
        prepare: F,
    ) -> Result<Output<Op::Resp>, RegistryError>
    where
        Op: ExternalOp,
        Op::Req: Sync,
        F: Fn(&TaskContext) -> Result<Op::Req, TaskError> + Send + Sync + 'static,
    {
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        let task = self.register_external_full(name, Op::CLASS, &outputs, locks, move |ctx| {
            let req = prepare(ctx)?;
            let mut submit = ExternalSubmitRequest::typed(Op::CLASS, req);
            if let Some(d) = deadline {
                submit = submit.with_deadline(d);
            }
            Ok(submit)
        })?;
        Ok(Output::new(task))
    }

    /// Register a strongly-typed heterogeneous external operation defined by [`ExternalOp`]
    /// whose request payload is consumed by value via [`crate::task::OwnedReq`].
    ///
    /// Automatically binds `Op::CLASS` and `deadline`, wraps `Op::Req` via
    /// [`ExternalSubmitRequest::owned`], and returns a typed `Output<Op::Resp>`.
    pub fn register_external_op_owned<Op, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        locks: &[&str],
        deadline: Option<std::time::Duration>,
        prepare: F,
    ) -> Result<Output<Op::Resp>, RegistryError>
    where
        Op: ExternalOp,
        F: Fn(&TaskContext) -> Result<Op::Req, TaskError> + Send + Sync + 'static,
    {
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        let task = self.register_external_full(name, Op::CLASS, &outputs, locks, move |ctx| {
            let req = prepare(ctx)?;
            let mut submit = ExternalSubmitRequest::owned(Op::CLASS, req);
            if let Some(d) = deadline {
                submit = submit.with_deadline(d);
            }
            Ok(submit)
        })?;
        Ok(Output::new(task))
    }

    /// Register a heterogeneous external node backed by a one-shot closure job.
    ///
    /// The non-blocking `prepare` closure builds an `FnOnce` job wrapped in
    /// [`crate::task::DynExternalJob`] via [`ExternalSubmitRequest::closure`],
    /// allowing `!Clone` state to be moved onto an external closure worker pool.
    pub fn register_external_fn<R, F, J>(
        &mut self,
        name: &str,
        class: DeviceClass,
        deps: &[TaskId],
        locks: &[&str],
        deadline: Option<std::time::Duration>,
        prepare: F,
    ) -> Result<Output<R>, RegistryError>
    where
        R: Any + Send + Sync + 'static,
        F: Fn(&TaskContext) -> Result<J, TaskError> + Send + Sync + 'static,
        J: FnOnce() -> Result<R, TaskError> + Send + 'static,
    {
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        let task = self.register_external_full(name, class, &outputs, locks, move |ctx| {
            let job = prepare(ctx)?;
            let mut submit = ExternalSubmitRequest::closure(class, job);
            if let Some(d) = deadline {
                submit = submit.with_deadline(d);
            }
            Ok(submit)
        })?;
        Ok(Output::new(task))
    }

    pub fn register_data<T, I>(
        &mut self,
        name: &str,
        items: I,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Send + Sync + 'static,
        I: IntoIterator<Item = T>,
    {
        self.register_data_with_deps(name, &[], items)
    }

    pub fn register_data_with_deps<T, I>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        items: I,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Send + Sync + 'static,
        I: IntoIterator<Item = T>,
    {
        let full_name = self.check_name_qualified(name)?;
        let items: Vec<T> = items.into_iter().collect();
        let total = u32::try_from(items.len()).map_err(|_| {
            RegistryError::InvalidGraph("automatic data has more than u32::MAX items".to_string())
        })?;
        let layout = ShardLayout::auto_shards(total, DEFAULT_SHARD_TASKS as u32);
        let columns = ShardColumns::from_sequential(layout, items)
            .map_err(|error| RegistryError::InvalidGraph(error.to_string()))?;
        let columns: crate::task::TaskOutput = Arc::new(columns);
        let task = self.register_with_deps_unchecked(full_name.clone(), name, deps, move |_ctx| {
            Ok(TaskOutputs::single_raw(Arc::clone(&columns)))
        });
        self.data_names.insert(
            full_name,
            DataSlot {
                task,
                type_id: TypeId::of::<ShardColumns<T>>(),
                type_name: type_name::<ShardColumns<T>>(),
            },
        );
        Ok(DataHandle::new(task))
    }

    pub fn register_data_with_key<T, K, I>(
        &mut self,
        name: &str,
        items: I,
        slot_of: K,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Send + Sync + 'static,
        I: IntoIterator<Item = T>,
        K: Fn(&T) -> u32,
    {
        self.register_data_with_key_and_deps(name, &[], items, slot_of)
    }

    pub fn register_data_with_key_and_deps<T, K, I>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        items: I,
        slot_of: K,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Send + Sync + 'static,
        I: IntoIterator<Item = T>,
        K: Fn(&T) -> u32,
    {
        let full_name = self.check_name_qualified(name)?;
        let items: Vec<T> = items.into_iter().collect();
        let total = u32::try_from(items.len()).map_err(|_| {
            RegistryError::InvalidGraph("automatic data has more than u32::MAX items".to_string())
        })?;
        let layout = ShardLayout::auto_shards(total, DEFAULT_SHARD_TASKS as u32);
        let columns = if items.is_empty() {
            ShardColumns::new(layout)
        } else {
            let entries = items
                .into_iter()
                .enumerate()
                .map(|(ordinal, item)| (slot_of(&item), ordinal as u32, item));
            ShardColumns::partition(layout, entries)
                .map_err(|error| RegistryError::InvalidGraph(error.to_string()))?
        };
        let columns: crate::task::TaskOutput = Arc::new(columns);
        let task = self.register_with_deps_unchecked(full_name.clone(), name, deps, move |_ctx| {
            Ok(TaskOutputs::single_raw(Arc::clone(&columns)))
        });
        self.data_names.insert(
            full_name,
            DataSlot {
                task,
                type_id: TypeId::of::<ShardColumns<T>>(),
                type_name: type_name::<ShardColumns<T>>(),
            },
        );
        Ok(DataHandle::new(task))
    }

    pub fn register_input<T>(
        &mut self,
        name: &str,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
    {
        self.register_input_with_deps(name, &[])
    }

    pub fn register_input_with_deps<T>(
        &mut self,
        name: &str,
        deps: &[TaskId],
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
    {
        self.register_input_task::<T, _>(name, deps, move |ctx| {
            let input = ctx
                .env::<Vec<T>>()
                .ok_or_else(|| TaskError::new("missing graph input Vec<T>"))?;
            Self::input_slice_columns(&input)
        })
    }

    pub fn register_input_projected<T, Input, F>(
        &mut self,
        name: &str,
        source: F,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
        Input: Any + Send + Sync + 'static,
        F: for<'a> Fn(&'a Input) -> &'a [T] + Send + Sync + 'static,
    {
        self.register_input_projected_with_deps(name, &[], source)
    }

    pub fn register_input_projected_with_deps<T, Input, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        source: F,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
        Input: Any + Send + Sync + 'static,
        F: for<'a> Fn(&'a Input) -> &'a [T] + Send + Sync + 'static,
    {
        self.register_input_task::<T, _>(name, deps, move |ctx| {
            let input = ctx
                .env::<Input>()
                .ok_or_else(|| TaskError::new("missing graph input"))?;
            let items = source(&input);
            Self::input_slice_columns(items)
        })
    }

    pub fn register_input_with_key<T, Input, K, F>(
        &mut self,
        name: &str,
        source: F,
        slot_of: K,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
        Input: Any + Send + Sync + 'static,
        F: for<'a> Fn(&'a Input) -> &'a [T] + Send + Sync + 'static,
        K: Fn(&T) -> u32 + Send + Sync + 'static,
    {
        self.register_input_keyed_task(name, &[], source, slot_of)
    }

    pub fn register_input_try<T, Input, F>(
        &mut self,
        name: &str,
        source: F,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
        Input: Any + Send + Sync + 'static,
        F: Fn(&Input) -> Result<Vec<T>, TaskError> + Send + Sync + 'static,
    {
        self.register_input_try_with_deps(name, &[], source)
    }

    pub fn register_input_try_with_deps<T, Input, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        source: F,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
        Input: Any + Send + Sync + 'static,
        F: Fn(&Input) -> Result<Vec<T>, TaskError> + Send + Sync + 'static,
    {
        self.register_input_task::<T, _>(name, deps, move |ctx| {
            let input = ctx
                .env::<Input>()
                .ok_or_else(|| TaskError::new("missing graph input"))?;
            let items = source(&input)?;
            Self::input_columns(items)
        })
    }

    fn register_input_keyed_task<T, Input, K, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        source: F,
        slot_of: K,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
        Input: Any + Send + Sync + 'static,
        F: for<'a> Fn(&'a Input) -> &'a [T] + Send + Sync + 'static,
        K: Fn(&T) -> u32 + Send + Sync + 'static,
    {
        self.register_input_task::<T, _>(name, deps, move |ctx| {
            let input = ctx
                .env::<Input>()
                .ok_or_else(|| TaskError::new("missing graph input"))?;
            let items = source(&input);
            let total = u32::try_from(items.len())
                .map_err(|_| TaskError::new("dynamic input has more than u32::MAX items"))?;
            let layout = ShardLayout::auto_shards(total, DEFAULT_SHARD_TASKS as u32);
            if items.is_empty() {
                return Ok(ShardColumns::new(layout));
            }
            let entries = items
                .iter()
                .enumerate()
                .map(|(ordinal, item)| (slot_of(item), ordinal as u32, item.clone()));
            ShardColumns::partition(layout, entries)
                .map_err(|error| TaskError::new(error.to_string()))
        })
    }

    fn register_input_task<T, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        source: F,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
        F: Fn(&TaskContext) -> Result<ShardColumns<T>, TaskError> + Send + Sync + 'static,
    {
        self.register_data_task_with_deps(name, deps, source)
    }

    /// Partition an owned vector using the registry's default shard layout without cloning.
    pub fn partition_input<T>(items: Vec<T>) -> Result<ShardColumns<T>, TaskError> {
        Self::input_columns(items)
    }

    /// Partition an `Arc<Vec<T>>`, moving out of the vector when it is uniquely owned
    /// (`Arc::strong_count == 1`) and cloning otherwise.
    pub fn partition_input_arc<T>(items: Arc<Vec<T>>) -> Result<ShardColumns<T>, TaskError>
    where
        T: Clone,
    {
        match Arc::try_unwrap(items) {
            Ok(vec) => Self::input_columns(vec),
            Err(shared) => Self::input_slice_columns(&shared),
        }
    }

    /// Partition a borrowed slice using the registry's default shard layout.
    pub fn partition_input_slice<T>(items: &[T]) -> Result<ShardColumns<T>, TaskError>
    where
        T: Clone,
    {
        Self::input_slice_columns(items)
    }

    fn input_slice_columns<T>(items: &[T]) -> Result<ShardColumns<T>, TaskError>
    where
        T: Clone,
    {
        let total = u32::try_from(items.len())
            .map_err(|_| TaskError::new("dynamic input has more than u32::MAX items"))?;
        let layout = ShardLayout::auto_shards(total, DEFAULT_SHARD_TASKS as u32);
        ShardColumns::from_sequential(layout, items.to_vec())
            .map_err(|error| TaskError::new(error.to_string()))
    }

    fn input_columns<T>(items: Vec<T>) -> Result<ShardColumns<T>, TaskError> {
        let total = u32::try_from(items.len())
            .map_err(|_| TaskError::new("dynamic input has more than u32::MAX items"))?;
        let layout = ShardLayout::auto_shards(total, DEFAULT_SHARD_TASKS as u32);
        ShardColumns::from_sequential(layout, items)
            .map_err(|error| TaskError::new(error.to_string()))
    }

    pub fn register_data_task<T, F>(
        &mut self,
        name: &str,
        f: F,
    ) -> Result<DataHandle<T>, RegistryError>
    where
        T: Any + Send + Sync + 'static,
        F: Fn(&TaskContext) -> Result<T, TaskError> + Send + Sync + 'static,
    {
        self.register_data_task_with_deps(name, &[], f)
    }

    pub fn register_data_task_with_deps<T, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        f: F,
    ) -> Result<DataHandle<T>, RegistryError>
    where
        T: Any + Send + Sync + 'static,
        F: Fn(&TaskContext) -> Result<T, TaskError> + Send + Sync + 'static,
    {
        let full_name = self.check_name_qualified(name)?;
        let task = self.register_with_deps_unchecked(full_name.clone(), name, deps, move |ctx| {
            f(ctx).map(output)
        });
        self.data_names.insert(
            full_name,
            DataSlot {
                task,
                type_id: TypeId::of::<T>(),
                type_name: type_name::<T>(),
            },
        );
        Ok(DataHandle::new(task))
    }

    pub fn register_task<D, O, F>(
        &mut self,
        name: &str,
        data: DataHandle<D>,
        body: F,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        D: Sharded + Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        F: for<'a> Fn(&TaskContext, D::View<'a>) -> Result<Vec<O>, TaskError>
            + Send
            + Sync
            + 'static,
    {
        self.register_task_with_deps(name, &[], data, body)
    }

    pub fn register_task_with_deps<D, O, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        data: DataHandle<D>,
        body: F,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        D: Sharded + Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        F: for<'a> Fn(&TaskContext, D::View<'a>) -> Result<Vec<O>, TaskError>
            + Send
            + Sync
            + 'static,
    {
        self.register_task_with_policy(
            name,
            deps,
            data,
            StagePolicy::new(DEFAULT_SHARD_TASKS),
            body,
        )
    }

    pub fn register_task_slice<T, O, F, I>(
        &mut self,
        name: &str,
        data: I,
        body: F,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        T: Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        I: DataInput<T>,
        F: for<'a> Fn(&'a [T]) -> Result<Vec<O>, TaskError> + Send + Sync + 'static,
    {
        let data = data.resolve(self)?;
        self.register_task(name, data, move |_ctx, view| body(view.values()))
    }

    pub fn register_task_slice_infallible<T, O, F, I>(
        &mut self,
        name: &str,
        data: I,
        body: F,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        T: Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        I: DataInput<T>,
        F: for<'a> Fn(&'a [T]) -> Vec<O> + Send + Sync + 'static,
    {
        self.register_task_slice(name, data, move |values| Ok(body(values)))
    }

    pub fn register_task_infallible<D, O, F>(
        &mut self,
        name: &str,
        data: DataHandle<D>,
        body: F,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        D: Sharded + Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        F: for<'a> Fn(D::View<'a>) -> Vec<O> + Send + Sync + 'static,
    {
        self.register_task(name, data, move |_ctx, view| Ok(body(view)))
    }

    pub fn register_task_slice_with_deps<T, O, F, I>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        data: I,
        body: F,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        T: Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        I: DataInput<T>,
        F: for<'a> Fn(&'a [T]) -> Result<Vec<O>, TaskError> + Send + Sync + 'static,
    {
        let data = data.resolve(self)?;
        self.register_task_with_deps(name, deps, data, move |_ctx, view| body(view.values()))
    }

    pub fn register_task_slice_ctx<T, O, F, I>(
        &mut self,
        name: &str,
        data: I,
        body: F,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        T: Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        I: DataInput<T>,
        F: for<'a> Fn(&TaskContext, &'a [T]) -> Result<Vec<O>, TaskError> + Send + Sync + 'static,
    {
        let data = data.resolve(self)?;
        self.register_task(name, data, move |ctx, view| body(ctx, view.values()))
    }

    pub fn data_handle<T>(&self, name: impl AsRef<str>) -> Result<DataHandle<T>, RegistryError>
    where
        T: Any,
    {
        let full_name = self.qualified(name.as_ref());
        let name = full_name.as_str();
        let slot = self
            .data_names
            .get(name)
            .ok_or_else(|| RegistryError::UnknownData {
                name: name.to_string(),
            })?;
        if slot.type_id != TypeId::of::<T>() {
            return Err(RegistryError::DataTypeMismatch {
                name: name.to_string(),
                expected: type_name::<T>(),
                actual: slot.type_name,
            });
        }
        Ok(DataHandle::new(slot.task))
    }

    pub fn data_key<T>(&self, key: DataKey<T>) -> Result<DataHandle<T>, RegistryError>
    where
        T: Any,
    {
        self.data_handle::<T>(key.name())
    }

    pub fn data<T>(
        &self,
        name: impl AsRef<str>,
    ) -> Result<DataHandle<ShardColumns<T>>, RegistryError>
    where
        T: Any + Send + Sync + 'static,
    {
        self.data_handle::<ShardColumns<T>>(name)
    }

    pub fn data_bundle_by_names<'a, T>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Result<DataBundle, RegistryError>
    where
        T: Sharded + Any + Send + Sync + 'static,
    {
        let mut bundle = DataBundle::new();
        for name in names {
            let handle = self.data_handle::<T>(name)?;
            bundle.add(handle);
        }
        Ok(bundle)
    }

    pub fn data_bundle<T>(&self, handles: impl IntoIterator<Item = DataHandle<T>>) -> DataBundle
    where
        T: Sharded + Any + Send + Sync + 'static,
    {
        DataBundle::from_handles(handles)
    }

    pub fn register_task_bundle<O, F>(
        &mut self,
        name: &str,
        data: DataBundle,
        body: F,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        O: Any + Clone + Send + Sync + 'static,
        F: for<'a> Fn(&TaskContext, DataBundleView<'a>) -> Result<Vec<O>, TaskError>
            + Send
            + Sync
            + 'static,
    {
        self.register_task_bundle_with_deps(name, &[], data, body)
    }

    pub fn register_task_bundle_with_deps<O, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        data: DataBundle,
        body: F,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        O: Any + Clone + Send + Sync + 'static,
        F: for<'a> Fn(&TaskContext, DataBundleView<'a>) -> Result<Vec<O>, TaskError>
            + Send
            + Sync
            + 'static,
    {
        let mut all_deps = deps.to_vec();
        for task in data.task_ids() {
            if !all_deps.contains(&task) {
                all_deps.push(task);
            }
        }
        let data = Arc::new(data);
        let body = Arc::new(body);
        let skip_data = Arc::clone(&data);
        let slot_cap = DEFAULT_SHARD_TASKS;
        let slot_cap_u32 = u32::try_from(slot_cap).unwrap_or(u32::MAX);
        self.register_ordered_group(
            name,
            &all_deps,
            slot_cap,
            move |ctx, range| {
                let view = data.view(ctx, range.index);
                let shard_count = view.shard_count()?;
                if shard_count > slot_cap_u32 {
                    let noun = if slot_cap_u32 == 1 { "slot" } else { "slots" };
                    return Err(TaskError::new(format!(
                        "data bundle task has {shard_count} data shards but only {slot_cap_u32} {noun}"
                    )));
                }
                body(ctx, view)
            },
            move |ctx, shard| {
                let view = skip_data.view(ctx, shard as u32);
                let Ok((shard_count, is_empty)) = view.shard_count_and_is_empty() else {
                    return false;
                };
                if shard_count > slot_cap_u32 {
                    return false;
                }
                is_empty
            },
            Vec::new,
            |_ctx| false,
            Vec::new,
        )
    }

    pub fn register_task_with_policy<D, O, F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        data: DataHandle<D>,
        policy: StagePolicy,
        body: F,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        D: Sharded + Any + Send + Sync + 'static,
        O: Any + Clone + Send + Sync + 'static,
        F: for<'a> Fn(&TaskContext, D::View<'a>) -> Result<Vec<O>, TaskError>
            + Send
            + Sync
            + 'static,
    {
        let data_task = data.task();
        let mut all_deps = deps.to_vec();
        if !all_deps.contains(&data_task) {
            all_deps.push(data_task);
        }
        let body = Arc::new(body);
        let skip_data = data_task;
        let slot_cap = if policy.access == StageAccess::Serial {
            1
        } else {
            policy.max_tasks.max(1)
        };
        let slot_cap_u32 = u32::try_from(slot_cap).unwrap_or(u32::MAX);
        self.register_ordered_group(
            name,
            &all_deps,
            slot_cap,
            move |ctx, range| {
                let source = ctx.get::<D>(data_task)?;
                let shard_count = source.shard_count();
                if shard_count > slot_cap_u32 {
                    let noun = if slot_cap_u32 == 1 { "slot" } else { "slots" };
                    return Err(TaskError::new(format!(
                        "sharded task has {shard_count} data shards but only {slot_cap_u32} {noun}"
                    )));
                }
                let view = source
                    .view(range.index)
                    .ok_or_else(|| TaskError::new(format!("shard {} has no data", range.index)))?;
                body(ctx, view)
            },
            move |ctx, shard| {
                let Ok(source) = ctx.get::<D>(skip_data) else {
                    return false;
                };
                if source.shard_count() > slot_cap_u32 {
                    return false;
                }
                source.view(shard as u32).is_none_or(|view| view.is_empty())
            },
            Vec::new,
            |_ctx| false,
            Vec::new,
        )
    }

    pub fn register_with_skip<F, S, D>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        f: F,
        skip_if: S,
        default_outputs: D,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
        S: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        D: Fn() -> TaskOutputs + Send + Sync + 'static,
    {
        self.register_with_skip_policy(name, deps, f, SkipPolicy::new(skip_if, default_outputs))
    }

    pub fn register_with_skip_ctx<F, S, D>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        f: F,
        skip_if: S,
        default_outputs: D,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
        S: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        D: Fn(&TaskContext) -> TaskOutputs + Send + Sync + 'static,
    {
        self.register_with_skip_policy(
            name,
            deps,
            f,
            SkipPolicy::with_context(skip_if, default_outputs),
        )
    }

    fn register_with_skip_policy<F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        f: F,
        policy: SkipPolicy,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.check_name(name)?;
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        let id = self.builder.add_with_output_deps(name, &outputs, &[], f);
        self.builder.set_skip_policy(id, policy);
        self.names.insert(self.qualified(name), id);
        Ok(id)
    }

    pub fn register_continuation_with_skip<F, S, D>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        f: F,
        skip_if: S,
        default_outputs: D,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext, Option<TaskContinuation>) -> TaskResult + Send + Sync + 'static,
        S: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        D: Fn() -> TaskOutputs + Send + Sync + 'static,
    {
        self.check_name(name)?;
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        let id = self.builder.add_continuation_full(name, &outputs, &[], f);
        self.builder
            .set_skip_policy(id, SkipPolicy::new(skip_if, default_outputs));
        self.names.insert(self.qualified(name), id);
        Ok(id)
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
        self.register_full(name, deps, &[], f)
    }

    pub fn register_with_output_deps_and_skip<F, S, D>(
        &mut self,
        name: &str,
        deps: &[(TaskId, &str)],
        f: F,
        skip_if: S,
        default_outputs: D,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
        S: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        D: Fn() -> TaskOutputs + Send + Sync + 'static,
    {
        self.check_name(name)?;
        let id = self.builder.add_with_output_deps(name, deps, &[], f);
        self.builder
            .set_skip_policy(id, SkipPolicy::new(skip_if, default_outputs));
        self.names.insert(self.qualified(name), id);
        Ok(id)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_dag_task_group<F, M, S, D, MS, MD>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        task_count: usize,
        body: F,
        merge: M,
        skip_if: S,
        default_outputs: D,
        merge_skip_if: MS,
        merge_default: MD,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        F: Fn(&TaskContext, ShardRange) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
        M: Fn(&TaskContext, &[TaskId]) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
        S: Fn(&TaskContext, usize) -> bool + Send + Sync + 'static,
        D: Fn() -> TaskOutputs + Send + Sync + 'static,
        MS: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        MD: Fn() -> TaskOutputs + Send + Sync + 'static,
    {
        let task_count = u32::try_from(task_count.max(1)).map_err(|_| {
            RegistryError::InvalidGraph("task group has too many tasks".to_string())
        })?;
        let spec = ShardLayout::new(task_count, 1);
        self.check_name(name)?;
        for range in spec.ranges() {
            let shard_name = format!("{name}.{}", range.index);
            self.check_name(&shard_name)?;
        }
        let body = Arc::new(body);
        let skip_if = Arc::new(skip_if);
        let default_outputs = Arc::new(default_outputs);
        let mut task_ids = Vec::with_capacity(spec.shard_count() as usize);

        for range in spec.ranges() {
            let shard_name = format!("{name}.{}", range.index);
            let body = Arc::clone(&body);
            let skip_if = Arc::clone(&skip_if);
            let default_outputs = Arc::clone(&default_outputs);
            let id = self.register_with_skip(
                &shard_name,
                deps,
                move |ctx| body(ctx, range),
                move |ctx| skip_if(ctx, range.index as usize),
                move || default_outputs(),
            )?;
            task_ids.push(id);
        }

        let merge = Arc::new(merge);
        let merge_skip_if = Arc::new(merge_skip_if);
        let merge_default = Arc::new(merge_default);
        let merge_ids = task_ids.clone();
        let merge_id = self.register_with_skip(
            name,
            &task_ids,
            move |ctx| merge(ctx, &merge_ids),
            move |ctx| merge_skip_if(ctx),
            move || merge_default(),
        )?;
        Ok(DagTaskGroup {
            merge: merge_id,
            tasks: task_ids,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_ordered_group<T, F, S, D, MS, MD>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        task_count: usize,
        body: F,
        skip_if: S,
        default_outputs: D,
        merge_skip_if: MS,
        merge_default: MD,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
        F: Fn(&TaskContext, ShardRange) -> Result<Vec<T>, TaskError> + Send + Sync + 'static,
        S: Fn(&TaskContext, usize) -> bool + Send + Sync + 'static,
        D: Fn() -> Vec<T> + Send + Sync + 'static,
        MS: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        MD: Fn() -> Vec<T> + Send + Sync + 'static,
    {
        self.register_dag_task_group(
            name,
            deps,
            task_count,
            move |ctx, range| body(ctx, range).map(output),
            move |ctx, tasks| {
                enum Part<T> {
                    Owned(Vec<T>),
                    Shared(Arc<Vec<T>>),
                }
                let mut parts = Vec::with_capacity(tasks.len());
                let mut total = 0usize;
                for id in tasks {
                    let part = match ctx.try_take::<Vec<T>>(*id)? {
                        Some(vec) => {
                            total = total.saturating_add(vec.len());
                            Part::Owned(vec)
                        }
                        None => {
                            let shared = ctx.get::<Vec<T>>(*id)?;
                            total = total.saturating_add(shared.len());
                            Part::Shared(shared)
                        }
                    };
                    parts.push(part);
                }
                // Reuse the first non-empty owned buffer when no preceding part has items.
                let reuse_idx = {
                    let mut found = None;
                    for (i, part) in parts.iter().enumerate() {
                        match part {
                            Part::Owned(vec) if !vec.is_empty() => {
                                found = Some(i);
                                break;
                            }
                            Part::Owned(_) => {}
                            Part::Shared(shared) => {
                                if !shared.is_empty() {
                                    break;
                                }
                            }
                        }
                    }
                    found
                };
                let merged = if let Some(idx) = reuse_idx {
                    let Part::Owned(mut base) =
                        std::mem::replace(&mut parts[idx], Part::Owned(Vec::new()))
                    else {
                        unreachable!();
                    };
                    base.reserve(total.saturating_sub(base.len()));
                    for part in parts.into_iter().skip(idx + 1) {
                        match part {
                            Part::Owned(vec) => base.extend(vec),
                            Part::Shared(shared) => base.extend(shared.iter().cloned()),
                        }
                    }
                    base
                } else {
                    let mut out = Vec::with_capacity(total);
                    for part in parts {
                        match part {
                            Part::Owned(vec) => out.extend(vec),
                            Part::Shared(shared) => out.extend(shared.iter().cloned()),
                        }
                    }
                    out
                };
                Ok(output(merged))
            },
            skip_if,
            move || output(default_outputs()),
            merge_skip_if,
            move || output(merge_default()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_ordered_group_with_policy<T, F, S, D, MS, MD>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        policy: StagePolicy,
        body: F,
        skip_if: S,
        default_outputs: D,
        merge_skip_if: MS,
        merge_default: MD,
    ) -> Result<DagTaskGroup, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
        F: Fn(&TaskContext, ShardRange) -> Result<Vec<T>, TaskError> + Send + Sync + 'static,
        S: Fn(&TaskContext, usize) -> bool + Send + Sync + 'static,
        D: Fn() -> Vec<T> + Send + Sync + 'static,
        MS: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        MD: Fn() -> Vec<T> + Send + Sync + 'static,
    {
        let max_tasks = if policy.access == StageAccess::Serial {
            1
        } else {
            policy.max_tasks
        };
        self.register_ordered_group(
            name,
            deps,
            max_tasks,
            body,
            skip_if,
            default_outputs,
            merge_skip_if,
            merge_default,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_claim_group<T, F, S, D, MS, MD>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        task_count: usize,
        body: F,
        skip_if: S,
        default_outputs: D,
        merge_skip_if: MS,
        merge_default: MD,
    ) -> Result<ShardTaskGroup, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
        F: Fn(&TaskContext, &ShardClaimer) -> Result<Vec<ShardPart<T>>, TaskError>
            + Send
            + Sync
            + 'static,
        S: Fn(&TaskContext, usize) -> bool + Send + Sync + 'static,
        D: Fn() -> Vec<ShardPart<T>> + Send + Sync + 'static,
        MS: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        MD: Fn() -> Vec<T> + Send + Sync + 'static,
    {
        let claimer = Arc::new(ShardClaimer::new(ShardLayout::new(0, 1)));
        let body = Arc::new(body);
        let tasks_body = Arc::clone(&body);
        let tasks_claimer = Arc::clone(&claimer);
        let merge_claimer = Arc::clone(&claimer);
        let group = self.register_dag_task_group(
            name,
            deps,
            task_count,
            move |ctx, _range| {
                let parts = tasks_body(ctx, &tasks_claimer)?;
                Ok(output(parts))
            },
            move |ctx, task_ids| {
                let spec = merge_claimer.spec();
                let mut parts =
                    ShardParts::try_new(spec).map_err(|error| TaskError::new(error.to_string()))?;
                for id in task_ids {
                    if let Some(produced) = ctx.try_take::<Vec<ShardPart<T>>>(*id)? {
                        for part in produced {
                            parts
                                .insert(part)
                                .map_err(|error| TaskError::new(error.to_string()))?;
                        }
                    } else {
                        let produced = ctx.get::<Vec<ShardPart<T>>>(*id)?;
                        for part in produced.iter().cloned() {
                            parts
                                .insert(part)
                                .map_err(|error| TaskError::new(error.to_string()))?;
                        }
                    }
                }
                let merged = parts
                    .finish()
                    .map_err(|error| TaskError::new(error.to_string()))?;
                Ok(output(merged))
            },
            skip_if,
            move || output(default_outputs()),
            merge_skip_if,
            move || output(merge_default()),
        )?;
        Ok(ShardTaskGroup {
            tasks: group.tasks,
            merge: group.merge,
            claimer,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_claim_group_with_policy<T, F, S, D, MS, MD>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        policy: StagePolicy,
        body: F,
        skip_if: S,
        default_outputs: D,
        merge_skip_if: MS,
        merge_default: MD,
    ) -> Result<ShardTaskGroup, RegistryError>
    where
        T: Any + Clone + Send + Sync + 'static,
        F: Fn(&TaskContext, &ShardClaimer) -> Result<Vec<ShardPart<T>>, TaskError>
            + Send
            + Sync
            + 'static,
        S: Fn(&TaskContext, usize) -> bool + Send + Sync + 'static,
        D: Fn() -> Vec<ShardPart<T>> + Send + Sync + 'static,
        MS: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        MD: Fn() -> Vec<T> + Send + Sync + 'static,
    {
        let max_tasks = if policy.access == StageAccess::Serial {
            1
        } else {
            policy.max_tasks
        };
        self.register_claim_group(
            name,
            deps,
            max_tasks,
            body,
            skip_if,
            default_outputs,
            merge_skip_if,
            merge_default,
        )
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
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        self.register_full(name, &outputs, resources, f)
    }

    pub fn register_with_locks<F>(
        &mut self,
        name: &str,
        deps: &[TaskId],
        locks: &[ResourceLock],
        f: F,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        let names: Vec<&str> = locks.iter().map(|lock| lock.as_str()).collect();
        self.register_with(name, deps, &names, f)
    }

    pub fn register_full<F>(
        &mut self,
        name: &str,
        deps: &[(TaskId, &str)],
        resources: &[&str],
        f: F,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.check_name(name)?;
        let id = self.builder.add_with_output_deps(name, deps, resources, f);
        self.names.insert(self.qualified(name), id);
        Ok(id)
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
        self.check_name(name)?;
        let id = self.builder.add_prunable(name, deps, f);
        self.names.insert(self.qualified(name), id);
        Ok(id)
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
        self.check_name(name)?;
        let registration = self
            .builder
            .add_id_task(name, inputs, outputs, locks, build);
        self.names.insert(self.qualified(name), registration.task);
        Ok(registration)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_id_task_with_skip<B, F, S, D>(
        &mut self,
        name: &str,
        inputs: &[OutputHandle],
        outputs: &[&str],
        locks: &[&str],
        build: B,
        skip_if: S,
        default_outputs: D,
    ) -> Result<TaskRegistration, RegistryError>
    where
        B: FnOnce(TaskRegistration) -> F,
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
        S: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        D: Fn() -> TaskOutputs + Send + Sync + 'static,
    {
        self.check_name(name)?;
        let registration = self
            .builder
            .add_id_task(name, inputs, outputs, locks, build);
        self.builder
            .set_skip_policy(registration.task, SkipPolicy::new(skip_if, default_outputs));
        self.names.insert(self.qualified(name), registration.task);
        Ok(registration)
    }

    pub fn register_id_prunable_task<B, F>(
        &mut self,
        name: &str,
        inputs: &[OutputHandle],
        outputs: &[&str],
        locks: &[&str],
        build: B,
    ) -> Result<TaskRegistration, RegistryError>
    where
        B: FnOnce(TaskRegistration) -> F,
        F: Fn(&TaskContext) -> TaskResult + Send + Sync + 'static,
    {
        self.check_name(name)?;
        let registration = self
            .builder
            .add_id_prunable_task(name, inputs, outputs, locks, build);
        self.names.insert(self.qualified(name), registration.task);
        Ok(registration)
    }

    pub fn register_resource_task<F>(
        &mut self,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        locks: &[&str],
        f: F,
    ) -> Result<TaskId, RegistryError>
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        self.check_name(name)?;
        let id = self
            .builder
            .add_resource_task(name, inputs, outputs, locks, f);
        self.names.insert(self.qualified(name), id);
        Ok(id)
    }

    pub fn declare_external_resource(&mut self, resource: &str) {
        self.builder.declare_external_resource(resource);
    }

    pub fn retain_output(&mut self, task: TaskId, output: &str) {
        self.builder.retain_output(task, output);
    }

    pub fn retain_id_output(&mut self, handle: OutputHandle) {
        self.builder.retain_id_output(handle);
    }

    pub fn retain_typed_output<T>(&mut self, output: TypedOutput<T>) {
        self.builder.retain_id_output(output.handle());
    }

    pub fn tag_task(&mut self, task: TaskId, tags: &[&str]) {
        self.builder.tag_task(task, tags);
    }

    pub fn tag_output(&mut self, task: TaskId, output: &str, tags: &[&str]) {
        self.builder.tag_output(task, output, tags);
    }

    pub fn after_task_tag(&mut self, task: TaskId, tag: &str) {
        self.builder.after_task_tag(task, tag);
    }

    pub fn join_output_tag(&mut self, task: TaskId, tag: &str) {
        self.builder.join_output_tag(task, tag);
    }

    pub fn set_priority(&mut self, task: TaskId, priority: u8) {
        self.builder.set_priority(task, priority);
    }

    pub fn set_auto_priority(&mut self, enabled: bool) {
        self.builder.set_auto_priority(enabled);
    }

    pub fn set_phase(&mut self, task: TaskId, phase: TaskPhase) {
        self.builder.set_phase(task, phase);
    }

    pub fn enforce_phase_barriers(&mut self) {
        self.builder.enforce_phase_barriers();
    }

    pub fn enforce_conflict_phase_barriers(&mut self) {
        self.builder.enforce_conflict_phase_barriers();
    }

    pub fn declare_write(&mut self, task: TaskId, scope: &str) {
        self.builder.declare_write(task, scope);
    }

    pub fn declare_write_scope(&mut self, task: TaskId, scope: ScopeName) {
        self.builder.declare_write_scope(task, scope);
    }

    pub fn declare_read(&mut self, task: TaskId, scope: &str) {
        self.builder.declare_read(task, scope);
    }

    pub fn declare_read_scope(&mut self, task: TaskId, scope: ScopeName) {
        self.builder.declare_read_scope(task, scope);
    }

    pub fn declare_write_range(&mut self, task: TaskId, scope: &str, start: u32, end: u32) {
        self.builder.declare_write_range(task, scope, start, end);
    }

    pub fn declare_read_range(&mut self, task: TaskId, scope: &str, start: u32, end: u32) {
        self.builder.declare_read_range(task, scope, start, end);
    }

    pub fn emit_event(&mut self, task: TaskId, event: &str, key: &str) {
        self.builder.emit_event(task, event, key);
    }

    pub fn emit_topic<T>(&mut self, task: TaskId, topic: EventTopic<T>) {
        self.builder.emit_topic(task, topic);
    }

    pub fn join_event(&mut self, task: TaskId, event: &str, key: &str) {
        self.builder.join_event(task, event, key);
    }

    pub fn join_topic<T>(&mut self, task: TaskId, topic: EventTopic<T>) {
        self.builder.join_topic(task, topic);
    }

    pub fn event_mode(&self, _event: &str) -> EventMode {
        EventMode::AllProducers
    }

    pub fn use_pipes(&mut self, enabled: bool) {
        self.builder.use_pipes(enabled);
    }

    pub fn add_dependency(&mut self, task: TaskId, dependency: TaskId) {
        self.builder.add_dependency(task, dependency);
    }

    pub fn task_id(&self, name: &str) -> Option<TaskId> {
        self.names.get(&self.qualified(name)).copied()
    }

    pub fn task_ids(&self) -> &BTreeMap<String, TaskId> {
        &self.names
    }

    pub fn task_key(&self, task: TaskId) -> Option<&str> {
        self.builder.task_key(task)
    }

    pub fn task_count(&self) -> usize {
        self.builder.len()
    }

    /// Validate all registered tasks, dependencies, tags, events, phases, and
    /// scopes, returning a [`Dag`] ready for `shardag_plan::CompiledDag::compile`.
    pub fn build(self) -> Result<Dag, RegistryError> {
        Ok(self.builder.build()?)
    }

    fn check_name(&self, name: &str) -> Result<(), RegistryError> {
        let _ = self.check_name_qualified(name)?;
        Ok(())
    }

    fn check_name_qualified(&self, name: &str) -> Result<String, RegistryError> {
        let name = self.qualified(name);
        if self.names.contains_key(&name) {
            return Err(RegistryError::DuplicateName { name });
        }
        Ok(name)
    }

    fn register_with_deps_unchecked<F>(
        &mut self,
        full_name: String,
        name: &str,
        deps: &[TaskId],
        f: F,
    ) -> TaskId
    where
        F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        let outputs: Vec<(TaskId, &str)> = deps.iter().map(|&id| (id, DEFAULT_OUTPUT)).collect();
        let id = self.builder.add_with_output_deps(name, &outputs, &[], f);
        self.names.insert(full_name, id);
        id
    }
}
