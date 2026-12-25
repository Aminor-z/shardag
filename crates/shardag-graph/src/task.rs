//! Core task contracts, typed outputs, execution context, and heterogeneous
//! external-node definitions.

use std::any::Any;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use crate::events::{EventStore, EventTopic};

/// Strongly-typed task identifier backed by a `u32` index.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub u32);

impl TaskId {
    pub const MAX: Self = Self(u32::MAX);

    #[inline]
    pub const fn new(index: usize) -> Self {
        assert!(index <= u32::MAX as usize, "TaskId overflow");
        Self(index as u32)
    }

    #[inline]
    pub const fn from_u32(raw: u32) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

impl std::fmt::Display for TaskId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<u32> for TaskId {
    #[inline]
    fn from(raw: u32) -> Self {
        Self(raw)
    }
}

/// Strongly-typed resource identifier backed by a `u32` index.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceId(pub u32);

impl ResourceId {
    pub const MAX: Self = Self(u32::MAX);

    #[inline]
    pub const fn new(index: usize) -> Self {
        assert!(index <= u32::MAX as usize, "ResourceId overflow");
        Self(index as u32)
    }

    #[inline]
    pub const fn from_u32(raw: u32) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

impl std::fmt::Display for ResourceId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<u32> for ResourceId {
    #[inline]
    fn from(raw: u32) -> Self {
        Self(raw)
    }
}

/// Strongly-typed output identifier backed by a `u32` index.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OutputId(pub u32);

impl OutputId {
    pub const MAX: Self = Self(u32::MAX);

    #[inline]
    pub const fn new(index: usize) -> Self {
        assert!(index <= u32::MAX as usize, "OutputId overflow");
        Self(index as u32)
    }

    #[inline]
    pub const fn from_u32(raw: u32) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

impl std::fmt::Display for OutputId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<u32> for OutputId {
    #[inline]
    fn from(raw: u32) -> Self {
        Self(raw)
    }
}

/// Const-constructible resource lock name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceLock(pub &'static str);

impl ResourceLock {
    #[inline]
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl std::fmt::Display for ResourceLock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

/// Const-constructible read/write scope name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScopeName(pub &'static str);

impl ScopeName {
    #[inline]
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl std::fmt::Display for ScopeName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

/// Zero-sized compile-time key for reading typed environment state from [`TaskContext`].
pub struct EnvKey<E>(PhantomData<fn() -> E>);

impl<E> EnvKey<E> {
    #[inline]
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<E> Default for EnvKey<E> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<E> Clone for EnvKey<E> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<E> Copy for EnvKey<E> {}

impl<E> std::fmt::Debug for EnvKey<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("EnvKey")
            .field(&std::any::type_name::<E>())
            .finish()
    }
}

impl<E> PartialEq for EnvKey<E> {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl<E> Eq for EnvKey<E> {}

impl<E> std::hash::Hash for EnvKey<E> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, _state: &mut H) {}
}

/// Typed description of a heterogeneous external operation (GPU, disk, network, custom).
pub trait ExternalOp: Send + Sync + 'static {
    type Req: Send + 'static;
    type Resp: Send + Sync + 'static;
    const CLASS: DeviceClass;
    /// Optional human-readable operation name (defaults to `""` since `type_name`
    /// is not yet stable as a `const fn` on Rust 1.85).
    const NAME: &'static str = "";
}

/// Single task output: thread-safe, downcastable type-erased value.
pub type TaskOutput = Arc<dyn Any + Send + Sync>;

/// Default output name used by `add_with_deps` / `TaskContext::get`.
pub const DEFAULT_OUTPUT: &str = "out";

thread_local! {
    static LOCAL_DISPATCH_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// Returns `true` when the calling worker thread is currently executing inside
/// a nested compute dispatch (used to prevent a task from yielding to itself).
#[inline]
pub fn local_dispatch_active() -> bool {
    LOCAL_DISPATCH_ACTIVE.with(Cell::get)
}

/// RAII guard restoring the per-thread `local_dispatch_active` flag even on unwind.
///
/// `!Send + !Sync` so it cannot be moved across threads and corrupt another
/// thread's local flag.
pub struct LocalDispatchGuard {
    prev: bool,
    _not_send_sync: PhantomData<*mut ()>,
}

impl LocalDispatchGuard {
    #[inline]
    pub fn enter() -> Self {
        Self {
            prev: set_local_dispatch_active(true),
            _not_send_sync: PhantomData,
        }
    }
}

impl Drop for LocalDispatchGuard {
    #[inline]
    fn drop(&mut self) {
        set_local_dispatch_active(self.prev);
    }
}

/// Plumbing for `shardag-exec`: sets the per-thread nested compute dispatch flag.
#[inline]
pub fn set_local_dispatch_active(active: bool) -> bool {
    LOCAL_DISPATCH_ACTIVE.with(|flag| {
        let prev = flag.get();
        flag.set(active);
        prev
    })
}

/// Device/class label carried by a heterogeneous external DAG node.
///
/// The scheduler treats all external classes uniformly; the label lets the
/// backend route requests and lets reporting attribute wait time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeviceClass {
    Gpu,
    DiskIo,
    NetIo,
    Custom(u16),
}

/// Whether a DAG node executes synchronously on a CPU worker or is prepared on
/// CPU and dispatched asynchronously to an external backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecKind {
    Cpu,
    External(DeviceClass),
}

/// Single-use owned payload wrapper allowing `!Sync` values (`T: Send + 'static`)
/// to be moved through [`ExternalPayload`] (`Arc<dyn Any + Send + Sync>`) and
/// consumed by value exactly once.
///
/// Since `Mutex<Option<T>>: Sync` for `T: Send`, `OwnedReq<T>` satisfies `Sync`
/// without requiring `T: Sync`. Poisoned mutexes are recovered cleanly.
pub struct OwnedReq<T>(Mutex<Option<T>>);

impl<T> OwnedReq<T> {
    #[inline]
    pub fn new(value: T) -> Self {
        Self(Mutex::new(Some(value)))
    }

    /// Take the wrapped value once; subsequent calls return `None`.
    #[inline]
    pub fn take(&self) -> Option<T> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }

    /// Returns `true` if the wrapped value has already been taken.
    #[inline]
    pub fn is_taken(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_none()
    }
}

impl<T> std::fmt::Debug for OwnedReq<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnedReq")
            .field("taken", &self.is_taken())
            .finish()
    }
}

type DynExternalJobFn = Box<dyn FnOnce() -> Result<TaskOutputs, TaskError> + Send + 'static>;

/// Single-use type-erased closure job executed by an external closure worker pool.
pub struct DynExternalJob(Mutex<Option<DynExternalJobFn>>);

impl DynExternalJob {
    #[inline]
    pub fn new<F>(f: F) -> Self
    where
        F: FnOnce() -> Result<TaskOutputs, TaskError> + Send + 'static,
    {
        Self(Mutex::new(Some(Box::new(f))))
    }

    /// Take the wrapped closure once; subsequent calls return `None`.
    #[inline]
    pub fn take(
        &self,
    ) -> Option<Box<dyn FnOnce() -> Result<TaskOutputs, TaskError> + Send + 'static>> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }

    /// Take and invoke the wrapped closure, returning an error with code
    /// `"external_payload_consumed"` if it was already taken.
    pub fn run(&self) -> Result<TaskOutputs, TaskError> {
        let Some(job) = self.take() else {
            return Err(
                TaskError::new("external closure job has already been consumed")
                    .with_code("external_payload_consumed"),
            );
        };
        job()
    }
}

impl std::fmt::Debug for DynExternalJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let taken = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_none();
        f.debug_struct("DynExternalJob")
            .field("taken", &taken)
            .finish()
    }
}

/// Type-erased payload handed to an external backend upon submission.
pub type ExternalPayload = Arc<dyn Any + Send + Sync>;

/// Request produced by an external node's non-blocking prepare closure.
#[derive(Clone)]
pub struct ExternalSubmitRequest {
    pub class: DeviceClass,
    pub payload: ExternalPayload,
    pub deadline: Option<Duration>,
}

impl ExternalSubmitRequest {
    pub fn new(class: DeviceClass, payload: ExternalPayload) -> Self {
        Self {
            class,
            payload,
            deadline: None,
        }
    }

    pub fn typed<T: Send + Sync + 'static>(class: DeviceClass, payload: T) -> Self {
        Self {
            class,
            payload: Arc::new(payload),
            deadline: None,
        }
    }

    /// Wrap a single-use `T: Send + 'static` payload inside [`OwnedReq<T>`] so
    /// an external backend can consume it by value without requiring `Sync`.
    pub fn owned<T: Send + 'static>(class: DeviceClass, payload: T) -> Self {
        Self {
            class,
            payload: Arc::new(OwnedReq::new(payload)),
            deadline: None,
        }
    }

    /// Wrap a one-shot external closure producing a single typed output `R`.
    pub fn closure<R, F>(class: DeviceClass, job: F) -> Self
    where
        R: Any + Send + Sync + 'static,
        F: FnOnce() -> Result<R, TaskError> + Send + 'static,
    {
        Self::closure_outputs(class, move || job().map(output))
    }

    /// Wrap a one-shot external closure producing full [`TaskOutputs`].
    pub fn closure_outputs<F>(class: DeviceClass, job: F) -> Self
    where
        F: FnOnce() -> Result<TaskOutputs, TaskError> + Send + 'static,
    {
        Self {
            class,
            payload: Arc::new(DynExternalJob::new(job)),
            deadline: None,
        }
    }

    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }
}

impl std::fmt::Debug for ExternalSubmitRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExternalSubmitRequest")
            .field("class", &self.class)
            .field("deadline", &self.deadline)
            .finish_non_exhaustive()
    }
}

/// Non-blocking closure that reads upstream [`TaskContext`] inputs and builds
/// an [`ExternalSubmitRequest`] for an external backend.
pub type ExternalPrepareFn =
    Arc<dyn Fn(&TaskContext) -> Result<ExternalSubmitRequest, TaskError> + Send + Sync + 'static>;

/// Typed handle to one task's default output.
///
/// Carries the producer id plus the expected output type as a compile-time
/// marker; the runtime value still comes from the task output store.
#[derive(Debug)]
pub struct Output<T> {
    task: TaskId,
    _marker: std::marker::PhantomData<fn() -> T>,
}

impl<T> Clone for Output<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Output<T> {}

impl<T> PartialEq for Output<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.task == other.task
    }
}

impl<T> Eq for Output<T> {}

impl<T> std::hash::Hash for Output<T> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.task.hash(state);
    }
}

impl<T> Output<T> {
    /// Plan/registry plumbing: wrap a producer `TaskId` with a typed marker.
    #[inline]
    pub const fn new(task: TaskId) -> Self {
        Self {
            task,
            _marker: std::marker::PhantomData,
        }
    }

    #[inline]
    pub const fn task(&self) -> TaskId {
        self.task
    }
}

/// Registration-time output handle. Hot paths carry only numeric ids; names are
/// kept strictly for debugging and logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OutputHandle {
    id: OutputId,
    producer: TaskId,
}

impl OutputHandle {
    /// Plan/registry plumbing: construct a handle from its assigned id and producer.
    #[inline]
    pub const fn new(id: OutputId, producer: TaskId) -> Self {
        OutputHandle { id, producer }
    }

    #[inline]
    pub const fn id(self) -> OutputId {
        self.id
    }

    #[inline]
    pub const fn producer(self) -> TaskId {
        self.producer
    }
}

/// Strongly-typed wrapper over [`OutputHandle`] carrying the expected payload type `T`.
pub struct TypedOutput<T> {
    handle: OutputHandle,
    _marker: PhantomData<fn() -> T>,
}

impl<T> TypedOutput<T> {
    #[inline]
    pub const fn new(handle: OutputHandle) -> Self {
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub const fn id(self) -> OutputId {
        self.handle.id()
    }

    #[inline]
    pub const fn producer(self) -> TaskId {
        self.handle.producer()
    }

    #[inline]
    pub const fn handle(self) -> OutputHandle {
        self.handle
    }
}

impl<T> Clone for TypedOutput<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for TypedOutput<T> {}

impl<T> std::fmt::Debug for TypedOutput<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TypedOutput")
            .field("handle", &self.handle)
            .field("type", &std::any::type_name::<T>())
            .finish()
    }
}

impl<T> PartialEq for TypedOutput<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.handle == other.handle
    }
}

impl<T> Eq for TypedOutput<T> {}

impl<T> std::hash::Hash for TypedOutput<T> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.handle.hash(state);
    }
}

/// Handles returned by registering an id-addressed task.
#[derive(Clone, Debug)]
pub struct TaskRegistration {
    pub task: TaskId,
    pub default: OutputHandle,
    pub outputs: Vec<OutputHandle>,
    pub output_names: Vec<String>,
}

impl TaskRegistration {
    #[inline]
    pub fn output(&self, index: usize) -> OutputHandle {
        self.outputs[index]
    }
}

/// Three-part output representation consumed by executors: default, named
/// string outputs, and registration-time id outputs.
pub type TaskOutputParts = (
    Option<TaskOutput>,
    Option<BTreeMap<String, TaskOutput>>,
    Vec<(OutputId, TaskOutput)>,
);

/// Group of named and/or id-addressed outputs produced by a single task.
#[derive(Default)]
pub struct TaskOutputs {
    default: Option<TaskOutput>,
    named: Option<BTreeMap<String, TaskOutput>>,
    by_id: Vec<(OutputId, TaskOutput)>,
}

impl TaskOutputs {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.default.is_none()
            && self.by_id.is_empty()
            && self.named.as_ref().is_none_or(|m| m.is_empty())
    }

    #[inline]
    pub fn single<T: Any + Send + Sync>(value: T) -> Self {
        Self::new().with(DEFAULT_OUTPUT, value)
    }

    /// Wrap an already-allocated [`TaskOutput`] as the default output without re-boxing.
    #[inline]
    pub fn single_raw(value: TaskOutput) -> Self {
        Self {
            default: Some(value),
            named: None,
            by_id: Vec::new(),
        }
    }

    /// Insert or overwrite a named output.
    #[inline]
    pub fn with<T: Any + Send + Sync>(mut self, name: &str, value: T) -> Self {
        self.insert(name, Arc::new(value));
        self
    }

    /// Hot path: record an output under its registration-time [`OutputHandle::id`].
    ///
    /// Note: unlike [`Self::with`]/[`Self::insert`], duplicate ids are rejected
    /// during validation rather than overwritten, and [`Self::get_id`] returns
    /// the first matching entry.
    #[inline]
    pub fn with_id<T: Any + Send + Sync>(mut self, id: OutputId, value: T) -> Self {
        self.by_id.push((id, Arc::new(value)));
        self
    }

    /// Record a strongly-typed output under its [`TypedOutput`] handle.
    #[inline]
    pub fn with_typed<T: Any + Send + Sync>(self, output: TypedOutput<T>, value: T) -> Self {
        self.with_id(output.id(), value)
    }

    /// Insert a pre-wrapped [`TaskOutput`] under its registration-time [`OutputId`].
    #[inline]
    pub fn with_id_raw(mut self, id: OutputId, value: TaskOutput) -> Self {
        self.by_id.push((id, value));
        self
    }

    #[inline]
    pub fn get_id(&self, id: OutputId) -> Option<&TaskOutput> {
        self.by_id
            .iter()
            .find_map(|(candidate, value)| (*candidate == id).then_some(value))
    }

    #[inline]
    pub fn contains_id(&self, id: OutputId) -> bool {
        self.get_id(id).is_some()
    }

    /// Executor plumbing: inspect id-addressed outputs for ownership checks.
    #[inline]
    pub fn id_pairs(&self) -> &[(OutputId, TaskOutput)] {
        &self.by_id
    }

    #[inline]
    pub fn insert(&mut self, name: &str, value: TaskOutput) {
        if name == DEFAULT_OUTPUT {
            self.default = Some(value);
        } else {
            self.named
                .get_or_insert_with(BTreeMap::new)
                .insert(name.to_string(), value);
        }
    }

    #[inline]
    pub fn get(&self, name: &str) -> Option<&TaskOutput> {
        if name == DEFAULT_OUTPUT {
            self.default.as_ref()
        } else {
            self.named.as_ref().and_then(|values| values.get(name))
        }
    }

    /// Iterate string-keyed outputs without extra map allocation.
    pub fn into_pairs(self) -> impl Iterator<Item = (String, TaskOutput)> {
        let default = self
            .default
            .map(|value| (DEFAULT_OUTPUT.to_string(), value));
        let named = self.named.into_iter().flatten();
        default.into_iter().chain(named)
    }

    /// Executor plumbing: decompose outputs without allocating.
    #[inline]
    pub fn into_parts(self) -> TaskOutputParts {
        (self.default, self.named, self.by_id)
    }

    /// Convert string-keyed outputs (`default` and `named`) into a map.
    ///
    /// Id-addressed outputs in `by_id` are not included.
    pub fn into_map(self) -> BTreeMap<String, TaskOutput> {
        self.into_pairs().collect()
    }
}

impl std::fmt::Debug for TaskOutputs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskOutputs")
            .field("default", &self.default.is_some())
            .field("named", &self.named.as_ref().map(BTreeMap::len))
            .field("by_id", &self.by_id.len())
            .finish()
    }
}

/// Convenience helper equivalent to [`TaskOutputs::single`].
#[inline]
pub fn output<T: Any + Send + Sync>(value: T) -> TaskOutputs {
    TaskOutputs::single(value)
}

/// Convenience helper for a single named output.
#[inline]
pub fn named_output<T: Any + Send + Sync>(name: &str, value: T) -> TaskOutputs {
    TaskOutputs::new().with(name, value)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskError {
    pub message: String,
    /// Optional stable category for callers branching without parsing `message`.
    pub code: Option<&'static str>,
}

impl TaskError {
    #[cold]
    pub fn new(message: impl Into<String>) -> Self {
        TaskError {
            message: message.into(),
            code: None,
        }
    }

    #[cold]
    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    #[inline]
    pub fn code(&self) -> Option<&'static str> {
        self.code
    }

    #[cold]
    #[inline(never)]
    pub fn missing_dependency(id: TaskId) -> Self {
        Self::new(format!("missing output from dependency task {id}"))
    }

    #[cold]
    #[inline(never)]
    pub fn missing_output(id: TaskId, name: &str) -> Self {
        Self::new(format!("task {id} has no output {name:?}"))
    }
}

impl std::fmt::Display for TaskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TaskError {}

/// Explicit successful pruning reason returned by a task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PruneReason(pub String);

impl PruneReason {
    pub fn new(reason: impl Into<String>) -> Self {
        PruneReason(reason.into())
    }
}

impl std::fmt::Display for PruneReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Continuation state carried when a task yields at a cooperative checkpoint.
pub type TaskContinuation = Box<dyn Any + Send + Sync>;

/// Task execution outcome: completed, pruned, failed, or cooperatively yielded.
pub enum TaskResult {
    Done(TaskOutputs),
    Prune(PruneReason),
    Failed(TaskError),
    Yield(TaskContinuation),
}

impl std::fmt::Debug for TaskResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TaskResult::Done(outputs) => f.debug_tuple("Done").field(outputs).finish(),
            TaskResult::Prune(reason) => f.debug_tuple("Prune").field(reason).finish(),
            TaskResult::Failed(err) => f.debug_tuple("Failed").field(err).finish(),
            TaskResult::Yield(_) => f.write_str("Yield(..)"),
        }
    }
}

impl TaskResult {
    #[inline]
    pub fn done(outputs: TaskOutputs) -> Self {
        TaskResult::Done(outputs)
    }

    pub fn prune(reason: impl Into<String>) -> Self {
        TaskResult::Prune(PruneReason::new(reason))
    }

    #[cold]
    pub fn failed(message: impl Into<String>) -> Self {
        TaskResult::Failed(TaskError::new(message))
    }

    /// Yield at a checkpoint and hand continuation state back to the scheduler.
    #[inline]
    pub fn yielded(state: impl Any + Send + Sync) -> Self {
        TaskResult::Yield(Box::new(state))
    }
}

impl From<Result<TaskOutputs, TaskError>> for TaskResult {
    #[inline]
    fn from(value: Result<TaskOutputs, TaskError>) -> Self {
        match value {
            Ok(outputs) => TaskResult::Done(outputs),
            Err(err) => TaskResult::Failed(err),
        }
    }
}

/// Scheduler-time skip policy evaluated after dependencies complete and before
/// dispatching a task body to a worker.
#[derive(Clone)]
pub struct SkipPolicy {
    skip_if: Arc<dyn Fn(&TaskContext) -> bool + Send + Sync>,
    default_outputs: Arc<dyn Fn(&TaskContext) -> TaskOutputs + Send + Sync>,
}

impl SkipPolicy {
    /// Constant default outputs independent of the current step context.
    pub fn new<S, D>(skip_if: S, default_outputs: D) -> Self
    where
        S: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        D: Fn() -> TaskOutputs + Send + Sync + 'static,
    {
        Self {
            skip_if: Arc::new(skip_if),
            default_outputs: Arc::new(move |_| default_outputs()),
        }
    }

    /// Default outputs that read from the current [`TaskContext`].
    pub fn with_context<S, D>(skip_if: S, default_outputs: D) -> Self
    where
        S: Fn(&TaskContext) -> bool + Send + Sync + 'static,
        D: Fn(&TaskContext) -> TaskOutputs + Send + Sync + 'static,
    {
        Self {
            skip_if: Arc::new(skip_if),
            default_outputs: Arc::new(default_outputs),
        }
    }

    #[inline]
    pub fn should_skip(&self, ctx: &TaskContext) -> bool {
        (self.skip_if)(ctx)
    }

    #[inline]
    pub fn defaults(&self, ctx: &TaskContext) -> TaskOutputs {
        (self.default_outputs)(ctx)
    }
}

/// Storage tier for a compiled output slot.
///
/// Exposed as `pub` for `shardag-plan` and `shardag-exec` plumbing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OutputSlot {
    /// Default output indexed directly by `TaskId`.
    Default(TaskId),
    /// Named or id-addressed output indexed in the named slot vector.
    Named(usize),
}

/// Compile-time resolved output location for zero-lookup runtime reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputKey(OutputSlot);

impl OutputKey {
    /// Plan/exec plumbing: wrap a resolved [`OutputSlot`].
    #[inline]
    pub const fn from_slot(slot: OutputSlot) -> Self {
        Self(slot)
    }

    /// Plan/exec plumbing: unwrap the underlying [`OutputSlot`].
    #[inline]
    pub const fn slot(self) -> OutputSlot {
        self.0
    }
}

/// Compile-time resolved output slot layout.
///
/// Exposed as `pub` for `shardag-plan` and `shardag-exec` plumbing so runtime
/// reads and writes use direct slice indexing instead of string maps.
pub struct OutputLayout {
    named: Vec<Option<HashMap<String, usize>>>,
    id_slots: Vec<Option<OutputSlot>>,
    id_producers: Vec<Option<TaskId>>,
    default_ids: Vec<Option<OutputId>>,
    named_count: usize,
    tasks: usize,
}

impl OutputLayout {
    /// Plan/exec plumbing: allocate a layout for `tasks` tasks and `output_ids` ids.
    pub fn new(tasks: usize, output_ids: usize) -> Self {
        OutputLayout {
            named: vec![None; tasks],
            id_slots: vec![None; output_ids],
            id_producers: vec![None; output_ids],
            default_ids: vec![None; tasks],
            named_count: 0,
            tasks,
        }
    }

    /// Plan plumbing: bind a task's default [`OutputId`] to its default slot.
    pub fn bind_default_id(&mut self, task: TaskId, id: OutputId) {
        let index = id.index();
        let task_idx = task.index();
        assert!(
            task_idx < self.tasks,
            "task {task} out of bounds for layout ({})",
            self.tasks
        );
        assert!(
            index < self.id_slots.len(),
            "output id {id} out of bounds for layout ({})",
            self.id_slots.len()
        );
        assert!(
            self.id_slots[index].is_none()
                || self.id_slots[index] == Some(OutputSlot::Default(task)),
            "output id {id} already bound to {:?}",
            self.id_slots[index]
        );
        assert!(
            self.id_producers[index].is_none() || self.id_producers[index] == Some(task),
            "output id {id} already owned by task {:?}",
            self.id_producers[index]
        );
        assert!(
            self.default_ids[task_idx].is_none() || self.default_ids[task_idx] == Some(id),
            "task {task} default slot already bound to output id {:?}",
            self.default_ids[task_idx]
        );
        self.id_slots[index] = Some(OutputSlot::Default(task));
        self.id_producers[index] = Some(task);
        self.default_ids[task_idx] = Some(id);
    }

    /// Plan plumbing: bind the unique producer for an [`OutputId`].
    pub fn bind_producer(&mut self, task: TaskId, id: OutputId) {
        let index = id.index();
        assert!(
            task.index() < self.tasks,
            "task {task} out of bounds for layout ({})",
            self.tasks
        );
        assert!(
            index < self.id_slots.len(),
            "output id {id} out of bounds for layout ({})",
            self.id_slots.len()
        );
        if self.id_slots[index].is_none() {
            self.id_slots[index] = Some(OutputSlot::Named(self.named_count));
            self.named_count += 1;
        }
        if let Some(existing) = self.id_producers[index] {
            assert_eq!(
                existing, task,
                "output id {id} already bound to task {existing}, cannot rebind to {task}"
            );
        }
        self.id_producers[index] = Some(task);
    }

    /// Exec plumbing: return the unique producer registered for `id`.
    #[inline]
    pub fn producer_of_id(&self, id: OutputId) -> Option<TaskId> {
        self.id_producers.get(id.index()).copied().flatten()
    }

    /// Exec plumbing: check whether `id` is within the compiled id table.
    #[inline]
    pub fn knows_id(&self, id: OutputId) -> bool {
        id.index() < self.id_slots.len()
    }

    /// Plan plumbing: ensure a named output slot exists for `(task, name)`.
    pub fn ensure_named(&mut self, task: TaskId, name: &str) -> usize {
        if name == DEFAULT_OUTPUT {
            unreachable!("default output does not belong in the named layer");
        }
        let index = task.index();
        assert!(
            index < self.named.len(),
            "task {task} out of bounds for output layout ({})",
            self.named.len()
        );
        let map = self.named[index].get_or_insert_with(HashMap::new);
        if let Some(&slot) = map.get(name) {
            return slot;
        }
        let slot = self.named_count;
        self.named_count += 1;
        map.insert(name.to_string(), slot);
        slot
    }

    /// Plan plumbing: ensure an [`OutputSlot`] exists for `id`.
    pub fn ensure_id(&mut self, id: OutputId) -> OutputSlot {
        let index = id.index();
        assert!(
            index < self.id_slots.len(),
            "output id {id} out of bounds for layout ({})",
            self.id_slots.len()
        );
        if let Some(slot) = self.id_slots[index] {
            return slot;
        }
        let slot = OutputSlot::Named(self.named_count);
        self.named_count += 1;
        self.id_slots[index] = Some(slot);
        slot
    }

    /// Plan/exec plumbing: look up the slot assigned to `id`.
    #[inline]
    pub fn slot_for_id(&self, id: OutputId) -> Option<OutputSlot> {
        self.id_slots.get(id.index()).copied().flatten()
    }

    /// Plan/exec plumbing: look up the slot assigned to `(task, name)`.
    #[inline]
    pub fn slot(&self, task: TaskId, name: &str) -> Option<OutputSlot> {
        if task.index() >= self.tasks {
            return None;
        }
        if name == DEFAULT_OUTPUT {
            return Some(OutputSlot::Default(task));
        }
        self.named[task.index()]
            .as_ref()
            .and_then(|map| map.get(name))
            .map(|&slot| OutputSlot::Named(slot))
    }

    /// Plan/exec plumbing: number of allocated named output slots.
    #[inline]
    pub fn named_count(&self) -> usize {
        self.named_count
    }

    /// Plan/exec plumbing: number of task default output slots.
    #[inline]
    pub fn tasks(&self) -> usize {
        self.tasks
    }

    /// Plan plumbing: collect all named output slot indices grouped by producer task.
    pub fn named_slots_by_producer(&self) -> Vec<Vec<usize>> {
        let mut by_producer = vec![Vec::new(); self.tasks];
        for (task_idx, map_opt) in self.named.iter().enumerate() {
            if let Some(map) = map_opt {
                by_producer[task_idx].extend(map.values().copied());
            }
        }
        for (id_idx, slot_opt) in self.id_slots.iter().enumerate() {
            if let Some(OutputSlot::Named(slot)) = slot_opt
                && let Some(producer) = self.id_producers.get(id_idx).copied().flatten()
            {
                by_producer[producer.index()].push(*slot);
            }
        }
        for slots in &mut by_producer {
            if slots.len() > 1 {
                slots.sort_unstable();
                slots.dedup();
            }
        }
        by_producer
    }
}

/// Two-tier output storage separating default per-task slots from named slots.
///
/// Exposed as `pub` for `shardag-exec` plumbing.
pub struct OutputStore {
    pub defaults: Vec<Option<TaskOutput>>,
    pub named: Vec<Option<TaskOutput>>,
}

impl OutputStore {
    #[inline]
    pub fn new(tasks: usize, named: usize) -> Self {
        OutputStore {
            defaults: vec![None; tasks],
            named: vec![None; named],
        }
    }

    #[inline]
    pub fn get(&self, slot: OutputSlot) -> Option<&TaskOutput> {
        match slot {
            OutputSlot::Default(task) => self.defaults.get(task.index()).and_then(|v| v.as_ref()),
            OutputSlot::Named(slot) => self.named.get(slot).and_then(|v| v.as_ref()),
        }
    }

    #[inline]
    pub fn set(&mut self, slot: OutputSlot, value: TaskOutput) {
        match slot {
            OutputSlot::Default(task) => self.defaults[task.index()] = Some(value),
            OutputSlot::Named(slot) => self.named[slot] = Some(value),
        }
    }

    #[inline]
    pub fn take(&mut self, slot: OutputSlot) -> Option<TaskOutput> {
        match slot {
            OutputSlot::Default(task) => self.defaults.get_mut(task.index()).and_then(Option::take),
            OutputSlot::Named(slot) => self.named.get_mut(slot).and_then(Option::take),
        }
    }
}

impl Default for OutputStore {
    #[inline]
    fn default() -> Self {
        OutputStore::new(0, 0)
    }
}

/// Compile-time output liveness flags powering [`TaskContext::is_consumed`]
/// and sole-consumer safety checks in `TaskContext::take*`.
///
/// Exposed as `pub` for `shardag-plan` and `shardag-exec` plumbing.
type SoleConsumerTables = (Vec<Option<TaskId>>, Vec<Option<TaskId>>);

pub struct OutputLiveness {
    default_consumed: Vec<bool>,
    named_consumed: Vec<bool>,
    sole_consumers: Option<SoleConsumerTables>,
}

impl OutputLiveness {
    pub fn new(default_consumed: Vec<bool>, named_consumed: Vec<bool>) -> Self {
        OutputLiveness {
            default_consumed,
            named_consumed,
            sole_consumers: None,
        }
    }

    /// Attach compile-time sole-consumer ownership (`Some(consumer)` iff
    /// `consumer_count == 1 && !retained`) so `TaskContext::take*` refuses to
    /// steal multi-consumer, retained, or undeclared-consumer outputs.
    pub fn with_sole_consumer(
        mut self,
        default_sole_consumer: Vec<Option<TaskId>>,
        named_sole_consumer: Vec<Option<TaskId>>,
    ) -> Self {
        self.sole_consumers = Some((default_sole_consumer, named_sole_consumer));
        self
    }

    #[inline]
    pub fn consumed(&self, slot: OutputSlot) -> bool {
        match slot {
            OutputSlot::Default(task) => self
                .default_consumed
                .get(task.index())
                .copied()
                .unwrap_or(false),
            OutputSlot::Named(slot) => self.named_consumed.get(slot).copied().unwrap_or(false),
        }
    }

    /// True iff `consumer` is the sole declared static consumer of `slot` and
    /// `slot` is not retained. Fails closed (`false`) when no sole-consumer
    /// table was attached via [`Self::with_sole_consumer`].
    #[inline]
    pub fn is_sole_consumer(&self, slot: OutputSlot, consumer: TaskId) -> bool {
        let Some((default_owners, named_owners)) = &self.sole_consumers else {
            return false;
        };
        let owner = match slot {
            OutputSlot::Default(task) => default_owners.get(task.index()).copied().flatten(),
            OutputSlot::Named(slot) => named_owners.get(slot).copied().flatten(),
        };
        owner == Some(consumer)
    }
}

/// Executor plumbing: validate a task's outputs against its declared string and
/// id outputs, check id bounds/ownership/uniqueness, and fail before any slot
/// is mutated.
pub fn validate_task_outputs(
    layout: &OutputLayout,
    task: TaskId,
    declared_outputs: &[String],
    declared_id_outputs: &[OutputId],
    values: &TaskOutputs,
) -> Result<(), TaskError> {
    for name in declared_outputs {
        if values.get(name).is_none() {
            return Err(TaskError::new(format!(
                "declared output resource {name:?} was not produced"
            )));
        }
    }
    let id_pairs = values.id_pairs();
    let use_set = id_pairs.len() > 8;
    if !use_set {
        for &output_id in declared_id_outputs {
            if !values.contains_id(output_id) {
                return Err(TaskError::new(format!(
                    "declared output id {output_id} was not produced"
                )));
            }
        }
    }
    let mut small = [OutputId::from_u32(0); 8];
    let mut small_len = 0usize;
    let mut large = BTreeSet::new();
    let has_default = values.default.is_some();
    // `OutputLayout` never aliases an `OutputId` onto a named slot (only
    // `bind_default_id` shares `OutputSlot::Default(task)`), so the only
    // possible cross-tier collision is `default` vs a default-bound id.
    let check_default_collision = !id_pairs.is_empty() && has_default;
    for (output_id, _) in id_pairs {
        if !layout.knows_id(*output_id) {
            return Err(TaskError::new(format!("unknown output id {output_id}")));
        }
        match layout.producer_of_id(*output_id) {
            Some(producer) if producer == task => {}
            Some(producer) => {
                return Err(TaskError::new(format!(
                    "task {task} attempted to write output {output_id} owned by task {producer}"
                )));
            }
            None => {
                return Err(TaskError::new(format!(
                    "task {task} attempted to write unbound output id {output_id}"
                )));
            }
        }
        let duplicate = if use_set {
            !large.insert(*output_id)
        } else if small[..small_len].contains(output_id) {
            true
        } else {
            small[small_len] = *output_id;
            small_len += 1;
            false
        };
        if duplicate {
            return Err(TaskError::new(format!(
                "task {task} wrote output {output_id} more than once"
            )));
        }
        if check_default_collision
            && layout.slot_for_id(*output_id) == Some(OutputSlot::Default(task))
        {
            return Err(TaskError::new(format!(
                "task {task} wrote output {output_id} colliding with default output"
            )));
        }
    }
    if use_set {
        for &output_id in declared_id_outputs {
            if !large.contains(&output_id) {
                return Err(TaskError::new(format!(
                    "declared output id {output_id} was not produced"
                )));
            }
        }
    }
    Ok(())
}

/// Executor plumbing: validate and record a task's outputs into `outputs`,
/// dropping outputs with zero consumers unless retained or belonging to a leaf.
/// Returns the number of outputs immediately released.
#[allow(clippy::too_many_arguments)]
pub fn validate_and_record_outputs(
    layout: &OutputLayout,
    outputs: &Arc<RwLock<OutputStore>>,
    task: TaskId,
    leaf: bool,
    declared_outputs: &[String],
    declared_id_outputs: &[OutputId],
    default_consumer_counts: &[u32],
    default_retained: &[bool],
    named_consumer_counts: &[u32],
    named_retained: &[bool],
    values: TaskOutputs,
) -> Result<usize, TaskError> {
    validate_and_record_outputs_ref(
        layout,
        outputs.as_ref(),
        task,
        leaf,
        declared_outputs,
        declared_id_outputs,
        default_consumer_counts,
        default_retained,
        named_consumer_counts,
        named_retained,
        values,
    )
}

/// Ref-taking sibling of [`validate_and_record_outputs`] shared with `shardag-exec`.
#[allow(clippy::too_many_arguments)]
pub fn validate_and_record_outputs_ref(
    layout: &OutputLayout,
    outputs: &RwLock<OutputStore>,
    task: TaskId,
    leaf: bool,
    declared_outputs: &[String],
    declared_id_outputs: &[OutputId],
    default_consumer_counts: &[u32],
    default_retained: &[bool],
    named_consumer_counts: &[u32],
    named_retained: &[bool],
    values: TaskOutputs,
) -> Result<usize, TaskError> {
    if task.index() >= layout.tasks() {
        return Err(TaskError::new(format!(
            "task {task} out of bounds for output layout ({})",
            layout.tasks()
        )));
    }
    if default_consumer_counts.len() < layout.tasks()
        || default_retained.len() < layout.tasks()
        || named_consumer_counts.len() < layout.named_count()
        || named_retained.len() < layout.named_count()
    {
        return Err(TaskError::new(
            "liveness slices shorter than compiled output layout",
        ));
    }
    validate_task_outputs(layout, task, declared_outputs, declared_id_outputs, &values)?;
    if values.is_empty() {
        return Ok(0);
    }
    let keep_slot = |slot: OutputSlot| -> bool {
        if leaf {
            return true;
        }
        match slot {
            OutputSlot::Default(t) => {
                default_consumer_counts[t.index()] > 0 || default_retained[t.index()]
            }
            OutputSlot::Named(s) => named_consumer_counts[s] > 0 || named_retained[s],
        }
    };
    let mut released = 0usize;
    let (default, named, by_id) = values.into_parts();
    let keep_default = default.and_then(|value| {
        if keep_slot(OutputSlot::Default(task)) {
            Some(value)
        } else {
            released += 1;
            drop(value);
            None
        }
    });
    let mut remaining = by_id.len() + named.as_ref().map_or(0, BTreeMap::len);
    let mut store_slots: Vec<(OutputSlot, TaskOutput)> = Vec::new();
    for (output_id, value) in by_id {
        match layout.slot_for_id(output_id) {
            Some(slot) if keep_slot(slot) => {
                if store_slots.is_empty() && remaining > 1 {
                    store_slots.reserve(remaining);
                }
                store_slots.push((slot, value));
            }
            _ => {
                released += 1;
                drop(value);
            }
        }
        remaining -= 1;
    }
    if let Some(named) = named {
        for (name, value) in named {
            match layout.slot(task, &name) {
                Some(slot) if keep_slot(slot) => {
                    if store_slots.is_empty() && remaining > 1 {
                        store_slots.reserve(remaining);
                    }
                    store_slots.push((slot, value));
                }
                _ => {
                    released += 1;
                    drop(value);
                }
            }
            remaining -= 1;
        }
    }
    if keep_default.is_none() && store_slots.is_empty() {
        return Ok(released);
    }
    let mut replaced: Vec<TaskOutput> = Vec::new();
    let mut store_err: Option<TaskError> = None;
    {
        let mut store = match outputs.write() {
            Ok(store) => store,
            Err(poisoned) => poisoned.into_inner(),
        };
        if store.defaults.len() < layout.tasks() || store.named.len() < layout.named_count() {
            store_err = Some(TaskError::new(
                "output store smaller than compiled output layout",
            ));
        } else {
            if let Some(value) = keep_default
                && let Some(prev) = store.defaults[task.index()].replace(value)
            {
                replaced.push(prev);
            }
            for (slot, value) in store_slots {
                let prev = match slot {
                    OutputSlot::Default(t) => store.defaults[t.index()].replace(value),
                    OutputSlot::Named(s) => store.named[s].replace(value),
                };
                if let Some(prev) = prev {
                    replaced.push(prev);
                }
            }
        }
    }
    drop(replaced);
    if let Some(err) = store_err {
        return Err(err);
    }
    Ok(released)
}

/// Reason a cooperative preemption checkpoint was signaled on [`TaskContext`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreemptReason {
    /// A `ComputeExecutor` dispatch is waiting for DAG workers to help.
    Compute,
    /// A strictly higher-priority job is queued on the runner.
    HigherPriority,
    /// The job was explicitly cancelled.
    Cancelled,
    /// An external deadline or caller wait timeout expired for this job.
    TimedOut,
    /// The owning `DagRunner` pool is shutting down.
    Shutdown,
}

impl std::fmt::Display for PreemptReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            PreemptReason::Compute => "preempted by waiting compute dispatch",
            PreemptReason::HigherPriority => "preempted by higher-priority job",
            PreemptReason::Cancelled => "job cancelled",
            PreemptReason::TimedOut => "job timed out",
            PreemptReason::Shutdown => "runner shutting down",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for PreemptReason {}

impl From<PreemptReason> for TaskError {
    fn from(reason: PreemptReason) -> Self {
        let code = match reason {
            PreemptReason::Compute => "preempt_compute",
            PreemptReason::HigherPriority => "preempt_higher_priority",
            PreemptReason::Cancelled => "preempt_cancelled",
            PreemptReason::TimedOut => "preempt_timed_out",
            PreemptReason::Shutdown => "preempt_shutdown",
        };
        TaskError::new(reason.to_string()).with_code(code)
    }
}

/// Bitmask flag for [`PreemptReason::Compute`] (lowest precedence).
/// Suppressed while [`local_dispatch_active()`] is `true`.
pub const PREEMPT_BIT_COMPUTE: u8 = 1 << 0;
/// Bitmask flag for [`PreemptReason::HigherPriority`].
/// `DagRunner` prefers live `top_score` comparison passed to
/// [`TaskContext::new`]; this bit remains supported for direct bitmask callers.
pub const PREEMPT_BIT_HIGHER_PRIORITY: u8 = 1 << 1;
/// Bitmask flag for [`PreemptReason::Cancelled`].
pub const PREEMPT_BIT_CANCELLED: u8 = 1 << 2;
/// Bitmask flag for [`PreemptReason::TimedOut`].
pub const PREEMPT_BIT_TIMED_OUT: u8 = 1 << 3;
/// Bitmask flag for [`PreemptReason::Shutdown`] (highest precedence).
pub const PREEMPT_BIT_SHUTDOWN: u8 = 1 << 4;
/// Bitmask matching any terminal stop signal (`Cancelled | TimedOut | Shutdown`).
pub const PREEMPT_STOP_MASK: u8 =
    PREEMPT_BIT_CANCELLED | PREEMPT_BIT_TIMED_OUT | PREEMPT_BIT_SHUTDOWN;

/// Check whether `bits` contains any terminal stop bit.
#[inline]
pub fn is_stopped_mask(bits: u8) -> bool {
    (bits & PREEMPT_STOP_MASK) != 0
}

/// Typed borrowed cancellation source exposed by [`CancelSignal::as_flag_ref`].
#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum CancelFlagRef<'a> {
    Bool(&'a std::sync::atomic::AtomicBool),
    Mask(&'a std::sync::atomic::AtomicU8, u8),
    Never,
}

/// Shared cancellation signal accepted by `ComputeExecutor::run_preemptible`
/// and `ComputeExecutor::run_on_staged_preemptible`.
pub trait CancelSignal: Sync {
    fn is_cancelled(&self) -> bool;
    #[doc(hidden)]
    fn as_flag_ref(&self) -> Option<CancelFlagRef<'_>> {
        None
    }
}

impl CancelSignal for std::sync::atomic::AtomicBool {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    fn as_flag_ref(&self) -> Option<CancelFlagRef<'_>> {
        Some(CancelFlagRef::Bool(self))
    }
}

/// Read-only lightweight handle over a shared preemption-reason bitmask
/// implementing [`CancelSignal`]. Returned by [`TaskContext::cancel_token`].
#[derive(Clone, Debug)]
pub struct PreemptToken {
    flags: Arc<std::sync::atomic::AtomicU8>,
    mask: u8,
}

impl PreemptToken {
    #[inline]
    pub fn new(flags: Arc<std::sync::atomic::AtomicU8>, mask: u8) -> Self {
        Self { flags, mask }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        (self.bits() & self.mask) != 0
    }

    /// Snapshot the underlying preemption bitmask with `Acquire` ordering.
    #[inline]
    pub fn bits(&self) -> u8 {
        self.flags.load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    pub fn mask(&self) -> u8 {
        self.mask
    }
}

impl CancelSignal for PreemptToken {
    #[inline]
    fn is_cancelled(&self) -> bool {
        PreemptToken::is_cancelled(self)
    }

    #[inline]
    fn as_flag_ref(&self) -> Option<CancelFlagRef<'_>> {
        if self.mask == 0 {
            Some(CancelFlagRef::Never)
        } else {
            Some(CancelFlagRef::Mask(&self.flags, self.mask))
        }
    }
}

/// 64-byte aligned `AtomicU64` preventing false sharing when shared via `Arc`.
#[repr(align(64))]
pub struct AlignedAtomicU64(std::sync::atomic::AtomicU64);

impl AlignedAtomicU64 {
    pub const fn new(value: u64) -> Self {
        Self(std::sync::atomic::AtomicU64::new(value))
    }

    #[inline]
    pub fn load(&self, order: std::sync::atomic::Ordering) -> u64 {
        self.0.load(order)
    }

    #[inline]
    pub fn store(&self, value: u64, order: std::sync::atomic::Ordering) {
        self.0.store(value, order);
    }
}

/// Bit shift separating the 17-bit packed score from the 47-bit job tag in
/// [`AlignedAtomicU64`] priority preemption words.
pub const PREEMPT_SCORE_SHIFT: u32 = 47;
/// Mask extracting the 47-bit job tag from a packed priority preemption word.
pub const PREEMPT_JOB_TAG_MASK: u64 = (1u64 << PREEMPT_SCORE_SHIFT) - 1;

/// Pack `(tier, prio)` into the 17-bit scheduling score (`(1 << 16) | (tier << 8) | prio`).
#[inline]
pub const fn pack_preempt_score(tier: u8, prio: u8) -> u32 {
    (1u32 << 16) | ((tier as u32) << 8) | (prio as u32)
}

/// Pack `(tier, prio, job_id)` into the 64-bit priority preemption word.
#[inline]
pub const fn pack_preempt_top_score(tier: u8, prio: u8, job_id: u64) -> u64 {
    ((pack_preempt_score(tier, prio) as u64) << PREEMPT_SCORE_SHIFT)
        | (job_id & PREEMPT_JOB_TAG_MASK)
}

struct ContextShared {
    outputs: Arc<RwLock<OutputStore>>,
    events: Arc<Mutex<EventStore>>,
    layout: Arc<OutputLayout>,
    liveness: Arc<OutputLiveness>,
    env: Option<Arc<dyn Any + Send + Sync>>,
    /// Single-consumer owned graph input slot (moved out via
    /// [`TaskContext::take_owned_input`] for zero-clone `DagGraph::input`).
    owned_input: Option<Mutex<Option<Box<dyn Any + Send + Sync>>>>,
    /// Single authoritative preemption bitmask (`SHUTDOWN | TIMED_OUT | CANCELLED | HIGHER_PRIORITY | COMPUTE`).
    preempt_flags: Arc<std::sync::atomic::AtomicU8>,
    /// Optional runner-level compute preemption flag (shared across jobs on one runner).
    compute_preempt: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// `(pool_top_score_and_job_tag, job_tier, job_tag)` for live cross-job
    /// [`PreemptReason::HigherPriority`] checks without intra-job false hits.
    priority_preempt: Option<(Arc<AlignedAtomicU64>, u8, u64)>,
    event_emits: Arc<Vec<Vec<(String, String)>>>,
}

/// Execution context passed to tasks; reads only still-live dependency outputs.
pub struct TaskContext {
    shared: Arc<ContextShared>,
    task: TaskId,
    task_prio: u8,
}

impl TaskContext {
    /// Executor plumbing: construct a root context shared across all tasks in a run.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        outputs: Arc<RwLock<OutputStore>>,
        events: Arc<Mutex<EventStore>>,
        layout: Arc<OutputLayout>,
        liveness: Arc<OutputLiveness>,
        env: Option<Arc<dyn Any + Send + Sync>>,
        owned_input: Option<Box<dyn Any + Send + Sync>>,
        preempt_flags: Arc<std::sync::atomic::AtomicU8>,
        compute_preempt: Option<Arc<std::sync::atomic::AtomicBool>>,
        priority_preempt: Option<(Arc<AlignedAtomicU64>, u8, u64)>,
        event_emits: Arc<Vec<Vec<(String, String)>>>,
    ) -> Self {
        TaskContext {
            shared: Arc::new(ContextShared {
                outputs,
                events,
                layout,
                liveness,
                env,
                owned_input: owned_input.map(|input| Mutex::new(Some(input))),
                preempt_flags,
                compute_preempt,
                priority_preempt: priority_preempt
                    .map(|(top, tier, job_id)| (top, tier, job_id & PREEMPT_JOB_TAG_MASK)),
                event_emits,
            }),
            task: TaskId::MAX,
            task_prio: u8::MAX,
        }
    }

    /// Highest-severity cooperative preemption reason currently active, if any.
    #[inline]
    pub fn preempt_reason(&self) -> Option<PreemptReason> {
        let bits = self
            .shared
            .preempt_flags
            .load(std::sync::atomic::Ordering::Acquire);
        if (bits & PREEMPT_BIT_SHUTDOWN) != 0 {
            return Some(PreemptReason::Shutdown);
        }
        if (bits & PREEMPT_BIT_TIMED_OUT) != 0 {
            return Some(PreemptReason::TimedOut);
        }
        if (bits & PREEMPT_BIT_CANCELLED) != 0 {
            return Some(PreemptReason::Cancelled);
        }
        if (bits & PREEMPT_BIT_HIGHER_PRIORITY) != 0 {
            return Some(PreemptReason::HigherPriority);
        }
        if let Some((top_score, job_tier, job_tag)) = &self.shared.priority_preempt {
            let packed = top_score.load(std::sync::atomic::Ordering::Acquire);
            let top_val = packed >> PREEMPT_SCORE_SHIFT;
            let top_tag = packed & PREEMPT_JOB_TAG_MASK;
            let my_score = pack_preempt_score(*job_tier, self.task_prio) as u64;
            if top_tag != *job_tag && top_val > my_score {
                return Some(PreemptReason::HigherPriority);
            }
        }
        if ((bits & PREEMPT_BIT_COMPUTE) != 0
            || self
                .shared
                .compute_preempt
                .as_ref()
                .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire)))
            && !local_dispatch_active()
        {
            return Some(PreemptReason::Compute);
        }
        None
    }

    /// Checkpoint helper returning `Err(reason)` when preemption is requested.
    #[inline]
    pub fn check_preempt(&self) -> Result<(), PreemptReason> {
        match self.preempt_reason() {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    /// Shared cancellation token backed by the job's single preemption bitmask
    /// (`PREEMPT_STOP_MASK`), suitable for passing directly into
    /// `ComputeExecutor::run_preemptible` or external libraries.
    #[inline]
    pub fn cancel_token(&self) -> PreemptToken {
        PreemptToken::new(Arc::clone(&self.shared.preempt_flags), PREEMPT_STOP_MASK)
    }

    /// True while a compute dispatch or higher-priority/cancel/timeout/shutdown
    /// preemption signal is active.
    #[inline]
    pub fn preempt_requested(&self) -> bool {
        self.preempt_reason().is_some()
    }

    /// True once this job has been cancelled, timed out (wait timeout or
    /// `AbortRun` external deadline expiration), or the owning runner is being
    /// dropped/shut down.
    #[inline]
    pub fn cancelled(&self) -> bool {
        is_stopped_mask(
            self.shared
                .preempt_flags
                .load(std::sync::atomic::Ordering::Acquire),
        )
    }

    /// Take the single-consumer owned input value injected for this run without
    /// cloning. If the stored value has a different type, it is left intact and
    /// `None` is returned.
    #[inline]
    pub fn take_owned_input<T: Any + Send + Sync>(&self) -> Option<T> {
        let slot = self.shared.owned_input.as_ref()?;
        let taken = {
            let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
            if !guard.as_ref().is_some_and(|v| v.is::<T>()) {
                return None;
            }
            guard.take()
        };
        taken?.downcast::<T>().ok().map(|b| *b)
    }

    /// Executor plumbing: derive a task-scoped context with a single `Arc::clone`.
    #[inline]
    pub fn for_task(&self, task: TaskId) -> TaskContext {
        self.for_task_with_priority(task, u8::MAX)
    }

    /// Executor plumbing: derive a task-scoped context carrying the task's
    /// scheduling priority for live [`PreemptReason::HigherPriority`] checks.
    #[inline]
    pub fn for_task_with_priority(&self, task: TaskId, priority: u8) -> TaskContext {
        TaskContext {
            shared: Arc::clone(&self.shared),
            task,
            task_prio: priority,
        }
    }

    #[inline]
    pub fn task_id(&self) -> TaskId {
        self.task
    }

    /// Read caller-injected environment state for this run.
    #[inline]
    pub fn env<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        self.shared
            .env
            .as_ref()
            .filter(|env| env.is::<T>())
            .and_then(|env| Arc::clone(env).downcast::<T>().ok())
    }

    /// Read caller-injected environment state using a typed [`EnvKey`].
    #[inline]
    pub fn env_key<E: Any + Send + Sync>(&self, _key: EnvKey<E>) -> Result<&E, TaskError> {
        self.shared
            .env
            .as_ref()
            .ok_or_else(|| TaskError::new("environment not set"))?
            .downcast_ref::<E>()
            .ok_or_else(|| {
                TaskError::new(format!(
                    "environment type mismatch: expected {}",
                    std::any::type_name::<E>()
                ))
            })
    }

    /// Read a dependency's default output using its strongly-typed [`Output`] handle.
    #[inline]
    pub fn get_output<T: Any + Send + Sync>(&self, output: Output<T>) -> Result<Arc<T>, TaskError> {
        self.get::<T>(output.task())
    }

    /// Take a dependency's default output out of the store using its
    /// strongly-typed [`Output`] handle (sole-consumer handoff).
    #[inline]
    pub fn take_output<T: Any + Send + Sync>(&self, output: Output<T>) -> Result<T, TaskError> {
        self.take::<T>(output.task())
    }

    /// Read a dependency's default output.
    #[inline]
    pub fn get<T: Any + Send + Sync>(&self, id: TaskId) -> Result<Arc<T>, TaskError> {
        self.get_named(id, DEFAULT_OUTPUT)
    }

    /// Take a dependency's default output out of the store (sole-consumer handoff).
    #[inline]
    pub fn take<T: Any + Send + Sync>(&self, id: TaskId) -> Result<T, TaskError> {
        self.take_named(id, DEFAULT_OUTPUT)
    }

    /// Attempt a zero-allocation sole-consumer move of a dependency's default output.
    ///
    /// Returns `Ok(None)` when not the sole declared consumer (checked before
    /// presence/type/lock), or when the output is shared, retained, or currently
    /// held by another reader; returns `Err` for missing output, type mismatch,
    /// or poisoned locks.
    #[inline]
    pub fn try_take<T: Any + Send + Sync>(&self, id: TaskId) -> Result<Option<T>, TaskError> {
        let slot = self
            .shared
            .layout
            .slot(id, DEFAULT_OUTPUT)
            .ok_or_else(|| TaskError::missing_output(id, DEFAULT_OUTPUT))?;
        self.try_take_slot(slot, || format!("task {id} output {DEFAULT_OUTPUT:?}"))
    }

    /// Take a dependency's named output out of the store (sole-consumer handoff).
    pub fn take_named<T: Any + Send + Sync>(&self, id: TaskId, name: &str) -> Result<T, TaskError> {
        let slot = self
            .shared
            .layout
            .slot(id, name)
            .ok_or_else(|| TaskError::missing_output(id, name))?;
        self.take_slot(slot, || format!("task {id} output {name:?}"))
    }

    /// Read a dependency's named output.
    pub fn get_named<T: Any + Send + Sync>(
        &self,
        id: TaskId,
        name: &str,
    ) -> Result<Arc<T>, TaskError> {
        let slot = self
            .shared
            .layout
            .slot(id, name)
            .ok_or_else(|| TaskError::missing_output(id, name))?;
        self.get_slot(slot, || format!("task {id} output {name:?}"))
    }

    /// Read a compile-time resolved [`OutputKey`] without repeating string lookup.
    #[inline]
    pub fn get_key<T: Any + Send + Sync>(&self, key: OutputKey) -> Result<Arc<T>, TaskError> {
        self.get_slot(key.0, || "resolved task output".to_string())
    }

    /// Hot path: read an output directly by its registration-time [`OutputId`].
    #[inline]
    pub fn get_id<T: Any + Send + Sync>(&self, id: OutputId) -> Result<Arc<T>, TaskError> {
        let slot = self
            .shared
            .layout
            .slot_for_id(id)
            .ok_or_else(|| TaskError::new(format!("unknown output id {id}")))?;
        self.get_slot(slot, || format!("output id {id}"))
    }

    /// Read a strongly-typed output by its [`TypedOutput`] handle.
    ///
    /// Returns `Arc<T>` rather than `&T` because the backing `OutputStore` sits
    /// behind an `RwLock` whose guard cannot outlive this call.
    #[inline]
    pub fn get_typed<T: Any + Send + Sync>(
        &self,
        output: TypedOutput<T>,
    ) -> Result<Arc<T>, TaskError> {
        self.get_id::<T>(output.id())
    }

    fn get_slot<T: Any + Send + Sync>(
        &self,
        slot: OutputSlot,
        label: impl Fn() -> String,
    ) -> Result<Arc<T>, TaskError> {
        let raw = {
            let guard = self.outputs()?;
            guard.get(slot).cloned()
        };
        raw.ok_or_else(|| TaskError::new(format!("{} has not been produced", label())))?
            .downcast::<T>()
            .map_err(|_| TaskError::new(format!("{} type mismatch", label())))
    }

    fn try_take_slot_checked<T: Any + Send + Sync>(
        &self,
        slot: OutputSlot,
        label: impl Fn() -> String,
    ) -> Result<Option<T>, TaskError> {
        let mut guard = self
            .shared
            .outputs
            .write()
            .map_err(|_| TaskError::new("output store lock poisoned"))?;
        let Some(existing) = guard.get(slot) else {
            drop(guard);
            return Err(TaskError::new(format!("{} has not been produced", label())));
        };
        if !existing.as_ref().is::<T>() {
            drop(guard);
            return Err(TaskError::new(format!("{} type mismatch", label())));
        }
        if Arc::strong_count(existing) != 1 {
            return Ok(None);
        }
        // Unwrap while holding the write lock so a concurrent `Weak::upgrade`
        // can never observe a transient `None` or lose the output on poison.
        let taken = guard.take(slot).expect("verified present under write lock");
        let typed = taken
            .downcast::<T>()
            .expect("type verified under write lock");
        match Arc::try_unwrap(typed) {
            Ok(unwrapped) => Ok(Some(unwrapped)),
            Err(arc) => {
                guard.set(slot, arc);
                Ok(None)
            }
        }
    }

    fn try_take_slot<T: Any + Send + Sync>(
        &self,
        slot: OutputSlot,
        label: impl Fn() -> String,
    ) -> Result<Option<T>, TaskError> {
        if !self.shared.liveness.is_sole_consumer(slot, self.task) {
            return Ok(None);
        }
        self.try_take_slot_checked(slot, label)
    }

    fn take_slot<T: Any + Send + Sync>(
        &self,
        slot: OutputSlot,
        label: impl Fn() -> String,
    ) -> Result<T, TaskError> {
        if !self.shared.liveness.is_sole_consumer(slot, self.task) {
            return Err(TaskError::new(format!(
                "{} has multiple consumers, is retained, or task {} is not its sole consumer",
                label(),
                self.task
            ))
            .with_code("output_shared"));
        }
        match self.try_take_slot_checked::<T>(slot, &label)? {
            Some(value) => Ok(value),
            None => Err(TaskError::new(format!(
                "{} still has other readers, cannot take ownership",
                label()
            ))
            .with_code("output_shared")),
        }
    }

    #[inline]
    fn outputs(&self) -> Result<std::sync::RwLockReadGuard<'_, OutputStore>, TaskError> {
        self.shared
            .outputs
            .read()
            .map_err(|_| TaskError::new("output store lock poisoned"))
    }

    #[inline]
    pub fn contains(&self, id: TaskId) -> bool {
        self.contains_named(id, DEFAULT_OUTPUT)
    }

    pub fn contains_named(&self, id: TaskId, name: &str) -> bool {
        self.shared
            .layout
            .slot(id, name)
            .is_some_and(|slot| self.outputs().is_ok_and(|guard| guard.get(slot).is_some()))
    }

    /// True if the named output declared by the current task has a consumer or retain.
    pub fn is_consumed(&self, name: &str) -> bool {
        self.shared
            .layout
            .slot(self.task, name)
            .is_some_and(|slot| self.shared.liveness.consumed(slot))
    }

    /// True if the registration-time [`OutputId`] has a consumer or retain.
    #[inline]
    pub fn is_consumed_id(&self, id: OutputId) -> bool {
        self.shared
            .layout
            .slot_for_id(id)
            .is_some_and(|slot| self.shared.liveness.consumed(slot))
    }

    /// True if the strongly-typed [`TypedOutput`] has a consumer or retain.
    #[inline]
    pub fn is_consumed_typed<T>(&self, output: TypedOutput<T>) -> bool {
        self.is_consumed_id(output.id())
    }

    /// Emit a static event for this step; `(event, key)` must be declared at registration.
    pub fn emit<T: Any + Send + Sync>(
        &self,
        event: &str,
        key: &str,
        value: T,
    ) -> Result<(), TaskError> {
        let declared = self
            .shared
            .event_emits
            .get(self.task.index())
            .is_some_and(|list| list.iter().any(|(e, k)| e == event && k == key));
        if !declared {
            return Err(TaskError::new(format!(
                "task {} did not declare event {event:?}/{key:?}",
                self.task
            )));
        }
        let payload: TaskOutput = Arc::new(value);
        let replaced = {
            let mut store = self
                .shared
                .events
                .lock()
                .map_err(|_| TaskError::new("event store lock poisoned"))?;
            store.insert(event, key, self.task, payload)
        };
        drop(replaced);
        Ok(())
    }

    /// Emit a strongly-typed static event for this step.
    #[inline]
    pub fn emit_topic<T: Any + Send + Sync>(
        &self,
        topic: EventTopic<T>,
        value: T,
    ) -> Result<(), TaskError> {
        self.emit(topic.event(), topic.key(), value)
    }

    /// Read all static event payloads for `(event, key)` ordered by producer `TaskId`.
    pub fn events<T: Any + Send + Sync>(
        &self,
        event: &str,
        key: &str,
    ) -> Result<Vec<(TaskId, Arc<T>)>, TaskError> {
        let store = self
            .shared
            .events
            .lock()
            .map_err(|_| TaskError::new("event store lock poisoned"))?;
        let Some(values) = store.get(event, key) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(values.len());
        for (&producer, value) in values {
            match Arc::clone(value).downcast::<T>() {
                Ok(typed) => out.push((producer, typed)),
                Err(err_arc) => {
                    drop(err_arc);
                    drop(store);
                    drop(out);
                    return Err(TaskError::new(format!(
                        "event {event:?}/{key:?} type mismatch"
                    )));
                }
            }
        }
        Ok(out)
    }

    /// Read all strongly-typed static event payloads for `topic` ordered by producer `TaskId`.
    ///
    /// Returns `Vec<(TaskId, Arc<T>)>` rather than `Vec<&T>` because the backing
    /// `EventStore` sits behind a `Mutex` whose guard cannot outlive this call.
    #[inline]
    pub fn events_topic<T: Any + Send + Sync>(
        &self,
        topic: EventTopic<T>,
    ) -> Result<Vec<(TaskId, Arc<T>)>, TaskError> {
        self.events::<T>(topic.event(), topic.key())
    }
}

pub trait DagTask: Send + Sync {
    fn name(&self) -> &str;

    /// Execution kind: CPU worker task or heterogeneous external device node.
    fn exec_kind(&self) -> ExecKind {
        ExecKind::Cpu
    }

    /// Returns `true` for nodes dispatched to an external backend.
    fn is_external(&self) -> bool {
        matches!(self.exec_kind(), ExecKind::External(_))
    }

    /// Non-blocking submit-request builder for external nodes.
    fn external_prepare(&self) -> Option<&ExternalPrepareFn> {
        None
    }

    /// Fallible CPU task entry returning outputs or error.
    fn run(&self, ctx: &TaskContext) -> Result<TaskOutputs, TaskError>;

    /// Full outcome entry supporting explicit pruning.
    fn run_outcome(&self, ctx: &TaskContext) -> TaskResult {
        TaskResult::from(self.run(ctx))
    }

    /// Preemption/resume entry receiving an optional prior [`TaskContinuation`].
    fn run_outcome_with_continuation(
        &self,
        ctx: &TaskContext,
        continuation: Option<TaskContinuation>,
    ) -> TaskResult {
        if continuation.is_some() {
            return TaskResult::Failed(TaskError::new(
                "task does not support preemption continuation",
            ));
        }
        self.run_outcome(ctx)
    }
}

impl dyn DagTask {
    /// Construct a first-class external DAG node carrying a [`DeviceClass`] and
    /// a non-blocking prepare closure.
    pub fn new_external(
        name: impl Into<String>,
        class: DeviceClass,
        prepare: ExternalPrepareFn,
    ) -> Arc<dyn DagTask> {
        Arc::new(ExternalTask {
            name: name.into(),
            class,
            prepare,
        })
    }

    /// Construct a first-class external DAG node from any compatible closure.
    pub fn new_external_with_meta<F>(
        name: impl Into<String>,
        class: DeviceClass,
        prepare: F,
    ) -> Arc<dyn DagTask>
    where
        F: Fn(&TaskContext) -> Result<ExternalSubmitRequest, TaskError> + Send + Sync + 'static,
    {
        Arc::new(ExternalTask {
            name: name.into(),
            class,
            prepare: Arc::new(prepare),
        })
    }
}

/// First-class heterogeneous DAG node executed outside the CPU worker pool.
pub struct ExternalTask {
    name: String,
    class: DeviceClass,
    prepare: ExternalPrepareFn,
}

impl ExternalTask {
    pub fn new(name: impl Into<String>, class: DeviceClass, prepare: ExternalPrepareFn) -> Self {
        Self {
            name: name.into(),
            class,
            prepare,
        }
    }

    #[inline]
    pub fn class(&self) -> DeviceClass {
        self.class
    }

    #[inline]
    pub fn prepare(&self) -> &ExternalPrepareFn {
        &self.prepare
    }
}

impl DagTask for ExternalTask {
    #[inline]
    fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    fn exec_kind(&self) -> ExecKind {
        ExecKind::External(self.class)
    }

    #[inline]
    fn external_prepare(&self) -> Option<&ExternalPrepareFn> {
        Some(&self.prepare)
    }

    fn run(&self, _ctx: &TaskContext) -> Result<TaskOutputs, TaskError> {
        Err(TaskError::new(format!(
            "external task {:?} ({:?}) must be dispatched through an external backend",
            self.name, self.class
        )))
    }
}

pub(crate) struct ClosureTask<F> {
    pub(crate) name: String,
    pub(crate) f: F,
}

impl<F> DagTask for ClosureTask<F>
where
    F: Fn(&TaskContext) -> Result<TaskOutputs, TaskError> + Send + Sync,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn run(&self, ctx: &TaskContext) -> Result<TaskOutputs, TaskError> {
        (self.f)(ctx)
    }
}

pub(crate) struct OutcomeTask<F> {
    pub(crate) name: String,
    pub(crate) f: F,
}

impl<F> DagTask for OutcomeTask<F>
where
    F: Fn(&TaskContext) -> TaskResult + Send + Sync,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn run(&self, ctx: &TaskContext) -> Result<TaskOutputs, TaskError> {
        match (self.f)(ctx) {
            TaskResult::Done(outputs) => Ok(outputs),
            TaskResult::Prune(reason) => Err(TaskError::new(format!("pruned: {reason}"))),
            TaskResult::Failed(err) => Err(err),
            TaskResult::Yield(_) => Err(TaskError::new(
                "task returned Yield through the non-continuation run() API",
            )),
        }
    }

    fn run_outcome(&self, ctx: &TaskContext) -> TaskResult {
        (self.f)(ctx)
    }
}

pub(crate) struct ContinuationTask<F> {
    pub(crate) name: String,
    pub(crate) f: F,
}

impl<F> DagTask for ContinuationTask<F>
where
    F: Fn(&TaskContext, Option<TaskContinuation>) -> TaskResult + Send + Sync,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn run(&self, ctx: &TaskContext) -> Result<TaskOutputs, TaskError> {
        match (self.f)(ctx, None) {
            TaskResult::Done(outputs) => Ok(outputs),
            TaskResult::Prune(reason) => Err(TaskError::new(format!("pruned: {reason}"))),
            TaskResult::Failed(err) => Err(err),
            TaskResult::Yield(_) => Err(TaskError::new(
                "preemptible task yielded through the non-continuation run() API",
            )),
        }
    }

    fn run_outcome(&self, ctx: &TaskContext) -> TaskResult {
        (self.f)(ctx, None)
    }

    fn run_outcome_with_continuation(
        &self,
        ctx: &TaskContext,
        continuation: Option<TaskContinuation>,
    ) -> TaskResult {
        (self.f)(ctx, continuation)
    }
}
