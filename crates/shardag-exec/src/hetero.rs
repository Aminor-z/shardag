//! Heterogeneous external device/IO execution backends.
//!
//! Provides two complementary layers:
//!
//! 1. **In-run backend API** ([`ExternalBackend`], [`ExternalRouter`],
//!    [`ThreadedExternalBackend`], [`ManualExternalBackend`]): used directly by
//!    [`crate::runner::DagRunner`] for `AwaitingExternal` DAG nodes. A CPU
//!    worker runs the node's non-blocking prepare closure, submits the
//!    [`ExternalSubmission`] with a [`CompletionSink`], and immediately returns
//!    to execute other ready CPU nodes or help compute shards.
//! 2. **Cross-epoch pipelined queue** ([`PipelinedBackend`], [`ExternalQueue`],
//!    [`ThreadedPipelinedBackend`]): non-blocking submit/poll pipelining across
//!    consecutive steps/epochs with pre-submit id registration, stale-completion
//!    filtering, deterministic id-sorted completion batches, and bounded
//!    consumer-pull backpressure.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use shardag_graph::{
    DeviceClass, DynExternalJob, ExternalOp, ExternalPayload, OwnedReq, TaskError, TaskId,
    TaskOutputs,
};

/// Process-wide external request identifier counter shared across `DagRunner`
/// instances and direct [`ThreadedExternalBackend::submit_fn`] / `call_fn`
/// calls so submissions sharing one backend never collide on `request_id`.
static NEXT_EXTERNAL_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn next_external_request_id() -> u64 {
    let id = NEXT_EXTERNAL_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        NEXT_EXTERNAL_REQUEST_ID.fetch_add(1, Ordering::Relaxed)
    } else {
        id
    }
}

// ---------------------------------------------------------------------------
// Layer A: In-run external backend API (integrated with DagRunner)
// ---------------------------------------------------------------------------

/// Request submitted to an [`ExternalBackend`] for an in-run external DAG node.
#[derive(Clone)]
pub struct ExternalSubmission {
    pub request_id: u64,
    pub generation: u32,
    pub task: TaskId,
    pub class: DeviceClass,
    pub payload: ExternalPayload,
    pub deadline: Option<Instant>,
}

impl std::fmt::Debug for ExternalSubmission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExternalSubmission")
            .field("request_id", &self.request_id)
            .field("generation", &self.generation)
            .field("task", &self.task)
            .field("class", &self.class)
            .field("deadline", &self.deadline)
            .finish_non_exhaustive()
    }
}

/// Completion delivered back to a [`CompletionSink`] by an external backend.
pub struct ExternalResult {
    pub request_id: u64,
    pub generation: u32,
    pub outcome: Result<TaskOutputs, TaskError>,
    pub started_at: Option<Instant>,
    pub completed_at: Instant,
}

impl ExternalResult {
    #[inline]
    pub fn ok(req: &ExternalSubmission, outputs: TaskOutputs) -> Self {
        Self {
            request_id: req.request_id,
            generation: req.generation,
            outcome: Ok(outputs),
            started_at: None,
            completed_at: Instant::now(),
        }
    }

    #[inline]
    pub fn err(req: &ExternalSubmission, error: TaskError) -> Self {
        Self {
            request_id: req.request_id,
            generation: req.generation,
            outcome: Err(error),
            started_at: None,
            completed_at: Instant::now(),
        }
    }

    pub fn with_started_at(mut self, started_at: Instant) -> Self {
        self.started_at = Some(started_at);
        self
    }

    pub fn with_completed_at(mut self, completed_at: Instant) -> Self {
        self.completed_at = completed_at;
        self
    }
}

impl std::fmt::Debug for ExternalResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExternalResult")
            .field("request_id", &self.request_id)
            .field("generation", &self.generation)
            .field("outcome_ok", &self.outcome.is_ok())
            .field("started_at", &self.started_at)
            .field("completed_at", &self.completed_at)
            .finish()
    }
}

/// Callback handle handed to [`ExternalBackend::submit`].
///
/// Invoking [`Self::complete`] wakes the owning [`crate::runner::DagRunner`]
/// immediately without polling. Backends MUST call `complete` outside their
/// own internal queue locks.
#[derive(Clone)]
pub struct CompletionSink {
    callback: Arc<dyn Fn(ExternalResult) + Send + Sync>,
}

impl CompletionSink {
    pub fn new<F>(callback: F) -> Self
    where
        F: Fn(ExternalResult) + Send + Sync + 'static,
    {
        Self {
            callback: Arc::new(callback),
        }
    }

    #[inline]
    pub fn complete(&self, result: ExternalResult) {
        (self.callback)(result);
    }
}

impl std::fmt::Debug for CompletionSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CompletionSink(..)")
    }
}

/// Backend executing heterogeneous external DAG nodes outside the CPU worker pool.
///
/// `submit` must be non-blocking: it is called by a CPU worker without holding
/// any scheduler locks. `cancel` is best-effort and also called without holding
/// scheduler locks.
pub trait ExternalBackend: Send + Sync {
    fn submit(&self, req: ExternalSubmission, sink: CompletionSink) -> Result<(), TaskError>;
    fn cancel(&self, _request_id: u64) {}
    fn shutdown(&self) {}
}

/// Routes external node submissions to backends keyed by [`DeviceClass`].
#[derive(Clone, Default)]
pub struct ExternalRouter {
    fixed: [Option<Arc<dyn ExternalBackend>>; 3],
    custom: BTreeMap<u16, Arc<dyn ExternalBackend>>,
    default_backend: Option<Arc<dyn ExternalBackend>>,
}

impl ExternalRouter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, class: DeviceClass, backend: Arc<dyn ExternalBackend>) {
        match class {
            DeviceClass::Gpu => self.fixed[0] = Some(backend),
            DeviceClass::DiskIo => self.fixed[1] = Some(backend),
            DeviceClass::NetIo => self.fixed[2] = Some(backend),
            DeviceClass::Custom(id) => {
                self.custom.insert(id, backend);
            }
        }
    }

    pub fn with_backend(mut self, class: DeviceClass, backend: Arc<dyn ExternalBackend>) -> Self {
        self.register(class, backend);
        self
    }

    /// Register a backend for the [`DeviceClass`] declared by [`ExternalOp`].
    pub fn register_op<Op: ExternalOp>(&mut self, backend: Arc<dyn ExternalBackend>) {
        self.register(Op::CLASS, backend);
    }

    /// Builder form of [`Self::register_op`].
    pub fn with_op<Op: ExternalOp>(mut self, backend: Arc<dyn ExternalBackend>) -> Self {
        self.register(Op::CLASS, backend);
        self
    }

    pub fn set_default(&mut self, backend: Arc<dyn ExternalBackend>) {
        self.default_backend = Some(backend);
    }

    pub fn with_default(mut self, backend: Arc<dyn ExternalBackend>) -> Self {
        self.set_default(backend);
        self
    }

    #[inline]
    fn route_ref(&self, class: DeviceClass) -> Option<&Arc<dyn ExternalBackend>> {
        let found = match class {
            DeviceClass::Gpu => self.fixed[0].as_ref(),
            DeviceClass::DiskIo => self.fixed[1].as_ref(),
            DeviceClass::NetIo => self.fixed[2].as_ref(),
            DeviceClass::Custom(id) => self.custom.get(&id),
        };
        found.or(self.default_backend.as_ref())
    }

    #[inline]
    pub fn route(&self, class: DeviceClass) -> Option<Arc<dyn ExternalBackend>> {
        self.route_ref(class).cloned()
    }

    pub fn submit(&self, req: ExternalSubmission, sink: CompletionSink) -> Result<(), TaskError> {
        let Some(backend) = self.route_ref(req.class) else {
            return Err(no_external_backend_error(req.class));
        };
        backend.submit(req, sink)
    }

    /// Best-effort cancel routed directly to the backend serving `class`.
    #[cold]
    pub fn cancel_class(&self, class: DeviceClass, request_id: u64) {
        if let Some(backend) = self.route_ref(class) {
            let _ = catch_unwind(AssertUnwindSafe(|| backend.cancel(request_id)));
        }
    }

    fn unique_backends(&self) -> Vec<&Arc<dyn ExternalBackend>> {
        let mut seen: Vec<&Arc<dyn ExternalBackend>> =
            Vec::with_capacity(self.fixed.len() + self.custom.len() + 1);
        for backend in self
            .fixed
            .iter()
            .flatten()
            .chain(self.custom.values())
            .chain(self.default_backend.iter())
        {
            if !seen.iter().any(|existing| Arc::ptr_eq(existing, backend)) {
                seen.push(backend);
            }
        }
        seen
    }

    /// Best-effort cancel broadcast to all unique registered backends and default.
    #[cold]
    pub fn cancel(&self, request_id: u64) {
        for backend in self.unique_backends() {
            let _ = catch_unwind(AssertUnwindSafe(|| backend.cancel(request_id)));
        }
    }

    #[cold]
    pub fn shutdown(&self) {
        for backend in self.unique_backends() {
            let _ = catch_unwind(AssertUnwindSafe(|| backend.shutdown()));
        }
    }
}

impl std::fmt::Debug for ExternalRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut classes = Vec::with_capacity(3 + self.custom.len());
        if self.fixed[0].is_some() {
            classes.push(DeviceClass::Gpu);
        }
        if self.fixed[1].is_some() {
            classes.push(DeviceClass::DiskIo);
        }
        if self.fixed[2].is_some() {
            classes.push(DeviceClass::NetIo);
        }
        for &id in self.custom.keys() {
            classes.push(DeviceClass::Custom(id));
        }
        f.debug_struct("ExternalRouter")
            .field("classes", &classes)
            .field("has_default", &self.default_backend.is_some())
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReqStatus {
    Queued,
    Active,
    Cancelled,
}

type DirectCancelFn = Box<dyn FnOnce() + Send>;
type DroppedReqEntry = (
    Option<(ExternalSubmission, CompletionSink)>,
    Option<DirectCancelFn>,
);
type EvictedReq = (ExternalSubmission, CompletionSink, Option<DirectCancelFn>);

struct ReqEntry {
    status: ReqStatus,
    /// Present while queued so cancellation and timeout eviction are O(1).
    payload: Option<(ExternalSubmission, CompletionSink)>,
    /// Optional cancellation callback for direct (`submit_fn`/`call_fn`) calls.
    direct_cancel: Option<DirectCancelFn>,
}

struct ThreadedExternalState {
    next_seq: u64,
    queue: VecDeque<u64>,
    /// Keyed by monotonic internal `seq` so colliding caller `request_id`s
    /// never overwrite active entries or leak `queued_count`.
    entries: HashMap<u64, ReqEntry>,
    /// Maps live `request_id` to its internal `seq` for rejection & cancellation.
    live_ids: HashMap<u64, u64>,
    queued_count: usize,
    deadlined_count: usize,
    active_count: usize,
    queue_capacity: usize,
    shutdown: bool,
}

/// Bounded worker-pool [`ExternalBackend`] with backpressure, cancellation, and
/// clean shutdown.
pub struct ThreadedExternalBackend {
    state: Arc<(Mutex<ThreadedExternalState>, Condvar)>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl ThreadedExternalBackend {
    pub fn new<F>(workers: usize, queue_capacity: usize, handler: F) -> Result<Self, String>
    where
        F: Fn(&ExternalSubmission) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
    {
        if workers == 0 {
            return Err("ThreadedExternalBackend requires workers >= 1".to_string());
        }
        if queue_capacity == 0 {
            return Err("ThreadedExternalBackend requires queue_capacity >= 1".to_string());
        }
        let state = Arc::new((
            Mutex::new(ThreadedExternalState {
                next_seq: 1,
                queue: VecDeque::with_capacity(queue_capacity.min(1024)),
                entries: HashMap::new(),
                live_ids: HashMap::new(),
                queued_count: 0,
                deadlined_count: 0,
                active_count: 0,
                queue_capacity,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let handler = Arc::new(handler);
        let mut handles = Vec::with_capacity(workers);
        for index in 0..workers {
            let shared = Arc::clone(&state);
            let handler = Arc::clone(&handler);
            match thread::Builder::new()
                .name(format!("shardag-ext-{index}"))
                .spawn(move || threaded_external_worker(shared, handler))
            {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    {
                        let mut guard = lock(&state.0);
                        guard.shutdown = true;
                    }
                    state.1.notify_all();
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(format!("failed to spawn external worker thread: {err}"));
                }
            }
        }
        Ok(Self {
            state,
            handles: Mutex::new(handles),
        })
    }

    /// Create a typed worker-pool backend for a specific [`ExternalOp`].
    ///
    /// Automatically downcasts each submission payload to `Op::Req` (returning
    /// a clear [`TaskError`] on type mismatch) and wraps `Op::Resp` into
    /// [`TaskOutputs`] via [`shardag_graph::output`].
    pub fn for_op<Op, F>(workers: usize, queue_capacity: usize, handler: F) -> Result<Self, String>
    where
        Op: ExternalOp,
        Op::Req: Sync,
        F: Fn(&Op::Req) -> Result<Op::Resp, TaskError> + Send + Sync + 'static,
    {
        Self::new(workers, queue_capacity, move |submission| {
            let Some(req) = submission.payload.downcast_ref::<Op::Req>() else {
                let op_name = if Op::NAME.is_empty() {
                    std::any::type_name::<Op>()
                } else {
                    Op::NAME
                };
                return Err(TaskError::new(format!(
                    "external op {op_name} expected request payload {}, got mismatched type",
                    std::any::type_name::<Op::Req>()
                ))
                .with_code("external_payload_mismatch"));
            };
            handler(req).map(shardag_graph::output)
        })
    }

    /// Create a typed worker-pool backend for a specific [`ExternalOp`] that
    /// consumes each request payload by value from [`OwnedReq<Op::Req>`].
    ///
    /// Returns a [`TaskError`] with code `"external_payload_mismatch"` if the
    /// payload is not an `OwnedReq<Op::Req>`, or `"external_payload_consumed"`
    /// if the payload has already been taken.
    pub fn for_op_owned<Op, F>(
        workers: usize,
        queue_capacity: usize,
        handler: F,
    ) -> Result<Self, String>
    where
        Op: ExternalOp,
        F: Fn(Op::Req) -> Result<Op::Resp, TaskError> + Send + Sync + 'static,
    {
        Self::new(workers, queue_capacity, move |submission| {
            let op_name = if Op::NAME.is_empty() {
                std::any::type_name::<Op>()
            } else {
                Op::NAME
            };
            let Some(owned) = submission.payload.downcast_ref::<OwnedReq<Op::Req>>() else {
                return Err(TaskError::new(format!(
                    "external op {op_name} expected owned request payload {}, got mismatched type",
                    std::any::type_name::<Op::Req>()
                ))
                .with_code("external_payload_mismatch"));
            };
            let Some(req) = owned.take() else {
                return Err(TaskError::new(format!(
                    "external op {op_name} owned request payload {} has already been consumed",
                    std::any::type_name::<Op::Req>()
                ))
                .with_code("external_payload_consumed"));
            };
            handler(req).map(shardag_graph::output)
        })
    }

    /// Create a worker-pool backend that executes one-shot [`DynExternalJob`]
    /// closure payloads directly.
    ///
    /// Returns a [`TaskError`] with code `"external_payload_mismatch"` if the
    /// payload is not a `DynExternalJob`, or `"external_payload_consumed"` if
    /// the job has already been taken.
    pub fn for_closures(workers: usize, queue_capacity: usize) -> Result<Self, String> {
        Self::new(workers, queue_capacity, |submission| {
            let Some(job) = submission.payload.downcast_ref::<DynExternalJob>() else {
                return Err(TaskError::new(
                    "external closure backend expected DynExternalJob payload, got mismatched type",
                )
                .with_code("external_payload_mismatch"));
            };
            job.run()
        })
    }

    pub fn pending(&self) -> usize {
        let guard = lock(&self.state.0);
        guard.queued_count + guard.active_count
    }

    /// Submit a one-shot closure directly to this backend outside of any DAG,
    /// returning a handle to wait on or cancel the request.
    ///
    /// Intended for backends built with [`Self::for_closures`]. Reuses the
    /// process-wide request-id counter shared with `DagRunner`, so direct calls
    /// and DAG runs can safely share the same backend instance.
    pub fn submit_fn<R, F>(
        &self,
        class: DeviceClass,
        job: F,
    ) -> Result<ExternalCallHandle<R>, TaskError>
    where
        R: Send + 'static,
        F: FnOnce() -> Result<R, TaskError> + Send + 'static,
    {
        self.submit_fn_with_deadline(class, None, job)
    }

    /// Submit a one-shot closure directly and block until it completes.
    pub fn call_fn<R, F>(&self, class: DeviceClass, job: F) -> Result<R, TaskError>
    where
        R: Send + 'static,
        F: FnOnce() -> Result<R, TaskError> + Send + 'static,
    {
        self.submit_fn(class, job)?.wait()
    }

    /// Submit a one-shot closure directly and wait up to `timeout`, cancelling
    /// the request if the deadline expires.
    pub fn call_fn_timeout<R, F>(
        &self,
        class: DeviceClass,
        timeout: Duration,
        job: F,
    ) -> Result<R, TaskError>
    where
        R: Send + 'static,
        F: FnOnce() -> Result<R, TaskError> + Send + 'static,
    {
        let deadline = Instant::now().checked_add(timeout);
        self.submit_fn_with_deadline(class, deadline, job)?
            .wait_until(deadline)
    }

    fn submit_fn_with_deadline<R, F>(
        &self,
        class: DeviceClass,
        deadline: Option<Instant>,
        job: F,
    ) -> Result<ExternalCallHandle<R>, TaskError>
    where
        R: Send + 'static,
        F: FnOnce() -> Result<R, TaskError> + Send + 'static,
    {
        let request_id = next_external_request_id();
        let slot = Arc::new(DirectCallSlot {
            result: Mutex::new(CallSlotState::Pending),
            cv: Condvar::new(),
        });
        let slot_job = Arc::clone(&slot);
        let slot_sink = Arc::clone(&slot);
        let slot_cancel = Arc::clone(&slot);
        let submission = ExternalSubmission {
            request_id,
            generation: 1,
            task: TaskId::new(0),
            class,
            payload: Arc::new(DynExternalJob::new(move || {
                let res = job();
                slot_job.complete(res);
                Ok(TaskOutputs::new())
            })),
            deadline,
        };
        let sink = CompletionSink::new(move |result| match result.outcome {
            Err(err) => slot_sink.complete(Err(err)),
            Ok(_) => {
                // On a non-`for_closures` backend, `job` never ran even though
                // the handler returned `Ok`. Surface a mismatch error instead of
                // blocking or reporting shutdown.
                slot_sink.complete(Err(TaskError::new(
                    "external backend did not execute direct closure submission",
                )
                .with_code("external_payload_mismatch")));
            }
        });
        let cancel_fn: DirectCancelFn = Box::new(move || {
            slot_cancel.complete(Err(err_external_cancelled()));
        });
        self.submit_inner(submission, sink, Some(cancel_fn))?;
        Ok(ExternalCallHandle {
            request_id,
            state: Arc::clone(&self.state),
            slot,
        })
    }

    fn submit_inner(
        &self,
        req: ExternalSubmission,
        sink: CompletionSink,
        direct_cancel: Option<DirectCancelFn>,
    ) -> Result<(), TaskError> {
        let now = req.deadline.map(|_| Instant::now());
        if let (Some(deadline), Some(now)) = (req.deadline, now)
            && now >= deadline
        {
            return Err(err_external_timeout());
        }
        let mut stale_tombstones = Vec::new();
        let mut evicted = Vec::new();
        let evicted_at = {
            let mut guard = lock(&self.state.0);
            if guard.shutdown {
                return Err(err_external_shutdown());
            }
            let evicted_at = if guard.queued_count >= guard.queue_capacity {
                let ts = now.unwrap_or_else(Instant::now);
                if guard.deadlined_count > 0 || guard.queue.len() > guard.queued_count {
                    evict_expired_queued(&mut guard, ts, &mut stale_tombstones, &mut evicted);
                }
                if guard.queued_count >= guard.queue_capacity {
                    drop(guard);
                    complete_evicted_timeouts(evicted, ts);
                    drop(stale_tombstones);
                    return Err(err_external_queue_full());
                }
                Some(ts)
            } else {
                None
            };
            // Compact cancelled tombstones only when physical storage exceeds
            // capacity plus headroom, avoiding O(queue_capacity) scans per submit.
            let tombstones = guard.queue.len().saturating_sub(guard.queued_count);
            if guard.queue.len() >= guard.queue_capacity
                && tombstones >= (guard.queue_capacity / 2).max(1)
            {
                compact_cancelled_tombstones(&mut guard, &mut stale_tombstones);
            }
            let id = req.request_id;
            let seq = guard.next_seq;
            match guard.live_ids.entry(id) {
                std::collections::hash_map::Entry::Occupied(_) => {
                    drop(guard);
                    if let Some(ts) = evicted_at {
                        complete_evicted_timeouts(evicted, ts);
                    }
                    drop(stale_tombstones);
                    return Err(TaskError::new(format!(
                        "external request id {id} is already live"
                    ))
                    .with_code("external_duplicate_request_id"));
                }
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(seq);
                }
            }
            guard.next_seq = guard.next_seq.wrapping_add(1).max(1);
            guard.queued_count += 1;
            if req.deadline.is_some() {
                guard.deadlined_count += 1;
            }
            guard.entries.insert(
                seq,
                ReqEntry {
                    status: ReqStatus::Queued,
                    payload: Some((req, sink)),
                    direct_cancel,
                },
            );
            guard.queue.push_back(seq);
            evicted_at
        };
        // Wake a worker BEFORE running evicted timeout callbacks or dropping
        // stale tombstones so slow/blocking callbacks never stall the newly admitted request.
        self.state.1.notify_one();
        if let Some(ts) = evicted_at {
            complete_evicted_timeouts(evicted, ts);
        }
        drop(stale_tombstones);
        Ok(())
    }
}

enum CallSlotState<R> {
    Pending,
    Ready(Result<R, TaskError>),
    Taken,
}

struct DirectCallSlot<R> {
    result: Mutex<CallSlotState<R>>,
    cv: Condvar,
}

impl<R> DirectCallSlot<R> {
    fn complete(&self, res: Result<R, TaskError>) {
        let notify = {
            let mut guard = lock(&self.result);
            if matches!(*guard, CallSlotState::Pending) {
                *guard = CallSlotState::Ready(res);
                true
            } else {
                false
            }
        };
        if notify {
            self.cv.notify_all();
        }
    }
}

/// Handle returned by [`ThreadedExternalBackend::submit_fn`] for waiting on or
/// cancelling a direct (non-DAG) closure submission.
pub struct ExternalCallHandle<R> {
    request_id: u64,
    state: Arc<(Mutex<ThreadedExternalState>, Condvar)>,
    slot: Arc<DirectCallSlot<R>>,
}

impl<R> ExternalCallHandle<R> {
    #[inline]
    pub fn request_id(&self) -> u64 {
        self.request_id
    }

    /// Poll for completion without blocking.
    pub fn try_recv(&self) -> Option<Result<R, TaskError>> {
        let mut guard = lock(&self.slot.result);
        if !matches!(*guard, CallSlotState::Ready(_)) {
            return None;
        }
        match std::mem::replace(&mut *guard, CallSlotState::Taken) {
            CallSlotState::Ready(res) => Some(res),
            _ => unreachable!("verified Ready under lock"),
        }
    }

    /// Block until the request completes, is cancelled, or the backend shuts down.
    pub fn wait(self) -> Result<R, TaskError> {
        self.wait_until(None)
    }

    /// Wait up to `timeout` for completion; cancels the request on timeout.
    pub fn wait_timeout(self, timeout: Duration) -> Result<R, TaskError> {
        self.wait_until(Instant::now().checked_add(timeout))
    }

    /// Wait until an optional monotonic `deadline` for completion; cancels on expiry.
    pub fn wait_until(self, deadline: Option<Instant>) -> Result<R, TaskError> {
        let mut guard = lock(&self.slot.result);
        loop {
            match &*guard {
                CallSlotState::Ready(_) => {
                    return match std::mem::replace(&mut *guard, CallSlotState::Taken) {
                        CallSlotState::Ready(res) => res,
                        _ => unreachable!("verified Ready under lock"),
                    };
                }
                CallSlotState::Taken => {
                    return Err(TaskError::new("external call result already consumed")
                        .with_code("external_result_consumed"));
                }
                CallSlotState::Pending => {}
            }
            if let Some(deadline) = deadline {
                let now = Instant::now();
                if now >= deadline {
                    drop(guard);
                    self.cancel();
                    return Err(
                        TaskError::new("external task timed out").with_code("external_timeout")
                    );
                }
                let (next, _) = self
                    .slot
                    .cv
                    .wait_timeout(guard, deadline - now)
                    .unwrap_or_else(recover_poisoned);
                guard = next;
            } else {
                guard = self.slot.cv.wait(guard).unwrap_or_else(recover_poisoned);
            }
        }
    }

    /// Request cooperative cancellation of this submission.
    #[cold]
    pub fn cancel(&self) {
        cancel_threaded_request(&self.state, self.request_id);
    }
}

fn cancel_threaded_request(state: &(Mutex<ThreadedExternalState>, Condvar), request_id: u64) {
    let mut dropped_entry: Option<(ExternalSubmission, CompletionSink)> = None;
    let cancel_cb = {
        let mut guard = lock(&state.0);
        let Some(seq) = guard.live_ids.remove(&request_id) else {
            return;
        };
        if let Some(entry) = guard.entries.get_mut(&seq) {
            let cancel_cb = entry.direct_cancel.take();
            let was_queued = match entry.status {
                ReqStatus::Queued => {
                    entry.status = ReqStatus::Cancelled;
                    dropped_entry = entry.payload.take();
                    true
                }
                ReqStatus::Active => {
                    entry.status = ReqStatus::Cancelled;
                    false
                }
                ReqStatus::Cancelled => false,
            };
            if was_queued {
                guard.queued_count -= 1;
                if dropped_entry
                    .as_ref()
                    .is_some_and(|(req, _)| req.deadline.is_some())
                {
                    guard.deadlined_count = guard.deadlined_count.saturating_sub(1);
                }
            }
            cancel_cb
        } else {
            None
        }
    };
    if let Some(cb) = cancel_cb {
        cb();
    }
    drop(dropped_entry);
}

fn threaded_external_worker<F>(state: Arc<(Mutex<ThreadedExternalState>, Condvar)>, handler: Arc<F>)
where
    F: Fn(&ExternalSubmission) -> Result<TaskOutputs, TaskError> + Send + Sync + 'static,
{
    loop {
        let (seq, req, sink) = {
            let mut dropped = Vec::new();
            let picked = {
                let mut guard = lock(&state.0);
                loop {
                    if let Some(seq) = guard.queue.pop_front() {
                        match guard.entries.get_mut(&seq) {
                            Some(entry) if entry.status == ReqStatus::Queued => {
                                if let Some((req, sink)) = entry.payload.take() {
                                    entry.status = ReqStatus::Active;
                                    let has_deadline = req.deadline.is_some();
                                    guard.queued_count -= 1;
                                    if has_deadline {
                                        guard.deadlined_count =
                                            guard.deadlined_count.saturating_sub(1);
                                    }
                                    guard.active_count += 1;
                                    break Some((seq, req, sink));
                                }
                                if let Some(removed) = guard.entries.remove(&seq) {
                                    dropped.push((removed.payload, removed.direct_cancel));
                                }
                                continue;
                            }
                            Some(entry) if entry.status == ReqStatus::Active => {
                                if let Some(payload) = entry.payload.take() {
                                    dropped.push((Some(payload), None));
                                }
                                continue;
                            }
                            Some(_) | None => {
                                if let Some(removed) = guard.entries.remove(&seq) {
                                    dropped.push((removed.payload, removed.direct_cancel));
                                }
                                continue;
                            }
                        }
                    }
                    if guard.shutdown {
                        break None;
                    }
                    drop(dropped);
                    dropped = Vec::new();
                    guard = state.1.wait(guard).unwrap_or_else(recover_poisoned);
                }
            };
            drop(dropped);
            match picked {
                Some(item) => item,
                None => return,
            }
        };

        let started_at = Instant::now();
        let expired = req.deadline.is_some_and(|deadline| started_at >= deadline);
        let outcome = if expired {
            Err(TaskError::new("external task timed out").with_code("external_timeout"))
        } else {
            catch_unwind(AssertUnwindSafe(|| handler(&req))).unwrap_or_else(|_| {
                Err(TaskError::new("external backend handler panicked")
                    .with_code("external_handler_panicked"))
            })
        };
        let completed_at = Instant::now();

        let (was_cancelled, _direct_cancel) = {
            let mut guard = lock(&state.0);
            guard.active_count -= 1;
            if guard.live_ids.get(&req.request_id).copied() == Some(seq) {
                guard.live_ids.remove(&req.request_id);
            }
            match guard.entries.remove(&seq) {
                Some(entry) => (entry.status == ReqStatus::Cancelled, entry.direct_cancel),
                None => (false, None),
            }
        };

        if !was_cancelled {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                sink.complete(ExternalResult {
                    request_id: req.request_id,
                    generation: req.generation,
                    outcome,
                    started_at: (!expired).then_some(started_at),
                    completed_at,
                });
            }));
        }
    }
}

impl ExternalBackend for ThreadedExternalBackend {
    fn submit(&self, req: ExternalSubmission, sink: CompletionSink) -> Result<(), TaskError> {
        self.submit_inner(req, sink, None)
    }

    #[cold]
    fn cancel(&self, request_id: u64) {
        cancel_threaded_request(&self.state, request_id);
    }

    #[cold]
    fn shutdown(&self) {
        let mut drained = Vec::new();
        let mut stale = Vec::new();
        {
            let mut guard = lock(&self.state.0);
            guard.shutdown = true;
            while let Some(seq) = guard.queue.pop_front() {
                if let Some(entry) = guard.entries.get(&seq) {
                    debug_assert_ne!(
                        entry.status,
                        ReqStatus::Active,
                        "active entry must be popped before becoming Active"
                    );
                }
                if let Some(removed) = guard.entries.remove(&seq) {
                    if removed.status == ReqStatus::Queued {
                        guard.queued_count = guard.queued_count.saturating_sub(1);
                        if let Some((req, sink)) = removed.payload {
                            if req.deadline.is_some() {
                                guard.deadlined_count = guard.deadlined_count.saturating_sub(1);
                            }
                            if guard.live_ids.get(&req.request_id).copied() == Some(seq) {
                                guard.live_ids.remove(&req.request_id);
                            }
                            drained.push((req, sink, removed.direct_cancel));
                        } else {
                            stale.push((None, removed.direct_cancel));
                        }
                    } else {
                        stale.push((removed.payload, removed.direct_cancel));
                    }
                }
            }
        }
        self.state.1.notify_all();
        if !drained.is_empty() {
            complete_batch_errors(drained, Instant::now(), err_external_shutdown);
        }
        drop(stale);
        // Hold `handles` mutex across join so concurrent callers wait until
        // every worker thread has actually exited.
        let mut handles = lock(&self.handles);
        for handle in handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for ThreadedExternalBackend {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Default)]
struct ManualExternalState {
    submitted: Vec<ExternalSubmission>,
    pending: VecDeque<(ExternalSubmission, CompletionSink)>,
    sink_history: HashMap<u64, CompletionSink>,
    cancelled: Vec<u64>,
    reject_submit: Option<String>,
    shutdown: bool,
}

/// Deterministic test [`ExternalBackend`] driven explicitly with `Condvar`s (no sleeps).
pub struct ManualExternalBackend {
    state: Mutex<ManualExternalState>,
    cv: Condvar,
}

impl Default for ManualExternalBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ManualExternalBackend {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(ManualExternalState::default()),
            cv: Condvar::new(),
        }
    }

    /// Block on a `Condvar` until at least `count` submissions have been
    /// recorded, or until `timeout` elapses. Returns all recorded submissions.
    pub fn wait_for_submissions(&self, count: usize, timeout: Duration) -> Vec<ExternalSubmission> {
        let deadline = Instant::now().checked_add(timeout);
        let mut guard = lock(&self.state);
        while guard.submitted.len() < count && !guard.shutdown {
            if let Some(deadline) = deadline {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let (next, _) = self
                    .cv
                    .wait_timeout(guard, deadline.saturating_duration_since(now))
                    .unwrap_or_else(recover_poisoned);
                guard = next;
            } else {
                guard = self.cv.wait(guard).unwrap_or_else(recover_poisoned);
            }
        }
        guard.submitted.clone()
    }

    /// Drain currently pending submissions (without forgetting sinks, so
    /// [`Self::complete_raw`] can still inject completions).
    pub fn take_pending(&self) -> Vec<ExternalSubmission> {
        let drained: Vec<_> = {
            let mut guard = lock(&self.state);
            guard.pending.drain(..).collect()
        };
        drained.into_iter().map(|(req, _)| req).collect()
    }

    /// Complete a pending request by `request_id` using its recorded `generation`.
    /// Calls `sink.complete` outside the backend mutex.
    pub fn complete(&self, request_id: u64, outcome: Result<TaskOutputs, TaskError>) -> bool {
        let (generation, sink) = {
            let mut guard = lock(&self.state);
            let Some(pos) = guard
                .pending
                .iter()
                .position(|(req, _)| req.request_id == request_id)
            else {
                return false;
            };
            let (req, sink) = guard.pending.remove(pos).expect("position in bounds");
            (req.generation, sink)
        };
        sink.complete(ExternalResult {
            request_id,
            generation,
            outcome,
            started_at: None,
            completed_at: Instant::now(),
        });
        true
    }

    /// Complete a pending request for a typed [`ExternalOp`], wrapping `Ok(resp)`
    /// via [`shardag_graph::output`].
    pub fn complete_op<Op: ExternalOp>(
        &self,
        request_id: u64,
        outcome: Result<Op::Resp, TaskError>,
    ) -> bool {
        self.complete(request_id, outcome.map(shardag_graph::output))
    }

    /// Downcast a submission's payload to `Op::Req`.
    pub fn request_as<Op: ExternalOp>(submission: &ExternalSubmission) -> Option<&Op::Req> {
        submission.payload.downcast_ref::<Op::Req>()
    }

    /// Inject an arbitrary [`ExternalResult`] (including stale, duplicate, or
    /// mismatched-generation completions) using the last-seen sink for
    /// `result.request_id`. Calls `sink.complete` outside the backend mutex.
    pub fn complete_raw(&self, result: ExternalResult) -> bool {
        let sink = {
            let mut guard = lock(&self.state);
            if let Some(pos) = guard
                .pending
                .iter()
                .position(|(req, _)| req.request_id == result.request_id)
                && guard.pending[pos].0.generation == result.generation
            {
                let (_, sink) = guard.pending.remove(pos).expect("position in bounds");
                Some(sink)
            } else {
                guard.sink_history.get(&result.request_id).cloned()
            }
        };
        let Some(sink) = sink else {
            return false;
        };
        sink.complete(result);
        true
    }

    pub fn cancelled_ids(&self) -> Vec<u64> {
        lock(&self.state).cancelled.clone()
    }

    pub fn pending_count(&self) -> usize {
        lock(&self.state).pending.len()
    }

    pub fn submitted(&self) -> Vec<ExternalSubmission> {
        lock(&self.state).submitted.clone()
    }

    /// Configure immediate failure returned by [`ExternalBackend::submit`].
    pub fn set_reject_submit(&self, msg: Option<String>) {
        lock(&self.state).reject_submit = msg;
    }
}

impl ExternalBackend for ManualExternalBackend {
    fn submit(&self, req: ExternalSubmission, sink: CompletionSink) -> Result<(), TaskError> {
        let mut guard = lock(&self.state);
        if guard.shutdown {
            return Err(TaskError::new("manual backend shut down").with_code("external_shutdown"));
        }
        if let Some(msg) = guard.reject_submit.clone() {
            return Err(TaskError::new(msg).with_code("external_submit_rejected"));
        }
        let displaced = guard.sink_history.insert(req.request_id, sink.clone());
        guard.submitted.push(req.clone());
        guard.pending.push_back((req, sink));
        drop(guard);
        self.cv.notify_all();
        drop(displaced);
        Ok(())
    }

    #[cold]
    fn cancel(&self, request_id: u64) {
        let removed = {
            let mut guard = lock(&self.state);
            guard.cancelled.push(request_id);
            guard
                .pending
                .iter()
                .position(|(req, _)| req.request_id == request_id)
                .and_then(|pos| guard.pending.remove(pos))
        };
        drop(removed);
        self.cv.notify_all();
    }

    #[cold]
    fn shutdown(&self) {
        let mut guard = lock(&self.state);
        guard.shutdown = true;
        self.cv.notify_all();
    }
}

// ---------------------------------------------------------------------------
// Layer B: Cross-epoch pipelined external queue (generalized from tick_external)
// ---------------------------------------------------------------------------

/// One request submitted to a [`PipelinedBackend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelinedRequest<Req> {
    pub id: u64,
    pub class: DeviceClass,
    pub payload: Req,
}

/// One completion returned by a [`PipelinedBackend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelinedCompletion<Resp> {
    pub id: u64,
    pub result: Result<Resp, String>,
}

/// Non-blocking cross-epoch backend trait supporting submit/poll pipelining.
pub trait PipelinedBackend<Req, Resp>: Send + Sync {
    fn submit(&self, request: PipelinedRequest<Req>) -> Result<(), String>;
    fn poll(&self, max: usize) -> Vec<PipelinedCompletion<Resp>>;
    fn pending(&self) -> usize;
    fn shutdown(&self) {}
}

/// Request-tracking wrapper around a [`PipelinedBackend`].
///
/// Pre-registers request ids before calling `backend.submit` so fast workers
/// cannot produce false-positive stale completions. `poll` drops unknown or
/// duplicate ids (incrementing [`Self::stale`]) and returns accepted
/// completions sorted by `id`.
pub struct ExternalQueue<Req, Resp> {
    backend: Arc<dyn PipelinedBackend<Req, Resp>>,
    next_id: AtomicU64,
    tracked: Mutex<HashSet<u64>>,
    stale: AtomicU64,
}

impl<Req, Resp> ExternalQueue<Req, Resp> {
    pub fn new(backend: Arc<dyn PipelinedBackend<Req, Resp>>) -> Self {
        Self {
            backend,
            next_id: AtomicU64::new(1),
            tracked: Mutex::new(HashSet::new()),
            stale: AtomicU64::new(0),
        }
    }

    pub fn submit(&self, class: DeviceClass, payload: Req) -> Result<u64, String> {
        struct TrackGuard<'a> {
            tracked: &'a Mutex<HashSet<u64>>,
            id: u64,
            armed: bool,
        }
        impl Drop for TrackGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    lock(self.tracked).remove(&self.id);
                }
            }
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        // Register before handing off to the backend so fast workers completing
        // before `submit` returns are recognized as live requests.
        lock(&self.tracked).insert(id);
        let mut guard = TrackGuard {
            tracked: &self.tracked,
            id,
            armed: true,
        };
        self.backend
            .submit(PipelinedRequest { id, class, payload })?;
        guard.armed = false;
        Ok(id)
    }

    pub fn poll(&self, max: usize) -> Vec<PipelinedCompletion<Resp>> {
        let raw = self.backend.poll(max);
        if raw.is_empty() {
            return raw;
        }
        let mut tracked = lock(&self.tracked);
        let mut stale = Vec::new();
        let mut stale_count = 0u64;
        let mut live = Vec::with_capacity(raw.len());
        for completion in raw {
            if tracked.remove(&completion.id) {
                live.push(completion);
            } else {
                stale_count += 1;
                stale.push(completion);
            }
        }
        drop(tracked);
        drop(stale);
        if stale_count > 0 {
            self.stale.fetch_add(stale_count, Ordering::Relaxed);
        }
        live.sort_unstable_by_key(|completion| completion.id);
        live
    }

    pub fn pending(&self) -> usize {
        self.backend.pending()
    }

    pub fn stale(&self) -> u64 {
        self.stale.load(Ordering::Relaxed)
    }

    pub fn tracked(&self) -> usize {
        lock(&self.tracked).len()
    }

    pub fn backend(&self) -> &Arc<dyn PipelinedBackend<Req, Resp>> {
        &self.backend
    }

    #[cold]
    pub fn shutdown(&self) {
        self.backend.shutdown();
    }
}

struct PipelinedPoolState<Req, Resp> {
    requests: VecDeque<PipelinedRequest<Req>>,
    completions: VecDeque<PipelinedCompletion<Resp>>,
    request_capacity: usize,
    completion_capacity: usize,
    in_flight: usize,
    shutdown: bool,
}

/// Bounded consumer-pull worker pool implementing [`PipelinedBackend`].
///
/// Workers pause pulling new requests when `completions.len() + in_flight >= completion_capacity`
/// so memory stays strictly bounded. `poll` wakes up to `free_slots.min(requests.len())`
/// workers whenever completions are drained and requests are waiting.
pub struct ThreadedPipelinedBackend<Req, Resp> {
    state: Arc<(Mutex<PipelinedPoolState<Req, Resp>>, Condvar)>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl<Req, Resp> ThreadedPipelinedBackend<Req, Resp>
where
    Req: Send + 'static,
    Resp: Send + 'static,
{
    pub fn new<F>(
        workers: usize,
        request_capacity: usize,
        completion_capacity: usize,
        handler: F,
    ) -> Result<Self, String>
    where
        F: Fn(PipelinedRequest<Req>) -> Result<Resp, String> + Send + Sync + 'static,
    {
        if workers == 0 {
            return Err("ThreadedPipelinedBackend requires workers >= 1".to_string());
        }
        if request_capacity == 0 {
            return Err("ThreadedPipelinedBackend requires request_capacity >= 1".to_string());
        }
        if completion_capacity == 0 {
            return Err("ThreadedPipelinedBackend requires completion_capacity >= 1".to_string());
        }
        let state = Arc::new((
            Mutex::new(PipelinedPoolState {
                requests: VecDeque::with_capacity(request_capacity.min(1024)),
                completions: VecDeque::with_capacity(completion_capacity.min(1024)),
                request_capacity,
                completion_capacity,
                in_flight: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let handler = Arc::new(handler);
        let mut handles = Vec::with_capacity(workers);
        for index in 0..workers {
            let shared = Arc::clone(&state);
            let handler = Arc::clone(&handler);
            match thread::Builder::new()
                .name(format!("shardag-pipe-{index}"))
                .spawn(move || pipelined_worker(shared, handler))
            {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    {
                        let mut guard = lock(&state.0);
                        guard.shutdown = true;
                    }
                    state.1.notify_all();
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(format!("failed to spawn pipelined worker thread: {err}"));
                }
            }
        }
        Ok(Self {
            state,
            handles: Mutex::new(handles),
        })
    }
}

fn pipelined_worker<Req, Resp, F>(
    state: Arc<(Mutex<PipelinedPoolState<Req, Resp>>, Condvar)>,
    handler: Arc<F>,
) where
    Req: Send + 'static,
    Resp: Send + 'static,
    F: Fn(PipelinedRequest<Req>) -> Result<Resp, String> + Send + Sync + 'static,
{
    loop {
        let req = {
            let mut guard = lock(&state.0);
            loop {
                if guard.shutdown {
                    return;
                }
                if guard.completions.len() + guard.in_flight < guard.completion_capacity
                    && let Some(req) = guard.requests.pop_front()
                {
                    guard.in_flight += 1;
                    break req;
                }
                guard = state.1.wait(guard).unwrap_or_else(recover_poisoned);
            }
        };

        let id = req.id;
        let result = catch_unwind(AssertUnwindSafe(|| handler(req)))
            .unwrap_or_else(|_| Err("pipelined backend handler panicked".to_string()));

        let mut guard = lock(&state.0);
        guard.in_flight = guard.in_flight.saturating_sub(1);
        guard
            .completions
            .push_back(PipelinedCompletion { id, result });
    }
}

impl<Req, Resp> PipelinedBackend<Req, Resp> for ThreadedPipelinedBackend<Req, Resp>
where
    Req: Send + 'static,
    Resp: Send + 'static,
{
    fn submit(&self, request: PipelinedRequest<Req>) -> Result<(), String> {
        let mut guard = lock(&self.state.0);
        if guard.shutdown {
            return Err("pipelined backend shut down".to_string());
        }
        if guard.requests.len() >= guard.request_capacity {
            return Err("pipelined backend request queue full".to_string());
        }
        guard.requests.push_back(request);
        let can_pull = guard.completions.len() + guard.in_flight < guard.completion_capacity;
        drop(guard);
        if can_pull {
            self.state.1.notify_one();
        }
        Ok(())
    }

    fn poll(&self, max: usize) -> Vec<PipelinedCompletion<Resp>> {
        if max == 0 {
            return Vec::new();
        }
        let mut guard = lock(&self.state.0);
        let count = guard.completions.len().min(max);
        let drained = guard.completions.drain(..count).collect();
        let free_slots = guard
            .completion_capacity
            .saturating_sub(guard.completions.len() + guard.in_flight);
        let wake_count = if count > 0 && free_slots > 0 && !guard.shutdown {
            free_slots.min(guard.requests.len())
        } else {
            0
        };
        drop(guard);
        if wake_count == 1 {
            self.state.1.notify_one();
        } else if wake_count > 1 {
            self.state.1.notify_all();
        }
        drained
    }

    fn pending(&self) -> usize {
        let guard = lock(&self.state.0);
        guard.requests.len() + guard.in_flight
    }

    #[cold]
    fn shutdown(&self) {
        self.shutdown_inner();
    }
}

impl<Req, Resp> ThreadedPipelinedBackend<Req, Resp> {
    #[cold]
    fn shutdown_inner(&self) {
        let drained = {
            let mut guard = lock(&self.state.0);
            guard.shutdown = true;
            let drained: Vec<_> = guard.requests.drain(..).collect();
            for req in &drained {
                guard.completions.push_back(PipelinedCompletion {
                    id: req.id,
                    result: Err("pipelined backend shut down".to_string()),
                });
            }
            drained
        };
        self.state.1.notify_all();
        drop(drained);
        // Hold `handles` mutex across join so concurrent callers wait until
        // every worker thread has actually exited.
        let mut handles = lock(&self.handles);
        for handle in handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl<Req, Resp> Drop for ThreadedPipelinedBackend<Req, Resp> {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

#[cold]
#[inline(never)]
fn no_external_backend_error(class: DeviceClass) -> TaskError {
    TaskError::new(format!("no external backend registered for {class:?}"))
        .with_code("no_external_backend")
}

#[cold]
#[inline(never)]
fn err_external_shutdown() -> TaskError {
    TaskError::new("external backend shut down").with_code("external_shutdown")
}

#[cold]
#[inline(never)]
fn err_external_cancelled() -> TaskError {
    TaskError::new("external request cancelled").with_code("external_cancelled")
}

#[cold]
#[inline(never)]
fn err_external_queue_full() -> TaskError {
    TaskError::new("external backend queue full").with_code("external_queue_full")
}

#[cold]
#[inline(never)]
fn err_external_timeout() -> TaskError {
    TaskError::new("external task timed out").with_code("external_timeout")
}

#[cold]
#[inline(never)]
fn evict_expired_queued(
    state: &mut ThreadedExternalState,
    now: Instant,
    dropped: &mut Vec<DroppedReqEntry>,
    evicted: &mut Vec<EvictedReq>,
) {
    let entries = &mut state.entries;
    let live_ids = &mut state.live_ids;
    let queued_count = &mut state.queued_count;
    let deadlined_count = &mut state.deadlined_count;
    state.queue.retain(|&seq| match entries.get(&seq) {
        Some(entry) if entry.status == ReqStatus::Queued => match entry.payload.as_ref() {
            Some((req, _)) if req.deadline.is_some_and(|dl| dl <= now) => {
                if let Some(removed) = entries.remove(&seq) {
                    *queued_count -= 1;
                    *deadlined_count = deadlined_count.saturating_sub(1);
                    if let Some((req, sink)) = removed.payload {
                        if live_ids.get(&req.request_id).copied() == Some(seq) {
                            live_ids.remove(&req.request_id);
                        }
                        evicted.push((req, sink, removed.direct_cancel));
                    } else {
                        dropped.push((None, removed.direct_cancel));
                    }
                }
                false
            }
            Some(_) => true,
            None => {
                if let Some(removed) = entries.remove(&seq) {
                    *queued_count = queued_count.saturating_sub(1);
                    dropped.push((None, removed.direct_cancel));
                }
                false
            }
        },
        Some(entry) if entry.status == ReqStatus::Active => {
            unreachable!("active entry must not remain in ThreadedExternalState::queue")
        }
        Some(_) | None => {
            if let Some(removed) = entries.remove(&seq) {
                dropped.push((removed.payload, removed.direct_cancel));
            }
            false
        }
    });
}

#[cold]
#[inline(never)]
fn complete_batch_errors(items: Vec<EvictedReq>, now: Instant, make_err: fn() -> TaskError) {
    for (req, sink, direct_cancel) in items {
        let _ = catch_unwind(AssertUnwindSafe(move || {
            let _direct_cancel = direct_cancel;
            sink.complete(ExternalResult {
                request_id: req.request_id,
                generation: req.generation,
                outcome: Err(make_err()),
                started_at: None,
                completed_at: now,
            });
        }));
    }
}

#[cold]
#[inline(never)]
fn complete_evicted_timeouts(evicted: Vec<EvictedReq>, now: Instant) {
    complete_batch_errors(evicted, now, err_external_timeout);
}

#[cold]
#[inline(never)]
fn compact_cancelled_tombstones(
    state: &mut ThreadedExternalState,
    dropped: &mut Vec<DroppedReqEntry>,
) {
    let entries = &mut state.entries;
    state.queue.retain(|&seq| match entries.get(&seq) {
        Some(entry) if entry.status == ReqStatus::Queued && entry.payload.is_some() => true,
        Some(entry) if entry.status == ReqStatus::Active => {
            unreachable!("active entry must not remain in ThreadedExternalState::queue")
        }
        Some(_) | None => {
            if let Some(removed) = entries.remove(&seq) {
                dropped.push((removed.payload, removed.direct_cancel));
            }
            false
        }
    });
}

#[cold]
#[inline(never)]
fn recover_poisoned<T>(poisoned: std::sync::PoisonError<T>) -> T {
    poisoned.into_inner()
}

#[inline]
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(recover_poisoned)
}
