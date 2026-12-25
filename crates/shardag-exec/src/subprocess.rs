//! Optional OS-subprocess [`ExternalBackend`] with true hard preemption (`SIGKILL`).
//!
//! Pure-`std` in-process Rust threads cannot be safely terminated mid-instruction
//! without risking undefined behavior or leaked locks. When a workload must
//! enforce hard deadlines or cancellations on arbitrary user closures (including
//! tight loops with no cooperative checkpoints), run the workload in an isolated
//! worker process driven by [`run_subprocess_worker_loop`] and submit requests
//! through [`SubprocessBackend`].
//!
//! Wire protocol (strictly half-duplex, little-endian framing):
//! - Request (parent → child stdin): `[u64 request_id][u32 len][bytes]`
//! - Response (child stdout → parent): `[u64 request_id][u8 status][u32 len][bytes]`
//!   where `status == 0` carries the response payload and `status == 1` carries
//!   a UTF-8 error message.
//! - The child must read the complete request frame before writing the response
//!   frame (otherwise large simultaneous writes could fill OS pipe buffers).
//! - On Unix, each child runs in its own process group (`process_group(0)`) so
//!   `cancel`/`timeout`/`shutdown` kills the entire group (including grandchildren
//!   inheriting stdout/stdin). On non-Unix targets, only the direct child PID is
//!   killed via `Child::kill()`.

use std::collections::{HashMap, VecDeque};
use std::io::{self, BufWriter, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use shardag_graph::{DeviceClass, ExternalPayload, TaskError, TaskId, output};

use crate::hetero::{
    CompletionSink, ExternalBackend, ExternalResult, ExternalSubmission, next_external_request_id,
};

const DEFAULT_MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_QUEUE_CAPACITY: usize = 64;
const STATUS_OK: u8 = 0;
const STATUS_ERR: u8 = 1;

/// Opaque byte request accepted by [`SubprocessBackend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubprocessRequest {
    pub bytes: Vec<u8>,
}

impl SubprocessRequest {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }
}

/// Opaque byte response returned by [`SubprocessBackend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubprocessResponse {
    pub bytes: Vec<u8>,
}

/// Configuration for [`SubprocessBackend`].
#[derive(Clone, Debug)]
pub struct SubprocessConfig {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub workers: usize,
    pub queue_capacity: usize,
    pub max_frame_bytes: usize,
    pub respawn_on_kill_or_crash: bool,
    pub inherit_stderr: bool,
}

impl SubprocessConfig {
    pub fn new(program: impl Into<PathBuf>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            env: Vec::new(),
            workers: 1,
            queue_capacity: DEFAULT_QUEUE_CAPACITY,
            max_frame_bytes: DEFAULT_MAX_FRAME_BYTES,
            respawn_on_kill_or_crash: true,
            inherit_stderr: false,
        }
    }

    pub fn with_arg(mut self, arg: impl Into<String>) -> Self {
        self.args.push(arg.into());
        self
    }

    pub fn with_env(mut self, key: impl Into<String>, val: impl Into<String>) -> Self {
        self.env.push((key.into(), val.into()));
        self
    }

    pub fn with_workers(mut self, workers: usize) -> Self {
        self.workers = workers;
        self
    }

    pub fn with_queue_capacity(mut self, queue_capacity: usize) -> Self {
        self.queue_capacity = queue_capacity;
        self
    }

    pub fn with_max_frame_bytes(mut self, max_frame_bytes: usize) -> Self {
        self.max_frame_bytes = max_frame_bytes;
        self
    }

    pub fn with_respawn(mut self, respawn: bool) -> Self {
        self.respawn_on_kill_or_crash = respawn;
        self
    }

    pub fn with_inherit_stderr(mut self, inherit: bool) -> Self {
        self.inherit_stderr = inherit;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KillReason {
    Cancelled,
    TimedOut,
    Shutdown,
}

struct ActiveRequest {
    request_id: u64,
    deadline: Option<Instant>,
    kill_reason: Option<KillReason>,
}

struct WorkerProc {
    child: Option<Child>,
    active: Option<ActiveRequest>,
}

struct QueuedSubprocessReq {
    req: ExternalSubmission,
    sink: CompletionSink,
}

struct SubprocessState {
    config: Arc<SubprocessConfig>,
    next_seq: u64,
    /// FIFO queue of monotonic sequence tokens (compacted on cancellation churn).
    queue: VecDeque<u64>,
    /// Live queued payloads keyed by monotonic `seq`.
    queued: HashMap<u64, QueuedSubprocessReq>,
    /// Maps live queued `request_id` to its `seq`.
    queued_id_to_seq: HashMap<u64, u64>,
    /// Maps live active `request_id` to worker index (covers `spawn_child` too).
    active_worker_by_id: HashMap<u64, usize>,
    workers: Vec<WorkerProc>,
    queued_count: usize,
    deadlined_queued: usize,
    /// Conservative lower bound on queued deadlines; `None` when unknown or empty.
    earliest_queued_dl: Option<Instant>,
    live_workers: usize,
    shutdown: bool,
}

const MAX_FRAME_LIMIT: usize = if (u32::MAX as usize) < (isize::MAX as usize) {
    u32::MAX as usize
} else {
    isize::MAX as usize
};

fn truncate_utf8(s: &str, max_bytes: usize) -> &[u8] {
    if s.len() <= max_bytes {
        return s.as_bytes();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s.as_bytes()[..end]
}

fn write_response_frame<W: Write>(
    w: &mut W,
    request_id: u64,
    status: u8,
    body: &[u8],
) -> io::Result<()> {
    let resp_len = u32::try_from(body.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "response too large"))?;
    let mut out_hdr = [0u8; 13];
    out_hdr[0..8].copy_from_slice(&request_id.to_le_bytes());
    out_hdr[8] = status;
    out_hdr[9..13].copy_from_slice(&resp_len.to_le_bytes());
    w.write_all(&out_hdr)?;
    w.write_all(body)?;
    w.flush()
}

fn evict_expired_queued_subproc(
    guard: &mut SubprocessState,
    now: Instant,
    evicted: &mut Vec<QueuedSubprocessReq>,
) -> Option<Instant> {
    let mut earliest_queued: Option<Instant> = None;
    let queue = &mut guard.queue;
    let queued = &mut guard.queued;
    let queued_id_to_seq = &mut guard.queued_id_to_seq;
    let queued_count = &mut guard.queued_count;
    let deadlined_queued = &mut guard.deadlined_queued;
    queue.retain(|&seq| {
        let Some(item) = queued.get(&seq) else {
            return false;
        };
        if let Some(dl) = item.req.deadline {
            if now >= dl {
                if let Some(removed) = queued.remove(&seq) {
                    *queued_count = queued_count.saturating_sub(1);
                    *deadlined_queued = deadlined_queued.saturating_sub(1);
                    if queued_id_to_seq.get(&removed.req.request_id).copied() == Some(seq) {
                        queued_id_to_seq.remove(&removed.req.request_id);
                    }
                    evicted.push(removed);
                }
                return false;
            }
            earliest_queued = Some(earliest_queued.map_or(dl, |e| e.min(dl)));
        }
        true
    });
    guard.earliest_queued_dl = earliest_queued;
    earliest_queued
}

fn complete_evicted_subproc_timeouts(evicted: Vec<QueuedSubprocessReq>) {
    for item in evicted {
        complete_safely(
            item.sink,
            item.req.request_id,
            item.req.generation,
            Err(err_timeout()),
            None,
        );
    }
}

/// Killable OS-process pool implementing [`ExternalBackend`].
///
/// Active requests exceeding their deadline, cancelled via
/// [`ExternalBackend::cancel`], or interrupted by [`ExternalBackend::shutdown`]
/// are immediately terminated (`killpg(..., SIGKILL)` on Unix, `Child::kill()`
/// elsewhere), preempting even tight CPU loops with no cooperative checkpoints.
pub struct SubprocessBackend {
    state: Arc<(Mutex<SubprocessState>, Condvar)>,
    reaper_cv: Arc<Condvar>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl SubprocessBackend {
    pub fn new(config: SubprocessConfig) -> Result<Self, String> {
        if config.workers == 0 {
            return Err("SubprocessBackend requires workers >= 1".to_string());
        }
        if config.queue_capacity == 0 {
            return Err("SubprocessBackend requires queue_capacity >= 1".to_string());
        }
        if config.max_frame_bytes == 0 || config.max_frame_bytes > MAX_FRAME_LIMIT {
            return Err(format!(
                "SubprocessBackend requires max_frame_bytes within 1..={MAX_FRAME_LIMIT}"
            ));
        }
        let workers_count = config.workers;
        let workers = (0..workers_count)
            .map(|_| WorkerProc {
                child: None,
                active: None,
            })
            .collect();
        let state = Arc::new((
            Mutex::new(SubprocessState {
                config: Arc::new(config),
                next_seq: 1,
                queue: VecDeque::new(),
                queued: HashMap::new(),
                queued_id_to_seq: HashMap::new(),
                active_worker_by_id: HashMap::new(),
                workers,
                queued_count: 0,
                deadlined_queued: 0,
                earliest_queued_dl: None,
                live_workers: workers_count,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let reaper_cv = Arc::new(Condvar::new());
        let mut handles = Vec::with_capacity(workers_count + 1);
        for worker_idx in 0..workers_count {
            let shared = Arc::clone(&state);
            let rcv = Arc::clone(&reaper_cv);
            match thread::Builder::new()
                .name(format!("shardag-subproc-{worker_idx}"))
                .spawn(move || subprocess_worker_loop(worker_idx, shared, rcv))
            {
                Ok(h) => handles.push(h),
                Err(err) => {
                    shutdown_state(&state, &reaper_cv);
                    for h in handles {
                        let _ = h.join();
                    }
                    return Err(format!("failed to spawn subprocess worker thread: {err}"));
                }
            }
        }
        {
            let shared = Arc::clone(&state);
            let rcv = Arc::clone(&reaper_cv);
            match thread::Builder::new()
                .name("shardag-subproc-reaper".to_string())
                .spawn(move || subprocess_reaper_loop(shared, rcv))
            {
                Ok(h) => handles.push(h),
                Err(err) => {
                    shutdown_state(&state, &reaper_cv);
                    for h in handles {
                        let _ = h.join();
                    }
                    return Err(format!("failed to spawn subprocess reaper thread: {err}"));
                }
            }
        }
        Ok(Self {
            state,
            reaper_cv,
            handles: Mutex::new(handles),
        })
    }

    /// Direct non-DAG convenience call sending raw bytes and enforcing `timeout`
    /// via OS-level kill (`killpg(..., SIGKILL)` on Unix).
    pub fn call_bytes(&self, bytes: Vec<u8>, timeout: Duration) -> Result<Vec<u8>, TaskError> {
        let request_id = next_external_request_id();
        let deadline = Instant::now().checked_add(timeout);
        type CallBytesSlot = (Mutex<Option<Result<Vec<u8>, TaskError>>>, Condvar);
        let slot: Arc<CallBytesSlot> = Arc::new((Mutex::new(None), Condvar::new()));
        let slot_cb = Arc::clone(&slot);
        let sink = CompletionSink::new(move |res| {
            let mapped = match res.outcome {
                Ok(outputs) => outputs
                    .into_parts()
                    .0
                    .and_then(|v| v.downcast::<SubprocessResponse>().ok())
                    .map(|arc| match Arc::try_unwrap(arc) {
                        Ok(resp) => resp.bytes,
                        Err(shared) => shared.bytes.clone(),
                    })
                    .ok_or_else(|| {
                        TaskError::new("subprocess response missing SubprocessResponse payload")
                            .with_code("external_payload_mismatch")
                    }),
                Err(err) => Err(err),
            };
            let mut guard = lock(&slot_cb.0);
            if guard.is_none() {
                *guard = Some(mapped);
                slot_cb.1.notify_all();
            }
        });
        let submission = ExternalSubmission {
            request_id,
            generation: 1,
            task: TaskId::new(0),
            class: DeviceClass::Custom(u16::MAX),
            payload: Arc::new(SubprocessRequest::new(bytes)),
            deadline,
        };
        self.submit(submission, sink)?;
        let mut guard = lock(&slot.0);
        loop {
            if let Some(res) = guard.take() {
                return res;
            }
            if let Some(dl) = deadline {
                let now = Instant::now();
                if now >= dl {
                    drop(guard);
                    self.cancel(request_id);
                    return Err(err_timeout());
                }
                let (next, _) = slot
                    .1
                    .wait_timeout(guard, dl - now)
                    .unwrap_or_else(recover_poisoned);
                guard = next;
            } else {
                guard = slot.1.wait(guard).unwrap_or_else(recover_poisoned);
            }
        }
    }

    pub fn pending(&self) -> usize {
        let guard = lock(&self.state.0);
        guard.queued_count + guard.active_worker_by_id.len()
    }
}

fn payload_bytes(payload: &ExternalPayload) -> Option<&[u8]> {
    if let Some(sr) = payload.downcast_ref::<SubprocessRequest>() {
        Some(&sr.bytes)
    } else {
        payload.downcast_ref::<Vec<u8>>().map(Vec::as_slice)
    }
}

impl ExternalBackend for SubprocessBackend {
    fn submit(&self, req: ExternalSubmission, sink: CompletionSink) -> Result<(), TaskError> {
        let Some(bytes_len) = payload_bytes(&req.payload).map(<[u8]>::len) else {
            return Err(TaskError::new(
                "SubprocessBackend expected SubprocessRequest or Vec<u8> payload",
            )
            .with_code("external_payload_mismatch"));
        };
        let has_deadline = req.deadline.is_some();
        let now = has_deadline.then(Instant::now);
        if let (Some(dl), Some(ts)) = (req.deadline, now)
            && ts >= dl
        {
            return Err(err_timeout());
        }
        let mut evicted = Vec::new();
        {
            let mut guard = lock(&self.state.0);
            if guard.shutdown {
                return Err(err_shutdown());
            }
            if guard.live_workers == 0 {
                return Err(err_dead_pool());
            }
            if bytes_len > guard.config.max_frame_bytes || bytes_len > u32::MAX as usize {
                return Err(TaskError::new(format!(
                    "subprocess request size {bytes_len} exceeds limit {}",
                    guard.config.max_frame_bytes
                ))
                .with_code("external_frame_too_large"));
            }
            if guard.queued_count >= guard.config.queue_capacity {
                if guard.deadlined_queued > 0 || guard.queue.len() > guard.queued_count {
                    let ts = now.unwrap_or_else(Instant::now);
                    let _ = evict_expired_queued_subproc(&mut guard, ts, &mut evicted);
                }
                if guard.queued_count >= guard.config.queue_capacity {
                    drop(guard);
                    complete_evicted_subproc_timeouts(evicted);
                    return Err(TaskError::new("subprocess backend queue full")
                        .with_code("external_queue_full"));
                }
            }
            let tombstones = guard.queue.len().saturating_sub(guard.queued_count);
            if guard.queue.len() >= guard.config.queue_capacity
                && tombstones >= (guard.config.queue_capacity / 2).max(1)
            {
                let state_ref = &mut *guard;
                state_ref
                    .queue
                    .retain(|seq| state_ref.queued.contains_key(seq));
            }
            let id = req.request_id;
            if guard.queued_id_to_seq.contains_key(&id)
                || guard.active_worker_by_id.contains_key(&id)
            {
                drop(guard);
                complete_evicted_subproc_timeouts(evicted);
                return Err(
                    TaskError::new(format!("subprocess request id {id} is already live"))
                        .with_code("external_duplicate_request_id"),
                );
            }
            let seq = guard.next_seq;
            guard.next_seq = guard.next_seq.wrapping_add(1).max(1);
            guard.queued_count += 1;
            if let Some(dl) = req.deadline {
                guard.deadlined_queued += 1;
                guard.earliest_queued_dl = Some(guard.earliest_queued_dl.map_or(dl, |e| e.min(dl)));
            }
            guard.queue.push_back(seq);
            guard.queued_id_to_seq.insert(id, seq);
            guard.queued.insert(seq, QueuedSubprocessReq { req, sink });
        }
        // Wake worker (and reaper when a deadline is queued) BEFORE completing evicted sinks.
        self.state.1.notify_one();
        if has_deadline {
            self.reaper_cv.notify_one();
        }
        complete_evicted_subproc_timeouts(evicted);
        Ok(())
    }

    #[cold]
    fn cancel(&self, request_id: u64) {
        let dropped = {
            let mut guard = lock(&self.state.0);
            if let Some(seq) = guard.queued_id_to_seq.remove(&request_id) {
                let entry = guard.queued.remove(&seq);
                if let Some(ref item) = entry {
                    guard.queued_count = guard.queued_count.saturating_sub(1);
                    if item.req.deadline.is_some() {
                        guard.deadlined_queued = guard.deadlined_queued.saturating_sub(1);
                        if guard.deadlined_queued == 0 {
                            guard.earliest_queued_dl = None;
                        }
                    }
                }
                entry
            } else if let Some(&worker_idx) = guard.active_worker_by_id.get(&request_id) {
                if let Some(worker) = guard.workers.get_mut(worker_idx)
                    && let Some(active) = worker.active.as_mut()
                    && active.request_id == request_id
                {
                    if active.kill_reason.is_none() {
                        active.kill_reason = Some(KillReason::Cancelled);
                    }
                    if let Some(child) = worker.child.as_mut() {
                        kill_child_group(child);
                    }
                }
                None
            } else {
                None
            }
        };
        if let Some(entry) = dropped {
            let _ = catch_unwind(AssertUnwindSafe(move || drop(entry)));
        }
    }

    #[cold]
    fn shutdown(&self) {
        let drained = shutdown_state(&self.state, &self.reaper_cv);
        for item in drained {
            complete_safely(
                item.sink,
                item.req.request_id,
                item.req.generation,
                Err(err_shutdown()),
                None,
            );
        }
        let mut handles = lock(&self.handles);
        for h in handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for SubprocessBackend {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn kill_child_group(child: &mut Child) {
    #[cfg(unix)]
    {
        let pid = child.id();
        if pid > 1 && pid <= i32::MAX as u32 {
            // SAFETY: POSIX `kill(-pgid, SIGKILL)` targets only the child's own
            // dedicated process group created via `CommandExt::process_group(0)`.
            unsafe extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            const SIGKILL: i32 = 9;
            // SAFETY: `pid` is checked strictly positive and fits in `i32`.
            unsafe {
                let _ = kill(-(pid as i32), SIGKILL);
            }
        }
    }
    let _ = child.kill();
}

fn shutdown_state(
    state: &(Mutex<SubprocessState>, Condvar),
    reaper_cv: &Condvar,
) -> Vec<QueuedSubprocessReq> {
    let mut drained = Vec::new();
    {
        let mut guard = lock(&state.0);
        guard.shutdown = true;
        while let Some(seq) = guard.queue.pop_front() {
            if let Some(item) = guard.queued.remove(&seq) {
                guard.queued_count = guard.queued_count.saturating_sub(1);
                if item.req.deadline.is_some() {
                    guard.deadlined_queued = guard.deadlined_queued.saturating_sub(1);
                }
                if guard.queued_id_to_seq.get(&item.req.request_id).copied() == Some(seq) {
                    guard.queued_id_to_seq.remove(&item.req.request_id);
                }
                drained.push(item);
            }
        }
        for worker in &mut guard.workers {
            if let Some(active) = worker.active.as_mut()
                && active.kill_reason.is_none()
            {
                active.kill_reason = Some(KillReason::Shutdown);
            }
            if let Some(child) = worker.child.as_mut() {
                kill_child_group(child);
            }
        }
    }
    state.1.notify_all();
    reaper_cv.notify_all();
    drained
}

fn subprocess_reaper_loop(state: Arc<(Mutex<SubprocessState>, Condvar)>, reaper_cv: Arc<Condvar>) {
    let mut guard = lock(&state.0);
    let mut evicted = Vec::new();
    loop {
        if guard.shutdown || guard.live_workers == 0 {
            return;
        }
        let now = Instant::now();
        let mut earliest: Option<Instant> = None;
        for worker in &mut guard.workers {
            if let Some(active) = worker.active.as_mut()
                && let Some(dl) = active.deadline
            {
                if now >= dl {
                    if active.kill_reason.is_none() {
                        active.kill_reason = Some(KillReason::TimedOut);
                    }
                    if let Some(child) = worker.child.as_mut() {
                        kill_child_group(child);
                    }
                } else {
                    earliest = Some(earliest.map_or(dl, |e| e.min(dl)));
                }
            }
        }
        if guard.deadlined_queued == 0 {
            guard.earliest_queued_dl = None;
        } else if guard.earliest_queued_dl.is_some_and(|dl| now < dl) {
            let dl = guard.earliest_queued_dl.expect("checked Some");
            earliest = Some(earliest.map_or(dl, |e| e.min(dl)));
        } else if let Some(next_dl) = evict_expired_queued_subproc(&mut guard, now, &mut evicted) {
            earliest = Some(earliest.map_or(next_dl, |e| e.min(next_dl)));
        }
        if !evicted.is_empty() {
            let batch = std::mem::take(&mut evicted);
            drop(guard);
            complete_evicted_subproc_timeouts(batch);
            guard = lock(&state.0);
            continue;
        }
        guard = match earliest {
            Some(dl) => {
                let wait = dl.saturating_duration_since(Instant::now());
                reaper_cv
                    .wait_timeout(guard, wait)
                    .unwrap_or_else(recover_poisoned)
                    .0
            }
            None => reaper_cv.wait(guard).unwrap_or_else(recover_poisoned),
        };
    }
}

struct LiveProc {
    stdin: BufWriter<ChildStdin>,
    stdout: io::BufReader<ChildStdout>,
}

fn spawn_child(config: &SubprocessConfig) -> io::Result<(Child, LiveProc)> {
    let mut cmd = Command::new(&config.program);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.args(&config.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(if config.inherit_stderr {
            Stdio::inherit()
        } else {
            Stdio::null()
        });
    for (k, v) in &config.env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn()?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("missing child stdin"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("missing child stdout"))?;
    Ok((
        child,
        LiveProc {
            stdin: BufWriter::new(stdin),
            stdout: io::BufReader::new(stdout),
        },
    ))
}

struct WorkerLiveGuard {
    state: Arc<(Mutex<SubprocessState>, Condvar)>,
    reaper_cv: Arc<Condvar>,
}

impl Drop for WorkerLiveGuard {
    fn drop(&mut self) {
        let mut drained = Vec::new();
        {
            let mut guard = lock(&self.state.0);
            guard.live_workers = guard.live_workers.saturating_sub(1);
            if guard.live_workers == 0 {
                while let Some(seq) = guard.queue.pop_front() {
                    if let Some(item) = guard.queued.remove(&seq) {
                        guard.queued_count = guard.queued_count.saturating_sub(1);
                        if item.req.deadline.is_some() {
                            guard.deadlined_queued = guard.deadlined_queued.saturating_sub(1);
                        }
                        if guard.queued_id_to_seq.get(&item.req.request_id).copied() == Some(seq) {
                            guard.queued_id_to_seq.remove(&item.req.request_id);
                        }
                        drained.push(item);
                    }
                }
            }
        }
        self.reaper_cv.notify_all();
        for item in drained {
            complete_safely(
                item.sink,
                item.req.request_id,
                item.req.generation,
                Err(err_dead_pool()),
                None,
            );
        }
    }
}

fn subprocess_worker_loop(
    worker_idx: usize,
    state: Arc<(Mutex<SubprocessState>, Condvar)>,
    reaper_cv: Arc<Condvar>,
) {
    let _live = WorkerLiveGuard {
        state: Arc::clone(&state),
        reaper_cv: Arc::clone(&reaper_cv),
    };
    let mut pipes: Option<LiveProc> = None;
    let mut config_cache: Option<Arc<SubprocessConfig>> = None;

    loop {
        let picked = {
            let mut guard = lock(&state.0);
            if config_cache.is_none() {
                config_cache = Some(Arc::clone(&guard.config));
            }
            loop {
                if let Some(seq) = guard.queue.pop_front() {
                    if let Some(item) = guard.queued.remove(&seq) {
                        guard.queued_count = guard.queued_count.saturating_sub(1);
                        if item.req.deadline.is_some() {
                            guard.deadlined_queued = guard.deadlined_queued.saturating_sub(1);
                            if guard.deadlined_queued == 0 {
                                guard.earliest_queued_dl = None;
                            }
                        }
                        if guard.queued_id_to_seq.get(&item.req.request_id).copied() == Some(seq) {
                            guard.queued_id_to_seq.remove(&item.req.request_id);
                        }
                        // Check deadline BEFORE registering `active` so an already-expired
                        // queued item can never cause `cancel`/`reaper`/`shutdown` to SIGKILL
                        // a healthy warm child process.
                        if item.req.deadline.is_some_and(|dl| Instant::now() >= dl) {
                            break Some(Err(item));
                        }
                        // Atomically register as active BEFORE releasing `state.0`
                        // so `cancel()` and `pending()` never miss the `spawn_child` window.
                        let req_id = item.req.request_id;
                        guard.active_worker_by_id.insert(req_id, worker_idx);
                        guard.workers[worker_idx].active = Some(ActiveRequest {
                            request_id: req_id,
                            deadline: item.req.deadline,
                            kill_reason: None,
                        });
                        break Some(Ok(item));
                    }
                    continue;
                }
                if guard.shutdown {
                    break None;
                }
                guard = state.1.wait(guard).unwrap_or_else(recover_poisoned);
            }
        };
        let Some(picked_res) = picked else {
            kill_and_reap_worker(worker_idx, &state, &mut pipes);
            return;
        };
        let item = match picked_res {
            Ok(item) => item,
            Err(expired_item) => {
                complete_safely(
                    expired_item.sink,
                    expired_item.req.request_id,
                    expired_item.req.generation,
                    Err(err_timeout()),
                    None,
                );
                continue;
            }
        };

        let req_id = item.req.request_id;
        let generation = item.req.generation;
        let started_at = Instant::now();
        let has_deadline = item.req.deadline.is_some();
        if has_deadline {
            reaper_cv.notify_one();
        }

        let config = config_cache.as_ref().expect("config cached");
        if pipes.is_none() {
            match spawn_child(config) {
                Ok((child, live)) => {
                    let pre_killed = {
                        let mut guard = lock(&state.0);
                        let reason = if guard.shutdown {
                            Some(KillReason::Shutdown)
                        } else {
                            guard.workers[worker_idx]
                                .active
                                .as_ref()
                                .and_then(|a| a.kill_reason)
                        };
                        if let Some(reason) = reason {
                            if guard.active_worker_by_id.get(&req_id).copied() == Some(worker_idx) {
                                guard.active_worker_by_id.remove(&req_id);
                            }
                            guard.workers[worker_idx].active.take();
                            Some((reason, child, live))
                        } else {
                            guard.workers[worker_idx].child = Some(child);
                            pipes = Some(live);
                            None
                        }
                    };
                    if let Some((reason, mut child, live)) = pre_killed {
                        drop(live);
                        kill_child_group(&mut child);
                        let _ = child.wait();
                        match reason {
                            KillReason::Cancelled => {
                                let _ = catch_unwind(AssertUnwindSafe(move || drop(item)));
                            }
                            KillReason::TimedOut => {
                                complete_safely(
                                    item.sink,
                                    req_id,
                                    generation,
                                    Err(err_timeout()),
                                    Some(started_at),
                                );
                            }
                            KillReason::Shutdown => {
                                complete_safely(
                                    item.sink,
                                    req_id,
                                    generation,
                                    Err(err_shutdown()),
                                    Some(started_at),
                                );
                            }
                        }
                        if matches!(reason, KillReason::Shutdown)
                            || !config.respawn_on_kill_or_crash
                        {
                            return;
                        }
                        continue;
                    }
                }
                Err(err) => {
                    clear_active(&state, worker_idx, req_id);
                    complete_safely(
                        item.sink,
                        req_id,
                        generation,
                        Err(
                            TaskError::new(format!("failed to spawn subprocess worker: {err}"))
                                .with_code("external_subprocess_spawn_failed"),
                        ),
                        Some(started_at),
                    );
                    if !config.respawn_on_kill_or_crash {
                        return;
                    }
                    continue;
                }
            }
        }

        // Re-check cancellation/shutdown/deadline right before writing the request frame.
        // If we detect our own deadline before writing any bytes (and before any other
        // thread set `kill_reason` or killed the child), retire `active` immediately so
        // the warm healthy child stays alive instead of triggering SIGKILL + respawn.
        let mut self_timed_out = false;
        let pre_write_reason = {
            let mut guard = lock(&state.0);
            if guard.shutdown {
                Some(KillReason::Shutdown)
            } else if let Some(active) = guard.workers[worker_idx].active.as_ref() {
                if let Some(reason) = active.kill_reason {
                    Some(reason)
                } else if active.deadline.is_some_and(|dl| Instant::now() >= dl) {
                    if guard.active_worker_by_id.get(&req_id).copied() == Some(worker_idx) {
                        guard.active_worker_by_id.remove(&req_id);
                    }
                    guard.workers[worker_idx].active.take();
                    self_timed_out = true;
                    Some(KillReason::TimedOut)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if self_timed_out {
            complete_safely(item.sink, req_id, generation, Err(err_timeout()), None);
            continue;
        }
        let exchange_res = if pre_write_reason.is_some() {
            Err(io::Error::new(io::ErrorKind::Interrupted, "preempted"))
        } else {
            let bytes = payload_bytes(&item.req.payload).expect("validated payload type");
            let proc_io = pipes.as_mut().expect("child spawned");
            write_request_frame(&mut proc_io.stdin, req_id, bytes).and_then(|()| {
                read_response_frame(&mut proc_io.stdout, req_id, config.max_frame_bytes)
            })
        };

        let (kill_reason, broken) = {
            let mut guard = lock(&state.0);
            if guard.active_worker_by_id.get(&req_id).copied() == Some(worker_idx) {
                guard.active_worker_by_id.remove(&req_id);
            }
            let reason = guard.workers[worker_idx]
                .active
                .take()
                .and_then(|a| a.kill_reason)
                .or(pre_write_reason);
            (reason, exchange_res.is_err() || reason.is_some())
        };

        if broken {
            kill_and_reap_worker(worker_idx, &state, &mut pipes);
        }

        match (kill_reason, exchange_res) {
            (Some(KillReason::Cancelled), _) => {
                let _ = catch_unwind(AssertUnwindSafe(move || drop(item)));
            }
            (Some(KillReason::TimedOut), _) => {
                complete_safely(
                    item.sink,
                    req_id,
                    generation,
                    Err(err_timeout()),
                    Some(started_at),
                );
            }
            (Some(KillReason::Shutdown), _) => {
                complete_safely(
                    item.sink,
                    req_id,
                    generation,
                    Err(err_shutdown()),
                    Some(started_at),
                );
            }
            (None, Ok(Ok(resp_bytes))) => {
                complete_safely(
                    item.sink,
                    req_id,
                    generation,
                    Ok(output(SubprocessResponse { bytes: resp_bytes })),
                    Some(started_at),
                );
            }
            (None, Ok(Err(msg))) => {
                complete_safely(
                    item.sink,
                    req_id,
                    generation,
                    Err(TaskError::new(msg).with_code("external_subprocess_error")),
                    Some(started_at),
                );
            }
            (None, Err(io_err)) => {
                complete_safely(
                    item.sink,
                    req_id,
                    generation,
                    Err(TaskError::new(format!(
                        "subprocess worker terminated unexpectedly: {io_err}"
                    ))
                    .with_code("external_subprocess_crashed")),
                    Some(started_at),
                );
            }
        }

        if broken && !config.respawn_on_kill_or_crash {
            return;
        }
    }
}

fn clear_active(state: &(Mutex<SubprocessState>, Condvar), worker_idx: usize, req_id: u64) {
    let mut guard = lock(&state.0);
    if guard.active_worker_by_id.get(&req_id).copied() == Some(worker_idx) {
        guard.active_worker_by_id.remove(&req_id);
    }
    guard.workers[worker_idx].active.take();
}

fn kill_and_reap_worker(
    worker_idx: usize,
    state: &(Mutex<SubprocessState>, Condvar),
    pipes: &mut Option<LiveProc>,
) {
    pipes.take();
    let child = lock(&state.0).workers[worker_idx].child.take();
    if let Some(mut child) = child {
        kill_child_group(&mut child);
        let _ = child.wait();
    }
}

fn complete_safely(
    sink: CompletionSink,
    request_id: u64,
    generation: u32,
    outcome: Result<shardag_graph::TaskOutputs, TaskError>,
    started_at: Option<Instant>,
) {
    let completed_at = Instant::now();
    let _ = catch_unwind(AssertUnwindSafe(move || {
        sink.complete(ExternalResult {
            request_id,
            generation,
            outcome,
            started_at,
            completed_at,
        });
    }));
}

fn write_request_frame<W: Write>(w: &mut W, request_id: u64, payload: &[u8]) -> io::Result<()> {
    let len = u32::try_from(payload.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame too large"))?;
    let mut header = [0u8; 12];
    header[0..8].copy_from_slice(&request_id.to_le_bytes());
    header[8..12].copy_from_slice(&len.to_le_bytes());
    w.write_all(&header)?;
    w.write_all(payload)?;
    w.flush()
}

fn read_response_frame<R: Read>(
    r: &mut R,
    expected_id: u64,
    max_frame_bytes: usize,
) -> io::Result<Result<Vec<u8>, String>> {
    let mut header = [0u8; 13];
    r.read_exact(&mut header)?;
    let got_id = u64::from_le_bytes(header[0..8].try_into().expect("8 bytes"));
    if got_id != expected_id {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("mismatched response id {got_id} != {expected_id}"),
        ));
    }
    let status = header[8];
    let len = u32::from_le_bytes(header[9..13].try_into().expect("4 bytes")) as usize;
    if len > max_frame_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("response frame {len} exceeds max_frame_bytes {max_frame_bytes}"),
        ));
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    match status {
        STATUS_OK => Ok(Ok(body)),
        STATUS_ERR => Ok(Err(String::from_utf8_lossy(&body).into_owned())),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid response status byte {other}"),
        )),
    }
}

/// Child-process entry loop matching [`SubprocessBackend`]'s framed stdin/stdout protocol.
///
/// Returns `Ok(())` cleanly when the parent closes stdin at a frame boundary.
pub fn run_subprocess_worker_loop<F>(handler: F) -> io::Result<()>
where
    F: FnMut(&[u8]) -> Result<Vec<u8>, String>,
{
    run_subprocess_worker_loop_with_limit(DEFAULT_MAX_FRAME_BYTES, handler)
}

/// Like [`run_subprocess_worker_loop`], with an explicit maximum accepted frame size.
pub fn run_subprocess_worker_loop_with_limit<F>(
    max_frame_bytes: usize,
    mut handler: F,
) -> io::Result<()>
where
    F: FnMut(&[u8]) -> Result<Vec<u8>, String>,
{
    if max_frame_bytes == 0 || max_frame_bytes > MAX_FRAME_LIMIT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("max_frame_bytes must be within 1..={MAX_FRAME_LIMIT}"),
        ));
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());
    let mut header = [0u8; 12];
    let mut req = Vec::new();
    loop {
        match reader.read(&mut header[..1]) {
            Ok(0) => return Ok(()),
            Ok(_) => reader.read_exact(&mut header[1..])?,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
        let request_id = u64::from_le_bytes(header[0..8].try_into().expect("8 bytes"));
        let len = u32::from_le_bytes(header[8..12].try_into().expect("4 bytes")) as usize;
        if len > max_frame_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "request frame exceeds worker limit",
            ));
        }
        req.resize(len, 0);
        reader.read_exact(&mut req)?;
        let res = catch_unwind(AssertUnwindSafe(|| handler(&req)))
            .unwrap_or_else(|_| Err("subprocess worker handler panicked".to_string()));
        let (status, body) = match res {
            Ok(bytes) => (STATUS_OK, bytes),
            Err(msg) => (STATUS_ERR, msg.into_bytes()),
        };
        if body.len() > max_frame_bytes || body.len() > u32::MAX as usize {
            let err_msg = format!(
                "response frame {} exceeds max_frame_bytes {max_frame_bytes}",
                body.len()
            );
            let err_bytes = truncate_utf8(&err_msg, max_frame_bytes);
            write_response_frame(&mut writer, request_id, STATUS_ERR, err_bytes)?;
            continue;
        }
        write_response_frame(&mut writer, request_id, status, &body)?;
    }
}

#[cold]
#[inline(never)]
fn err_timeout() -> TaskError {
    TaskError::new("subprocess task timed out").with_code("external_timeout")
}

#[cold]
#[inline(never)]
fn err_shutdown() -> TaskError {
    TaskError::new("subprocess backend shut down").with_code("external_shutdown")
}

#[cold]
#[inline(never)]
fn err_dead_pool() -> TaskError {
    TaskError::new("subprocess backend has no live worker threads")
        .with_code("external_subprocess_dead")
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
