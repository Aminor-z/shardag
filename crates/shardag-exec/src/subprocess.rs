//! Optional OS-subprocess [`ExternalBackend`] with full-duplex multiplexing,
//! cooperative cancellation, and hard preemption (`SIGKILL`).
//!
//! Pure-`std` in-process Rust threads cannot be safely terminated mid-instruction
//! without risking undefined behavior or leaked locks. When a workload must
//! enforce hard deadlines or cancellations on arbitrary user closures (including
//! tight loops with no cooperative checkpoints), run the workload in an isolated
//! worker process driven by [`run_subprocess_worker_loop`] (sequential) or
//! [`run_subprocess_multiplexed_worker_loop`] (concurrent per child) and submit
//! requests through [`SubprocessBackend`].
//!
//! Wire protocol (full-duplex, little-endian framing):
//! - Parent → Child stdin: `[u8 kind][u64 wire_id][u32 len][payload]`
//!   - `kind == 0` (`TAG_REQ`): request frame carrying `len` payload bytes.
//!   - `kind == 1` (`TAG_CANCEL`): cooperative cancel frame (`len` must be `0`).
//! - Child → Parent stdout: `[u64 wire_id][u8 status][u32 len][bytes]`
//!   where `status == 0` carries the response payload and `status == 1` carries
//!   a UTF-8 error message. Responses may arrive out of order.
//! - Each dispatched request gets a strictly monotonic internal `wire_id` on
//!   the pipe so cancelling and immediately reusing a caller `request_id` can
//!   never collide with a late response from the prior call.
//! - On Unix, each child runs in its own process group (`process_group(0)`) so
//!   hard kill (`cancel_grace` expiry, `cancel_grace == Duration::ZERO`, or
//!   `shutdown`) terminates the entire group (including grandchildren inheriting
//!   stdout/stdin). On non-Unix targets, only the direct child PID is killed via
//!   `Child::kill()`.

use std::collections::{HashMap, VecDeque};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use shardag_graph::{DeviceClass, ExternalPayload, TaskError, TaskId, output};

use crate::hetero::{
    CompletionSink, ExternalBackend, ExternalResult, ExternalSubmission, next_external_request_id,
};

const DEFAULT_MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_QUEUE_CAPACITY: usize = 64;
const DEFAULT_MAX_INFLIGHT_PER_PROCESS: usize = 1;
const DEFAULT_CANCEL_GRACE: Duration = Duration::from_millis(50);

const TAG_REQ: u8 = 0;
const TAG_CANCEL: u8 = 1;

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
    /// Maximum concurrent in-flight requests multiplexed onto a single child process.
    ///
    /// Defaults to `1` (matching sequential [`run_subprocess_worker_loop`]).
    /// When pairing with [`run_subprocess_multiplexed_worker_loop`], set this
    /// to at most the child's `concurrency` so cooperative `TAG_CANCEL` frames
    /// are never stalled behind a saturated child reader queue.
    pub max_inflight_per_process: usize,
    /// Grace window after sending cooperative `TAG_CANCEL` before escalating to
    /// hard kill (`killpg(..., SIGKILL)` on Unix, `Child::kill()` elsewhere).
    ///
    /// `Duration::ZERO` skips cooperative cancel and hard-kills immediately.
    /// Values large enough to overflow `Instant::now().checked_add(grace)`
    /// (such as `Duration::MAX`) disable automatic hard-kill escalation and
    /// wait cooperatively until the child responds or `shutdown()` runs.
    pub cancel_grace: Duration,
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
            max_inflight_per_process: DEFAULT_MAX_INFLIGHT_PER_PROCESS,
            cancel_grace: DEFAULT_CANCEL_GRACE,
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

    pub fn with_max_inflight_per_process(mut self, max_inflight: usize) -> Self {
        self.max_inflight_per_process = max_inflight;
        self
    }

    pub fn with_cancel_grace(mut self, cancel_grace: Duration) -> Self {
        self.cancel_grace = cancel_grace;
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

struct InFlightEntry {
    request_id: u64,
    generation: u32,
    deadline: Option<Instant>,
    sink: CompletionSink,
    started_at: Instant,
    /// False only while `spawn_child` is running with no live child/reader yet.
    send_started: bool,
    cancel_sent: bool,
    kill_reason: Option<KillReason>,
    grace_deadline: Option<Instant>,
}

struct WorkerProc {
    child: Option<Child>,
    child_epoch: u64,
    broken: bool,
    last_error: Option<String>,
    pending_cancels: VecDeque<u64>,
    in_flight: HashMap<u64, InFlightEntry>,
}

struct QueuedSubprocessReq {
    req: ExternalSubmission,
    sink: CompletionSink,
}

struct SubprocessState {
    config: Arc<SubprocessConfig>,
    next_seq: u64,
    next_wire_id: u64,
    next_child_epoch: u64,
    /// FIFO queue of monotonic sequence tokens (compacted on cancellation churn).
    queue: VecDeque<u64>,
    /// Live queued payloads keyed by monotonic `seq`.
    queued: HashMap<u64, QueuedSubprocessReq>,
    /// Maps live queued `request_id` to its `seq`.
    queued_id_to_seq: HashMap<u64, u64>,
    /// Maps live active `request_id` to `(worker_idx, wire_id)`.
    /// Entries are removed immediately upon `cancel()` so callers may reuse
    /// `request_id` safely while a cancelled `wire_id` drains on the pipe.
    active_by_id: HashMap<u64, (usize, u64)>,
    workers: Vec<WorkerProc>,
    in_flight_total: usize,
    queued_count: usize,
    deadlined_queued: usize,
    /// Conservative lower bound on queued deadlines; `None` when unknown or empty.
    earliest_queued_dl: Option<Instant>,
    reaper_sleeping: bool,
    reaper_next_wake: Option<Instant>,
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

fn write_request_frame<W: Write>(w: &mut W, wire_id: u64, payload: &[u8]) -> io::Result<()> {
    let len = u32::try_from(payload.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame too large"))?;
    let mut header = [0u8; 13];
    header[0] = TAG_REQ;
    header[1..9].copy_from_slice(&wire_id.to_le_bytes());
    header[9..13].copy_from_slice(&len.to_le_bytes());
    w.write_all(&header)?;
    w.write_all(payload)?;
    w.flush()
}

fn write_cancel_frame<W: Write>(w: &mut W, wire_id: u64) -> io::Result<()> {
    let mut header = [0u8; 13];
    header[0] = TAG_CANCEL;
    header[1..9].copy_from_slice(&wire_id.to_le_bytes());
    header[9..13].copy_from_slice(&0u32.to_le_bytes());
    w.write_all(&header)?;
    w.flush()
}

fn read_child_frame_header<R: Read>(r: &mut R) -> io::Result<Option<(u8, u64, usize)>> {
    let mut header = [0u8; 13];
    loop {
        match r.read(&mut header[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => {
                r.read_exact(&mut header[1..])?;
                let kind = header[0];
                let wire_id = u64::from_le_bytes(header[1..9].try_into().expect("8 bytes"));
                let len = u32::from_le_bytes(header[9..13].try_into().expect("4 bytes")) as usize;
                return Ok(Some((kind, wire_id, len)));
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
}

fn write_response_frame<W: Write>(
    w: &mut W,
    wire_id: u64,
    status: u8,
    body: &[u8],
) -> io::Result<()> {
    let resp_len = u32::try_from(body.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "response too large"))?;
    let mut out_hdr = [0u8; 13];
    out_hdr[0..8].copy_from_slice(&wire_id.to_le_bytes());
    out_hdr[8] = status;
    out_hdr[9..13].copy_from_slice(&resp_len.to_le_bytes());
    w.write_all(&out_hdr)?;
    w.write_all(body)?;
    w.flush()
}

fn read_response_frame_any<R: Read>(
    r: &mut R,
    max_frame_bytes: usize,
) -> io::Result<(u64, Result<Vec<u8>, String>)> {
    let mut header = [0u8; 13];
    r.read_exact(&mut header)?;
    let wire_id = u64::from_le_bytes(header[0..8].try_into().expect("8 bytes"));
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
        STATUS_OK => Ok((wire_id, Ok(body))),
        STATUS_ERR => Ok((wire_id, Err(String::from_utf8_lossy(&body).into_owned()))),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid response status byte {other}"),
        )),
    }
}

#[inline]
fn notify_workers(state: &(Mutex<SubprocessState>, Condvar), workers_count: usize) {
    if workers_count == 1 {
        state.1.notify_one();
    } else {
        state.1.notify_all();
    }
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

fn drain_worker_in_flight(
    guard: &mut SubprocessState,
    worker_idx: usize,
) -> Vec<(u64, InFlightEntry)> {
    let worker = &mut guard.workers[worker_idx];
    let mut drained = Vec::with_capacity(worker.in_flight.len());
    for (wire_id, entry) in worker.in_flight.drain() {
        if guard.active_by_id.get(&entry.request_id).copied() == Some((worker_idx, wire_id)) {
            guard.active_by_id.remove(&entry.request_id);
        }
        drained.push((wire_id, entry));
    }
    guard.in_flight_total = guard.in_flight_total.saturating_sub(drained.len());
    worker.pending_cancels.clear();
    drained
}

#[inline]
fn should_wake_reaper(guard: &mut SubprocessState, deadline: Instant) -> bool {
    if !guard.reaper_sleeping {
        return false;
    }
    match guard.reaper_next_wake {
        None => {
            guard.reaper_next_wake = Some(deadline);
            true
        }
        Some(prev) if deadline < prev => {
            guard.reaper_next_wake = Some(deadline);
            true
        }
        Some(_) => false,
    }
}

fn fail_drained_entries(drained: Vec<(u64, InFlightEntry)>, reason_msg: &str) {
    for (_, entry) in drained {
        let started_at = entry.send_started.then_some(entry.started_at);
        match entry.kill_reason {
            Some(KillReason::Cancelled) => {
                let _ = catch_unwind(AssertUnwindSafe(move || drop(entry)));
            }
            Some(KillReason::TimedOut) => {
                complete_safely(
                    entry.sink,
                    entry.request_id,
                    entry.generation,
                    Err(err_timeout()),
                    started_at,
                );
            }
            Some(KillReason::Shutdown) => {
                complete_safely(
                    entry.sink,
                    entry.request_id,
                    entry.generation,
                    Err(err_shutdown()),
                    started_at,
                );
            }
            None => {
                complete_safely(
                    entry.sink,
                    entry.request_id,
                    entry.generation,
                    Err(TaskError::new(format!(
                        "subprocess worker terminated unexpectedly: {reason_msg}"
                    ))
                    .with_code("external_subprocess_crashed")),
                    started_at,
                );
            }
        }
    }
}

/// Killable OS-process pool implementing [`ExternalBackend`] over a full-duplex
/// multiplexed framed protocol.
///
/// Active requests exceeding their deadline or cancelled via
/// [`ExternalBackend::cancel`] first receive a cooperative `TAG_CANCEL(wire_id)`
/// frame when `cancel_grace > Duration::ZERO`; if the request does not complete
/// before `cancel_grace` elapses (or immediately when
/// `cancel_grace == Duration::ZERO`, or on [`ExternalBackend::shutdown`]), the
/// child process group is terminated (`killpg(..., SIGKILL)` on Unix,
/// `Child::kill()` elsewhere), preempting even tight CPU loops with no
/// cooperative checkpoints.
pub struct SubprocessBackend {
    state: Arc<(Mutex<SubprocessState>, Condvar)>,
    reaper_cv: Arc<Condvar>,
    workers_count: usize,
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
        if config.max_inflight_per_process == 0 {
            return Err("SubprocessBackend requires max_inflight_per_process >= 1".to_string());
        }
        let workers_count = config.workers;
        let workers = (0..workers_count)
            .map(|_| WorkerProc {
                child: None,
                child_epoch: 0,
                broken: false,
                last_error: None,
                pending_cancels: VecDeque::new(),
                in_flight: HashMap::new(),
            })
            .collect();
        let state = Arc::new((
            Mutex::new(SubprocessState {
                config: Arc::new(config),
                next_seq: 1,
                next_wire_id: 1,
                next_child_epoch: 1,
                queue: VecDeque::new(),
                queued: HashMap::new(),
                queued_id_to_seq: HashMap::new(),
                active_by_id: HashMap::new(),
                workers,
                in_flight_total: 0,
                queued_count: 0,
                deadlined_queued: 0,
                earliest_queued_dl: None,
                reaper_sleeping: false,
                reaper_next_wake: None,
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
            workers_count,
            handles: Mutex::new(handles),
        })
    }

    /// Direct non-DAG convenience call sending raw bytes and enforcing `timeout`
    /// via cooperative cancel + OS-level kill fallback (`killpg(..., SIGKILL)` on Unix).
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
        guard.queued_count + guard.in_flight_total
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
        let mut wake_reaper = false;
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
                let ts = now.unwrap_or_else(Instant::now);
                if guard.deadlined_queued > 0 && guard.earliest_queued_dl.is_some_and(|dl| ts >= dl)
                {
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
            if guard.queued_id_to_seq.contains_key(&id) || guard.active_by_id.contains_key(&id) {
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
                wake_reaper = should_wake_reaper(&mut guard, dl);
            }
            guard.queue.push_back(seq);
            guard.queued_id_to_seq.insert(id, seq);
            guard.queued.insert(seq, QueuedSubprocessReq { req, sink });
        }
        // Wake worker(s) (and reaper when an earlier deadline arrived) BEFORE completing evicted sinks.
        notify_workers(&self.state, self.workers_count);
        if wake_reaper {
            self.reaper_cv.notify_one();
        }
        complete_evicted_subproc_timeouts(evicted);
        Ok(())
    }

    #[cold]
    fn cancel(&self, request_id: u64) {
        let mut wake_worker = false;
        let mut wake_reaper = false;
        let dropped_queued: Option<QueuedSubprocessReq>;
        let dropped_unstarted: Option<InFlightEntry>;
        {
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
                dropped_queued = entry;
                dropped_unstarted = None;
            } else if let Some(&(worker_idx, wire_id)) = guard.active_by_id.get(&request_id) {
                dropped_queued = None;
                let cancel_grace = guard.config.cancel_grace;
                let unstarted = guard.workers[worker_idx]
                    .in_flight
                    .get(&wire_id)
                    .is_some_and(|e| !e.send_started && e.request_id == request_id);
                if unstarted {
                    dropped_unstarted = remove_in_flight_entry(&mut guard, worker_idx, wire_id);
                } else {
                    dropped_unstarted = None;
                    guard.active_by_id.remove(&request_id);
                    let mut new_grace_dl = None;
                    let worker = &mut guard.workers[worker_idx];
                    if let Some(entry) = worker.in_flight.get_mut(&wire_id)
                        && entry.request_id == request_id
                    {
                        if entry.kill_reason.is_none() {
                            entry.kill_reason = Some(KillReason::Cancelled);
                        }
                        if cancel_grace.is_zero() {
                            worker.broken = true;
                            if let Some(child) = worker.child.as_mut() {
                                kill_child_group(child);
                            }
                            wake_worker = true;
                        } else if !entry.cancel_sent {
                            entry.cancel_sent = true;
                            let now = Instant::now();
                            let gdl = now.checked_add(cancel_grace);
                            entry.grace_deadline = gdl;
                            worker.pending_cancels.push_back(wire_id);
                            wake_worker = true;
                            new_grace_dl = gdl;
                        }
                    }
                    if let Some(gdl) = new_grace_dl {
                        wake_reaper = should_wake_reaper(&mut guard, gdl);
                    }
                }
            } else {
                dropped_queued = None;
                dropped_unstarted = None;
            }
        }
        if wake_worker {
            notify_workers(&self.state, self.workers_count);
        }
        if wake_reaper {
            self.reaper_cv.notify_one();
        }
        if let Some(entry) = dropped_queued {
            let _ = catch_unwind(AssertUnwindSafe(move || drop(entry)));
        }
        if let Some(entry) = dropped_unstarted {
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
            worker.broken = true;
            for entry in worker.in_flight.values_mut() {
                if entry.kill_reason.is_none() {
                    entry.kill_reason = Some(KillReason::Shutdown);
                }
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
    let mut unstarted_timeouts = Vec::new();
    loop {
        if guard.shutdown || guard.live_workers == 0 {
            return;
        }
        let now = Instant::now();
        let cancel_grace = guard.config.cancel_grace;
        let workers_count = guard.workers.len();
        let mut earliest: Option<Instant> = None;
        let mut wake_workers = false;
        let mut to_remove_unstarted: Vec<(usize, u64)> = Vec::new();

        for (worker_idx, worker) in guard.workers.iter_mut().enumerate() {
            let mut kill_this_worker = false;
            if !worker.broken {
                for (&wire_id, entry) in &mut worker.in_flight {
                    if let Some(gdl) = entry.grace_deadline {
                        if now >= gdl {
                            kill_this_worker = true;
                            continue;
                        }
                        earliest = Some(earliest.map_or(gdl, |e| e.min(gdl)));
                        continue;
                    }
                    if let Some(dl) = entry.deadline
                        && entry.kill_reason.is_none()
                    {
                        if now >= dl {
                            if !entry.send_started {
                                to_remove_unstarted.push((worker_idx, wire_id));
                            } else if cancel_grace.is_zero() || kill_this_worker {
                                entry.kill_reason = Some(KillReason::TimedOut);
                                kill_this_worker = true;
                            } else {
                                entry.kill_reason = Some(KillReason::TimedOut);
                                if !entry.cancel_sent {
                                    entry.cancel_sent = true;
                                    let gdl = now.checked_add(cancel_grace);
                                    entry.grace_deadline = gdl;
                                    worker.pending_cancels.push_back(wire_id);
                                    wake_workers = true;
                                    if let Some(gdl) = gdl {
                                        earliest = Some(earliest.map_or(gdl, |e| e.min(gdl)));
                                    }
                                }
                            }
                        } else {
                            earliest = Some(earliest.map_or(dl, |e| e.min(dl)));
                        }
                    }
                }
            }
            if kill_this_worker {
                worker.broken = true;
                if let Some(child) = worker.child.as_mut() {
                    kill_child_group(child);
                }
                wake_workers = true;
            }
        }

        for (worker_idx, wire_id) in to_remove_unstarted {
            if let Some(entry) = remove_in_flight_entry(&mut guard, worker_idx, wire_id) {
                unstarted_timeouts.push(entry);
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

        if wake_workers {
            notify_workers(&state, workers_count);
        }

        if !evicted.is_empty() || !unstarted_timeouts.is_empty() {
            let batch_q = std::mem::take(&mut evicted);
            let batch_u = std::mem::take(&mut unstarted_timeouts);
            drop(guard);
            complete_evicted_subproc_timeouts(batch_q);
            for entry in batch_u {
                complete_safely(
                    entry.sink,
                    entry.request_id,
                    entry.generation,
                    Err(err_timeout()),
                    None,
                );
            }
            guard = lock(&state.0);
            continue;
        }
        guard.reaper_sleeping = true;
        guard.reaper_next_wake = earliest;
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
        guard.reaper_sleeping = false;
        guard.reaper_next_wake = None;
    }
}

struct LiveProc {
    stdin: BufWriter<ChildStdin>,
    reader: Option<JoinHandle<()>>,
}

fn spawn_child_pipes(
    config: &SubprocessConfig,
) -> io::Result<(Child, BufWriter<ChildStdin>, BufReader<ChildStdout>)> {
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
    Ok((child, BufWriter::new(stdin), BufReader::new(stdout)))
}

struct ReaderExitGuard {
    worker_idx: usize,
    epoch: u64,
    state: Arc<(Mutex<SubprocessState>, Condvar)>,
    reaper_cv: Arc<Condvar>,
    reason: String,
    clean: bool,
}

impl Drop for ReaderExitGuard {
    fn drop(&mut self) {
        let (drained, reason, workers_count) = {
            let mut guard = lock(&self.state.0);
            let wc = guard.workers.len();
            if guard.workers[self.worker_idx].child_epoch != self.epoch {
                return;
            }
            guard.workers[self.worker_idx].broken = true;
            if !self.clean {
                guard.workers[self.worker_idx]
                    .last_error
                    .get_or_insert_with(|| self.reason.clone());
            }
            let reason = guard.workers[self.worker_idx].last_error.take();
            let drained = drain_worker_in_flight(&mut guard, self.worker_idx);
            (drained, reason, wc)
        };
        notify_workers(&self.state, workers_count);
        self.reaper_cv.notify_all();
        fail_drained_entries(drained, reason.as_deref().unwrap_or(&self.reason));
    }
}

fn subprocess_reader_loop(
    worker_idx: usize,
    epoch: u64,
    mut stdout: BufReader<ChildStdout>,
    max_frame_bytes: usize,
    state: Arc<(Mutex<SubprocessState>, Condvar)>,
    reaper_cv: Arc<Condvar>,
) {
    let mut exit_guard = ReaderExitGuard {
        worker_idx,
        epoch,
        state: Arc::clone(&state),
        reaper_cv,
        reason: "reader exited unexpectedly".to_string(),
        clean: false,
    };

    loop {
        match read_response_frame_any(&mut stdout, max_frame_bytes) {
            Ok((wire_id, payload_res)) => {
                let (entry_opt, wake_worker, workers_count) = {
                    let mut guard = lock(&state.0);
                    let wc = guard.workers.len();
                    let max_inflight = guard.config.max_inflight_per_process;
                    if guard.workers[worker_idx].child_epoch != epoch {
                        exit_guard.clean = true;
                        return;
                    }
                    let was_full = guard.workers[worker_idx].in_flight.len() >= max_inflight;
                    let entry = remove_in_flight_entry(&mut guard, worker_idx, wire_id);
                    let wake = was_full && !guard.queue.is_empty();
                    (entry, wake, wc)
                };
                if wake_worker {
                    notify_workers(&state, workers_count);
                }
                let Some(entry) = entry_opt else {
                    exit_guard.reason = format!("unexpected response wire_id {wire_id}");
                    return;
                };
                match (entry.kill_reason, payload_res) {
                    (Some(KillReason::Cancelled), _) => {
                        let _ = catch_unwind(AssertUnwindSafe(move || drop(entry)));
                    }
                    (Some(KillReason::TimedOut), _) => {
                        complete_safely(
                            entry.sink,
                            entry.request_id,
                            entry.generation,
                            Err(err_timeout()),
                            Some(entry.started_at),
                        );
                    }
                    (Some(KillReason::Shutdown), _) => {
                        complete_safely(
                            entry.sink,
                            entry.request_id,
                            entry.generation,
                            Err(err_shutdown()),
                            Some(entry.started_at),
                        );
                    }
                    (None, Ok(resp_bytes)) => {
                        complete_safely(
                            entry.sink,
                            entry.request_id,
                            entry.generation,
                            Ok(output(SubprocessResponse { bytes: resp_bytes })),
                            Some(entry.started_at),
                        );
                    }
                    (None, Err(msg)) => {
                        complete_safely(
                            entry.sink,
                            entry.request_id,
                            entry.generation,
                            Err(TaskError::new(msg).with_code("external_subprocess_error")),
                            Some(entry.started_at),
                        );
                    }
                }
            }
            Err(io_err) => {
                exit_guard.reason = io_err.to_string();
                return;
            }
        }
    }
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

fn pop_next_queued(guard: &mut SubprocessState) -> Option<QueuedSubprocessReq> {
    while let Some(seq) = guard.queue.pop_front() {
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
            return Some(item);
        }
    }
    None
}

enum WorkerAction {
    Shutdown,
    ReapBroken,
    SendCancel(u64),
    ExpiredBeforeSend(QueuedSubprocessReq),
    SendOnWarm {
        wire_id: u64,
        payload: ExternalPayload,
    },
    SpawnAndSend {
        wire_id: u64,
        req: ExternalSubmission,
    },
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
        let action = {
            let mut guard = lock(&state.0);
            let cfg = config_cache.get_or_insert_with(|| Arc::clone(&guard.config));
            let max_inflight = cfg.max_inflight_per_process;
            loop {
                if guard.shutdown {
                    break WorkerAction::Shutdown;
                }
                if guard.workers[worker_idx].broken {
                    break WorkerAction::ReapBroken;
                }
                if let Some(cancel_wire_id) = guard.workers[worker_idx].pending_cancels.pop_front()
                {
                    if guard.workers[worker_idx]
                        .in_flight
                        .contains_key(&cancel_wire_id)
                        && pipes.is_some()
                    {
                        break WorkerAction::SendCancel(cancel_wire_id);
                    }
                    continue;
                }
                if guard.workers[worker_idx].in_flight.len() < max_inflight
                    && let Some(item) = pop_next_queued(&mut guard)
                {
                    // Check deadline BEFORE registering `in_flight` so an already-expired
                    // queued item can never disturb or kill a healthy warm child process.
                    let now = Instant::now();
                    if item.req.deadline.is_some_and(|dl| now >= dl) {
                        break WorkerAction::ExpiredBeforeSend(item);
                    }
                    let wire_id = guard.next_wire_id;
                    guard.next_wire_id = guard.next_wire_id.wrapping_add(1).max(1);
                    let req_id = item.req.request_id;
                    let started_at = now;
                    let send_started = pipes.is_some();
                    let payload = if send_started {
                        Some(Arc::clone(&item.req.payload))
                    } else {
                        None
                    };
                    guard.active_by_id.insert(req_id, (worker_idx, wire_id));
                    guard.in_flight_total += 1;
                    guard.workers[worker_idx].in_flight.insert(
                        wire_id,
                        InFlightEntry {
                            request_id: req_id,
                            generation: item.req.generation,
                            deadline: item.req.deadline,
                            sink: item.sink,
                            started_at,
                            send_started,
                            cancel_sent: false,
                            kill_reason: None,
                            grace_deadline: None,
                        },
                    );
                    if let Some(payload) = payload {
                        break WorkerAction::SendOnWarm { wire_id, payload };
                    }
                    break WorkerAction::SpawnAndSend {
                        wire_id,
                        req: item.req,
                    };
                }
                guard = state.1.wait(guard).unwrap_or_else(recover_poisoned);
            }
        };

        let config = config_cache.as_ref().expect("config cached");
        match action {
            WorkerAction::Shutdown => {
                kill_and_reap_worker(worker_idx, &state, &mut pipes, "backend shut down");
                return;
            }
            WorkerAction::ReapBroken => {
                kill_and_reap_worker(worker_idx, &state, &mut pipes, "child terminated");
                if !config.respawn_on_kill_or_crash {
                    return;
                }
            }
            WorkerAction::ExpiredBeforeSend(expired_item) => {
                complete_safely(
                    expired_item.sink,
                    expired_item.req.request_id,
                    expired_item.req.generation,
                    Err(err_timeout()),
                    None,
                );
            }
            WorkerAction::SendCancel(cancel_wire_id) => {
                let res = if let Some(proc_io) = pipes.as_mut() {
                    write_cancel_frame(&mut proc_io.stdin, cancel_wire_id)
                } else {
                    Ok(())
                };
                if let Err(io_err) = res {
                    let msg = io_err.to_string();
                    {
                        let mut guard = lock(&state.0);
                        guard.workers[worker_idx].broken = true;
                        guard.workers[worker_idx]
                            .last_error
                            .get_or_insert_with(|| msg.clone());
                    }
                    kill_and_reap_worker(worker_idx, &state, &mut pipes, &msg);
                    if !config.respawn_on_kill_or_crash {
                        return;
                    }
                }
            }
            WorkerAction::SendOnWarm { wire_id, payload } => {
                let bytes = payload_bytes(&payload).expect("validated payload type");
                let proc_io = pipes.as_mut().expect("warm child present");
                if let Err(io_err) = write_request_frame(&mut proc_io.stdin, wire_id, bytes) {
                    let msg = io_err.to_string();
                    {
                        let mut guard = lock(&state.0);
                        guard.workers[worker_idx].broken = true;
                        guard.workers[worker_idx]
                            .last_error
                            .get_or_insert_with(|| msg.clone());
                    }
                    kill_and_reap_worker(worker_idx, &state, &mut pipes, &msg);
                    if !config.respawn_on_kill_or_crash {
                        return;
                    }
                }
            }
            WorkerAction::SpawnAndSend { wire_id, req } => {
                let (mut child, stdin, stdout) = match spawn_child_pipes(config) {
                    Ok(spawned) => spawned,
                    Err(err) => {
                        let entry_opt = {
                            let mut guard = lock(&state.0);
                            remove_in_flight_entry(&mut guard, worker_idx, wire_id)
                        };
                        if let Some(entry) = entry_opt {
                            match entry.kill_reason {
                                Some(KillReason::Cancelled) => {
                                    let _ = catch_unwind(AssertUnwindSafe(move || drop(entry)));
                                }
                                Some(KillReason::TimedOut) => {
                                    complete_safely(
                                        entry.sink,
                                        entry.request_id,
                                        entry.generation,
                                        Err(err_timeout()),
                                        None,
                                    );
                                }
                                Some(KillReason::Shutdown) => {
                                    complete_safely(
                                        entry.sink,
                                        entry.request_id,
                                        entry.generation,
                                        Err(err_shutdown()),
                                        None,
                                    );
                                }
                                None => {
                                    complete_safely(
                                        entry.sink,
                                        entry.request_id,
                                        entry.generation,
                                        Err(TaskError::new(format!(
                                            "failed to spawn subprocess worker: {err}"
                                        ))
                                        .with_code("external_subprocess_spawn_failed")),
                                        None,
                                    );
                                }
                            }
                        }
                        if !config.respawn_on_kill_or_crash {
                            return;
                        }
                        continue;
                    }
                };

                let epoch = {
                    let mut guard = lock(&state.0);
                    if guard.shutdown {
                        let drained = drain_worker_in_flight(&mut guard, worker_idx);
                        drop(guard);
                        drop(stdin);
                        drop(stdout);
                        kill_child_group(&mut child);
                        let _ = child.wait();
                        fail_drained_entries(drained, "backend shut down");
                        return;
                    }
                    let epoch = guard.next_child_epoch;
                    guard.next_child_epoch = guard.next_child_epoch.wrapping_add(1).max(1);
                    let worker = &mut guard.workers[worker_idx];
                    worker.child_epoch = epoch;
                    worker.child = Some(child);
                    worker.broken = false;
                    worker.last_error = None;
                    worker.pending_cancels.clear();
                    epoch
                };

                let reader_state = Arc::clone(&state);
                let reader_reaper_cv = Arc::clone(&reaper_cv);
                let max_frame = config.max_frame_bytes;
                let reader_handle = match thread::Builder::new()
                    .name(format!("shardag-subproc-reader-{worker_idx}"))
                    .spawn(move || {
                        subprocess_reader_loop(
                            worker_idx,
                            epoch,
                            stdout,
                            max_frame,
                            reader_state,
                            reader_reaper_cv,
                        );
                    }) {
                    Ok(h) => h,
                    Err(err) => {
                        let (child_opt, drained) = {
                            let mut guard = lock(&state.0);
                            let c = guard.workers[worker_idx].child.take();
                            guard.workers[worker_idx].child_epoch = 0;
                            guard.workers[worker_idx].broken = false;
                            let drained = drain_worker_in_flight(&mut guard, worker_idx);
                            (c, drained)
                        };
                        drop(stdin);
                        if let Some(mut child) = child_opt {
                            kill_child_group(&mut child);
                            let _ = child.wait();
                        }
                        for (_, entry) in drained {
                            match entry.kill_reason {
                                Some(KillReason::Cancelled) => {
                                    let _ = catch_unwind(AssertUnwindSafe(move || drop(entry)));
                                }
                                Some(KillReason::TimedOut) => {
                                    complete_safely(
                                        entry.sink,
                                        entry.request_id,
                                        entry.generation,
                                        Err(err_timeout()),
                                        None,
                                    );
                                }
                                Some(KillReason::Shutdown) => {
                                    complete_safely(
                                        entry.sink,
                                        entry.request_id,
                                        entry.generation,
                                        Err(err_shutdown()),
                                        None,
                                    );
                                }
                                None => {
                                    complete_safely(
                                        entry.sink,
                                        entry.request_id,
                                        entry.generation,
                                        Err(TaskError::new(format!(
                                            "failed to spawn subprocess reader thread: {err}"
                                        ))
                                        .with_code("external_subprocess_spawn_failed")),
                                        None,
                                    );
                                }
                            }
                        }
                        if !config.respawn_on_kill_or_crash {
                            return;
                        }
                        continue;
                    }
                };

                pipes = Some(LiveProc {
                    stdin,
                    reader: Some(reader_handle),
                });

                // Re-check whether this request was cancelled/expired while spawning
                // before emitting any bytes onto the fresh healthy child.
                let pre_write = {
                    let mut guard = lock(&state.0);
                    if guard.shutdown || guard.workers[worker_idx].broken {
                        None
                    } else if let Some(entry) =
                        guard.workers[worker_idx].in_flight.get_mut(&wire_id)
                    {
                        if entry.kill_reason.is_some() {
                            Some(Err(remove_in_flight_entry(&mut guard, worker_idx, wire_id)
                                .expect("entry present")))
                        } else if entry.deadline.is_some_and(|dl| Instant::now() >= dl) {
                            let mut expired =
                                remove_in_flight_entry(&mut guard, worker_idx, wire_id)
                                    .expect("entry present");
                            expired.kill_reason = Some(KillReason::TimedOut);
                            Some(Err(expired))
                        } else {
                            entry.send_started = true;
                            Some(Ok(()))
                        }
                    } else {
                        // Already cancelled or expired and removed while spawning.
                        None
                    }
                };
                match pre_write {
                    None => continue,
                    Some(Err(entry)) => {
                        match entry.kill_reason {
                            Some(KillReason::Cancelled) => {
                                let _ = catch_unwind(AssertUnwindSafe(move || drop(entry)));
                            }
                            Some(KillReason::TimedOut) => {
                                complete_safely(
                                    entry.sink,
                                    entry.request_id,
                                    entry.generation,
                                    Err(err_timeout()),
                                    None,
                                );
                            }
                            Some(KillReason::Shutdown) => {
                                complete_safely(
                                    entry.sink,
                                    entry.request_id,
                                    entry.generation,
                                    Err(err_shutdown()),
                                    None,
                                );
                            }
                            None => {}
                        }
                        continue;
                    }
                    Some(Ok(())) => {
                        let bytes = payload_bytes(&req.payload).expect("validated payload type");
                        let proc_io = pipes.as_mut().expect("child spawned");
                        if let Err(io_err) = write_request_frame(&mut proc_io.stdin, wire_id, bytes)
                        {
                            let msg = io_err.to_string();
                            {
                                let mut guard = lock(&state.0);
                                guard.workers[worker_idx].broken = true;
                                guard.workers[worker_idx]
                                    .last_error
                                    .get_or_insert_with(|| msg.clone());
                            }
                            kill_and_reap_worker(worker_idx, &state, &mut pipes, &msg);
                            if !config.respawn_on_kill_or_crash {
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn remove_in_flight_entry(
    guard: &mut SubprocessState,
    worker_idx: usize,
    wire_id: u64,
) -> Option<InFlightEntry> {
    let entry = guard.workers[worker_idx].in_flight.remove(&wire_id)?;
    guard.in_flight_total = guard.in_flight_total.saturating_sub(1);
    if guard.active_by_id.get(&entry.request_id).copied() == Some((worker_idx, wire_id)) {
        guard.active_by_id.remove(&entry.request_id);
    }
    Some(entry)
}

fn kill_and_reap_worker(
    worker_idx: usize,
    state: &(Mutex<SubprocessState>, Condvar),
    pipes: &mut Option<LiveProc>,
    fallback_reason: &str,
) {
    let reader = pipes.take().and_then(|mut live| live.reader.take());
    let child = {
        let mut guard = lock(&state.0);
        guard.workers[worker_idx].broken = true;
        guard.workers[worker_idx].child.take()
    };
    if let Some(mut child) = child {
        kill_child_group(&mut child);
        if let Some(handle) = reader {
            let _ = handle.join();
        }
        let _ = child.wait();
    } else if let Some(handle) = reader {
        let _ = handle.join();
    }
    let (drained, reason) = {
        let mut guard = lock(&state.0);
        let drained = drain_worker_in_flight(&mut guard, worker_idx);
        let worker = &mut guard.workers[worker_idx];
        let reason = worker
            .last_error
            .take()
            .unwrap_or_else(|| fallback_reason.to_string());
        worker.child_epoch = 0;
        worker.broken = false;
        (drained, reason)
    };
    fail_drained_entries(drained, &reason);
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

fn write_child_response_checked<W: Write>(
    writer: &mut W,
    wire_id: u64,
    res: Result<Vec<u8>, String>,
    max_frame_bytes: usize,
) -> io::Result<()> {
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
        return write_response_frame(writer, wire_id, STATUS_ERR, err_bytes);
    }
    write_response_frame(writer, wire_id, status, &body)
}

/// Sequential child-process entry loop matching [`SubprocessBackend`]'s
/// full-duplex framed stdin/stdout protocol.
///
/// Accepts `TAG_REQ` sequentially and ignores `TAG_CANCEL` frames (validating
/// framing). Use [`run_subprocess_multiplexed_worker_loop`] for concurrent
/// in-process dispatch with cooperative cancellation flags.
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
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());
    let mut req = Vec::new();
    loop {
        let Some((kind, wire_id, len)) = read_child_frame_header(&mut reader)? else {
            return Ok(());
        };
        match kind {
            TAG_CANCEL => {
                if len != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "cancel frame must have zero payload length",
                    ));
                }
            }
            TAG_REQ => {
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
                write_child_response_checked(&mut writer, wire_id, res, max_frame_bytes)?;
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid request frame kind {other}"),
                ));
            }
        }
    }
}

struct MuxRequest {
    wire_id: u64,
    payload: Vec<u8>,
    cancel: Arc<AtomicBool>,
}

struct MuxState {
    queue: VecDeque<MuxRequest>,
    active_cancels: HashMap<u64, Arc<AtomicBool>>,
    closed: bool,
    io_error: Option<(io::ErrorKind, String)>,
}

struct MuxSync {
    state: Mutex<MuxState>,
    job_cv: Condvar,
    space_cv: Condvar,
}

/// Full-duplex multiplexed child-process entry loop matching
/// [`SubprocessBackend`]'s framed stdin/stdout protocol.
///
/// Spawns `concurrency` worker threads inside the child process, dispatches
/// incoming `TAG_REQ` frames concurrently (responses may complete out of order),
/// and flips the corresponding per-request `&AtomicBool` flag when `TAG_CANCEL`
/// arrives on stdin. Pair with
/// [`SubprocessConfig::with_max_inflight_per_process`] set to at most
/// `concurrency` so `TAG_CANCEL` frames are never stalled behind a full queue.
pub fn run_subprocess_multiplexed_worker_loop<F>(concurrency: usize, handler: F) -> io::Result<()>
where
    F: Fn(&[u8], &AtomicBool) -> Result<Vec<u8>, String> + Send + Sync + 'static,
{
    run_subprocess_multiplexed_worker_loop_with_limit(concurrency, DEFAULT_MAX_FRAME_BYTES, handler)
}

/// Like [`run_subprocess_multiplexed_worker_loop`], with an explicit maximum
/// accepted frame size.
pub fn run_subprocess_multiplexed_worker_loop_with_limit<F>(
    concurrency: usize,
    max_frame_bytes: usize,
    handler: F,
) -> io::Result<()>
where
    F: Fn(&[u8], &AtomicBool) -> Result<Vec<u8>, String> + Send + Sync + 'static,
{
    if concurrency == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "concurrency must be >= 1",
        ));
    }
    if max_frame_bytes == 0 || max_frame_bytes > MAX_FRAME_LIMIT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("max_frame_bytes must be within 1..={MAX_FRAME_LIMIT}"),
        ));
    }

    let handler = Arc::new(handler);
    let writer = Arc::new(Mutex::new(BufWriter::new(io::stdout())));
    let mux = Arc::new(MuxSync {
        state: Mutex::new(MuxState {
            queue: VecDeque::new(),
            active_cancels: HashMap::new(),
            closed: false,
            io_error: None,
        }),
        job_cv: Condvar::new(),
        space_cv: Condvar::new(),
    });

    let mut workers = Vec::with_capacity(concurrency);
    for idx in 0..concurrency {
        let handler = Arc::clone(&handler);
        let writer = Arc::clone(&writer);
        let worker_mux = Arc::clone(&mux);
        match thread::Builder::new()
            .name(format!("shardag-subproc-child-{idx}"))
            .spawn(move || {
                loop {
                    let job = {
                        let mut guard = lock(&worker_mux.state);
                        loop {
                            if guard.closed && guard.io_error.is_some() {
                                break None;
                            }
                            if let Some(job) = guard.queue.pop_front() {
                                if guard.queue.len() + 1 == concurrency {
                                    worker_mux.space_cv.notify_one();
                                }
                                break Some(job);
                            }
                            if guard.closed {
                                break None;
                            }
                            guard = worker_mux
                                .job_cv
                                .wait(guard)
                                .unwrap_or_else(recover_poisoned);
                        }
                    };
                    let Some(job) = job else {
                        return;
                    };
                    let res = catch_unwind(AssertUnwindSafe(|| handler(&job.payload, &job.cancel)))
                        .unwrap_or_else(|_| Err("subprocess worker handler panicked".to_string()));
                    {
                        let mut guard = lock(&worker_mux.state);
                        guard.active_cancels.remove(&job.wire_id);
                    }
                    let write_res = {
                        let mut out = lock(&writer);
                        write_child_response_checked(&mut *out, job.wire_id, res, max_frame_bytes)
                    };
                    if let Err(err) = write_res {
                        let mut guard = lock(&worker_mux.state);
                        guard
                            .io_error
                            .get_or_insert_with(|| (err.kind(), err.to_string()));
                        guard.closed = true;
                        worker_mux.job_cv.notify_all();
                        worker_mux.space_cv.notify_all();
                        return;
                    }
                }
            }) {
            Ok(h) => workers.push(h),
            Err(err) => {
                {
                    let mut guard = lock(&mux.state);
                    guard.closed = true;
                }
                mux.job_cv.notify_all();
                mux.space_cv.notify_all();
                for h in workers {
                    let _ = h.join();
                }
                return Err(err);
            }
        }
    }

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let mut read_err: Option<io::Error> = None;

    loop {
        let header = match read_child_frame_header(&mut reader) {
            Ok(Some(h)) => h,
            Ok(None) => break,
            Err(err) => {
                read_err = Some(err);
                break;
            }
        };
        let (kind, wire_id, len) = header;
        match kind {
            TAG_CANCEL => {
                if len != 0 {
                    read_err = Some(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "cancel frame must have zero payload length",
                    ));
                    break;
                }
                let guard = lock(&mux.state);
                if let Some(flag) = guard.active_cancels.get(&wire_id) {
                    flag.store(true, Ordering::Release);
                }
            }
            TAG_REQ => {
                if len > max_frame_bytes {
                    read_err = Some(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "request frame exceeds worker limit",
                    ));
                    break;
                }
                let mut payload = vec![0u8; len];
                if let Err(err) = reader.read_exact(&mut payload) {
                    read_err = Some(err);
                    break;
                }
                let cancel = Arc::new(AtomicBool::new(false));
                let mut guard = lock(&mux.state);
                while !guard.closed && guard.queue.len() >= concurrency {
                    guard = mux.space_cv.wait(guard).unwrap_or_else(recover_poisoned);
                }
                if guard.closed {
                    break;
                }
                if guard.active_cancels.contains_key(&wire_id) {
                    read_err = Some(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("duplicate in-flight wire_id {wire_id}"),
                    ));
                    break;
                }
                guard.active_cancels.insert(wire_id, Arc::clone(&cancel));
                guard.queue.push_back(MuxRequest {
                    wire_id,
                    payload,
                    cancel,
                });
                mux.job_cv.notify_one();
            }
            other => {
                read_err = Some(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid request frame kind {other}"),
                ));
                break;
            }
        }
    }

    {
        let mut guard = lock(&mux.state);
        guard.closed = true;
    }
    mux.job_cv.notify_all();
    mux.space_cv.notify_all();
    for h in workers {
        let _ = h.join();
    }
    if let Some(err) = read_err {
        return Err(err);
    }
    if let Some((kind, msg)) = lock(&mux.state).io_error.take() {
        return Err(io::Error::new(kind, msg));
    }
    Ok(())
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
