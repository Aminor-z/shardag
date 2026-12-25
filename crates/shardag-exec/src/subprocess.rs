//! Optional OS-subprocess [`ExternalBackend`] with true hard preemption (`SIGKILL`).
//!
//! Pure-`std` in-process Rust threads cannot be safely terminated mid-instruction
//! without risking undefined behavior or leaked locks. When a workload must
//! enforce hard deadlines or cancellations on arbitrary user closures (including
//! tight loops with no cooperative checkpoints), run the workload in an isolated
//! worker process driven by [`run_subprocess_worker_loop`] and submit requests
//! through [`SubprocessBackend`].
//!
//! Wire protocol (little-endian framing):
//! - Request (parent → child stdin): `[u64 request_id][u32 len][bytes]`
//! - Response (child stdout → parent): `[u64 request_id][u8 status][u32 len][bytes]`
//!   where `status == 0` carries the response payload and `status == 1` carries
//!   a UTF-8 error message.

use std::collections::{HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use shardag_graph::{DeviceClass, TaskError, TaskId, output};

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
    bytes: Vec<u8>,
    sink: CompletionSink,
    cancelled: bool,
}

struct SubprocessState {
    config: SubprocessConfig,
    queue: VecDeque<u64>,
    queued: HashMap<u64, QueuedSubprocessReq>,
    /// Maps live `request_id` to worker index while executing inside a child.
    active_worker_by_id: HashMap<u64, usize>,
    workers: Vec<WorkerProc>,
    queued_count: usize,
    shutdown: bool,
}

/// Killable OS-process pool implementing [`ExternalBackend`].
///
/// Active requests exceeding their deadline, cancelled via
/// [`ExternalBackend::cancel`], or interrupted by [`ExternalBackend::shutdown`]
/// are immediately terminated with `Child::kill()` (`SIGKILL` on Unix),
/// preempting even tight CPU loops with no cooperative checkpoints.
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
        if config.max_frame_bytes == 0 {
            return Err("SubprocessBackend requires max_frame_bytes >= 1".to_string());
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
                config,
                queue: VecDeque::new(),
                queued: HashMap::new(),
                active_worker_by_id: HashMap::new(),
                workers,
                queued_count: 0,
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
    /// via OS-level kill (`SIGKILL` on Unix).
    pub fn call_bytes(&self, bytes: Vec<u8>, timeout: Duration) -> Result<Vec<u8>, TaskError> {
        let request_id = next_external_request_id();
        let deadline = Instant::now().checked_add(timeout);
        type CallBytesSlot = (Mutex<Option<Result<Vec<u8>, TaskError>>>, Condvar);
        let slot: Arc<CallBytesSlot> = Arc::new((Mutex::new(None), Condvar::new()));
        let slot_cb = Arc::clone(&slot);
        let sink = CompletionSink::new(move |res| {
            let mapped = match res.outcome {
                Ok(outputs) => outputs
                    .get(shardag_graph::DEFAULT_OUTPUT)
                    .and_then(|v| v.downcast_ref::<SubprocessResponse>())
                    .map(|r| r.bytes.clone())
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

impl ExternalBackend for SubprocessBackend {
    fn submit(&self, req: ExternalSubmission, sink: CompletionSink) -> Result<(), TaskError> {
        let bytes = if let Some(sr) = req.payload.downcast_ref::<SubprocessRequest>() {
            sr.bytes.clone()
        } else if let Some(raw) = req.payload.downcast_ref::<Vec<u8>>() {
            raw.clone()
        } else {
            return Err(TaskError::new(
                "SubprocessBackend expected SubprocessRequest or Vec<u8> payload",
            )
            .with_code("external_payload_mismatch"));
        };
        if req.deadline.is_some_and(|dl| Instant::now() >= dl) {
            return Err(err_timeout());
        }
        {
            let mut guard = lock(&self.state.0);
            if guard.shutdown {
                return Err(err_shutdown());
            }
            if bytes.len() > guard.config.max_frame_bytes || bytes.len() > u32::MAX as usize {
                return Err(TaskError::new(format!(
                    "subprocess request size {} exceeds limit {}",
                    bytes.len(),
                    guard.config.max_frame_bytes
                ))
                .with_code("external_frame_too_large"));
            }
            if guard.queued_count >= guard.config.queue_capacity {
                return Err(TaskError::new("subprocess backend queue full")
                    .with_code("external_queue_full"));
            }
            let id = req.request_id;
            if guard.queued.contains_key(&id) || guard.active_worker_by_id.contains_key(&id) {
                return Err(
                    TaskError::new(format!("subprocess request id {id} is already live"))
                        .with_code("external_duplicate_request_id"),
                );
            }
            guard.queued_count += 1;
            guard.queue.push_back(id);
            guard.queued.insert(
                id,
                QueuedSubprocessReq {
                    req,
                    bytes,
                    sink,
                    cancelled: false,
                },
            );
        }
        self.state.1.notify_one();
        Ok(())
    }

    #[cold]
    fn cancel(&self, request_id: u64) {
        let dropped = {
            let mut guard = lock(&self.state.0);
            if let Some(mut entry) = guard.queued.remove(&request_id) {
                entry.cancelled = true;
                guard.queued_count = guard.queued_count.saturating_sub(1);
                Some(entry)
            } else if let Some(&worker_idx) = guard.active_worker_by_id.get(&request_id) {
                if let Some(worker) = guard.workers.get_mut(worker_idx)
                    && let Some(active) = worker.active.as_mut()
                    && active.request_id == request_id
                {
                    if active.kill_reason.is_none() {
                        active.kill_reason = Some(KillReason::Cancelled);
                    }
                    if let Some(child) = worker.child.as_mut() {
                        let _ = child.kill();
                    }
                }
                None
            } else {
                None
            }
        };
        drop(dropped);
    }

    #[cold]
    fn shutdown(&self) {
        let drained = shutdown_state(&self.state, &self.reaper_cv);
        for item in drained {
            let _ = catch_unwind(AssertUnwindSafe(move || {
                item.sink.complete(ExternalResult {
                    request_id: item.req.request_id,
                    generation: item.req.generation,
                    outcome: Err(err_shutdown()),
                    started_at: None,
                    completed_at: Instant::now(),
                });
            }));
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

fn shutdown_state(
    state: &(Mutex<SubprocessState>, Condvar),
    reaper_cv: &Condvar,
) -> Vec<QueuedSubprocessReq> {
    let mut drained = Vec::new();
    {
        let mut guard = lock(&state.0);
        guard.shutdown = true;
        while let Some(id) = guard.queue.pop_front() {
            if let Some(item) = guard.queued.remove(&id) {
                guard.queued_count = guard.queued_count.saturating_sub(1);
                if !item.cancelled {
                    drained.push(item);
                }
            }
        }
        for worker in &mut guard.workers {
            if let Some(active) = worker.active.as_mut() {
                active.kill_reason = Some(KillReason::Shutdown);
            }
            if let Some(child) = worker.child.as_mut() {
                let _ = child.kill();
            }
        }
    }
    state.1.notify_all();
    reaper_cv.notify_all();
    drained
}

fn subprocess_reaper_loop(state: Arc<(Mutex<SubprocessState>, Condvar)>, reaper_cv: Arc<Condvar>) {
    let mut guard = lock(&state.0);
    loop {
        if guard.shutdown {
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
                        let _ = child.kill();
                    }
                } else {
                    earliest = Some(earliest.map_or(dl, |e| e.min(dl)));
                }
            }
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
    stdin: ChildStdin,
    stdout: ChildStdout,
}

fn spawn_child(config: &SubprocessConfig) -> io::Result<(Child, LiveProc)> {
    let mut cmd = Command::new(&config.program);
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
    Ok((child, LiveProc { stdin, stdout }))
}

fn subprocess_worker_loop(
    worker_idx: usize,
    state: Arc<(Mutex<SubprocessState>, Condvar)>,
    reaper_cv: Arc<Condvar>,
) {
    let mut pipes: Option<LiveProc> = None;
    let mut config_cache: Option<SubprocessConfig> = None;

    loop {
        let item = {
            let mut guard = lock(&state.0);
            if config_cache.is_none() {
                config_cache = Some(guard.config.clone());
            }
            loop {
                if let Some(id) = guard.queue.pop_front() {
                    if let Some(item) = guard.queued.remove(&id) {
                        guard.queued_count = guard.queued_count.saturating_sub(1);
                        if !item.cancelled {
                            break Some(item);
                        }
                    }
                    continue;
                }
                if guard.shutdown {
                    break None;
                }
                guard = state.1.wait(guard).unwrap_or_else(recover_poisoned);
            }
        };
        let Some(item) = item else {
            kill_and_reap_worker(worker_idx, &state, &mut pipes);
            return;
        };

        let started_at = Instant::now();
        if item.req.deadline.is_some_and(|dl| started_at >= dl) {
            complete_safely(
                item.sink,
                item.req.request_id,
                item.req.generation,
                Err(err_timeout()),
                Some(started_at),
            );
            continue;
        }

        let config = config_cache.as_ref().expect("config cached");
        if pipes.is_none() {
            match spawn_child(config) {
                Ok((child, live)) => {
                    let mut guard = lock(&state.0);
                    if guard.shutdown {
                        drop(guard);
                        let mut child = child;
                        let _ = child.kill();
                        let _ = child.wait();
                        complete_safely(
                            item.sink,
                            item.req.request_id,
                            item.req.generation,
                            Err(err_shutdown()),
                            Some(started_at),
                        );
                        return;
                    }
                    guard.workers[worker_idx].child = Some(child);
                    pipes = Some(live);
                }
                Err(err) => {
                    complete_safely(
                        item.sink,
                        item.req.request_id,
                        item.req.generation,
                        Err(
                            TaskError::new(format!("failed to spawn subprocess worker: {err}"))
                                .with_code("external_subprocess_spawn_failed"),
                        ),
                        Some(started_at),
                    );
                    continue;
                }
            }
        }

        let req_id = item.req.request_id;
        let has_deadline = item.req.deadline.is_some();
        {
            let mut guard = lock(&state.0);
            if guard.shutdown {
                drop(guard);
                kill_and_reap_worker(worker_idx, &state, &mut pipes);
                complete_safely(
                    item.sink,
                    req_id,
                    item.req.generation,
                    Err(err_shutdown()),
                    Some(started_at),
                );
                return;
            }
            guard.active_worker_by_id.insert(req_id, worker_idx);
            guard.workers[worker_idx].active = Some(ActiveRequest {
                request_id: req_id,
                deadline: item.req.deadline,
                kill_reason: None,
            });
        }
        if has_deadline {
            reaper_cv.notify_one();
        }

        let proc_io = pipes.as_mut().expect("child spawned");
        let exchange_res =
            write_request_frame(&mut proc_io.stdin, req_id, &item.bytes).and_then(|()| {
                read_response_frame(&mut proc_io.stdout, req_id, config.max_frame_bytes)
            });

        let (kill_reason, broken) = {
            let mut guard = lock(&state.0);
            if guard.active_worker_by_id.get(&req_id).copied() == Some(worker_idx) {
                guard.active_worker_by_id.remove(&req_id);
            }
            let reason = guard.workers[worker_idx]
                .active
                .take()
                .and_then(|a| a.kill_reason);
            (reason, exchange_res.is_err() || reason.is_some())
        };

        if broken {
            kill_and_reap_worker(worker_idx, &state, &mut pipes);
        }

        let outcome = match (kill_reason, exchange_res) {
            (Some(KillReason::Cancelled), _) => continue,
            (Some(KillReason::TimedOut), _) => Err(err_timeout()),
            (Some(KillReason::Shutdown), _) => Err(err_shutdown()),
            (None, Ok(Ok(resp_bytes))) => Ok(output(SubprocessResponse { bytes: resp_bytes })),
            (None, Ok(Err(msg))) => Err(TaskError::new(msg).with_code("external_subprocess_error")),
            (None, Err(io_err)) => Err(TaskError::new(format!(
                "subprocess worker terminated unexpectedly: {io_err}"
            ))
            .with_code("external_subprocess_crashed")),
        };
        complete_safely(
            item.sink,
            req_id,
            item.req.generation,
            outcome,
            Some(started_at),
        );

        if broken && !config.respawn_on_kill_or_crash {
            return;
        }
    }
}

fn kill_and_reap_worker(
    worker_idx: usize,
    state: &(Mutex<SubprocessState>, Condvar),
    pipes: &mut Option<LiveProc>,
) {
    pipes.take();
    let child = lock(&state.0).workers[worker_idx].child.take();
    if let Some(mut child) = child {
        let _ = child.kill();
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
    w.write_all(&request_id.to_le_bytes())?;
    w.write_all(&len.to_le_bytes())?;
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
/// Returns `Ok(())` cleanly when the parent closes stdin.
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
    if max_frame_bytes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "max_frame_bytes must be >= 1",
        ));
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut writer = io::BufWriter::new(stdout.lock());
    let mut header = [0u8; 12];
    loop {
        match reader.read_exact(&mut header) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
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
        let mut req = vec![0u8; len];
        reader.read_exact(&mut req)?;
        let res = catch_unwind(AssertUnwindSafe(|| handler(&req)))
            .unwrap_or_else(|_| Err("subprocess worker handler panicked".to_string()));
        let (status, body) = match res {
            Ok(bytes) => (STATUS_OK, bytes),
            Err(msg) => (STATUS_ERR, msg.into_bytes()),
        };
        let resp_len = u32::try_from(body.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "response too large"))?;
        writer.write_all(&request_id.to_le_bytes())?;
        writer.write_all(&[status])?;
        writer.write_all(&resp_len.to_le_bytes())?;
        writer.write_all(&body)?;
        writer.flush()?;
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
fn recover_poisoned<T>(poisoned: std::sync::PoisonError<T>) -> T {
    poisoned.into_inner()
}

#[inline]
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(recover_poisoned)
}
