//! Cross-epoch pipelined external queue tests (`ExternalQueue` & `ThreadedPipelinedBackend`).

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use shardag_exec::{
    ExternalQueue, PipelinedBackend, PipelinedCompletion, PipelinedRequest,
    ThreadedPipelinedBackend,
};
use shardag_graph::DeviceClass;

/// Backend that completes synchronously inside `submit` to test pre-submit id registration.
struct SyncCompleteBackend {
    completions: Mutex<VecDeque<PipelinedCompletion<u64>>>,
}

impl SyncCompleteBackend {
    fn new() -> Self {
        Self {
            completions: Mutex::new(VecDeque::new()),
        }
    }

    fn inject_completion(&self, id: u64, result: Result<u64, String>) {
        self.completions
            .lock()
            .unwrap()
            .push_back(PipelinedCompletion { id, result });
    }
}

impl PipelinedBackend<u64, u64> for SyncCompleteBackend {
    fn submit(&self, request: PipelinedRequest<u64>) -> Result<(), String> {
        self.completions
            .lock()
            .unwrap()
            .push_back(PipelinedCompletion {
                id: request.id,
                result: Ok(request.payload * 10),
            });
        Ok(())
    }

    fn poll(&self, max: usize) -> Vec<PipelinedCompletion<u64>> {
        let mut guard = self.completions.lock().unwrap();
        let n = guard.len().min(max);
        guard.drain(..n).collect()
    }

    fn pending(&self) -> usize {
        self.completions.lock().unwrap().len()
    }
}

struct Gate {
    open: Mutex<bool>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Self {
        Self {
            open: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
    }

    fn wait(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self.open.lock().unwrap();
        while !*guard {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, _) = self.cv.wait_timeout(guard, deadline - now).unwrap();
            guard = next;
        }
        true
    }
}

/// 1. Pre-submit id registration prevents fast workers from being misclassified as stale.
#[test]
fn pre_submit_registration_prevents_fast_worker_stale_drop() {
    let backend = Arc::new(SyncCompleteBackend::new());
    let queue = ExternalQueue::new(backend);

    let id = queue.submit(DeviceClass::Gpu, 42).unwrap();
    let batch = queue.poll(8);
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].id, id);
    assert_eq!(batch[0].result, Ok(420));
    assert_eq!(queue.stale(), 0);
    assert_eq!(queue.tracked(), 0);
}

/// 2. Out-of-order completions are sorted by id; unknown/duplicate ids are dropped and counted.
#[test]
fn poll_sorts_by_id_and_counts_stale_and_duplicates() {
    let backend = Arc::new(SyncCompleteBackend::new());
    let queue = ExternalQueue::new(backend.clone());

    let id1 = queue.submit(DeviceClass::Gpu, 1).unwrap();
    let id2 = queue.submit(DeviceClass::DiskIo, 2).unwrap();
    let id3 = queue.submit(DeviceClass::NetIo, 3).unwrap();

    // Drain initial synchronous completions and re-inject out of order + unknown + duplicate.
    let _ = backend.poll(10);
    backend.inject_completion(id3, Ok(30));
    backend.inject_completion(999, Ok(0)); // unknown
    backend.inject_completion(id1, Ok(10));
    backend.inject_completion(id1, Ok(11)); // duplicate
    backend.inject_completion(id2, Ok(20));

    let accepted = queue.poll(16);
    assert_eq!(
        accepted
            .iter()
            .map(|c| (c.id, c.result.clone()))
            .collect::<Vec<_>>(),
        vec![(id1, Ok(10)), (id2, Ok(20)), (id3, Ok(30))]
    );
    assert_eq!(queue.stale(), 2);
    assert_eq!(queue.tracked(), 0);
}

/// 3. Bounded `ThreadedPipelinedBackend` enforces queue backpressure and shuts down cleanly.
#[test]
fn threaded_pipelined_backend_backpressure_and_clean_shutdown() {
    let gate = Arc::new(Gate::new());
    let worker_gate = Arc::clone(&gate);
    let backend = Arc::new(
        ThreadedPipelinedBackend::new(1, 2, 1, move |req: PipelinedRequest<u64>| {
            assert!(worker_gate.wait(Duration::from_secs(2)));
            Ok(req.payload + 100)
        })
        .unwrap(),
    );

    let queue = ExternalQueue::new(backend.clone());

    let id1 = queue.submit(DeviceClass::Gpu, 1).unwrap();
    let id2 = queue.submit(DeviceClass::Gpu, 2).unwrap();

    // Either worker already pulled id1 (leaving 1 slot) or queue still holds 2.
    // Fill remaining capacity until backpressure triggers.
    let mut rejected = false;
    let mut submitted = vec![id1, id2];
    for val in 3..=6 {
        match queue.submit(DeviceClass::Gpu, val) {
            Ok(id) => submitted.push(id),
            Err(err) => {
                assert!(err.contains("full"), "unexpected error: {err}");
                rejected = true;
                break;
            }
        }
    }
    assert!(rejected, "bounded request queue must apply backpressure");

    // Release workers and drain all accepted submissions.
    gate.open();
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut got = Vec::new();
    while got.len() < submitted.len() && Instant::now() < deadline {
        got.extend(queue.poll(4));
        if got.len() < submitted.len() {
            std::thread::yield_now();
        }
    }
    assert_eq!(got.len(), submitted.len());
    assert_eq!(queue.stale(), 0);
    assert_eq!(queue.tracked(), 0);

    queue.shutdown();
    assert!(queue.submit(DeviceClass::Gpu, 99).is_err());
}
