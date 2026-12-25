//! Optional cross-run DAG statistics aggregation.
//!
//! The recorder only runs when explicitly constructed and fed via
//! [`DagProfile::record`]; it does not sit on the execution hot path. Each node
//! retains a bounded ring buffer of recent samples so long-running processes
//! stay bounded in memory, and percentiles (`p50`/`p99`) are computed only when
//! [`DagProfile::snapshot`] is called.

use std::time::Duration;

use shardag_exec::RunReport;
use shardag_graph::TaskId;
use shardag_plan::CompiledDag;

/// Cross-run statistics for a single DAG node.
#[derive(Clone, Debug)]
pub struct DagNodeStats {
    pub name: String,
    /// Number of actual executions recorded (entries present in `report.timings`).
    pub runs: u64,
    /// Number of times `SkipPolicy` skipped execution and published defaults.
    pub skipped: u64,
    /// Number of times the node did not run due to upstream failure, pruning, or abort.
    pub not_run: u64,
    /// Number of times the node explicitly returned `PruneReason`.
    pub pruned: u64,
    /// Number of failed executions.
    pub failed: u64,
    /// Number of runs where this node lay on `report.critical_path`.
    pub critical_hits: u64,
    /// Sum of recorded execution durations.
    pub total: Duration,
    /// Sum of recorded dependency wait durations (`mean_wait = total_wait / runs`).
    pub total_wait: Duration,
    /// Most recently recorded execution duration.
    pub last: Duration,
    pub min: Option<Duration>,
    pub max: Duration,
    pub max_wait: Duration,
    pub p50: Duration,
    pub p99: Duration,
}

/// Cross-run aggregate for a named shard group (`name` and its `name.N` shards).
///
/// `total` is the sum of member node durations rather than wall-clock time; when
/// shards execute in parallel it exceeds wall latency. Use `runs`, `max`,
/// `max_wait`, and `critical_hits` to evaluate load balance.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DagGroupStats {
    pub name: String,
    pub tasks: usize,
    pub runs: u64,
    pub skipped: u64,
    pub failed: u64,
    pub critical_hits: u64,
    pub total: Duration,
    pub max: Duration,
    pub max_wait: Duration,
}

impl DagGroupStats {
    #[inline]
    pub fn mean(&self) -> Duration {
        if self.runs == 0 {
            Duration::ZERO
        } else {
            let nanos = self.total.as_nanos() / self.runs as u128;
            Duration::new(
                (nanos / 1_000_000_000) as u64,
                (nanos % 1_000_000_000) as u32,
            )
        }
    }
}

/// Snapshot produced by [`DagProfile::snapshot`] with sorted percentiles computed.
#[derive(Clone, Debug, Default)]
pub struct DagProfileSnapshot {
    pub runs: u64,
    pub nodes: Vec<DagNodeStats>,
}

impl DagProfileSnapshot {
    /// Aggregate the merge task `name` and its `name.N` shard tasks.
    ///
    /// Returns `None` when no task matches the group prefix. The aggregate is
    /// intentionally node-sum based; use it for shard load diagnostics, not as
    /// wall-clock latency.
    pub fn group(&self, name: &str) -> Option<DagGroupStats> {
        if name.is_empty() {
            return None;
        }
        let mut stats = DagGroupStats {
            name: name.to_string(),
            ..DagGroupStats::default()
        };
        let mut matched = false;
        for node in &self.nodes {
            if node.name != name
                && !node
                    .name
                    .strip_prefix(name)
                    .and_then(|rest| rest.strip_prefix('.'))
                    .is_some_and(|suffix| {
                        !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit())
                    })
            {
                continue;
            }
            matched = true;
            stats.tasks += 1;
            stats.runs += node.runs;
            stats.skipped += node.skipped;
            stats.failed += node.failed;
            stats.critical_hits += node.critical_hits;
            stats.total = stats.total.saturating_add(node.total);
            stats.max = stats.max.max(node.max);
            stats.max_wait = stats.max_wait.max(node.max_wait);
        }
        matched.then_some(stats)
    }
}

#[derive(Clone, Debug)]
struct NodeAccumulator {
    runs: u64,
    skipped: u64,
    not_run: u64,
    pruned: u64,
    failed: u64,
    critical_hits: u64,
    total: Duration,
    total_wait: Duration,
    last: Duration,
    min: Option<Duration>,
    max: Duration,
    max_wait: Duration,
    /// Fixed-capacity circular sample window.
    samples: Vec<Duration>,
    next: usize,
}

impl NodeAccumulator {
    fn new() -> Self {
        Self {
            runs: 0,
            skipped: 0,
            not_run: 0,
            pruned: 0,
            failed: 0,
            critical_hits: 0,
            total: Duration::ZERO,
            total_wait: Duration::ZERO,
            last: Duration::ZERO,
            min: None,
            max: Duration::ZERO,
            max_wait: Duration::ZERO,
            samples: Vec::new(),
            next: 0,
        }
    }

    #[inline]
    fn record(&mut self, duration: Duration, wait: Duration, capacity: usize) {
        self.runs += 1;
        self.total = self.total.saturating_add(duration);
        self.total_wait = self.total_wait.saturating_add(wait);
        self.last = duration;
        self.min = Some(self.min.map_or(duration, |current| current.min(duration)));
        self.max = self.max.max(duration);
        self.max_wait = self.max_wait.max(wait);
        if capacity > 0 {
            if self.samples.is_empty() && self.samples.capacity() < capacity {
                self.samples
                    .reserve_exact(capacity - self.samples.capacity());
            }
            if self.samples.len() < capacity {
                self.samples.push(duration);
            } else {
                self.samples[self.next] = duration;
            }
            self.next = (self.next + 1) % capacity;
        }
    }

    fn clear(&mut self) {
        self.runs = 0;
        self.skipped = 0;
        self.not_run = 0;
        self.pruned = 0;
        self.failed = 0;
        self.critical_hits = 0;
        self.total = Duration::ZERO;
        self.total_wait = Duration::ZERO;
        self.last = Duration::ZERO;
        self.min = None;
        self.max = Duration::ZERO;
        self.max_wait = Duration::ZERO;
        self.samples.clear();
        self.next = 0;
    }

    fn snapshot(&self, name: String) -> DagNodeStats {
        let (p50, p99) = if self.samples.is_empty() {
            (Duration::ZERO, Duration::ZERO)
        } else {
            let mut samples = self.samples.clone();
            let len = samples.len();
            // Rounded-index percentile `round((len - 1) * p)` aligned with `parallel.rs::sorted_percentile_f32`.
            let p50_idx = (((len - 1) as f64 * 0.50).round() as usize).min(len - 1);
            let p99_idx = (((len - 1) as f64 * 0.99).round() as usize).min(len - 1);
            let (_, p50_val, right) = samples.select_nth_unstable(p50_idx);
            let p50 = *p50_val;
            let p99 = if p99_idx == p50_idx {
                p50
            } else {
                *right.select_nth_unstable(p99_idx - p50_idx - 1).1
            };
            (p50, p99)
        };
        DagNodeStats {
            name,
            runs: self.runs,
            skipped: self.skipped,
            not_run: self.not_run,
            pruned: self.pruned,
            failed: self.failed,
            critical_hits: self.critical_hits,
            total: self.total,
            total_wait: self.total_wait,
            last: self.last,
            min: self.min,
            max: self.max,
            max_wait: self.max_wait,
            p50,
            p99,
        }
    }
}

/// Cross-run DAG node profiler.
///
/// Only inspects [`RunReport`] when [`Self::record`] is called. If the report
/// contains no timings (e.g., `Fast` mode), the run count advances without
/// inventing node executions.
pub struct DagProfile {
    runs: u64,
    sample_capacity: usize,
    names: Vec<String>,
    nodes: Vec<NodeAccumulator>,
}

impl DagProfile {
    /// Build a profiler table for `dag`, retaining up to `sample_capacity` recent
    /// samples per node (`0` disables per-node sample retention while keeping
    /// aggregate counters and `min`/`max`).
    ///
    /// Percentiles use rounded-index calculation `((len - 1) * p).round()`,
    /// aligned with `parallel.rs`.
    pub fn new(dag: &CompiledDag, sample_capacity: usize) -> Self {
        let names = (0..dag.len())
            .map(|id| dag.task_key(TaskId::new(id)).to_string())
            .collect::<Vec<_>>();
        let nodes = (0..dag.len())
            .map(|_| NodeAccumulator::new())
            .collect::<Vec<_>>();
        Self {
            runs: 0,
            sample_capacity,
            names,
            nodes,
        }
    }

    #[inline]
    pub fn sample_capacity(&self) -> usize {
        self.sample_capacity
    }

    #[inline]
    pub fn runs(&self) -> u64 {
        self.runs
    }

    /// Record one DAG run. Reports without timings still advance `runs`,
    /// without fabricating per-node timing entries.
    #[inline]
    pub fn record(&mut self, report: &RunReport) {
        self.runs += 1;
        for timing in &report.timings {
            if let Some(node) = self.nodes.get_mut(timing.id.index()) {
                node.record(timing.duration, timing.wait, self.sample_capacity);
            }
        }
        for &id in report.skipped_nodes() {
            if let Some(node) = self.nodes.get_mut(id.index()) {
                node.skipped += 1;
            }
        }
        for task in report.skipped() {
            if let Some(node) = self.nodes.get_mut(task.id.index()) {
                node.not_run += 1;
            }
        }
        for task in report.pruned() {
            if let Some(node) = self.nodes.get_mut(task.id.index()) {
                node.pruned += 1;
            }
        }
        for failure in report.failures() {
            if let Some(node) = self.nodes.get_mut(failure.task().index()) {
                node.failed += 1;
            }
        }
        for &id in &report.critical_path {
            if let Some(node) = self.nodes.get_mut(id.index()) {
                node.critical_hits += 1;
            }
        }
    }

    /// Produce a per-node snapshot in DAG order. Percentile selection happens here,
    /// never on `record`.
    pub fn snapshot(&self) -> DagProfileSnapshot {
        DagProfileSnapshot {
            runs: self.runs,
            nodes: self
                .nodes
                .iter()
                .zip(&self.names)
                .map(|(node, name)| node.snapshot(name.clone()))
                .collect(),
        }
    }

    /// Clear accumulated counters while keeping the graph layout, sample capacity,
    /// and already-allocated sample buffers.
    pub fn reset(&mut self) {
        self.runs = 0;
        for node in &mut self.nodes {
            node.clear();
        }
    }

    /// Look up a node's [`TaskId`] by task key, returning `None` if absent.
    pub fn task_id(&self, name: &str) -> Option<TaskId> {
        self.names
            .iter()
            .position(|candidate| candidate == name)
            .map(TaskId::new)
    }
}
