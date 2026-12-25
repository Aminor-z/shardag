//! Parallel-efficiency metrics, exact active-task timelines, compute-shard
//! summaries, and heterogeneous external-device trace statistics for `Profiled`
//! DAG runs.
//!
//! Everything in this module is derived from existing [`TaskTiming`],
//! [`WorkerSpan`], [`ComputeSpan`], and [`ExternalSpan`] records. No timer or
//! counter is added to the `Fast` execution path. [`DagParallelStats::from_report`]
//! returns `None` when `report.timings` is empty; [`DagTimeline::from_report`]
//! returns `None` only when timings, worker spans, and external spans are all
//! empty. This keeps the "statistics disabled" state explicit.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::time::Duration;

use shardag_exec::{ComputeSpan, ExternalSpan, RunReport, TaskTiming, WorkerPhase, WorkerSpan};
use shardag_graph::{DeviceClass, TaskId};
use shardag_plan::CompiledDag;

/// Per-outer-task summary of `ComputeExecutor` shard spans.
///
/// `parent` is the scheduler task id reported by [`ComputeSpan::parent`].
/// `imbalance` is `longest_shard / mean_shard`; values near 1 mean the task's
/// internal shards finished together, larger values mean one shard dominated.
/// `wall` is the bounding envelope (`max_end - min_start`) of all shards
/// belonging to that task.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ComputeParentStats {
    pub parent: usize,
    pub spans: usize,
    pub busy: Duration,
    pub wall: Duration,
    pub longest_shard: Duration,
    pub imbalance: f32,
}

/// Aggregate compute-shard trace spans for a single `job_id`, busiest first.
pub fn summarize_compute_trace_for_job(
    spans: &[ComputeSpan],
    job_id: u64,
) -> Vec<ComputeParentStats> {
    summarize_compute_trace_iter(spans.iter().filter(|span| span.job_id == Some(job_id)))
}

/// Aggregate compute-shard trace spans by parent task id, busiest first.
///
/// When spans come from multiple concurrent `DagRunner` jobs (`job_id: Some(_)`),
/// use [`summarize_compute_trace_for_job`] (passing `report.job_id()`) so runs
/// sharing the same `parent` index are never merged together.
pub fn summarize_compute_trace(spans: &[ComputeSpan]) -> Vec<ComputeParentStats> {
    summarize_compute_trace_iter(spans.iter())
}

fn summarize_compute_trace_iter<'a>(
    spans: impl Iterator<Item = &'a ComputeSpan>,
) -> Vec<ComputeParentStats> {
    struct Acc {
        spans: usize,
        busy: Duration,
        start: Duration,
        end: Duration,
        longest: Duration,
    }
    let mut by_parent: BTreeMap<usize, Acc> = BTreeMap::new();
    for span in spans {
        let Some(parent) = span.parent else {
            continue;
        };
        if span.end <= span.start {
            continue;
        }
        let duration = span.end - span.start;
        let entry = by_parent.entry(parent).or_insert(Acc {
            spans: 0,
            busy: Duration::ZERO,
            start: Duration::MAX,
            end: Duration::ZERO,
            longest: Duration::ZERO,
        });
        entry.spans += 1;
        entry.busy = entry.busy.saturating_add(duration);
        entry.start = entry.start.min(span.start);
        entry.end = entry.end.max(span.end);
        entry.longest = entry.longest.max(duration);
    }
    let mut stats: Vec<ComputeParentStats> = by_parent
        .into_iter()
        .map(|(parent, acc)| {
            let imbalance = if acc.spans == 0 || acc.busy.is_zero() {
                0.0
            } else {
                ((acc.longest.as_secs_f64() * acc.spans as f64) / acc.busy.as_secs_f64()) as f32
            };
            ComputeParentStats {
                parent,
                spans: acc.spans,
                busy: acc.busy,
                wall: acc.end.saturating_sub(acc.start),
                longest_shard: acc.longest,
                imbalance,
            }
        })
        .collect();
    stats.sort_unstable_by(|a, b| b.busy.cmp(&a.busy).then(a.parent.cmp(&b.parent)));
    stats
}

/// Per-[`DeviceClass`] breakdown of heterogeneous [`ExternalSpan`] timings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalClassStats {
    pub class: DeviceClass,
    pub count: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub queue_wait: Duration,
    pub device_service: Duration,
    pub wake_delay: Duration,
    pub total: Duration,
}

/// Aggregate heterogeneous external-device trace statistics for one timeline.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExternalTraceStats {
    pub total_spans: usize,
    pub total_queue_wait: Duration,
    pub total_device_service: Duration,
    pub total_wake_delay: Duration,
    pub total_duration: Duration,
    pub by_class: Vec<ExternalClassStats>,
}

/// Normalize potentially skewed timestamps of an [`ExternalSpan`] into
/// monotonic `(submitted, started_opt, completed, woken)`.
#[inline]
pub(crate) fn normalize_external_span(
    span: &ExternalSpan,
) -> (Duration, Option<Duration>, Duration, Duration) {
    let submitted = span.submitted_at;
    let completed = span.completed_at.max(submitted);
    let started = span.started_at.map(|s| s.clamp(submitted, completed));
    let woken = span.woken_at.max(completed);
    (submitted, started, completed, woken)
}

/// Decompose one [`ExternalSpan`] into `(queue_wait, device_service, wake_delay, total)`.
#[inline]
pub(crate) fn external_span_durations(
    span: &ExternalSpan,
) -> (Duration, Duration, Duration, Duration) {
    let (submitted, started, completed, woken) = normalize_external_span(span);
    let (queue_wait, device_service) = match started {
        Some(started) => (
            started.saturating_sub(submitted),
            completed.saturating_sub(started),
        ),
        None => (Duration::ZERO, completed.saturating_sub(submitted)),
    };
    let wake_delay = woken.saturating_sub(completed);
    let total = woken.saturating_sub(submitted);
    (queue_wait, device_service, wake_delay, total)
}

/// Per-worker busy time and utilization for one run.
#[derive(Clone, Debug, PartialEq)]
pub struct DagWorkerStat {
    pub worker: usize,
    pub tasks: u64,
    pub busy: Duration,
    pub idle: Duration,
    pub utilization: f32,
    /// Longest contiguous gap with no task on this worker, including the
    /// periods before the first and after the last task of the run.
    pub longest_idle: Duration,
    /// Number of gaps longer than zero (including leading and trailing gaps)
    /// between active intervals.
    pub idle_segments: usize,
}

/// Parallel-efficiency metrics for one `Profiled` DAG run.
#[derive(Clone, Debug, PartialEq)]
pub struct DagParallelStats {
    pub workers: usize,
    pub elapsed: Duration,
    /// Sum of actual task durations; excludes skipped/pruned/failed branches.
    pub busy: Duration,
    /// Longest actual dependency chain duration.
    pub critical_path: Duration,
    pub tasks: usize,
    pub max_concurrency: usize,
    pub active_workers: usize,
    /// `busy / elapsed`; average number of concurrently executing tasks.
    pub mean_concurrency: f32,
    /// `cpu_busy / (workers * elapsed)`; fraction of worker capacity used (using
    /// merged per-worker busy intervals).
    pub worker_utilization: f32,
    /// `critical_path / elapsed`; how close wall time is to the DAG lower bound.
    pub critical_path_utilization: f32,
    /// `busy / critical_path`; upper bound on speedup with unlimited workers.
    pub max_speedup: f32,
    /// `(busy - critical_path) / ((workers - 1) * critical_path)`, clamped to `0..=1`.
    pub overlap_ratio: f32,
    /// Sum of task waits; tasks can wait concurrently, so this is not wall idle.
    pub total_wait: Duration,
    pub max_wait: Duration,
    pub per_worker: Vec<DagWorkerStat>,
    /// Wall time with zero active tasks (scheduler gap, not worker count).
    pub idle_time: Duration,
    /// Longest contiguous zero-active-task interval.
    pub longest_idle: Duration,
    /// `idle_time * workers`: worker-time lost because no task was runnable.
    pub scheduler_idle_capacity: Duration,
    /// Worker-time lost while at least one task ran but concurrency stayed
    /// below `workers`; this is the share caused by a serial/narrow chain.
    pub low_parallelism_capacity: Duration,
    /// `scheduler_idle_capacity / (workers * elapsed)`.
    pub scheduler_idle_ratio: f32,
    /// `low_parallelism_capacity / (workers * elapsed)`.
    pub low_parallelism_ratio: f32,
    /// Measured Amdahl serial fraction implied by `speedup = cpu_busy / elapsed`:
    /// `s = (workers / speedup - 1) / (workers - 1)`, clamped to `0..=1`.
    pub serial_fraction: f32,
    /// Exact active-task concurrency histogram `(level, duration)`.
    pub concurrency_histogram: Vec<(usize, Duration)>,
}

impl DagParallelStats {
    /// Total time covered by the concurrency histogram; equals the run's
    /// `elapsed` for a well-formed timeline.
    #[inline]
    pub fn concurrency_histogram_sum(&self) -> Duration {
        self.concurrency_histogram
            .iter()
            .fold(Duration::ZERO, |total, (_, duration)| {
                total.saturating_add(*duration)
            })
    }

    /// Time spent with at most `level` tasks active.
    #[inline]
    pub fn time_at_or_below_concurrency(&self, level: usize) -> Duration {
        self.concurrency_histogram
            .iter()
            .filter(|(current, _)| *current <= level)
            .fold(Duration::ZERO, |total, (_, duration)| {
                total.saturating_add(*duration)
            })
    }

    /// Build metrics from a `Profiled` report. `Fast` runs have empty timings
    /// and return `None`.
    #[inline]
    pub fn from_report(report: &RunReport, workers: usize) -> Option<Self> {
        Self::from_timings(
            &report.timings,
            &report.critical_path,
            report.elapsed,
            report.max_concurrency,
            workers,
        )
    }

    /// Build metrics from explicit timing records.
    pub fn from_timings(
        timings: &[TaskTiming],
        critical_path: &[TaskId],
        elapsed: Duration,
        max_concurrency: usize,
        workers: usize,
    ) -> Option<Self> {
        if timings.is_empty() {
            return None;
        }
        let workers = workers.max(1);
        let mut elapsed = elapsed;
        let mut busy = Duration::ZERO;
        let mut total_wait = Duration::ZERO;
        let mut max_wait = Duration::ZERO;
        let mut worker_tasks = vec![0u64; workers];
        let mut worker_intervals: Vec<Vec<(Duration, Duration)>> = vec![Vec::new(); workers];

        for timing in timings {
            busy = busy.saturating_add(timing.duration);
            total_wait = total_wait.saturating_add(timing.wait);
            max_wait = max_wait.max(timing.wait);
            // Keep the aggregation total even if a hand-built test record has a
            // worker index out of range, rather than panicking in diagnostics.
            let worker = timing.worker.min(workers - 1);
            worker_tasks[worker] += 1;
            let end = timing.started_at.saturating_add(timing.duration);
            elapsed = elapsed.max(end);
            if end > timing.started_at {
                worker_intervals[worker].push((timing.started_at, end));
            }
        }

        // Compute per-worker busy from merged intervals so overlapping external
        // spans attributed to a submit worker never push utilization above 100%.
        let mut active_workers = 0usize;
        let per_worker: Vec<DagWorkerStat> = worker_tasks
            .into_iter()
            .zip(worker_intervals)
            .enumerate()
            .map(|(worker, (tasks, mut intervals))| {
                let (idle, longest_idle, idle_segments) = idle_gaps(&mut intervals, elapsed);
                let w_busy = elapsed.saturating_sub(idle);
                if w_busy > Duration::ZERO {
                    active_workers += 1;
                }
                DagWorkerStat {
                    worker,
                    tasks,
                    busy: w_busy,
                    idle,
                    utilization: ratio(w_busy, elapsed).clamp(0.0, 1.0),
                    longest_idle,
                    idle_segments,
                }
            })
            .collect();

        let critical_path = critical_path_duration(timings, critical_path, busy);
        let cpu_busy = per_worker
            .iter()
            .fold(Duration::ZERO, |acc, w| acc.saturating_add(w.busy));
        let capacity = mul_duration(elapsed, workers);
        let mean_concurrency = if elapsed.is_zero() {
            0.0
        } else {
            ratio(busy, elapsed)
        };
        let overlap_ratio = if workers <= 1 || critical_path.is_zero() {
            0.0
        } else {
            let extra = busy.saturating_sub(critical_path);
            let ideal_extra = mul_duration(critical_path, workers - 1);
            ratio(extra, ideal_extra).clamp(0.0, 1.0)
        };

        let (idle_time, longest_idle, concurrency_histogram) = concurrency_sweep(timings, elapsed);
        let scheduler_idle_capacity = mul_duration(idle_time, workers);
        // Use merged `cpu_busy` for worker-capacity metrics so overlapping external
        // spans attributed to the same `submit_worker` never distort CPU occupancy.
        let low_parallelism_capacity = capacity
            .saturating_sub(cpu_busy)
            .saturating_sub(scheduler_idle_capacity);
        let scheduler_idle_ratio = ratio(scheduler_idle_capacity, capacity).clamp(0.0, 1.0);
        let low_parallelism_ratio = ratio(low_parallelism_capacity, capacity).clamp(0.0, 1.0);
        let serial_fraction = serial_fraction(workers, elapsed, cpu_busy);

        Some(Self {
            workers,
            elapsed,
            busy,
            critical_path,
            tasks: timings.len(),
            max_concurrency,
            active_workers,
            mean_concurrency,
            worker_utilization: ratio(cpu_busy, capacity).clamp(0.0, 1.0),
            critical_path_utilization: ratio(critical_path, elapsed).clamp(0.0, 1.0),
            max_speedup: if critical_path.is_zero() {
                0.0
            } else {
                ratio(busy, critical_path)
            },
            overlap_ratio,
            total_wait,
            max_wait,
            per_worker,
            idle_time,
            longest_idle,
            scheduler_idle_capacity,
            low_parallelism_capacity,
            scheduler_idle_ratio,
            low_parallelism_ratio,
            serial_fraction,
            concurrency_histogram,
        })
    }
}

/// Return `(idle_time, longest_idle, idle_segments)` for one worker lane,
/// treating intervals as half-open and merging overlaps first.
fn idle_gaps(
    intervals: &mut [(Duration, Duration)],
    elapsed: Duration,
) -> (Duration, Duration, usize) {
    if elapsed.is_zero() {
        return (Duration::ZERO, Duration::ZERO, 0);
    }
    intervals.sort_unstable();
    let mut idle = Duration::ZERO;
    let mut longest = Duration::ZERO;
    let mut segments = 0usize;
    let mut cursor = Duration::ZERO;
    for (start, end) in intervals.iter().copied() {
        let start = start.min(elapsed);
        let end = end.min(elapsed);
        if start > cursor {
            let gap = start.saturating_sub(cursor);
            if !gap.is_zero() {
                idle = idle.saturating_add(gap);
                longest = longest.max(gap);
                segments += 1;
            }
        }
        cursor = cursor.max(end);
    }
    if cursor < elapsed {
        let gap = elapsed.saturating_sub(cursor);
        if !gap.is_zero() {
            idle = idle.saturating_add(gap);
            longest = longest.max(gap);
            segments += 1;
        }
    }
    (idle, longest, segments)
}

/// One task's active interval in a run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagTimelineTask {
    pub id: TaskId,
    /// Filled by [`DagTimeline::from_report_with_names`]; `from_report` leaves
    /// this `None`.
    pub name: Option<String>,
    pub worker: usize,
    pub start: Duration,
    pub end: Duration,
    /// 1-based attempt number for this task id across cooperative yields.
    pub attempt: u32,
    /// Total number of timing records for this task id in the run.
    pub attempts: u32,
}

/// A maximal interval during which the active-task set is unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagTimelineSegment {
    pub start: Duration,
    pub end: Duration,
    /// Sorted by task id.
    pub active: Vec<TaskId>,
    /// Sorted and deduplicated worker indices.
    pub active_workers: Vec<usize>,
}

/// Instrumentation slop below this threshold is folded away instead of being
/// painted as an `Unaccounted` interval.
const TRACE_GAP_EPSILON: Duration = Duration::from_micros(20);

/// Per-worker phase totals derived from [`DagTimeline::worker_spans`].
///
/// `unaccounted` is intentionally a first-class phase: it is the part of a
/// worker lane that current instrumentation cannot explain, not idle time.
/// Gaps shorter than `TRACE_GAP_EPSILON` are ignored by the coverage pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkerTraceWorkerStat {
    pub worker: usize,
    pub scheduler: Duration,
    pub ready_scan: Duration,
    pub skip_check: Duration,
    pub claim: Duration,
    pub dispatch: Duration,
    pub lock_wait: Duration,
    pub job_handoff: Duration,
    pub wake: Duration,
    pub job_wait: Duration,
    pub parked: Duration,
    pub compute: Duration,
    pub compute_probe: Duration,
    pub scheduled_out: Duration,
    pub skip: Duration,
    pub task: Duration,
    pub finalize: Duration,
    pub lease: Duration,
    pub unaccounted: Duration,
    pub unaccounted_spans: usize,
    pub longest_unaccounted: Duration,
    /// `unaccounted / elapsed` for this worker.
    pub unaccounted_ratio: f64,
}

/// Aggregate scheduler trace coverage for one timeline.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkerTraceStats {
    pub elapsed: Duration,
    pub workers: usize,
    pub unaccounted: Duration,
    pub unaccounted_spans: usize,
    pub unaccounted_ratio: f64,
    pub per_worker: Vec<WorkerTraceWorkerStat>,
}

/// Exact active-task timeline reconstructed from task start/end timestamps.
///
/// Uses half-open intervals `[start, end)`: a task ending at `t` is not active
/// at `t`, while a task starting at `t` is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DagTimeline {
    pub elapsed: Duration,
    pub tasks: Vec<DagTimelineTask>,
    pub segments: Vec<DagTimelineSegment>,
    /// Scheduler-level worker phases captured by the `Profiled` runner.
    pub worker_spans: Vec<WorkerSpan>,
    /// Heterogeneous external-device spans captured by the `Profiled` runner.
    pub external_spans: Vec<ExternalSpan>,
}

impl DagTimeline {
    /// Build an ID-only timeline from a `Profiled` report.
    ///
    /// Returns `Some` whenever any of `report.timings`, `report.worker_spans`,
    /// or `report.external_spans` is non-empty.
    pub fn from_report(report: &RunReport) -> Option<Self> {
        if report.timings.is_empty()
            && report.worker_spans.is_empty()
            && report.external_spans.is_empty()
        {
            return None;
        }
        let base = Self::from_timings(&report.timings, report.elapsed).unwrap_or_else(|| {
            let mut empty = Self::default();
            empty.extend_elapsed(report.elapsed);
            empty
        });
        Some(
            base.with_external_spans(&report.external_spans)
                .with_worker_spans(&report.worker_spans),
        )
    }

    /// Build a timeline with task names populated from `dag`.
    pub fn from_report_for_dag(report: &RunReport, dag: &CompiledDag) -> Option<Self> {
        Self::from_report_with_names(report, |id| {
            if id.index() < dag.len() {
                let name = dag.name(id);
                if !name.is_empty() {
                    name
                } else {
                    dag.task_key(id)
                }
            } else {
                ""
            }
        })
    }

    /// Add scheduler phase spans and fill every worker lane from `0..elapsed`.
    ///
    /// Sub-`TRACE_GAP_EPSILON` holes are timestamp slop and are left blank;
    /// wider gaps are classified from the surrounding phase and only genuinely
    /// unexplained scheduler holes remain `Unaccounted`.
    pub fn with_worker_spans(mut self, worker_spans: &[WorkerSpan]) -> Self {
        let mut explicit_by_worker: HashMap<usize, Vec<(Duration, Duration)>> = HashMap::new();
        for span in worker_spans {
            if span.phase == WorkerPhase::Task && span.end > span.start {
                explicit_by_worker
                    .entry(span.worker)
                    .or_default()
                    .push((span.start, span.end));
            }
        }
        for intervals in explicit_by_worker.values_mut() {
            intervals.sort_unstable_by_key(|&(start, end)| (start, end));
            let mut merged: Vec<(Duration, Duration)> = Vec::with_capacity(intervals.len());
            for (start, end) in intervals.drain(..) {
                if let Some((_, last_end)) = merged.last_mut()
                    && start <= *last_end
                {
                    *last_end = (*last_end).max(end);
                } else {
                    merged.push((start, end));
                }
            }
            *intervals = merged;
        }
        let mut spans = Vec::with_capacity(worker_spans.len() + self.tasks.len());
        for span in worker_spans {
            if span.end > span.start {
                self.extend_elapsed(span.end);
                spans.push(span.clone());
            }
        }
        for task in &self.tasks {
            if task.end <= task.start {
                continue;
            }
            let Some(excluded) = explicit_by_worker.get(&task.worker) else {
                spans.push(WorkerSpan {
                    worker: task.worker,
                    phase: WorkerPhase::Task,
                    start: task.start,
                    end: task.end,
                });
                continue;
            };
            // Subtract explicit `WorkerPhase::Task` intervals instead of dropping
            // the entire fallback task span when only part of it is covered.
            let mut cursor = task.start;
            let mut idx = excluded.partition_point(|&(_, iv_end)| iv_end <= cursor);
            while idx < excluded.len() && excluded[idx].0 < task.end {
                let (iv_start, iv_end) = excluded[idx];
                if iv_start > cursor {
                    spans.push(WorkerSpan {
                        worker: task.worker,
                        phase: WorkerPhase::Task,
                        start: cursor,
                        end: iv_start,
                    });
                }
                cursor = cursor.max(iv_end);
                if cursor >= task.end {
                    break;
                }
                idx += 1;
            }
            if cursor < task.end {
                spans.push(WorkerSpan {
                    worker: task.worker,
                    phase: WorkerPhase::Task,
                    start: cursor,
                    end: task.end,
                });
            }
        }
        if spans.is_empty() {
            self.worker_spans.clear();
            return self;
        }
        spans.sort_unstable_by_key(|span| {
            (
                span.worker,
                span.start,
                span.end,
                worker_phase_sort_rank(span.phase),
            )
        });
        let mut gaps: Vec<WorkerSpan> = Vec::new();
        let mut group_start = 0;
        while group_start < spans.len() {
            let worker = spans[group_start].worker;
            let mut group_end = group_start + 1;
            while group_end < spans.len() && spans[group_end].worker == worker {
                group_end += 1;
            }
            let mut cursor = Duration::ZERO;
            let mut last_phase: Option<WorkerPhase> = None;
            for span in &spans[group_start..group_end] {
                let gap = span.start.saturating_sub(cursor);
                if gap > TRACE_GAP_EPSILON {
                    let phase = match last_phase {
                        None => WorkerPhase::Parked,
                        Some(WorkerPhase::Wake) | Some(WorkerPhase::Compute) => {
                            WorkerPhase::ScheduledOut
                        }
                        Some(WorkerPhase::Task) | Some(WorkerPhase::Finalize) => {
                            WorkerPhase::JobHandoff
                        }
                        Some(WorkerPhase::Parked) => WorkerPhase::Parked,
                        // Interior gaps after `JobWait` mean a wake transition wasn't
                        // traced (classified `Unaccounted`); tail gaps below stay `JobWait`
                        // because the worker may still be waiting when the run ends.
                        _ => WorkerPhase::Unaccounted,
                    };
                    gaps.push(WorkerSpan {
                        worker,
                        phase,
                        start: cursor,
                        end: span.start,
                    });
                }
                if span.end > cursor {
                    last_phase = Some(span.phase);
                    cursor = span.end;
                } else if span.end == cursor
                    && !matches!(span.phase, WorkerPhase::Task | WorkerPhase::Scheduler)
                {
                    last_phase = Some(span.phase);
                }
            }
            let tail = self.elapsed.saturating_sub(cursor);
            if tail > TRACE_GAP_EPSILON {
                let phase = match last_phase {
                    Some(WorkerPhase::Wake) | Some(WorkerPhase::Compute) => {
                        WorkerPhase::ScheduledOut
                    }
                    Some(WorkerPhase::Task) | Some(WorkerPhase::Finalize) => {
                        WorkerPhase::JobHandoff
                    }
                    Some(WorkerPhase::Parked) | None => WorkerPhase::Parked,
                    Some(WorkerPhase::JobWait) => WorkerPhase::JobWait,
                    _ => WorkerPhase::Unaccounted,
                };
                gaps.push(WorkerSpan {
                    worker,
                    phase,
                    start: cursor,
                    end: self.elapsed,
                });
            }
            group_start = group_end;
        }
        let mut covered = Vec::with_capacity(spans.len() + gaps.len());
        let mut si = spans.into_iter().peekable();
        let mut gi = gaps.into_iter().peekable();
        loop {
            match (si.peek(), gi.peek()) {
                (Some(s), Some(g)) => {
                    let a = (s.worker, s.start, s.end);
                    let b = (g.worker, g.start, g.end);
                    if a <= b {
                        covered.push(si.next().expect("peeked"));
                    } else {
                        covered.push(gi.next().expect("peeked"));
                    }
                }
                (Some(_), None) => {
                    covered.extend(si);
                    break;
                }
                (None, Some(_)) => {
                    covered.extend(gi);
                    break;
                }
                (None, None) => break,
            }
        }
        self.worker_spans = covered;
        self
    }

    fn extend_elapsed(&mut self, end: Duration) {
        if end <= self.elapsed {
            return;
        }
        let prev_end = self.elapsed;
        self.elapsed = end;
        match self.segments.last_mut() {
            Some(last) if last.active_workers.is_empty() => {
                last.end = end;
            }
            _ => {
                self.segments.push(DagTimelineSegment {
                    start: prev_end,
                    end,
                    active: Vec::new(),
                    active_workers: Vec::new(),
                });
            }
        }
    }

    /// Attach heterogeneous external-device spans to this timeline, extending
    /// `elapsed` (and trailing idle segment) if any span finishes later.
    pub fn with_external_spans(mut self, spans: &[ExternalSpan]) -> Self {
        let mut max_woken = self.elapsed;
        for span in spans {
            let (_, _, _, woken) = normalize_external_span(span);
            max_woken = max_woken.max(woken);
        }
        self.external_spans = spans.to_vec();
        self.extend_elapsed(max_woken);
        self
    }

    /// Summarize heterogeneous external-device spans grouped by [`DeviceClass`].
    pub fn external_trace_stats(&self) -> ExternalTraceStats {
        let mut by_class: BTreeMap<DeviceClass, ExternalClassStats> = BTreeMap::new();
        let mut stats = ExternalTraceStats::default();
        for span in &self.external_spans {
            let (queue_wait, device_service, wake_delay, total) = external_span_durations(span);
            let entry = by_class.entry(span.class).or_insert(ExternalClassStats {
                class: span.class,
                count: 0,
                succeeded: 0,
                failed: 0,
                queue_wait: Duration::ZERO,
                device_service: Duration::ZERO,
                wake_delay: Duration::ZERO,
                total: Duration::ZERO,
            });
            entry.count += 1;
            if span.succeeded {
                entry.succeeded += 1;
            } else {
                entry.failed += 1;
            }
            entry.queue_wait = entry.queue_wait.saturating_add(queue_wait);
            entry.device_service = entry.device_service.saturating_add(device_service);
            entry.wake_delay = entry.wake_delay.saturating_add(wake_delay);
            entry.total = entry.total.saturating_add(total);

            stats.total_spans += 1;
            stats.total_queue_wait = stats.total_queue_wait.saturating_add(queue_wait);
            stats.total_device_service = stats.total_device_service.saturating_add(device_service);
            stats.total_wake_delay = stats.total_wake_delay.saturating_add(wake_delay);
            stats.total_duration = stats.total_duration.saturating_add(total);
        }
        stats.by_class = by_class.into_values().collect();
        stats
    }

    /// Render this timeline as a 3-lane unified Gantt SVG document.
    pub fn to_svg(&self, options: &crate::svg::SvgOptions) -> String {
        crate::svg::render_timeline_svg(self, options)
    }

    /// Build a timeline and attach task names resolved by `name`.
    pub fn from_report_with_names<F, S>(report: &RunReport, mut name: F) -> Option<Self>
    where
        F: FnMut(TaskId) -> S,
        S: AsRef<str>,
    {
        let mut timeline = Self::from_report(report)?;
        for task in &mut timeline.tasks {
            let resolved = name(task.id);
            let s = resolved.as_ref();
            task.name = Some(if s.is_empty() {
                format!("task#{}", task.id)
            } else {
                s.to_string()
            });
        }
        Some(timeline)
    }

    /// Build an ID-only timeline from explicit timings.
    pub fn from_timings(timings: &[TaskTiming], elapsed: Duration) -> Option<Self> {
        if timings.is_empty() {
            return None;
        }

        let mut tasks: Vec<DagTimelineTask> = timings
            .iter()
            .map(|timing| {
                let start = timing.started_at;
                DagTimelineTask {
                    id: timing.id,
                    name: None,
                    worker: timing.worker,
                    start,
                    end: start.saturating_add(timing.duration),
                    attempt: 1,
                    attempts: 1,
                }
            })
            .collect();
        tasks.sort_unstable_by_key(|task| (task.id, task.start, task.end, task.worker));
        let mut run_start = 0;
        while run_start < tasks.len() {
            let id = tasks[run_start].id;
            let mut run_end = run_start + 1;
            while run_end < tasks.len() && tasks[run_end].id == id {
                run_end += 1;
            }
            let total = (run_end - run_start) as u32;
            for (ordinal, task) in tasks[run_start..run_end].iter_mut().enumerate() {
                task.attempt = ordinal as u32 + 1;
                task.attempts = total;
            }
            run_start = run_end;
        }

        let mut events = Vec::with_capacity(tasks.len() * 2);
        for (index, task) in tasks.iter().enumerate() {
            if task.end <= task.start {
                continue;
            }
            events.push(Event {
                at: task.start,
                is_end: false,
                task: index,
            });
            events.push(Event {
                at: task.end,
                is_end: true,
                task: index,
            });
        }
        events.sort_unstable_by(|a, b| {
            a.at.cmp(&b.at)
                .then_with(|| b.is_end.cmp(&a.is_end))
                .then_with(|| tasks[a.task].id.cmp(&tasks[b.task].id))
                .then_with(|| a.task.cmp(&b.task))
        });

        let span = tasks.iter().fold(elapsed, |span, task| span.max(task.end));
        let mut active = BTreeSet::new();
        let mut scratch_workers = Vec::new();
        let mut segments = Vec::new();
        let mut previous = Duration::ZERO;
        let mut index = 0;
        while index < events.len() {
            let at = events[index].at;
            if at > previous {
                push_segment(
                    &mut segments,
                    previous,
                    at,
                    &active,
                    &tasks,
                    &mut scratch_workers,
                );
            }
            let mut next = index;
            while next < events.len() && events[next].at == at {
                next += 1;
            }
            // End events before start events at one timestamp, matching half-open semantics.
            for event in &events[index..next] {
                if event.is_end {
                    active.remove(&event.task);
                }
            }
            for event in &events[index..next] {
                if !event.is_end {
                    active.insert(event.task);
                }
            }
            previous = at;
            index = next;
        }
        if previous < span {
            push_segment(
                &mut segments,
                previous,
                span,
                &active,
                &tasks,
                &mut scratch_workers,
            );
        }

        Some(Self {
            elapsed: span,
            tasks,
            segments,
            worker_spans: Vec::new(),
            external_spans: Vec::new(),
        })
    }

    /// Tasks active at `at`. Boundaries are half-open; `at == end` is empty.
    #[inline]
    pub fn active_at(&self, at: Duration) -> &[TaskId] {
        let index = self.segments.partition_point(|segment| segment.end <= at);
        self.segments
            .get(index)
            .filter(|segment| segment.start <= at && at < segment.end)
            .map_or(&[], |segment| segment.active.as_slice())
    }

    /// Workers active at `at`.
    #[inline]
    pub fn active_workers_at(&self, at: Duration) -> &[usize] {
        let index = self.segments.partition_point(|segment| segment.end <= at);
        self.segments
            .get(index)
            .filter(|segment| segment.start <= at && at < segment.end)
            .map_or(&[], |segment| segment.active_workers.as_slice())
    }

    /// Look up the first task record by id using binary search over sorted tasks.
    #[inline]
    pub fn task(&self, id: TaskId) -> Option<&DagTimelineTask> {
        let index = self.tasks.partition_point(|task| task.id < id);
        self.tasks.get(index).filter(|task| task.id == id)
    }

    /// Maximum number of tasks active at once.
    pub fn max_concurrency(&self) -> usize {
        self.segments
            .iter()
            .map(|segment| segment.active.len())
            .max()
            .unwrap_or(0)
    }

    /// Total time in this run during which no task was active.
    pub fn idle_time(&self) -> Duration {
        self.segments
            .iter()
            .filter(|segment| segment.active.is_empty())
            .fold(Duration::ZERO, |total, segment| {
                total.saturating_add(segment.end.saturating_sub(segment.start))
            })
    }

    /// Longest contiguous no-task interval in this run.
    pub fn longest_idle(&self) -> Duration {
        self.segments
            .iter()
            .filter(|segment| segment.active.is_empty())
            .map(|segment| segment.end.saturating_sub(segment.start))
            .max()
            .unwrap_or(Duration::ZERO)
    }

    /// Summarize scheduler phase coverage, including `Unaccounted` spans.
    pub fn worker_trace_stats(&self) -> WorkerTraceStats {
        let workers = self
            .tasks
            .iter()
            .map(|task| task.worker)
            .chain(
                self.worker_spans
                    .iter()
                    .filter(|span| span.end > span.start)
                    .map(|span| span.worker),
            )
            .max()
            .map(|worker| worker.saturating_add(1))
            .unwrap_or(0);
        let mut per_worker = vec![WorkerTraceWorkerStat::default(); workers];
        for (worker, stat) in per_worker.iter_mut().enumerate() {
            stat.worker = worker;
        }
        let mut total_unaccounted = Duration::ZERO;
        let mut total_unaccounted_spans = 0;
        for span in &self.worker_spans {
            if span.worker >= workers || span.end <= span.start {
                continue;
            }
            let duration = span.end.saturating_sub(span.start);
            let stat = &mut per_worker[span.worker];
            match span.phase {
                WorkerPhase::Scheduler => stat.scheduler = stat.scheduler.saturating_add(duration),
                WorkerPhase::ReadyScan => {
                    stat.ready_scan = stat.ready_scan.saturating_add(duration)
                }
                WorkerPhase::SkipCheck => {
                    stat.skip_check = stat.skip_check.saturating_add(duration)
                }
                WorkerPhase::Claim => stat.claim = stat.claim.saturating_add(duration),
                WorkerPhase::Dispatch => stat.dispatch = stat.dispatch.saturating_add(duration),
                WorkerPhase::LockWait => stat.lock_wait = stat.lock_wait.saturating_add(duration),
                WorkerPhase::JobHandoff => {
                    stat.job_handoff = stat.job_handoff.saturating_add(duration)
                }
                WorkerPhase::Wake => stat.wake = stat.wake.saturating_add(duration),
                WorkerPhase::JobWait => stat.job_wait = stat.job_wait.saturating_add(duration),
                WorkerPhase::Parked => stat.parked = stat.parked.saturating_add(duration),
                WorkerPhase::Compute => stat.compute = stat.compute.saturating_add(duration),
                WorkerPhase::ComputeProbe => {
                    stat.compute_probe = stat.compute_probe.saturating_add(duration)
                }
                WorkerPhase::ScheduledOut => {
                    stat.scheduled_out = stat.scheduled_out.saturating_add(duration)
                }
                WorkerPhase::Skip => stat.skip = stat.skip.saturating_add(duration),
                WorkerPhase::Task => stat.task = stat.task.saturating_add(duration),
                WorkerPhase::Finalize => stat.finalize = stat.finalize.saturating_add(duration),
                WorkerPhase::Lease => stat.lease = stat.lease.saturating_add(duration),
                WorkerPhase::Unaccounted => {
                    stat.unaccounted = stat.unaccounted.saturating_add(duration);
                    stat.unaccounted_spans += 1;
                    stat.longest_unaccounted = stat.longest_unaccounted.max(duration);
                    total_unaccounted = total_unaccounted.saturating_add(duration);
                    total_unaccounted_spans += 1;
                }
            }
        }
        let elapsed = self
            .worker_spans
            .iter()
            .filter(|span| span.end > span.start)
            .map(|span| span.end)
            .fold(self.elapsed, Duration::max);
        for stat in &mut per_worker {
            stat.unaccounted_ratio = if elapsed.is_zero() {
                0.0
            } else {
                stat.unaccounted.as_secs_f64() / elapsed.as_secs_f64()
            };
        }
        let capacity = mul_duration(elapsed, workers);
        WorkerTraceStats {
            elapsed,
            workers,
            unaccounted: total_unaccounted,
            unaccounted_spans: total_unaccounted_spans,
            unaccounted_ratio: if capacity.is_zero() {
                0.0
            } else {
                total_unaccounted.as_secs_f64() / capacity.as_secs_f64()
            },
            per_worker,
        }
    }

    /// Time spent at each exact concurrency level, sorted by level.
    pub fn concurrency_histogram(&self) -> Vec<(usize, Duration)> {
        let mut counts: Vec<Duration> = Vec::new();
        for segment in &self.segments {
            let duration = segment.end.saturating_sub(segment.start);
            if duration.is_zero() {
                continue;
            }
            let level = segment.active.len();
            if counts.len() <= level {
                counts.resize(level + 1, Duration::ZERO);
            }
            counts[level] = counts[level].saturating_add(duration);
        }
        counts
            .into_iter()
            .enumerate()
            .filter(|(_, duration)| !duration.is_zero())
            .collect()
    }

    /// Human-readable active task names at `at`; unnamed tasks use `"task"`.
    pub fn active_names_at(&self, at: Duration) -> Vec<&str> {
        self.active_at(at)
            .iter()
            .map(|id| {
                self.task(*id)
                    .and_then(|task| task.name.as_deref())
                    .unwrap_or("task")
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
struct Event {
    at: Duration,
    is_end: bool,
    task: usize,
}

fn push_segment(
    segments: &mut Vec<DagTimelineSegment>,
    start: Duration,
    end: Duration,
    active: &BTreeSet<usize>,
    tasks: &[DagTimelineTask],
    scratch_workers: &mut Vec<usize>,
) {
    if end <= start {
        return;
    }
    scratch_workers.clear();
    scratch_workers.extend(active.iter().map(|index| tasks[*index].worker));
    scratch_workers.sort_unstable();
    scratch_workers.dedup();
    if let Some(last) = segments.last_mut()
        && last.end == start
        && last.active.len() == active.len()
        && last
            .active
            .iter()
            .zip(active.iter())
            .all(|(id, idx)| *id == tasks[*idx].id)
        && last.active_workers == *scratch_workers
    {
        last.end = end;
        return;
    }
    let active_ids: Vec<TaskId> = active.iter().map(|index| tasks[*index].id).collect();
    segments.push(DagTimelineSegment {
        start,
        end,
        active: active_ids,
        active_workers: scratch_workers.clone(),
    });
}

/// One run's compact parallel sample retained by [`DagParallelProfile`].
#[derive(Clone, Debug, PartialEq)]
pub struct DagParallelSample {
    pub elapsed: Duration,
    pub busy: Duration,
    pub critical_path: Duration,
    pub tasks: usize,
    pub max_concurrency: usize,
    pub worker_utilization: f32,
    pub critical_path_utilization: f32,
    pub total_wait: Duration,
}

impl From<&DagParallelStats> for DagParallelSample {
    fn from(stats: &DagParallelStats) -> Self {
        Self {
            elapsed: stats.elapsed,
            busy: stats.busy,
            critical_path: stats.critical_path,
            tasks: stats.tasks,
            max_concurrency: stats.max_concurrency,
            worker_utilization: stats.worker_utilization,
            critical_path_utilization: stats.critical_path_utilization,
            total_wait: stats.total_wait,
        }
    }
}

/// Cross-run aggregate of [`DagParallelStats`].
#[derive(Clone, Debug)]
pub struct DagParallelProfile {
    sample_capacity: usize,
    samples: VecDeque<DagParallelSample>,
    runs: u64,
    idle_runs: u64,
    workers: usize,
    max_concurrency: usize,
    total_elapsed: Duration,
    total_busy: Duration,
    total_cpu_busy: Duration,
    total_critical_path: Duration,
    total_wait: Duration,
    total_capacity: Duration,
    total_idle_time: Duration,
    total_scheduler_idle_capacity: Duration,
    total_low_parallelism_capacity: Duration,
    total_histogram: Vec<Duration>,
    worker_busy: Vec<Duration>,
    worker_tasks: Vec<u64>,
}

impl DagParallelProfile {
    /// Create a cross-run parallel stats aggregator.
    ///
    /// Matching [`crate::DagProfile::new`], `sample_capacity == 0` disables
    /// retaining per-run utilization samples while still aggregating all totals,
    /// per-worker counters, and peak `max_concurrency`.
    pub fn new(sample_capacity: usize) -> Self {
        Self {
            sample_capacity,
            samples: VecDeque::new(),
            runs: 0,
            idle_runs: 0,
            workers: 1,
            max_concurrency: 0,
            total_elapsed: Duration::ZERO,
            total_busy: Duration::ZERO,
            total_cpu_busy: Duration::ZERO,
            total_critical_path: Duration::ZERO,
            total_wait: Duration::ZERO,
            total_capacity: Duration::ZERO,
            total_idle_time: Duration::ZERO,
            total_scheduler_idle_capacity: Duration::ZERO,
            total_low_parallelism_capacity: Duration::ZERO,
            total_histogram: Vec::new(),
            worker_busy: vec![Duration::ZERO],
            worker_tasks: vec![0],
        }
    }

    /// Record one `Profiled` run. A `Fast`/empty run returns `None` and does not
    /// advance the run count.
    #[inline]
    pub fn record(&mut self, report: &RunReport, workers: usize) -> Option<DagParallelStats> {
        let stats = DagParallelStats::from_report(report, workers)?;
        self.record_stats(&stats);
        Some(stats)
    }

    /// Configured per-run sample ring-buffer capacity (`0` disables retaining samples).
    #[inline]
    pub fn sample_capacity(&self) -> usize {
        self.sample_capacity
    }

    #[cold]
    #[inline(never)]
    fn reset_for_workers(&mut self, workers: usize) {
        self.workers = workers;
        self.worker_busy.clear();
        self.worker_busy.resize(workers, Duration::ZERO);
        self.worker_tasks.clear();
        self.worker_tasks.resize(workers, 0);
        self.samples.clear();
        self.max_concurrency = 0;
        self.total_elapsed = Duration::ZERO;
        self.total_busy = Duration::ZERO;
        self.total_cpu_busy = Duration::ZERO;
        self.total_critical_path = Duration::ZERO;
        self.total_wait = Duration::ZERO;
        self.total_capacity = Duration::ZERO;
        self.total_idle_time = Duration::ZERO;
        self.total_scheduler_idle_capacity = Duration::ZERO;
        self.total_low_parallelism_capacity = Duration::ZERO;
        self.total_histogram.clear();
        self.runs = 0;
        self.idle_runs = 0;
    }

    /// Record already-computed stats. Useful for deterministic tests.
    ///
    /// Note: `stats.workers` is normalized to `stats.workers.max(1)` before
    /// comparison, resetting, and capacity accumulation (so `0` and `1` are
    /// treated as the same pool size `1`). If it differs from the previously
    /// recorded worker count, all accumulated totals, per-worker counters,
    /// histograms, samples, and peak `max_concurrency` are reset.
    pub fn record_stats(&mut self, stats: &DagParallelStats) {
        let workers = stats.workers.max(1);
        if self.workers != workers {
            self.reset_for_workers(workers);
        }
        self.runs += 1;
        if stats.tasks == 0 {
            self.idle_runs += 1;
        }
        self.max_concurrency = self.max_concurrency.max(stats.max_concurrency);
        self.total_elapsed = self.total_elapsed.saturating_add(stats.elapsed);
        self.total_busy = self.total_busy.saturating_add(stats.busy);
        let run_cpu_busy = if stats.per_worker.is_empty() {
            stats.busy
        } else {
            stats
                .per_worker
                .iter()
                .filter(|w| w.worker < workers)
                .fold(Duration::ZERO, |acc, w| acc.saturating_add(w.busy))
        };
        self.total_cpu_busy = self.total_cpu_busy.saturating_add(run_cpu_busy);
        self.total_critical_path = self.total_critical_path.saturating_add(stats.critical_path);
        self.total_wait = self.total_wait.saturating_add(stats.total_wait);
        self.total_capacity = self
            .total_capacity
            .saturating_add(mul_duration(stats.elapsed, workers));
        self.total_idle_time = self.total_idle_time.saturating_add(stats.idle_time);
        self.total_scheduler_idle_capacity = self
            .total_scheduler_idle_capacity
            .saturating_add(stats.scheduler_idle_capacity);
        self.total_low_parallelism_capacity = self
            .total_low_parallelism_capacity
            .saturating_add(stats.low_parallelism_capacity);
        for (level, duration) in &stats.concurrency_histogram {
            if self.total_histogram.len() <= *level {
                self.total_histogram.resize(level + 1, Duration::ZERO);
            }
            self.total_histogram[*level] = self.total_histogram[*level].saturating_add(*duration);
        }
        for worker in &stats.per_worker {
            if worker.worker < self.worker_busy.len() {
                self.worker_busy[worker.worker] =
                    self.worker_busy[worker.worker].saturating_add(worker.busy);
                self.worker_tasks[worker.worker] += worker.tasks;
            }
        }
        if self.sample_capacity > 0 {
            self.samples.push_back(DagParallelSample::from(stats));
            while self.samples.len() > self.sample_capacity {
                self.samples.pop_front();
            }
        }
    }

    #[inline]
    pub fn runs(&self) -> u64 {
        self.runs
    }

    pub fn reset(&mut self) {
        self.samples.clear();
        self.runs = 0;
        self.idle_runs = 0;
        self.max_concurrency = 0;
        self.total_elapsed = Duration::ZERO;
        self.total_busy = Duration::ZERO;
        self.total_cpu_busy = Duration::ZERO;
        self.total_critical_path = Duration::ZERO;
        self.total_wait = Duration::ZERO;
        self.total_capacity = Duration::ZERO;
        self.total_idle_time = Duration::ZERO;
        self.total_scheduler_idle_capacity = Duration::ZERO;
        self.total_low_parallelism_capacity = Duration::ZERO;
        self.total_histogram.clear();
        self.worker_busy.fill(Duration::ZERO);
        self.worker_tasks.fill(0);
    }

    pub fn snapshot(&self) -> DagParallelSnapshot {
        let mut worker_utilization = Vec::with_capacity(self.samples.len());
        let mut critical_utilization = Vec::with_capacity(self.samples.len());
        for sample in &self.samples {
            worker_utilization.push(sample.worker_utilization);
            critical_utilization.push(sample.critical_path_utilization);
        }
        let max_concurrency = self.max_concurrency;
        worker_utilization.sort_unstable_by(f32::total_cmp);
        critical_utilization.sort_unstable_by(f32::total_cmp);
        let p50_worker_utilization = sorted_percentile_f32(&worker_utilization, 0.50_f64);
        let p99_worker_utilization = sorted_percentile_f32(&worker_utilization, 0.99_f64);
        let p50_critical_path_utilization = sorted_percentile_f32(&critical_utilization, 0.50_f64);
        let p99_critical_path_utilization = sorted_percentile_f32(&critical_utilization, 0.99_f64);
        let per_worker = (0..self.workers)
            .map(|worker| DagWorkerStat {
                worker,
                tasks: self.worker_tasks.get(worker).copied().unwrap_or(0),
                busy: self.worker_busy.get(worker).copied().unwrap_or_default(),
                idle: self
                    .total_elapsed
                    .saturating_sub(self.worker_busy.get(worker).copied().unwrap_or_default()),
                utilization: ratio(
                    self.worker_busy.get(worker).copied().unwrap_or_default(),
                    self.total_elapsed,
                )
                .clamp(0.0, 1.0),
                // Single-run metrics only; not aggregated across runs.
                longest_idle: Duration::ZERO,
                idle_segments: 0,
            })
            .collect();
        DagParallelSnapshot {
            runs: self.runs,
            idle_runs: self.idle_runs,
            workers: self.workers,
            total_elapsed: self.total_elapsed,
            total_busy: self.total_busy,
            total_critical_path: self.total_critical_path,
            total_wait: self.total_wait,
            worker_utilization: ratio(self.total_cpu_busy, self.total_capacity).clamp(0.0, 1.0),
            critical_path_utilization: ratio(self.total_critical_path, self.total_elapsed)
                .clamp(0.0, 1.0),
            mean_concurrency: ratio(self.total_busy, self.total_elapsed),
            max_speedup: ratio(self.total_busy, self.total_critical_path),
            overlap_ratio: if self.workers <= 1 || self.total_critical_path.is_zero() {
                0.0
            } else {
                ratio(
                    self.total_busy.saturating_sub(self.total_critical_path),
                    mul_duration(self.total_critical_path, self.workers - 1),
                )
                .clamp(0.0, 1.0)
            },
            max_concurrency,
            p50_worker_utilization,
            p99_worker_utilization,
            p50_critical_path_utilization,
            p99_critical_path_utilization,
            total_idle_time: self.total_idle_time,
            total_scheduler_idle_capacity: self.total_scheduler_idle_capacity,
            total_low_parallelism_capacity: self.total_low_parallelism_capacity,
            scheduler_idle_ratio: ratio(self.total_scheduler_idle_capacity, self.total_capacity)
                .clamp(0.0, 1.0),
            low_parallelism_ratio: ratio(self.total_low_parallelism_capacity, self.total_capacity)
                .clamp(0.0, 1.0),
            serial_fraction: serial_fraction(self.workers, self.total_elapsed, self.total_cpu_busy),
            concurrency_histogram: self
                .total_histogram
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, duration)| !duration.is_zero())
                .collect(),
            per_worker,
        }
    }
}

/// Cross-run parallel-efficiency summary.
#[derive(Clone, Debug, PartialEq)]
pub struct DagParallelSnapshot {
    pub runs: u64,
    pub idle_runs: u64,
    pub workers: usize,
    pub total_elapsed: Duration,
    pub total_busy: Duration,
    pub total_critical_path: Duration,
    pub total_wait: Duration,
    /// `total_cpu_busy / total_capacity`; aggregate ratio using merged per-worker busy,
    /// not mean of per-run ratios.
    pub worker_utilization: f32,
    pub critical_path_utilization: f32,
    pub mean_concurrency: f32,
    pub max_speedup: f32,
    /// Aggregate `(busy - critical_path) / ((workers - 1) * critical_path)`.
    pub overlap_ratio: f32,
    pub max_concurrency: usize,
    pub p50_worker_utilization: f32,
    pub p99_worker_utilization: f32,
    pub p50_critical_path_utilization: f32,
    pub p99_critical_path_utilization: f32,
    /// Aggregate wall time with zero active tasks.
    pub total_idle_time: Duration,
    /// Aggregate `idle_time * workers`.
    pub total_scheduler_idle_capacity: Duration,
    /// Aggregate worker-time lost while concurrency stayed below `workers`.
    pub total_low_parallelism_capacity: Duration,
    /// `total_scheduler_idle_capacity / total_capacity`.
    pub scheduler_idle_ratio: f32,
    /// `total_low_parallelism_capacity / total_capacity`.
    pub low_parallelism_ratio: f32,
    /// Measured Amdahl serial fraction across all recorded runs.
    pub serial_fraction: f32,
    /// Summed active-task concurrency histogram over recorded runs.
    pub concurrency_histogram: Vec<(usize, Duration)>,
    pub per_worker: Vec<DagWorkerStat>,
}

fn concurrency_sweep(
    timings: &[TaskTiming],
    elapsed: Duration,
) -> (Duration, Duration, Vec<(usize, Duration)>) {
    let mut events: Vec<(Duration, i8)> = Vec::with_capacity(timings.len() * 2);
    let mut span = elapsed;
    for timing in timings {
        let start = timing.started_at;
        let end = start.saturating_add(timing.duration);
        span = span.max(end);
        if end > start {
            events.push((start, 1));
            events.push((end, -1));
        }
    }
    // End (-1) sorts before start (+1) at equal timestamps, matching half-open [start, end).
    events.sort_unstable();

    let mut active = 0usize;
    let mut previous = Duration::ZERO;
    let mut idle_time = Duration::ZERO;
    let mut longest_idle = Duration::ZERO;
    let mut current_idle = Duration::ZERO;
    let mut counts: Vec<Duration> = Vec::new();

    let mut index = 0;
    while index < events.len() {
        let at = events[index].0;
        if at > previous {
            let duration = at.saturating_sub(previous);
            if counts.len() <= active {
                counts.resize(active + 1, Duration::ZERO);
            }
            counts[active] = counts[active].saturating_add(duration);
            if active == 0 {
                idle_time = idle_time.saturating_add(duration);
                current_idle = current_idle.saturating_add(duration);
                longest_idle = longest_idle.max(current_idle);
            } else {
                current_idle = Duration::ZERO;
            }
        }
        while index < events.len() && events[index].0 == at {
            if events[index].1 < 0 {
                active = active.saturating_sub(1);
            } else {
                active += 1;
            }
            index += 1;
        }
        previous = at;
    }
    if previous < span {
        let duration = span.saturating_sub(previous);
        if counts.len() <= active {
            counts.resize(active + 1, Duration::ZERO);
        }
        counts[active] = counts[active].saturating_add(duration);
        if active == 0 {
            idle_time = idle_time.saturating_add(duration);
            current_idle = current_idle.saturating_add(duration);
            longest_idle = longest_idle.max(current_idle);
        }
    }

    let histogram = counts
        .into_iter()
        .enumerate()
        .filter(|(_, duration)| !duration.is_zero())
        .collect();
    (idle_time, longest_idle, histogram)
}

#[cold]
#[inline(never)]
fn critical_path_duration_sparse(timings: &[TaskTiming], critical_path: &[TaskId]) -> Duration {
    let mut durations = HashMap::with_capacity(timings.len());
    for timing in timings {
        let entry = durations.entry(timing.id).or_insert(Duration::ZERO);
        *entry = entry.saturating_add(timing.duration);
    }
    critical_path
        .iter()
        .filter_map(|id| durations.remove(id))
        .fold(Duration::ZERO, Duration::saturating_add)
}

fn critical_path_duration(
    timings: &[TaskTiming],
    critical_path: &[TaskId],
    total_busy: Duration,
) -> Duration {
    if critical_path.is_empty() {
        return Duration::ZERO;
    }
    let max_id = timings
        .iter()
        .map(|timing| timing.id.index())
        .max()
        .unwrap_or(0);
    let raw = if max_id > timings.len().saturating_mul(4) {
        critical_path_duration_sparse(timings, critical_path)
    } else {
        let mut durations = vec![Duration::ZERO; max_id + 1];
        for timing in timings {
            durations[timing.id.index()] =
                durations[timing.id.index()].saturating_add(timing.duration);
        }
        critical_path
            .iter()
            .filter_map(|id| durations.get_mut(id.index()).map(std::mem::take))
            .fold(Duration::ZERO, Duration::saturating_add)
    };
    raw.min(total_busy)
}

#[inline]
fn ratio(value: Duration, total: Duration) -> f32 {
    if total.is_zero() {
        0.0
    } else {
        (value.as_secs_f64() / total.as_secs_f64()) as f32
    }
}

#[inline]
fn serial_fraction(workers: usize, elapsed: Duration, busy: Duration) -> f32 {
    if workers <= 1 || elapsed.is_zero() {
        return 0.0;
    }
    let speedup = ratio(busy, elapsed);
    if speedup <= 0.0 {
        return 1.0;
    }
    (((workers as f32 / speedup) - 1.0) / (workers as f32 - 1.0)).clamp(0.0, 1.0)
}

#[inline]
pub(crate) fn div_duration_u64(value: Duration, divisor: u64) -> Duration {
    if divisor == 0 {
        return Duration::ZERO;
    }
    let nanos = value.as_nanos() / divisor as u128;
    Duration::new(
        (nanos / 1_000_000_000) as u64,
        (nanos % 1_000_000_000) as u32,
    )
}

#[inline]
pub(crate) fn mul_duration(value: Duration, factor: usize) -> Duration {
    if factor == 0 {
        return Duration::ZERO;
    }
    let nanos = value.as_nanos().saturating_mul(factor as u128);
    if nanos >= Duration::MAX.as_nanos() {
        return Duration::MAX;
    }
    Duration::new(
        (nanos / 1_000_000_000) as u64,
        (nanos % 1_000_000_000) as u32,
    )
}

#[inline]
fn worker_phase_sort_rank(phase: WorkerPhase) -> u8 {
    match phase {
        WorkerPhase::Parked => 0,
        WorkerPhase::Wake => 1,
        WorkerPhase::ReadyScan => 2,
        WorkerPhase::SkipCheck => 3,
        WorkerPhase::Claim => 4,
        WorkerPhase::Dispatch => 5,
        WorkerPhase::LockWait => 6,
        WorkerPhase::JobWait => 7,
        WorkerPhase::JobHandoff => 8,
        WorkerPhase::ComputeProbe => 9,
        WorkerPhase::Compute => 10,
        WorkerPhase::Task => 11,
        WorkerPhase::Skip => 12,
        WorkerPhase::Finalize => 13,
        WorkerPhase::Lease => 14,
        WorkerPhase::ScheduledOut => 15,
        WorkerPhase::Scheduler => 16,
        WorkerPhase::Unaccounted => 17,
    }
}

#[inline]
fn sorted_percentile_f32(values: &[f32], percentile: f64) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let index = (((values.len() - 1) as f64 * percentile).round() as usize).min(values.len() - 1);
    values[index]
}

#[cfg(test)]
mod compute_trace_tests {
    use super::*;

    fn span(parent: usize, shard: usize, start_ms: u64, end_ms: u64) -> ComputeSpan {
        ComputeSpan {
            job_id: None,
            parent: Some(parent),
            lane: 0,
            shard,
            worker: Some(shard),
            start: Duration::from_millis(start_ms),
            end: Duration::from_millis(end_ms),
        }
    }

    #[test]
    fn compute_trace_groups_by_parent_and_reports_imbalance() {
        let spans = vec![
            span(3, 0, 0, 4),
            span(3, 1, 0, 2),
            span(5, 0, 1, 9),
            ComputeSpan {
                parent: None,
                ..span(0, 0, 0, 100)
            },
        ];
        let stats = summarize_compute_trace(&spans);
        assert_eq!(stats.len(), 2);
        assert_eq!(stats[0].parent, 5);
        assert_eq!(stats[0].busy, Duration::from_millis(8));
        assert_eq!(stats[0].wall, Duration::from_millis(8));
        assert_eq!(stats[0].imbalance, 1.0);
        assert_eq!(stats[1].parent, 3);
        assert_eq!(stats[1].spans, 2);
        assert_eq!(stats[1].busy, Duration::from_millis(6));
        assert_eq!(stats[1].wall, Duration::from_millis(4));
        assert_eq!(stats[1].longest_shard, Duration::from_millis(4));
        assert!((stats[1].imbalance - 4.0 / 3.0).abs() < 0.001);

        let mixed = vec![
            ComputeSpan {
                job_id: Some(1),
                ..span(3, 0, 0, 4)
            },
            ComputeSpan {
                job_id: Some(2),
                ..span(3, 0, 10, 50)
            },
        ];
        let only_1 = summarize_compute_trace_for_job(&mixed, 1);
        assert_eq!(only_1.len(), 1);
        assert_eq!(only_1[0].spans, 1);
        assert_eq!(only_1[0].busy, Duration::from_millis(4));
        assert_eq!(only_1[0].wall, Duration::from_millis(4));
    }
}
