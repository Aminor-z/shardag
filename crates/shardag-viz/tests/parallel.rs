use std::time::Duration;

use shardag_exec::{TaskTiming, WorkerPhase, WorkerSpan};
use shardag_graph::TaskId;
use shardag_viz::{DagParallelProfile, DagParallelStats, DagTimeline};

fn timing(id: TaskId, worker: usize, start_ms: u64, duration_ms: u64) -> TaskTiming {
    TaskTiming {
        id,
        worker,
        started_at: Duration::from_millis(start_ms),
        duration: Duration::from_millis(duration_ms),
        wait: Duration::from_millis(2),
    }
}

#[test]
fn timeline_is_half_open_and_exact_at_boundaries() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 10),
        timing(TaskId::new(1), 1, 5, 10),
        timing(TaskId::new(2), 2, 10, 10),
    ];
    let timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(20)).expect("timeline");

    assert_eq!(timeline.segments.len(), 4);
    assert_eq!(timeline.max_concurrency(), 2);
    assert_eq!(
        timeline.active_at(Duration::from_millis(7)),
        &[TaskId::new(0), TaskId::new(1)]
    );
    // A ends at 10 and C starts at 10: at 10 only B and C are active.
    assert_eq!(
        timeline.active_at(Duration::from_millis(10)),
        &[TaskId::new(1), TaskId::new(2)]
    );
    assert_eq!(timeline.active_at(Duration::from_millis(20)), &[]);
    assert_eq!(
        timeline.active_workers_at(Duration::from_millis(10)),
        &[1, 2]
    );
}

#[test]
fn timeline_distinguishes_continuation_attempts() {
    let timings = vec![
        timing(TaskId::new(0), 0, 5, 3),
        timing(TaskId::new(1), 1, 0, 10),
        timing(TaskId::new(0), 0, 0, 2),
    ];
    let timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(10)).expect("timeline");
    let first = timeline
        .tasks
        .iter()
        .find(|task| task.id == TaskId::new(0) && task.attempt == 1)
        .expect("first attempt");
    let second = timeline
        .tasks
        .iter()
        .find(|task| task.id == TaskId::new(0) && task.attempt == 2)
        .expect("second attempt");
    assert_eq!((first.attempts, second.attempts), (2, 2));
    assert_eq!(first.start, Duration::from_millis(0));
    assert_eq!(second.start, Duration::from_millis(5));
}

#[test]
fn timeline_summarizes_idle_and_concurrency_histogram() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 10),
        timing(TaskId::new(1), 1, 15, 5),
    ];
    let timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(20)).expect("timeline");
    assert_eq!(timeline.idle_time(), Duration::from_millis(5));
    assert_eq!(timeline.longest_idle(), Duration::from_millis(5));
    assert_eq!(
        timeline.concurrency_histogram(),
        vec![
            (0, Duration::from_millis(5)),
            (1, Duration::from_millis(15)),
        ]
    );
}

#[test]
fn zero_duration_never_appears_as_active() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 0),
        timing(TaskId::new(1), 0, 5, 10),
    ];
    let timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(20)).expect("timeline");
    assert_eq!(timeline.active_at(Duration::from_millis(0)), &[]);
    assert_eq!(
        timeline.active_at(Duration::from_millis(7)),
        &[TaskId::new(1)]
    );
}

#[test]
fn parallel_metrics_use_busy_capacity_and_critical_path() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 10),
        timing(TaskId::new(1), 1, 0, 10),
    ];
    let stats = DagParallelStats::from_timings(
        &timings,
        &[TaskId::new(0)],
        Duration::from_millis(15),
        2,
        2,
    )
    .expect("stats");

    assert_eq!(stats.tasks, 2);
    assert_eq!(stats.active_workers, 2);
    assert!((stats.mean_concurrency - 1.333_333).abs() < 0.001);
    assert!((stats.worker_utilization - 0.666_666).abs() < 0.001);
    assert!((stats.critical_path_utilization - 0.666_666).abs() < 0.001);
    assert!((stats.max_speedup - 2.0).abs() < 0.001);
    assert!((stats.overlap_ratio - 1.0).abs() < 0.001);
    assert_eq!(stats.total_wait, Duration::from_millis(4));
    assert_eq!(stats.max_wait, Duration::from_millis(2));
}

#[test]
fn serial_metrics_have_no_overlap() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 10),
        timing(TaskId::new(1), 0, 10, 5),
    ];
    let stats = DagParallelStats::from_timings(
        &timings,
        &[TaskId::new(0), TaskId::new(1)],
        Duration::from_millis(15),
        1,
        1,
    )
    .expect("stats");
    assert_eq!(stats.workers, 1);
    assert_eq!(stats.overlap_ratio, 0.0);
    assert_eq!(stats.active_workers, 1);
    assert!((stats.worker_utilization - 1.0).abs() < 0.001);
}

#[test]
fn fast_or_empty_timings_have_no_stats() {
    assert!(DagParallelStats::from_timings(&[], &[], Duration::ZERO, 0, 4).is_none());
    assert!(DagTimeline::from_timings(&[], Duration::ZERO).is_none());
}

#[test]
fn parallel_profile_aggregates_and_resets_on_worker_change() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 10),
        timing(TaskId::new(1), 1, 0, 10),
    ];
    let stats = DagParallelStats::from_timings(
        &timings,
        &[TaskId::new(0)],
        Duration::from_millis(15),
        2,
        2,
    )
    .expect("stats");
    let mut profile = DagParallelProfile::new(8);
    profile.record_stats(&stats);
    profile.record_stats(&stats);
    assert_eq!(profile.runs(), 2);
    let snapshot = profile.snapshot();
    assert_eq!(snapshot.runs, 2);
    assert_eq!(snapshot.idle_runs, 0);
    assert_eq!(snapshot.workers, 2);
    assert_eq!(snapshot.total_elapsed, Duration::from_millis(30));
    assert_eq!(snapshot.total_busy, Duration::from_millis(40));
    assert_eq!(snapshot.max_concurrency, 2);
    assert!((snapshot.worker_utilization - 0.666_666).abs() < 0.001);
    assert!((snapshot.overlap_ratio - 1.0).abs() < 0.001);
    assert_eq!(snapshot.per_worker.len(), 2);
    assert_eq!(snapshot.per_worker[0].tasks, 2);

    // A runner rebuild with a different worker count must not mix old totals.
    let other = DagParallelStats::from_timings(
        &[timing(TaskId::new(0), 0, 0, 5)],
        &[TaskId::new(0)],
        Duration::from_millis(5),
        1,
        1,
    )
    .expect("stats");
    profile.record_stats(&other);
    let snapshot = profile.snapshot();
    assert_eq!(snapshot.runs, 1);
    assert_eq!(snapshot.workers, 1);
    assert_eq!(snapshot.total_busy, Duration::from_millis(5));
}

#[test]
fn parallel_stats_split_scheduler_idle_from_low_parallelism() {
    // 5ms work on w0, 5ms gap, 5ms work on w1, 5ms trailing gap.
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 5),
        timing(TaskId::new(1), 1, 10, 5),
    ];
    let stats = DagParallelStats::from_timings(
        &timings,
        &[TaskId::new(0), TaskId::new(1)],
        Duration::from_millis(20),
        1,
        2,
    )
    .expect("stats");

    assert_eq!(stats.busy, Duration::from_millis(10));
    assert_eq!(stats.idle_time, Duration::from_millis(10));
    assert_eq!(stats.longest_idle, Duration::from_millis(5));
    assert_eq!(stats.scheduler_idle_capacity, Duration::from_millis(20));
    assert_eq!(stats.low_parallelism_capacity, Duration::from_millis(10));
    assert!((stats.scheduler_idle_ratio - 0.5).abs() < 0.001);
    assert!((stats.low_parallelism_ratio - 0.25).abs() < 0.001);
    // speedup = 10 / 20 = 0.5, Amdahl s = (2/0.5 - 1) / (2 - 1) = 3 -> clamp 1.
    assert!((stats.serial_fraction - 1.0).abs() < 0.001);
    assert_eq!(
        stats.concurrency_histogram,
        vec![
            (0, Duration::from_millis(10)),
            (1, Duration::from_millis(10)),
        ]
    );
    assert_eq!(stats.concurrency_histogram_sum(), Duration::from_millis(20));

    let w0 = &stats.per_worker[0];
    assert_eq!(w0.idle, Duration::from_millis(15));
    assert_eq!(w0.longest_idle, Duration::from_millis(15));
    assert_eq!(w0.idle_segments, 1);
    let w1 = &stats.per_worker[1];
    assert_eq!(w1.idle, Duration::from_millis(15));
    assert_eq!(w1.longest_idle, Duration::from_millis(10));
    assert_eq!(w1.idle_segments, 2);
}

#[test]
fn parallel_profile_aggregates_idle_capacity_and_histogram() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 5),
        timing(TaskId::new(1), 1, 10, 5),
    ];
    let stats = DagParallelStats::from_timings(
        &timings,
        &[TaskId::new(0), TaskId::new(1)],
        Duration::from_millis(20),
        1,
        2,
    )
    .expect("stats");
    let mut profile = DagParallelProfile::new(8);
    profile.record_stats(&stats);
    profile.record_stats(&stats);
    let snapshot = profile.snapshot();
    assert_eq!(snapshot.total_idle_time, Duration::from_millis(20));
    assert_eq!(
        snapshot.total_scheduler_idle_capacity,
        Duration::from_millis(40)
    );
    assert_eq!(
        snapshot.total_low_parallelism_capacity,
        Duration::from_millis(20)
    );
    assert!((snapshot.scheduler_idle_ratio - 0.5).abs() < 0.001);
    assert!((snapshot.low_parallelism_ratio - 0.25).abs() < 0.001);
    assert!((snapshot.serial_fraction - 1.0).abs() < 0.001);
    assert_eq!(
        snapshot.concurrency_histogram,
        vec![
            (0, Duration::from_millis(20)),
            (1, Duration::from_millis(20)),
        ]
    );
}

#[test]
fn worker_trace_stats_counts_lock_wait_handoff_and_wake() {
    let spans = vec![
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::LockWait,
            start: Duration::ZERO,
            end: Duration::from_millis(1),
        },
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Wake,
            start: Duration::from_millis(1),
            end: Duration::from_millis(2),
        },
        WorkerSpan {
            worker: 1,
            phase: WorkerPhase::JobHandoff,
            start: Duration::ZERO,
            end: Duration::from_millis(1),
        },
        WorkerSpan {
            worker: 1,
            phase: WorkerPhase::JobWait,
            start: Duration::from_millis(1),
            end: Duration::from_millis(2),
        },
    ];
    let timeline =
        DagTimeline::from_timings(&[timing(TaskId::new(0), 0, 0, 1)], Duration::from_millis(3))
            .expect("timeline")
            .with_worker_spans(&spans);
    let stats = timeline.worker_trace_stats();
    assert_eq!(stats.per_worker[0].lock_wait, Duration::from_millis(1));
    assert_eq!(stats.per_worker[0].wake, Duration::from_millis(1));
    assert_eq!(stats.per_worker[1].job_handoff, Duration::from_millis(1));
    assert_eq!(stats.per_worker[1].job_wait, Duration::from_millis(2));
}

#[test]
fn timeline_classifies_post_wake_gap_as_scheduled_out() {
    let timings = vec![timing(TaskId::new(0), 0, 0, 1)];
    let spans = vec![
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Wake,
            start: Duration::ZERO,
            end: Duration::from_millis(1),
        },
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Parked,
            start: Duration::from_millis(4),
            end: Duration::from_millis(5),
        },
    ];
    let timeline = DagTimeline::from_timings(&timings, Duration::from_millis(5))
        .expect("timeline")
        .with_worker_spans(&spans);
    let off_cpu: Vec<_> = timeline
        .worker_spans
        .iter()
        .filter(|span| span.phase == WorkerPhase::ScheduledOut)
        .collect();
    assert_eq!(off_cpu.len(), 1);
    assert_eq!(off_cpu[0].start, Duration::from_millis(1));
    assert_eq!(off_cpu[0].end, Duration::from_millis(4));
    let stats = timeline.worker_trace_stats();
    assert_eq!(stats.per_worker[0].scheduled_out, Duration::from_millis(3));
    assert_eq!(stats.per_worker[0].unaccounted, Duration::ZERO);
}

#[test]
fn worker_coverage_marks_unaccounted_gaps() {
    let timings = vec![timing(TaskId::new(0), 0, 0, 5)];
    let spans = vec![
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Scheduler,
            start: Duration::ZERO,
            end: Duration::from_millis(3),
        },
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Claim,
            start: Duration::from_millis(3),
            end: Duration::from_millis(5),
        },
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Parked,
            start: Duration::from_millis(10),
            end: Duration::from_millis(15),
        },
    ];
    let timeline = DagTimeline::from_timings(&timings, Duration::from_millis(20))
        .expect("timeline")
        .with_worker_spans(&spans);
    let gaps: Vec<_> = timeline
        .worker_spans
        .iter()
        .filter(|span| span.phase == WorkerPhase::Unaccounted)
        .collect();
    assert_eq!(gaps.len(), 1);
    assert_eq!(gaps[0].start, Duration::from_millis(5));
    assert_eq!(gaps[0].end, Duration::from_millis(10));
    assert!(timeline.worker_spans.iter().any(|span| {
        span.phase == WorkerPhase::Task
            && span.start == Duration::ZERO
            && span.end == Duration::from_millis(5)
    }));
    let stats = timeline.worker_trace_stats();
    assert_eq!(stats.workers, 1);
    assert_eq!(stats.unaccounted, Duration::from_millis(5));
    assert_eq!(stats.unaccounted_spans, 1);
    assert!((stats.unaccounted_ratio - 0.25).abs() < 1e-9);
    assert_eq!(stats.per_worker[0].unaccounted, Duration::from_millis(5));
    assert!((stats.per_worker[0].unaccounted_ratio - 0.25).abs() < 1e-9);
    assert_eq!(
        stats.per_worker[0].longest_unaccounted,
        Duration::from_millis(5)
    );
    assert_eq!(stats.per_worker[0].scheduler, Duration::from_millis(3));
    assert_eq!(stats.per_worker[0].claim, Duration::from_millis(2));
    assert_eq!(stats.per_worker[0].parked, Duration::from_millis(10));
    assert_eq!(stats.per_worker[0].task, Duration::from_millis(5));
}

#[test]
fn worker_coverage_folds_sub_epsilon_timestamp_gaps() {
    let timings = vec![timing(TaskId::new(0), 0, 0, 2)];
    let spans = vec![
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Scheduler,
            start: Duration::ZERO,
            end: Duration::from_millis(1),
        },
        WorkerSpan {
            worker: 0,
            phase: WorkerPhase::Parked,
            start: Duration::from_micros(1_005),
            end: Duration::from_millis(2),
        },
    ];
    let timeline = DagTimeline::from_timings(&timings, Duration::from_millis(2))
        .expect("timeline")
        .with_worker_spans(&spans);
    let stats = timeline.worker_trace_stats();
    assert_eq!(stats.unaccounted, Duration::ZERO);
    assert_eq!(stats.unaccounted_spans, 0);
    assert_eq!(stats.per_worker[0].unaccounted, Duration::ZERO);
}

#[test]
fn parallel_stats_sweep_matches_timeline_idle_and_histogram() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 10),
        timing(TaskId::new(1), 1, 5, 10),
        timing(TaskId::new(2), 0, 20, 5),
        timing(TaskId::new(3), 1, 20, 10),
        timing(TaskId::new(4), 2, 22, 3),
        timing(TaskId::new(5), 0, 40, 0),
    ];
    let elapsed = Duration::from_millis(45);
    let timeline = DagTimeline::from_timings(&timings, elapsed).expect("timeline");
    let stats =
        DagParallelStats::from_timings(&timings, &[TaskId::new(0), TaskId::new(3)], elapsed, 3, 3)
            .expect("stats");
    assert_eq!(stats.idle_time, timeline.idle_time());
    assert_eq!(stats.longest_idle, timeline.longest_idle());
    assert_eq!(
        stats.concurrency_histogram,
        timeline.concurrency_histogram()
    );
    assert_eq!(stats.concurrency_histogram_sum(), elapsed);
}

#[test]
fn timeline_task_binary_search_and_sparse_ids_work() {
    let timings = vec![
        timing(TaskId::new(100_000), 0, 0, 5),
        timing(TaskId::new(200_000), 1, 5, 10),
        timing(TaskId::new(100_000), 0, 10, 4),
    ];
    let timeline =
        DagTimeline::from_timings(&timings, Duration::from_millis(15)).expect("timeline");
    let t = timeline.task(TaskId::new(100_000)).expect("task");
    assert_eq!(t.attempt, 1);
    assert_eq!(t.attempts, 2);
    assert_eq!(t.start, Duration::ZERO);
    assert!(timeline.task(TaskId::new(150_000)).is_none());

    let stats = DagParallelStats::from_timings(
        &timings,
        &[TaskId::new(100_000), TaskId::new(200_000)],
        Duration::from_millis(15),
        2,
        2,
    )
    .expect("stats");
    // Both attempts of task 100_000 (5ms + 4ms) plus task 200_000 (10ms) sum to 19ms.
    assert_eq!(stats.critical_path, Duration::from_millis(19));
}

#[test]
fn from_report_returns_some_for_external_only_run() {
    use shardag_exec::{DagRunner, RunOptions};
    use shardag_exec::{ExternalSpan, RunReport};
    use shardag_graph::{DagBuilder, DeviceClass, output};
    use shardag_plan::CompiledDag;

    let mut builder = DagBuilder::new();
    let a = builder.add("A", |_| Ok(output(1u32)));
    let compiled = CompiledDag::compile(&builder.build().unwrap());
    let runner = DagRunner::new(1).unwrap();
    let mut report: RunReport = runner
        .run_compiled_with(&compiled, RunOptions::default())
        .expect("run");
    assert!(report.timings.is_empty());
    assert!(DagTimeline::from_report(&report).is_none());

    report.external_spans.push(ExternalSpan {
        task: a,
        class: DeviceClass::Gpu,
        submitted_at: Duration::from_millis(1),
        started_at: Some(Duration::from_millis(2)),
        completed_at: Duration::from_millis(6),
        woken_at: Duration::from_millis(7),
        succeeded: true,
    });
    let timeline = DagTimeline::from_report(&report).expect("external-only timeline");
    assert_eq!(timeline.external_spans.len(), 1);
    assert_eq!(
        timeline.elapsed,
        report.elapsed.max(Duration::from_millis(7))
    );
    assert!(timeline.tasks.is_empty());
}

#[test]
fn with_worker_spans_handles_sparse_worker_ids() {
    let timings = vec![
        timing(TaskId::new(0), 0, 0, 5),
        timing(TaskId::new(1), 50, 5, 5),
    ];
    let timeline = DagTimeline::from_timings(&timings, Duration::from_millis(10))
        .expect("timeline")
        .with_worker_spans(&[]);
    let workers: std::collections::BTreeSet<usize> =
        timeline.worker_spans.iter().map(|s| s.worker).collect();
    assert_eq!(workers.into_iter().collect::<Vec<_>>(), vec![0, 50]);
}
